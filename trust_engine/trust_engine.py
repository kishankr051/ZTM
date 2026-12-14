"""
ZTM — trust_engine/trust_engine.py
=====================================
Core Zero Trust scoring engine.

Two-pass architecture:
  Pass 1 — XGBoost on URL features         (<5ms, always runs)
  Pass 2 — Live WHOIS + DNS + IP enrichment (~1s, runs if Pass 1 is ambiguous)

Decision thresholds:
  80–100  → ALLOW   (silent, no user notification)
  50–79   → WARN    (yellow banner)
  20–49   → BLOCK_SOFT  (red page, user can override)
  0–19    → BLOCK_HARD  (blocked, no override)

Hard rules (override ML entirely):
  - Whitelist domain  → always ALLOW (score=100)
  - Blacklist domain  → always BLOCK_HARD (score=0)
  - New domain (<7d) + brand keyword → BLOCK_HARD
  - IP in URL + phish keyword → BLOCK_HARD
"""

import os
import sys
import time
import json
import joblib
import pandas as pd
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from features.url_features   import extract_url_features
from features.whois_cache    import get_whois_features
from features.dns_features   import get_dns_features
from features.ip_reputation  import get_ip_features

# ── Paths ─────────────────────────────────────────────────────────────────────

MODEL_PATH    = os.path.join(os.path.dirname(__file__), "..", "models", "model_xgb.pkl")
FEAT_COL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "feature_cols.pkl")
LISTS_PATH    = os.path.join(os.path.dirname(__file__), "..", "logs", "custom_lists.json")

# ── Decision enum ─────────────────────────────────────────────────────────────

class Decision(Enum):
    ALLOW      = "allow"
    WARN       = "warn"
    BLOCK_SOFT = "block_soft"
    BLOCK_HARD = "block_hard"

DECISION_ICONS = {
    Decision.ALLOW:      "✅",
    Decision.WARN:       "⚠️ ",
    Decision.BLOCK_SOFT: "🔶",
    Decision.BLOCK_HARD: "🚫",
}

# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class TrustResult:
    url:          str
    domain:       str
    trust_score:  float          # 0–100
    ml_score:     float          # raw XGBoost probability 0–1
    decision:     Decision
    reason:       str
    enriched:     bool = False   # True if Pass 2 ran
    latency_ms:   float = 0.0
    url_features: dict = field(default_factory=dict)
    net_features: dict = field(default_factory=dict)

    def __str__(self):
        icon = DECISION_ICONS.get(self.decision, "?")
        return (f"{icon} [{self.trust_score:5.1f}] {self.domain:<40s} "
                f"{self.decision.value:<10s} — {self.reason} "
                f"({'enriched' if self.enriched else 'url-only'}, {self.latency_ms:.0f}ms)")


# ── Model loader (singleton) ──────────────────────────────────────────────────

_model      = None
_feat_cols  = None
_model_mode = "unknown"


class HeuristicModel:
    """Deterministic fallback used when models/model_xgb.pkl is missing."""

    def predict_proba(self, X):
        row = X.iloc[0]
        risk = 0.08
        risk += 0.30 * float(row.get("has_phish_keyword", 0))
        risk += 0.22 * float(row.get("has_brand_keyword", 0))
        risk += 0.18 * float(row.get("tld_is_risky", 0))
        risk += 0.14 * min(float(row.get("digit_ratio", 0)) * 2, 1)
        risk += 0.12 * float(row.get("has_ip_in_url", 0))
        risk += 0.08 * min(float(row.get("consonant_run", 0)) / 8, 1)
        risk += 0.05 * min(float(row.get("num_subdomains", 0)) / 4, 1)
        risk = max(0.01, min(0.99, risk))
        return [[1 - risk, risk]]

def _load_model():
    global _model, _feat_cols, _model_mode
    if _model is None:
        if os.path.exists(MODEL_PATH) and os.path.exists(FEAT_COL_PATH):
            _model     = joblib.load(MODEL_PATH)
            _feat_cols = joblib.load(FEAT_COL_PATH)
            _model_mode = "xgboost"
        else:
            _model = HeuristicModel()
            _feat_cols = [
                "url_length", "domain_length", "num_subdomains", "has_ip_in_url",
                "num_special_chars", "num_digits_in_domain", "digit_ratio",
                "tld_is_risky", "url_entropy", "has_https", "path_depth",
                "has_phish_keyword", "has_brand_keyword", "has_port_in_url",
                "url_has_encoded", "consonant_run", "num_dots",
            ]
            _model_mode = "heuristic_fallback"
    return _model, _feat_cols


def get_model_status() -> dict:
    _load_model()
    return {
        "mode": _model_mode,
        "model_path": MODEL_PATH,
        "model_exists": os.path.exists(MODEL_PATH),
        "feature_count": len(_feat_cols or []),
    }


# ── Lists ─────────────────────────────────────────────────────────────────────

# Domains that should always be trusted — never scored
WHITELIST: set = {
    "google.com", "github.com", "stackoverflow.com", "wikipedia.org",
    "microsoft.com", "apple.com", "amazon.com", "youtube.com",
    "anthropic.com", "claude.ai", "openai.com",
}

# Domains that should always be blocked — no override
BLACKLIST: set = set()

def _normalize_domain(domain: str) -> str:
    return domain.lower().strip().removeprefix("http://").removeprefix("https://").removeprefix("www.").split("/")[0]


def _load_custom_lists():
    if not os.path.exists(LISTS_PATH):
        return
    try:
        with open(LISTS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        WHITELIST.update(_normalize_domain(d) for d in data.get("whitelist", []))
        BLACKLIST.update(_normalize_domain(d) for d in data.get("blacklist", []))
    except Exception:
        pass


def _save_custom_lists():
    os.makedirs(os.path.dirname(LISTS_PATH), exist_ok=True)
    with open(LISTS_PATH, "w", encoding="utf-8") as f:
        json.dump({
            "whitelist": sorted(WHITELIST),
            "blacklist": sorted(BLACKLIST),
        }, f, indent=2)


def add_to_whitelist(domain: str):
    WHITELIST.add(_normalize_domain(domain))
    BLACKLIST.discard(_normalize_domain(domain))
    _save_custom_lists()


def add_to_blacklist(domain: str):
    BLACKLIST.add(_normalize_domain(domain))
    WHITELIST.discard(_normalize_domain(domain))
    _save_custom_lists()


_load_custom_lists()


# ── Helpers ───────────────────────────────────────────────────────────────────

def _get_domain(url: str) -> str:
    from urllib.parse import urlparse
    if not url.startswith(("http://", "https://")):
        url = "https://" + url
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def _ml_score(url_feats: dict, feat_cols: list, model) -> float:
    """Run XGBoost on URL features. Returns probability of malicious (0–1)."""
    X = pd.DataFrame([url_feats]).reindex(columns=feat_cols, fill_value=0).fillna(0)
    return float(model.predict_proba(X)[0][1])


def _score_to_trust(ml_prob: float) -> float:
    """Convert ML malicious probability to trust score (0=bad, 100=safe)."""
    return round(100.0 * (1.0 - ml_prob), 2)


def _trust_to_decision(score: float) -> tuple[Decision, str]:
    """Map trust score to a Decision + human-readable reason."""
    if score >= 80:
        return Decision.ALLOW,      "High trust score"
    elif score >= 50:
        return Decision.WARN,       "Moderate risk — proceed with caution"
    elif score >= 20:
        return Decision.BLOCK_SOFT, "High risk — blocked (you can override)"
    else:
        return Decision.BLOCK_HARD, "Very high risk — blocked"


# ── Enrichment adjustment ─────────────────────────────────────────────────────

def _adjust_with_enrichment(trust_score: float, net: dict) -> tuple[float, str]:
    """
    Adjust the ML trust score using live network signals.
    Returns (adjusted_score, adjustment_reason).

    Rules (applied in order, each caps at 0–100):
      - WHOIS confirms very new domain (<14 days) → heavy penalty
      - Domain age > 2 years → small boost (established site)
      - MX record exists → small boost (real organisation)
      - IP abuse score > 70 → heavy penalty
      - DNS doesn't resolve → hard floor of 10
    """
    reasons = []
    original = trust_score

    domain_age  = net.get("domain_age_days", -1)
    whois_ok    = net.get("whois_error", 1) == 0
    mx_exists   = net.get("mx_exists", 0)
    ip_abuse    = net.get("ip_abuse_score", -1)
    dns_ok      = net.get("dns_resolves", 0)
    ttl_low     = net.get("ttl_is_low", 0)

    # DNS doesn't resolve at all → almost certainly bad
    if not dns_ok:
        trust_score = min(trust_score, 15.0)
        reasons.append("domain does not resolve")

    # Very new domain — strongest enrichment signal
    if whois_ok and domain_age != -1:
        if domain_age < 7:
            trust_score *= 0.30
            reasons.append(f"domain only {domain_age}d old")
        elif domain_age < 30:
            trust_score *= 0.60
            reasons.append(f"domain only {domain_age}d old")
        elif domain_age > 730:
            trust_score = min(100, trust_score * 1.10)
            reasons.append(f"established domain ({domain_age//365}yr)")

    # MX record = real organisation (small positive signal)
    if mx_exists:
        trust_score = min(100, trust_score * 1.05)
        reasons.append("has MX record")

    # IP abuse score
    if ip_abuse > 70:
        trust_score *= 0.40
        reasons.append(f"IP abuse score {ip_abuse}")
    elif ip_abuse > 40:
        trust_score *= 0.75
        reasons.append(f"IP abuse score {ip_abuse}")

    # Fast-flux DNS (TTL < 300s)
    if ttl_low:
        trust_score *= 0.70
        reasons.append("fast-flux DNS TTL")

    trust_score = max(0.0, min(100.0, round(trust_score, 2)))
    reason_str  = "; ".join(reasons) if reasons else "enrichment ok"

    return trust_score, reason_str


# ── Main scoring function ─────────────────────────────────────────────────────

def score_url(
    url:      str,
    enrich:   bool = True,
    fast:     bool = False,
) -> TrustResult:
    """
    Score a URL and return a TrustResult with decision.

    Args:
        url:    Full URL or bare domain
        enrich: Run Pass 2 (WHOIS/DNS/IP) — set False for pure speed
        fast:   Skip enrichment even if score is ambiguous (alias for enrich=False)

    Returns:
        TrustResult with trust_score, decision, reason, latency
    """
    t0     = time.perf_counter()
    domain = _get_domain(url)

    # ── Hard rule: whitelist ──────────────────────────────────────────────────
    root = ".".join(domain.split(".")[-2:])   # strip subdomains for list check
    if root in WHITELIST or domain in WHITELIST:
        return TrustResult(
            url=url, domain=domain,
            trust_score=100.0, ml_score=0.0,
            decision=Decision.ALLOW,
            reason="Domain in whitelist",
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    # ── Hard rule: blacklist ──────────────────────────────────────────────────
    if root in BLACKLIST or domain in BLACKLIST:
        return TrustResult(
            url=url, domain=domain,
            trust_score=0.0, ml_score=1.0,
            decision=Decision.BLOCK_HARD,
            reason="Domain in blacklist",
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    # ── Pass 1: URL features + ML ─────────────────────────────────────────────
    model, feat_cols = _load_model()
    url_feats  = extract_url_features(url)
    ml_prob    = _ml_score(url_feats, feat_cols, model)
    trust      = _score_to_trust(ml_prob)

    # ── Hard rule: IP in URL + phish keyword ──────────────────────────────────
    if url_feats.get("has_ip_in_url") and url_feats.get("has_phish_keyword"):
        return TrustResult(
            url=url, domain=domain,
            trust_score=0.0, ml_score=ml_prob,
            decision=Decision.BLOCK_HARD,
            reason="IP address + phishing keyword — guaranteed malicious",
            url_features=url_feats,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    # ── Pass 2: Live enrichment (if not fast mode) ────────────────────────────
    net_feats   = {}
    enrich_note = ""
    did_enrich  = False

    if enrich and not fast:
        # Only enrich if score is in the ambiguous zone (20–85)
        # Clear safe (>85) and clear dangerous (<20) skip enrichment
        if 20 <= trust <= 85:
            try:
                whois = get_whois_features(domain)
                dns   = get_dns_features(domain)
                ip    = get_ip_features(domain)
                net_feats = {**whois, **dns, **ip}
                trust, enrich_note = _adjust_with_enrichment(trust, net_feats)
                did_enrich = True
            except Exception:
                pass  # enrichment failure → keep ML score unchanged

    # ── Hard rule: new domain + brand keyword ─────────────────────────────────
    domain_age = net_feats.get("domain_age_days", -1)
    whois_ok   = net_feats.get("whois_error", 1) == 0
    if (whois_ok and domain_age != -1 and domain_age < 14
            and url_feats.get("has_brand_keyword")):
        return TrustResult(
            url=url, domain=domain,
            trust_score=0.0, ml_score=ml_prob,
            decision=Decision.BLOCK_HARD,
            reason=f"New domain ({domain_age}d) with brand impersonation",
            enriched=did_enrich,
            url_features=url_feats,
            net_features=net_feats,
            latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        )

    # ── Final decision ────────────────────────────────────────────────────────
    decision, reason = _trust_to_decision(trust)
    if did_enrich and enrich_note and enrich_note != "enrichment ok":
        reason = f"{reason} ({enrich_note})"

    return TrustResult(
        url=url, domain=domain,
        trust_score=trust,
        ml_score=round(ml_prob, 4),
        decision=decision,
        reason=reason,
        enriched=did_enrich,
        url_features=url_feats,
        net_features=net_feats,
        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
    )


# ── Batch scorer ──────────────────────────────────────────────────────────────

def score_batch(urls: list, enrich: bool = False) -> list:
    """Score a list of URLs. Enrichment off by default for speed."""
    return [score_url(u, enrich=enrich) for u in urls]


# ── CLI smoke test ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_cases = [
        ("https://google.com",                    "whitelist"),
        ("https://github.com/torvalds/linux",      "whitelist"),
        ("https://paypa1-secure-login.xyz/verify", "PHISHING"),
        ("http://192.168.1.1/admin/login",         "IP + phish kw"),
        ("https://microsoft.verify-account.tk",    "brand + risky TLD"),
        ("https://claude.ai/chat",                 "safe"),
        ("http://xkqtbzmvp.top/payload.exe",       "DGA + risky TLD"),
    ]

    print("\n" + "=" * 70)
    print("  ZTM — Phase 4: Trust Engine  (fast mode, no enrichment)")
    print("=" * 70)

    for url, label in test_cases:
        result = score_url(url, enrich=False)
        print(f"\n  [{label}]")
        print(f"  {result}")

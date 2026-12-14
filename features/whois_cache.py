"""
ZTM — features/whois_cache.py
================================
WHOIS lookups with file-based caching.

Why caching matters:
  - WHOIS servers rate-limit you after ~50 queries/hour
  - Same domain appears hundreds of times in capture logs
  - Cache avoids re-querying the same domain repeatedly

Cache location: logs/whois_cache.json
Cache TTL:      7 days (WHOIS data doesn't change fast)

Signals extracted:
  domain_age_days, domain_is_new, registrar,
  whois_privacy_on, expiry_days, country
"""

import json
import os
import datetime
from typing import Optional

try:
    import whois
except ImportError:
    whois = None

# ── Config ────────────────────────────────────────────────────────────────────

CACHE_FILE = os.path.join(os.path.dirname(__file__), "..", "logs", "whois_cache.json")
CACHE_TTL_DAYS = 7

# Registrars known for hosting throwaway/malicious domains
SHADY_REGISTRARS = {
    "namecheap", "enom", "publicdomainregistry", "godaddy",
    "namesilo", "regway", "webnic",
}

PRIVACY_KEYWORDS = {"privacy", "redacted", "protected", "withheld", "whoisguard"}


# ── Cache helpers ─────────────────────────────────────────────────────────────

def _load_cache() -> dict:
    if not os.path.exists(CACHE_FILE):
        return {}
    try:
        with open(CACHE_FILE, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def _save_cache(cache: dict):
    os.makedirs(os.path.dirname(CACHE_FILE), exist_ok=True)
    with open(CACHE_FILE, "w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)


def _is_expired(entry: dict) -> bool:
    try:
        cached_at = datetime.datetime.fromisoformat(entry["cached_at"])
        return (datetime.datetime.utcnow() - cached_at).days > CACHE_TTL_DAYS
    except (KeyError, ValueError):
        return True


# ── WHOIS query ───────────────────────────────────────────────────────────────

def _parse_date(val) -> Optional[datetime.datetime]:
    """Normalise WHOIS date fields — they come back as datetime, list, or string."""
    if val is None:
        return None
    if isinstance(val, list):
        val = val[0]
    if isinstance(val, datetime.datetime):
        return val
    try:
        return datetime.datetime.fromisoformat(str(val))
    except ValueError:
        return None


def _query_whois(domain: str) -> dict:
    """
    Do a live WHOIS lookup and return a normalised feature dict.
    Falls back to safe defaults on any error.
    """
    defaults = {
        "domain_age_days":  -1,
        "domain_is_new":     1,
        "expiry_days":      -1,
        "registrar":        "unknown",
        "whois_privacy_on":  0,
        "country":          "unknown",
        "whois_error":       1,
    }

    if whois is None:
        defaults["whois_error"] = 2  # library missing
        return defaults

    try:
        w = whois.whois(domain)

        # ── Domain age ────────────────────────────────────────────────────────
        creation  = _parse_date(w.creation_date)
        now       = datetime.datetime.utcnow()

        if creation:
            # Some WHOIS dates are in the future due to timezone issues — clamp
            if creation > now:
                creation = now
            age_days = (now - creation).days
        else:
            age_days = -1

        # ── Expiry ────────────────────────────────────────────────────────────
        expiry = _parse_date(w.expiration_date)
        expiry_days = (expiry - now).days if expiry else -1

        # ── Registrar ─────────────────────────────────────────────────────────
        registrar = str(w.registrar or "unknown").lower()[:80]

        # ── Privacy check ─────────────────────────────────────────────────────
        emails = str(w.emails or "").lower()
        name   = str(w.name   or "").lower()
        org    = str(w.org    or "").lower()
        combined = emails + name + org + registrar
        privacy_on = int(any(kw in combined for kw in PRIVACY_KEYWORDS))

        # ── Country ───────────────────────────────────────────────────────────
        country = str(w.country or "unknown").upper()[:5]

        return {
            "domain_age_days":  age_days,
            "domain_is_new":    int(age_days != -1 and age_days < 30),
            "expiry_days":      expiry_days,
            "registrar":        registrar,
            "whois_privacy_on": privacy_on,
            "country":          country,
            "whois_error":      0,
        }

    except Exception as e:
        defaults["whois_error"] = 1
        return defaults


# ── Public API ────────────────────────────────────────────────────────────────

def get_whois_features(domain: str) -> dict:
    """
    Return WHOIS features for a domain, using cache when available.

    Usage:
        from features.whois_cache import get_whois_features
        f = get_whois_features("paypa1-login.xyz")
        print(f["domain_age_days"])   # e.g. 3
        print(f["domain_is_new"])     # 1
    """
    # Strip www. prefix before lookup
    domain = domain.lower().lstrip("www.").split("/")[0].split(":")[0]

    cache = _load_cache()

    # Cache hit
    if domain in cache and not _is_expired(cache[domain]):
        return {k: v for k, v in cache[domain].items() if k != "cached_at"}

    # Cache miss — do live lookup
    result = _query_whois(domain)
    result["cached_at"] = datetime.datetime.utcnow().isoformat()
    cache[domain] = result
    _save_cache(cache)

    return {k: v for k, v in result.items() if k != "cached_at"}


# ── Quick smoke test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_domains = [
        "google.com",
        "github.com",
        "paypa1-secure.xyz",
    ]

    for domain in test_domains:
        print(f"\nWHOIS: {domain}")
        features = get_whois_features(domain)
        for k, v in features.items():
            print(f"  {k:22s}: {v}")
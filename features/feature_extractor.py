"""
ZTM — features/feature_extractor.py
=====================================
Master orchestrator — combines all feature modules into
one flat dict per domain, then processes the full capture log.

Usage (single domain):
    python features/feature_extractor.py --domain paypa1-login.xyz

Usage (process full capture log):
    python features/feature_extractor.py --log logs/captured_requests.jsonl

Output:
    logs/features.csv      — one row per unique domain, ready for ML
    logs/features.jsonl    — same data in JSON format
"""

import json
import os
import sys
import csv
import argparse
import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from features.url_features  import extract_url_features
from features.whois_cache   import get_whois_features
from features.dns_features  import get_dns_features
from features.ip_reputation import get_ip_features

# ── Config ────────────────────────────────────────────────────────────────────

LOG_FILE      = os.path.join(os.path.dirname(__file__), "..", "logs", "captured_requests.jsonl")
OUT_CSV       = os.path.join(os.path.dirname(__file__), "..", "logs", "features.csv")
OUT_JSONL     = os.path.join(os.path.dirname(__file__), "..", "logs", "features.jsonl")

# How many domains to enrich in parallel (WHOIS + DNS + IP)
MAX_WORKERS   = 6


# ── Feature column order (matches ML training input) ─────────────────────────

FEATURE_COLS = [
    # URL features
    "url_length", "domain_length", "num_subdomains", "has_ip_in_url",
    "num_special_chars", "num_digits_in_domain", "digit_ratio",
    "tld_is_risky", "url_entropy", "has_https", "path_depth",
    "has_phish_keyword", "has_brand_keyword", "has_port_in_url",
    "url_has_encoded", "consonant_run", "num_dots",
    # WHOIS features
    "domain_age_days", "domain_is_new", "expiry_days",
    "whois_privacy_on", "whois_error",
    # DNS features
    "dns_resolves", "a_record_count", "mx_exists", "mx_count",
    "ns_count", "ns_risky", "txt_has_spf", "min_ttl", "ttl_is_low",
    # IP features
    "ip_resolved", "ip_is_datacenter", "ip_abuse_score", "ip_abuse_reports",
]

# Non-feature metadata columns (not fed to ML)
META_COLS = ["domain", "sld", "tld", "resolved_ip", "ip_country", "ip_isp",
             "registrar", "country", "extracted_at"]


# ── Core function ─────────────────────────────────────────────────────────────

def extract_all_features(domain: str, verbose: bool = False) -> dict:
    """
    Run all 4 feature modules on a domain and merge into one flat dict.

    Args:
        domain:  hostname or full URL  e.g. 'paypa1-login.xyz'
        verbose: print progress lines

    Returns:
        dict with all FEATURE_COLS + META_COLS filled in
    """
    if verbose:
        print(f"  Extracting: {domain}")

    features = {}

    # 1. URL features — instant, no network
    try:
        features.update(extract_url_features(domain))
    except Exception as e:
        if verbose:
            print(f"    [url] error: {e}")

    # 2. WHOIS — cached, ~1-2s on miss
    try:
        features.update(get_whois_features(domain))
    except Exception as e:
        features.update({"domain_age_days": -1, "domain_is_new": 1,
                         "expiry_days": -1, "whois_privacy_on": 0,
                         "whois_error": 1, "registrar": "unknown",
                         "country": "unknown"})
        if verbose:
            print(f"    [whois] error: {e}")

    # 3. DNS — ~0.5s per query
    try:
        features.update(get_dns_features(domain))
    except Exception as e:
        features.update({"dns_resolves": 0, "a_record_count": 0,
                         "mx_exists": 0, "mx_count": 0, "ns_count": 0,
                         "ns_risky": 0, "txt_has_spf": 0,
                         "min_ttl": -1, "ttl_is_low": 0})
        if verbose:
            print(f"    [dns] error: {e}")

    # 4. IP reputation — ~1s (free tier)
    try:
        features.update(get_ip_features(domain))
    except Exception as e:
        features.update({"ip_resolved": 0, "resolved_ip": "",
                         "ip_country": "unknown", "ip_isp": "unknown",
                         "ip_is_datacenter": 0, "ip_abuse_score": -1,
                         "ip_abuse_reports": -1})
        if verbose:
            print(f"    [ip] error: {e}")

    features["extracted_at"] = datetime.datetime.utcnow().isoformat() + "Z"

    # Ensure all expected cols exist (fill missing with -1)
    for col in FEATURE_COLS:
        features.setdefault(col, -1)

    return features


# ── Batch processor ───────────────────────────────────────────────────────────

def load_domains_from_log(log_path: str) -> list:
    """
    Read captured_requests.jsonl and return a deduplicated
    list of domains, skipping private IPs and empty entries.
    """
    domains = set()
    if not os.path.exists(log_path):
        print(f"[ERROR] Log file not found: {log_path}")
        return []

    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                domain = rec.get("domain", "")
                # Skip empty, IP-only, and obviously internal entries
                if domain and not domain.replace(".", "").isdigit():
                    domains.add(domain.lower())
            except json.JSONDecodeError:
                continue

    return sorted(domains)


def process_log(log_path: str = LOG_FILE, verbose: bool = True) -> list:
    """
    Process all unique domains from a capture log.
    Uses thread pool for parallel enrichment.

    Returns list of feature dicts.
    """
    domains = load_domains_from_log(log_path)
    if not domains:
        print("[WARN] No domains found in log.")
        return []

    print(f"\n[ZTM] Processing {len(domains)} unique domains...")
    print(f"      Log   : {log_path}")
    print(f"      Output: {OUT_CSV}\n")

    results = []

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        futures = {pool.submit(extract_all_features, d, verbose): d for d in domains}
        for i, future in enumerate(as_completed(futures), 1):
            domain = futures[future]
            try:
                feat = future.result()
                results.append(feat)
                # Quick risk summary for terminal
                risk_score = sum([
                int(bool(feat.get("tld_is_risky"))),
                int(bool(feat.get("has_phish_keyword"))),
                int(bool(feat.get("has_brand_keyword"))),
                int(bool(feat.get("domain_is_new") and feat.get("whois_error") == 0)),
                int(feat.get("ip_abuse_score", -1) > 50),
                int(bool(feat.get("consonant_run", 0) > 4)),
            ])
                risk = "RISKY" if risk_score >= 2 else "ok"
                print(f"  [{i:3d}/{len(domains)}] {risk:5s}  {domain}")
            except Exception as e:
                print(f"  [ERR] {domain}: {e}")

    save_results(results)
    return results


def save_results(results: list):
    """Save feature dicts to CSV and JSONL."""
    if not results:
        return

    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    all_cols = META_COLS + FEATURE_COLS

    # CSV
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)

    # JSONL
    with open(OUT_JSONL, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")

    print(f"\n[ZTM] Saved {len(results)} rows → {OUT_CSV}")


# ── CLI ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ZTM Feature Extractor")
    parser.add_argument("--domain", help="Score a single domain")
    parser.add_argument("--log",    help="Process capture log file",
                        default=LOG_FILE)
    parser.add_argument("--quiet",  action="store_true")
    args = parser.parse_args()

    if args.domain:
        # Single domain mode
        print(f"\nExtracting features for: {args.domain}\n")
        features = extract_all_features(args.domain, verbose=not args.quiet)
        print("\n── Feature Vector ─────────────────────────────")
        for col in FEATURE_COLS:
            val = features.get(col, "?")
            flag = " ← RISKY" if (
                (col == "tld_is_risky"      and val == 1) or
                (col == "has_phish_keyword" and val == 1) or
                (col == "has_brand_keyword" and val == 1) or
                (col == "domain_is_new"     and val == 1) or
                (col == "ip_abuse_score"    and isinstance(val, (int,float)) and val > 50) or
                (col == "consonant_run"     and isinstance(val, (int,float)) and val > 4)
            ) else ""
            print(f"  {col:28s}: {val}{flag}")
    else:
        # Batch mode
        process_log(log_path=args.log, verbose=not args.quiet)
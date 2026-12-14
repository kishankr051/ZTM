"""
ZTM — features/dns_features.py
================================
Analyse DNS records for a domain.

Why DNS signals matter:
  - Legit domains have MX records (they send email)
  - Phishing domains often have NO MX records
  - Very low TTL = domain is rotated frequently (bad sign)
  - Single NS record = cheap throwaway setup
  - NS hosted on free/bulletproof providers = red flag

Signals extracted:
  dns_resolves, a_record_count, mx_exists,
  mx_count, ns_count, min_ttl, txt_has_spf
"""

import socket
from typing import Optional

try:
    import dns.resolver
    import dns.exception
    DNS_AVAILABLE = True
except ImportError:
    DNS_AVAILABLE = False


# ── NS providers associated with bulletproof/free hosting ────────────────────
RISKY_NS_PROVIDERS = {
    "he.net", "afraid.org", "freedns", "dnspod",
    "cloudns", "namecheap", "dynu",
}


def _resolve(domain: str, record_type: str) -> list:
    """
    Resolve a DNS record type. Returns list of string answers.
    Returns [] on NXDOMAIN, timeout, or any error.
    """
    if not DNS_AVAILABLE:
        return []
    try:
        answers = dns.resolver.resolve(domain, record_type, lifetime=5.0)
        return [str(r) for r in answers]
    except (dns.exception.DNSException, Exception):
        return []


def _get_ttl(domain: str, record_type: str = "A") -> int:
    """Return TTL of first answer, or -1 on failure."""
    if not DNS_AVAILABLE:
        return -1
    try:
        answers = dns.resolver.resolve(domain, record_type, lifetime=5.0)
        return answers.rrset.ttl if answers.rrset else -1
    except Exception:
        return -1


def get_dns_features(domain: str) -> dict:
    """
    Query DNS records and return feature dict.

    Key signals:
      dns_resolves      — domain exists at all
      mx_exists         — has mail server (legit domains do)
      ns_count          — number of nameservers (1 = bare minimum)
      min_ttl           — very low (<300s) suggests fast-flux network
      txt_has_spf       — has SPF record (legit domains usually do)
    """
    domain = domain.lower().lstrip("www.").split("/")[0].split(":")[0]

    # ── A records ─────────────────────────────────────────────────────────────
    a_records   = _resolve(domain, "A")
    dns_resolves = int(len(a_records) > 0)
    a_count      = len(a_records)

    # Fallback: use socket if dnspython not available
    if not dns_resolves:
        try:
            socket.gethostbyname(domain)
            dns_resolves = 1
            a_count      = 1
        except socket.gaierror:
            pass

    # ── MX records ────────────────────────────────────────────────────────────
    mx_records = _resolve(domain, "MX")
    mx_exists  = int(len(mx_records) > 0)
    mx_count   = len(mx_records)

    # ── NS records ────────────────────────────────────────────────────────────
    ns_records = _resolve(domain, "NS")
    ns_count   = len(ns_records)

    # Check if NS is hosted on risky providers
    ns_risky = 0
    for ns in ns_records:
        ns_lower = ns.lower()
        if any(p in ns_lower for p in RISKY_NS_PROVIDERS):
            ns_risky = 1
            break

    # ── TXT / SPF ─────────────────────────────────────────────────────────────
    txt_records = _resolve(domain, "TXT")
    txt_has_spf = int(any("v=spf1" in r.lower() for r in txt_records))

    # ── TTL ───────────────────────────────────────────────────────────────────
    min_ttl    = _get_ttl(domain, "A")
    ttl_is_low = int(0 < min_ttl < 300)  # fast-flux indicator

    return {
        "dns_resolves":   dns_resolves,
        "a_record_count": a_count,
        "mx_exists":      mx_exists,
        "mx_count":       mx_count,
        "ns_count":       ns_count,
        "ns_risky":       ns_risky,
        "txt_has_spf":    txt_has_spf,
        "min_ttl":        min_ttl,
        "ttl_is_low":     ttl_is_low,
    }


# ── Quick smoke test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    domains = ["google.com", "github.com", "claude.ai"]
    for d in domains:
        print(f"\nDNS: {d}")
        f = get_dns_features(d)
        for k, v in f.items():
            print(f"  {k:18s}: {v}")
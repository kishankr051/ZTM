"""
ZTM — features/ip_reputation.py
================================
Resolve domain → IP, then check reputation.

Two modes:
  1. Free mode  — ip-api.com for geolocation (no key needed)
  2. Full mode  — AbuseIPDB for abuse score (free API key needed)

Get a free AbuseIPDB key at: https://www.abuseipdb.com/register
Then add to your .env file:  ABUSEIPDB_KEY=your_key_here

Signals extracted:
  ip_resolved, resolved_ip, ip_country, ip_is_datacenter,
  ip_abuse_score, ip_abuse_reports, ip_isp
"""

import os
import socket
import requests
from dotenv import load_dotenv

load_dotenv()

ABUSEIPDB_KEY = os.getenv("ABUSEIPDB_KEY", "")

# Request timeout in seconds — keep short, we're in the hot path
TIMEOUT = 4

# ISP names that suggest datacenter/VPS hosting
DATACENTER_ISPS = {
    "amazon", "aws", "digitalocean", "linode", "vultr",
    "hetzner", "ovh", "contabo", "cloudflare", "fastly",
    "choopa", "choopaltd", "m247", "serverius", "combahton",
}


def _resolve_ip(domain: str) -> str:
    """Resolve domain to IP. Returns empty string on failure."""
    try:
        return socket.gethostbyname(domain)
    except socket.gaierror:
        return ""


def _geoip_free(ip: str) -> dict:
    """
    Free geolocation via ip-api.com
    No API key needed. Rate limit: 45 requests/minute.
    """
    try:
        resp = requests.get(
            f"http://ip-api.com/json/{ip}",
            params={"fields": "status,country,isp,org,hosting"},
            timeout=TIMEOUT,
        )
        data = resp.json()
        if data.get("status") != "success":
            return {}

        isp = (data.get("isp") or "").lower()
        org = (data.get("org") or "").lower()
        combined = isp + " " + org

        is_datacenter = int(
            data.get("hosting", False) or
            any(dc in combined for dc in DATACENTER_ISPS)
        )

        return {
            "ip_country":       data.get("country", "unknown"),
            "ip_isp":           data.get("isp", "unknown")[:60],
            "ip_is_datacenter": is_datacenter,
        }
    except Exception:
        return {}


def _abuseipdb(ip: str) -> dict:
    """
    AbuseIPDB lookup — returns abuse confidence score 0-100.
    Requires ABUSEIPDB_KEY in .env
    """
    if not ABUSEIPDB_KEY:
        return {"ip_abuse_score": -1, "ip_abuse_reports": -1}
    try:
        resp = requests.get(
            "https://api.abuseipdb.com/api/v2/check",
            params={"ipAddress": ip, "maxAgeInDays": 90},
            headers={"Key": ABUSEIPDB_KEY, "Accept": "application/json"},
            timeout=TIMEOUT,
        )
        data = resp.json().get("data", {})
        return {
            "ip_abuse_score":   data.get("abuseConfidenceScore", -1),
            "ip_abuse_reports": data.get("totalReports", -1),
        }
    except Exception:
        return {"ip_abuse_score": -1, "ip_abuse_reports": -1}


def get_ip_features(domain: str) -> dict:
    """
    Resolve domain and return IP reputation features.

    Usage:
        from features.ip_reputation import get_ip_features
        f = get_ip_features("paypa1-login.xyz")
        print(f["ip_abuse_score"])    # e.g. 87
        print(f["ip_is_datacenter"])  # 1
    """
    domain = domain.lower().lstrip("www.").split("/")[0].split(":")[0]

    ip = _resolve_ip(domain)
    if not ip:
        return {
            "resolved_ip":      "",
            "ip_resolved":       0,
            "ip_country":       "unknown",
            "ip_isp":           "unknown",
            "ip_is_datacenter":  0,
            "ip_abuse_score":   -1,
            "ip_abuse_reports": -1,
        }

    result = {"resolved_ip": ip, "ip_resolved": 1}
    result.update(_geoip_free(ip))
    result.update(_abuseipdb(ip))

    # Fill missing keys with defaults
    result.setdefault("ip_country",       "unknown")
    result.setdefault("ip_isp",           "unknown")
    result.setdefault("ip_is_datacenter",  0)
    result.setdefault("ip_abuse_score",   -1)
    result.setdefault("ip_abuse_reports", -1)

    return result


# ── Quick smoke test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    domains = ["google.com", "github.com", "claude.ai"]
    for d in domains:
        print(f"\nIP reputation: {d}")
        f = get_ip_features(d)
        for k, v in f.items():
            print(f"  {k:22s}: {v}")
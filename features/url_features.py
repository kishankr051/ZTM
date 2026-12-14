"""
ZTM — features/url_features.py
================================
Extract signals purely from the URL/domain string.
NO network calls — instant, works offline.

Signals extracted:
  url_length, domain_length, num_subdomains, has_ip_in_url,
  num_special_chars, num_digits_in_domain, tld_is_risky,
  url_entropy, has_https, path_depth, has_phish_keyword,
  has_brand_keyword, has_port_in_url, url_has_encoded_chars,
  consecutive_consonants, digit_ratio
"""

import re
import math
from urllib.parse import urlparse
import tldextract

# ── Lookup tables ─────────────────────────────────────────────────────────────

RISKY_TLDS = {
    "xyz", "tk", "ml", "ga", "cf", "gq", "top", "click",
    "link", "work", "date", "racing", "download", "stream",
    "gdn", "loan", "win", "bid", "accountant", "faith",
    "review", "trade", "webcam", "zip", "mov",
}

PHISH_KEYWORDS = {
    "login", "signin", "sign-in", "account", "secure", "verify",
    "banking", "update", "confirm", "password", "credential",
    "recover", "unlock", "suspend", "limited", "unusual",
    "validate", "authorize", "activation", "verification",
}

BRAND_KEYWORDS = {
    "paypal", "google", "amazon", "apple", "microsoft", "facebook",
    "instagram", "netflix", "spotify", "twitter", "linkedin",
    "whatsapp", "telegram", "binance", "coinbase", "metamask",
    "wellsfargo", "chase", "barclays", "hsbc", "citibank",
    "dropbox", "onedrive", "icloud", "gmail", "outlook",
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def shannon_entropy(text: str) -> float:
    """
    Measure randomness of a string (0=uniform, ~3.5=random).
    Legitimate domains: 'google' ≈ 2.25
    DGA domains:        'xkqtbzmvp' ≈ 3.17
    """
    if not text:
        return 0.0
    freq = {}
    for ch in text:
        freq[ch] = freq.get(ch, 0) + 1
    n = len(text)
    return -sum((c / n) * math.log2(c / n) for c in freq.values())


def longest_consonant_run(text: str) -> int:
    """
    Count the longest consecutive consonant sequence.
    'xkqtbz' = 6 — a strong DGA indicator.
    'google' = 2 (gg) — normal.
    """
    vowels = set("aeiou")
    max_run = run = 0
    for ch in text.lower():
        if ch.isalpha() and ch not in vowels:
            run += 1
            max_run = max(max_run, run)
        else:
            run = 0
    return max_run


# ── Main extractor ────────────────────────────────────────────────────────────

def extract_url_features(url: str) -> dict:
    """
    Extract all URL-based features from a raw URL string.
    Input can be a full URL (https://...) or just a domain name.
    Returns a flat dict of numeric/boolean features.
    """
    # Normalise — if no scheme, add one so urlparse works correctly
    if not url.startswith(("http://", "https://")):
        url = "https://" + url

    parsed  = urlparse(url)
    ext     = tldextract.extract(url)

    domain      = parsed.netloc.lower().lstrip("www.")
    subdomain   = ext.subdomain
    sld         = ext.domain          # second-level domain e.g. 'google'
    tld         = ext.suffix          # top-level domain e.g. 'com'
    path        = parsed.path
    full_url    = url.lower()

    # ── URL-level features ────────────────────────────────────────────────────
    url_length          = len(url)
    domain_length       = len(domain)

    # Count subdomains (dots in subdomain part)
    num_subdomains      = len(subdomain.split(".")) if subdomain else 0

    # IP address in the host field  e.g. http://192.168.1.1/
    has_ip_in_url       = int(bool(re.fullmatch(r"\d{1,3}(\.\d{1,3}){3}", parsed.hostname or "")))

    # Special chars that appear in crafted phishing URLs
    num_special_chars   = sum(full_url.count(c) for c in "@-_%=~")

    # Digits in the SLD (paypa1, g00gle)
    num_digits_in_domain = sum(ch.isdigit() for ch in sld)
    digit_ratio          = num_digits_in_domain / max(len(sld), 1)

    # TLD risk
    tld_is_risky        = int(tld.lower() in RISKY_TLDS)

    # Entropy of SLD
    url_entropy         = round(shannon_entropy(sld), 4)

    # HTTPS
    has_https           = int(parsed.scheme == "https")

    # Path depth
    path_depth          = path.count("/")

    # Phishing / brand keywords anywhere in URL
    has_phish_keyword   = int(any(kw in full_url for kw in PHISH_KEYWORDS))
    has_brand_keyword   = int(any(kw in full_url for kw in BRAND_KEYWORDS) and
                          not any(sld == kw  for kw in BRAND_KEYWORDS))

    # Explicit port in URL  e.g. http://site.com:8080/
    has_port_in_url     = int(parsed.port is not None)

    # URL-encoded characters  %20, %2F, etc.
    url_has_encoded     = int("%" in url)

    # Longest consonant run in SLD — DGA detection
    consonant_run       = longest_consonant_run(sld)

    # Number of dots in full domain
    num_dots            = domain.count(".")

    return {
        # raw values (useful for debugging)
        "domain":               domain,
        "sld":                  sld,
        "tld":                  tld,
        # numeric features
        "url_length":           url_length,
        "domain_length":        domain_length,
        "num_subdomains":       num_subdomains,
        "has_ip_in_url":        has_ip_in_url,
        "num_special_chars":    num_special_chars,
        "num_digits_in_domain": num_digits_in_domain,
        "digit_ratio":          round(digit_ratio, 4),
        "tld_is_risky":         tld_is_risky,
        "url_entropy":          url_entropy,
        "has_https":            has_https,
        "path_depth":           path_depth,
        "has_phish_keyword":    has_phish_keyword,
        "has_brand_keyword":    has_brand_keyword,
        "has_port_in_url":      has_port_in_url,
        "url_has_encoded":      url_has_encoded,
        "consonant_run":        consonant_run,
        "num_dots":             num_dots,
    }


# ── Quick smoke test ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    test_cases = [
        ("https://google.com",                       "safe"),
        ("https://paypa1-secure-login.xyz/verify",   "PHISHING"),
        ("http://192.168.1.1/admin",                 "IP-based"),
        ("https://accounts.google.com",              "safe subdomain"),
        ("http://xkqtbzmvp.tk/payload",              "DGA + risky TLD"),
    ]

    for url, label in test_cases:
        f = extract_url_features(url)
        print(f"\n[{label}] {url}")
        print(f"  entropy={f['url_entropy']}  risky_tld={f['tld_is_risky']}"
              f"  phish_kw={f['has_phish_keyword']}  brand_kw={f['has_brand_keyword']}"
              f"  consonants={f['consonant_run']}  digits={f['num_digits_in_domain']}")
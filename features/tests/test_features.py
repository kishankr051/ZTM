"""
ZTM — features/tests/test_features.py
========================================
Unit tests for all Phase 2 feature modules.
No network calls — all external I/O is mocked.

Run:
    python -m pytest features/tests/test_features.py -v
"""

import sys, os, json, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from features.url_features import extract_url_features, shannon_entropy, longest_consonant_run


# ══════════════════════════════════════════════════════════════
#  URL FEATURES
# ══════════════════════════════════════════════════════════════

class TestURLFeatures:

    def test_safe_domain_low_risk(self):
        f = extract_url_features("https://google.com")
        assert f["tld_is_risky"]      == 0
        assert f["has_phish_keyword"] == 0
        assert f["has_brand_keyword"] == 0
        assert f["has_ip_in_url"]     == 0
        assert f["has_https"]         == 1

    def test_phishing_url_flagged(self):
        f = extract_url_features("http://paypa1-secure-login.xyz/verify/account")
        assert f["tld_is_risky"]      == 1   # .xyz is risky
        assert f["has_phish_keyword"] == 1   # 'login', 'verify'
        assert f["has_https"]         == 0   # http only
        assert f["num_digits_in_domain"] >= 1  # paypa1

    def test_brand_keyword_in_subdomain(self):
        # paypal keyword in a suspicious domain
        f = extract_url_features("https://paypal.verify-secure.tk/signin")
        assert f["has_phish_keyword"] == 1

    def test_ip_in_url_detected(self):
        f = extract_url_features("http://192.168.1.1/admin")
        assert f["has_ip_in_url"] == 1

    def test_encoded_chars_detected(self):
        f = extract_url_features("https://example.com/path%20with%20spaces")
        assert f["url_has_encoded"] == 1

    def test_http_no_https(self):
        f = extract_url_features("http://example.com")
        assert f["has_https"] == 0

    def test_url_length_correct(self):
        url = "https://google.com"
        f = extract_url_features(url)
        assert f["url_length"] == len(url)

    def test_path_depth(self):
        f = extract_url_features("https://example.com/a/b/c/d")
        assert f["path_depth"] == 4

    def test_multiple_subdomains(self):
        f = extract_url_features("https://mail.accounts.google.com")
        assert f["num_subdomains"] >= 1

    def test_risky_tld_list(self):
        risky_urls = [
            "http://site.tk", "http://site.ml", "http://site.xyz",
            "http://site.top", "http://site.gq",
        ]
        for url in risky_urls:
            assert extract_url_features(url)["tld_is_risky"] == 1, f"Expected risky: {url}"

    def test_safe_tld_not_flagged(self):
        for url in ["https://example.com", "https://example.org", "https://example.net"]:
            assert extract_url_features(url)["tld_is_risky"] == 0

    def test_domain_without_scheme(self):
        # Should not crash when given just a hostname
        f = extract_url_features("paypa1-login.xyz")
        assert "url_entropy" in f
        assert f["tld_is_risky"] == 1

    def test_digit_ratio(self):
        f = extract_url_features("https://p4yp4l.com")
        assert f["digit_ratio"] > 0
        assert f["num_digits_in_domain"] >= 2

    def test_special_chars_counted(self):
        f = extract_url_features("https://exam-ple.com/path?user=admin@site")
        assert f["num_special_chars"] > 0


# ══════════════════════════════════════════════════════════════
#  ENTROPY & CONSONANT RUN HELPERS
# ══════════════════════════════════════════════════════════════

class TestHelpers:

    def test_entropy_uniform_string(self):
        # "aaaa" has zero entropy — all same character
        assert shannon_entropy("aaaa") == 0.0

    def test_entropy_random_is_higher_than_real_domain(self):
        real_domain  = shannon_entropy("google")
        dga_domain   = shannon_entropy("xkqtbzmvp")
        assert dga_domain > real_domain

    def test_entropy_empty_string(self):
        assert shannon_entropy("") == 0.0

    def test_consonant_run_normal(self):
        # 'google' has 'gl' = 2 max consonant run
        assert longest_consonant_run("google") == 2

    def test_consonant_run_dga(self):
        # 'xkqtbz' is all consonants = 6
        assert longest_consonant_run("xkqtbzmvp") >= 6

    def test_consonant_run_all_vowels(self):
        assert longest_consonant_run("aeiou") == 0


# ══════════════════════════════════════════════════════════════
#  FEATURE EXTRACTOR INTEGRATION (no network)
# ══════════════════════════════════════════════════════════════

class TestFeatureExtractorIntegration:

    def test_extract_all_features_returns_all_cols(self, monkeypatch):
        """extract_all_features should return all expected feature columns."""
        import features.feature_extractor as fe

        # Mock network-dependent modules
        monkeypatch.setattr("features.whois_cache.get_whois_features",
                            lambda d: {"domain_age_days": 500, "domain_is_new": 0,
                                       "expiry_days": 300, "whois_privacy_on": 0,
                                       "whois_error": 0, "registrar": "test",
                                       "country": "US"})
        monkeypatch.setattr("features.dns_features.get_dns_features",
                            lambda d: {"dns_resolves": 1, "a_record_count": 1,
                                       "mx_exists": 1, "mx_count": 2, "ns_count": 4,
                                       "ns_risky": 0, "txt_has_spf": 1,
                                       "min_ttl": 300, "ttl_is_low": 0})
        monkeypatch.setattr("features.ip_reputation.get_ip_features",
                            lambda d: {"ip_resolved": 1, "resolved_ip": "1.2.3.4",
                                       "ip_country": "US", "ip_isp": "Google LLC",
                                       "ip_is_datacenter": 0, "ip_abuse_score": 0,
                                       "ip_abuse_reports": 0})

        result = fe.extract_all_features("google.com")

        for col in fe.FEATURE_COLS:
            assert col in result, f"Missing feature column: {col}"

    def test_extract_all_features_no_crash_on_bad_domain(self, monkeypatch):
        """Should not raise even when all network calls fail."""
        import features.feature_extractor as fe

        monkeypatch.setattr("features.whois_cache.get_whois_features",
                            lambda d: (_ for _ in ()).throw(Exception("WHOIS failed")))
        monkeypatch.setattr("features.dns_features.get_dns_features",
                            lambda d: (_ for _ in ()).throw(Exception("DNS failed")))
        monkeypatch.setattr("features.ip_reputation.get_ip_features",
                            lambda d: (_ for _ in ()).throw(Exception("IP failed")))

        # Should not raise
        result = fe.extract_all_features("totally-fake-xyz-123.tk")
        assert isinstance(result, dict)

    def test_load_domains_from_log(self, tmp_path):
        """load_domains_from_log should parse JSONL and deduplicate."""
        import features.feature_extractor as fe

        log_file = tmp_path / "capture.jsonl"
        records = [
            {"type": "dns_query", "domain": "google.com"},
            {"type": "dns_query", "domain": "github.com"},
            {"type": "dns_query", "domain": "google.com"},   # duplicate
            {"type": "dns_query", "domain": "evil.tk"},
        ]
        log_file.write_text("\n".join(json.dumps(r) for r in records))

        domains = fe.load_domains_from_log(str(log_file))
        assert len(domains) == 3                   # deduplicated
        assert "google.com" in domains
        assert "github.com" in domains
        assert "evil.tk"    in domains

    def test_load_domains_skips_ip_only(self, tmp_path):
        """Pure IP entries should not appear in domain list."""
        import features.feature_extractor as fe

        log_file = tmp_path / "capture.jsonl"
        records = [
            {"type": "tcp_connect", "dst_ip": "8.8.8.8"},   # no domain
            {"type": "dns_query",   "domain": ""},            # empty
            {"type": "dns_query",   "domain": "real-site.com"},
        ]
        log_file.write_text("\n".join(json.dumps(r) for r in records))

        domains = fe.load_domains_from_log(str(log_file))
        assert domains == ["real-site.com"]
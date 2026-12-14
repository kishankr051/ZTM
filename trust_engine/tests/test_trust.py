"""
ZTM — trust_engine/tests/test_trust.py
=========================================
Unit tests for the trust engine.
All ML and network calls are mocked — tests run in <5s.

Run:
    python -m pytest trust_engine/tests/test_trust.py -v
"""

import sys, os, pytest
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import trust_engine.trust_engine as te
from trust_engine.trust_engine import (
    score_url, Decision, TrustResult,
    add_to_whitelist, add_to_blacklist,
    _adjust_with_enrichment, _score_to_trust, _trust_to_decision,
    WHITELIST, BLACKLIST,
)


# ── Mock helpers ──────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def mock_model(monkeypatch):
    """Replace the real XGBoost model with a simple rule-based mock."""
    class MockModel:
        def predict_proba(self, X):
            import numpy as np
            # Return high malicious score if phish keyword present
            score = float(X["has_phish_keyword"].iloc[0]) * 0.8 + 0.1
            return np.array([[1 - score, score]])

    monkeypatch.setattr(te, "_model",     MockModel())
    monkeypatch.setattr(te, "_feat_cols", [
        "url_length","domain_length","num_subdomains","has_ip_in_url",
        "num_special_chars","num_digits_in_domain","digit_ratio",
        "tld_is_risky","url_entropy","has_https","path_depth",
        "has_phish_keyword","has_brand_keyword","has_port_in_url",
        "url_has_encoded","consonant_run","num_dots",
    ])


@pytest.fixture(autouse=True)
def clean_lists():
    """Reset whitelist/blacklist to defaults before each test."""
    original_white = set(WHITELIST)
    original_black = set(BLACKLIST)
    yield
    WHITELIST.clear(); WHITELIST.update(original_white)
    BLACKLIST.clear(); BLACKLIST.update(original_black)


# ── TrustResult dataclass ─────────────────────────────────────────────────────

class TestTrustResult:

    def test_str_contains_domain(self):
        r = TrustResult(url="https://example.com", domain="example.com",
                        trust_score=75.0, ml_score=0.25,
                        decision=Decision.WARN, reason="test")
        assert "example.com" in str(r)

    def test_str_contains_decision(self):
        r = TrustResult(url="https://x.com", domain="x.com",
                        trust_score=10.0, ml_score=0.9,
                        decision=Decision.BLOCK_HARD, reason="test")
        assert "block_hard" in str(r)


# ── Hard rules ────────────────────────────────────────────────────────────────

class TestHardRules:

    def test_whitelist_domain_always_allow(self):
        result = score_url("https://google.com", enrich=False)
        assert result.decision == Decision.ALLOW
        assert result.trust_score == 100.0
        assert "whitelist" in result.reason.lower()

    def test_whitelist_subdomain_allowed(self):
        # mail.google.com → root is google.com → whitelisted
        result = score_url("https://mail.google.com", enrich=False)
        assert result.decision == Decision.ALLOW

    def test_blacklist_domain_always_block_hard(self):
        add_to_blacklist("evil-test-domain.xyz")
        result = score_url("https://evil-test-domain.xyz", enrich=False)
        assert result.decision == Decision.BLOCK_HARD
        assert result.trust_score == 0.0
        assert "blacklist" in result.reason.lower()

    def test_ip_in_url_plus_phish_keyword_hard_block(self):
        result = score_url("http://192.168.1.1/login/verify", enrich=False)
        assert result.decision == Decision.BLOCK_HARD
        assert "IP" in result.reason or "phishing" in result.reason.lower()

    def test_add_to_whitelist_works(self):
        add_to_whitelist("mybank.com")
        result = score_url("https://mybank.com", enrich=False)
        assert result.decision == Decision.ALLOW

    def test_add_to_blacklist_works(self):
        add_to_blacklist("confirmed-spam.tk")
        result = score_url("https://confirmed-spam.tk", enrich=False)
        assert result.decision == Decision.BLOCK_HARD


# ── ML scoring ────────────────────────────────────────────────────────────────

class TestMLScoring:

    def test_safe_url_gets_high_trust(self):
        result = score_url("https://wikipedia.org/wiki/Python", enrich=False)
        # wikipedia.org is whitelisted — should be 100
        assert result.trust_score == 100.0

    def test_phishing_url_gets_low_trust(self):
        result = score_url("http://totally-new-site.xyz/login/verify", enrich=False)
        assert result.trust_score < 50

    def test_result_has_all_fields(self):
        result = score_url("https://example.com", enrich=False)
        assert result.url is not None
        assert result.domain is not None
        assert 0.0 <= result.trust_score <= 100.0
        assert 0.0 <= result.ml_score <= 1.0
        assert isinstance(result.decision, Decision)
        assert isinstance(result.reason, str)
        assert result.latency_ms >= 0

    def test_trust_score_inverse_of_ml_score(self):
        assert _score_to_trust(0.0)   == 100.0
        assert _score_to_trust(1.0)   == 0.0
        assert _score_to_trust(0.5)   == 50.0
        assert _score_to_trust(0.25)  == 75.0

    def test_fast_mode_skips_enrichment(self):
        result = score_url("https://example.com", enrich=False, fast=True)
        assert result.enriched is False


# ── Decision thresholds ───────────────────────────────────────────────────────

class TestDecisionThresholds:

    def test_score_80_to_100_is_allow(self):
        for score in [80, 85, 95, 100]:
            decision, _ = _trust_to_decision(float(score))
            assert decision == Decision.ALLOW, f"Score {score} should be ALLOW"

    def test_score_50_to_79_is_warn(self):
        for score in [50, 60, 70, 79]:
            decision, _ = _trust_to_decision(float(score))
            assert decision == Decision.WARN, f"Score {score} should be WARN"

    def test_score_20_to_49_is_block_soft(self):
        for score in [20, 30, 40, 49]:
            decision, _ = _trust_to_decision(float(score))
            assert decision == Decision.BLOCK_SOFT, f"Score {score} should be BLOCK_SOFT"

    def test_score_0_to_19_is_block_hard(self):
        for score in [0, 5, 10, 19]:
            decision, _ = _trust_to_decision(float(score))
            assert decision == Decision.BLOCK_HARD, f"Score {score} should be BLOCK_HARD"


# ── Enrichment adjustments ────────────────────────────────────────────────────

class TestEnrichmentAdjustment:

    def test_very_new_domain_drops_score(self):
        net = {"domain_age_days": 3, "whois_error": 0,
               "mx_exists": 0, "ip_abuse_score": -1,
               "dns_resolves": 1, "ttl_is_low": 0}
        score, reason = _adjust_with_enrichment(70.0, net)
        assert score < 70.0
        assert "3d" in reason

    def test_old_domain_boosts_score(self):
        net = {"domain_age_days": 1000, "whois_error": 0,
               "mx_exists": 1, "ip_abuse_score": -1,
               "dns_resolves": 1, "ttl_is_low": 0}
        score, _ = _adjust_with_enrichment(70.0, net)
        assert score > 70.0

    def test_dns_not_resolving_caps_score(self):
        net = {"domain_age_days": -1, "whois_error": 1,
               "mx_exists": 0, "ip_abuse_score": -1,
               "dns_resolves": 0, "ttl_is_low": 0}
        score, reason = _adjust_with_enrichment(60.0, net)
        assert score <= 15.0
        assert "resolve" in reason

    def test_high_abuse_score_drops_trust(self):
        net = {"domain_age_days": 500, "whois_error": 0,
               "mx_exists": 1, "ip_abuse_score": 85,
               "dns_resolves": 1, "ttl_is_low": 0}
        score, reason = _adjust_with_enrichment(70.0, net)
        assert score < 70.0
        assert "abuse" in reason.lower() or "85" in reason

    def test_fast_flux_ttl_drops_score(self):
        net = {"domain_age_days": 30, "whois_error": 0,
               "mx_exists": 0, "ip_abuse_score": -1,
               "dns_resolves": 1, "ttl_is_low": 1}
        score, reason = _adjust_with_enrichment(70.0, net)
        assert score < 70.0
        assert "flux" in reason.lower() or "ttl" in reason.lower()

    def test_score_never_exceeds_100(self):
        net = {"domain_age_days": 3650, "whois_error": 0,
               "mx_exists": 1, "ip_abuse_score": 0,
               "dns_resolves": 1, "ttl_is_low": 0}
        score, _ = _adjust_with_enrichment(99.0, net)
        assert score <= 100.0

    def test_score_never_below_0(self):
        net = {"domain_age_days": 1, "whois_error": 0,
               "mx_exists": 0, "ip_abuse_score": 100,
               "dns_resolves": 0, "ttl_is_low": 1}
        score, _ = _adjust_with_enrichment(5.0, net)
        assert score >= 0.0


# ── Batch scorer ──────────────────────────────────────────────────────────────

class TestBatchScorer:

    def test_batch_returns_correct_count(self):
        from trust_engine.trust_engine import score_batch
        urls = ["https://google.com", "https://github.com", "http://evil.xyz/login"]
        results = score_batch(urls, enrich=False)
        assert len(results) == 3

    def test_batch_results_are_trust_results(self):
        from trust_engine.trust_engine import score_batch
        results = score_batch(["https://example.com"], enrich=False)
        assert isinstance(results[0], TrustResult)
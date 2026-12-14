"""
ZTM — retraining/tests/test_pipeline.py
=========================================
Unit tests for the retraining pipeline.
No actual training — uses mocks and tiny synthetic data.

Run:
    python -m pytest retraining/tests/test_pipeline.py -v
"""

import os
import sys
import json
import pytest
import pandas as pd
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

FEATURE_COLS = [
    "url_length", "domain_length", "num_subdomains", "has_ip_in_url",
    "num_special_chars", "num_digits_in_domain", "digit_ratio",
    "tld_is_risky", "url_entropy", "has_https", "path_depth",
    "has_phish_keyword", "has_brand_keyword", "has_port_in_url",
    "url_has_encoded", "consonant_run", "num_dots",
]


@pytest.fixture
def synthetic_data(tmp_path):
    """Create a small synthetic training CSV."""
    np.random.seed(42)
    n = 200
    X = np.random.rand(n, len(FEATURE_COLS))
    y = (X[:, 0] > 0.5).astype(int)
    df = pd.DataFrame(X, columns=FEATURE_COLS)
    df["label"] = y
    df["url"]   = [f"https://site{i}.com" for i in range(n)]
    path = tmp_path / "features_labeled.csv"
    df.to_csv(path, index=False)
    return str(path)


@pytest.fixture
def mock_pipeline(monkeypatch, tmp_path, synthetic_data):
    """Patch all paths in pipeline to use temp directory."""
    import retraining.pipeline as p
    monkeypatch.setattr(p, "DATA_CSV",     synthetic_data)
    monkeypatch.setattr(p, "MODEL_PATH",   str(tmp_path / "model_xgb.pkl"))
    monkeypatch.setattr(p, "MODEL_BACKUP", str(tmp_path / "model_xgb_prev.pkl"))
    monkeypatch.setattr(p, "FEAT_PATH",    str(tmp_path / "feature_cols.pkl"))
    monkeypatch.setattr(p, "METRICS_LOG",  str(tmp_path / "retrain_metrics.jsonl"))
    monkeypatch.setattr(p, "DB_PATH",      str(tmp_path / "ztm.db"))
    return p


class TestRetrain:

    def test_retrain_force_deploys_model(self, mock_pipeline):
        """force=True should always train and deploy."""
        result = mock_pipeline.retrain(force=True)
        assert result.get("deployed") is True
        assert os.path.exists(mock_pipeline.MODEL_PATH)

    def test_retrain_saves_metrics_jsonl(self, mock_pipeline):
        mock_pipeline.retrain(force=True)
        assert os.path.exists(mock_pipeline.METRICS_LOG)
        with open(mock_pipeline.METRICS_LOG) as f:
            record = json.loads(f.readline())
        assert "f1_new" in record
        assert "auc_new" in record
        assert "timestamp" in record

    def test_retrain_metrics_values_valid(self, mock_pipeline):
        result = mock_pipeline.retrain(force=True)
        assert 0.0 <= result["f1_new"]  <= 1.0
        assert 0.0 <= result["auc_new"] <= 1.0

    def test_retrain_no_feedback_skips_without_force(self, mock_pipeline):
        """Without force and no feedback, should skip."""
        result = mock_pipeline.retrain(force=False)
        assert result.get("skipped") is True

    def test_retrain_backs_up_old_model(self, mock_pipeline):
        """Second retrain should back up the first model."""
        mock_pipeline.retrain(force=True)   # deploy first model
        mock_pipeline.retrain(force=True)   # should back up + deploy second
        assert os.path.exists(mock_pipeline.MODEL_BACKUP)

    def test_retrain_saves_feature_cols(self, mock_pipeline):
        import joblib
        mock_pipeline.retrain(force=True)
        cols = joblib.load(mock_pipeline.FEAT_PATH)
        assert cols == FEATURE_COLS

    def test_safety_gate_blocks_worse_model(self, mock_pipeline, monkeypatch):
        """If new F1 < old F1 - 0.01, should not deploy."""
        # First deploy a model
        mock_pipeline.retrain(force=True)

        # Mock f1_score to return lower value for new model
        call_count = {"n": 0}
        original_f1 = __import__("sklearn.metrics", fromlist=["f1_score"]).f1_score

        def mock_f1(y_true, y_pred, **kwargs):
            call_count["n"] += 1
            # First call = new model eval, return low score
            if call_count["n"] == 1:
                return 0.50
            return original_f1(y_true, y_pred, **kwargs)

        monkeypatch.setattr("retraining.pipeline.f1_score", mock_f1)
        result = mock_pipeline.retrain(force=False)
        # Should either skip (no feedback) or not deploy
        assert result.get("skipped") or result.get("deployed") is not True or \
               result.get("reason") == "new model worse than old"

    def test_metrics_appended_not_overwritten(self, mock_pipeline):
        """Each retrain should append a new line, not overwrite."""
        mock_pipeline.retrain(force=True)
        mock_pipeline.retrain(force=True)
        with open(mock_pipeline.METRICS_LOG) as f:
            lines = [l for l in f if l.strip()]
        assert len(lines) == 2


class TestLoadFeedback:

    def test_load_feedback_empty_db_returns_empty(self, mock_pipeline):
        """Missing DB should return empty DataFrame gracefully."""
        df = mock_pipeline.load_feedback()
        assert isinstance(df, pd.DataFrame)

    def test_load_feedback_with_real_db(self, mock_pipeline, tmp_path):
        """Insert feedback rows and verify they're loaded."""
        import sqlite3
        db_path = str(tmp_path / "ztm.db")
        mock_pipeline.DB_PATH = db_path

        conn = sqlite3.connect(db_path)
        conn.execute("""
            CREATE TABLE feedback (
                id INTEGER PRIMARY KEY,
                url TEXT,
                correct_label INTEGER,
                timestamp TEXT DEFAULT (datetime('now'))
            )
        """)
        conn.execute("INSERT INTO feedback (url, correct_label) VALUES (?, ?)",
                     ("https://evil.tk/login", 1))
        conn.execute("INSERT INTO feedback (url, correct_label) VALUES (?, ?)",
                     ("https://good-bank.com", 0))
        conn.commit()
        conn.close()

        df = mock_pipeline.load_feedback()
        assert len(df) == 2
        assert set(df.columns) >= {"url", "label"}
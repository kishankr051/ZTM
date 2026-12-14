"""
ZTM — ml/tests/test_model.py
==============================
Unit + integration tests for Phase 3.
No actual training — uses a tiny synthetic dataset
so tests run in seconds without GPU/CPU pressure.

Run:
    python -m pytest ml/tests/test_model.py -v
"""

import os
import sys
import json
import joblib
import pytest
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from xgboost import XGBClassifier
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture(scope="module")
def tiny_dataset():
    """
    Synthetic dataset: 1000 samples, 17 features, binary labels.
    Mirrors the real ZTM feature space shape.
    """
    X, y = make_classification(
        n_samples=1000, n_features=17, n_informative=10,
        n_redundant=3, random_state=42, flip_y=0.05
    )
    feature_names = [
        "url_length", "domain_length", "num_subdomains", "has_ip_in_url",
        "num_special_chars", "num_digits_in_domain", "digit_ratio",
        "tld_is_risky", "url_entropy", "has_https", "path_depth",
        "has_phish_keyword", "has_brand_keyword", "has_port_in_url",
        "url_has_encoded", "consonant_run", "num_dots",
    ]
    df = pd.DataFrame(X, columns=feature_names)
    df["label"] = y
    return df


@pytest.fixture(scope="module")
def trained_model(tiny_dataset):
    """Train a quick XGBoost on the tiny dataset."""
    feature_cols = [c for c in tiny_dataset.columns if c != "label"]
    X = tiny_dataset[feature_cols]
    y = tiny_dataset["label"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    model = XGBClassifier(
        n_estimators=50, max_depth=4, learning_rate=0.2,
        eval_metric="logloss", 
        random_state=42, n_jobs=1
    )
    model.fit(X_train, y_train)
    return model, X_test, y_test, feature_cols


# ── Data prep tests ───────────────────────────────────────────────────────────

class TestDataPrep:

    def test_label_map_covers_all_expected_values(self):
        from ml.data_prep import LABEL_MAP
        assert LABEL_MAP["good"]     == 0
        assert LABEL_MAP["benign"]   == 0
        assert LABEL_MAP["bad"]      == 1
        assert LABEL_MAP["phishing"] == 1
        assert LABEL_MAP["malware"]  == 1

    def test_balance_classes_reduces_majority(self, tiny_dataset):
        from ml.data_prep import balance_classes
        # Force imbalance
        majority = tiny_dataset[tiny_dataset["label"] == 0].iloc[:800]
        minority = tiny_dataset[tiny_dataset["label"] == 1].iloc[:100]
        imbalanced = pd.concat([majority, minority])

        balanced = balance_classes(imbalanced)
        n_bad  = (balanced["label"] == 1).sum()
        n_good = (balanced["label"] == 0).sum()

        # Majority should now be at most 2× minority
        assert n_good <= n_bad * 2 + 1

    def test_balance_classes_keeps_all_minority(self, tiny_dataset):
        from ml.data_prep import balance_classes
        majority = tiny_dataset[tiny_dataset["label"] == 0].iloc[:800]
        minority = tiny_dataset[tiny_dataset["label"] == 1].iloc[:100]
        imbalanced = pd.concat([majority, minority])

        balanced = balance_classes(imbalanced)
        assert (balanced["label"] == 1).sum() == 100

    def test_feature_cols_no_duplicates(self):
        from ml.data_prep import FEATURE_COLS
        assert len(FEATURE_COLS) == len(set(FEATURE_COLS))

    def test_feature_cols_count(self):
        from ml.data_prep import FEATURE_COLS
        assert len(FEATURE_COLS) == 17


# ── Model tests ───────────────────────────────────────────────────────────────

class TestModel:

    def test_model_trains_without_error(self, trained_model):
        model, X_test, y_test, _ = trained_model
        assert model is not None

    def test_model_predicts_binary(self, trained_model):
        model, X_test, y_test, _ = trained_model
        preds = model.predict(X_test)
        unique = set(preds)
        assert unique.issubset({0, 1}), f"Unexpected prediction values: {unique}"

    def test_model_predict_proba_range(self, trained_model):
        model, X_test, y_test, _ = trained_model
        probs = model.predict_proba(X_test)[:, 1]
        assert probs.min() >= 0.0
        assert probs.max() <= 1.0

    def test_model_f1_above_floor(self, trained_model):
        """Even on synthetic data, model should beat random (F1 > 0.6)."""
        model, X_test, y_test, _ = trained_model
        preds = model.predict(X_test)
        f1 = f1_score(y_test, preds)
        assert f1 > 0.60, f"F1 too low: {f1:.3f}"

    def test_model_has_feature_importances(self, trained_model):
        model, _, _, feature_cols = trained_model
        assert len(model.feature_importances_) == len(feature_cols)
        assert all(v >= 0 for v in model.feature_importances_)

    def test_model_save_load_roundtrip(self, trained_model, tmp_path):
        """Save model to disk and reload — predictions must be identical."""
        model, X_test, y_test, _ = trained_model
        path = str(tmp_path / "model_xgb.pkl")

        joblib.dump(model, path)
        loaded = joblib.load(path)

        preds_orig   = model.predict(X_test)
        preds_loaded = loaded.predict(X_test)
        assert list(preds_orig) == list(preds_loaded)

    def test_model_single_row_inference(self, trained_model):
        """Model must handle a single-row DataFrame (real-time scoring path)."""
        model, X_test, y_test, feature_cols = trained_model
        single = X_test.iloc[[0]]
        prob = model.predict_proba(single)[0][1]
        assert 0.0 <= prob <= 1.0

    def test_feature_cols_pkl_roundtrip(self, trained_model, tmp_path):
        _, _, _, feature_cols = trained_model
        path = str(tmp_path / "feature_cols.pkl")
        joblib.dump(feature_cols, path)
        loaded = joblib.load(path)
        assert loaded == feature_cols


# ── Metrics tests ─────────────────────────────────────────────────────────────

class TestMetrics:

    def test_metrics_dict_has_required_keys(self, trained_model):
        from ml.model_training import evaluate
        model, X_test, y_test, _ = trained_model
        metrics = evaluate(model, X_test, y_test)
        for key in ["f1", "auc", "fpr", "fnr", "confusion_matrix"]:
            assert key in metrics, f"Missing key: {key}"

    def test_metrics_values_in_range(self, trained_model):
        from ml.model_training import evaluate
        model, X_test, y_test, _ = trained_model
        metrics = evaluate(model, X_test, y_test)
        assert 0.0 <= metrics["f1"]  <= 1.0
        assert 0.0 <= metrics["auc"] <= 1.0
        assert 0.0 <= metrics["fpr"] <= 1.0
        assert 0.0 <= metrics["fnr"] <= 1.0

    def test_confusion_matrix_shape(self, trained_model):
        from ml.model_training import evaluate
        model, X_test, y_test, _ = trained_model
        metrics = evaluate(model, X_test, y_test)
        cm = metrics["confusion_matrix"]
        assert len(cm) == 2
        assert len(cm[0]) == 2

    def test_metrics_saved_as_valid_json(self, trained_model, tmp_path):
        from ml.model_training import evaluate
        model, X_test, y_test, _ = trained_model
        metrics = evaluate(model, X_test, y_test)
        path = str(tmp_path / "metrics.json")
        with open(path, "w") as f:
            json.dump(metrics, f)
        with open(path) as f:
            loaded = json.load(f)
        assert loaded["f1"] == metrics["f1"]
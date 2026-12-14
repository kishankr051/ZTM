"""
ZTM — retraining/pipeline.py
==============================
Weekly retraining pipeline.

What it does:
  1. Pulls user feedback corrections from the DB
  2. Merges with original training data
  3. Retrains XGBoost
  4. Safety gate: only deploys if new F1 >= old F1 - 0.01
  5. Swaps model file atomically
  6. Logs metrics to logs/retrain_metrics.jsonl

Run manually:
  python retraining/pipeline.py

Run on schedule (weekly):
  python retraining/scheduler.py
"""

import os
import sys
import json
import shutil
import logging
import datetime
import joblib
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, roc_auc_score

logging.basicConfig(level=logging.INFO, format="[ZTM-Retrain] %(message)s")
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT         = os.path.join(os.path.dirname(__file__), "..")
MODEL_PATH   = os.path.join(ROOT, "models", "model_xgb.pkl")
MODEL_BACKUP = os.path.join(ROOT, "models", "model_xgb_prev.pkl")
FEAT_PATH    = os.path.join(ROOT, "models", "feature_cols.pkl")
DATA_CSV     = os.path.join(ROOT, "ml", "data", "features_labeled.csv")
METRICS_LOG  = os.path.join(ROOT, "logs", "retrain_metrics.jsonl")
DB_PATH      = os.path.join(ROOT, "logs", "ztm.db")

FEATURE_COLS = [
    "url_length", "domain_length", "num_subdomains", "has_ip_in_url",
    "num_special_chars", "num_digits_in_domain", "digit_ratio",
    "tld_is_risky", "url_entropy", "has_https", "path_depth",
    "has_phish_keyword", "has_brand_keyword", "has_port_in_url",
    "url_has_encoded", "consonant_run", "num_dots",
]


# ── Load feedback from SQLite ─────────────────────────────────────────────────

def load_feedback() -> pd.DataFrame:
    """
    Pull user-corrected labels from the feedback table.
    These are cases where the model was wrong and the user corrected it.
    """
    try:
        import sqlite3
        conn   = sqlite3.connect(DB_PATH)
        df     = pd.read_sql(
            "SELECT url, correct_label as label FROM feedback "
            "WHERE datetime(timestamp) > datetime('now', '-7 days')",
            conn
        )
        conn.close()
        log.info(f"Loaded {len(df)} feedback rows from last 7 days")
        return df
    except Exception as e:
        log.warning(f"Could not load feedback: {e}")
        return pd.DataFrame()


# ── Extract features for feedback URLs ───────────────────────────────────────

def enrich_feedback(df: pd.DataFrame) -> pd.DataFrame:
    """Extract URL features for feedback URLs."""
    if df.empty:
        return df

    from features.url_features import extract_url_features

    rows = []
    for _, row in df.iterrows():
        try:
            f = extract_url_features(str(row["url"]))
            f["label"] = int(row["label"])
            f["url"]   = row["url"]
            rows.append(f)
        except Exception:
            pass

    if not rows:
        return pd.DataFrame()

    result = pd.DataFrame(rows)
    for col in FEATURE_COLS:
        if col not in result.columns:
            result[col] = 0
    return result[["url", "label"] + FEATURE_COLS]


# ── Main pipeline ─────────────────────────────────────────────────────────────

def retrain(force: bool = False) -> dict:
    """
    Full retraining pipeline.

    Args:
        force: skip the safety gate and always deploy

    Returns:
        dict with metrics from this run
    """
    log.info("=" * 50)
    log.info(f"Retraining started at {datetime.datetime.utcnow().isoformat()}Z")

    # ── 1. Load base dataset ──────────────────────────────────────────────────
    if not os.path.exists(DATA_CSV):
        log.error(f"Training data not found: {DATA_CSV}")
        return {"error": "no training data"}

    base_df = pd.read_csv(DATA_CSV)
    log.info(f"Base dataset: {len(base_df):,} rows")

    # ── 2. Load + enrich feedback ─────────────────────────────────────────────
    feedback_raw = load_feedback()
    feedback_df  = enrich_feedback(feedback_raw)

    if feedback_df.empty:
        log.info("No new feedback — skipping retrain (use force=True to override)")
        if not force:
            return {"skipped": True, "reason": "no new feedback"}
        log.info("force=True — retraining anyway on base data")

    # ── 3. Merge ──────────────────────────────────────────────────────────────
    if not feedback_df.empty:
        combined = pd.concat([base_df, feedback_df], ignore_index=True)
        combined = combined.drop_duplicates(subset=["url"])
        log.info(f"Combined: {len(combined):,} rows "
                 f"(+{len(feedback_df)} from feedback)")
    else:
        combined = base_df

    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

    # ── 4. Prepare features ───────────────────────────────────────────────────
    X = combined.reindex(columns=FEATURE_COLS, fill_value=0).fillna(0)
    y = combined["label"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    log.info(f"Train: {len(X_train):,}  Test: {len(X_test):,}")

    # ── 5. Train new model ────────────────────────────────────────────────────
    log.info("Training XGBoost...")
    new_model = XGBClassifier(
        n_estimators     = 500,
        max_depth        = 6,
        learning_rate    = 0.1,
        subsample        = 0.8,
        colsample_bytree = 0.8,
        scale_pos_weight = 2,
        eval_metric      = "logloss",
        random_state     = 42,
        n_jobs           = -1,
    )
    new_model.fit(X_train, y_train,
                  eval_set=[(X_test, y_test)], verbose=False)

    # ── 6. Evaluate ───────────────────────────────────────────────────────────
    y_pred     = new_model.predict(X_test)
    y_prob     = new_model.predict_proba(X_test)[:, 1]
    f1_new     = round(f1_score(y_test, y_pred), 4)
    auc_new    = round(roc_auc_score(y_test, y_prob), 4)

    log.info(f"New model  — F1: {f1_new}  AUC: {auc_new}")

    # Load old model metrics for comparison
    f1_old = 0.0
    try:
        old_model  = joblib.load(MODEL_PATH)
        y_pred_old = old_model.predict(X_test)
        f1_old     = round(f1_score(y_test, y_pred_old), 4)
        log.info(f"Old model  — F1: {f1_old}")
    except Exception:
        log.info("No existing model found — deploying new model directly")

    # ── 7. Safety gate ────────────────────────────────────────────────────────
    if not force and f1_new < f1_old - 0.01:
        log.warning(
            f"New model F1 ({f1_new}) is worse than old ({f1_old}) "
            f"by {f1_old - f1_new:.4f} — aborting swap"
        )
        return {
            "deployed": False,
            "reason":   "new model worse than old",
            "f1_old":   f1_old,
            "f1_new":   f1_new,
        }

    # ── 8. Swap model files ───────────────────────────────────────────────────
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    if os.path.exists(MODEL_PATH):
        shutil.copy2(MODEL_PATH, MODEL_BACKUP)
        log.info(f"Backed up old model → {MODEL_BACKUP}")

    joblib.dump(new_model,    MODEL_PATH)
    joblib.dump(FEATURE_COLS, FEAT_PATH)
    log.info(f"New model deployed → {MODEL_PATH}")

    # ── 9. Log metrics ────────────────────────────────────────────────────────
    metrics = {
        "timestamp":        datetime.datetime.utcnow().isoformat() + "Z",
        "f1_old":           f1_old,
        "f1_new":           f1_new,
        "auc_new":          auc_new,
        "delta_f1":         round(f1_new - f1_old, 4),
        "training_samples": len(combined),
        "feedback_samples": len(feedback_df),
        "deployed":         True,
    }

    os.makedirs(os.path.dirname(METRICS_LOG), exist_ok=True)
    with open(METRICS_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(metrics) + "\n")

    log.info(f"Metrics logged → {METRICS_LOG}")
    log.info(f"Done. F1: {f1_old} → {f1_new}  (Δ {metrics['delta_f1']:+.4f})")
    log.info("=" * 50)

    return metrics


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true",
                        help="Force retrain even without new feedback")
    args = parser.parse_args()
    result = retrain(force=args.force)
    print(json.dumps(result, indent=2))
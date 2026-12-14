"""
ZTM — ml/model_training.py
============================
Train XGBoost classifier on the prepared feature dataset.
Saves model artifact + feature column list for Phase 4.

Run:
    python ml/model_training.py

Outputs:
    models/model_xgb.pkl         trained XGBoost model
    models/feature_cols.pkl      ordered feature column list
    logs/training_metrics.json   F1, AUC, confusion matrix
    logs/feature_importance.png  bar chart of top features
"""

import os
import sys
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import (
    classification_report, f1_score, roc_auc_score,
    confusion_matrix, roc_curve
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

# ── Paths ─────────────────────────────────────────────────────────────────────

DATA_CSV      = os.path.join(os.path.dirname(__file__), "data", "features_labeled.csv")
MODEL_OUT     = os.path.join(os.path.dirname(__file__), "..", "models", "model_xgb.pkl")
FEAT_COLS_OUT = os.path.join(os.path.dirname(__file__), "..", "models", "feature_cols.pkl")
METRICS_OUT   = os.path.join(os.path.dirname(__file__), "..", "logs", "training_metrics.json")
PLOT_DIR      = os.path.join(os.path.dirname(__file__), "..", "logs")

FEATURE_COLS = [
    "url_length", "domain_length", "num_subdomains", "has_ip_in_url",
    "num_special_chars", "num_digits_in_domain", "digit_ratio",
    "tld_is_risky", "url_entropy", "has_https", "path_depth",
    "has_phish_keyword", "has_brand_keyword", "has_port_in_url",
    "url_has_encoded", "consonant_run", "num_dots",
]


# ── Load data ─────────────────────────────────────────────────────────────────

def load_data():
    print(f"[1/5] Loading {DATA_CSV} ...")
    df = pd.read_csv(DATA_CSV)
    print(f"      {len(df):,} rows  |  label dist: {df['label'].value_counts().to_dict()}")

    # Keep only cols we need, fill missing
    available = [c for c in FEATURE_COLS if c in df.columns]
    if len(available) < len(FEATURE_COLS):
        missing = set(FEATURE_COLS) - set(available)
        print(f"      [WARN] Missing cols (will be 0): {missing}")

    X = df.reindex(columns=FEATURE_COLS, fill_value=0).fillna(0)
    y = df["label"].astype(int)
    return X, y


# ── Train ─────────────────────────────────────────────────────────────────────

def train(X_train, y_train, X_test, y_test):
    print("\n[3/5] Training XGBoost ...")

    model = XGBClassifier(
        n_estimators      = 500,
        max_depth         = 6,
        learning_rate     = 0.1,
        subsample         = 0.8,
        colsample_bytree  = 0.8,
        min_child_weight  = 3,
        gamma             = 0.1,
        reg_alpha         = 0.1,
        reg_lambda        = 1.0,
        scale_pos_weight  = 2,
        eval_metric       = "logloss",
        random_state      = 42,
        n_jobs            = -1,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=50,
    )
    return model


# ── Evaluate ──────────────────────────────────────────────────────────────────

def evaluate(model, X_test, y_test):
    print("\n[4/5] Evaluating ...")

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.35).astype(int)
    

    f1  = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)
    cm  = confusion_matrix(y_test, y_pred).tolist()

    print("\n" + "=" * 55)
    print("  Classification Report")
    print("=" * 55)
    print(classification_report(y_test, y_pred,
                                target_names=["Safe", "Malicious"]))
    print(f"  AUC-ROC : {auc:.4f}")
    print(f"  F1 Score: {f1:.4f}")

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    fpr_val = fp / (fp + tn)
    fnr_val = fn / (fn + tp)
    print(f"  False Positive Rate (legit blocked): {fpr_val:.3f}")
    print(f"  False Negative Rate (threats missed): {fnr_val:.3f}")

    return {
        "f1":    round(f1, 4),
        "auc":   round(auc, 4),
        "fpr":   round(fpr_val, 4),
        "fnr":   round(fnr_val, 4),
        "confusion_matrix": cm,
        "n_test": len(y_test),
    }


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_feature_importance(model, feature_names):
    importance = pd.Series(model.feature_importances_, index=feature_names)
    importance = importance.sort_values(ascending=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = ["#D85A30" if v > importance.median() else "#B4B2A9"
              for v in importance.values]
    importance.plot(kind="barh", ax=ax, color=colors)
    ax.set_title("Feature importance — ZTM XGBoost model", fontsize=13)
    ax.set_xlabel("Importance score")
    ax.axvline(importance.median(), color="#534AB7", linestyle="--",
               linewidth=0.8, label="median")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "feature_importance.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"      Saved → {path}")


def plot_roc_curve(model, X_test, y_test):
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(fpr, tpr, color="#534AB7", lw=2, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — ZTM XGBoost")
    ax.legend()
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "roc_curve.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"      Saved → {path}")


def plot_confusion_matrix(model, X_test, y_test):
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues",
                xticklabels=["Safe", "Malicious"],
                yticklabels=["Safe", "Malicious"], ax=ax)
    ax.set_ylabel("Actual")
    ax.set_xlabel("Predicted")
    ax.set_title("Confusion Matrix — ZTM XGBoost")
    plt.tight_layout()
    path = os.path.join(PLOT_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=150)
    plt.close()
    print(f"      Saved → {path}")


# ── Save ──────────────────────────────────────────────────────────────────────

def save(model, metrics):
    print("\n[5/5] Saving artifacts ...")
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    os.makedirs(PLOT_DIR, exist_ok=True)

    joblib.dump(model,        MODEL_OUT)
    joblib.dump(FEATURE_COLS, FEAT_COLS_OUT)
    print(f"      Model    → {MODEL_OUT}")
    print(f"      Features → {FEAT_COLS_OUT}")

    with open(METRICS_OUT, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"      Metrics  → {METRICS_OUT}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main():
    print("=" * 55)
    print("  ZTM — Phase 3: Model Training")
    print("=" * 55)

    # 1. Load
    X, y = load_data()

    # 2. Split
    print("\n[2/5] Splitting 80/20 stratified ...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(f"      Train: {len(X_train):,}  |  Test: {len(X_test):,}")

    # 3. Train
    model = train(X_train, y_train, X_test, y_test)

    # 4. Evaluate
    metrics = evaluate(model, X_test, y_test)

    # 5. Plots + save
    print("\n      Generating plots ...")
    plot_feature_importance(model, FEATURE_COLS)
    plot_roc_curve(model, X_test, y_test)
    plot_confusion_matrix(model, X_test, y_test)

    save(model, metrics)

    print("\n" + "=" * 55)
    print(f"  F1  = {metrics['f1']}   (target > 0.95)")
    print(f"  AUC = {metrics['auc']}   (target > 0.97)")
    print(f"  FNR = {metrics['fnr']}   (threats missed, target < 0.03)")
    print("=" * 55)

    if metrics["f1"] >= 0.95:
        print("  Model is READY for Phase 4.")
    else:
        print("  F1 below target — consider adding WHOIS/DNS features.")
    print()


if __name__ == "__main__":
    main()
"""
ZTM — ml/data_prep.py
=======================
Clean the raw labeled URL dataset and extract URL features
at scale using multiprocessing.

Input:  ml/data/labeled_urls_raw.csv
        Columns: url, type  (type = 'good' or 'bad'/'phishing'/'malware')

Output: ml/data/features_labeled.csv
        35 URL features + label column, ready for XGBoost

Run:
    python ml/data_prep.py

Expected time: ~3-5 minutes for 420k rows (pure URL features, no network)
"""

import os
import sys
import pandas as pd
import numpy as np
from multiprocessing import Pool, cpu_count

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from features.url_features import extract_url_features

# ── Paths ─────────────────────────────────────────────────────────────────────

RAW_CSV  = os.path.join(os.path.dirname(__file__), "data", "labeled_urls_raw.csv")
OUT_CSV  = os.path.join(os.path.dirname(__file__), "data", "features_labeled.csv")

# ── Label mapping ─────────────────────────────────────────────────────────────
# The raw dataset uses various label strings — normalise to 0/1
LABEL_MAP = {
    "good":      0,
    "benign":    0,
    "safe":      0,
    "bad":       1,
    "phishing":  1,
    "malware":   1,
    "defacement":1,
    "spam":      1,
    "malicious": 1,
}

# Feature columns we'll keep (URL-only — no network needed, scales to 420k)
FEATURE_COLS = [
    "url_length", "domain_length", "num_subdomains", "has_ip_in_url",
    "num_special_chars", "num_digits_in_domain", "digit_ratio",
    "tld_is_risky", "url_entropy", "has_https", "path_depth",
    "has_phish_keyword", "has_brand_keyword", "has_port_in_url",
    "url_has_encoded", "consonant_run", "num_dots",
]


# ── Worker function (runs in subprocess) ─────────────────────────────────────

def extract_row(url: str) -> dict:
    """Extract features for one URL. Safe — returns zeros on any error."""
    try:
        return extract_url_features(url)
    except Exception:
        return {col: 0 for col in FEATURE_COLS}


# ── Main pipeline ─────────────────────────────────────────────────────────────

def load_and_clean(path: str) -> pd.DataFrame:
    """Load raw CSV and normalise label column."""
    print(f"[1/4] Loading {path} ...")
    df = pd.read_csv(path, on_bad_lines="skip")
    print(f"      Raw rows: {len(df):,}")

    # Detect url column
    url_col = next((c for c in df.columns if "url" in c.lower()), df.columns[0])
    lbl_col = next((c for c in df.columns if "type" in c.lower()
                    or "label" in c.lower() or "class" in c.lower()), df.columns[-1])

    df = df[[url_col, lbl_col]].rename(columns={url_col: "url", lbl_col: "label_raw"})

    # Normalise labels
    df["label"] = df["label_raw"].str.lower().str.strip().map(LABEL_MAP)
    df = df.dropna(subset=["label", "url"])
    df["label"] = df["label"].astype(int)
    df = df[df["url"].str.len() > 4]   # drop junk rows

    print(f"      After clean: {len(df):,} rows")
    print(f"      Label dist:\n{df['label'].value_counts().to_string()}")
    return df


def balance_classes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Downsample majority class to 2× minority class.
    Prevents model from just predicting 'good' all the time.
    """
    print("\n[2/4] Balancing classes ...")
    n_bad  = (df["label"] == 1).sum()
    n_good = (df["label"] == 0).sum()
    minority = min(n_bad, n_good)
    # Keep all minority, sample 2× from majority (keeps some imbalance — realistic)
    limit = minority   # 1:1 balance — equal good and bad
    majority_label = 0 if n_good > n_bad else 1

    df_min = df[df["label"] != majority_label]
    df_maj = df[df["label"] == majority_label].sample(n=limit, random_state=42)
    df_bal = pd.concat([df_min, df_maj]).sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"      Balanced: {len(df_bal):,} rows  "
          f"(bad={int((df_bal['label']==1).sum()):,}  good={int((df_bal['label']==0).sum()):,})")
    return df_bal


def extract_features_parallel(urls: list) -> pd.DataFrame:
    """Run URL feature extraction across all CPUs."""
    workers = max(1, cpu_count() - 1)
    print(f"\n[3/4] Extracting features ({workers} workers) ...")

    chunk = 500
    results = []
    with Pool(processes=workers) as pool:
        for i in range(0, len(urls), chunk):
            batch = urls[i : i + chunk]
            batch_results = pool.map(extract_row, batch)
            results.extend(batch_results)
            done = min(i + chunk, len(urls))
            pct  = done / len(urls) * 100
            print(f"      {done:>7,} / {len(urls):,}  ({pct:.1f}%)", end="\r")

    print()
    return pd.DataFrame(results)


def main():
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)

    # 1. Load + clean
    df = load_and_clean(RAW_CSV)

    # 2. Balance
    df = balance_classes(df)

    # 3. Extract URL features in parallel
    feat_df = extract_features_parallel(df["url"].tolist())

    # 4. Combine features + labels
    print("\n[4/4] Saving ...")
    feat_df = feat_df[FEATURE_COLS].fillna(0)
    out_df  = pd.concat([
        df[["url", "label"]].reset_index(drop=True),
        feat_df.reset_index(drop=True)
    ], axis=1)

    out_df.to_csv(OUT_CSV, index=False)
    print(f"      Saved {len(out_df):,} rows → {OUT_CSV}")
    print(f"      Columns: {list(out_df.columns)}")
    print("\nDone. Run: python ml/model_training.py")


if __name__ == "__main__":
    main()
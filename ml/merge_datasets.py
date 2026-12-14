"""
ZTM — ml/merge_datasets.py
============================
Merge the new ISCX dataset with existing features_labeled.csv
Uses ThreadPoolExecutor instead of multiprocessing (works on Windows)

Run:
    python ml/merge_datasets.py
"""

import os
import sys
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from features.url_features import extract_url_features

FEATURE_COLS = [
    "url_length", "domain_length", "num_subdomains", "has_ip_in_url",
    "num_special_chars", "num_digits_in_domain", "digit_ratio",
    "tld_is_risky", "url_entropy", "has_https", "path_depth",
    "has_phish_keyword", "has_brand_keyword", "has_port_in_url",
    "url_has_encoded", "consonant_run", "num_dots",
]

ISCX_CSV     = os.path.join(os.path.dirname(__file__), "data", "iscx_urls.csv")
EXISTING_CSV = os.path.join(os.path.dirname(__file__), "data", "features_labeled.csv")
OUT_CSV      = EXISTING_CSV   # overwrite in place


def safe_extract(url: str) -> dict:
    try:
        f = extract_url_features(str(url))
        return {c: f.get(c, 0) for c in FEATURE_COLS}
    except Exception:
        return {c: 0 for c in FEATURE_COLS}


def main():
    # 1. Load new dataset
    print("Loading ISCX dataset...")
    df2 = pd.read_csv(ISCX_CSV).rename(columns={"isMalicious": "label"})
    print(f"  {len(df2):,} rows  |  {df2['label'].value_counts().to_dict()}")

    # 2. Extract features using threads (no pickle issues on Windows)
    urls    = df2["url"].tolist()
    results = [None] * len(urls)
    workers = 8

    print(f"\nExtracting features ({workers} threads)...")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(safe_extract, url): i for i, url in enumerate(urls)}
        done = 0
        for future in as_completed(futures):
            idx          = futures[future]
            results[idx] = future.result()
            done        += 1
            if done % 5000 == 0 or done == len(urls):
                print(f"  {done:>7,} / {len(urls):,}  ({done/len(urls)*100:.1f}%)", end="\r")

    print()

    # 3. Build new dataframe
    feat_df = pd.DataFrame(results)[FEATURE_COLS].fillna(0)
    new_df  = pd.concat([
        df2[["url", "label"]].reset_index(drop=True),
        feat_df.reset_index(drop=True)
    ], axis=1)

    # 4. Merge with existing
    print("\nMerging with existing dataset...")
    existing = pd.read_csv(EXISTING_CSV)
    combined = pd.concat([existing, new_df], ignore_index=True)
    combined = combined.drop_duplicates(subset=["url"])
    combined = combined.sample(frac=1, random_state=42).reset_index(drop=True)

    combined.to_csv(OUT_CSV, index=False)

    print(f"Combined: {len(combined):,} rows")
    print(combined["label"].value_counts().to_string())
    print(f"\nSaved → {OUT_CSV}")
    print("Now run: python ml/model_training.py")


if __name__ == "__main__":
    main()
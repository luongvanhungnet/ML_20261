"""Option A data preparation for CIC-IDS2017 (fine-grained multi-class, BENIGN kept).

Steps (in the required order):
 1. Read the 8 CSV files, strip column names, print Label counts before mapping
    (the broken en-dash in "Web Attack - ..." labels is repaired first).
 2. Map the original labels to 11 classes; Heartbleed is dropped.
 3. Drop identifier columns if present (Flow ID, Source IP, Destination IP,
    Source Port, Timestamp) and the shortcut feature Destination Port.
 4. Replace +/-Inf by NaN, drop NaN rows, drop constant columns
    (exact duplicate columns are dropped too, see prep log).
 5. Drop duplicate records (features + label), then drop every feature vector
    that occurs with more than one label (conflicting groups).
 6. Subsample at most 20,000 rows per class (small classes kept whole), seed 42.
 7. Stratified 60/20/20 split, seed 42; split indices are saved to disk.

Every model must read the data through load_splits() so that all of them use
exactly the same split. The test set is NOT returned unless include_test=True.

Usage:  python checkpoint1/data_optionA.py            (build data + splits)
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
MAX_PER_CLASS = 20_000
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DEFAULT_DATA_DIR = REPO_ROOT / "dataset" / "CID2017"
ARTIFACT_DIR = HERE / "data"
PROCESSED_PATH = ARTIFACT_DIR / "optionA_processed.parquet"
SPLITS_PATH = HERE / "splits_optionA.json"
PREP_LOG_PATH = HERE / "prep_log_optionA.json"

LABEL_MAP = {
    "BENIGN": "Benign",
    "DoS Hulk": "DoS_Hulk",
    "DoS GoldenEye": "DoS_GoldenEye",
    "DoS slowloris": "DoS_Slow",
    "DoS Slowhttptest": "DoS_Slow",
    "DDoS": "DDoS",
    "PortScan": "PortScan",
    "FTP-Patator": "BruteForce",
    "SSH-Patator": "BruteForce",
    "Bot": "Bot",
    "Web Attack Brute Force": "Web_BruteForce",
    "Web Attack XSS": "Web_XSS",
    "Web Attack Sql Injection": "Web_Other",
    "Infiltration": "Web_Other",
    # "Heartbleed" is intentionally absent -> dropped
}
ID_COLUMNS = ["Flow ID", "Source IP", "Destination IP", "Source Port", "Timestamp"]
SHORTCUT_COLUMNS = ["Destination Port"]


def _fix_label(label: str) -> str:
    # Repair the en-dash that is mis-encoded in "Web Attack – Brute Force" etc.
    label = str(label).strip()
    return re.sub(r"^Web Attack\s*[^A-Za-z0-9\s]+\s*", "Web Attack ", label)


def prepare_data(data_dir: Path | str = DEFAULT_DATA_DIR, verbose: bool = True) -> dict:
    """Run steps 1-7, save the processed sample + split indices, return the prep log."""
    say = print if verbose else (lambda *a, **k: None)
    data_dir = Path(data_dir)
    files = sorted(data_dir.rglob("*.csv"))
    if len(files) != 8:
        raise FileNotFoundError(f"Expected 8 CIC-IDS2017 CSV files under {data_dir}, found {len(files)}")
    log: dict = {"files": [f.name for f in files]}

    # ---- 1. read + strip column names ------------------------------------
    frames = []
    for f in files:
        part = pd.read_csv(f, encoding="latin-1", low_memory=False)
        part.columns = [c.strip() for c in part.columns]
        frames.append(part)
        say(f"read {f.name:<60} {len(part):>9,} rows")
    df = pd.concat(frames, ignore_index=True)
    del frames
    log["rows_raw"] = int(len(df))
    say(f"\nTotal rows: {len(df):,} | columns: {df.shape[1]}")

    raw_counts = df["Label"].astype(str).str.strip().value_counts()
    df["Label"] = df["Label"].map(_fix_label)
    fixed_counts = df["Label"].value_counts()
    log["label_counts_raw"] = {k: int(v) for k, v in raw_counts.items()}
    log["label_counts_before_map"] = {k: int(v) for k, v in fixed_counts.items()}
    log["encoding_fix_applied"] = sorted(set(raw_counts.index) - set(fixed_counts.index))
    say("\nLabel value_counts BEFORE mapping (en-dash encoding repaired):")
    say(fixed_counts.to_string())

    # ---- 2. map labels -----------------------------------------------------
    unknown = sorted(set(fixed_counts.index) - set(LABEL_MAP) - {"Heartbleed"})
    if unknown:
        raise ValueError(f"Unmapped labels found: {unknown}")
    n_before = len(df)
    df = df[df["Label"].isin(LABEL_MAP)].copy()
    log["rows_dropped_heartbleed"] = int(n_before - len(df))
    df.insert(0, "Label_original", df.pop("Label"))
    df["Label"] = df["Label_original"].map(LABEL_MAP)
    say(f"\nDropped Heartbleed rows: {log['rows_dropped_heartbleed']}")

    # ---- 3. identifier + shortcut columns ----------------------------------
    present_ids = [c for c in ID_COLUMNS if c in df.columns]
    present_short = [c for c in SHORTCUT_COLUMNS if c in df.columns]
    df = df.drop(columns=present_ids + present_short)
    log["id_columns_dropped"] = present_ids
    log["id_columns_absent"] = [c for c in ID_COLUMNS if c not in present_ids]
    log["shortcut_columns_dropped"] = present_short
    say(f"Dropped identifier columns: {present_ids or 'none present'}; shortcut: {present_short}")

    feature_cols = [c for c in df.columns if c not in ("Label", "Label_original")]
    for c in feature_cols:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # ---- 4. Inf -> NaN, drop NaN rows, constant + duplicate columns ---------
    df[feature_cols] = df[feature_cols].replace([np.inf, -np.inf], np.nan)
    n_before = len(df)
    df = df.dropna(subset=feature_cols)
    log["rows_dropped_nan_inf"] = int(n_before - len(df))
    constant = [c for c in feature_cols if df[c].nunique(dropna=False) <= 1]
    df = df.drop(columns=constant)
    feature_cols = [c for c in feature_cols if c not in constant]
    # exact duplicate columns (e.g. the repeated "Fwd Header Length" header)
    dup_cols, seen = [], {}
    for c in feature_cols:
        signature = int(pd.util.hash_array(df[c].to_numpy()).sum())
        twin = next((p for p in seen.get(signature, []) if df[c].equals(df[p])), None)
        if twin is None:
            seen.setdefault(signature, []).append(c)
        else:
            dup_cols.append(c)
    df = df.drop(columns=dup_cols)
    feature_cols = [c for c in feature_cols if c not in dup_cols]
    log["constant_columns_dropped"] = constant
    log["duplicate_columns_dropped"] = dup_cols
    say(f"Rows dropped (NaN/Inf): {log['rows_dropped_nan_inf']:,}")
    say(f"Constant columns dropped ({len(constant)}): {constant}")
    say(f"Exact duplicate columns dropped ({len(dup_cols)}): {dup_cols}")

    # ---- 5. duplicates + conflicting groups --------------------------------
    n_before = len(df)
    df = df.drop_duplicates(subset=feature_cols + ["Label"])
    log["rows_dropped_duplicates"] = int(n_before - len(df))
    n_before = len(df)
    conflict_mask = df.duplicated(subset=feature_cols, keep=False)
    log["conflict_rows_by_class"] = {k: int(v) for k, v in df.loc[conflict_mask, "Label"].value_counts().items()}
    df = df[~conflict_mask]
    log["rows_dropped_conflicts"] = int(n_before - len(df))
    log["rows_after_cleaning"] = int(len(df))
    log["class_counts_after_cleaning"] = {k: int(v) for k, v in df["Label"].value_counts().items()}
    say(f"Rows dropped (duplicate features+label): {log['rows_dropped_duplicates']:,}")
    say(f"Rows dropped (same features, different labels): {log['rows_dropped_conflicts']:,} "
        f"{log['conflict_rows_by_class']}")
    say(f"Rows after cleaning: {len(df):,}")

    # ---- 6. subsample ------------------------------------------------------
    parts = [g.sample(n=min(len(g), MAX_PER_CLASS), random_state=SEED) for _, g in df.groupby("Label", sort=True)]
    sample = pd.concat(parts).sort_index().reset_index(drop=True)
    sample.index.name = "row_id"
    log["rows_sampled"] = int(len(sample))
    log["class_counts_sample"] = {k: int(v) for k, v in sample["Label"].value_counts().items()}
    log["n_features"] = len(feature_cols)
    say(f"\nSubsample (max {MAX_PER_CLASS:,}/class): {len(sample):,} rows, {len(feature_cols)} features")
    say(sample["Label"].value_counts().to_string())

    # ---- 7. stratified 60/20/20 split --------------------------------------
    idx = sample.index.to_numpy()
    idx_trval, idx_test = train_test_split(idx, test_size=0.20, stratify=sample["Label"], random_state=SEED)
    idx_train, idx_val = train_test_split(idx_trval, test_size=0.25, stratify=sample.loc[idx_trval, "Label"],
                                          random_state=SEED)
    splits = {"seed": SEED, "train": sorted(map(int, idx_train)), "val": sorted(map(int, idx_val)),
              "test": sorted(map(int, idx_test))}
    log["split_sizes"] = {k: len(splits[k]) for k in ("train", "val", "test")}
    say(f"Split sizes: {log['split_sizes']}")

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(PROCESSED_PATH)
    SPLITS_PATH.write_text(json.dumps(splits), encoding="utf-8")
    PREP_LOG_PATH.write_text(json.dumps(log, indent=2, ensure_ascii=False), encoding="utf-8")
    say(f"Saved {PROCESSED_PATH.name}, {SPLITS_PATH.name}, {PREP_LOG_PATH.name}")
    return log


def load_splits(include_test: bool = False):
    """Return (X_train, y_train, X_val, y_val) - the single shared split for every model.

    The test set is returned (as two extra items) only when include_test=True;
    it must not be used before the final evaluation.
    """
    if not (PROCESSED_PATH.exists() and SPLITS_PATH.exists()):
        prepare_data()
    data = pd.read_parquet(PROCESSED_PATH)
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    features = [c for c in data.columns if c not in ("Label", "Label_original")]
    out = []
    for name in ("train", "val") + (("test",) if include_test else ()):
        part = data.loc[splits[name]]
        out += [part[features], part["Label"]]
    return tuple(out)


if __name__ == "__main__":
    prepare_data(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_DATA_DIR)

"""UNSW-NB15 loading and preprocessing shared by every checkpoint-2 script.

Preprocessing (mandatory for checkpoint 2):
  * strip() column names and `attack_cat` values; "Backdoors" -> "Backdoor".
  * drop `id` (row order leaks the label) and `label` (binary copy of the target).
  * `proto`, `service`, `state` -> OrdinalEncoder (unknown -> -1) inside an sklearn Pipeline.
  * no scaling, no resampling. Seed 42 everywhere.

File names: in this copy of the dataset the two "official" files are swapped
(UNSW_NB15_training-set.csv has 82,332 rows, UNSW_NB15_testing-set.csv has 175,341).
The published split is 175,341 train / 82,332 test, so the official TRAIN set is the
larger file. load_raw() assigns train/test by row count and records which file is which.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

SEED = 42
HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
DATA_DIR = REPO_ROOT / "dataset" / "UNSW_NB15"
FILES = ("UNSW_NB15_training-set.csv", "UNSW_NB15_testing-set.csv")
OFFICIAL_TRAIN_ROWS, OFFICIAL_TEST_ROWS = 175_341, 82_332

TARGET = "attack_cat"
DROP_COLS = ["id", "label"]
CAT_COLS = ["proto", "service", "state"]
TTL_COLS = ["sttl", "dttl", "ct_state_ttl"]
LABEL_FIXES = {"Backdoors": "Backdoor"}


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig", low_memory=False)      # files start with a UTF-8 BOM
    df.columns = [c.strip() for c in df.columns]
    df[TARGET] = df[TARGET].astype(str).str.strip().replace(LABEL_FIXES)
    return df


def load_raw(data_dir: Path | str = DATA_DIR):
    """Return (train_df, test_df, info). Train = the larger file (official 175,341-row train set)."""
    data_dir = Path(data_dir)
    frames = {name: _read(data_dir / name) for name in FILES}
    train_file, test_file = sorted(frames, key=lambda n: len(frames[n]), reverse=True)
    train, test = frames[train_file], frames[test_file]
    info = {"train_file": train_file, "train_rows": len(train), "test_file": test_file, "test_rows": len(test),
            "file_names_swapped": train_file != "UNSW_NB15_training-set.csv",
            "matches_official_sizes": (len(train), len(test)) == (OFFICIAL_TRAIN_ROWS, OFFICIAL_TEST_ROWS)}
    return train, test, info


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in DROP_COLS + [TARGET]]


def split_xy(df: pd.DataFrame):
    return df[feature_columns(df)], df[TARGET]


def load_train(data_dir: Path | str = DATA_DIR):
    """(X_train, y_train) of the official train set - the only data models may see before the final test."""
    train, _, _ = load_raw(data_dir)
    return split_xy(train)


def load_test(data_dir: Path | str = DATA_DIR):
    """(X_test, y_test) of the official test set. Use ONLY for the final evaluation."""
    _, test, _ = load_raw(data_dir)
    return split_xy(test)


def stratified_sample(X: pd.DataFrame, y: pd.Series, n: int, seed: int = SEED):
    """Stratified subsample of n rows (returns the full data if n >= len(y))."""
    if n >= len(y):
        return X, y
    X_s, _, y_s, _ = train_test_split(X, y, train_size=n, stratify=y, random_state=seed)
    return X_s, y_s


def make_pipeline(estimator, features: list[str]) -> Pipeline:
    """OrdinalEncoder for the categorical columns among `features`, other columns passed through unchanged."""
    cats = [c for c in CAT_COLS if c in features]
    nums = [c for c in features if c not in cats]
    transformers = []
    if cats:
        transformers.append(("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), cats))
    if nums:
        transformers.append(("num", "passthrough", nums))
    pre = ColumnTransformer(transformers, verbose_feature_names_out=False)
    return Pipeline([("prep", pre), ("model", estimator)])

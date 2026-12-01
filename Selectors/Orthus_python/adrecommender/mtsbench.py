"""Helpers for running the recommenders on mTSBench files (``<series>_<split>.csv``)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

LABEL_COLUMN = "is_anomaly"
TIME_COLUMN = "timestamp"
MAX_LENGTH = 25_000
MIN_LENGTH = 500
PAD_LENGTH = 1_000


def series_name(path) -> str:
    """'.../CalIt2/CalIt2_traffic_test.csv' -> 'CalIt2_traffic'."""
    return re.sub(r"_(train|val|test)\.csv$", "", Path(path).name)


def find_series(data_root, split: str) -> List[Path]:
    """All ``*_<split>.csv`` files under ``data_root`` (recursive), sorted by name."""
    return sorted(Path(data_root).rglob(f"*_{split}.csv"), key=lambda p: p.name.lower())


def prepare_series(df: pd.DataFrame) -> pd.DataFrame:
    """Same preprocessing for every split: drop the label column, replace
    NaN / inf by 0, drop constant channels, keep the middle 25,000 rows of long
    series, and repeat series shorter than 500 rows up to 1,000 rows."""
    df = df.drop(columns=[LABEL_COLUMN], errors="ignore").copy()
    values = [c for c in df.columns if c != TIME_COLUMN]
    df[values] = df[values].apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan).fillna(0)
    keep = [c for c in df.columns if c == TIME_COLUMN or df[c].nunique() > 1]
    df = df.loc[:, keep]
    if len(df) > MAX_LENGTH:
        start = (len(df) - MAX_LENGTH) // 2
        df = df.iloc[start:start + MAX_LENGTH]
    if 0 < len(df) < MIN_LENGTH:
        df = pd.concat([df] * int(np.ceil(PAD_LENGTH / len(df))), ignore_index=True).iloc[:PAD_LENGTH]
    return df.reset_index(drop=True)


def align_by_name(performance: pd.DataFrame, metafeatures: pd.DataFrame,
                  name_col: str = "series", perf_name_col: str = "Dataset") -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Pair performance rows and meta-feature rows by series name (case-insensitive).
    Returns (performance values, meta-feature values, names); unmatched rows are dropped."""
    p = performance.assign(_key=performance[perf_name_col].astype(str).str.lower())
    m = metafeatures.assign(_key=metafeatures[name_col].astype(str).str.lower())
    keys = [k for k in p["_key"] if k in set(m["_key"])]
    p = p.set_index("_key").loc[keys]
    m = m.drop_duplicates("_key").set_index("_key").loc[keys]
    names = p[perf_name_col].tolist()
    return (p.drop(columns=[perf_name_col]).reset_index(drop=True),
            m.drop(columns=[name_col]).reset_index(drop=True), names)

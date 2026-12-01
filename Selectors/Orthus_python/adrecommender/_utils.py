from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd


PACKAGE_ROOT = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_ROOT / "data"


class OptionalDependencyError(ImportError):
    """Raised when an optional dependency is needed for an API."""


def as_dataframe(x, *, copy: bool = True) -> pd.DataFrame:
    """Return *x* as a data frame without silently losing column names."""

    if isinstance(x, pd.DataFrame):
        return x.copy() if copy else x
    return pd.DataFrame(x)


def normalize(x: Sequence[float]) -> np.ndarray:
    values = np.asarray(x, dtype=float)
    sd = np.nanstd(values, ddof=1)
    if sd == 0 or np.isnan(sd):
        return np.zeros_like(values, dtype=float)
    return (values - np.nanmean(values)) / sd


def rescale(x: Sequence[float]) -> np.ndarray:
    values = np.asarray(x, dtype=float)
    low = np.nanmin(values)
    high = np.nanmax(values)
    if high == low:
        return np.zeros_like(values, dtype=float)
    return (values - low) / (high - low)


def numeric_columns(df: pd.DataFrame, exclude: Iterable[str] = ()) -> List[str]:
    excluded = set(exclude)
    return [
        col
        for col in df.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(df[col])
    ]


def read_lines(path: Path) -> List[str]:
    if not path.exists():
        return []
    return [line.strip() for line in path.read_text().splitlines() if line.strip()]


def ensure_columns(df: pd.DataFrame, columns: Iterable[str], *, context: str) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        missing_s = ", ".join(missing)
        raise ValueError(f"{context} is missing required column(s): {missing_s}")


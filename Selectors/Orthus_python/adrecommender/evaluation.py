from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from ._utils import as_dataframe
from .preprocessing import process_metafeatures
from .recommenders import recommender


def evaluate_recommendations(recs: Sequence[str], perfs) -> pd.DataFrame:
    """Evaluate recommendations against a performance matrix.

    This mirrors ``evaluate_recommendations()`` in R: for each dataset row, it
    returns the recommended configuration, its performance, the row maximum,
    and the percentile position where larger performance is better.
    """

    perf_df = as_dataframe(perfs, copy=False)
    rows = []
    for row_idx, rec in enumerate(list(recs)):
        if rec not in perf_df.columns:
            raise ValueError(f"Recommendation {rec!r} is not a performance column")
        row = perf_df.iloc[row_idx]
        value = float(row[rec])
        percentile = round(float(np.sum(value >= row.to_numpy(dtype=float))) / len(row), 2) * 100
        rows.append(
            {
                "recommendation": rec,
                "performance": value,
                "performance_max": float(np.nanmax(row.to_numpy(dtype=float))),
                "percentile": percentile,
            }
        )
    return pd.DataFrame(rows)


def fit_and_evaluate_recommender(
    rec_type: str,
    train_performance,
    train_metafeatures,
    test_performance,
    test_metafeatures,
    **fit_kwargs,
) -> pd.DataFrame:
    rec = recommender(rec_type).fit(train_performance, train_metafeatures, **fit_kwargs)
    predictions = rec.predict(test_metafeatures)
    return evaluate_recommendations(predictions, test_performance)


def analyze_split(dat_split, rec_type: str, **fit_kwargs) -> pd.DataFrame:
    """Run a recommender on a split dictionary produced by ``data.py`` helpers."""

    train = dat_split["train"]
    test = dat_split["test"]
    processed = process_metafeatures(train["metafeatures"], test["metafeatures"], rec_type)
    result = fit_and_evaluate_recommender(
        rec_type,
        train["performance"],
        processed.train,
        test["performance"],
        processed.test,
        **fit_kwargs,
    )
    for col in ("provider", "dataset"):
        if col in test:
            result[col] = list(test[col])
    result["recommender"] = rec_type
    return result


def _bind_result_frames(results) -> pd.DataFrame:
    if isinstance(results, pd.DataFrame):
        return results.copy()
    return pd.concat([as_dataframe(x) for x in results], ignore_index=True)


def get_percentile_matrix(results) -> pd.DataFrame:
    """Create the wide percentile matrix used by the paper scripts."""

    df = _bind_result_frames(results)
    df = df.copy()
    df["index"] = df.groupby(["recommender", "dataset"]).cumcount() + 1
    return df.loc[:, ["recommender", "percentile", "dataset", "index"]].pivot(
        index=["dataset", "index"],
        columns="recommender",
        values="percentile",
    ).reset_index()


def get_performance_matrix(results) -> pd.DataFrame:
    """Create the wide performance matrix used by the paper scripts."""

    df = _bind_result_frames(results)
    df = df.copy()
    df["index"] = df.groupby(["recommender", "dataset"]).cumcount() + 1
    return df.loc[:, ["recommender", "performance", "performance_max", "dataset", "index"]].pivot(
        index=["dataset", "index", "performance_max"],
        columns="recommender",
        values="performance",
    ).reset_index()

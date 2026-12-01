from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from ._utils import as_dataframe


@dataclass
class ProcessedMetafeatures:
    train: pd.DataFrame
    test: pd.DataFrame


def _drop_zero_variance(train: pd.DataFrame, test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    keep = [col for col in train.columns if train[col].nunique(dropna=False) > 1]
    return train.loc[:, keep], test.loc[:, keep]


def _scaled_frames(train: pd.DataFrame, test: pd.DataFrame, scaler) -> Tuple[pd.DataFrame, pd.DataFrame]:
    train_arr = scaler.fit_transform(train)
    test_arr = scaler.transform(test)
    return (
        pd.DataFrame(train_arr, columns=train.columns, index=train.index),
        pd.DataFrame(test_arr, columns=train.columns, index=test.index),
    )


def process_metafeatures(train_metafeatures, test_metafeatures, rec_type: str) -> ProcessedMetafeatures:
    """Apply the same recommender-specific preprocessing used by the R code.

    The original R helper contained interactive ``browser()`` calls and a typo
    in the overflow clamp. This Python port keeps the intended behavior and
    raises ordinary exceptions for invalid values.
    """

    train = as_dataframe(train_metafeatures)
    test = as_dataframe(test_metafeatures)

    if rec_type == "nearest_neighbor":
        train, test = _drop_zero_variance(train, test)
        train, test = _scaled_frames(train, test, StandardScaler())

    if rec_type == "metaod":
        train, test = _drop_zero_variance(train, test)
        train, test = _scaled_frames(train, test, MinMaxScaler())
        if not np.isfinite(train.to_numpy(dtype=float)).all():
            raise ValueError("Bad values in train metafeatures during metaod preprocessing")
        if not np.isfinite(test.to_numpy(dtype=float)).all():
            raise ValueError("Bad values in test metafeatures during metaod preprocessing")
        finfo = np.finfo(np.float32)
        train = train.clip(lower=finfo.min / 10, upper=finfo.max / 10)
        test = test.clip(lower=finfo.min / 10, upper=finfo.max / 10)

    return ProcessedMetafeatures(train=train, test=test)


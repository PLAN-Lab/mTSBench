"""Dataset meta-features: catch22 summaries (default) and MetaOD meta-features (optional)."""

from __future__ import annotations

import importlib
from typing import Optional

import numpy as np
import pandas as pd

from ._utils import OptionalDependencyError, as_dataframe, normalize

SUMMARY_STATS = ("min", "q25", "mean", "q75", "max")


def _catch22_module():
    for name in ("pycatch22", "catch22"):
        try:
            return importlib.import_module(name)
        except ImportError:
            continue
    raise OptionalDependencyError("catch22 meta-features need pycatch22: pip install pycatch22")


def sanitize_metafeatures_metaod(x) -> pd.DataFrame:
    df = as_dataframe(x)
    prefixes = ("moment_5", "moment_6", "moment_7", "moment_8", "moment_9", "moment_10")
    df = df.drop(columns=[col for col in df.columns if col.startswith(prefixes)], errors="ignore")
    if "quant_coeff_disp" in df:
        df["quant_coeff_disp"] = df["quant_coeff_disp"].replace([np.inf, -np.inf], np.nan).fillna(0)
    if "normality_p_skewness" in df:
        df["normality_p_skewness"] = df["normality_p_skewness"].replace([np.inf, -np.inf], np.nan).fillna(0)
    if "normality_p_kurtosis" in df:
        df["normality_p_kurtosis"] = df["normality_p_kurtosis"].replace([np.inf, -np.inf], np.nan).fillna(-3)
    return df


def get_metafeatures_metaod(x, scale_data: bool = False) -> pd.DataFrame:
    """MetaOD meta-features of a multivariate series (rows = time, columns = channels). Needs pyod."""
    try:
        module = importlib.import_module("adrecommender._metaod.metaod_metafeatures")
    except ImportError as exc:
        raise OptionalDependencyError("MetaOD meta-features need pyod: pip install pyod") from exc
    df = as_dataframe(x)
    if scale_data:
        df = pd.DataFrame({col: normalize(df[col]) for col in df.columns}, index=df.index)
    values, names = module.generate_meta_features(df.to_numpy(dtype=float))
    return pd.DataFrame([values], columns=list(names))


def get_metafeatures_catch22(x, time_var_name: Optional[str] = "timestamp", scale_data: bool = False) -> pd.DataFrame:
    """catch22 features of every channel, summarised over channels by
    min / 25% quantile / mean / 75% quantile / max (22 x 5 = 110 columns).

    Feature names follow pycatch22, which differ from the R package (theft /
    Rcatch22) for 8 of the 22 features, and several values differ as well, so
    do not mix meta-features computed in R and in Python.
    """
    catch22 = _catch22_module()
    df = as_dataframe(x)
    value_cols = [col for col in df.columns if col != time_var_name]
    by_feature = {}
    for col in value_cols:
        values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        if scale_data:
            values = normalize(values)
        result = catch22.catch22_all(values.tolist())
        for name, value in zip(result["names"], result["values"]):
            by_feature.setdefault(name, []).append(value)
    out = {}
    for name, values in by_feature.items():
        arr = np.asarray(values, dtype=float)
        out[f"{name}_min"] = np.nanmin(arr)
        out[f"{name}_q25"] = np.nanquantile(arr, 0.25)
        out[f"{name}_mean"] = np.nanmean(arr)
        out[f"{name}_q75"] = np.nanquantile(arr, 0.75)
        out[f"{name}_max"] = np.nanmax(arr)
    return pd.DataFrame([out])


def get_metafeatures(
    x,
    include_metaod: bool = False,
    include_catch22: bool = True,
    scale_data: bool = False,
    process_metaod_vars: bool = True,
    time_var: Optional[str] = "timestamp",
) -> pd.DataFrame:
    """Meta-features of one multivariate series. ``time_var`` names a time
    column to ignore (it is skipped if absent)."""
    if not include_metaod and not include_catch22:
        raise ValueError("Select at least one meta-feature set: MetaOD or catch22.")
    df = as_dataframe(x)
    pieces = []
    if include_metaod:
        metaod = get_metafeatures_metaod(df.drop(columns=[time_var], errors="ignore"), scale_data=scale_data)
        pieces.append(sanitize_metafeatures_metaod(metaod) if process_metaod_vars else metaod)
    if include_catch22:
        pieces.append(get_metafeatures_catch22(df, time_var_name=time_var, scale_data=scale_data))
    return pd.concat(pieces, axis=1)

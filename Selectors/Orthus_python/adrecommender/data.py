from __future__ import annotations

from pathlib import Path
from typing import List, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, ShuffleSplit, StratifiedKFold, train_test_split as sklearn_train_test_split

from ._utils import DATA_DIR, ensure_columns, numeric_columns, read_lines
from .metafeatures import sanitize_metafeatures_metaod


class DataNotAvailableError(FileNotFoundError):
    """Raised when exported Python data files are not available."""


def get_provider_names() -> List[str]:
    return ["Benchmark", "BGP", "SMD", "Water"]


def _providers_as_list(providers) -> List[str]:
    if isinstance(providers, str) and providers == "all":
        return get_provider_names()
    if isinstance(providers, str):
        providers = [providers]
    providers = list(providers)
    bad = sorted(set(providers) - set(get_provider_names()))
    if bad:
        raise ValueError('providers must be one of "all", "Benchmark", "BGP", "SMD" or "Water"')
    return providers


def _table_path(name: str, data_dir=None) -> Path:
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    for suffix in (".parquet", ".csv", ".pkl"):
        path = root / f"{name}{suffix}"
        if path.exists():
            return path
    raise DataNotAvailableError(
        f"Could not find the bundled {name!r} data under {root}. "
        "Pass data_dir=..., or call the recommenders with your own data frames."
    )


def _read_table(name: str, data_dir=None) -> pd.DataFrame:
    path = _table_path(name, data_dir=data_dir)
    if path.suffix == ".parquet":
        return pd.read_parquet(path)
    if path.suffix == ".pkl":
        return pd.read_pickle(path)
    return pd.read_csv(path)


def _metafeature_columns(kind: str, df: pd.DataFrame, data_dir=None) -> List[str]:
    root = Path(data_dir) if data_dir is not None else DATA_DIR
    columns = read_lines(root / f"{kind}_columns.txt")
    if columns:
        return [col for col in columns if col in df.columns]
    id_cols = {"provider", "instance", "node", "scaled_data", "dataset"}
    return numeric_columns(df, exclude=id_cols)


def get_precomputed_performance(
    providers="all",
    wide: bool = True,
    metric: str = "affiliation_pr_auc",
    data_dir=None,
) -> pd.DataFrame:
    selected_providers = _providers_as_list(providers)
    if metric not in {"all", "affiliation_pr_auc", "pr_auc", "roc"}:
        raise ValueError('metric must be one of "all", "affiliation_pr_auc", "pr_auc" or "roc"')
    if metric == "all" and wide:
        raise ValueError('If wide = True, metric cannot be "all"')

    perf = _read_table("performance", data_dir=data_dir)
    ensure_columns(perf, ["prov", "dataset", "algorithm", "configuration"], context="performance")
    metrics = ["affiliation_pr_auc", "pr_auc", "roc"] if metric == "all" else [metric]
    ensure_columns(perf, metrics, context="performance")

    out = perf.loc[perf["prov"].isin(selected_providers), ["dataset", "algorithm", "configuration", *metrics]]
    if wide:
        dataset_order = pd.Index(out["dataset"].drop_duplicates())
        column_order_df = out.loc[:, ["algorithm", "configuration"]].drop_duplicates()
        column_order = pd.MultiIndex.from_frame(column_order_df)
        out = out.pivot(index="dataset", columns=["algorithm", "configuration"], values=metric)
        out = out.reindex(index=dataset_order, columns=column_order)
        out.columns = [f"{alg}_{conf}" for alg, conf in out.columns]
        out = out.reset_index()
    return out.reset_index(drop=True)


def get_precomputed_metafeatures(
    providers="all",
    include_metaod: bool = True,
    include_c22: bool = True,
    sanitize: bool = True,
    scale: bool = True,
    data_dir=None,
) -> pd.DataFrame:
    if not include_metaod and not include_c22:
        raise ValueError("At least one metafeature set must be selected")
    selected_providers = _providers_as_list(providers)
    mfs = _read_table("metafeatures", data_dir=data_dir)
    ensure_columns(mfs, ["provider", "instance", "node"], context="metafeatures")
    mfs = pd.concat(
        [mfs.loc[mfs["provider"] == provider] for provider in selected_providers],
        ignore_index=True,
    )

    id_cols = ["provider", "instance", "node"]
    passthrough_cols = ["scaled_data"] if "scaled_data" in mfs.columns else []
    selected_cols: List[str] = []
    if include_metaod:
        selected_cols.extend(_metafeature_columns("metaod", mfs, data_dir=data_dir))
    if include_c22:
        selected_cols.extend(_metafeature_columns("catch22", mfs, data_dir=data_dir))
    selected_cols = list(dict.fromkeys(selected_cols))
    if not selected_cols:
        selected_cols = numeric_columns(mfs, exclude=[*id_cols, "scaled_data", "dataset"])

    right = mfs.loc[:, [*passthrough_cols, *selected_cols]].copy()
    if sanitize:
        right = sanitize_metafeatures_metaod(right)
    if scale:
        for col in right.columns:
            values = pd.to_numeric(right[col], errors="coerce")
            low = values.min()
            high = values.max()
            right[col] = 0.0 if high == low else (values - low) / (high - low)
    return pd.concat([mfs.loc[:, id_cols].reset_index(drop=True), right.reset_index(drop=True)], axis=1)


def get_data(
    providers="all",
    metric: str = "affiliation_pr_auc",
    mfs_metaod: bool = True,
    mfs_catch22: bool = True,
    mfs_scaled: bool = False,
    train_test_split: bool = False,
    seed=None,
    data_dir=None,
):
    perf = get_precomputed_performance(providers=providers, metric=metric, data_dir=data_dir)
    perf = perf.sort_values("dataset").reset_index(drop=True)
    datasets = perf["dataset"].copy()
    perf_values = perf.drop(columns=["dataset"])

    mfs = get_precomputed_metafeatures(
        providers=providers,
        include_metaod=mfs_metaod,
        include_c22=mfs_catch22,
        scale=mfs_scaled,
        data_dir=data_dir,
    )
    mfs["dataset"] = mfs[["provider", "instance", "node"]].astype(str).agg("-".join, axis=1)
    mfs = mfs.loc[mfs["dataset"].isin(datasets)]
    mfs = mfs.set_index("dataset").reindex(datasets).reset_index()
    mfs_values = mfs.drop(columns=["provider", "instance", "node", "dataset", "scaled_data"], errors="ignore")

    if train_test_split:
        indices = np.arange(len(perf_values))
        train_idx, test_idx = train_test_split_fn(indices, seed=seed)
        return {
            "train": {
                "performance": perf_values.iloc[train_idx].reset_index(drop=True),
                "metafeatures": mfs_values.iloc[train_idx].reset_index(drop=True),
            },
            "test": {
                "performance": perf_values.iloc[test_idx].reset_index(drop=True),
                "metafeatures": mfs_values.iloc[test_idx].reset_index(drop=True),
            },
            "datasets": datasets.tolist(),
            "configurations": list(perf_values.columns),
        }

    return {
        "performance": perf_values,
        "metafeatures": mfs_values,
        "datasets": datasets.tolist(),
        "configurations": list(perf_values.columns),
    }


def train_test_split_fn(indices: Sequence[int], seed=None):
    train_idx, test_idx = sklearn_train_test_split(indices, train_size=0.75, random_state=seed)
    return np.asarray(train_idx), np.asarray(test_idx)


def get_data_from_split(dat_split):
    """Return the train/test performance and metafeature frames from a Python split."""

    return {
        "train": {
            "performance": dat_split["train"]["performance"],
            "metafeatures": dat_split["train"]["metafeatures"].drop(columns=["scaled_data"], errors="ignore"),
        },
        "test": {
            "performance": dat_split["test"]["performance"],
            "metafeatures": dat_split["test"]["metafeatures"].drop(columns=["scaled_data"], errors="ignore"),
        },
    }


def get_train_perf_from_split(dat_split):
    return get_data_from_split(dat_split)["train"]["performance"]


def get_train_mfs_from_split(dat_split):
    return get_data_from_split(dat_split)["train"]["metafeatures"]


def get_test_perf_from_split(dat_split):
    return get_data_from_split(dat_split)["test"]["performance"]


def get_test_mfs_from_split(dat_split):
    return get_data_from_split(dat_split)["test"]["metafeatures"]


def _joined_nested_data(providers, metric, mfs_metaod, mfs_catch22, mfs_scaled, data_dir=None) -> pd.DataFrame:
    perf = get_precomputed_performance(providers=providers, metric=metric, data_dir=data_dir)
    performance_columns = [col for col in perf.columns if col != "dataset"]
    mfs = get_precomputed_metafeatures(
        providers=providers,
        include_metaod=mfs_metaod,
        include_c22=mfs_catch22,
        scale=mfs_scaled,
        data_dir=data_dir,
    )
    mfs["dataset"] = mfs[["provider", "instance", "node"]].astype(str).agg("-".join, axis=1)
    metafeature_columns = [
        col
        for col in mfs.columns
        if col not in {"dataset", "provider", "instance", "node", "scaled_data"}
    ]
    joined = perf.merge(mfs, on="dataset", how="left")
    joined["provider"] = joined["dataset"].astype(str).str.split("-").str[0]
    joined.attrs["performance_columns"] = performance_columns
    joined.attrs["metafeature_columns"] = metafeature_columns
    return joined


def _split_from_indices(joined: pd.DataFrame, train_idx, test_idx) -> dict:
    perf_cols = list(joined.attrs.get("performance_columns", []))
    meta_cols = list(joined.attrs.get("metafeature_columns", []))
    if not perf_cols or not meta_cols:
        id_cols = {"dataset", "provider", "instance", "node", "scaled_data"}
        numeric = numeric_columns(joined, exclude=id_cols)
        midpoint = len(numeric) // 2
        perf_cols, meta_cols = numeric[:midpoint], numeric[midpoint:]
    train = joined.iloc[train_idx]
    test = joined.iloc[test_idx]
    return {
        "train": {
            "performance": train.loc[:, perf_cols].reset_index(drop=True),
            "metafeatures": train.loc[:, meta_cols].reset_index(drop=True),
            "provider": train["provider"].tolist(),
            "dataset": train["dataset"].tolist(),
        },
        "test": {
            "performance": test.loc[:, perf_cols].reset_index(drop=True),
            "metafeatures": test.loc[:, meta_cols].reset_index(drop=True),
            "provider": test["provider"].tolist(),
            "dataset": test["dataset"].tolist(),
        },
    }


def get_data_leave_one_provider_out(
    providers="all",
    metric: str = "affiliation_pr_auc",
    mfs_metaod: bool = True,
    mfs_catch22: bool = True,
    mfs_scaled: bool = False,
    seed=None,
    data_dir=None,
):
    joined = _joined_nested_data(providers, metric, mfs_metaod, mfs_catch22, mfs_scaled, data_dir=data_dir)
    groups = joined["provider"].to_numpy()
    splits = [
        _split_from_indices(joined, train_idx, test_idx)
        for train_idx, test_idx in GroupKFold(n_splits=len(np.unique(groups))).split(joined, groups=groups)
    ]
    return {"data": splits, "providers": groups.tolist()}


def get_data_stratified_kfolds_cv(
    providers="all",
    metric: str = "affiliation_pr_auc",
    mfs_metaod: bool = True,
    mfs_catch22: bool = True,
    mfs_scaled: bool = False,
    k: int = 10,
    repeats: int = 3,
    seed=None,
    data_dir=None,
):
    joined = _joined_nested_data(providers, metric, mfs_metaod, mfs_catch22, mfs_scaled, data_dir=data_dir)
    rng = np.random.RandomState(seed)
    splits = []
    for _ in range(repeats):
        kfold = StratifiedKFold(n_splits=k, shuffle=True, random_state=int(rng.randint(0, 2**31 - 1)))
        splits.extend(_split_from_indices(joined, tr, te) for tr, te in kfold.split(joined, joined["provider"]))
    return {"data": splits, "providers": joined["provider"].tolist()}


def get_data_mc_cv(
    providers="all",
    metric: str = "affiliation_pr_auc",
    mfs_metaod: bool = True,
    mfs_catch22: bool = True,
    mfs_scaled: bool = False,
    prop: float = 0.75,
    times: int = 25,
    seed=None,
    data_dir=None,
):
    joined = _joined_nested_data(providers, metric, mfs_metaod, mfs_catch22, mfs_scaled, data_dir=data_dir)
    splitter = ShuffleSplit(n_splits=times, train_size=prop, random_state=seed)
    splits = [_split_from_indices(joined, tr, te) for tr, te in splitter.split(joined)]
    return {"data": splits, "providers": joined["provider"].tolist()}


def prepare_parallelization():
    """No-op kept for API compatibility with the original package.

    Python callers can choose multiprocessing/joblib strategies directly where
    needed; the recommender implementations here run synchronously.
    """

    return None

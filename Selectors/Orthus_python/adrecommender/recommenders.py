"""Model recommenders: a standalone Python implementation of ADRecommender.

Available recommenders (``recommender(name)``): ``global_best``,
``nearest_neighbor``, ``regression``, ``u_regression``, ``u_regression2``,
``cfact``, ``orthus``, ``orthus_tunable`` and ``metaod``.

Every recommender has ``fit(train_performance, train_metafeatures, ...)`` and
``predict(test_metafeatures)``, which returns the top-1 configuration per row.
The model-based recommenders also have ``rank(test_metafeatures, k=None)``,
which returns the configurations ordered from best to worst predicted score.

Randomness is controlled by ``random_state`` in ``fit``: the same value gives
the same output. Results are not identical to the original R package, because
UMAP (umap-learn vs uwot) and random forests (scikit-learn vs ranger) are
different implementations.
"""

from __future__ import annotations

import importlib
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import scipy.linalg
from sklearn.cluster import DBSCAN
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from ._utils import OptionalDependencyError, as_dataframe

DEFAULT_SEED = 7777
# The R predict.orthus() always calls set.seed(7777) before its UMAP projection,
# so the projection used to choose the Orthus head does not depend on the fit seed.
ORTHUS_PREDICT_SEED = 7777


# --------------------------------------------------------------------------- helpers

def _as_series(values) -> pd.Series:
    return pd.Series(list(values), name="recommendation", dtype="object")


def _ranking_frame(scores: np.ndarray, configurations: List[str], k: Optional[int]) -> pd.DataFrame:
    """Order configurations by score (descending) for every row."""
    k = len(configurations) if k is None else min(int(k), len(configurations))
    order = np.argsort(-scores, axis=1, kind="stable")[:, :k]
    names = np.asarray(configurations, dtype=object)[order]
    return pd.DataFrame(names, columns=[f"rec_{i + 1}" for i in range(k)])


_RANGER_ALIASES = {
    "nrounds": "n_estimators",
    "num.trees": "n_estimators",
    "num_trees": "n_estimators",
    "mtry": "max_features",
    "min.bucket": "min_samples_leaf",
    "min_bucket": "min_samples_leaf",
    "num.threads": "n_jobs",
    "num_threads": "n_jobs",
}


def _rf_params(rf_kwargs: dict, seed: int) -> dict:
    """Random-forest settings that follow ranger's regression defaults.

    ranger (used by the R package): 500 trees, mtry = floor(sqrt(p)), bootstrap
    sampling, nodes with at most ``min.node.size = 5`` samples are not split,
    leaves may hold a single sample. In scikit-learn terms that is
    ``min_samples_split = min.node.size + 1`` and ``min_samples_leaf = 1``.
    """
    out = dict(rf_kwargs)
    for src, dst in _RANGER_ALIASES.items():
        if src in out:
            out.setdefault(dst, out.pop(src))
    for src in ("min.node.size", "min_node_size"):
        if src in out:
            out.setdefault("min_samples_split", int(out.pop(src)) + 1)
    out.setdefault("n_estimators", 500)
    out.setdefault("max_features", "sqrt")
    out.setdefault("min_samples_split", 6)
    out.setdefault("min_samples_leaf", 1)
    out.setdefault("n_jobs", 1)
    out["random_state"] = int(seed)
    return out


def _align_features(df, columns: List[str], *, context: str) -> pd.DataFrame:
    out = as_dataframe(df)
    missing = [col for col in columns if col not in out.columns]
    if missing:
        raise ValueError(f"{context} is missing fitted metafeature column(s): {', '.join(missing)}")
    return out.loc[:, columns]


def _drop_constant_features(train: pd.DataFrame, test: Optional[pd.DataFrame] = None):
    keep = [col for col in train.columns if train[col].nunique(dropna=False) > 1]
    train_out = train.loc[:, keep].copy()
    test_out = None if test is None else test.loc[:, keep].copy()
    if not keep:
        train_out = pd.DataFrame({"__constant__": np.zeros(len(train), dtype=float)}, index=train.index)
        if test is not None:
            test_out = pd.DataFrame({"__constant__": np.zeros(len(test), dtype=float)}, index=test.index)
    return train_out if test is None else (train_out, test_out)


def _center_scale(df: pd.DataFrame) -> np.ndarray:
    """caret::preProcess(method = c('zv', 'center', 'scale')): drop constant
    columns, centre, divide by the sample standard deviation (n - 1)."""
    x = _drop_constant_features(df).to_numpy(dtype=float)
    sd = x.std(axis=0, ddof=1)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    return (x - x.mean(axis=0)) / sd


def _umap(x: np.ndarray, *, n_components: int = 10, random_state: int = DEFAULT_SEED) -> np.ndarray:
    """UMAP projection with the uwot defaults used by the R package
    (manhattan metric, 15 neighbours, min_dist = 0.01, no input scaling)."""
    try:
        import umap  # type: ignore
    except ImportError as exc:  # pragma: no cover - umap-learn is a hard dependency
        raise ImportError("Orthus and cFact need umap-learn: pip install umap-learn") from exc
    x = np.asarray(x, dtype=float)
    n_components = max(1, min(n_components, x.shape[0] - 2, x.shape[1]))
    n_neighbors = max(2, min(15, x.shape[0] - 1))
    return umap.UMAP(
        n_components=n_components,
        n_neighbors=n_neighbors,
        metric="manhattan",
        min_dist=0.01,
        n_jobs=1,
        random_state=random_state,
    ).fit_transform(x)


# --------------------------------------------------------------------------- recommenders

class BaseRecommender:
    recommender_type = "base"

    def fit(self, train_performance, train_metafeatures=None, **kwargs):
        raise NotImplementedError

    def predict(self, test_metafeatures, **kwargs):
        raise NotImplementedError

    def _check_fit(self):
        if not getattr(self, "is_fit", False):
            raise RuntimeError("Recommender has not been fit")

    def __repr__(self) -> str:
        state = "fit" if getattr(self, "is_fit", False) else "empty"
        return f"<{self.__class__.__name__} {state}>"


class GlobalBestRecommender(BaseRecommender):
    """Always recommends the configuration with the best median (or mean) training performance."""

    recommender_type = "Global Best"

    def fit(self, train_performance, train_metafeatures=None, median: bool = True, **kwargs):
        perf = as_dataframe(train_performance)
        values = perf.median(axis=0) if median else perf.mean(axis=0)
        self.ranking_ = [str(c) for c in values.sort_values(ascending=False, kind="stable").index]
        self.recommendation_ = self.ranking_[0]
        self.is_fit = True
        return self

    def predict(self, test_metafeatures, **kwargs):
        self._check_fit()
        n = len(as_dataframe(test_metafeatures, copy=False))
        return _as_series([self.recommendation_] * n)

    def rank(self, test_metafeatures, k: Optional[int] = None) -> pd.DataFrame:
        self._check_fit()
        n = len(as_dataframe(test_metafeatures, copy=False))
        k = len(self.ranking_) if k is None else min(int(k), len(self.ranking_))
        return pd.DataFrame([self.ranking_[:k]] * n, columns=[f"rec_{i + 1}" for i in range(k)])


class NearestNeighborRecommender(BaseRecommender):
    """Recommends the best configuration of the closest training dataset in meta-feature space."""

    recommender_type = "Nearest Neighbor"

    def fit(self, train_performance, train_metafeatures, scale_data: bool = True, **kwargs):
        perf = as_dataframe(train_performance)
        mfs = as_dataframe(train_metafeatures)
        self.best_configuration_ = perf.idxmax(axis=1).astype(str).to_numpy()
        ref = _drop_constant_features(mfs)
        self.scaler_ = StandardScaler().fit(ref) if scale_data else None
        ref_arr = self.scaler_.transform(ref) if self.scaler_ is not None else ref.to_numpy(dtype=float)
        self.reference_array_ = np.asarray(ref_arr, dtype=float)
        self.reference_columns_ = list(ref.columns)
        self.is_fit = True
        return self

    def predict(self, test_metafeatures, **kwargs):
        self._check_fit()
        test = as_dataframe(test_metafeatures)
        if self.reference_columns_ == ["__constant__"]:
            query = pd.DataFrame({"__constant__": np.zeros(len(test), dtype=float)}, index=test.index)
        else:
            query = _align_features(test, self.reference_columns_, context="test_metafeatures")
        q = self.scaler_.transform(query) if self.scaler_ is not None else query.to_numpy(dtype=float)
        q = np.asarray(q, dtype=float)
        idx = [int(np.argmin(((self.reference_array_ - row) ** 2).sum(axis=1))) for row in q]
        return _as_series(self.best_configuration_[idx])


class RegressionRecommender(BaseRecommender):
    """One random-forest regressor per configuration; recommends the highest predicted performance."""

    recommender_type = "Regression (RF)"

    def fit(self, train_performance, train_metafeatures, random_state: int = DEFAULT_SEED, **rf_kwargs):
        perf = as_dataframe(train_performance)
        mfs = as_dataframe(train_metafeatures)
        self.models_: Dict[str, RandomForestRegressor] = {}
        for idx, col in enumerate(perf.columns):
            model = RandomForestRegressor(**_rf_params(rf_kwargs, random_state + idx))
            model.fit(mfs, perf[col].to_numpy(dtype=float))
            self.models_[str(col)] = model
        self.configurations_ = [str(col) for col in perf.columns]
        self.feature_columns_ = list(mfs.columns)
        self.is_fit = True
        return self

    def score_matrix(self, test_metafeatures) -> np.ndarray:
        self._check_fit()
        test = _align_features(test_metafeatures, self.feature_columns_, context="test_metafeatures")
        return np.column_stack([self.models_[name].predict(test) for name in self.configurations_])

    def predict(self, test_metafeatures, score: bool = False, **kwargs):
        scores = self.score_matrix(test_metafeatures)
        configs = [self.configurations_[i] for i in scores.argmax(axis=1)]
        if score:
            return pd.DataFrame({"score": scores.max(axis=1), "configuration": configs})
        return _as_series(configs)

    def rank(self, test_metafeatures, k: Optional[int] = None) -> pd.DataFrame:
        return _ranking_frame(self.score_matrix(test_metafeatures), self.configurations_, k)

    def residuals(self, test_metafeatures, test_performance) -> pd.DataFrame:
        scores = self.score_matrix(test_metafeatures)
        perf = as_dataframe(test_performance).reindex(columns=self.configurations_)
        return perf - scores


def regression_rf_get_residuals(object, test_metafeatures, test_performance) -> pd.DataFrame:
    """Residuals (observed - predicted performance) of a fitted RegressionRecommender."""
    if not hasattr(object, "residuals"):
        raise TypeError("object must be a fitted RegressionRecommender")
    return object.residuals(test_metafeatures, test_performance)


class URegressionRecommender(BaseRecommender):
    """URegression: performance matrix ~ U D V' (truncated SVD); random forests
    predict U from meta-features; predicted performance = U_hat D V'."""

    recommender_type = "URegression (RF)"

    def __init__(self, default_n_factors: int = 5):
        self.default_n_factors = default_n_factors

    def fit(self, train_performance, train_metafeatures, n_factors: Optional[int] = None,
            random_state: int = DEFAULT_SEED, **rf_kwargs):
        perf = as_dataframe(train_performance)
        mfs = as_dataframe(train_metafeatures)
        factors = self.default_n_factors if n_factors is None else n_factors
        factors = int(max(1, min(factors, min(perf.shape))))
        u, s, vt = scipy.linalg.svd(perf.to_numpy(dtype=float), full_matrices=False, lapack_driver="gesvd")
        self.dv_ = s[:factors, None] * vt[:factors, :]
        self.models_: List[RandomForestRegressor] = []
        for idx in range(factors):
            model = RandomForestRegressor(**_rf_params(rf_kwargs, random_state + idx))
            model.fit(mfs, u[:, idx])
            self.models_.append(model)
        self.configurations_ = [str(col) for col in perf.columns]
        self.feature_columns_ = list(mfs.columns)
        self.n_factors_ = factors
        self.is_fit = True
        return self

    def score_matrix(self, test_metafeatures) -> np.ndarray:
        self._check_fit()
        test = _align_features(test_metafeatures, self.feature_columns_, context="test_metafeatures")
        u_hat = np.column_stack([model.predict(test) for model in self.models_])
        return u_hat @ self.dv_

    def predict(self, test_metafeatures, score: bool = False, **kwargs):
        scores = self.score_matrix(test_metafeatures)
        configs = [self.configurations_[i] for i in scores.argmax(axis=1)]
        if score:
            return pd.DataFrame({"score": scores.max(axis=1), "configuration": configs})
        return _as_series(configs)

    def rank(self, test_metafeatures, k: Optional[int] = None) -> pd.DataFrame:
        return _ranking_frame(self.score_matrix(test_metafeatures), self.configurations_, k)


class CFactRecommender(BaseRecommender):
    """cFact: clusters the configurations (UMAP + DBSCAN on the transposed
    performance matrix) and fits one URegression model per cluster. The
    recommendation is the configuration with the highest predicted score
    across clusters."""

    recommender_type = "cFact"

    def fit(self, train_performance, train_metafeatures, n_factors: int = 5, eps: float = 1.0,
            min_pts: int = 5, random_state: int = DEFAULT_SEED, **rf_kwargs):
        perf = as_dataframe(train_performance)
        mfs = as_dataframe(train_metafeatures)
        projection = _umap(perf.T.to_numpy(dtype=float), n_components=10, random_state=random_state)
        clusters = DBSCAN(eps=eps, min_samples=min_pts).fit_predict(projection)
        self.cluster_indices_ = clusters
        self.configurations_ = [str(col) for col in perf.columns]
        self.models_: List[URegressionRecommender] = []
        self.model_columns_: List[List[int]] = []
        for i, cluster in enumerate(np.unique(clusters)):
            cols = [j for j, member in enumerate(clusters) if member == cluster]
            model = URegressionRecommender(default_n_factors=n_factors).fit(
                perf.iloc[:, cols], mfs, n_factors=n_factors,
                random_state=random_state + 100 * (i + 1), **rf_kwargs)
            self.models_.append(model)
            self.model_columns_.append(cols)
        self.is_fit = True
        return self

    def score_matrix(self, test_metafeatures) -> np.ndarray:
        """Predicted score of every configuration, each from its own cluster's model."""
        self._check_fit()
        n = len(as_dataframe(test_metafeatures, copy=False))
        scores = np.full((n, len(self.configurations_)), -np.inf)
        for model, cols in zip(self.models_, self.model_columns_):
            scores[:, cols] = model.score_matrix(test_metafeatures)
        return scores

    def predict(self, test_metafeatures, score: bool = False, **kwargs):
        scores = self.score_matrix(test_metafeatures)
        configs = [self.configurations_[i] for i in scores.argmax(axis=1)]
        if score:
            return pd.DataFrame({"score": scores.max(axis=1), "configuration": configs})
        return _as_series(configs)

    def rank(self, test_metafeatures, k: Optional[int] = None) -> pd.DataFrame:
        return _ranking_frame(self.score_matrix(test_metafeatures), self.configurations_, k)


class OrthusRecommender(BaseRecommender):
    """Orthus: two heads. Training and test meta-features are projected
    together with UMAP and clustered with DBSCAN. A test dataset whose cluster
    contains more than ``min_cluster_size`` training datasets is handled by the
    local head (cFact); otherwise by the global head (URegression, 2 factors)."""

    recommender_type = "Orthus"

    def __init__(self, eps: float = 1.0, min_pts: int = 5, min_cluster_size: int = 10):
        self.eps = eps
        self.min_pts = min_pts
        self.min_cluster_size = min_cluster_size

    def fit(self, train_performance, train_metafeatures, eps: Optional[float] = None,
            min_pts: Optional[int] = None, random_state: int = DEFAULT_SEED, **rf_kwargs):
        if "minpts" in rf_kwargs:          # spelling used by the R orthus_tunable
            min_pts = rf_kwargs.pop("minpts")
        if eps is not None:
            self.eps = eps
        if min_pts is not None:
            self.min_pts = min_pts
        n_factors = rf_kwargs.pop("n_factors", 5)
        self.local_head_ = CFactRecommender().fit(
            train_performance, train_metafeatures, n_factors=n_factors,
            random_state=random_state, **rf_kwargs)
        self.global_head_ = URegressionRecommender(default_n_factors=2).fit(
            train_performance, train_metafeatures, n_factors=2,
            random_state=random_state + 50, **rf_kwargs)
        self.train_metafeatures_ = as_dataframe(train_metafeatures)
        self.feature_columns_ = list(self.train_metafeatures_.columns)
        self.is_fit = True
        return self

    def heads(self, test_metafeatures) -> pd.Series:
        """Which head ('local' = cFact, 'global' = URegression) handles each test row."""
        self._check_fit()
        test = _align_features(test_metafeatures, self.feature_columns_, context="test_metafeatures")
        train = self.train_metafeatures_
        combined = pd.concat([train, test], axis=0, ignore_index=True)
        projection = _umap(_center_scale(combined), n_components=10, random_state=ORTHUS_PREDICT_SEED)
        clusters = DBSCAN(eps=self.eps, min_samples=self.min_pts).fit_predict(projection)
        train_clusters, test_clusters = clusters[: len(train)], clusters[len(train):]
        n_train = {c: int(np.sum(train_clusters == c)) for c in np.unique(test_clusters)}
        return pd.Series(["local" if n_train[c] > self.min_cluster_size else "global" for c in test_clusters],
                         name="head")

    def _by_head(self, test_metafeatures, fn):
        test = _align_features(test_metafeatures, self.feature_columns_, context="test_metafeatures")
        heads = self.heads(test).to_numpy()
        parts = []
        for head_name, head in (("local", self.local_head_), ("global", self.global_head_)):
            idx = np.where(heads == head_name)[0]
            if len(idx):
                part = fn(head, test.iloc[idx])
                part.index = idx
                parts.append(part)
        return pd.concat(parts).sort_index()

    def predict(self, test_metafeatures, score: bool = False, **kwargs):
        if score:
            return self._by_head(test_metafeatures, lambda h, x: h.predict(x, score=True)).reset_index(drop=True)
        out = self._by_head(test_metafeatures, lambda h, x: h.predict(x))
        return _as_series(out.to_numpy())

    def rank(self, test_metafeatures, k: Optional[int] = None) -> pd.DataFrame:
        return self._by_head(test_metafeatures, lambda h, x: h.rank(x, k=k)).reset_index(drop=True)


class MetaODRecommender(BaseRecommender):
    """MetaOD (Zhao et al.), using the bundled MetaOD implementation."""

    recommender_type = "MetaOD"

    def fit(self, train_performance, train_metafeatures, n_factors: int = 5, **kwargs):
        module = importlib.import_module("adrecommender._metaod.metaod_recommender")
        perf = as_dataframe(train_performance)
        mfs = as_dataframe(train_metafeatures)
        factors = int(max(1, min(n_factors, min(mfs.shape))))
        self.scaler_ = MinMaxScaler().fit(mfs)
        self.recommender_ = module.MetaODClass(
            train_performance=perf.to_numpy(dtype=float), verbose=False, n_factors=factors,
        ).train(meta_features=self.scaler_.transform(mfs))
        self.configurations_ = [str(col) for col in perf.columns]
        self.feature_columns_ = list(mfs.columns)
        self.is_fit = True
        return self

    def score_matrix(self, test_metafeatures) -> np.ndarray:
        self._check_fit()
        test = _align_features(test_metafeatures, self.feature_columns_, context="test_metafeatures")
        return np.asarray(self.recommender_.predict(self.scaler_.transform(test)), dtype=float)

    def predict(self, test_metafeatures, **kwargs):
        scores = self.score_matrix(test_metafeatures)
        return _as_series([self.configurations_[i] for i in scores.argmax(axis=1)])

    def rank(self, test_metafeatures, k: Optional[int] = None) -> pd.DataFrame:
        return _ranking_frame(self.score_matrix(test_metafeatures), self.configurations_, k)


def recommender(rec_type: str) -> BaseRecommender:
    """Create an empty recommender by name (same names as the R package)."""
    factories = {
        "global_best": GlobalBestRecommender,
        "nearest_neighbor": NearestNeighborRecommender,
        "regression": RegressionRecommender,
        "u_regression": URegressionRecommender,
        "u_regression2": lambda: URegressionRecommender(default_n_factors=2),
        "cfact": CFactRecommender,
        "orthus": OrthusRecommender,
        "orthus_tunable": OrthusRecommender,
        "metaod": MetaODRecommender,
    }
    if rec_type not in factories:
        raise ValueError(f"Unknown recommender {rec_type!r}. Available: {', '.join(sorted(factories))}")
    return factories[rec_type]()

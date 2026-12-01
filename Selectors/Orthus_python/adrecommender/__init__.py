"""Standalone Python implementation of ADRecommender (Orthus, cFact, URegression, ...).

    from adrecommender import recommender, get_metafeatures
    rec = recommender("orthus").fit(train_performance, train_metafeatures, random_state=7777)
    rec.predict(test_metafeatures)        # top-1 configuration per row
    rec.rank(test_metafeatures, k=3)      # top-3 configurations per row
"""

from .data import (
    DataNotAvailableError,
    get_data,
    get_data_from_split,
    get_data_leave_one_provider_out,
    get_data_mc_cv,
    get_data_stratified_kfolds_cv,
    get_precomputed_metafeatures,
    get_precomputed_performance,
    get_provider_names,
    get_test_mfs_from_split,
    get_test_perf_from_split,
    get_train_mfs_from_split,
    get_train_perf_from_split,
    prepare_parallelization,
)
from .evaluation import (
    analyze_split,
    evaluate_recommendations,
    fit_and_evaluate_recommender,
    get_percentile_matrix,
    get_performance_matrix,
)
from .metafeatures import (
    get_metafeatures,
    get_metafeatures_catch22,
    get_metafeatures_metaod,
    sanitize_metafeatures_metaod,
)
from .recommenders import DEFAULT_SEED, recommender, regression_rf_get_residuals

__version__ = "1.0.0"

__all__ = [
    "DEFAULT_SEED",
    "DataNotAvailableError",
    "analyze_split",
    "evaluate_recommendations",
    "fit_and_evaluate_recommender",
    "get_data",
    "get_data_from_split",
    "get_data_leave_one_provider_out",
    "get_data_mc_cv",
    "get_data_stratified_kfolds_cv",
    "get_metafeatures",
    "get_metafeatures_catch22",
    "get_metafeatures_metaod",
    "get_percentile_matrix",
    "get_performance_matrix",
    "get_precomputed_metafeatures",
    "get_precomputed_performance",
    "get_provider_names",
    "get_test_mfs_from_split",
    "get_test_perf_from_split",
    "get_train_mfs_from_split",
    "get_train_perf_from_split",
    "prepare_parallelization",
    "recommender",
    "regression_rf_get_residuals",
    "sanitize_metafeatures_metaod",
]

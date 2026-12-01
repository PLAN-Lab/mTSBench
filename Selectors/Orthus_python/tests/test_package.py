import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from adrecommender import (
    evaluate_recommendations,
    get_data,
    get_data_stratified_kfolds_cv,
    get_metafeatures,
    get_percentile_matrix,
    get_performance_matrix,
    get_precomputed_metafeatures,
    get_precomputed_performance,
    recommender,
    regression_rf_get_residuals,
)
from adrecommender.mtsbench import align_by_name, prepare_series, series_name


def synthetic_data(n=24, n_configs=6, n_features=5, seed=0):
    rng = np.random.RandomState(seed)
    mfs = pd.DataFrame(rng.randn(n, n_features), columns=[f"mf_{i}" for i in range(n_features)])
    w = rng.randn(n_features, n_configs)
    perf = pd.DataFrame(1 / (1 + np.exp(-(mfs.to_numpy() @ w))), columns=[f"algo_{j}" for j in range(n_configs)])
    return perf, mfs


class RecommenderTests(unittest.TestCase):
    def test_global_best_and_evaluation(self):
        perf, mfs = synthetic_data()
        rec = recommender("global_best").fit(perf, mfs)
        pred = rec.predict(mfs.iloc[:2])
        self.assertEqual(list(pred), [str(perf.median().idxmax())] * 2)
        scores = evaluate_recommendations(pred, perf.iloc[:2])
        self.assertEqual(list(scores.columns), ["recommendation", "performance", "performance_max", "percentile"])

    def test_model_recommenders_run_and_rank_matches_predict(self):
        perf, mfs = synthetic_data()
        for name in ("regression", "u_regression", "cfact", "orthus"):
            with self.subTest(name=name):
                rec = recommender(name).fit(perf.iloc[:20], mfs.iloc[:20], n_estimators=20)
                pred = rec.predict(mfs.iloc[20:])
                ranking = rec.rank(mfs.iloc[20:])
                self.assertEqual(len(pred), 4)
                self.assertEqual(ranking.shape, (4, perf.shape[1]))
                self.assertEqual(list(ranking["rec_1"]), list(pred))
                self.assertTrue(all(sorted(r) == sorted(perf.columns) for r in ranking.to_numpy().tolist()))
                self.assertEqual(rec.rank(mfs.iloc[20:], k=3).shape, (4, 3))

    def test_same_seed_same_output(self):
        perf, mfs = synthetic_data()
        a = recommender("orthus").fit(perf.iloc[:20], mfs.iloc[:20], random_state=1, n_estimators=20).rank(mfs.iloc[20:])
        b = recommender("orthus").fit(perf.iloc[:20], mfs.iloc[:20], random_state=1, n_estimators=20).rank(mfs.iloc[20:])
        pd.testing.assert_frame_equal(a, b)

    def test_orthus_heads(self):
        perf, mfs = synthetic_data()
        rec = recommender("orthus").fit(perf.iloc[:20], mfs.iloc[:20], n_estimators=20)
        heads = rec.heads(mfs.iloc[20:])
        self.assertTrue(set(heads) <= {"local", "global"})

    def test_orthus_tunable_accepts_clustering_parameters(self):
        perf, mfs = synthetic_data()
        rec = recommender("orthus_tunable").fit(perf.iloc[:20], mfs.iloc[:20], eps=0.5, minpts=2, n_estimators=20)
        self.assertEqual((rec.eps, rec.min_pts), (0.5, 2))
        self.assertEqual(len(rec.predict(mfs.iloc[20:])), 4)

    def test_regression_residuals(self):
        perf, mfs = synthetic_data()
        rec = recommender("regression").fit(perf, mfs, n_estimators=20)
        self.assertEqual(regression_rf_get_residuals(rec, mfs.iloc[:3], perf.iloc[:3]).shape, (3, perf.shape[1]))

    def test_nearest_neighbor_handles_constant_metafeatures(self):
        perf, _ = synthetic_data()
        mfs = pd.DataFrame({"constant": np.ones(len(perf))})
        self.assertEqual(len(recommender("nearest_neighbor").fit(perf, mfs).predict(mfs.iloc[:2])), 2)

    def test_unknown_recommender(self):
        with self.assertRaises(ValueError):
            recommender("does_not_exist")


class MetafeatureTests(unittest.TestCase):
    def test_catch22_metafeatures(self):
        rng = np.random.RandomState(0)
        df = pd.DataFrame({"timestamp": np.arange(600), "a": rng.randn(600).cumsum(), "b": rng.randn(600)})
        mf = get_metafeatures(df)
        self.assertEqual(mf.shape, (1, 110))
        self.assertTrue(np.isfinite(mf.to_numpy()).all())


class MTSBenchHelperTests(unittest.TestCase):
    def test_series_name(self):
        self.assertEqual(series_name("x/CalIt2/CalIt2_traffic_test.csv"), "CalIt2_traffic")
        self.assertEqual(series_name("swan_sf_val.csv"), "swan_sf")

    def test_prepare_series(self):
        df = pd.DataFrame({"timestamp": range(100), "a": np.arange(100.0), "const": 1.0, "is_anomaly": 0})
        df.loc[3, "a"] = np.nan
        out = prepare_series(df)
        self.assertEqual(list(out.columns), ["timestamp", "a"])
        self.assertEqual(len(out), 1000)                       # short series are repeated to 1,000 rows
        self.assertEqual(out["a"].isna().sum(), 0)
        long = pd.DataFrame({"a": np.arange(30000.0)})
        self.assertEqual(len(prepare_series(long)), 25000)     # long series keep the middle 25,000 rows
        self.assertEqual(prepare_series(long)["a"].iloc[0], 2500)

    def test_align_by_name_pairs_rows_by_name(self):
        perf = pd.DataFrame({"Dataset": ["b", "a", "c"], "d1": [2.0, 1.0, 3.0]})
        mfs = pd.DataFrame({"series": ["A", "b", "extra"], "f": [10.0, 20.0, 99.0]})
        p, m, names = align_by_name(perf, mfs)
        self.assertEqual(names, ["b", "a"])
        self.assertEqual(p["d1"].tolist(), [2.0, 1.0])
        self.assertEqual(m["f"].tolist(), [20.0, 10.0])


class DataTests(unittest.TestCase):
    def test_bundled_original_data(self):
        dat = get_data(mfs_metaod=False, mfs_catch22=True)
        self.assertEqual(len(dat["performance"]), len(dat["metafeatures"]))
        self.assertGreater(dat["performance"].shape[1], 100)

    def test_csv_data_api(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp)
            rows = []
            for idx, (prov, ds) in enumerate([("BGP", "BGP-i1-n1"), ("BGP", "BGP-i2-n1"),
                                              ("Water", "Water-i1-n1"), ("Water", "Water-i2-n1")]):
                for alg, base in (("algo_a", 0.9), ("algo_b", 0.1)):
                    v = base - idx * 0.1 if alg == "algo_a" else base + idx * 0.1
                    rows.append({"prov": prov, "dataset": ds, "algorithm": alg, "configuration": "1",
                                 "affiliation_pr_auc": v, "pr_auc": v, "roc": v})
            pd.DataFrame(rows).to_csv(data_dir / "performance.csv", index=False)
            pd.DataFrame({"provider": ["BGP", "BGP", "Water", "Water"], "instance": ["i1", "i2", "i1", "i2"],
                          "node": ["n1"] * 4, "meta_a": [1.0, 2.0, 3.0, 4.0], "catch_a": [4.0, 3.0, 2.0, 1.0]}
                         ).to_csv(data_dir / "metafeatures.csv", index=False)
            (data_dir / "metaod_columns.txt").write_text("meta_a\n")
            (data_dir / "catch22_columns.txt").write_text("catch_a\n")
            perf = get_precomputed_performance(providers=["BGP"], metric="pr_auc", data_dir=data_dir)
            self.assertEqual(list(perf.columns), ["dataset", "algo_a_1", "algo_b_1"])
            mfs = get_precomputed_metafeatures(providers=["BGP", "Water"], include_metaod=False, data_dir=data_dir)
            self.assertIn("catch_a", mfs.columns)
            self.assertNotIn("meta_a", mfs.columns)
            dat = get_data(providers=["BGP", "Water"], metric="pr_auc", mfs_metaod=False, data_dir=data_dir)
            self.assertEqual(dat["performance"].shape, (4, 2))
            folds = get_data_stratified_kfolds_cv(providers=["BGP", "Water"], metric="pr_auc", mfs_metaod=False,
                                                  k=2, repeats=1, data_dir=data_dir)
            self.assertEqual(len(folds["data"]), 2)

    def test_result_matrix_helpers(self):
        results = pd.DataFrame({"recommender": ["a", "b", "a", "b"], "dataset": ["d1", "d1", "d2", "d2"],
                                "percentile": [100, 50, 25, 75], "performance": [0.9, 0.4, 0.2, 0.7],
                                "performance_max": [0.9, 0.9, 0.8, 0.8]})
        self.assertIn("a", get_percentile_matrix(results).columns)
        self.assertIn("b", get_performance_matrix(results).columns)


if __name__ == "__main__":
    unittest.main()

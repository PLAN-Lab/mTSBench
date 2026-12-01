# Orthus (Python)

Standalone Python implementation of Orthus and the other recommenders of [ADRecommender](https://figshare.com/articles/software/Meta-Learning_for_Fast_Model_Recommendation_in_Unsupervised_Multivariate_Time_Series_Anomaly_Detection/22320367).
Orthus recommends an anomaly detector for a new time series. It compares the series'
meta-features (catch22 statistics) with those of training series whose detector
performance is known.

## Installation

Requires Python ≥ 3.9.

From the root of the mTSBench repository:

```bash
cd Selectors/Orthus_python
python -m venv .venv && source .venv/bin/activate   # optional: separate environment
pip install .
```

This installs numpy, pandas, scipy, scikit-learn, umap-learn and pycatch22.

## Run on mTSBench

All commands below are run from `Selectors/Orthus_python`.

**1. Get the data.** Download the mTSBench time series into `Datasets/mTSBench` as
described in the mTSBench README.

**2. Compute meta-features.** This writes one row of 110 features per series. The
validation splits (`*_val.csv`) are the training data; the test splits (`*_test.csv`)
are the series to recommend detectors for.

```bash
python scripts/compute_metafeatures.py --data-root ../../Datasets/mTSBench --split val  --out mf_train.csv --jobs 4
python scripts/compute_metafeatures.py --data-root ../../Datasets/mTSBench --split test --out mf_test.csv  --jobs 4
```

- `--jobs` sets the number of parallel processes. Long series take a while.
- If a run stops, rerun the same command: series already in the output file are skipped.
- Each series is cleaned first: the `is_anomaly` column is dropped, missing values
  become 0, constant channels are removed, series longer than 25,000 rows keep their
  middle 25,000 rows, and series shorter than 500 rows are repeated up to 1,000 rows.

**3. Get recommendations.**

```bash
python scripts/recommend.py \
    --train-performance  ../Orthus/perfor_matrix_val/performance_matrix_vus_pr.csv \
    --train-metafeatures mf_train.csv \
    --test-metafeatures  mf_test.csv \
    --out recommendations.csv --seed 7777
```

`--train-performance` holds each detector's VUS-PR on each training series (a `Dataset`
column plus one column per detector). Its rows are matched to `mf_train.csv` by series
name. Add `--top-k 3` to keep only the top 3 detectors.

The output `recommendations.csv` has one row per test series:

| series | rec_1 | rec_2 | … | rec_24 | head | runtime_seconds |
|---|---|---|---|---|---|---|
| CalIt2_traffic | CNN | IForest | … | KMeansAD | local | 0.12 |

`rec_1` is the recommended detector, followed by the others from best to worst.
`head` shows which part of Orthus made the choice: `local` (cFact, used when similar
training series exist) or `global` (URegression).

**4. (Optional) Check the result.** Mean test VUS-PR of the recommended detectors:

```python
import pandas as pd

recs = pd.read_csv("recommendations.csv")
perf = pd.read_csv("../Orthus/perfor_matrix_test/performance_matrix_vus_pr.csv").set_index("Dataset")
recs = recs[recs.series.isin(perf.index)]
print(recs.apply(lambda r: perf.loc[r.series, r.rec_1], axis=1).mean())
```

## Use as a library

```python
import pandas as pd
from adrecommender import recommender, get_metafeatures
from adrecommender.mtsbench import prepare_series

# meta-features of one series (rows = time steps, columns = channels, optional 'timestamp' column)
mf = get_metafeatures(prepare_series(pd.read_csv("my_series.csv")))   # 1 row x 110 columns

rec = recommender("orthus").fit(train_performance, train_metafeatures, random_state=7777)
rec.predict(test_metafeatures)     # best detector per row
rec.rank(test_metafeatures, k=3)   # top-3 detectors per row
```

- `train_performance`: one row per training series, one column per detector (higher is better).
- `train_metafeatures`: one row per training series, in the same order, built with `get_metafeatures`.
- `test_metafeatures`: the same columns for the new series.

Other recommenders: `global_best`, `nearest_neighbor`, `regression`, `u_regression`,
`cfact`, `metaod`.

## Differences from the R version

Outputs are not identical to the R version. UMAP, random forests and catch22 are
implemented differently in R and Python, and the method involves randomness. A fixed
seed gives the same output; different seeds can give different recommendations, but
the VUS-PR of the recommended detectors differs only slightly across seeds.
Compute all meta-features with this package and do not mix them with ones computed in R.

## Tests

```bash
pip install ".[test]" && pytest tests
```

## License

MIT (original ADRecommender © 2023 Huawei Technologies); bundled MetaOD code BSD-2-Clause (Yue Zhao).

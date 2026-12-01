"""Fit a recommender (default: Orthus) and rank the detectors for each test series.

Example:
    python scripts/recommend.py \
        --train-performance ../Orthus/perfor_matrix_val/performance_matrix_vus_pr.csv \
        --train-metafeatures metafeatures_train.csv \
        --test-metafeatures metafeatures_test.csv \
        --out recommendations.csv --seed 7777

Training performance rows and training meta-feature rows are paired by series
name (the performance file's ``Dataset`` column and the meta-feature file's
``series`` column). Each test series is predicted on its own, as in the R
pipeline. The output has one row per test series: ``series``, ``rec_1`` ...
``rec_K`` (best first), ``head`` (Orthus only: local = cFact, global =
URegression) and ``runtime_seconds``.
"""

import argparse
import time

import pandas as pd

from adrecommender import DEFAULT_SEED, recommender
from adrecommender.mtsbench import align_by_name


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-performance", required=True, help="CSV: 'Dataset' column + one column per detector")
    ap.add_argument("--train-metafeatures", required=True, help="CSV from compute_metafeatures.py (training split)")
    ap.add_argument("--test-metafeatures", required=True, help="CSV from compute_metafeatures.py (test split)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--recommender", default="orthus")
    ap.add_argument("--top-k", type=int, default=None, help="number of detectors to keep (default: all)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    args = ap.parse_args()

    perf = pd.read_csv(args.train_performance)
    train_mf = pd.read_csv(args.train_metafeatures).drop(columns=["runtime_seconds"], errors="ignore")
    test_mf = pd.read_csv(args.test_metafeatures).drop(columns=["runtime_seconds"], errors="ignore")

    train_perf, train_x, names = align_by_name(perf, train_mf)
    unmatched = sorted(set(perf["Dataset"]) - set(names))
    print(f"training on {len(names)} series" + (f" (no meta-features for: {', '.join(unmatched)})" if unmatched else ""))

    start = time.time()
    rec = recommender(args.recommender).fit(train_perf, train_x.fillna(0), random_state=args.seed)
    print(f"fit in {time.time() - start:.1f}s")

    rows = []
    for _, row in test_mf.iterrows():
        start = time.time()
        x = row[train_x.columns].to_frame().T.astype(float).fillna(0)
        if hasattr(rec, "heads"):               # Orthus: choose the head once, then rank with it
            head = rec.heads(x).iloc[0]
            model = rec.local_head_ if head == "local" else rec.global_head_
        else:
            head, model = None, rec
        out = {"series": row["series"], **model.rank(x, k=args.top_k).iloc[0].to_dict()}
        if head is not None:
            out["head"] = head
        out["runtime_seconds"] = time.time() - start
        rows.append(out)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(f"saved {len(rows)} recommendations to {args.out}")


if __name__ == "__main__":
    main()

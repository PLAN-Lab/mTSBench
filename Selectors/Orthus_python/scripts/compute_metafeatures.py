"""Compute catch22 meta-features for every mTSBench series of one split.

Example (training meta-features come from the validation split):
    python scripts/compute_metafeatures.py --data-root ../../Datasets/mTSBench --split val  --out metafeatures_train.csv
    python scripts/compute_metafeatures.py --data-root ../../Datasets/mTSBench --split test --out metafeatures_test.csv

The output has one row per series: a ``series`` column plus 110 feature columns.
Series that are already in ``--out`` are skipped, so an interrupted run can be resumed.
"""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

from adrecommender import get_metafeatures
from adrecommender.mtsbench import TIME_COLUMN, find_series, prepare_series, series_name


def one_series(path):
    start = time.time()
    df = prepare_series(pd.read_csv(path))
    mf = get_metafeatures(df, include_metaod=False, include_catch22=True, time_var=TIME_COLUMN).fillna(0)
    mf.insert(0, "series", series_name(path))
    mf["runtime_seconds"] = time.time() - start
    return mf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", required=True, help="folder with the mTSBench <series>_<split>.csv files")
    ap.add_argument("--split", required=True, choices=["train", "val", "test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=1, help="parallel worker processes")
    args = ap.parse_args()

    files = find_series(args.data_root, args.split)
    out = Path(args.out)
    done = pd.read_csv(out) if out.exists() else pd.DataFrame()
    todo = [f for f in files if done.empty or series_name(f) not in set(done["series"])]
    print(f"{len(files)} {args.split} series found, {len(todo)} to compute", flush=True)

    rows, failed = [done] if not done.empty else [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(one_series, f): f for f in todo}
        for i, fut in enumerate(as_completed(futures), 1):
            path = futures[fut]
            try:
                rows.append(fut.result())
                print(f"[{i}/{len(todo)}] {series_name(path)}", flush=True)
            except Exception as exc:  # keep going; report at the end
                failed.append(series_name(path))
                print(f"[{i}/{len(todo)}] FAILED {series_name(path)}: {exc}", file=sys.stderr, flush=True)
            if i % 20 == 0 or i == len(todo):
                pd.concat(rows, ignore_index=True).sort_values("series").to_csv(out, index=False)
    if rows:
        pd.concat(rows, ignore_index=True).sort_values("series").to_csv(out, index=False)
    print(f"saved {out}" + (f"; failed: {', '.join(failed)}" if failed else ""))


if __name__ == "__main__":
    main()

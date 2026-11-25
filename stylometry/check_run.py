"""
Step 2b checks for one pipeline run (run after Modules 1-2, or after all four).

    python check_run.py --chunk-set original --run-name chunksplit_prefix
    python check_run.py --chunk-set original --run-name chunksplit_prefix \
        --compare ibnsina_fakhrdin/chunksplit_prefix

Checks:
  1. All matrices (5 splits x 7 views, or 6 x 7 with Cal_6 for book-level runs) exist and their
     row counts match the metadata. For book-level runs: no book spans Train/Cal/Test except
     the block-split books.
  2. Base frequencies sum to 1 for every author x view.
  3. No alpha0 estimate sits at (within 1% of) the optimizer bounds or at the 100.0 fallback.
  3c. After Module 3: T (with and without Ikhwan) was fitted on Cal_6 for book-level runs (Test_6
     for chunk-level runs); view_weights.json holds exactly the pooled views and sums to 1; the raw
     (T = 1) Madnun outputs exist; the fitted pooling coefficients are recorded (warns if a view
     got zero weight).
  4. With --compare <chunk set>/<run name>: all non-Madnun matrices and alpha0 values are identical
     to the other run. The canonical folders are the same in both chunk sets, so they should be.
Exits with status 1 if any check fails.
Warnings (reported, but do not fail the run):
  - the fitted temperature T (with or without Ikhwan) is at (within 1% of) its search bounds,
    i.e. the optimum may lie outside the range Module 3 searches.

Also writes two files into the run folder (step 8d):
  alpha0_summary.csv  one row per author x view: alpha0, at_bound, fallback
  run_summary.json    settings, chunks per split, T (with and without Ikhwan, from Module 3),
                      alpha0 summary, and the check results
"""
import argparse
import json
import sys
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz

from config import PIPELINE_OUTPUT, PROJECT_ROOT, CHUNK_SET, RUN_NAME, SPLIT, DUPLICATES, CHUNK_WORDS
from dirichlet_multinomial import ALPHA0_BOUNDS
from attribution_engine import TEMPERATURE_BOUNDS, VIEW_NAMES as POOLED_VIEWS

SPLITS = ["Train_6", "Test_6", "Train_5", "Ikhwan_All", "Madnun"]
VIEWS = ["V1_char", "V2_stop", "V3_pos", "V4_stop_pos", "V5_stop_char", "V6_pos_char", "V7_all"]
FALLBACK_ALPHA0 = 100.0

parser = argparse.ArgumentParser()
parser.add_argument("--chunk-set")  # read by config.py
parser.add_argument("--run-name")   # read by config.py
parser.add_argument("--compare", help="other run as <chunk set>/<run name>")
args = parser.parse_args()

failures, warnings = [], []
def check(ok, msg):
    print(("  OK   " if ok else "  FAIL ") + msg)
    if not ok:
        failures.append(msg)
def warn_if(bad, msg_ok, msg_bad):
    print(("  WARN " + msg_bad) if bad else ("  OK   " + msg_ok))
    if bad:
        warnings.append(msg_bad)

print(f"Checking {PIPELINE_OUTPUT} ({CHUNK_WORDS}-word chunks)")

# Book-level runs also have a Cal_6 split (42 matrices instead of 35)
if (PIPELINE_OUTPUT / "Cal_6_metadata.csv").exists():
    SPLITS.insert(2, "Cal_6")
n_expected = 7 * len(SPLITS)

# 1. Matrices
print("\n1. Sparse matrices")
n_found = 0
chunks_per_split = {}
for split in SPLITS:
    meta_path = PIPELINE_OUTPUT / f"{split}_metadata.csv"
    n_rows = len(pd.read_csv(meta_path)) if meta_path.exists() else None
    chunks_per_split[split] = n_rows
    for view in VIEWS:
        path = PIPELINE_OUTPUT / f"{split}_{view}.npz"
        if not path.exists():
            check(False, f"missing {path.name}")
            continue
        n_found += 1
        X = load_npz(path)
        if n_rows is not None and X.shape[0] != n_rows:
            check(False, f"{path.name}: {X.shape[0]} rows but metadata has {n_rows}")
    if n_rows is not None:
        print(f"       {split}: {n_rows} chunks")
check(n_found == n_expected, f"{n_found}/{n_expected} matrices present")

# 1b. Book-level split: no book may appear in more than one of Train / Cal / Test
sides = {s: PIPELINE_OUTPUT / f"{s}_metadata.csv" for s in ("Train_6", "Cal_6", "Test_6")}
if all(p.exists() for p in sides.values()):
    books = {s: set(zip(*pd.read_csv(p)[["author", "book"]].values.T)) for s, p in sides.items()}
    # Block-split books legitimately span sides; they are listed in splits/book_split_books.csv
    from config import BOOK_SPLIT_PATH
    block = set()
    books_csv = BOOK_SPLIT_PATH.with_name("book_split_books.csv")
    if books_csv.exists():
        b = pd.read_csv(books_csv)
        block = set(zip(b.loc[b.assignment.str.startswith("block"), "author"],
                        b.loc[b.assignment.str.startswith("block"), "book"]))
    shared = ((books["Train_6"] & books["Test_6"]) | (books["Train_6"] & books["Cal_6"])
              | (books["Cal_6"] & books["Test_6"])) - block
    check(not shared, f"no book shared across Train/Cal/Test except {len(block)} block-split books"
          + (f"; shared: {sorted(shared)}" if shared else ""))
    # Duplicate books: never in Cal/Test; in Train only for DUPLICATES=keep runs
    if books_csv.exists() and "duplicate_of" in b.columns:
        dup = set(zip(b.loc[b.duplicate_of.notna(), "author"], b.loc[b.duplicate_of.notna(), "book"]))
        held = (books["Cal_6"] | books["Test_6"]) & dup
        check(not held, "no duplicate book in Cal/Test" + (f"; found: {sorted(held)}" if held else ""))
        in_train = books["Train_6"] & dup
        print(f"  INFO {len(in_train)}/{len(dup)} duplicate books in Train "
              f"({'DUPLICATES=keep run' if in_train else 'duplicates dropped'})")

# 2. Base frequencies
print("\n2. Base frequencies")
bf_path = PIPELINE_OUTPUT / "base_frequencies.pkl"
if bf_path.exists():
    base_freqs = joblib.load(bf_path)
    bad = [(a, v, f.sum()) for a, views in base_freqs.items() for v, f in views.items()
           if not np.isclose(f.sum(), 1.0, atol=1e-6)]
    n_pairs = sum(len(views) for views in base_freqs.values())
    check(not bad, f"{n_pairs} author x view vectors ({len(base_freqs)} authors) sum to 1"
          + (f"; bad: {bad}" if bad else ""))
else:
    check(False, "missing base_frequencies.pkl")

# 3. alpha0
print("\n3. alpha0 estimates")
a0_path = PIPELINE_OUTPUT / "estimated_alpha0.pkl"
alpha0 = None
if a0_path.exists():
    alpha0 = joblib.load(a0_path)
    lo, hi = ALPHA0_BOUNDS
    at_bound = {k: v for k, v in alpha0.items() if v <= lo * 1.01 or v >= hi * 0.99}
    fallback = {k: v for k, v in alpha0.items() if v == FALLBACK_ALPHA0}
    check(not at_bound, f"{len(alpha0)} estimates, none at bounds {ALPHA0_BOUNDS}"
          + (f"; at bound: {at_bound}" if at_bound else ""))
    check(not fallback, "no fallback alpha0=100 (author with too few chunks)"
          + (f"; fallback: {sorted(fallback)}" if fallback else ""))
    table = pd.Series(alpha0).unstack()
    print(table.round(1).to_string())
    # Readable copy next to the outputs (8d)
    pd.DataFrame([{"author": a, "view": v, "alpha0": x,
                   "at_bound": (a, v) in at_bound, "fallback": (a, v) in fallback}
                  for (a, v), x in sorted(alpha0.items())]
                 ).to_csv(PIPELINE_OUTPUT / "alpha0_summary.csv", index=False)
    print(f"  wrote {PIPELINE_OUTPUT / 'alpha0_summary.csv'}")
else:
    print("  SKIP estimated_alpha0.pkl not found (Module 2 not run yet)")

# 3b. Temperature (Module 3)
metrics_path = PIPELINE_OUTPUT / "test6_metrics.json"
metrics = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
T_fitted = {"with_ikhwan": metrics.get("test6_6author", {}).get("optimal_temperature"),
            "without_ikhwan": metrics.get("test6_5author", {}).get("optimal_temperature")}
T_at_bound = {}
print("\n3b. Temperature T")
if metrics:
    t_lo, t_hi = TEMPERATURE_BOUNDS
    for label, T in T_fitted.items():
        if T is None:
            continue
        T_at_bound[label] = bool(T <= t_lo * 1.01 or T >= t_hi * 0.99)
        warn_if(T_at_bound[label], f"T {label} = {T:.3f}, inside bounds {TEMPERATURE_BOUNDS}",
                f"T {label} = {T:.3f} is at the bound of {TEMPERATURE_BOUNDS}: the best T may lie outside it")
    # 3c. Step 4: book-level runs must fit T and the view weights on Cal_6, never on Test_6
    print("\n3c. Calibration split and view weights")
    cal_split = {label: metrics.get(key, {}).get("calibration_split")
                 for label, key in [("with_ikhwan", "test6_6author"), ("without_ikhwan", "test6_5author")]
                 if key in metrics}
    expected = "Cal_6" if SPLIT == "book" else "Test_6"
    for label, used in cal_split.items():
        check(used == expected, f"T {label} fitted on {used} (expected {expected})")
    weights_path = PIPELINE_OUTPUT / "view_weights.json"
    if weights_path.exists():
        w = json.loads(weights_path.read_text())
        check(sorted(w) == sorted(POOLED_VIEWS) and np.isclose(sum(w.values()), 1.0),
              f"view_weights.json has the pooled views {POOLED_VIEWS}, summing to 1 (got {sorted(w)})")
    for label, key in [("with_ikhwan", "test6_6author"), ("without_ikhwan", "test6_5author")]:
        pool = metrics.get(key, {}).get("pooling")
        if key in metrics:
            check(pool is not None and sum(pool["beta"].values()) > 0,
                  f"fitted pooling coefficients present ({label})"
                  + (f": beta {{{', '.join(f'{v}: {b:.4g}' for v, b in pool['beta'].items())}}}" if pool else ""))
            if pool:
                zero = [v for v, b in pool["beta"].items() if b == 0]
                warn_if(bool(zero), f"no view dropped by the pooling fit ({label})",
                        f"pooling fit gave zero weight to {zero} ({label})")
    raw_files = ["madnun_chunk_logpost_raw.csv", "madnun_book_results_raw.csv"]
    missing = [f for f in raw_files if not (PIPELINE_OUTPUT / f).exists()]
    check(not missing, "raw (T = 1) Madnun outputs present" + (f"; missing {missing}" if missing else ""))
    # 3d. Book-level decision rule validated on the Test books (same aggregation as Madnun)
    print("\n3d. Book-level rule on the Test books")
    for label, key in [("with_ikhwan", "test6_6author"), ("without_ikhwan", "test6_5author")]:
        if key not in metrics:
            continue
        bl = metrics[key].get("book_level")
        check(bl is not None, f"book-level Test validation present ({label})")
        if bl:
            # The rule is applied on the raw (T = 1) book statistic (option A, 2026-11-25);
            # runs from before that change have no "decision_scale" and are read the same way.
            scale = bl.get("decision_scale", "raw")
            for s in ("raw", "calibrated"):
                c = bl[s]
                print(f"  {label}, {s:10s}{' (decision)' if s == scale else '           '}: "
                      f"{c['n_books']} books, top author correct {c['book_accuracy']:.3f}, "
                      f"{c['n_confident']} pass the rule, {c['n_confident_wrong']} of them wrong")
            c = bl[scale]
            warn_if(c["n_confident_wrong"] > 0, f"no confident-but-wrong Test book ({label}, {scale})",
                    f"{c['n_confident_wrong']} Test book(s) pass the rule with the WRONG author "
                    f"({label}, {scale}): report it with the rule's precision")
else:
    print("  SKIP test6_metrics.json not found (Module 3 not run yet)")

# 4. Compare with another run
if args.compare:
    other = PROJECT_ROOT / "stylometry" / "pipeline_output" / args.compare
    print(f"\n4. Non-Madnun outputs identical to {other}")
    differing = []
    for split in [s for s in SPLITS if s != "Madnun"]:
        for view in VIEWS:
            a, b = PIPELINE_OUTPUT / f"{split}_{view}.npz", other / f"{split}_{view}.npz"
            if not (a.exists() and b.exists()):
                differing.append(f"{split}_{view} (missing)")
                continue
            Xa, Xb = load_npz(a), load_npz(b)
            if Xa.shape != Xb.shape or (Xa != Xb).nnz:
                differing.append(f"{split}_{view}")
    check(not differing, "non-Madnun matrices identical" + (f"; differ: {differing}" if differing else ""))
    if alpha0 is not None and (other / "estimated_alpha0.pkl").exists():
        other_a0 = joblib.load(other / "estimated_alpha0.pkl")
        diff = {k for k in alpha0 if not np.isclose(alpha0[k], other_a0.get(k, np.nan))}
        check(not diff, "alpha0 identical" + (f"; differs: {sorted(diff)}" if diff else ""))

# Run summary (8d): one readable file per run with settings, T, alpha0 and check results
a0 = np.array(list(alpha0.values())) if alpha0 else None
summary = {
    "run_folder": str(PIPELINE_OUTPUT.relative_to(PROJECT_ROOT)),
    "checked_at": datetime.now().isoformat(timespec="seconds"),
    "chunk_set": CHUNK_SET, "run_name": RUN_NAME, "split": SPLIT,
    "duplicates": DUPLICATES if SPLIT == "book" else None,
    "chunk_words": CHUNK_WORDS,
    "chunks_per_split": chunks_per_split,
    "temperature": {**T_fitted, "bounds": list(TEMPERATURE_BOUNDS), "at_bound": T_at_bound,
                    "fitted_on": {k: v.get("calibration_split") for k, v in metrics.items()}}
                   if metrics else None,
    "alpha0": {"n": int(a0.size), "min": float(a0.min()), "median": float(np.median(a0)),
               "max": float(a0.max()), "bounds": list(ALPHA0_BOUNDS),
               "n_at_bound": len(at_bound), "n_fallback": len(fallback),
               "per_author_view": "alpha0_summary.csv"} if a0 is not None else None,
    "compared_with": args.compare,
    "checks_passed": not failures,
    "failures": failures,
    "warnings": warnings,
}
if PIPELINE_OUTPUT.is_dir():
    (PIPELINE_OUTPUT / "run_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {PIPELINE_OUTPUT / 'run_summary.json'}")

print(f"\n{'ALL CHECKS PASSED' if not failures else f'{len(failures)} CHECK(S) FAILED'}"
      + (f", {len(warnings)} WARNING(S)" if warnings else ""))
sys.exit(1 if failures else 0)

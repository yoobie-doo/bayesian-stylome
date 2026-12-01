"""
Which features make the model prefer one author over another for one book? (worked example for
the paper: al-Ghazali's Mishkat al-anwar, which the model attributes to Ibn 'Arabi)

    # 1. rebuild the model's internals locally (Modules 1-2, ~3 min), check them, then explain:
    python interpret_contributions.py --rebuild
    # 2. later runs reuse the rebuilt files:
    python interpret_contributions.py --book Ghazali.MishkatAnwar --author-a IbnCarabi --author-b Ghazali

WHY A REBUILD. The profiles (dirichlet_profiles.pkl), alpha0 (estimated_alpha0.pkl), vocabularies
(vocab_*.pkl) and count matrices (*.npz) are not in git. --rebuild runs Modules 1 and 2 for the
300-word book split into pipeline_output/original/<--run-name> (default local_interpret; ignored by
git) and stops unless the rebuilt alpha0 equal the committed alpha0_summary.csv of the reference run
(default booksplit). Module 1 is deterministic (vocabulary ties broken alphabetically), so the
rebuild reproduces the cluster model.

THE DECOMPOSITION (exact). For one chunk with counts x (N = sum x) in view m, Module 3 scores
    log P(x | a) = [lgamma(alpha0_a) - lgamma(N + alpha0_a)] + sum_{i: x_i > 0} [lgamma(x_i + alpha_ai) - lgamma(alpha_ai)]
(attribution_engine.compute_log_marginal_likelihoods; alpha_a = alpha0_a * f_a + eps). So
    log P(x | a) - log P(x | b) = d_alpha0 + sum_i d_i
with d_alpha0 the first bracket for a minus b (depends only on N and the two alpha0: not attributable
to any feature) and d_i one term per feature present in the chunk. Under a uniform prior the
per-view log-posterior difference equals this log-likelihood difference, and the pooled, calibrated
log-odds of a over b is sum_m beta_m * (difference in view m) (fit_pooling_weights); the raw (T = 1)
pooled log-odds is the same with weights w_m = beta_m / sum(beta). The book's log-odds is the mean
over its chunks (book_table averages chunk log-posteriors), so each feature's book contribution is
beta_m * mean over chunks of d_i.

CHECKS before anything is reported:
  1. per chunk and view, d_alpha0 + sum_i d_i equals the difference of
     compute_log_marginal_likelihoods (Module 3's own function), to 1e-6;
  2. the pooled raw log-odds rebuilt from the three views equals the committed
     test6_chunk_logpost_raw_6author.csv of the reference run for this book's chunks, to 1e-4
     (confirms the local rebuild and the cluster model are the same model).

OUTPUT: stylometry/interpretation/<book>__<a>_vs_<b>__summary.json (per-view feature and alpha0 terms,
used by results.ipynb's waterfall) and <book>__<a>_vs_<b>__<view>.csv (tracked) with, per feature of the chosen
view: the n-gram, its count and rate (per 1,000 n-grams) in the book, both authors' training rates
(f * 1,000), and its contribution to the calibrated book log-odds; plus a printed summary of how
the log-odds splits across views and the alpha0 term.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parent.parent
STYLO = ROOT / "stylometry"
OUT_DIR = STYLO / "interpretation"
VIEWS = {"V1_char": "char", "V2_stop": "stop", "V3_pos": "pos"}   # view -> vocab file suffix
EPSILON = 1e-6                                                       # = dirichlet_multinomial.EPSILON


def run_dir(chunk_set, run):
    return STYLO / "pipeline_output" / chunk_set / run


# ------------------------------------------------------------------------------------------------
# 1. Rebuild Modules 1-2 locally and check against the committed run
# ------------------------------------------------------------------------------------------------
def rebuild(chunk_set, run, reference):
    d = run_dir(chunk_set, run)
    if d.exists() and any(d.iterdir()):
        raise SystemExit(f"{d} already has outputs; use another --run-name or delete it first.")
    env = {**os.environ, "CHUNK_SET": chunk_set, "RUN_NAME": run, "SPLIT": "book",
           "DUPLICATES": "drop", "CHUNK_WORDS": "300"}
    for step in (["make_chunks.py", "--if-needed"], ["feature_engineering.py"], ["dirichlet_multinomial.py"]):
        print(f"\n>>> {' '.join(step)} (RUN_NAME={run})")
        subprocess.run([sys.executable, *step], cwd=STYLO, env=env, check=True)
    check_alpha0(chunk_set, run, reference)


def check_alpha0(chunk_set, run, reference):
    alpha0 = joblib.load(run_dir(chunk_set, run) / "estimated_alpha0.pkl")
    ref = pd.read_csv(run_dir(chunk_set, reference) / "alpha0_summary.csv")
    ref = {(r.author, r.view): r.alpha0 for r in ref.itertuples()}
    missing = set(ref) ^ set(alpha0)
    if missing:
        raise SystemExit(f"alpha0 keys differ from {reference}: {sorted(missing)[:5]}")
    rel = max(abs(alpha0[k] - ref[k]) / ref[k] for k in ref)
    print(f"\nalpha0 check against {reference}/alpha0_summary.csv: {len(ref)} values, max relative "
          f"difference {rel:.2e}")
    if rel > 1e-4:
        raise SystemExit("The local rebuild does not reproduce the reference run's alpha0; stop.")


# ------------------------------------------------------------------------------------------------
# 2. Decompose
# ------------------------------------------------------------------------------------------------
def view_terms(X, alpha_a, alpha0_a, alpha_b, alpha0_b):
    """Per chunk: d_alpha0 (C,), and per-feature differences as a dense (C, V) array."""
    X = X.tocsr().astype(np.float64)
    N = np.asarray(X.sum(axis=1)).ravel()
    d_alpha0 = (gammaln(alpha0_a) - gammaln(N + alpha0_a)) - (gammaln(alpha0_b) - gammaln(N + alpha0_b))
    D = np.zeros(X.shape)
    for r in range(X.shape[0]):
        cols = X.indices[X.indptr[r]:X.indptr[r + 1]]
        x = X.data[X.indptr[r]:X.indptr[r + 1]]
        D[r, cols] = ((gammaln(x + alpha_a[cols]) - gammaln(alpha_a[cols]))
                      - (gammaln(x + alpha_b[cols]) - gammaln(alpha_b[cols])))
    return d_alpha0, D


def explain(chunk_set, run, reference, book, a, b, view, top):
    sys.path.insert(0, str(STYLO))
    os.environ.update({"CHUNK_SET": chunk_set, "RUN_NAME": run})
    from attribution_engine import compute_log_marginal_likelihoods   # Module 3's own scoring

    d = run_dir(chunk_set, run)
    profiles = joblib.load(d / "dirichlet_profiles.pkl")
    alpha0 = joblib.load(d / "estimated_alpha0.pkl")
    base = joblib.load(d / "base_frequencies.pkl")
    meta = pd.read_csv(d / "Test_6_metadata.csv")
    rows = np.flatnonzero(meta["book"].to_numpy() == book)
    if len(rows) == 0:
        raise SystemExit(f"{book} has no chunks in Test_6 of {d}")
    for author in (a, b):
        if author not in profiles:
            raise SystemExit(f"{author} is not a candidate author (have {sorted(profiles)})")

    metrics = json.loads((run_dir(chunk_set, reference) / "test6_metrics.json").read_text())
    beta = metrics["test6_6author"]["pooling"]["beta"]
    w = {v: beta[v] / sum(beta.values()) for v in beta}

    # Per view: exact decomposition, checked against Module 3's own log-likelihood
    per_view, pooled_raw = {}, np.zeros(len(rows))
    for v in VIEWS:
        X = load_npz(d / f"Test_6_{v}.npz")[rows]
        d0, D = view_terms(X, profiles[a][v], alpha0[(a, v)], profiles[b][v], alpha0[(b, v)])
        direct = (compute_log_marginal_likelihoods(X, profiles[a][v], alpha0[(a, v)])
                  - compute_log_marginal_likelihoods(X, profiles[b][v], alpha0[(b, v)]))
        err = np.abs(d0 + D.sum(axis=1) - direct).max()
        if err > 1e-6:
            raise SystemExit(f"Check 1 failed for {v}: decomposition differs from Module 3 by {err:.2e}")
        per_view[v] = (X, d0, D)
        pooled_raw += w[v] * direct
    print(f"Check 1 passed: per-feature terms + alpha0 term reproduce Module 3's log-likelihoods "
          f"for all {len(rows)} chunks of {book} in all views")

    # Check 2: same model as the cluster run (committed raw chunk log-posteriors)
    lp = pd.read_csv(run_dir(chunk_set, reference) / "test6_chunk_logpost_raw_6author.csv")
    lp = lp[lp["book"] == book].set_index("chunk_id").loc[meta["chunk_id"].to_numpy()[rows]]
    committed = (lp[f"logpost_{a}"] - lp[f"logpost_{b}"]).to_numpy()
    err = np.abs(pooled_raw - committed).max()
    if err > 1e-4:
        raise SystemExit(f"Check 2 failed: rebuilt pooled log-odds differ from {reference} by {err:.2e}")
    print(f"Check 2 passed: rebuilt pooled raw log-odds match {reference} (max difference {err:.1e})")

    # Summary: book log-odds (calibrated = sum_m beta_m * mean difference), split by view
    print(f"\n{book}: calibrated book log-odds of {a} over {b} (positive favours {a})")
    total = 0.0
    summary = {"book": book, "author_a": a, "author_b": b, "n_chunks": int(len(rows)),
               "reference_run": reference, "check2_max_difference": float(err), "views": {}}
    for v in VIEWS:
        X, d0, D = per_view[v]
        feat, const = beta[v] * D.sum(axis=1).mean(), beta[v] * d0.mean()
        total += feat + const
        summary["views"][v] = {"beta": float(beta[v]), "features": float(feat), "alpha0_term": float(const),
                               "alpha0_a": float(alpha0[(a, v)]), "alpha0_b": float(alpha0[(b, v)])}
        print(f"  {v:8s} beta {beta[v]:.4f}: features {feat:+8.3f}, alpha0/length term {const:+8.3f}")
    summary["total_calibrated_log_odds"] = float(total)
    print(f"  total {total:+.3f}  (= raw pooled mean {pooled_raw.mean():+.3f} x sum(beta) {sum(beta.values()):.4f})")
    OUT_DIR.mkdir(exist_ok=True)
    (OUT_DIR / f"{book}__{a}_vs_{b}__summary.json").write_text(json.dumps(summary, indent=2))

    # Feature table for the chosen view
    X, d0, D = per_view[view]
    vocab = joblib.load(d / f"vocab_{VIEWS[view]}.pkl")
    terms = np.empty(len(vocab), dtype=object)
    for t, i in vocab.items():
        terms[i] = t
    counts = np.asarray(X.sum(axis=0)).ravel()
    contrib = beta[view] * D.mean(axis=0)
    table = pd.DataFrame({
        "ngram": terms,
        "count_in_book": counts.astype(int),
        "rate_in_book_per_1000": 1000 * counts / counts.sum(),
        f"rate_{a}_per_1000": 1000 * base[a][view],
        f"rate_{b}_per_1000": 1000 * base[b][view],
        "contribution": contrib,                         # to the calibrated book log-odds of a over b
    })
    table = table[table["count_in_book"] > 0].copy()
    table["share_of_view_features"] = table["contribution"] / table["contribution"].sum()
    table = table.sort_values("contribution", ascending=False)

    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"{book}__{a}_vs_{b}__{view}.csv"
    table.to_csv(out, index=False)
    cols = ["ngram", "count_in_book", "rate_in_book_per_1000", f"rate_{a}_per_1000",
            f"rate_{b}_per_1000", "contribution"]
    pd.set_option("display.width", 200)
    print(f"\nTop {top} {view} features pushing towards {a}:")
    print(table[cols].head(top).round(3).to_string(index=False))
    print(f"\nTop {top} {view} features pushing towards {b}:")
    print(table[cols].tail(top).iloc[::-1].round(3).to_string(index=False))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--rebuild", action="store_true", help="run Modules 1-2 locally first and check alpha0")
    ap.add_argument("--chunk-set", default="original")
    ap.add_argument("--run-name", default="local_interpret", help="folder for the local rebuild")
    ap.add_argument("--reference-run", default="booksplit", help="committed run to check against")
    ap.add_argument("--book", default="Ghazali.MishkatAnwar")
    ap.add_argument("--author-a", default="IbnCarabi", help="the author the model prefers")
    ap.add_argument("--author-b", default="Ghazali", help="the comparison author (e.g. the true one)")
    ap.add_argument("--view", default="V2_stop", choices=list(VIEWS))
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()
    if args.rebuild:
        rebuild(args.chunk_set, args.run_name, args.reference_run)
    else:
        check_alpha0(args.chunk_set, args.run_name, args.reference_run)
    explain(args.chunk_set, args.run_name, args.reference_run, args.book, args.author_a,
            args.author_b, args.view, args.top)

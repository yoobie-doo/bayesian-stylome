"""
Score the Ma'arij al-Quds by reuse group (step 5d), from a finished run. No model is refitted.

    python score_maarij.py --run-name booksplit            # 300-word main run
    python score_maarij.py --run-name booksplit_w900       # chunk-length check

Run this only AFTER make_reuse_table.py's tables are committed: the reuse rule must be fixed
before any Ma'arij attribution is seen.

Reads, from pipeline_output/original/<run>/ (the "original" chunk set has the full, 131-chunk
Ma'arij; its chunk ids match treatise_input/macarij_reuse_chunks.csv):
  madnun_chunk_logpost_raw{,_5author}.csv   raw (T = 1) chunk log-posteriors written by Module 3
  test6_metrics.json                        T for the calibrated scale
  run_summary.json                          chunk length of the run

For each group of chunks, the book score is computed exactly as for the Test books and every
other Madnun book (attribution_engine.book_table: renormalised mean of chunk log-posteriors),
on the raw scale (decision scale, option A) and the calibrated scale, and the decision rule
(P > 0.85 and log BF > 4.6, attribution_engine.BOOK_*) is applied on the raw scale:

  all             every chunk (the naive result)
  clean           no reuse chunk: the MAIN RESULT
  ghazali_reuse   al-Ghazali reuse chunks alone (sanity check: should go to al-Ghazali)
  ibnsina_reuse   Ibn Sina reuse chunks alone (positive control: should go to Ibn Sina)
  clean_strict    clean, and no Ibn Sina or al-Ghazali alignment at all (sensitivity)
  clean_no_other  clean, and <= 20% reused from other sources (sensitivity)

Also adds, for comparison, the manual split made for Nur (2026) (chunk set ibnsina_fakhrdin:
Target_MacQud 93 chunks, Target_IbnSina 38 chunks), read from that run's book results.

Writes pipeline_output/original/<run>/madnun_maarij_scoring{,_5author}.csv (tracked in git).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parent.parent
REUSE_TABLE = ROOT / "stylometry" / "treatise_input" / "macarij_reuse_chunks.csv"
AUTHOR, BOOK = "Target_MacQud", "Target.MacarijQuds"

GROUPS = [
    ("all", "all chunks (naive)", lambda t: np.ones(len(t), bool)),
    ("clean", "clean chunks: MAIN RESULT", lambda t: (t["group"] == "clean").to_numpy()),
    ("ghazali_reuse", "al-Ghazali reuse chunks (sanity check)", lambda t: (t["group"] == "ghazali").to_numpy()),
    ("ibnsina_reuse", "Ibn Sina reuse chunks (positive control)", lambda t: (t["group"] == "ibnsina").to_numpy()),
    ("clean_strict", "clean, no alignment at all (sensitivity)", lambda t: t["clean_strict"].to_numpy()),
    ("clean_no_other", "clean, <= 20% other reuse (sensitivity)", lambda t: t["clean_no_other"].to_numpy()),
]


def score(base, run, candidates):
    from attribution_engine import book_table, BOOK_P_THRESHOLD, BOOK_LOG_BF_THRESHOLD
    d = base / "original" / run
    sfx = "" if candidates == "6author" else "_5author"
    chunk_words = json.loads((d / "run_summary.json").read_text()).get("chunk_words") or 300
    T = json.loads((d / "test6_metrics.json").read_text())[f"test6_{candidates}"]["optimal_temperature"]

    lp = pd.read_csv(d / f"madnun_chunk_logpost_raw{sfx}.csv")
    lp = lp[lp["author"] == AUTHOR].reset_index(drop=True)
    authors = [c[len("logpost_"):] for c in lp.columns if c.startswith("logpost_")]

    reuse = pd.read_csv(REUSE_TABLE)
    reuse = reuse[reuse["chunk_words"] == chunk_words].set_index("chunk_id")
    if set(lp["chunk_id"]) != set(reuse.index):
        raise SystemExit(f"{run}: Ma'arij chunk ids ({len(lp)}) do not match the {chunk_words}-word "
                         f"reuse table ({len(reuse)}).")
    t = reuse.loc[lp["chunk_id"]].reset_index()

    raw = lp[[f"logpost_{a}" for a in authors]].to_numpy()
    cal = raw / T
    cal = cal - logsumexp(cal, axis=1, keepdims=True)
    meta = pd.DataFrame({"book": [BOOK] * len(lp)})

    rows = []
    for key, label, select in GROUPS:
        m = select(t)
        row = {"chunk_words": chunk_words, "candidates": candidates, "group": key, "description": label,
               "n_chunks": int(m.sum())}
        if m.sum() == 0:
            rows.append(row)
            continue
        r = book_table(raw[m], meta[m].reset_index(drop=True), authors).iloc[0]
        c = book_table(cal[m], meta[m].reset_index(drop=True), authors).iloc[0]
        row.update({
            "top_author": r["top_author"], "top_prob_raw": r["top_prob"], "runner_up": r["runner_up"],
            "log_bf_raw": r["log_bayes_factor"], "entropy_raw": r["posterior_entropy"],
            "passes_rule": bool(r["top_prob"] > BOOK_P_THRESHOLD and r["log_bayes_factor"] > BOOK_LOG_BF_THRESHOLD),
            "top_author_calibrated": c["top_author"], "top_prob_calibrated": c["top_prob"],
            "log_bf_calibrated": c["log_bayes_factor"], "entropy_calibrated": c["posterior_entropy"],
            "ghazali_prob_raw": float(np.exp(
                (lambda a: a - logsumexp(a))(raw[m].mean(axis=0))[authors.index("Ghazali")])),
            "ghazali_prob_calibrated": float(np.exp(
                (lambda a: a - logsumexp(a))(cal[m].mean(axis=0))[authors.index("Ghazali")])),
        })
        rows.append(row)

    # Manual split from Nur (2026), for comparison
    other = base / "ibnsina_fakhrdin" / run / f"madnun_book_results_raw{sfx}.csv"
    if other.exists():
        b = pd.read_csv(other).set_index("book")
        for book, key, label in [("Target.MacarijQuds", "manual_maarij", "manual split: Ma'arij without Ibn Sina (Nur 2026)"),
                                 ("Target.IbnSina", "manual_ibnsina", "manual split: Ibn Sina passages (Nur 2026)")]:
            if book in b.index:
                r = b.loc[book]
                rows.append({"chunk_words": chunk_words, "candidates": candidates, "group": key,
                             "description": label, "n_chunks": int(r["n_chunks"]),
                             "top_author": r["top_author"], "top_prob_raw": r["top_prob"],
                             "runner_up": r["runner_up"], "log_bf_raw": r["log_bayes_factor"],
                             "entropy_raw": r["posterior_entropy"],
                             "passes_rule": bool(r["top_prob"] > BOOK_P_THRESHOLD
                                                 and r["log_bayes_factor"] > BOOK_LOG_BF_THRESHOLD)})
    out = pd.DataFrame(rows)
    out.to_csv(d / f"madnun_maarij_scoring{sfx}.csv", index=False)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--run-name", default="booksplit")
    ap.add_argument("--pipeline-output", default=str(ROOT / "stylometry" / "pipeline_output"),
                    help="folder holding original/<run> and ibnsina_fakhrdin/<run> (for testing)")
    args, _ = ap.parse_known_args()
    for cand in ("6author", "5author"):
        out = score(Path(args.pipeline_output), args.run_name, cand)
        cols = ["group", "n_chunks", "top_author", "top_prob_raw", "log_bf_raw", "passes_rule",
                "top_author_calibrated", "ghazali_prob_calibrated"]
        print(f"\n{args.run_name}, {cand}:")
        print(out[[c for c in cols if c in out]].round(3).to_string(index=False))
    print(f"\nWrote madnun_maarij_scoring[_5author].csv in {Path(args.pipeline_output) / 'original' / args.run_name}")

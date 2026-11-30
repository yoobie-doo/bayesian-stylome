"""
Reuse rule for the Ma'arij al-Quds (step 5c, fixed 2026-11-29 before any Ma'arij attribution was
examined). Reads only the KITAB/Passim alignment files and the text; no model output.

    python make_reuse_table.py                    # writes the two tables below
    python make_reuse_table.py --verify-sources   # also re-identifies every Passim source (~1 min)

RULE
  A word of the Ma'arij counts as reused if it lies in a Passim alignment (passim-reuse/MacQud/)
  between the Ma'arij (KITAB JK000061) and a work attributed in OpenITI to Ibn Sina or to
  al-Ghazali. A chunk is an "ibnsina" or "ghazali" reuse chunk if more than 20% of its words are
  reused from that author (REUSE_THRESHOLD; the threshold the evaluation split uses to purge
  overlapping chunks, make_book_split.OVERLAP_THR). A chunk above the threshold for both authors
  goes to the author with the larger share. All other chunks are "clean". The same word-level
  shares are applied to 300-, 600- and 900-word chunks of the full (131-chunk) Ma'arij text of
  the "original" chunk set, whose chunk ids match the Madnun outputs of every run.

  Sensitivity columns (reported, not the main result):
    clean_strict     clean and no Ibn Sina or al-Ghazali alignment at all in the chunk
    clean_no_other   clean and <= 20% reused from the other sources Passim aligns (al-Raghib
                     al-Isfahani, Ibn al-'Arabi al-Ishbili, Fakhr al-Din al-Razi)

LOCATING ALIGNMENTS
  Passim gives each alignment's Ma'arij side as text (column s1, with "-" for gaps). Each
  alignment is placed in our text by its 5-word sequences: every word covered by a 5-word
  sequence of s1 that occurs in the text is marked. This does not depend on KITAB's milestone
  numbering lining up with our chunks. The number of alignments that could be placed is printed
  and stored.

SOURCES
  SOURCES maps each Passim file (by the other text's OpenITI version id) to an author and work.
  The ids were identified on 2026-11-29 by matching each file's aligned passages (column s2)
  against every book in data/texts by shared 5-word sequences; --verify-sources repeats that check
  and stops if any best match has changed.

OUTPUTS (stylometry/treatise_input/, tracked in git)
  macarij_reuse_words.csv    one row per word of the full Ma'arij: position, word, and whether it
                             is reused from Ibn Sina / al-Ghazali / another source
  macarij_reuse_chunks.csv   one row per chunk and chunk length: shares, group, sensitivity flags
"""
import argparse
import collections
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
PASSIM_DIR = ROOT / "passim-reuse" / "MacQud"
MACARIJ_TEXT = ROOT / "data" / "texts" / "original" / "Target_MacQud" / "Target.MacarijQuds.txt"
OUT_DIR = ROOT / "stylometry" / "treatise_input"
CHUNK_AUTHOR, CHUNK_BOOK = "Target_MacQud", "Target.MacarijQuds"   # as in the Madnun outputs

REUSE_THRESHOLD = 0.20      # share of a chunk's words; = make_book_split.OVERLAP_THR
CHUNK_LENGTHS = (300, 600, 900)
NGRAM = 5                   # words per sequence used to place an alignment in the text

# Passim file id (text after "JK000061-ara1_") -> (group, work as identified, corpus book matched)
SOURCES = {
    # Ibn Sina
    "MP002-ara1":               ("ibnsina", "al-Najat",                        "IbnSina.Najat"),
    "PV20230224-ara1":          ("ibnsina", "al-Shifa', Tabi'iyyat",           "IbnSina.ShifaTabiciyyat"),
    "ALCorpus00004-ara1":       ("ibnsina", "al-Shifa', Nafs",                 "IbnSina.ShifaNafs"),
    "ALCorpus00013-ara1":       ("ibnsina", "al-Shifa', Ilahiyyat",            "IbnSina.ShifaIlahiyyat"),
    "ALCorpus00007-ara1":       ("ibnsina", "al-Shifa', Kawn wa-fasad",        "IbnSina.ShifaKawnWaFasad"),
    "AOCP20251104023Vols-ara1": ("ibnsina", "al-Shifa', Madkhal (mislabelled 'Hidaya' record)", "IbnSina.ShifaMadkhal"),
    "ALCorpus00012-ara2":       ("ibnsina", "al-Shifa', Madkhal",              "IbnSina.ShifaMadkhal"),
    "JK010704-ara1":            ("ibnsina", "al-Shifa', Mantiq",               "IbnSina.ShifaMantiq"),
    "Rafed0001723-ara1":        ("ibnsina", "al-Ta'liqat",                     "IbnSina.Tacliqat"),
    # al-Ghazali
    "JK000001-ara1":            ("ghazali", "Ihya' 'ulum al-din",              "Ghazali.IhyaCulumDin"),
    "JK009289-ara1":            ("ghazali", "Mizan al-'amal",                  "Ghazali.MizanCamal"),
    "ShamAY0034797-ara1":       ("ghazali", "Majmu'at al-rasa'il",             "Ghazali.MajmucatRasail"),
    "ALCorpus00027-ara1":       ("ghazali", "Maqasid al-falasifa",             "Ghazali.MaqasidFalasifa"),
    "JK000036-ara1":            ("ghazali", "al-Maqsad al-asna",               "Ghazali.MaqsadAsna"),
    "Shamela0011055-ara1":      ("ghazali", "Tahafut al-falasifa",             "Ghazali.Tahafut"),
    # other sources (not part of the rule; sensitivity only)
    "Shamela0001390-ara1":      ("other",   "al-Raghib al-Isfahani, al-Dhari'a", "RaghibIsbahani.DharicaFiMakarimSharica"),
    "JK010181-ara1":            ("other",   "al-Raghib al-Isfahani, Tafsil al-nash'atayn", "RaghibIsbahani.TafsilNashatayn"),
    "Sham19Y0123665-ara1":      ("other",   "Ibn al-'Arabi al-Ishbili, al-Masalik", "IbnCarabiIshbili.MasalikFiSharhMuwatta"),
    "Rafed0003630Vols-ara1":    ("other",   "Fakhr al-Din al-Razi, al-Matalib al-'aliya", "FakhrDinRazi.MatalibCaliya"),
}
GROUPS = ("ibnsina", "ghazali", "other")


def passim_files():
    files = sorted(PASSIM_DIR.glob("JK000061-ara1_*.csv"))
    ids = {f: f.stem.split("_", 1)[1].removesuffix(".completed") for f in files}
    unknown = sorted(set(ids.values()) - set(SOURCES))
    if unknown:
        raise SystemExit(f"Passim files with no entry in SOURCES (identify them first): {unknown}")
    return ids


def tokens(s):
    return re.sub(r"-+", "", str(s)).split()


def word_masks(words, ids):
    """Boolean mask per group over the Ma'arij words, and per-file placement counts."""
    index = collections.defaultdict(list)
    for i in range(len(words) - NGRAM + 1):
        index[" ".join(words[i:i + NGRAM])].append(i)
    masks = {g: np.zeros(len(words), bool) for g in GROUPS}
    placed = []
    for f, sid in ids.items():
        group = SOURCES[sid][0]
        d = pd.read_csv(f, sep="\t")
        n_placed = 0
        for s1 in d["s1"]:
            t = tokens(s1)
            hit = False
            for j in range(len(t) - NGRAM + 1):
                for p in index.get(" ".join(t[j:j + NGRAM]), ()):
                    masks[group][p:p + NGRAM] = True
                    hit = True
            n_placed += hit
        placed.append({"passim_id": sid, "group": group, "work": SOURCES[sid][1],
                       "alignments": len(d), "placed": n_placed})
    return masks, pd.DataFrame(placed)


def chunk_table(masks, n_words):
    rows = []
    for size in CHUNK_LENGTHS:
        for c in range(-(-n_words // size)):
            sl = slice(c * size, min((c + 1) * size, n_words))
            share = {g: float(masks[g][sl].mean()) for g in GROUPS}
            over = {g: share[g] > REUSE_THRESHOLD for g in ("ibnsina", "ghazali")}
            if over["ibnsina"] and over["ghazali"]:
                group = "ibnsina" if share["ibnsina"] >= share["ghazali"] else "ghazali"
            elif over["ibnsina"] or over["ghazali"]:
                group = "ibnsina" if over["ibnsina"] else "ghazali"
            else:
                group = "clean"
            rows.append({
                "chunk_words": size, "author": CHUNK_AUTHOR, "book": CHUNK_BOOK,
                "chunk_id": f"chunk_{c + 1:04d}", "first_word": sl.start + 1, "last_word": sl.stop,
                "n_words": sl.stop - sl.start,
                "ibnsina_share": round(share["ibnsina"], 4), "ghazali_share": round(share["ghazali"], 4),
                "other_share": round(share["other"], 4),
                "group": group,
                "both_over_threshold": over["ibnsina"] and over["ghazali"],
                "clean_strict": group == "clean" and share["ibnsina"] == 0 and share["ghazali"] == 0,
                "clean_no_other": group == "clean" and share["other"] <= REUSE_THRESHOLD,
            })
    return pd.DataFrame(rows)


def check_against_chunks(table, words):
    """Our word slices must reproduce the chunks the pipeline scored (make_chunks.py)."""
    for size in CHUNK_LENGTHS:
        f = ROOT / "data" / ("chunks.parquet" if size == 300 else f"chunks_w{size}.parquet")
        if not f.exists():
            print(f"  SKIP {f.name} not built: chunk-text check not run for {size} words")
            continue
        d = pd.read_parquet(f, filters=[("layer", "==", "original")])
        d = d[d.author == CHUNK_AUTHOR].set_index("chunk_id")
        t = table[table.chunk_words == size]
        assert len(d) == len(t), f"{size}: {len(d)} chunks in {f.name}, {len(t)} in the table"
        for r in t.itertuples():
            assert d.loc[r.chunk_id, "text"] == " ".join(words[r.first_word - 1:r.last_word]), \
                f"{size}: {r.chunk_id} text differs from {f.name}"
        print(f"  OK   {size}-word chunks: all {len(t)} match {f.name} word for word")


def verify_sources(ids):
    """Re-identify each Passim file's source book from its aligned passages (column s2)."""
    index = collections.defaultdict(set)
    for p in (ROOT / "data" / "texts").glob("*/*/*.txt"):
        if p.parent.name.startswith("Target"):
            continue
        w = p.read_text(encoding="utf-8").split()
        for i in range(len(w) - NGRAM + 1):
            index[" ".join(w[i:i + NGRAM])].add(p.stem)
    bad = []
    for f, sid in ids.items():
        cnt, total = collections.Counter(), 0
        for s2 in pd.read_csv(f, sep="\t")["s2"]:
            t = tokens(s2)
            seqs = {" ".join(t[i:i + NGRAM]) for i in range(len(t) - NGRAM + 1)}
            total += len(seqs)
            for s in seqs:
                cnt.update(index.get(s, ()))
        best, n = cnt.most_common(1)[0] if cnt else (None, 0)
        ok = best == SOURCES[sid][2]
        print(f"  {'OK  ' if ok else 'FAIL'} {sid:26s} best match {best} ({n / max(total, 1):.0%} of its "
              f"5-word sequences); expected {SOURCES[sid][2]}")
        bad += [] if ok else [sid]
    if bad:
        raise SystemExit(f"Source identification changed for {bad}: update SOURCES before using the table.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verify-sources", action="store_true")
    args = ap.parse_args()

    ids = passim_files()
    if args.verify_sources:
        print("Verifying Passim source identification:")
        verify_sources(ids)

    words = MACARIJ_TEXT.read_text(encoding="utf-8").split()
    masks, placed = word_masks(words, ids)
    print(f"\nMa'arij (full text, {len(words)} words): alignments placed per group")
    print(placed.groupby("group")[["alignments", "placed"]].sum().to_string())
    for g in GROUPS:
        print(f"  {g:8s} words reused: {masks[g].sum():6d} ({masks[g].mean():.1%})")

    table = chunk_table(masks, len(words))
    check_against_chunks(table, words)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"position": np.arange(1, len(words) + 1), "word": words,
                  **{f"reused_{g}": masks[g] for g in GROUPS}}
                 ).to_csv(OUT_DIR / "macarij_reuse_words.csv", index=False)
    table.to_csv(OUT_DIR / "macarij_reuse_chunks.csv", index=False)

    print(f"\nRule: reuse chunk if > {REUSE_THRESHOLD:.0%} of its words are reused from Ibn Sina or al-Ghazali")
    summary = table.groupby(["chunk_words", "group"]).size().unstack(fill_value=0)
    summary["both > threshold"] = table.groupby("chunk_words")["both_over_threshold"].sum()
    summary["clean_strict"] = table.groupby("chunk_words")["clean_strict"].sum()
    summary["clean_no_other"] = table.groupby("chunk_words")["clean_no_other"].sum()
    print(summary.to_string())
    print(f"\nWrote {OUT_DIR / 'macarij_reuse_words.csv'} and {OUT_DIR / 'macarij_reuse_chunks.csv'}")

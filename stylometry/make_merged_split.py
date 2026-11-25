"""
Book-level split for longer chunks, derived from the 300-word split (splits/book_split.csv).

    CHUNK_WORDS=600 python make_merged_split.py   # -> splits/book_split_w600.csv
    CHUNK_WORDS=900 python make_merged_split.py   # -> splits/book_split_w900.csv

With CHUNK_WORDS = k * 300, chunk j of a book is exactly 300-word chunks (j-1)k+1 .. jk of that book
(make_chunks.py cuts both from word 0; the last chunk may hold fewer). Each long chunk inherits the
side of its 300-word parts, so every book and work group stays on the side it has in the 300-word
split and only the chunk length changes between runs:

  - all parts on the same side (train / cal / test / gap / purged)  -> that side
  - any part purged (overlaps the author's training text)            -> purged (conservative)
  - parts on different sides (a long chunk straddling a block-split
    boundary or a gap)                                               -> gap (discarded)

group and duplicate_of are per book and are copied unchanged. The block-split books listed in
splits/book_split_books.csv are the same for every chunk length.

Checks before writing: every 300-word chunk of every split book is used exactly once, and (if
data/chunks_w<N>.parquet exists) the merged split has exactly the long chunks of the candidate
authors (CANONICAL_AUTHORS, as in Module 1) in both chunk sets.
"""
import pandas as pd

from config import (BASE_BOOK_SPLIT_PATH, BOOK_SPLIT_PATH, BASE_CHUNK_WORDS, CHUNK_WORDS, CHUNKS_FILE,
                    CANONICAL_AUTHORS)

SIDES = ("train", "cal", "test", "gap", "purged")


def merge_split(base, k):
    """base: 300-word split (one row per chunk). Returns the split for k * 300-word chunks."""
    base = base.copy()
    base["n"] = base["chunk_id"].str.removeprefix("chunk_").astype(int)
    rows = []
    for (author, book), g in base.groupby(["author", "book"], sort=False):
        g = g.sort_values("n")
        n_max = g["n"].max()
        if list(g["n"]) != list(range(1, n_max + 1)):
            raise SystemExit(f"{book}: 300-word chunk ids are not contiguous 1..{n_max}")
        if g["group"].nunique() != 1 or g["duplicate_of"].nunique() != 1:
            raise SystemExit(f"{book}: group or duplicate_of differs between its chunks")
        sides = g["side"].tolist()
        for j in range(-(-n_max // k)):                       # ceil(n_max / k) long chunks
            parts = sides[j * k:(j + 1) * k]
            if "purged" in parts:
                side = "purged"
            elif len(set(parts)) == 1:
                side = parts[0]
            else:
                side = "gap"
            rows.append({"author": author, "book": book, "chunk_id": f"chunk_{j + 1:04d}",
                         "group": g["group"].iloc[0], "side": side,
                         "duplicate_of": g["duplicate_of"].iloc[0]})
    return pd.DataFrame(rows, columns=["author", "book", "chunk_id", "group", "side", "duplicate_of"])


def check_against_chunks(merged):
    """Every long chunk of the candidate authors (the chunks Module 1 uses) must be in the merged
    split, and vice versa, for both chunk sets."""
    if not CHUNKS_FILE.exists():
        print(f"  SKIP {CHUNKS_FILE} not built yet: chunk-by-chunk check not run "
              f"(feature_engineering.py checks again at run time)")
        return
    from make_chunks import load_chunks
    split_keys = set(zip(merged.author, merged.book, merged.chunk_id))
    for chunk_set in ("original", "ibnsina_fakhrdin"):
        c = load_chunks(chunk_set)
        c = c[c.author.isin(CANONICAL_AUTHORS)]
        chunk_keys = set(zip(c.author, c.book, c.chunk_id))
        missing, extra = chunk_keys - split_keys, split_keys - chunk_keys
        if missing or extra:
            raise SystemExit(f"{chunk_set}: {len(missing)} chunks missing from the split "
                             f"(e.g. {sorted(missing)[:3]}), {len(extra)} split rows without a chunk "
                             f"(e.g. {sorted(extra)[:3]})")
        print(f"  OK   {chunk_set}: all {len(chunk_keys)} {CHUNK_WORDS}-word chunks of the candidate authors are in the split")


def summary(split, label):
    s = split.groupby("author")["side"].value_counts().unstack(fill_value=0).reindex(columns=SIDES, fill_value=0)
    kept = s[["train", "cal", "test"]].sum(axis=1)
    for side in ("train", "cal", "test"):
        s[f"%{side}"] = (100 * s[side] / kept).round(1)
    print(f"\n{label}")
    print(s.to_string())
    return s


if __name__ == "__main__":
    if CHUNK_WORDS == BASE_CHUNK_WORDS:
        raise SystemExit(f"CHUNK_WORDS is {BASE_CHUNK_WORDS}: the split is {BASE_BOOK_SPLIT_PATH} itself "
                         f"(make_book_split.py). Set CHUNK_WORDS to 600, 900, ...")
    k = CHUNK_WORDS // BASE_CHUNK_WORDS
    base = pd.read_csv(BASE_BOOK_SPLIT_PATH, keep_default_na=False)
    merged = merge_split(base, k)

    # Every 300-word chunk used exactly once
    n_long = merged.groupby(["author", "book"]).size()
    n_base = base.groupby(["author", "book"]).size()
    assert (n_long == -(-n_base // k)).all(), "long-chunk count per book is not ceil(n / k)"
    # Whole books never change side (only straddling chunks become gap/purged)
    for (a, b), g in merged.groupby(["author", "book"]):
        base_sides = set(base.loc[(base.author == a) & (base.book == b), "side"]) - {"gap", "purged"}
        new_sides = set(g["side"]) - {"gap", "purged"}
        assert new_sides <= base_sides, f"{b}: sides {new_sides} not a subset of {base_sides}"

    print(f"Merging {BASE_BOOK_SPLIT_PATH.name} ({len(base)} chunks of {BASE_CHUNK_WORDS} words) "
          f"into {CHUNK_WORDS}-word chunks (k = {k}): {len(merged)} chunks")
    check_against_chunks(merged)
    summary(base, f"{BASE_CHUNK_WORDS}-word split (per author)")
    summary(merged, f"{CHUNK_WORDS}-word split (per author)")
    merged.to_csv(BOOK_SPLIT_PATH, index=False)
    print(f"\nWrote {BOOK_SPLIT_PATH} ({merged['side'].value_counts().to_dict()})")

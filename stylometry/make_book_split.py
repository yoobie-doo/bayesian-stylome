"""
Step 3/4: book-level Train / Cal / Test split (notes/next-steps.md, notes/split.md), written once and committed.

    python make_book_split.py          # writes splits/book_split.csv and summaries

Rules (fixed before looking at any attribution results):
  1. Work groups. Books by the same author that share text are merged into one group, which
     goes to a single side. Link rule: >= GROUP_LINK of one book's chunks have > OVERLAP_THR
     of their 8-word shingles in the other book. (Catches parts of the same work, abridgements,
     duplicate editions, and collections that contain other books.)
  2. Targets per author, by chunk count: Train 70 / Cal 10 / Test 20.
     The largest group always stays in Train.
  3. Whole groups first: choose the assignment of the other groups to Train/Cal/Test that is
     closest to the targets (exhaustive search, or seeded random search when there are many groups).
     No side may overshoot its target by more than TOL.
  4. Fallback: if Test or Cal is still short by more than TOL, top it up with a contiguous block
     from the END of the largest Train book that is alone in its group (so no grouped partner
     stays in Train), else the largest book in the largest group:
         [ train ... | gap | cal block | gap | test block ]
     with GAP_CHUNKS discarded between blocks. An author with a single book is split only this way.
  5. Purge: any Cal/Test chunk with > OVERLAP_THR of its shingles in that author's Train chunks
     is dropped from both sides (side = "purged"). Train here INCLUDES duplicate books, so the
     purge is valid whether or not duplicates are used for training.
  6. Duplicates: a book is a duplicate if >= DUP_COVER of its chunks have > OVERLAP_THR of their
     shingles in ONE larger book of the same author (column duplicate_of). Duplicates do not
     count towards the 70/10/20 targets and are never block sources; they stay in their work
     group, so a duplicate is always on the same side as the book that contains it.
     Module 1 drops held-out duplicates always, and Train duplicates unless DUPLICATES=keep.
     So Cal and Test are identical with and without duplicates; only Train changes.
Cal is held out but unused in step 3, so step 4 can fit T and the view weights on it while
Train and Test stay exactly the same.

Outputs (in stylometry/splits/):
  book_split.csv         one row per canonical chunk: author, book, chunk_id, group, side, duplicate_of
  book_split_books.csv   one row per book: group, n_chunks, how its chunks were assigned
  book_split_summary.csv one row per author: counts and shares per side
  book_overlap.csv       directed within-author book overlaps used for grouping
"""
import csv
import itertools
import random
from collections import Counter, defaultdict

from config import CANONICAL_AUTHORS, CHUNK_SET, PROJECT_ROOT, CHUNK_WORDS, BASE_CHUNK_WORDS

# The split is defined on 300-word chunks; longer chunks get theirs from make_merged_split.py
if CHUNK_WORDS != BASE_CHUNK_WORDS:
    raise SystemExit(f"make_book_split.py builds the {BASE_CHUNK_WORDS}-word split only (CHUNK_WORDS is "
                     f"{CHUNK_WORDS}). For longer chunks run: CHUNK_WORDS={CHUNK_WORDS} python make_merged_split.py")
from make_chunks import load_chunks

SEED = 42
TARGET = {"test": 0.20, "cal": 0.10}
TOL = 0.05                # whole-group share may miss a target by this much before blocks are used
GAP_CHUNKS = 5            # chunks discarded between block-split segments
NGRAM = 8
OVERLAP_THR = 0.20        # a chunk "overlaps" if > 20% of its 8-word shingles occur elsewhere
GROUP_LINK = 0.20         # books are grouped if >= 20% of one book's chunks overlap the other
DUP_COVER = 0.90          # a book is a duplicate if >= 90% of its chunks overlap one larger book
EXHAUSTIVE_MAX = 11       # search all 3^k assignments up to this many groups
N_RANDOM = 300_000        # otherwise this many seeded random assignments
OUT_DIR = PROJECT_ROOT / "stylometry" / "splits"


def shingles(text):
    words = text.split()
    return {hash(tuple(words[i:i + NGRAM])) for i in range(len(words) - NGRAM + 1)}


_CHUNKS = None


def load_author(author):
    """book -> list of (chunk_id, shingle set), chunks in reading order.
    Canonical authors are in the "common" layer, so this is the same for every chunk set."""
    global _CHUNKS
    if _CHUNKS is None:
        _CHUNKS = load_chunks(CHUNK_SET)   # sorted by (author, book, chunk_id)
    books = {}
    for row in _CHUNKS[_CHUNKS.author == author].itertuples(index=False):
        books.setdefault(row.book, []).append((row.chunk_id, shingles(row.text)))
    return books


def book_overlaps(books):
    """{(A, B): share of A's chunks with > OVERLAP_THR of shingles in B}."""
    owner = defaultdict(set)
    for b, chunks in books.items():
        for _, s in chunks:
            for h in s:
                owner[h].add(b)
    out = {}
    for a, chunks in books.items():
        counts = Counter()
        for _, s in chunks:
            if not s:
                continue
            per = Counter(b for h in s for b in owner[h] if b != a)
            counts.update(b for b, k in per.items() if k / len(s) > OVERLAP_THR)
        for b, k in counts.items():
            out[(a, b)] = k / len(chunks)
    return out


def make_groups(books, overlaps):
    parent = {b: b for b in books}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for (a, b), share in overlaps.items():
        if share >= GROUP_LINK:
            parent[find(a)] = find(b)
    groups = defaultdict(list)
    for b in books:
        groups[find(b)].append(b)
    # name each group after its largest book; order groups largest first
    named = {max(m, key=lambda b: len(books[b])): sorted(m) for m in groups.values()}
    return dict(sorted(named.items(), key=lambda kv: -sum(len(books[b]) for b in kv[1])))


def best_assignment(sizes, total, rng):
    """Assign groups (sizes) to train/cal/test, closest to TARGET. Returns tuple of sides."""
    sides = ("train", "cal", "test")
    def cost(assign):
        t = sum(s for s, a in zip(sizes, assign) if a == "test") / total
        c = sum(s for s, a in zip(sizes, assign) if a == "cal") / total
        # Overshoot cannot be repaired (blocks only add chunks), so it is not allowed
        if t > TARGET["test"] + TOL or c > TARGET["cal"] + TOL:
            return float("inf")
        return abs(t - TARGET["test"]) + abs(c - TARGET["cal"])
    if len(sizes) <= EXHAUSTIVE_MAX:
        candidates = itertools.product(sides, repeat=len(sizes))
    else:
        candidates = (tuple(rng.choice(sides) for _ in sizes) for _ in range(N_RANDOM))
    best, best_cost = ("train",) * len(sizes), cost(("train",) * len(sizes))
    for assign in candidates:
        c = cost(assign)
        if c < best_cost - 1e-12:
            best, best_cost = assign, c
    return best


def split_author(author, rng):
    books = load_author(author)
    overlaps = book_overlaps(books)
    groups = make_groups(books, overlaps)
    duplicate_of = {}
    for (a, b), share in sorted(overlaps.items(), key=lambda kv: -kv[1]):
        if share >= DUP_COVER and len(books[b]) > len(books[a]) and a not in duplicate_of:
            duplicate_of[a] = b
    size = lambda b: 0 if b in duplicate_of else len(books[b])   # duplicates don't count
    total = sum(size(b) for b in books)
    names = sorted(groups, key=lambda g: -sum(size(b) for b in groups[g]))
    largest, others = names[0], names[1:]
    sizes = [sum(size(b) for b in groups[g]) for g in others]

    assign = dict(zip(others, best_assignment(sizes, total, rng)))
    assign[largest] = "train"

    side = {}  # (book, chunk_id) -> side
    for g, members in groups.items():
        for b in members:
            for cid, _ in books[b]:
                side[(b, cid)] = assign[g]
    book_note = {b: f"whole group -> {assign[g]}" for g, m in groups.items() for b in m}

    # Fallback: top up Test / Cal from the end of the largest book in the largest group
    have = Counter(v for (b, _), v in side.items() if b not in duplicate_of)
    need = {k: round(TARGET[k] * total) - have[k] if TARGET[k] - have[k] / total > TOL else 0
            for k in ("test", "cal")}
    if need["test"] or need["cal"]:
        # Block source: the largest Train book that is alone in its group (a book that shares
        # text with another Train book would mostly be purged); else the largest book overall.
        solo = [m[0] for g, m in groups.items() if assign[g] == "train" and len(m) == 1]
        block_book = max(solo or [b for b in groups[largest] if b not in duplicate_of],
                         key=lambda b: len(books[b]))
        ids = [cid for cid, _ in books[block_book]]
        pos, segments = len(ids), []
        for k in ("test", "cal"):           # test at the very end, cal just before it
            if need[k]:
                start = max(pos - need[k], 0)
                segments.append((k, start, pos))
                for cid in ids[start:pos]:
                    side[(block_book, cid)] = k
                gap_start = max(start - GAP_CHUNKS, 0)
                for cid in ids[gap_start:start]:
                    side[(block_book, cid)] = "gap"
                pos = gap_start
        desc = ", ".join(f"{k} = {ids[s]}..{ids[e - 1]}" for k, s, e in reversed(segments))
        book_note[block_book] = (f"block split: train = {ids[0]}..{ids[pos - 1]}, {desc}; "
                                 f"{GAP_CHUNKS}-chunk gaps discarded")

    # Purge held-out chunks that overlap this author's training text
    train_sh = set()
    for b, chunks in books.items():
        for cid, s in chunks:
            if side[(b, cid)] == "train":
                train_sh |= s
    for b, chunks in books.items():
        for cid, s in chunks:
            if side[(b, cid)] in ("test", "cal") and s and len(s & train_sh) / len(s) > OVERLAP_THR:
                side[(b, cid)] = "purged"

    group_of = {b: g for g, m in groups.items() for b in m}
    rows = [{"author": author, "book": b, "chunk_id": cid, "group": group_of[b], "side": side[(b, cid)],
             "duplicate_of": duplicate_of.get(b, "")}
            for b, chunks in books.items() for cid, _ in chunks]
    book_rows = [{"author": author, "book": b, "group": group_of[b], "n_chunks": len(books[b]),
                  "duplicate_of": duplicate_of.get(b, ""),
                  **{f"n_{k}": sum(1 for cid, _ in books[b] if side[(b, cid)] == k)
                     for k in ("train", "cal", "test", "gap", "purged")},
                  "assignment": book_note[b]} for b in books]
    overlap_rows = [{"author": author, "book": a, "overlaps_book": b, "share_of_chunks": round(v, 4),
                     "grouped": v >= GROUP_LINK} for (a, b), v in sorted(overlaps.items()) if v >= 0.01]
    return rows, book_rows, overlap_rows


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    rng = random.Random(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows, all_books, all_overlaps, summary = [], [], [], []
    for author in CANONICAL_AUTHORS:
        print(f"{author} ...", flush=True)
        rows, book_rows, overlap_rows = split_author(author, rng)
        all_rows += rows; all_books += book_rows; all_overlaps += overlap_rows
        # Counts and shares exclude duplicate books (they are reported separately)
        kept = [r for r in rows if not r["duplicate_of"]]
        n = Counter(r["side"] for r in kept)
        total = len(kept)
        dups = [r for r in rows if r["duplicate_of"]]
        summary.append({"author": author, "n_chunks": total,
                        "n_books": sum(1 for r in book_rows if not r["duplicate_of"]),
                        "n_groups": len({r["group"] for r in book_rows}),
                        **{f"n_{k}": n[k] for k in ("train", "cal", "test", "gap", "purged")},
                        **{f"pct_{k}": round(100 * n[k] / total, 1) for k in ("train", "cal", "test")},
                        "block_split": any(r["assignment"].startswith("block") for r in book_rows),
                        "n_duplicate_books": len({r["book"] for r in dups}),
                        "n_duplicate_train_chunks": sum(r["side"] == "train" for r in dups),
                        "n_duplicate_heldout_chunks": sum(r["side"] != "train" for r in dups)})
        s = summary[-1]
        print(f"   {s['n_books']} books / {s['n_groups']} groups: train {s['pct_train']}%  "
              f"cal {s['pct_cal']}%  test {s['pct_test']}%  (gap {s['n_gap']}, purged {s['n_purged']})"
              + ("  [block split]" if s["block_split"] else "")
              + (f"  [{s['n_duplicate_books']} duplicate books: {s['n_duplicate_train_chunks']} train"
                 f" / {s['n_duplicate_heldout_chunks']} held-out chunks]" if dups else ""))
    write(OUT_DIR / "book_split.csv", all_rows)
    write(OUT_DIR / "book_split_books.csv", all_books)
    write(OUT_DIR / "book_split_summary.csv", summary)
    write(OUT_DIR / "book_overlap.csv", all_overlaps)
    print(f"\nWrote {OUT_DIR}/book_split*.csv and book_overlap.csv")


if __name__ == "__main__":
    main()

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer
import warnings
import re
import json
import joblib
from scipy.sparse import hstack, save_npz
import os

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. CONFIGURATION & PATHS
# ==============================================================================
from config import (CHUNK_SET, RUN_NAME, SPLIT, DUPLICATES, CHUNKS_FILE, STOPWORDS_PATH, BOOK_SPLIT_PATH,
                    CANONICAL_AUTHORS, PIPELINE_OUTPUT as OUTPUT_DIR)
from make_chunks import load_chunks
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
print(f"Chunk set: {CHUNK_SET}, run: {RUN_NAME}, split: {SPLIT}"
      + (f", duplicates: {DUPLICATES}" if SPLIT == "book" else "") + f" ({CHUNKS_FILE}) -> outputs in {OUTPUT_DIR}")

# All chunks of this chunk set, sorted by (author, book, chunk_id)
chunks_df = load_chunks(CHUNK_SET)

# Madnun (disputed) authors: every Target_* author in the chosen chunk set
# (4 for "original", 6 for "ibnsina_fakhrdin").
MADNUN_AUTHORS = sorted(a for a in chunks_df.author.unique() if a.startswith("Target_"))
print(f"Madnun targets: {MADNUN_AUTHORS}")

# Feature vocabulary limits (Top-K)
MAX_CHAR = 2000
MAX_STOP = 500
MAX_POS = 500

# ==============================================================================
# 2. HELPER FUNCTIONS
# ==============================================================================
def load_stopwords(path):
    with open(path, 'r', encoding='utf-8') as f:
        return set(line.strip() for line in f if line.strip())

def whitespace_tokenizer(text):
    """Standard Arabic whitespace tokenizer."""
    return text.split()

def make_stopword_tokenizer(stop_set):
    """Custom tokenizer that filters text down to ONLY stopwords.
    This allows CountVectorizer to extract n-grams of stop-word sequences."""
    def tokenizer(text):
        words = text.split()
        return [w for w in words if w in stop_set]
    return tokenizer

def join_pos(content):
    """POS tags of one chunk as a space-separated string ("" if the book has no POS file)."""
    if content is None:
        return ""
    tags = re.split(r"\s+", content.strip())
    return " ".join(tags)

# ==============================================================================
# 3. DATA LOADING & 5-WAY PARTITIONING
# ==============================================================================
print("Loading chunks and partitioning into 5 splits...")

# Initialize the 5 splits
splits = {
    "Train_6": {"texts": [], "pos_texts": [], "authors": [], "meta": []},
    "Test_6": {"texts": [], "pos_texts": [], "authors": [], "meta": []},
    "Train_5": {"texts": [], "pos_texts": [], "authors": [], "meta": []},
    "Ikhwan_All": {"texts": [], "pos_texts": [], "authors": [], "meta": []},
    "Madnun": {"texts": [], "pos_texts": [], "authors": [], "meta": []}
}
if SPLIT == "book":
    # Calibration split (whole books, held out). Unused by Modules 2-3 until step 4.
    splits["Cal_6"] = {"texts": [], "pos_texts": [], "authors": [], "meta": []}

# Group canonical authors for deterministic 80/20 splitting
author_chunks = {auth: [] for auth in CANONICAL_AUTHORS}
madnun_chunks = []

for row in chunks_df.itertuples(index=False):
    author_name, book_name, chunk_id = row.author, row.book, row.chunk_id
    # file_path: where the chunk comes from (layer/author/book/chunk in chunks.parquet)
    meta = {"chunk_id": chunk_id, "author": author_name, "book": book_name,
            "file_path": f"{CHUNKS_FILE.name}:{row.layer}/{author_name}/{book_name}/{chunk_id}"}
    
    txt = row.text
    pos_txt = join_pos(row.pos)
    
    if author_name in MADNUN_AUTHORS:
        madnun_chunks.append((txt, pos_txt, author_name, meta))
    elif author_name in CANONICAL_AUTHORS:
        author_chunks[author_name].append((txt, pos_txt, author_name, meta))

if SPLIT == "book":
    # Book-level Train/Cal/Test from make_book_split.py; "gap", "purged" and "duplicate" chunks are dropped
    book_split = pd.read_csv(BOOK_SPLIT_PATH, keep_default_na=False)
    # Duplicate books: always dropped from Cal/Test; dropped from Train unless DUPLICATES=keep
    is_dup = book_split.duplicate_of != ""
    drop_dup = is_dup & ((book_split.side != "train") | (DUPLICATES == "drop"))
    book_split.loc[drop_dup, "side"] = "duplicate"
    print(f"Duplicate books: {book_split.loc[is_dup, 'book'].nunique()}; "
          f"{(is_dup & ~drop_dup).sum()} duplicate chunks kept in Train, {drop_dup.sum()} dropped")
    side_of = dict(zip(zip(book_split.author, book_split.book, book_split.chunk_id), book_split.side))
    missing = [m["file_path"] for a in CANONICAL_AUTHORS for *_, m in author_chunks[a]
               if (m["author"], m["book"], m["chunk_id"]) not in side_of]
    assert not missing, f"{len(missing)} chunks missing from {BOOK_SPLIT_PATH}, e.g. {missing[:3]}"

# Deterministic split for canonical authors
np.random.seed(42)
for auth in CANONICAL_AUTHORS:
    chunks = author_chunks[auth]
    if SPLIT == "book":
        side = lambda c: side_of[(c[3]["author"], c[3]["book"], c[3]["chunk_id"])]
        train_chunks = [c for c in chunks if side(c) == "train"]
        test_chunks = [c for c in chunks if side(c) == "test"]
        for txt, pos, a, meta in (c for c in chunks if side(c) == "cal"):
            splits["Cal_6"]["texts"].append(txt); splits["Cal_6"]["pos_texts"].append(pos)
            splits["Cal_6"]["authors"].append(a); splits["Cal_6"]["meta"].append(meta)
    else:
        # Old chunk-level 80/20 shuffle (step-2 baseline)
        np.random.shuffle(chunks)
        split_idx = int(len(chunks) * 0.8)
        train_chunks = chunks[:split_idx]
        test_chunks = chunks[split_idx:]

    for txt, pos, a, meta in train_chunks:
        splits["Train_6"]["texts"].append(txt); splits["Train_6"]["pos_texts"].append(pos)
        splits["Train_6"]["authors"].append(a); splits["Train_6"]["meta"].append(meta)
        
        if a != "IkhwanSafa": # Build Train_5 by excluding Ikhwan
            splits["Train_5"]["texts"].append(txt); splits["Train_5"]["pos_texts"].append(pos)
            splits["Train_5"]["authors"].append(a); splits["Train_5"]["meta"].append(meta)
            
    for txt, pos, a, meta in test_chunks:
        splits["Test_6"]["texts"].append(txt); splits["Test_6"]["pos_texts"].append(pos)
        splits["Test_6"]["authors"].append(a); splits["Test_6"]["meta"].append(meta)

# Populate Ikhwan_All with 100% of Ikhwan chunks
for txt, pos, a, meta in author_chunks["IkhwanSafa"]:
    splits["Ikhwan_All"]["texts"].append(txt); splits["Ikhwan_All"]["pos_texts"].append(pos)
    splits["Ikhwan_All"]["authors"].append(a); splits["Ikhwan_All"]["meta"].append(meta)

# Populate Madnun with 100% of disputed chunks
for txt, pos, auth, meta in madnun_chunks:
    splits["Madnun"]["texts"].append(txt); splits["Madnun"]["pos_texts"].append(pos)
    splits["Madnun"]["authors"].append(auth); splits["Madnun"]["meta"].append(meta)

for split_name, d in splits.items():
    print(f"  {split_name}: {len(d['texts'])} chunks")

# ==============================================================================
# 4. VOCABULARY LOCKING & VECTORIZER FITTING (Train_6 ONLY)
# ==============================================================================
print("\nFitting vectorizers EXCLUSIVELY on Train_6 to lock vocabulary...")
stop_set = load_stopwords(STOPWORDS_PATH)

def fit_top_k(name, k, docs, **params):
    """
    CountVectorizer locked to the k most frequent n-grams in docs (total count over Train_6), with
    ties broken deterministically by the n-gram itself (2026-11-29).

    CountVectorizer(max_features=k) selects with an unstable sort, so n-grams tied at the cut-off
    could be chosen differently on different CPUs (seen at 600 and 900 words: the two array tasks,
    on different nodes, kept different tied n-grams). Without a tie at the cut-off the selected set
    is identical to max_features=k. Columns are in alphabetical order, as with max_features.
    """
    full = CountVectorizer(**params)
    X = full.fit_transform(docs)
    tf = np.asarray(X.sum(axis=0)).ravel()
    terms = full.get_feature_names_out()
    order = np.lexsort((terms, -tf))                 # count descending, then n-gram ascending
    keep = order[:k]
    if len(tf) > k:
        cut = tf[order[k - 1]]
        tied_in, tied_all = int((tf[keep] == cut).sum()), int((tf == cut).sum())
        note = (f"tie at the cut-off: {tied_all} n-grams with count {cut}, {tied_in} kept "
                f"(by n-gram order)" if tied_all > tied_in else "no tie at the cut-off")
    else:
        note = f"only {len(tf)} distinct n-grams (<= {k}), all kept"
    print(f"  {name}: {len(terms)} distinct n-grams in Train_6, top {min(k, len(tf))} kept; {note}")
    vocab = sorted(terms[keep])
    vec = CountVectorizer(**params, vocabulary=vocab)
    vec.fit(docs[:1])                                # sets vocabulary_ from the fixed list
    return vec


# FIT ONLY ON TRAIN_6
# View A: Character 4-grams (analyzer='char' captures spaces/sub-word habits)
vec_char = fit_top_k("char 4-grams", MAX_CHAR, splits["Train_6"]["texts"],
                     analyzer='char', ngram_range=(4, 4))

# View B: Stop-word trigrams (filters to stopwords, then extracts trigrams). Trigrams only
# (2026-11-25): with ngram_range (2, 3) every trigram's two bigrams were counted as extra evidence.
vec_stop = fit_top_k("stop-word trigrams", MAX_STOP, splits["Train_6"]["texts"],
                     tokenizer=make_stopword_tokenizer(stop_set), token_pattern=None, ngram_range=(3, 3))

# View C: POS tag trigrams (trigrams only, as for View B)
vec_pos = fit_top_k("POS trigrams", MAX_POS, splits["Train_6"]["pos_texts"],
                    tokenizer=whitespace_tokenizer, token_pattern=None, ngram_range=(3, 3))

# Save locked vocabularies for reproducibility
joblib.dump(vec_char.vocabulary_, OUTPUT_DIR / "vocab_char.pkl")
joblib.dump(vec_stop.vocabulary_, OUTPUT_DIR / "vocab_stop.pkl")
joblib.dump(vec_pos.vocabulary_, OUTPUT_DIR / "vocab_pos.pkl")

# ==============================================================================
# 5. TRANSFORM ALL SPLITS & BUILD 7 VIEWS
# ==============================================================================
print("\nTransforming splits and building 7 combinatorial views...")

def build_views(texts, pos_texts):
    X_char = vec_char.transform(texts)
    X_stop = vec_stop.transform(texts)
    X_pos = vec_pos.transform(pos_texts)
    
    # 7 Views: 3 single, 3 pairwise, 1 combined
    return {
        "V1_char": X_char,
        "V2_stop": X_stop,
        "V3_pos": X_pos,
        "V4_stop_pos": hstack([X_stop, X_pos]),
        "V5_stop_char": hstack([X_stop, X_char]),
        "V6_pos_char": hstack([X_pos, X_char]),
        "V7_all": hstack([X_stop, X_pos, X_char])
    }

split_views = {}
for split_name, d in splits.items():
    print(f"  Processing {split_name}...")
    views = build_views(d["texts"], d["pos_texts"])
    split_views[split_name] = views
    
    # Save 7 sparse matrices per split (35 total)
    for view_name, X in views.items():
        save_npz(OUTPUT_DIR / f"{split_name}_{view_name}.npz", X)
        
    # Save metadata and author labels
    pd.DataFrame(d["meta"]).to_csv(OUTPUT_DIR / f"{split_name}_metadata.csv", index=False)
    pd.Series(d["authors"]).to_csv(OUTPUT_DIR / f"{split_name}_authors.csv", index=False, header=False)

# ==============================================================================
# 6. COMPUTE BASE FREQUENCIES f^(a,m) FOR TRAIN_6
# ==============================================================================
print("\nComputing and verifying base frequencies f^(a,m) for Train_6...")
train_6_authors = np.array(splits["Train_6"]["authors"])
unique_authors = sorted(list(set(train_6_authors)))

base_freqs = {}
for auth in unique_authors:
    auth_mask = train_6_authors == auth
    base_freqs[auth] = {}
    
    for view_name, X in split_views["Train_6"].items():
        # Sum integer counts for this author across all their training chunks
        X_auth = X[auth_mask]
        counts = np.asarray(X_auth.sum(axis=0)).flatten().astype(np.float64)
        
        # Normalize to probability simplex (must sum to 1.0)
        total = counts.sum()
        f = counts / total if total > 0 else np.zeros_like(counts)
            
        # Rigorous verification
        assert np.isclose(f.sum(), 1.0, atol=1e-6), f"Base freq for {auth} {view_name} failed sum check!"
        base_freqs[auth][view_name] = f

# Save base frequencies for Module 2 (Empirical Bayes)
joblib.dump(base_freqs, OUTPUT_DIR / "base_frequencies.pkl")

print(f"\n✅ Pipeline complete. 35 sparse matrices and base frequencies saved to {OUTPUT_DIR}/")

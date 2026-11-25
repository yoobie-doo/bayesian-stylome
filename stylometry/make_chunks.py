"""
Build data/chunks.parquet from the full texts in data/texts/ (one table, every chunk stored once).

    python make_chunks.py              # build (or rebuild) data/chunks.parquet
    python make_chunks.py --if-needed  # build only if the file is missing or out of date

Layout of data/texts/:
    common/<author>/<book>.txt|.pos       texts shared by every chunk set
    <chunk set>/<author>/<book>.txt|.pos  texts only that chunk set has (e.g. original/, ibnsina_fakhrdin/)
An author folder is either in common/ or in chunk-set folders, never both.

Chunking (identical to misc/chunker.ipynb, which produced the original chunk folders; verified to
reproduce all of them byte for byte): collapse all whitespace, split on spaces, and cut into
consecutive 300-word pieces chunk_0001, chunk_0002, ... (the last piece may be shorter). .txt and
.pos files are chunked the same way and must give the same number of chunks.

Chunk length: CHUNK_WORDS (config.py; default 300). With CHUNK_WORDS = k * 300 the file is
data/chunks_w<N>.parquet, and chunk j is exactly 300-word chunks (j-1)k+1 .. jk joined (cutting
starts at word 0 in both cases); make_merged_split.py relies on this.
    CHUNK_WORDS=900 python make_chunks.py --if-needed

Table columns: layer, author, book, chunk_id, text, pos (pos is None if the book has no .pos file).
A chunk set = the rows of layer "common" plus the rows of its own layer.

The file records a fingerprint of data/texts/; load_chunks() refuses a file built from different
texts, so a stale file can never be used silently. The file is not in git (see .gitignore): it is
rebuilt from the texts on each machine.
"""
import argparse
import hashlib
import os
import re
import socket
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from config import CHUNKS_FILE, TEXTS_DIR, CHUNK_WORDS

CHUNK_SIZE = CHUNK_WORDS
COMMON = "common"
COLUMNS = ["layer", "author", "book", "chunk_id", "text", "pos"]


def texts_fingerprint(texts_dir=TEXTS_DIR):
    """SHA-256 over the relative path and content hash of every file in data/texts/."""
    h = hashlib.sha256()
    for p in sorted(q for q in texts_dir.rglob("*") if q.is_file()):
        h.update(str(p.relative_to(texts_dir)).encode())
        h.update(hashlib.sha256(p.read_bytes()).digest())
    return h.hexdigest()


def chunk_text(text):
    words = re.sub(r"\s+", " ", text).strip().split()
    return [" ".join(words[i:i + CHUNK_SIZE]) for i in range(0, len(words), CHUNK_SIZE)]


def build(texts_dir=TEXTS_DIR, out=CHUNKS_FILE):
    layers = sorted(p.name for p in texts_dir.iterdir() if p.is_dir())
    assert COMMON in layers, f"{texts_dir} has no {COMMON}/ folder"
    common_authors = {p.name for p in (texts_dir / COMMON).iterdir() if p.is_dir()}
    for layer in layers:
        if layer != COMMON:
            clash = common_authors & {p.name for p in (texts_dir / layer).iterdir() if p.is_dir()}
            assert not clash, f"author(s) {sorted(clash)} are in both {COMMON}/ and {layer}/"

    fingerprint = texts_fingerprint(texts_dir)
    rows = []
    for layer in layers:
        for txt in sorted((texts_dir / layer).glob("*/*.txt")):
            author, book = txt.parent.name, txt.stem
            text_chunks = chunk_text(txt.read_text(encoding="utf-8"))
            pos_file = txt.with_suffix(".pos")
            pos_chunks = chunk_text(pos_file.read_text(encoding="utf-8")) if pos_file.exists() else None
            if pos_chunks is not None and len(pos_chunks) != len(text_chunks):
                raise ValueError(f"{txt}: {len(text_chunks)} text chunks but {len(pos_chunks)} POS chunks")
            for i, t in enumerate(text_chunks):
                rows.append((layer, author, book, f"chunk_{i + 1:04d}", t,
                             pos_chunks[i] if pos_chunks is not None else None))
    df = pd.DataFrame(rows, columns=COLUMNS)

    table = pa.Table.from_pandas(df, preserve_index=False)
    table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                           b"texts_fingerprint": fingerprint.encode(),
                                           b"chunk_size": str(CHUNK_SIZE).encode()})
    # Write to a temporary file and rename: parallel jobs never see a half-written file
    tmp = out.with_name(f"{out.name}.tmp.{socket.gethostname()}.{os.getpid()}")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, out)
    print(f"Wrote {out}: {len(df)} chunks in layers "
          + ", ".join(f"{l} {n}" for l, n in df.layer.value_counts().sort_index().items())
          + f"; {out.stat().st_size / 1e6:.0f} MB; texts fingerprint {fingerprint[:12]}")
    return df


def stored_fingerprint(path=CHUNKS_FILE):
    if not path.exists():
        return None
    meta = pq.read_schema(path).metadata or {}
    return meta.get(b"texts_fingerprint", b"").decode() or None


def stored_chunk_size(path=CHUNKS_FILE):
    if not path.exists():
        return None
    meta = pq.read_schema(path).metadata or {}
    return int(meta.get(b"chunk_size", b"0").decode() or 0) or None


def up_to_date(path=CHUNKS_FILE):
    return stored_fingerprint(path) == texts_fingerprint() and stored_chunk_size(path) == CHUNK_SIZE


def load_chunks(chunk_set, path=CHUNKS_FILE, texts_dir=TEXTS_DIR):
    """
    All chunks of one chunk set (layer common + the set's own layer), sorted by
    (author, book, chunk_id): the same order in which the pipeline used to read the chunk files.
    """
    if not path.exists():
        raise SystemExit(f"{path} not found. Build it with: python stylometry/make_chunks.py")
    if stored_fingerprint(path) != texts_fingerprint(texts_dir):
        raise SystemExit(f"{path} was built from different texts than {texts_dir}. "
                         f"Rebuild it with: python stylometry/make_chunks.py")
    if stored_chunk_size(path) != CHUNK_SIZE:
        raise SystemExit(f"{path} has {stored_chunk_size(path)}-word chunks, but CHUNK_WORDS is {CHUNK_SIZE}. "
                         f"Rebuild it with: CHUNK_WORDS={CHUNK_SIZE} python stylometry/make_chunks.py")
    df = pd.read_parquet(path, filters=[("layer", "in", [COMMON, chunk_set])])
    if not (df.layer == chunk_set).any():
        raise SystemExit(f"Chunk set '{chunk_set}' has no texts in {texts_dir / chunk_set}")
    return df.sort_values(["author", "book", "chunk_id"], kind="mergesort").reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--if-needed", action="store_true",
                        help="build only if the file is missing or was built from other texts")
    args, _ = parser.parse_known_args()
    if args.if_needed and up_to_date():
        print(f"{CHUNKS_FILE} is up to date")
    else:
        build()

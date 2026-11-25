"""
Shared paths and run settings for all pipeline modules.

Choose the chunk set with either (command-line flag wins):
    python feature_engineering.py --chunk-set original
    CHUNK_SET=original python feature_engineering.py

Valid chunk sets are the folders in data/texts/ other than common/, e.g. "original" or
"ibnsina_fakhrdin". The chunks themselves are read from data/chunks.parquet, built from data/texts/
by make_chunks.py (not in git; rebuild it after cloning or after changing any text).
Outputs go to stylometry/pipeline_output/<chunk set>/<run name>/, so runs never overwrite each other.
Set the run name with --run-name or RUN_NAME (default "default"); use the SAME run name for all
four modules of one run, e.g. --run-name chunksplit_prefix.
Set the train/test split with --split chunk|book or SPLIT (default "book").
Duplicate books in Train (book split only): --duplicates drop|keep or DUPLICATES (default "drop").
Chunk length in words: --chunk-words N or CHUNK_WORDS (default 300; a multiple of 300, e.g. 600 or
900). Larger chunks are exactly k consecutive 300-word chunks; they are read from
data/chunks_w<N>.parquet and split by splits/book_split_w<N>.csv, which make_merged_split.py derives
from the 300-word split so every book keeps its side. 300-word runs use the original file names.
Paths are anchored to this file, so scripts work from any working directory.
"""
import argparse
import os
from pathlib import Path

DEFAULT_CHUNK_SET = "ibnsina_fakhrdin"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
STOPWORDS_PATH = DATA_DIR / "stopwords.txt"
TREATISE_INPUT = PROJECT_ROOT / "stylometry" / "treatise_input"

_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--chunk-set", default=os.environ.get("CHUNK_SET", DEFAULT_CHUNK_SET))
_parser.add_argument("--run-name", default=os.environ.get("RUN_NAME", "default"))
_parser.add_argument("--split", choices=["chunk", "book"], default=os.environ.get("SPLIT", "book"))
_parser.add_argument("--duplicates", choices=["drop", "keep"], default=os.environ.get("DUPLICATES", "drop"))
_parser.add_argument("--chunk-words", type=int, default=int(os.environ.get("CHUNK_WORDS", "300")))
_args = _parser.parse_known_args()[0]  # parse_known_args: safe inside Jupyter
CHUNK_SET, RUN_NAME, SPLIT, DUPLICATES = _args.chunk_set, _args.run_name, _args.split, _args.duplicates

# Chunk length. The book split was built on 300-word chunks; longer chunks must be whole multiples
# so that each one is exactly k consecutive 300-word chunks and inherits their side of the split.
BASE_CHUNK_WORDS = 300
CHUNK_WORDS = _args.chunk_words
if CHUNK_WORDS < BASE_CHUNK_WORDS or CHUNK_WORDS % BASE_CHUNK_WORDS:
    raise SystemExit(f"CHUNK_WORDS must be a multiple of {BASE_CHUNK_WORDS} (got {CHUNK_WORDS}).")
_SIZE_SUFFIX = "" if CHUNK_WORDS == BASE_CHUNK_WORDS else f"_w{CHUNK_WORDS}"

# Train/test split: "chunk" = old 80/20 shuffle of chunks (step-2 baseline);
# "book" = splits/book_split.csv made by make_book_split.py (steps 3-4).
# Duplicate books (duplicate_of in book_split.csv; book split only): held-out duplicates are always
# dropped; Train duplicates are dropped too unless DUPLICATES=keep (ablation). Cal/Test are identical
# either way.
BASE_BOOK_SPLIT_PATH = PROJECT_ROOT / "stylometry" / "splits" / "book_split.csv"   # 300-word chunks
BOOK_SPLIT_PATH = BASE_BOOK_SPLIT_PATH.with_name(f"book_split{_SIZE_SUFFIX}.csv")  # this run's chunks

CANONICAL_AUTHORS = [
    "AbuNasrFarabi",
    "IbnCarabi",
    "IbnWalidTurtushi",
    "AbuTalibMakki",
    "IbnCarabiIshbili",
    "IbnYusufJuwayni",
    "FakhrDinRazi",
    "IbnHawazinQushayri",
    "IkhwanSafa",
    "Ghazali",
    "IbnSina"
]

TEXTS_DIR = DATA_DIR / "texts"            # full texts: common/ + one folder per chunk set
CHUNKS_FILE = DATA_DIR / f"chunks{_SIZE_SUFFIX}.parquet"  # all chunks, built from TEXTS_DIR by make_chunks.py
_available = sorted(p.name for p in TEXTS_DIR.iterdir() if p.is_dir() and p.name != "common") \
    if TEXTS_DIR.is_dir() else []
if CHUNK_SET not in _available:
    raise SystemExit(f"Unknown chunk set '{CHUNK_SET}': no folder {TEXTS_DIR / CHUNK_SET}. "
                     f"Available: {_available}")

PIPELINE_OUTPUT = PROJECT_ROOT / "stylometry" / "pipeline_output" / CHUNK_SET / RUN_NAME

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
_args = _parser.parse_known_args()[0]  # parse_known_args: safe inside Jupyter
CHUNK_SET, RUN_NAME, SPLIT, DUPLICATES = _args.chunk_set, _args.run_name, _args.split, _args.duplicates

# Train/test split: "chunk" = old 80/20 shuffle of chunks (step-2 baseline);
# "book" = splits/book_split.csv made by make_book_split.py (steps 3-4).
# Duplicate books (duplicate_of in book_split.csv; book split only): held-out duplicates are always
# dropped; Train duplicates are dropped too unless DUPLICATES=keep (ablation). Cal/Test are identical
# either way.
BOOK_SPLIT_PATH = PROJECT_ROOT / "stylometry" / "splits" / "book_split.csv"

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
CHUNKS_FILE = DATA_DIR / "chunks.parquet"  # all chunks, built from TEXTS_DIR by make_chunks.py
_available = sorted(p.name for p in TEXTS_DIR.iterdir() if p.is_dir() and p.name != "common") \
    if TEXTS_DIR.is_dir() else []
if CHUNK_SET not in _available:
    raise SystemExit(f"Unknown chunk set '{CHUNK_SET}': no folder {TEXTS_DIR / CHUNK_SET}. "
                     f"Available: {_available}")

PIPELINE_OUTPUT = PROJECT_ROOT / "stylometry" / "pipeline_output" / CHUNK_SET / RUN_NAME

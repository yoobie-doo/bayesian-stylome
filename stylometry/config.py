"""
Shared paths and run settings for all pipeline modules.

Choose the chunk set with either (command-line flag wins):
    python feature_engineering.py --chunk-set original
    CHUNK_SET=original python feature_engineering.py

Valid chunk sets are the data/chunks_<name>/ folders, e.g. "original" or "ibnsina_fakhrdin".
Outputs go to stylometry/pipeline_output/<chunk set>/<run name>/, so runs never overwrite each other.
Set the run name with --run-name or RUN_NAME (default "default"); use the SAME run name for all
four modules of one run, e.g. --run-name chunksplit_prefix.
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
_args = _parser.parse_known_args()[0]  # parse_known_args: safe inside Jupyter
CHUNK_SET, RUN_NAME = _args.chunk_set, _args.run_name

CHUNKS_DIR = DATA_DIR / f"chunks_{CHUNK_SET}"
if not CHUNKS_DIR.is_dir():
    available = sorted(p.name.removeprefix("chunks_") for p in DATA_DIR.glob("chunks_*"))
    raise SystemExit(f"Unknown chunk set '{CHUNK_SET}': {CHUNKS_DIR} not found. Available: {available}")

PIPELINE_OUTPUT = PROJECT_ROOT / "stylometry" / "pipeline_output" / CHUNK_SET / RUN_NAME
PIPELINE_OUTPUT.mkdir(parents=True, exist_ok=True)

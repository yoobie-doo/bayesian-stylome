# What Can Stylometry Say About a Compiled Text?

**Reuse, Leakage and Calibrated Uncertainty in the Attribution of *Maʿārij al-Quds***

Ayub Mohamed Nur, Khoury College of Computer Sciences, Northeastern University

This repository holds the code, data splits, reuse tables, result files and LaTeX source for a DH2027 long paper. The paper is in [`paper/`](paper/); the compiled PDF is [`paper/main.pdf`](paper/main.pdf).

## Abstract

Attributing classical Arabic texts by style runs into a problem that standard evaluation hides. Authors copied their predecessors, reused their own earlier work and compiled without marking whose words were whose, so a model can recognise copied passages and mistake their source for the author. We take *Maʿārij al-Quds*, a treatise on the soul attributed to al-Ghazālī (d. 505/1111) and disputed for nearly a century, as a test case. We rebuild an earlier attribution study around the constraints of the archive.

The model is a Dirichlet-Multinomial classifier over three views: character 4-grams, function-word trigrams and part-of-speech trigrams. The views are combined by log-linear pooling, calibrated on held-out books. Splitting the corpus by chunk, as the earlier study did, gives 79.3% accuracy; splitting it by work group gives 60.6% across eleven candidates. On unseen books accuracy is 53% (95% interval 40–64%), and errors follow genre and corpus composition.

A book-level decision rule, tested on 31 books of known authorship, is right in 13 of its 14 confident verdicts. However, it never confirms al-Ghazālī's own works at 300 words. Before scoring, we fixed a rule that removes text reused from Ibn Sīnā or al-Ghazālī, detected with Passim (about a third of the treatise). The remaining prose is neither attributed to al-Ghazālī nor confidently to anyone else. Scored whole, the treatise goes to Ibn Sīnā in three of four settings: the copied passages decide the verdict.

With this corpus and model, stylometry can neither confirm nor exclude al-Ghazālī as the author. The audit also corrects two misattributed OpenITI records and reverses the confident attribution of the earlier study.

**Keywords:** authorship attribution; classical Arabic; text reuse; evaluation design; *Maʿārij al-Quds*

## Repository layout

| Path | Contents |
|---|---|
| `stylometry/` | The pipeline (Modules 1–4), split and reuse scripts, the interpretability script and the results notebook |
| `stylometry/splits/` | The work-group split (`book_split.csv`), its 600- and 900-word versions, book overlaps and summaries |
| `stylometry/treatise_input/` | The *Maʿārij* reuse tables (per word and per chunk) and the Ikhwān treatise map |
| `stylometry/pipeline_output/` | Run results: metrics, test-book and *maḍnūn* scorings, run info (large intermediates are not tracked) |
| `stylometry/interpretation/` | Per-feature decompositions of individual verdicts (e.g. al-Qushayrī's *Risāla*) |
| `data/texts/` | Cleaned texts and POS-tagged versions, in two chunk sets (`original`, `ibnsina_fakhrdin`) plus `common` |
| `data/stopwords.txt` | Normalised Arabic function-word list |
| `passim-reuse/` | KITAB Passim alignments for the disputed texts |
| `slurm/run_pipeline.sbatch` | Cluster job that runs the pipeline on both chunk sets |
| `paper/` | LaTeX source, tables, figures and bibliography (see [`paper/README.md`](paper/README.md)) |
| `misc/` | Exploratory notebooks and the Ikhwān treatise mapping (not used in the paper) |

## Pipeline

| Module | Script | What it does |
|---|---|---|
| 1 | `feature_engineering.py` | Builds the three feature views from the chunks (vocabularies fitted on training data, deterministic tie-breaks) |
| 2 | `dirichlet_multinomial.py` | Fits a Dirichlet-Multinomial profile per author and view and estimates the concentration α₀ |
| 3 | `attribution_engine.py` | Fits the pooling and calibration, evaluates on the test split, validates the book rule and scores the disputed texts |
| 4 | `mixture_modeling.py` | Unsupervised clustering of the Ikhwān al-Ṣafāʾ (not part of this paper) |

Supporting scripts:

| Script | What it does |
|---|---|
| `make_chunks.py` | Cuts the texts into 300-, 600- or 900-word chunks and writes `data/chunks*.parquet` |
| `make_book_split.py` | Builds the work-group split |
| `make_merged_split.py` | Derives the 600- and 900-word splits by merging chunks |
| `make_reuse_table.py` | Applies the reuse rule to the Passim alignments |
| `score_maarij.py` | Produces the four *Maʿārij* scorings (all / clean / al-Ghazālī reuse / Ibn Sīnā reuse) |
| `interpret_contributions.py` | Decomposes a verdict into per-feature log-odds |
| `check_run.py` | Checks a finished run |
| `results.ipynb` | Writes every figure in the paper to `paper/figs/` |

## Reproducing the results

Requires Python 3.9 or later with `requirements.txt` installed. Part-of-speech tags were produced with CAMeL Tools v1.5.7 (`calima-msa-r13` database); the tagged `.pos` files are included.

```bash
pip install -r requirements.txt

# Chunks and the work-group split (chunks are built automatically by the SLURM job if missing)
python stylometry/make_chunks.py
python stylometry/make_book_split.py

# Main run and ablations (submit from the project root; edit the "EDIT THESE" block first)
SPLIT=book RUN_NAME=booksplit sbatch slurm/run_pipeline.sbatch
SPLIT=book DUPLICATES=keep RUN_NAME=booksplit_dupkept sbatch slurm/run_pipeline.sbatch
sbatch slurm/run_pipeline.sbatch                       # chunk-level baseline (chunksplit_prefix)
SPLIT=book CHUNK_WORDS=600 RUN_NAME=booksplit_w600 MODULES="1 2 3" sbatch slurm/run_pipeline.sbatch
SPLIT=book CHUNK_WORDS=900 RUN_NAME=booksplit_w900 MODULES="1 2 3" sbatch slurm/run_pipeline.sbatch

# Reuse rule and Maʿārij scoring
python stylometry/make_reuse_table.py
python stylometry/score_maarij.py --run-name booksplit
```

The 600- and 900-word runs need `stylometry/splits/book_split_w600.csv` and `book_split_w900.csv`, which are tracked. They are made from `book_split.csv` by `make_merged_split.py`.

Every run records the corpus fingerprint, git commit and package versions in `run_info.txt`. To build the paper, see [`paper/README.md`](paper/README.md); it needs XeLaTeX, biber and the Noto Serif, Noto Sans and Amiri fonts.

## Data sources

- **Texts:** [OpenITI](https://openiti.org/), release 2025.1.9 (Nigst et al. 2025).
- **Text reuse:** KITAB Passim alignments, data release 2023.1.8 (Smith et al. 2024). The alignments were computed on an earlier OpenITI release than the texts, so they are placed in our texts by their 5-word sequences.
- Two misattributed OpenITI records (a "Hidāya" under Ibn Sīnā and a *Tafsīr* under Ibn ʿArabī) were removed and reported upstream.

## Related work

This study corrects and supersedes the attribution analysis in the author's MA thesis: A. M. Nur, *Beyond Surface Matching: Computational Frameworks for Semantic-Lexical Collation and Probabilistic Stylometric Attribution in Classical Arabic Texts* (MA thesis, Tufts University, 2026; ProQuest 32859765, under embargo). A fuller historical reanalysis of the *Maʿārij*, with Kenneth Garden, is in preparation.

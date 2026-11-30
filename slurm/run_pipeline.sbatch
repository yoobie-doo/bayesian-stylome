#!/bin/bash
# =============================================================================
# Run Modules 1-4 on both chunk sets (notes/next-steps.md, steps 2 and 3)
#
# Submit from the project root:
#     sbatch slurm/run_pipeline.sbatch                                  # step 2 baseline
#     SPLIT=book RUN_NAME=booksplit sbatch slurm/run_pipeline.sbatch    # step 3
#     SPLIT=book DUPLICATES=keep RUN_NAME=booksplit_dupkept sbatch slurm/run_pipeline.sbatch
#                                                   # ablation: duplicate books kept in Train
#     SPLIT=book CHUNK_WORDS=900 RUN_NAME=booksplit_w900 MODULES="1 2 3" sbatch slurm/run_pipeline.sbatch
#                                                   # chunk-length check (600 or 900 words); needs
#                                                   # splits/book_split_w900.csv (make_merged_split.py)
#
# Step 3 needs stylometry/splits/book_split.csv (python stylometry/make_book_split.py).
# Module 1 reads data/chunks.parquet (not in git). Jobs that run Module 1 build it from data/texts/
# first if it is missing or out of date (python stylometry/make_chunks.py --if-needed).
#
# Running modules separately: MODULES picks which modules to run (default "1 2 3 4").
#     MODULES="1 2 3" sbatch slurm/run_pipeline.sbatch     # Modules 1-3 only
#     MODULES=4 sbatch slurm/run_pipeline.sbatch           # later: Module 4 into the SAME run
# A job without Module 1 continues an existing run: it needs that run's outputs, must use the
# same RUN_NAME / SPLIT / DUPLICATES (checked), and appends to run_info.txt.
#
# Array task 0 = original, task 1 = ibnsina_fakhrdin, running in parallel.
# Each task runs the chosen modules and then check_run.py on its own outputs.
# Task 0 also submits a small follow-up job that runs after BOTH tasks succeed
# and checks that the non-Madnun outputs are identical across the two chunk sets.
#
# Outputs: stylometry/pipeline_output/<chunk set>/$RUN_NAME/
# Logs:    slurm/logs/
#
# Before the first submit, edit the "EDIT THESE" block below.
# =============================================================================
#SBATCH --job-name=stylome
#SBATCH --array=0-1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=slurm/logs/%x_%A_%a.out
#SBATCH --error=slurm/logs/%x_%A_%a.out
#SBATCH --partition=short
##SBATCH --account=my_account       # EDIT: if your cluster requires an account

set -euo pipefail

# ----------------------------- EDIT THESE ------------------------------------
# How to get a Python (>=3.9) with requirements.txt installed. Pick one:
module load python/3.13.5
source /home/nur.ay/venvs/stylome/bin/activate
# conda activate stylome
SPLIT="${SPLIT:-chunk}"                    # chunk = old 80/20 chunk shuffle (step 2); book = book-level (step 3)
DUPLICATES="${DUPLICATES:-drop}"           # book split only: drop | keep duplicate books in Train (ablation)
RUN_NAME="${RUN_NAME:-chunksplit_prefix}"   # label for this run (step 2c: "chunk-level split, pre-fix")
OVERWRITE="${OVERWRITE:-0}"                # 1 = allow writing into an existing non-empty run folder
MODULES="${MODULES:-1 2 3}"              # which modules to run, e.g. "1 2 3", then later "4"
CHUNK_WORDS="${CHUNK_WORDS:-300}"          # words per chunk: 300 (main), or 600 / 900 (chunk-length check)
# -----------------------------------------------------------------------------

CHUNK_SETS=(original ibnsina_fakhrdin)
export CHUNK_SET="${CHUNK_SETS[$SLURM_ARRAY_TASK_ID]}"
export RUN_NAME SPLIT DUPLICATES CHUNK_WORDS

MODULE_NAMES=([1]=feature_engineering [2]=dirichlet_multinomial [3]=attribution_engine [4]=mixture_modeling)
# Each module's main input, and the module that produces it (checked if that module is not in this job)
MODULE_NEEDS=([2]=base_frequencies.pkl [3]=dirichlet_profiles.pkl [4]=Ikhwan_All_V7_all.npz)
MODULE_FROM=([2]=1 [3]=2 [4]=1)
for m in ${MODULES}; do
    [[ -n "${MODULE_NAMES[$m]:-}" ]] || { echo "ERROR: MODULES must be numbers 1-4, got '${MODULES}'." >&2; exit 1; }
done
RUNS_MODULE_1=0; [[ " ${MODULES} " == *" 1 "* ]] && RUNS_MODULE_1=1
SETTINGS="SPLIT=${SPLIT} DUPLICATES=$([[ "${SPLIT}" == "book" ]] && echo "${DUPLICATES}" || echo n/a)"
if ! [[ "${CHUNK_WORDS}" =~ ^[0-9]+$ ]] || (( CHUNK_WORDS < 300 || CHUNK_WORDS % 300 != 0 )); then
    echo "ERROR: CHUNK_WORDS must be a multiple of 300 (300, 600, 900, ...), got '${CHUNK_WORDS}'." >&2
    exit 1
fi
# Chunk length is part of the settings only when it is not the default (keeps 300-word runs continuable)
[[ "${CHUNK_WORDS}" != "300" ]] && SETTINGS="${SETTINGS} CHUNK_WORDS=${CHUNK_WORDS}"
# Module 4 maps Ikhwan chunks to treatises by 300-word chunk id; it is not defined for longer chunks
if [[ "${CHUNK_WORDS}" != "300" && " ${MODULES} " == *" 4 "* ]]; then
    echo "ERROR: Module 4 needs 300-word chunks (treatise map); CHUNK_WORDS is ${CHUNK_WORDS}." >&2
    exit 1
fi

PROJECT_ROOT="${SLURM_SUBMIT_DIR}"
if [[ ! -f "${PROJECT_ROOT}/stylometry/config.py" ]]; then
    echo "ERROR: submit from the project root (sbatch slurm/run_pipeline.sbatch)." >&2
    exit 1
fi
cd "${PROJECT_ROOT}/stylometry"
OUT_DIR="${PROJECT_ROOT}/stylometry/pipeline_output/${CHUNK_SET}/${RUN_NAME}"

# Thread counts: stay within the CPUs SLURM gave us
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export NUMBA_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
# umap/numba writes a compiled-function cache; give it a writable per-job folder
export NUMBA_CACHE_DIR="${TMPDIR:-/tmp}/numba_${SLURM_JOB_ID}"
mkdir -p "${NUMBA_CACHE_DIR}"
export PYTHONUNBUFFERED=1

if [[ "${RUNS_MODULE_1}" == "1" ]]; then
    # New run: don't overwrite an earlier run with the same name (protects the step-2 baseline)
    if [[ -d "${OUT_DIR}" && -n "$(ls -A "${OUT_DIR}")" && "${OVERWRITE}" != "1" ]]; then
        echo "ERROR: ${OUT_DIR} already has outputs. Use another RUN_NAME, or OVERWRITE=1." >&2
        exit 1
    fi
else
    # Continuing a run: it must exist and have been made with the same settings
    if [[ ! -f "${OUT_DIR}/run_info.txt" ]]; then
        echo "ERROR: no run to continue at ${OUT_DIR} (run Module 1 first, same RUN_NAME)." >&2
        exit 1
    fi
    RUN_SETTINGS="$(grep -m1 '^settings: ' "${OUT_DIR}/run_info.txt" | cut -d' ' -f2-)"
    if [[ "${RUN_SETTINGS}" != "${SETTINGS}" ]]; then
        echo "ERROR: run was made with '${RUN_SETTINGS}', this job has '${SETTINGS}'." >&2
        exit 1
    fi
fi
# Inputs from modules not run in this job must already be there
for m in ${MODULES}; do
    if [[ -n "${MODULE_NEEDS[$m]:-}" && " ${MODULES} " != *" ${MODULE_FROM[$m]} "* && ! -f "${OUT_DIR}/${MODULE_NEEDS[$m]}" ]]; then
        echo "ERROR: Module ${m} needs ${MODULE_NEEDS[$m]} from Module ${MODULE_FROM[$m]}, not found in ${OUT_DIR}." >&2
        exit 1
    fi
done

# Task 0 submits the cross-chunk-set comparison, to run after both tasks succeed.
# It uses this job's own partition and account (a nested sbatch does not inherit them), and a
# failure here only prints a warning: some clusters forbid submitting from compute nodes, and the
# comparison can always be run by hand afterwards (command printed below).
if [[ "${SLURM_ARRAY_TASK_ID}" == "0" ]]; then
    COMPARE_CMD="cd '${PROJECT_ROOT}/stylometry' && python check_run.py --chunk-set original --run-name '${RUN_NAME}' --compare 'ibnsina_fakhrdin/${RUN_NAME}'"
    COMPARE_ARGS=(--dependency=afterok:"${SLURM_ARRAY_JOB_ID}" --kill-on-invalid-dep=yes
                  --job-name=stylome-compare --time=00:30:00 --mem=8G --cpus-per-task=1
                  --output="${PROJECT_ROOT}/slurm/logs/%x_%j.out"
                  --export=ALL,RUN_NAME="${RUN_NAME}",CHUNK_WORDS="${CHUNK_WORDS}")
    [[ -n "${SLURM_JOB_PARTITION:-}" ]] && COMPARE_ARGS+=(--partition="${SLURM_JOB_PARTITION}")
    [[ -n "${SLURM_JOB_ACCOUNT:-}" ]] && COMPARE_ARGS+=(--account="${SLURM_JOB_ACCOUNT}")
    if ! sbatch "${COMPARE_ARGS[@]}" --wrap="${COMPARE_CMD}"; then
        echo "WARNING: could not submit the cross-chunk-set comparison job. Once both tasks have" >&2
        echo "  finished, run it by hand (with the same Python environment):" >&2
        echo "  ${COMPARE_CMD}" >&2
    fi
fi

echo "=============================================================="
echo "Chunk set : ${CHUNK_SET}"
echo "Run name  : ${RUN_NAME}"
echo "Split     : ${SPLIT}$([[ "${SPLIT}" == "book" ]] && echo ", duplicates ${DUPLICATES}")"
echo "Chunks    : ${CHUNK_WORDS} words"
echo "Modules   : ${MODULES}$([[ "${RUNS_MODULE_1}" == "0" ]] && echo "  (continuing an existing run)")"
echo "Outputs   : ${OUT_DIR}"
echo "Job       : ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID} on $(hostname), ${SLURM_CPUS_PER_TASK} CPUs"
echo "Python    : $(command -v python) ($(python --version 2>&1))"
echo "Started   : $(date)"
echo "=============================================================="

# Module 1 reads data/chunks.parquet (data/chunks_w<N>.parquet for CHUNK_WORDS != 300): build it
# from data/texts/ if missing or out of date (~10 s). Both array tasks may do this at the same time;
# make_chunks.py writes atomically, so that is safe.
# (if/else, not "$([[ ... ]] && echo ...)": under set -e a false test there would end the job silently)
if [[ "${CHUNK_WORDS}" == "300" ]]; then
    BOOK_SPLIT_FILE="${PROJECT_ROOT}/stylometry/splits/book_split.csv"
else
    BOOK_SPLIT_FILE="${PROJECT_ROOT}/stylometry/splits/book_split_w${CHUNK_WORDS}.csv"
fi
if [[ "${RUNS_MODULE_1}" == "1" ]]; then
    python make_chunks.py --if-needed
    if [[ "${SPLIT}" == "book" && ! -f "${BOOK_SPLIT_FILE}" ]]; then
        echo "ERROR: ${BOOK_SPLIT_FILE} not found (CHUNK_WORDS=${CHUNK_WORDS} python make_merged_split.py)." >&2
        exit 1
    fi
fi

# Record what produced these outputs (step 8d): new file for a new run, appended for a continuation
mkdir -p "${OUT_DIR}"
if [[ "${RUNS_MODULE_1}" == "1" ]]; then : > "${OUT_DIR}/run_info.txt"; else echo >> "${OUT_DIR}/run_info.txt"; fi
{
    [[ "${RUNS_MODULE_1}" == "0" ]] && echo "--- continuation ---"
    echo "modules: ${MODULES}"
    echo "chunk_set: ${CHUNK_SET}"
    echo "run_name: ${RUN_NAME}"
    echo "settings: ${SETTINGS}"
    if [[ "${SPLIT}" == "book" ]]; then
        echo "split: book-level Train/Cal/Test 70/10/20 (splits/$(basename "${BOOK_SPLIT_FILE}"), md5 $(md5sum "${BOOK_SPLIT_FILE}" | cut -d' ' -f1)); pooling coefficients (view weights and T) fitted on Cal, metrics on Test; duplicate books in Train: ${DUPLICATES}"
    else
        echo "split: chunk-level 80/20, seed 42 (pre-fix)"
    fi
    echo "chunk_words: ${CHUNK_WORDS}"
    echo "texts_fingerprint: $(python -c 'from make_chunks import texts_fingerprint; print(texts_fingerprint())')"
    echo "git_commit: $(git -C "${PROJECT_ROOT}" rev-parse HEAD 2>/dev/null || echo unknown)"
    if git_status="$(git -C "${PROJECT_ROOT}" status --porcelain --untracked-files=no 2>/dev/null)"; then
        echo "git_uncommitted_changes: $([[ -n "${git_status}" ]] && echo yes || echo no)"
    else
        echo "git_uncommitted_changes: unknown"
    fi
    echo "slurm_job: ${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    echo "host: $(hostname)"
    echo "started: $(date -Iseconds)"
    python -c "import numpy, scipy, sklearn, umap, pyarrow; print(f'versions: numpy {numpy.__version__}, scipy {scipy.__version__}, sklearn {sklearn.__version__}, umap {umap.__version__}, pyarrow {pyarrow.__version__}')"
} >> "${OUT_DIR}/run_info.txt"

for m in ${MODULES}; do
    module="${MODULE_NAMES[$m]}"
    echo
    echo ">>> ${module}.py  ($(date))"
    SECONDS=0
    python "${module}.py"
    echo "<<< ${module}.py finished in $((SECONDS / 60)) min"
done

echo
echo ">>> check_run.py  ($(date))"
python check_run.py

echo "finished: $(date -Iseconds)" >> "${OUT_DIR}/run_info.txt"
echo "Done: $(date)"

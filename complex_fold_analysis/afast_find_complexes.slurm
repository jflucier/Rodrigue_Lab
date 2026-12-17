#!/bin/bash
#SBATCH --job-name=afast_complexes
#SBATCH --account=def-moffettp
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=48
#SBATCH --mem=750G
#SBATCH --output=logs/complexes_%j.out

# --- Default Parameters ---
INPUT_DIR="outputs/completed"
OUT_PREFIX="complexes"
FOLDSHEETS=()
EXTRA=()

# --- Parse Arguments Passed via sbatch ---
# Usage: sbatch afast_find_complexes.slurm [-i input_dir] [-o out_prefix] [-s sheet.tsv]... [-m] [-a] [-r] [-R NAME:START-END]
#   -s may be repeated, once per fold sheet
#   -m  --merge_identical   pool sheet entries that share an identical sequence
#   -a  --all_samples       also score every seed-*_sample-* model (much slower)
#   -r  --dump_iface        also write <prefix>_interface_residues.tsv
#   -R  --region            score one protein region too, e.g. -R bait:151-210
while getopts "i:o:s:marR:" opt; do
  case ${opt} in
    i ) INPUT_DIR=$OPTARG ;;
    o ) OUT_PREFIX=$OPTARG ;;
    s ) FOLDSHEETS+=( "$OPTARG" ) ;;
    m ) EXTRA+=( --merge_identical ) ;;
    a ) EXTRA+=( --all_samples ) ;;
    r ) EXTRA+=( --dump_iface ) ;;
    R ) EXTRA+=( --region "$OPTARG" ) ;;
    \? ) echo "Usage: sbatch afast_find_complexes.slurm [-i input_dir] [-o out_prefix] [-s sheet.tsv]... [-m] [-a] [-r] [-R NAME:START-END]" && exit 1 ;;
  esac
done

if [ ! -d "$INPUT_DIR" ]; then
    echo "ERROR: Input directory does not exist: $INPUT_DIR" >&2
    exit 1
fi

for s in "${FOLDSHEETS[@]}"; do
    if [ ! -f "$s" ]; then
        echo "ERROR: Fold sheet not found: $s" >&2
        exit 1
    fi
done

# 1. Create a logs directory if it doesn't exist
mkdir -p logs

# 2. Load required cluster modules
module load scipy-stack

# 3. Activate your existing virtual environment
ROD_CODE=/net/nfs-bio/jbod2/def-moffettp/programs/Rodrigue_Lab
source ${ROD_CODE}/.venv/bin/activate

# 4. Keep the numeric libraries single-threaded: the parallelism is one process
#    per fold folder, and BLAS threads on top of that would oversubscribe the node.
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# 5. Build the fold-sheet argument (omitted entirely when no sheet was given,
#    in which case chain names are derived from the folder names)
SHEET_ARGS=()
[ ${#FOLDSHEETS[@]} -gt 0 ] && SHEET_ARGS=( --foldsheet "${FOLDSHEETS[@]}" )

echo "Input dir     : $INPUT_DIR"
echo "Output prefix : $OUT_PREFIX"
echo "Fold sheets   : ${FOLDSHEETS[*]:-<none, names from folder names>}"
echo "Workers       : $SLURM_CPUS_PER_TASK"
echo "Extra args    : ${EXTRA[*]:-<none>}"
echo

python ${ROD_CODE}/complex_fold_analysis/afast_find_complexes.py \
    --input_dir "$INPUT_DIR" \
    "${SHEET_ARGS[@]}" \
    --out_prefix "$OUT_PREFIX" \
    "${EXTRA[@]}" \
    --workers $SLURM_CPUS_PER_TASK

echo "Slurm Job $SLURM_JOB_ID complete."

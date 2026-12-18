#!/bin/bash
#SBATCH --job-name=esmfold_screen
#SBATCH --account=def-moffettp
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
#SBATCH --output=logs/screen_%j.out

# --- Default Fallback Parameters ---
INPUT_DIR=""
OUTPUT_FILE=""
DISTANCE=4.5          # CA-CA contact cutoff in Angstrom (4.5 = tight, 8.0 = conventional CA-CA)
MIN_DENSITY=10.0      # minimum interface density (%) to keep a hit
SORT_COL=""           # bait_gain | interface_plddt | density | pairs (empty = script default)
MIN_IFACE_PLDDT=""    # minimum interface pLDDT to keep a hit (empty = script default)
REGIONS=()            # bait regions to decompose the interface over, e.g. -R core=151-210

# --- Parse Arguments Passed via sbatch ---
# Usage: sbatch esmfold_find_complexes.slurm -i <input_dir> -o <output_file> [-d 8.0] [-p 0] [-s bait_gain] [-l 0]
while getopts "i:o:d:p:s:l:R:" opt; do
  case ${opt} in
    i ) INPUT_DIR=$OPTARG ;;
    o ) OUTPUT_FILE=$OPTARG ;;
    d ) DISTANCE=$OPTARG ;;
    p ) MIN_DENSITY=$OPTARG ;;
    s ) SORT_COL=$OPTARG ;;
    l ) MIN_IFACE_PLDDT=$OPTARG ;;
    R ) REGIONS+=( --region "$OPTARG" ) ;;
    \? ) echo "Usage: sbatch esmfold_find_complexes.slurm -i <input_dir> -o <output_file> [-d distance] [-p min_density] [-s sort_col] [-l min_interface_plddt] [-R LABEL=START-END]" && exit 1 ;;
  esac
done

if [ -z "$INPUT_DIR" ]; then
    echo "ERROR: Input directory (-i) is required but was not provided." >&2
    echo "Usage: sbatch esmfold_find_complexes.slurm -i <input_dir> -o <output_file> [-d distance] [-p min_density] [-s sort_col] [-l min_interface_plddt] [-R LABEL=START-END]" >&2
    exit 1
fi

if [ -z "$OUTPUT_FILE" ]; then
    echo "ERROR: Output file path (-o) is required but was not provided." >&2
    echo "Usage: sbatch esmfold_find_complexes.slurm -i <input_dir> -o <output_file> [-d distance] [-p min_density] [-s sort_col] [-l min_interface_plddt] [-R LABEL=START-END]" >&2
    exit 1
fi

if [ ! -d "$INPUT_DIR" ]; then
    echo "ERROR: Provided input directory does not exist: $INPUT_DIR" >&2
    exit 1
fi

# 1. Create a logs directory if it doesn't exist
mkdir -p logs

# 2. Load required cluster modules
module load scipy-stack                 # Pre-loaded scientific stack (highly optimized numpy/scipy)

# 3. Activate your existing virtual environment
ROD_CODE=/net/nfs-bio/jbod2/def-moffettp/programs/Rodrigue_Lab
source ${ROD_CODE}/.venv/bin/activate

# 4. Build the optional arguments
EXTRA_ARGS=()
[ -n "$SORT_COL" ]         && EXTRA_ARGS+=( --sort "$SORT_COL" )
[ -n "$MIN_IFACE_PLDDT" ]  && EXTRA_ARGS+=( --min_interface_plddt "$MIN_IFACE_PLDDT" )
EXTRA_ARGS+=( "${REGIONS[@]}" )

echo "Input dir        : $INPUT_DIR"
echo "Output file      : $OUTPUT_FILE"
echo "Distance cutoff  : $DISTANCE A"
echo "Min density      : $MIN_DENSITY %"
[ -n "$SORT_COL" ]        && echo "Sort column      : $SORT_COL"
[ -n "$MIN_IFACE_PLDDT" ] && echo "Min iface pLDDT  : $MIN_IFACE_PLDDT"
[ ${#REGIONS[@]} -gt 0 ]  && echo "Regions          : ${REGIONS[*]}"

# 5. Execute the parallelized screening script
# We pass $SLURM_CPUS_PER_TASK directly to tell the script how many parallel workers to open
python ${ROD_CODE}/complex_fold_analysis/esmfold_find_complexes.py \
    --input_dir "$INPUT_DIR" \
    --output "$OUTPUT_FILE" \
    --distance "$DISTANCE" \
    --min_density "$MIN_DENSITY" \
    "${EXTRA_ARGS[@]}" \
    --workers $SLURM_CPUS_PER_TASK

echo "Slurm Job $SLURM_JOB_ID complete."

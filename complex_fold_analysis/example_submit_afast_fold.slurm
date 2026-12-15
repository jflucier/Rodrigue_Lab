#!/bin/bash
#SBATCH --job-name=afast_infer
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=h100:1
#SBATCH --mem=124G
#SBATCH --time=1:00:00
#SBATCH --output=logs/infer_%j.log
#SBATCH -A def-moffettp

echo "=== STAGE 2 START: JAX Inference Model Runs ==="
date

#HOST_DB_DIR="/scratch/jflucier/programs/alphafast/dbs"
#HOST_MODEL_DIR="/scratch/jflucier/programs/alphafast/weigths"
#HOST_MODEL_DIR="/home/jflucier/links/scratch/programs/alphafold3/weights"
#HOST_INPUT_DIR="/lustre10/scratch/jflucier/20261201_f2_partner_folds/inputs"
#HOST_OUTPUT_DIR="/lustre10/scratch/jflucier/20261201_f2_partner_folds/outputs"

#HOST_CACHE_DIR="$SLURM_TMPDIR/.cache/jax_alphafast"
#TEMP_DIR="${SLURM_TMPDIR}/alphafast_scratch"
#CONTAINER="/scratch/jflucier/programs/alphafast/alphafast.sif"
HOST_DB_DIR=$(readlink -f "/scratch/jflucier/programs/alphafast/dbs")
HOST_MODEL_DIR=$(readlink -f "/scratch/jflucier/programs/alphafold3/weights")
HOST_OUTPUT_DIR=$(readlink -f "/lustre10/scratch/jflucier/20261201_f2_partner_folds/outputs")
PROJECT_DIR=$(readlink -f "/lustre10/scratch/jflucier/20261201_f2_partner_folds")

HOST_CACHE_DIR="$SLURM_TMPDIR/.cache/jax_alphafast"
TEMP_DIR="${SLURM_TMPDIR}/alphafast_scratch"
CONTAINER=$(readlink -f "/scratch/jflucier/programs/alphafast/alphafast.sif")


mkdir -p "$HOST_CACHE_DIR"
mkdir -p "$TEMP_DIR"

COMPLETED_DIR="$HOST_OUTPUT_DIR/completed"
BAK_DIR="$HOST_OUTPUT_DIR/bak"
mkdir -p "$COMPLETED_DIR" "$BAK_DIR"

echo "Scanning subfolders to isolate completed folds..."

# Loop through every directory inside your output path
for folder_path in "$HOST_OUTPUT_DIR"/*/; do
    # Strip trailing slash to get the clean directory name
    folder_name=$(basename "$folder_path")
    
    # Skip our target completed directory itself
    if [ "$folder_name" = "completed" ]; then
        continue
    fi

    # A fold counts as finished only when BOTH final AlphaFold 3 outputs are present.
    # Testing for any *.cif also matched partial output, so a run killed mid-write was
    # filed as completed and never folded again.
    if ls "$folder_path"*_model.cif >/dev/null 2>&1 \
       && ls "$folder_path"*_summary_confidences.json >/dev/null 2>&1; then
      if [ -d "$COMPLETED_DIR/$folder_name" ]; then
        echo "Warning: $folder_name already exists in completed/ folder. Skipping to prevent overwrite."
        continue
      fi
      mv "$folder_path" "$COMPLETED_DIR/"
    fi
done

# Count how many uncompleted task directories are left at the top level
TOTAL_ACTIVE=$(find "$HOST_OUTPUT_DIR" -maxdepth 1 -type d ! -name "completed" ! -path "$HOST_OUTPUT_DIR" | wc -l)
echo "Completed folders isolated. Active jobs left to run: $TOTAL_ACTIVE"
# =====================================================================

if [ "$TOTAL_ACTIVE" -eq 0 ]; then
    echo "All structures have already been processed successfully! Exiting cleanly."
    exit 0
fi

export XLA_FLAGS="--xla_gpu_enable_triton_gemm=false"
export XLA_CLIENT_MEM_FRACTION=0.95

singularity exec --nv \
    -B /lustre10/scratch/jflucier/20261201_f2_partner_folds \
    -B "${SLURM_TMPDIR}" \
    -B "${HOST_MODEL_DIR}" \
    -B "${HOST_DB_DIR}" \
    "${CONTAINER}" \
    /alphafold3_venv/bin/python3 /app/alphafold/run_alphafold.py \
    --input_dir="$HOST_OUTPUT_DIR" \
    --output_dir="$HOST_OUTPUT_DIR" \
    --model_dir="$HOST_MODEL_DIR" \
    --db_dir="$HOST_DB_DIR" \
    --norun_data_pipeline \
    --force_output_dir \
    --jax_compilation_cache_dir="$HOST_CACHE_DIR"

echo "=== STAGE 2 COMPLETE ==="
date

echo "=== STAGE 3 Move to completed folder ==="
date

echo "Scanning subfolders to isolate completed folds..."
# Loop through every directory inside your output path
for folder_path in "$HOST_OUTPUT_DIR"/*/; do
    # Strip trailing slash to get the clean directory name
    folder_name=$(basename "$folder_path")

    # Skip our target completed directory itself
    if [ "$folder_name" = "completed" ]; then
        continue
    fi

    # A fold counts as finished only when BOTH final AlphaFold 3 outputs are present.
    # Testing for any *.cif also matched partial output, so a run killed mid-write was
    # filed as completed and never folded again.
    if ls "$folder_path"*_model.cif >/dev/null 2>&1 \
       && ls "$folder_path"*_summary_confidences.json >/dev/null 2>&1; then
      if [ -d "$COMPLETED_DIR/$folder_name" ]; then
        echo "Warning: $folder_name already exists in completed/ folder. Skipping to prevent overwrite."
        mv "$folder_path" "$BAK_DIR/"
        continue
      fi
      mv "$folder_path" "$COMPLETED_DIR/"
    fi
done

echo "=== STAGE 3 completed ==="
date

#!/bin/bash
#SBATCH --job-name=afast_msa
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8            # Allocate high thread count for concurrent MSA alignments
#SBATCH --gpus=h100:1
#SBATCH --mem=124G                    # High memory requirement for large sequence lookups
#SBATCH --time=2:00:00               # Estimated budget for processing text databases
#SBATCH --output=logs/msa_%j.log
#SBATCH -A def-moffettp

echo "=== JOB INITIALIZATION START ==="
date

ml apptainer/1.3.5
ml cuda/12.2

# Fully qualified absolute path configurations
HOST_DB_DIR="/scratch/jflucier/programs/alphafast/dbs"
HOST_INPUT_DIR="/lustre10/scratch/jflucier/20261201_f2_partner_folds/inputs"
HOST_OUTPUT_DIR="/lustre10/scratch/jflucier/20261201_f2_partner_folds/outputs"
TEMP_DIR="${SLURM_TMPDIR}/alphafast_scratch"   # Fast local NVMe scratch on node
CONTAINER="/scratch/jflucier/programs/alphafast/alphafast.sif"

mkdir -p "${HOST_OUTPUT_DIR}" "${TEMP_DIR}" logs

echo "=== STAGE 1 START: MSA Data Pipeline Execution ==="
date

apptainer exec --nv \
    -B "${HOST_DB_DIR}:/data" \
    -B /lustre10/scratch/jflucier/20261201_f2_partner_folds \
    -B "${SLURM_TMPDIR}" \
    "${CONTAINER}" \
    /alphafold3_venv/bin/python /app/alphafold/run_data_pipeline.py \
    --input_dir="${HOST_INPUT_DIR}" \
    --output_dir="${HOST_OUTPUT_DIR}" \
    --db_dir=/data \
    --mmseqs_db_dir=/data/mmseqs \
    --use_mmseqs_gpu \
    --temp_dir="${TEMP_DIR}"

echo "=== STAGE 1 COMPLETE ==="
date

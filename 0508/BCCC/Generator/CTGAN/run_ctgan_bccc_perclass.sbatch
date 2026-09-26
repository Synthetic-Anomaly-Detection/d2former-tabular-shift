#!/bin/bash
#SBATCH -A PROJECT-ACCOUNT
#SBATCH --partition=cluster
#SBATCH --job-name=ctgan_pc
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=256G
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=anonymous@example.com

# Per-class CTGAN: train one CTGAN per class on ALL rows of that class.
# Fixes the class-conditional collapse seen in joint training.
# Attack: 228K rows, Benign: 413K rows, Suspicious: 59K rows.
# --mem=256G: BayesianGMM expands 322 features x 10 modes = ~3200 internal columns;
#   with 30K rows peak RAM is ~100-150 GB. Default (64 GB) was insufficient → OOM kills.

set -euo pipefail
module purge || true
export PATH="${HOME}/.conda/envs/pytorch_env/bin:$PATH"
export LD_LIBRARY_PATH="${HOME}/.conda/envs/pytorch_env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"
# Limit joblib parallelism to avoid OOM during CTGAN BayesianGMM transform
export LOKY_MAX_CPU_COUNT=1

cd "${PROJECT_ROOT}/0508/BCCC/Generator/CTGAN"
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log

mkdir -p output_ctgan_perclass

python ${PROJECT_ROOT}/0508/_shared_generator_src/ctgan_perclass.py \
  --data ${PROJECT_ROOT}/0508/BCCC/data/BCCC_merged.csv \
  --multiply_factor 1.0 \
  --output output_ctgan_perclass/synthetic_bccc_ctgan_perclass.csv \
  --epochs 150 \
  --batch_size 500 \
  --max_rows_per_class 30000 \
  --no_sdv \
  --quantile_match

echo "Done: CTGAN per-class"

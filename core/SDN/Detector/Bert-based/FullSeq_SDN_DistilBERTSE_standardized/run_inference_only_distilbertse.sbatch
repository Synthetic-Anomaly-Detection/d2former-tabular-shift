#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=sdn_distilbertse_infer
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=02:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1

# Inference-only job: training already completed in job_16696603.
# Override SLURM_JOB_ID so config.py resolves MODEL_SAVE_DIR to the existing checkpoint.
export SLURM_JOB_ID=16696603

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${TMPDIR:-/tmp}/mpl_$$"
export SDN_DATA_PATH="/path/to/repo/core/SDN/data/dataset_sdn.csv"
unset SDN_SYNTHETIC_CSV
unset SDN_ALIGN_SYNTHETIC_REFERENCE
mkdir -p "$MPLCONFIGDIR"

WORKDIR="/path/to/repo/core/SDN/Detector/Bert-based/FullSeq_SDN_DistilBERTSE"
cd "$WORKDIR"
LOGDIR="$WORKDIR/logs/job_${SLURM_ARRAY_JOB_ID:-inference_distilbertse}_$(date +%s)"
mkdir -p "$LOGDIR"
exec 1>"$LOGDIR/stdout.log" 2>"$LOGDIR/stderr.log"

echo "=== SDN DistilBERT-SE Inference-Only ==="
echo "Using checkpoint from models/job_16696603/"
echo "Started: $(date)"

python src/inference.py

echo "Finished: $(date)"

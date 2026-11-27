#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=cic_tinybertse_retrain
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1

set -euo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_PRELOAD="/path/to/env/lib/libstdc++.so.6"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"

cd "/path/to/repo/0508/CICDDoS2019/Detector/Bert-based/CIC_TinyBERTSE"
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log

echo "=== GPU Information ==="
nvidia-smi
echo ""
echo "=== Starting CIC TinyBERTSE Retrain ==="
echo "Fixes: DATA_PATH corrected, EPOCHS=20, BATCH=64, PATIENCE=5"
echo ""

python src/main.py

echo ""
echo "=== Training Complete ==="

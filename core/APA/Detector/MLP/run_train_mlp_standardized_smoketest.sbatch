#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=smoketest_mlp_std
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"

cd /path/to/repo/core/APA/Detector/MLP
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log

# SMOKE TEST: small --epochs, pipeline-mechanics check only.
python -u /path/to/repo/core/_shared_detector_src/train_mlp_standardized.py \
  --dataset APA \
  --output /path/to/repo/core/APA/Detector/MLP/output_mlp_standardized \
  --epochs 15 --patience 30

echo "Done: MLP standardized-protocol smoke test (APA)"

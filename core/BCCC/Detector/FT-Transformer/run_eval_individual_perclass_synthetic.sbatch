#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=ind_pc_syn
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=04:00:00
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

cd "/path/to/repo/core/BCCC/Detector/FT-Transformer"
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log

python eval_individual_models_perclass_synthetic.py

echo "Done: individual model eval on per-class synthetic BCCC"

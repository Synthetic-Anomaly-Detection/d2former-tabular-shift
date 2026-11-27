#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=sdn_distilbertse_retrain
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=12:00:00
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
export SDN_DATA_PATH="/path/to/repo/0508/SDN/data/dataset_sdn.csv"
unset SDN_SYNTHETIC_CSV
unset SDN_ALIGN_SYNTHETIC_REFERENCE
mkdir -p "$MPLCONFIGDIR"

cd "/path/to/repo/0508/SDN/Detector/Bert-based/FullSeq_SDN_DistilBERTSE"
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log

python src/train_val.py
python src/inference.py

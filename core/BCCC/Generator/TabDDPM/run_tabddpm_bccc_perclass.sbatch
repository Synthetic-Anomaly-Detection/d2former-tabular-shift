#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=ddpm_pc
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1

# Per-class TabDDPM: train one unconditional DDPM per class.
# Each model sees only one class → no conditioning collapse, no imbalance.

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"

cd "/path/to/repo/core/BCCC/Generator/TabDDPM"
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log

mkdir -p output_tabddpm_perclass

python /path/to/repo/core/_shared_generator_src/tabddpm_perclass.py \
  --data /path/to/repo/core/BCCC/data/BCCC_merged.csv \
  --output output_tabddpm_perclass/synthetic_bccc_tabddpm_perclass.csv \
  --multiply_factor 1.0 \
  --epochs 300 \
  --batch_size 512 \
  --timesteps 1000 \
  --quantile_match

echo "Done: TabDDPM per-class"

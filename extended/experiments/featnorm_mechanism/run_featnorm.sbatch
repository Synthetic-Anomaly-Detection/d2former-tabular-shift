#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=featnorm_mech
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=400G
# CPU-only analysis (no GPU -> runs on the CPU; low-GPU-utilisation jobs get cancelled on GPU nodes)
set -uo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
H=/path/to/repo/extended/experiments/featnorm_mechanism
mkdir -p $H/results; exec 1>$H/results/run.out 2>$H/results/run.err
python -u $H/featnorm_mechanism.py
echo done

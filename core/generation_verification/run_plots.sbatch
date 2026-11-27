#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=fidelity_plots
#SBATCH --output=/path/to/repo/logs/fidelity_plots_%j.out
#SBATCH --error=/path/to/repo/logs/fidelity_plots_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00

module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"

cd /path/to/repo/core/generation_verification
python plot_fidelity.py

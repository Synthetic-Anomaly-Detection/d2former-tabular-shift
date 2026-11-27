#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=plot_fidelity
#SBATCH --output=/path/to/repo/logs/plot_fidelity_%j.out
#SBATCH --error=/path/to/repo/logs/plot_fidelity_%j.err
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0

export PATH="/path/to/env/bin:$PATH"
cd /path/to/repo/core/generation_verification
python plot_fidelity.py

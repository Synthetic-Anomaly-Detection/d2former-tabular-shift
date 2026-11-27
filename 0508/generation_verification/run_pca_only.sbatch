#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=pca_only
#SBATCH --output=/path/to/repo/logs/pca_only_%j.out
#SBATCH --error=/path/to/repo/logs/pca_only_%j.err
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

export PATH="/path/to/env/bin:$PATH"
cd /path/to/repo/0508/generation_verification
python regen_pca_only.py

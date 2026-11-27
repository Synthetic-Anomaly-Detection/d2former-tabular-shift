#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=cic_pca_repro
#SBATCH --output=/path/to/repo/logs/cic_pca_repro_%j.out
#SBATCH --error=/path/to/repo/logs/cic_pca_repro_%j.err
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

export PATH="/path/to/env/bin:$PATH"
cd /path/to/repo/core/generation_verification
python verify_cic_pca_repro.py

#!/bin/bash
#SBATCH -A PROJECT-ACCOUNT
#SBATCH --partition=cluster-cpu
#SBATCH --job-name=pca_only
#SBATCH --output=${PROJECT_ROOT}/logs/pca_only_%j.out
#SBATCH --error=${PROJECT_ROOT}/logs/pca_only_%j.err
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

export PATH="${HOME}/.conda/envs/pytorch_env/bin:$PATH"
cd ${PROJECT_ROOT}/0508/generation_verification
python regen_pca_only.py

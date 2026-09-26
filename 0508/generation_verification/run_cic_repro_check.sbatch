#!/bin/bash
#SBATCH -A PROJECT-ACCOUNT
#SBATCH --partition=cluster-cpu
#SBATCH --job-name=cic_pca_repro
#SBATCH --output=${PROJECT_ROOT}/logs/cic_pca_repro_%j.out
#SBATCH --error=${PROJECT_ROOT}/logs/cic_pca_repro_%j.err
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

export PATH="${HOME}/.conda/envs/pytorch_env/bin:$PATH"
cd ${PROJECT_ROOT}/0508/generation_verification
python verify_cic_pca_repro.py

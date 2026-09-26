#!/bin/bash
#SBATCH -A PROJECT-ACCOUNT
#SBATCH --partition=cluster
#SBATCH --job-name=plot_fidelity
#SBATCH --output=${PROJECT_ROOT}/logs/plot_fidelity_%j.out
#SBATCH --error=${PROJECT_ROOT}/logs/plot_fidelity_%j.err
#SBATCH --time=01:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:0

export PATH="${HOME}/.conda/envs/pytorch_env/bin:$PATH"
cd ${PROJECT_ROOT}/0508/generation_verification
python plot_fidelity.py

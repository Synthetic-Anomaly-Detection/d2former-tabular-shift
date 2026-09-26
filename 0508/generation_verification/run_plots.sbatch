#!/bin/bash
#SBATCH -A PROJECT-ACCOUNT
#SBATCH --partition=cluster
#SBATCH --job-name=fidelity_plots
#SBATCH --output=${PROJECT_ROOT}/logs/fidelity_plots_%j.out
#SBATCH --error=${PROJECT_ROOT}/logs/fidelity_plots_%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=anonymous@example.com

module purge || true
export PATH="${HOME}/.conda/envs/pytorch_env/bin:$PATH"
export LD_LIBRARY_PATH="${HOME}/.conda/envs/pytorch_env/lib:${LD_LIBRARY_PATH:-}"

cd ${PROJECT_ROOT}/0508/generation_verification
python plot_fidelity.py

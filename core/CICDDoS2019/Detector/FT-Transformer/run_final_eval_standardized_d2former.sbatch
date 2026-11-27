#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=eval_d2f_cicd
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"

cd /path/to/repo/core/CICDDoS2019/Detector/FT-Transformer
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log
mkdir -p /path/to/repo/core/CICDDoS2019/Detector/FT-Transformer/final_eval_ft_transformer_standardized

python -u /path/to/repo/core/_shared_detector_src/final_eval_ft_transformer_standardized.py \
  --model_dir /path/to/repo/core/CICDDoS2019/Detector/FT-Transformer/output_ft_transformer_standardized \
  --dataset CICDDoS2019 \
  --synthetic /path/to/repo/core/_shared_split_src/trts_eval_subsets/CICDDoS2019/ctgan.csv /path/to/repo/core/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabddpm.csv /path/to/repo/core/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabdiff.csv /path/to/repo/core/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabsyn.csv /path/to/repo/core/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabbyflow.csv \
  --output /path/to/repo/core/CICDDoS2019/Detector/FT-Transformer/final_eval_ft_transformer_standardized

echo "Done: standardized final eval (d2former, CICDDoS2019)"

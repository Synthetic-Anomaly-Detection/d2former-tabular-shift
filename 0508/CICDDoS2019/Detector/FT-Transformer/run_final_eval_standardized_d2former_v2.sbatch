#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=eval_d2f_cicd_v2
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1

# Frozen-checkpoint eval of the v2 D2Former/CIC run (submitted with
# --dependency=afterok:<train_job> so it can only start once the v2
# checkpoint is fully selected by internal val_BA -- this is the FIRST
# time test/synthetic data is touched for v2). Same 5-generator TRTS set
# as the canonical eval (ctgan included, unchanged inclusion rule) --
# output goes to a separate final_eval_..._v2 dir; the canonical
# final_eval_ft_transformer_standardized/ is not touched.
set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"

cd /path/to/repo/0508/CICDDoS2019/Detector/FT-Transformer
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log
mkdir -p /path/to/repo/0508/CICDDoS2019/Detector/FT-Transformer/final_eval_ft_transformer_standardized_v2

python -u /path/to/repo/0508/_shared_detector_src/final_eval_ft_transformer_standardized.py \
  --model_dir /path/to/repo/0508/CICDDoS2019/Detector/FT-Transformer/output_ft_transformer_standardized_v2 \
  --dataset CICDDoS2019 \
  --synthetic /path/to/repo/0508/_shared_split_src/trts_eval_subsets/CICDDoS2019/ctgan.csv /path/to/repo/0508/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabddpm.csv /path/to/repo/0508/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabdiff.csv /path/to/repo/0508/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabsyn.csv /path/to/repo/0508/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabbyflow.csv \
  --output /path/to/repo/0508/CICDDoS2019/Detector/FT-Transformer/final_eval_ft_transformer_standardized_v2

echo "Done: standardized final eval (d2former v2, CICDDoS2019)"

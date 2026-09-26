#!/bin/bash
#SBATCH -A PROJECT-ACCOUNT
#SBATCH --partition=cluster
#SBATCH --job-name=eval_tabtr_cicd
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=anonymous@example.com

set -euo pipefail
module purge || true
export PATH="${HOME}/.conda/envs/pytorch_env/bin:$PATH"
export LD_LIBRARY_PATH="${HOME}/.conda/envs/pytorch_env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"

cd ${PROJECT_ROOT}/0508/CICDDoS2019/Detector/TabTransformer
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log
mkdir -p ${PROJECT_ROOT}/0508/CICDDoS2019/Detector/TabTransformer/final_eval_tabtransformer_standardized

python -u ${PROJECT_ROOT}/0508/_shared_detector_src/final_eval_tabtransformer_standardized.py \
  --model_dir ${PROJECT_ROOT}/0508/CICDDoS2019/Detector/TabTransformer/output_tabtransformer_standardized \
  --dataset CICDDoS2019 \
  --synthetic ${PROJECT_ROOT}/0508/_shared_split_src/trts_eval_subsets/CICDDoS2019/ctgan.csv ${PROJECT_ROOT}/0508/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabddpm.csv ${PROJECT_ROOT}/0508/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabdiff.csv ${PROJECT_ROOT}/0508/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabsyn.csv ${PROJECT_ROOT}/0508/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabbyflow.csv \
  --output ${PROJECT_ROOT}/0508/CICDDoS2019/Detector/TabTransformer/final_eval_tabtransformer_standardized

echo "Done: standardized final eval (tabtransformer, CICDDoS2019)"

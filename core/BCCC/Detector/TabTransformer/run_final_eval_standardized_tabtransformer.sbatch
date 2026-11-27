#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=eval_tabtr_bccc
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=03:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --gres=gpu:1

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"

cd /path/to/repo/core/BCCC/Detector/TabTransformer
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log
mkdir -p /path/to/repo/core/BCCC/Detector/TabTransformer/final_eval_tabtransformer_standardized

python -u /path/to/repo/core/_shared_detector_src/final_eval_tabtransformer_standardized.py \
  --model_dir /path/to/repo/core/BCCC/Detector/TabTransformer/output_tabtransformer_standardized \
  --dataset BCCC \
  --synthetic /path/to/repo/core/_shared_split_src/trts_eval_subsets/BCCC/ctgan.csv /path/to/repo/core/_shared_split_src/trts_eval_subsets/BCCC/tabddpm.csv /path/to/repo/core/_shared_split_src/trts_eval_subsets/BCCC/tabdiff.csv /path/to/repo/core/_shared_split_src/trts_eval_subsets/BCCC/tabsyn.csv /path/to/repo/core/_shared_split_src/trts_eval_subsets/BCCC/tabbyflow.csv \
  --output /path/to/repo/core/BCCC/Detector/TabTransformer/final_eval_tabtransformer_standardized

echo "Done: standardized final eval (tabtransformer, BCCC)"

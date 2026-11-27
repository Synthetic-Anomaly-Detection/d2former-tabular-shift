#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=bfe_FloatTxt_BCCC_TinyBERTorig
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
export TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"

cd /path/to/repo/0508/BCCC/Detector/Bert-based/FloatTxt_BCCC_TinyBERTorig_standardized
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log
mkdir -p /path/to/repo/0508/BCCC/Detector/Bert-based/FloatTxt_BCCC_TinyBERTorig_standardized/final_eval_bert_standardized

python -u /path/to/repo/0508/_shared_split_src/run_bert_synthetic_eval_standardized.py \
  --dataset BCCC \
  --src_dir /path/to/repo/0508/BCCC/Detector/Bert-based/FloatTxt_BCCC_TinyBERTorig_standardized/src \
  --checkpoint /path/to/repo/0508/BCCC/Detector/Bert-based/FloatTxt_BCCC_TinyBERTorig_standardized/models/job_17450802/best_model_checkpoint.pt \
  --synthetic_csvs /path/to/repo/0508/_shared_split_src/trts_eval_subsets/BCCC/ctgan.csv /path/to/repo/0508/_shared_split_src/trts_eval_subsets/BCCC/tabddpm.csv /path/to/repo/0508/_shared_split_src/trts_eval_subsets/BCCC/tabdiff.csv /path/to/repo/0508/_shared_split_src/trts_eval_subsets/BCCC/tabsyn.csv /path/to/repo/0508/_shared_split_src/trts_eval_subsets/BCCC/tabbyflow.csv \
  --output_dir /path/to/repo/0508/BCCC/Detector/Bert-based/FloatTxt_BCCC_TinyBERTorig_standardized/final_eval_bert_standardized \
  --batch_size 64

echo "Done: standardized BERT final eval (BCCC, FloatTxt_BCCC_TinyBERTorig_standardized)"

#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=bfe_CRCDDoS2022_DistilBE
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=06:00:00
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

cd /path/to/repo/0508/CRCDDoS2022/Detector/Bert-based/CRCDDoS2022_DistilBERTSE_standardized
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log
mkdir -p /path/to/repo/0508/CRCDDoS2022/Detector/Bert-based/CRCDDoS2022_DistilBERTSE_standardized/final_eval_bert_standardized

python -u /path/to/repo/0508/_shared_split_src/run_bert_synthetic_eval_standardized.py \
  --dataset CRCDDoS2022 \
  --src_dir /path/to/repo/0508/CRCDDoS2022/Detector/Bert-based/CRCDDoS2022_DistilBERTSE_standardized/src \
  --checkpoint /path/to/repo/0508/CRCDDoS2022/Detector/Bert-based/CRCDDoS2022_DistilBERTSE_standardized/models/job_17440096/best_model_checkpoint.pt \
  --synthetic_csvs /path/to/repo/0508/_shared_split_src/trts_eval_subsets/CRCDDoS2022/ctgan.csv /path/to/repo/0508/_shared_split_src/trts_eval_subsets/CRCDDoS2022/tabddpm.csv /path/to/repo/0508/_shared_split_src/trts_eval_subsets/CRCDDoS2022/tabdiff.csv /path/to/repo/0508/_shared_split_src/trts_eval_subsets/CRCDDoS2022/tabsyn.csv /path/to/repo/0508/_shared_split_src/trts_eval_subsets/CRCDDoS2022/tabbyflow.csv \
  --output_dir /path/to/repo/0508/CRCDDoS2022/Detector/Bert-based/CRCDDoS2022_DistilBERTSE_standardized/final_eval_bert_standardized \
  --batch_size 64

echo "Done: standardized BERT final eval (CRCDDoS2022, CRCDDoS2022_DistilBERTSE_standardized)"

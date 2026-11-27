#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=cic_distil_regen_eval
#SBATCH --output=/path/to/repo/0508/CICDDoS2019/Detector/Bert-based/CIC_DistilBERTSE/models/regen_eval_pc_%j.out
#SBATCH --error=/path/to/repo/0508/CICDDoS2019/Detector/Bert-based/CIC_DistilBERTSE/models/regen_eval_pc_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --gres=gpu:1

set -e
set -x

SCRIPT_DIR="/path/to/repo/0508/CICDDoS2019/Detector/Bert-based/CIC_DistilBERTSE"
export PATH="/path/to/env/bin:$PATH"
export LD_PRELOAD="/path/to/env/lib/libstdc++.so.6"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

cd "$SCRIPT_DIR"

ROOT=/path/to/repo/0508
GEN=$ROOT/CICDDoS2019/Generator

# ── Step 1: regenerate feature_bins.pkl ──────────────────────────────────────
TOKENIZED_DATA_DIR="$SCRIPT_DIR/tokenized_data"
mkdir -p "$TOKENIZED_DATA_DIR"

python -c "
import sys, os
sys.path.insert(0, '$SCRIPT_DIR/src')
os.chdir('$SCRIPT_DIR')
import config
from preprocess_tokenize import compute_feature_bins
compute_feature_bins(config.DATA_PATH, '$TOKENIZED_DATA_DIR', None)
print('feature_bins.pkl regenerated successfully')
"

echo "Step 1 done: feature_bins.pkl regenerated"

# ── Step 2: run perclass eval ─────────────────────────────────────────────────
BEST_CHECKPOINT=$(find "$SCRIPT_DIR/models" -name "best_model_checkpoint.pt" | sort -V | tail -1)
if [ -z "$BEST_CHECKPOINT" ]; then
  BEST_CHECKPOINT=$(find "$SCRIPT_DIR/models" -path "*/distilbert_ddos_best/pytorch_model.bin" | sort -V | tail -1)
fi
if [ -z "$BEST_CHECKPOINT" ]; then echo "ERROR: No checkpoint found"; exit 1; fi
echo "Checkpoint: $BEST_CHECKPOINT"

mkdir -p "models/job_${SLURM_JOB_ID}/eval_perclass"

python -u ../../run_synthetic_eval.py \
  --src_dir ./src \
  --real_csv $ROOT/CICDDoS2019/data/CICDDoS2019_merged.csv \
  --checkpoint "$BEST_CHECKPOINT" \
  --output_dir "models/job_${SLURM_JOB_ID}/eval_perclass" \
  --batch_size 16 \
  --synthetic_csvs \
    $GEN/TabDDPM/output_perclass/synthetic_cic_tabddpm_perclass.csv \
    $GEN/TabSyn/output_perclass/synthetic_cic_tabsyn_perclass.csv \
    $GEN/TabDiff/output_perclass/synthetic_cic_tabdiff_perclass.csv \
    $GEN/TabbyFlow/output_perclass/synthetic_cic_tabbyflow_perclass.csv

echo "Done: CIC DistilBERT regen+perclass eval (job ${SLURM_JOB_ID})"

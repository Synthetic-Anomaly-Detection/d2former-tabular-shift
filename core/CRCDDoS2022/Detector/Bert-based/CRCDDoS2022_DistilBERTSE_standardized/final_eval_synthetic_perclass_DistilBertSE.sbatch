#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=feval_distil_crc_pc
#SBATCH --output=/path/to/repo/core/CRCDDoS2022/Detector/Bert-based/CRCDDoS2022_DistilBERTSE/models/final_eval_pc_%j.out
#SBATCH --error=/path/to/repo/core/CRCDDoS2022/Detector/Bert-based/CRCDDoS2022_DistilBERTSE/models/final_eval_pc_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1

set -e
set -x

SCRIPT_DIR="/path/to/repo/core/CRCDDoS2022/Detector/Bert-based/CRCDDoS2022_DistilBERTSE"
export PATH="/path/to/env/bin:$PATH"
export LD_PRELOAD="/path/to/env/lib/libstdc++.so.6"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

cd "$SCRIPT_DIR"

ROOT=/path/to/repo/core
GEN=$ROOT/CRCDDoS2022/Generator

# Find best checkpoint: prefer best_model_checkpoint.pt, fall back to last epoch checkpoint
BEST_CHECKPOINT=$(find "$SCRIPT_DIR/models" -name "best_model_checkpoint.pt" | sort -V | tail -1)
if [ -z "$BEST_CHECKPOINT" ]; then
  BEST_CHECKPOINT=$(find "$SCRIPT_DIR/models" -name "epoch_*_checkpoint.pt" | sort -V | tail -1)
fi
if [ -z "$BEST_CHECKPOINT" ]; then echo "ERROR: No checkpoint found"; exit 1; fi
echo "Checkpoint: $BEST_CHECKPOINT"

mkdir -p "models/job_${SLURM_JOB_ID}/eval_perclass"

python -u ../../run_synthetic_eval.py \
  --src_dir ./src \
  --real_csv $ROOT/CRCDDoS2022/data/DAY3.csv \
  --checkpoint "$BEST_CHECKPOINT" \
  --output_dir "models/job_${SLURM_JOB_ID}/eval_perclass" \
  --batch_size 16 \
  --synthetic_csvs \
    $GEN/CTGAN/output_perclass/synthetic_crc_ctgan_perclass.csv \
    $GEN/TabDDPM/output_perclass/synthetic_crc_tabddpm_perclass.csv \
    $GEN/TabSyn/output_perclass/synthetic_crc_tabsyn_perclass.csv \
    $GEN/TabDiff/output_perclass/synthetic_crc_tabdiff_perclass.csv \
    $GEN/TabbyFlow-OT/output_perclass/synthetic_crc_tabbyflow_perclass.csv

echo "Done: CRC DistilBERT perclass synthetic eval"

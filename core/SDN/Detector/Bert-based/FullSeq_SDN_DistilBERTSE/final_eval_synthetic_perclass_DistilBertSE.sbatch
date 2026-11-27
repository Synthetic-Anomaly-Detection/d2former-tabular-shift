#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=feval_distil_sdn_pc
#SBATCH --output=/path/to/repo/core/SDN/Detector/Bert-based/FullSeq_SDN_DistilBERTSE/models/final_eval_pc_%j.out
#SBATCH --error=/path/to/repo/core/SDN/Detector/Bert-based/FullSeq_SDN_DistilBERTSE/models/final_eval_pc_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1

set -e
set -x

SCRIPT_DIR="/path/to/repo/core/SDN/Detector/Bert-based/FullSeq_SDN_DistilBERTSE"
export PATH="/path/to/env/bin:$PATH"
export LD_PRELOAD="/path/to/env/lib/libstdc++.so.6"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export SDN_DATA_PATH="/path/to/repo/core/SDN/data/dataset_sdn.csv"

cd "$SCRIPT_DIR"

ROOT=/path/to/repo/core
GEN=$ROOT/SDN/Generator

# Hardcoded: job_6655063 is the canonical checkpoint (real BA=0.931)
# Newer retrains (job_16696428, job_16696603) have worse real BA (~0.54)
BEST_CHECKPOINT="$SCRIPT_DIR/models/job_6655063/best_model_checkpoint.pt"
if [ ! -f "$BEST_CHECKPOINT" ]; then echo "ERROR: Checkpoint not found: $BEST_CHECKPOINT"; exit 1; fi
echo "Checkpoint: $BEST_CHECKPOINT"

mkdir -p "models/job_${SLURM_JOB_ID}/eval_perclass"

python -u ../../run_synthetic_eval.py \
  --src_dir ./src \
  --real_csv $ROOT/SDN/data/dataset_sdn.csv \
  --checkpoint "$BEST_CHECKPOINT" \
  --output_dir "models/job_${SLURM_JOB_ID}/eval_perclass" \
  --batch_size 16 \
  --synthetic_csvs \
    $GEN/CTGAN/output_perclass/synthetic_sdn_ctgan_perclass.csv \
    $GEN/TabDDPM/output_perclass/synthetic_sdn_tabddpm_perclass.csv \
    $GEN/TabSyn/output_perclass/synthetic_sdn_tabsyn_perclass.csv \
    $GEN/TabDiff/output_perclass/synthetic_sdn_tabdiff_perclass.csv \
    $GEN/TabbyFlow-OT/output_perclass/synthetic_sdn_tabbyflow_perclass.csv

echo "Done: SDN DistilBERT perclass synthetic eval"

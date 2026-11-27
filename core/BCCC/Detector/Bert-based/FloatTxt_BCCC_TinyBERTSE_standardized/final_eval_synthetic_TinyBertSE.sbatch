#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=feval_tiny_syn
#SBATCH --output=models/final_eval_syn_%j.out
#SBATCH --error=models/final_eval_syn_%j.err
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1

set -e
set -x

SCRIPT_DIR="${SLURM_SUBMIT_DIR}"
export PATH="/path/to/env/bin:$PATH"
export LD_PRELOAD="/path/to/env/lib/libstdc++.so.6"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

cd "$SCRIPT_DIR"

ROOT=/path/to/repo/core
GEN=$ROOT/BCCC/Generator

# job_17210403: Aug 2026 retrain on iat_fixed_clean.csv, 12 epochs, train_loss=0.2304
BEST_CHECKPOINT="$SCRIPT_DIR/models/job_17210403/best_model_checkpoint.pt"
if [ ! -f "$BEST_CHECKPOINT" ]; then echo "ERROR: Checkpoint not found: $BEST_CHECKPOINT"; exit 1; fi
echo "Checkpoint: $BEST_CHECKPOINT"

mkdir -p "models/job_${SLURM_JOB_ID}/eval"

python -u ../../run_synthetic_eval.py \
  --src_dir ./src \
  --real_csv $ROOT/BCCC/data/BCCC_merged_iat_fixed_clean.csv \
  --checkpoint "$BEST_CHECKPOINT" \
  --output_dir "models/job_${SLURM_JOB_ID}/eval" \
  --label_map "Attack:0,Benign:1,Suspicious:2" \
  --batch_size 128 \
  --synthetic_csvs \
    $GEN/TabDDPM/output_tabddpm_perclass/synthetic_bccc_tabddpm_perclass.csv \
    $GEN/TabSyn/output_tabsyn_perclass/synthetic_bccc_tabsyn_perclass.csv \
    $GEN/TabDiff/output_tabdiff_perclass/synthetic_bccc_tabdiff_perclass.csv \
    $GEN/CTGAN/output_ctgan_perclass/synthetic_bccc_ctgan_perclass.csv \
    $GEN/TabbyFlow-OT/output_tabbyflow_perclass/synthetic_bccc_tabbyflow_perclass.csv

echo "Done: TinyBERT BCCC synthetic eval"

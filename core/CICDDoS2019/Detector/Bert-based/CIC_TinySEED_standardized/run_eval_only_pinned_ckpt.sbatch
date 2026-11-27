#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=cic_tiny_eval_pinned
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
# --dependency is passed explicitly on the sbatch command line at submit
# time (afterany:17497906_5), not hardcoded here.

# DEADLINE-TRUNCATED CIC TinySEED evaluation.
#
# Training (array task 17497906_5) was stopped after 6 initiated epochs
# (epoch index 0-5) rather than run to its configured EPOCHS=20 --
# CICDDoS2019 is ~8M training rows and was taking ~4-5h/epoch, making the
# full 20-epoch budget incompatible with the deadline. This is NOT a
# converged/complete training run -- it is a deadline-truncated run whose
# checkpoint was selected purely by validation balanced accuracy, exactly
# like every other standardized detector in this table (selection_metric
# = val_balanced_accuracy), just with less training budget than the other
# TinySEED datasets (APA=6, SDN=10, CRC=6, BCCC=12 epochs).
#
# Checkpoint is PINNED explicitly -- no automatic discovery (no
# models/job_${SLURM_JOB_ID}/ or models/latest/ fallback search). If this
# exact file is missing, the job fails loudly rather than silently
# evaluating some other checkpoint.
#
#   models/job_17497910/best_model_checkpoint.pt
#   epoch=5 (0-indexed; i.e. after 6 initiated epochs), val_balanced_accuracy=0.6746783198016468
#   (re-verified loadable + these exact values immediately before this job was submitted)
#
# --dependency=afterany:17497906_5 -- runs once that task reaches ANY
# terminal state (not afterok, since the plan is to cancel it -- CANCELLED
# is a terminal state afterok would never satisfy).
#
# CTGAN is included in the synthetic set below for informational/analysis
# value only. This does NOT establish official CIC x CTGAN eligibility
# for the paper table -- that remains excluded pending a separate, formal
# decision, independent of this run.
set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

BASE=/path/to/repo/core
DIR=$BASE/CICDDoS2019/Detector/Bert-based/CIC_TinySEED_standardized
DRIVER=$BASE/_shared_split_src/run_bert_synthetic_eval_standardized.py
CKPT=$DIR/models/job_17497910/best_model_checkpoint.pt
SUB=$BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019

cd "$DIR"
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log

# Pinned checkpoint -- exact path, no discovery/fallback.
test -f "$CKPT" || { echo "FATAL: pinned checkpoint not found: $CKPT (no fallback search -- refusing to guess)"; exit 1; }
echo "Using PINNED checkpoint (no auto-discovery): $CKPT"

python -u "$DRIVER" --dataset CICDDoS2019 --src_dir "$DIR/src" --checkpoint "$CKPT" \
  --synthetic_csvs "$SUB/ctgan.csv" "$SUB/tabddpm.csv" "$SUB/tabdiff.csv" "$SUB/tabsyn.csv" "$SUB/tabbyflow.csv" \
  --output_dir "$DIR/final_eval_bert_standardized" --batch_size 256

echo "Verifying summary rows ..."
cat "$DIR/final_eval_bert_standardized/final_eval_summary.csv"
echo "Done: CIC TinySEED deadline-truncated eval (pinned checkpoint, epoch 5, val_BA=0.6746783198016468)"

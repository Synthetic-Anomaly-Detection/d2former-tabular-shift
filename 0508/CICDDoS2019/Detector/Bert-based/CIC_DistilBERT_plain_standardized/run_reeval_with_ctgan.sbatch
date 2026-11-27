#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=cic_dbert_reeval
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1

# Re-evaluate the ALREADY-TRAINED CIC plain-DistilBERT checkpoint on the
# full 5-generator TRTS set now that CICDDoS2019 x CTGAN exists (the
# original per-class CTGAN job timed out at 6/8 classes; resume job
# 17501071 completed UDP + UDPLag). Eval-only -- no retraining. The eval
# driver rebuilds final_eval_summary.csv from scratch (REAL_TEST_30 +
# every --synthetic_csvs entry), so passing all 5 gives the complete row
# set including a new ctgan row.
#
# RETRY (attempt 2): job 17503644 TIMEOUT'd at 4h -- never got past
# "Evaluating manifest real test set" (6,109,358 rows; each of the four
# 211,873-row synthetic sets took ~10min in the original run, so the real
# set alone is ~29x that, ~4-5h, at --batch_size 64). Not a bug -- purely
# under-provisioned wall time for an eval-only job (the original job that
# succeeded was part of a 72h train+eval budget). Fix: --batch_size 256
# (eval-only, no optimizer state, safe on a 40GB GPU for this ~66M-param
# model) + --time=08:00:00. save_summary_csv only writes at the very end
# of the driver, so the timeout left the OLD (pre-ctgan) summary file
# completely untouched -- verified, no corruption from attempt 1.
set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

BASE=/path/to/repo/0508
DIR=$BASE/CICDDoS2019/Detector/Bert-based/CIC_DistilBERT_plain_standardized
DRIVER=$BASE/_shared_split_src/run_bert_synthetic_eval_standardized.py
CKPT=$DIR/models/job_17490653/best_model_checkpoint.pt
SUB=$BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019

cd "$DIR"
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log

test -f "$CKPT" || { echo "FATAL: checkpoint missing: $CKPT"; exit 1; }
test -s "$SUB/ctgan.csv" || { echo "FATAL: ctgan subset missing"; exit 1; }

python -u "$DRIVER" --dataset CICDDoS2019 --src_dir "$DIR/src" --checkpoint "$CKPT" \
  --synthetic_csvs "$SUB/ctgan.csv" "$SUB/tabddpm.csv" "$SUB/tabdiff.csv" "$SUB/tabsyn.csv" "$SUB/tabbyflow.csv" \
  --output_dir "$DIR/final_eval_bert_standardized" --batch_size 256

echo "Verifying summary has a ctgan row ..."
grep -q '^ctgan,' "$DIR/final_eval_bert_standardized/final_eval_summary.csv" && echo "OK: ctgan row present" || { echo "FAIL: no ctgan row"; exit 1; }
echo "Done: CIC plain-DistilBERT re-eval with CTGAN"

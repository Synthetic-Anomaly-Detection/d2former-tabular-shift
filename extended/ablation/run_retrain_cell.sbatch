#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=abl_d2f_retrain
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=2-06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#
# Retrain the two Stage-2 cells that hit the 14h walltime, ONE serialized task
# per cell doing  train -> tag -> guard -> TRTR/TRTS eval -> promote.
# Submit ONLY with %1 (one GPU at a time), covers idx 11 and 12:
#     sbatch --array=11,12%1 run_retrain_cell.sbatch
#
#   idx 11 = CICDDoS2019 / qpl_only
#   idx 12 = CICDDoS2019 / stats_only
#
# * identical seed-42 recipe (resolve.py train-argv; config_guard-verified);
#   --time is a RESOURCE allowance only -- --epochs 300 / --patience 30 / seed 42
#   / mixup / class weights / caps / optimizer / val-BA checkpoint rule unchanged.
# * writes everything under <variant>/<dataset>/attempt2/ (ABLATION_ATTEMPT_DIR).
# * the original timed-out attempt is preserved in <variant>/<dataset>/attempt1_timeout/
#   by promote_attempt2.py; the canonical output/ + final_eval/ are only replaced
#   AFTER train+tag+guard+eval all succeed.
# * set -e: any failure stops the task BEFORE promotion -> no eval/promotion of a
#   failed or timed-out attempt.

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"; mkdir -p "$MPLCONFIGDIR"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export ABLATION_ATTEMPT_DIR=attempt2

REPO=/path/to/repo
ABL="$REPO/extended/ablation"
TRAIN="$REPO/0508/_shared_detector_src/train_ft_transformer.py"
EVAL="$REPO/0508/_shared_detector_src/final_eval_ft_transformer_standardized.py"
cd "$ABL"

IDX=${SLURM_ARRAY_TASK_ID:?run as --array=11,12%1}
case "$IDX" in 11|12) : ;; *) echo "run_retrain_cell only covers idx 11,12 (got $IDX)"; exit 1 ;; esac
JOBTAG="${SLURM_ARRAY_JOB_ID}_${IDX}"

read DS VAR OUTDIR LOGDIR < <(python -u resolve.py train-cell "$IDX")   # attempt2 paths
mkdir -p "$LOGDIR/retrain_${JOBTAG}" "$OUTDIR"
exec 1>"$LOGDIR/retrain_${JOBTAG}/stdout.log" 2>"$LOGDIR/retrain_${JOBTAG}/stderr.log"

echo "=== RETRAIN (serialized) idx=$IDX  $DS/$VAR  job=$SLURM_JOB_ID ==="; date
echo "ABLATION_ATTEMPT_DIR=$ABLATION_ATTEMPT_DIR  attempt2 output: $OUTDIR"

echo; echo "--- 0. fairness guard (config drift vs committed seed-42 sbatch) ---"
python -u config_guard.py "$DS" "$VAR"

echo; echo "--- 1. train (production script, unmodified) ---"
ARGV=$(python -u resolve.py train-argv "$IDX")   # --output points at attempt2/output
echo "python $TRAIN $ARGV"
eval "python -u \"$TRAIN\" $ARGV"

echo; echo "--- 2. post-training tag + checkpoint-selection audit ---"
python -u tag_variant_meta.py "$DS" "$VAR"

echo; echo "--- 3. pre-eval metadata guard ---"
GUARD_OUT=$(python -u ablation_eval_guard.py "$DS" "$VAR")
echo "$GUARD_OUT"
SYN_CSVS=$(echo "$GUARD_OUT" | sed -n 's/^SYN_CSVS=//p')
EVAL_OUTPUT_DIR=$(echo "$GUARD_OUT" | sed -n 's/^EVAL_OUTPUT_DIR=//p')
[ -n "$SYN_CSVS" ] && [ -n "$EVAL_OUTPUT_DIR" ] || { echo "guard produced no eval dir / csv list"; exit 1; }

echo; echo "--- 4. TRTR + TRTS evaluation ---"
python -u "$EVAL" \
  --model_dir "$OUTDIR" \
  --dataset "$DS" \
  --synthetic $SYN_CSVS \
  --output "$EVAL_OUTPUT_DIR"

echo; echo "--- 5. promote attempt-2 to canonical (archives attempt-1 evidence) ---"
python -u promote_attempt2.py "$DS" "$VAR" "$SLURM_JOB_ID"

date
echo "Done: retrain+promote idx=$IDX $DS/$VAR"

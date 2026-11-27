#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=abl_d2f_eval
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#
# Submit AFTER the training array, correlated task-by-task so each eval runs
# only if its own training cell finished successfully:
#     sbatch --array=0-24%1 --dependency=aftercorr:<TRAIN_ARRAY_JOBID> run_ablation_eval.sbatch
# 'aftercorr' => eval task K starts iff train task K completed with exit 0;
# a failed/timed-out train task leaves its eval task cancelled (never run).

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"

REPO=/path/to/repo
ABL="$REPO/extended/ablation"
EVAL="$REPO/core/_shared_detector_src/final_eval_ft_transformer_standardized.py"
cd "$ABL"

IDX=${SLURM_ARRAY_TASK_ID:?must be run as a job array}
read DS VAR EVALDIR LOGDIR < <(python -u resolve.py eval-cell "$IDX")
mkdir -p "$LOGDIR/eval_${SLURM_ARRAY_JOB_ID}_${IDX}"
exec 1>"$LOGDIR/eval_${SLURM_ARRAY_JOB_ID}_${IDX}/stdout.log" \
     2>"$LOGDIR/eval_${SLURM_ARRAY_JOB_ID}_${IDX}/stderr.log"

echo "=== ablation eval idx=$IDX  dataset=$DS  variant=$VAR ==="
date

# ---- guard: refuse failed / incomplete / metadata-incompatible checkpoints ----
GUARD_OUT=$(python -u ablation_eval_guard.py "$DS" "$VAR")
echo "$GUARD_OUT"
EVAL_OUTPUT_DIR=$(echo "$GUARD_OUT" | sed -n 's/^EVAL_OUTPUT_DIR=//p')
SYN_CSVS=$(echo "$GUARD_OUT" | sed -n 's/^SYN_CSVS=//p')
MODEL_DIR=$(python -u -c "import ablation_lib as L;print(L.output_dir('$DS','$VAR'))")

[ -n "$EVAL_OUTPUT_DIR" ] || { echo "guard produced no output dir"; exit 1; }
[ -n "$SYN_CSVS" ]        || { echo "guard produced no synthetic csv list"; exit 1; }

# NOTE: no --max_syn_rows / no clipping -- identical invocation to the committed
# run_final_eval_standardized_d2former.sbatch so the full_d2former row and the
# new ablation rows are produced by the same evaluation procedure on the same
# untouched TRTS subsets.
python -u "$EVAL" \
  --model_dir "$MODEL_DIR" \
  --dataset "$DS" \
  --synthetic $SYN_CSVS \
  --output "$EVAL_OUTPUT_DIR"

date
echo "Done: ablation eval cell $DS/$VAR (idx=$IDX)"

#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=abl_d2f_train
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=14:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#
# Submit with the concurrency cap explicitly, e.g.:
#     sbatch --array=0-24%1 run_ablation_train.sbatch      (while BERT jobs run)
#     sbatch --array=0-24%2 run_ablation_train.sbatch      (only after BERT jobs finish)
# 25 NEW training cells = 5 datasets x 5 new variants (full_d2former is reused, never retrained).

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"
export PYTORCH_ALLOC_CONF=expandable_segments:True

REPO=/path/to/repo
ABL="$REPO/extended/ablation"
TRAIN="$REPO/0508/_shared_detector_src/train_ft_transformer.py"
cd "$ABL"

IDX=${SLURM_ARRAY_TASK_ID:?must be run as a job array}
read DS VAR OUTDIR LOGDIR < <(python -u resolve.py train-cell "$IDX")
mkdir -p "$LOGDIR/job_${SLURM_ARRAY_JOB_ID}_${IDX}" "$OUTDIR"
exec 1>"$LOGDIR/job_${SLURM_ARRAY_JOB_ID}_${IDX}/stdout.log" \
     2>"$LOGDIR/job_${SLURM_ARRAY_JOB_ID}_${IDX}/stderr.log"

echo "=== ablation cell idx=$IDX  dataset=$DS  variant=$VAR ==="
echo "=== output: $OUTDIR ==="
date

# ---- fairness guard: fail BEFORE training on any config drift ----
python -u config_guard.py "$DS" "$VAR"

# ---- training (production script, imported/executed unmodified) ----
ARGV=$(python -u resolve.py train-argv "$IDX")
echo "python $TRAIN $ARGV"
eval "python -u \"$TRAIN\" $ARGV"

# ---- post-training metadata tag + checkpoint-selection audit ----
python -u tag_variant_meta.py "$DS" "$VAR"

date
echo "Done: ablation training cell $DS/$VAR (idx=$IDX)"

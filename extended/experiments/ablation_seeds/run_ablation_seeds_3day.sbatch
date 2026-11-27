#!/bin/bash
#SBATCH -A <ACCOUNT>
# 3-day copy: backup for tasks that would hit the 24 h limit (CIC/BCCC cells run ~8-11 epochs/h).
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=abl_seeds
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=3-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --array=0-49
# B6: seeds 43/44 for the 5 trained ablation variants x 5 datasets
# (full_d2former seeds 43/44 already exist in extended/ablation/stability/d2former).
# argv = EXACTLY extended/ablation/resolve.py train-argv <cell>, with only --seed and --output changed.
set -euo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"; mkdir -p "$MPLCONFIGDIR"
REPO=/path/to/repo
ABL=$REPO/extended/ablation
H=$REPO/extended/experiments/ablation_seeds
CELL=$((SLURM_ARRAY_TASK_ID % 25)); SEED=$((43 + SLURM_ARRAY_TASK_ID / 25))
cd $ABL
read DS VAR _O _L < <(python -u resolve.py train-cell $CELL)
OUT=$H/$VAR/$DS/seed$SEED/output; mkdir -p $OUT $H/$VAR/$DS/seed$SEED/logs
exec 1>$H/$VAR/$DS/seed$SEED/logs/train_${SLURM_ARRAY_JOB_ID}.out 2>$H/$VAR/$DS/seed$SEED/logs/train_${SLURM_ARRAY_JOB_ID}.err
ARGV=$(python -u resolve.py train-argv $CELL | python -c "
import sys; a=sys.stdin.read().split(); i=a.index('--seed'); a[i+1]='$SEED'; j=a.index('--output'); a[j+1]='$OUT'; print(' '.join(a))")
echo "cell=$CELL ds=$DS var=$VAR seed=$SEED"; echo "python train_ft_transformer.py $ARGV"; date
eval "python -u $REPO/core/_shared_detector_src/train_ft_transformer.py $ARGV"
date; echo done

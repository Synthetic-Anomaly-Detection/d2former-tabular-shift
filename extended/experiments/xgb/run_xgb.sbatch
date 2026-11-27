#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=xgb_trts
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --array=0-4
# Usage: sbatch --export=ALL,SUBSET_ROOT=<dir with <DS>/{ctgan,...}.csv>,TAG=<name> run_xgb.sbatch
set -euo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
HERE=/path/to/repo/extended/experiments/xgb
SUBSET_ROOT=${SUBSET_ROOT:-/path/to/repo/core/_shared_split_src/trts_eval_subsets}
TAG=${TAG:-original_subsets}
DATASETS=(APA SDN CICDDoS2019 CRCDDoS2022 BCCC)
DS=${DATASETS[$SLURM_ARRAY_TASK_ID]}
SEED=${SEED:-42}
EXTRA="--seed $SEED"; [ "$DS" = "CICDDoS2019" ] && EXTRA="$EXTRA --max_train_rows 500000"
OUT=$HERE/results/$TAG/$DS; mkdir -p $OUT
exec 1>$OUT/log.out 2>$OUT/log.err
SYN=$(ls $SUBSET_ROOT/$DS/{ctgan,tabddpm,tabdiff,tabsyn,tabbyflow}.csv 2>/dev/null)
python $HERE/xgb_trtr_trts.py --dataset $DS --synthetic $SYN --output $OUT $EXTRA
echo done

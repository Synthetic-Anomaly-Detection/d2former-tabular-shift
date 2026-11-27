#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=abl_eval
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --array=0-74
# Evaluate the 5 trained ablation variants x 5 datasets x seeds {42,43,44} on a TRTS subset root.
# (full_d2former = the D2Former rows of run_trts_reeval / stability; not repeated here.)
# Usage: sbatch --export=ALL,SUBSET_ROOT=<dir>,TAG=<original|fixed> run_ablation_eval.sbatch
set -uo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"; mkdir -p "$MPLCONFIGDIR"
REPO=/path/to/repo
ABL=$REPO/extended/ablation; H=$REPO/extended/experiments/ablation_seeds
CELL=$((SLURM_ARRAY_TASK_ID % 25)); SEED=$((42 + SLURM_ARRAY_TASK_ID / 25))
cd $ABL; read DS VAR _O _L < <(python -u resolve.py train-cell $CELL)
if [ $SEED = 42 ]; then MD=$(python -u -c "import ablation_lib as L;print(L.output_dir('$DS','$VAR'))"); else MD=$H/$VAR/$DS/seed$SEED/output; fi
OUT=$H/eval_$TAG/$VAR/$DS/seed$SEED; mkdir -p $OUT
exec 1>$OUT/log.out 2>$OUT/log.err
echo "ds=$DS var=$VAR seed=$SEED model_dir=$MD"
S=$SUBSET_ROOT/$DS
python -u $REPO/core/_shared_detector_src/final_eval_ft_transformer_standardized.py --model_dir $MD --dataset $DS \
  --synthetic $S/ctgan.csv $S/tabddpm.csv $S/tabdiff.csv $S/tabsyn.csv $S/tabbyflow.csv --output $OUT
echo done

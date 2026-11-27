#!/bin/bash
#SBATCH -A <ACCOUNT>
# CPU-partition copy: tiny models (CIC MLP) leave the GPU idle and the cluster cancels low-GPU-utilisation jobs after ~1 h (task 2 was cancelled twice at ~1h07).
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=bl_recipe_cpu
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=3-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --array=0-29
# MODE=train (default): train {mlp,tabtransformer} x seeds {42,43,44} x 5 datasets with D2Former's recipe,
#                       then evaluate on the ORIGINAL TRTS subsets.
# MODE=eval_original  : evaluate already-trained models on the ORIGINAL subsets (no training).
# MODE=eval_fixed     : evaluate the trained models on the FIXED subsets.
set -uo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"; mkdir -p "$MPLCONFIGDIR"
R=/path/to/repo/core
H=/path/to/repo/extended/experiments/baseline_recipe
MODE=${MODE:-train}
MS=(mlp tabtransformer); SS=(42 43 44); DSS=(APA SDN CICDDoS2019 CRCDDoS2022 BCCC)
I=$SLURM_ARRAY_TASK_ID; M=${MS[$((I / 15))]}; S=${SS[$(((I % 15) / 5))]}; DS=${DSS[$((I % 5))]}
W=$H/$M/$DS/seed$S; mkdir -p $W
exec 1>>$W/${MODE}.out 2>>$W/${MODE}.err
EXTRA=""; [ $DS = CICDDoS2019 ] && EXTRA="--max_train_rows 500000"
EV=final_eval_${M}_standardized.py
# TabTransformer eval needs its architecture in model_meta.json (older runs did not write it)
if [ $M = tabtransformer ] && [ -f $W/output/model_meta.json ]; then
  python -c "import json;p='$W/output/model_meta.json';d=json.load(open(p));d.update(d_model=128,n_heads=8,n_layers=4,d_ff=256);json.dump(d,open(p,'w'),indent=1)"
fi
if [ $MODE = train ]; then
  python -u $H/train_baseline_recipe.py --model $M --dataset $DS --seed $S --output $W/output $EXTRA || exit 1
  SUB=$R/_shared_split_src/trts_eval_subsets; OUT=$W/eval_original
elif [ $MODE = eval_original ]; then
  SUB=$R/_shared_split_src/trts_eval_subsets; OUT=$W/eval_original
else
  SUB=/path/to/repo/extended/fix_generation/trts_eval_subsets_fixed; OUT=$W/eval_fixed
fi
python -u $R/_shared_detector_src/$EV --model_dir $W/output --dataset $DS \
  --synthetic $SUB/$DS/ctgan.csv $SUB/$DS/tabddpm.csv $SUB/$DS/tabdiff.csv $SUB/$DS/tabsyn.csv $SUB/$DS/tabbyflow.csv --output $OUT
echo done

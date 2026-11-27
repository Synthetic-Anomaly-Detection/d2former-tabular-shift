#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=gen_seed_ev
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --gres=gpu:1
#SBATCH --array=0-9
# per dataset d in {SDN, CICDDoS2019, BCCC}: tasks d*11 + k
#   k=0..8  : {d2former, mlp, tabtransformer} x seeds {42,43,44} on the 8 sweep subsets
#   k=9     : tuned XGBoost (already trained) on the 8 sweep subsets
#   k=10    : fidelity of all 13 subsets (5 main fixed + 8 sweep)
set -uo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"; mkdir -p "$MPLCONFIGDIR"
REPO=/path/to/repo; R=$REPO/core
H=$REPO/extended/experiments/gen_seed
DSS=(SDN BCCC); I=$SLURM_ARRAY_TASK_ID; DS=${DSS[$((I / 5))]}; K=$((I % 5)); [ $K -ge 1 ] && [ $K -le 2 ] && K=$((K * 3)); [ $K = 3 ] && K=9; [ $K = 4 ] && K=10
SYN=$(ls $H/subsets/$DS/*.csv)
if [ $K -le 8 ]; then
  MS=(d2former mlp tabtransformer); SS=(42 43 44); M=${MS[$((K / 3))]}; S=${SS[$((K % 3))]}
  case $M in
    d2former)       SC=final_eval_ft_transformer_standardized.py; D42=$R/$DS/Detector/FT-Transformer/output_ft_transformer_standardized ;;
    mlp)            SC=final_eval_mlp_standardized.py;            D42=$R/$DS/Detector/MLP/output_mlp_standardized ;;
    tabtransformer) SC=final_eval_tabtransformer_standardized.py; D42=$R/$DS/Detector/TabTransformer/output_tabtransformer_standardized ;;
  esac
  if [ $S = 42 ]; then MD=$D42; else MD=$REPO/extended/ablation/stability/$M/$DS/seed$S/output; fi
  OUT=$H/results/eval/$M/$DS/seed$S; mkdir -p $OUT; exec 1>$OUT/log.out 2>$OUT/log.err
  python -u $R/_shared_detector_src/$SC --model_dir $MD --dataset $DS --synthetic $SYN --output $OUT
elif [ $K = 9 ]; then
  # XGBoost model trained on real data only (identical in original_subsets); avoids a write race with the fixed rerun
  OUT=$H/results/eval/xgb/$DS/seed42; mkdir -p $OUT; exec 1>$OUT/log.out 2>$OUT/log.err
  python -u $H/xgb_eval.py $DS $REPO/extended/experiments/xgb/results/original_subsets/$DS $OUT $SYN
else
  exec 1>$H/results/fidelity_$DS.out 2>$H/results/fidelity_$DS.err
  python -u $H/fidelity_sweep.py $DS
fi
echo done

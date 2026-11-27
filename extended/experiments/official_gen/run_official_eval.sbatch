#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=off_eval
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --gres=gpu:1
#SBATCH --array=0-9
# Evaluate frozen real-trained detectors (seed 42) on the official-code TabSyn/TabDDPM TRTS subsets.
# per dataset d in {SDN, BCCC}: tasks d*5 + k ; k=0..2 d2former/mlp/tabtransformer, k=3 tuned XGBoost (= label oracle), k=4 fidelity
set -uo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"; mkdir -p "$MPLCONFIGDIR"
REPO=/path/to/repo; R=$REPO/core
H=$REPO/extended/experiments/official_gen; G=$REPO/extended/experiments/fidelity_gradient
DSS=(SDN BCCC); I=$SLURM_ARRAY_TASK_ID; DS=${DSS[$((I / 5))]}; K=$((I % 5))
SYN=$(ls $H/subsets/$DS/*.csv); mkdir -p $H/results
if [ $K -le 2 ]; then
  MS=(d2former mlp tabtransformer); M=${MS[$K]}
  case $M in
    d2former)       SC=final_eval_ft_transformer_standardized.py; MD=$R/$DS/Detector/FT-Transformer/output_ft_transformer_standardized ;;
    mlp)            SC=final_eval_mlp_standardized.py;            MD=$R/$DS/Detector/MLP/output_mlp_standardized ;;
    tabtransformer) SC=final_eval_tabtransformer_standardized.py; MD=$R/$DS/Detector/TabTransformer/output_tabtransformer_standardized ;;
  esac
  OUT=$H/results/eval/$M/$DS/seed42; mkdir -p $OUT; exec 1>$OUT/log.out 2>$OUT/log.err
  python -u $R/_shared_detector_src/$SC --model_dir $MD --dataset $DS --synthetic $SYN --output $OUT
elif [ $K = 3 ]; then
  OUT=$H/results/eval/xgb/$DS/seed42; mkdir -p $OUT; exec 1>$OUT/log.out 2>$OUT/log.err
  python -u $G/xgb_eval.py $DS $REPO/extended/experiments/xgb/results/fixed_subsets/$DS $OUT $SYN
else
  exec 1>$H/results/fidelity_$DS.out 2>$H/results/fidelity_$DS.err
  python -u $H/official_fidelity.py $DS
fi
echo done

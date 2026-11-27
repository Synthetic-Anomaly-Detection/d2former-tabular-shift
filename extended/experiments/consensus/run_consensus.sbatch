#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=consensus
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --gres=gpu:1
#SBATCH --array=0-14
# Per-sample predictions of frozen seed-42 detectors on the five main (fixed) synthetic test sets per dataset.
# task = d*3 + k ; d in {APA,SDN,CICDDoS2019,CRCDDoS2022,BCCC}; k: 0 d2former, 1 tabtransformer, 2 xgboost
set -uo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"; mkdir -p "$MPLCONFIGDIR"
REPO=/path/to/repo; R=$REPO/core
H=$REPO/extended/experiments/consensus; FIX=$REPO/extended/fix_generation/trts_eval_subsets_fixed
DSS=(APA SDN CICDDoS2019 CRCDDoS2022 BCCC); I=$SLURM_ARRAY_TASK_ID; DS=${DSS[$((I / 3))]}; K=$((I % 3))
SYN=$(ls $FIX/$DS/*.csv)
case $K in
  0) M=d2former; CMD="$R/_shared_detector_src/final_eval_ft_transformer_standardized.py --model_dir $R/$DS/Detector/FT-Transformer/output_ft_transformer_standardized --dataset $DS --synthetic $SYN --output" ;;
  1) M=tabtransformer; CMD="$R/_shared_detector_src/final_eval_tabtransformer_standardized.py --model_dir $R/$DS/Detector/TabTransformer/output_tabtransformer_standardized --dataset $DS --synthetic $SYN --output" ;;
  2) M=xgboost ;;
esac
OUT=$H/preds/$M/$DS; mkdir -p $OUT; exec 1>$OUT/log.out 2>$OUT/log.err
if [ $K -le 1 ]; then python -u $H/save_preds.py $CMD $OUT
else python -u $H/save_preds.py $REPO/extended/experiments/fidelity_gradient/xgb_eval.py $DS $REPO/extended/experiments/xgb/results/fixed_subsets/$DS $OUT $SYN; fi
echo done

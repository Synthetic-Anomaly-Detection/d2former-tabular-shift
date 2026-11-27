#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=qpl_noclip
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --array=0-19
# 0-14: D2Former seeds 42/43/44 x 5 datasets ; 15-19: qpl_only (seed 42) x 5 datasets. Fixed TRTS subsets.
set -uo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"; mkdir -p "$MPLCONFIGDIR"
REPO=/path/to/repo; R=$REPO/core
H=$REPO/extended/experiments/qpl_clip; SUB=$REPO/extended/fix_generation/trts_eval_subsets_fixed
DSS=(APA SDN CICDDoS2019 CRCDDoS2022 BCCC); I=$SLURM_ARRAY_TASK_ID
if [ $I -lt 15 ]; then SS=(42 43 44); S=${SS[$((I / 5))]}; DS=${DSS[$((I % 5))]}; V=d2former
  if [ $S = 42 ]; then MD=$R/$DS/Detector/FT-Transformer/output_ft_transformer_standardized; else MD=$REPO/extended/ablation/stability/d2former/$DS/seed$S/output; fi
else S=42; DS=${DSS[$((I - 15))]}; V=qpl_only; MD=$REPO/extended/ablation/qpl_only/$DS/output; fi
OUT=$H/results/$V/$DS/seed$S; mkdir -p $OUT; exec 1>$OUT/log.out 2>$OUT/log.err
echo "variant=$V ds=$DS seed=$S model_dir=$MD"
python -u $H/eval_noclip.py --model_dir $MD --dataset $DS \
  --synthetic $SUB/$DS/ctgan.csv $SUB/$DS/tabddpm.csv $SUB/$DS/tabdiff.csv $SUB/$DS/tabsyn.csv $SUB/$DS/tabbyflow.csv --output $OUT
echo done

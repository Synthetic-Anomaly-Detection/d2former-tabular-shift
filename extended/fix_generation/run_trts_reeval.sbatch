#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=trts_reeval
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --array=0-54
# Re-evaluate EXISTING checkpoints (no retraining) on the fixed TRTS subsets.
#  0-44 : {d2former, mlp, tabtransformer} x seeds {42,43,44} x 5 datasets
# 45-54 : DistilBERT / TinySEED x 5 datasets (checkpoints used for the paper's Table 3)
# Results: ./reeval/<SUBSET_TAG>/<model>/<DS>/seed<N>/  (same file format as the originals)
set -uo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"; mkdir -p "$MPLCONFIGDIR"
R=/path/to/repo/core
REPO=/path/to/repo
FIX=$REPO/extended/fix_generation
SUBSET_TAG=${SUBSET_TAG:-fixed}
SUB=${SUBSET_ROOT:-$FIX/trts_eval_subsets_fixed}
DSS=(APA SDN CICDDoS2019 CRCDDoS2022 BCCC)
I=$SLURM_ARRAY_TASK_ID
if [ $I -lt 45 ]; then
  MODELS=(d2former mlp tabtransformer); SEEDS=(42 43 44)
  M=${MODELS[$((I / 15))]}; S=${SEEDS[$(((I % 15) / 5))]}; DS=${DSS[$((I % 5))]}
  case $M in
    d2former)       SCRIPT=final_eval_ft_transformer_standardized.py; D42=$R/$DS/Detector/FT-Transformer/output_ft_transformer_standardized ;;
    mlp)            SCRIPT=final_eval_mlp_standardized.py;            D42=$R/$DS/Detector/MLP/output_mlp_standardized ;;
    tabtransformer) SCRIPT=final_eval_tabtransformer_standardized.py; D42=$R/$DS/Detector/TabTransformer/output_tabtransformer_standardized ;;
  esac
  if [ $S = 42 ]; then MD=$D42; else MD=$REPO/extended/ablation/stability/$M/$DS/seed$S/output; fi
  OUT=$FIX/reeval/$SUBSET_TAG/$M/$DS/seed$S; mkdir -p $OUT
  exec 1>$OUT/log.out 2>$OUT/log.err
  echo "model=$M seed=$S ds=$DS model_dir=$MD"
  python -u $R/_shared_detector_src/$SCRIPT --model_dir $MD --dataset $DS \
    --synthetic $SUB/$DS/ctgan.csv $SUB/$DS/tabddpm.csv $SUB/$DS/tabdiff.csv $SUB/$DS/tabsyn.csv $SUB/$DS/tabbyflow.csv \
    --output $OUT
else
  J=$((I - 45)); B=$R
  case $J in
    0) M=DistilBERT; DS=APA;         DIR=$B/APA/Detector/Bert-based/FullSq_APA_DistilBERT_plain_standardized;        CK=models/job_17490636; LM="" ;;
    1) M=DistilBERT; DS=SDN;         DIR=$B/SDN/Detector/Bert-based/FullSeq_SDN_DistilBERTSE_standardized;           CK=models/job_17440092; LM="" ;;  # no label_map: matches the standardized eval behind the paper
    2) M=DistilBERT; DS=CICDDoS2019; DIR=$B/CICDDoS2019/Detector/Bert-based/CIC_DistilBERT_plain_standardized;       CK=models/job_17490653; LM="" ;;
    3) M=DistilBERT; DS=CRCDDoS2022; DIR=$B/CRCDDoS2022/Detector/Bert-based/CRCDDoS2022_DistilBERT_plain_standardized; CK=models/job_17497907; LM="" ;;
    4) M=DistilBERT; DS=BCCC;        DIR=$B/BCCC/Detector/Bert-based/FloatTxt_BCCC_DistilBERTSE_standardized;        CK=models/job_17440098; LM="Attack:0,Benign:1,Suspicious:2" ;;
    5) M=TinySEED;   DS=APA;         DIR=$B/APA/Detector/Bert-based/FullSq_APA_TinySEED_standardized;               CK=models/latest; LM="" ;;
    6) M=TinySEED;   DS=SDN;         DIR=$B/SDN/Detector/Bert-based/FullSeq_SDN_TinySEED_standardized;               CK=models/job_17497928; LM="" ;;
    7) M=TinySEED;   DS=CICDDoS2019; DIR=$B/CICDDoS2019/Detector/Bert-based/CIC_TinySEED_standardized;               CK=models/job_17497910; LM="" ;;
    8) M=TinySEED;   DS=CRCDDoS2022; DIR=$B/CRCDDoS2022/Detector/Bert-based/CRCDDoS2022_TinySEED_standardized;       CK=models/job_17497911; LM="" ;;
    9) M=TinySEED;   DS=BCCC;        DIR=$B/BCCC/Detector/Bert-based/BCCC_TinySEED_standardized;                     CK=models/job_17497913; LM="" ;;
  esac
  OUT=$FIX/reeval/$SUBSET_TAG/$M/$DS/seed42; mkdir -p $OUT
  exec 1>$OUT/log.out 2>$OUT/log.err
  echo "model=$M ds=$DS dir=$DIR ckpt=$CK"
  cd $DIR/src && export PYTHONPATH="$PWD:${PYTHONPATH:-}"
  EXTRA=(); [ -n "$LM" ] && EXTRA=(--label_map "$LM")
  python -u $R/_shared_split_src/run_bert_synthetic_eval_standardized.py --dataset $DS --src_dir $DIR/src \
    --checkpoint $DIR/$CK/best_model_checkpoint.pt \
    --synthetic_csvs $SUB/$DS/ctgan.csv $SUB/$DS/tabddpm.csv $SUB/$DS/tabdiff.csv $SUB/$DS/tabsyn.csv $SUB/$DS/tabbyflow.csv \
    --output_dir $OUT --batch_size 64 "${EXTRA[@]}"
fi
echo "done $(date)"

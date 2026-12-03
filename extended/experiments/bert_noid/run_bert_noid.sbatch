#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=bert_noid
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=0-14:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --gres=gpu:1
#SBATCH --array=0-5
# Retrain 6 BERT baselines with inputs restricted to columns present in all generator outputs (no address/timestamp fields).
# Identical src/config/recipe as the paper's standardized runs; only _rmt_bin/_hard_bin replaced.
# Then evaluate on the ORIGINAL and FIXED TRTS subsets with the patched driver (same tokenizer).
# CIC TinySEED resumes from models/resume_state if a task is resubmitted.
set -uo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512,expandable_segments:True
REPO=/path/to/repo
H=$REPO/extended/experiments/bert_noid
NAMES=(APA_DistilBERT APA_TinySEED SDN_DistilBERT SDN_TinySEED CRC_DistilBERT CRC_TinySEED)
DSF=(APA APA SDN SDN CRCDDoS2022 CRCDDoS2022)
N=${NAMES[$SLURM_ARRAY_TASK_ID]}; DS=${DSF[$SLURM_ARRAY_TASK_ID]}; D=$H/$N
mkdir -p $D/logs; exec 1>>$D/logs/job_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out 2>>$D/logs/job_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err
echo "=== $N ($DS) start $(date)"
cd $D/src && export PYTHONPATH="$PWD:$REPO/core/_shared_split_src:${PYTHONPATH:-}"  # src was copied out of core/, so its 6-levels-up path to _shared_split_src no longer resolves
python -u preprocess_tokenize.py || { echo "tokenize failed"; exit 1; }
python -u -c "import train_val; train_val.main()" || { echo "train failed"; exit 1; }
CKPT=$(ls -t $D/models/*/best_model_checkpoint.pt 2>/dev/null | head -1)
[ -f "$CKPT" ] || { echo "no checkpoint"; exit 1; }
echo "checkpoint: $CKPT"
for TAG in fixed; do
  if [ $TAG = original ]; then SUB=$REPO/core/_shared_split_src/trts_eval_subsets; else SUB=$REPO/extended/fix_generation/trts_eval_subsets_fixed; fi
  OUT=$D/eval_$TAG; mkdir -p $OUT
  python -u $REPO/extended/experiments/bert_fix/eval_driver.py --dataset $DS --src_dir $D/src --checkpoint $CKPT \
    --synthetic_csvs $SUB/$DS/ctgan.csv $SUB/$DS/tabddpm.csv $SUB/$DS/tabdiff.csv $SUB/$DS/tabsyn.csv $SUB/$DS/tabbyflow.csv \
    --output_dir $OUT --batch_size 64 || echo "eval $TAG failed"
done
echo "=== done $(date)"

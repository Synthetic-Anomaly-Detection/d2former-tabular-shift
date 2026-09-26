#!/bin/bash
#SBATCH -A PROJECT-ACCOUNT
#SBATCH --partition=cluster
#SBATCH --job-name=std_d2f_crc
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=anonymous@example.com

set -euo pipefail
module purge || true
export PATH="${HOME}/.conda/envs/pytorch_env/bin:$PATH"
export LD_LIBRARY_PATH="${HOME}/.conda/envs/pytorch_env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"
export PYTORCH_ALLOC_CONF=expandable_segments:True

cd ${PROJECT_ROOT}/0508/CRCDDoS2022/Detector/FT-Transformer
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log
mkdir -p output_ft_transformer_standardized

# Original recipe preserved from run_train_ft_v14b_crc.sbatch, WITH ONE
# NECESSARY ADJUSTMENT: the original script's comment documents 3 classes
# ("0"=1row, "DDos Attack"=861942, "Normal"=678) and its 3-value
# --class_recall_weights/--per_class_caps are positionally ordered to match
# them alphabetically ("0" < "DDos Attack" < "Normal"): [1.0,1,"0"-artifact],
# [1.0,3000,"DDos Attack"], [4.0,678,"Normal"]. The standardized manifest
# protocol correctly drops the unsplittable 1-row "0" class before ever
# reaching this script (see manifest_meta.json's dropped_unsplittable_classes
# -- a class with <2 rows breaks stratified train/val/test splitting), so
# only 2 real classes remain here. Passing all 3 original values would
# silently misalign by position: index 0 (cap=1, meant for the now-absent
# "0" artifact) would instead land on "DDos Attack" -- the actual majority
# class -- capping real training to a single example and collapsing the
# model to val_BA=0.5000 (confirmed by a prior run of this exact script).
# Dropping the leading ("0"-class) value from each list restores the
# original intent for the 2 classes that actually exist:
#   "DDos Attack" (majority): cap=3000, weight=1.0
#   "Normal"      (minority): cap=678  (=its full count), weight=4.0
python -u ${PROJECT_ROOT}/0508/_shared_detector_src/train_ft_transformer.py \
  --split_manifest_dataset CRCDDoS2022 \
  --output output_ft_transformer_standardized \
  --epochs 300 \
  --patience 30 \
  --batch_size 256 \
  --lr 2e-4 \
  --weight_decay 3e-4 \
  --d_model 512 \
  --n_heads 8 \
  --n_layers 8 \
  --d_ff 1024 \
  --focal_gamma 0.0 \
  --loss_type macro_recall \
  --loss_alpha 0.9 \
  --class_recall_weights "1.0,4.0" \
  --dropout 0.15 \
  --feat_dropout 0.0 \
  --oversample_minority \
  --oversample_reshuffle \
  --label_col Label \
  --per_class_caps "3000,678" \
  --tokenizer qpl \
  --n_qpl_bins 128 \
  --drop_nan_thresh 0.5 \
  --drop_const_thresh 0.99 \
  --mixup_alpha 0.1 \
  --label_smoothing 0.0 \
  --lr_schedule cosine \
  --seed 42

echo "Done: D2Former standardized (CRCDDoS2022)"

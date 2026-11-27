#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=std_d2f_cic_v2
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1

# v2 experiment: CICDDoS2019 D2Former, identical to the canonical recipe
# (run_train_ft_transformer_standardized.sbatch) in EVERY respect except
# --output (new dir, canonical untouched) and --class_recall_weights.
#
# Validation-only diagnosis (job 17503808, real val partition, manifest
# val_ids, never test/synthetic) confirmed the canonical checkpoint's two
# weakest classes are NetBIOS (val recall 0.8095) and Portmap (val recall
# 0.3917) -- both far below every other class (>=0.939). The canonical
# weights ("2.0,1.0,1.0,1.0,1.0,1.0,1.0,3.0") boost BENIGN (idx0, already
# 0.9998) and UDPLag (idx7, already 0.9645) -- both already near ceiling,
# neither is the bottleneck.
#
# v2 weights ("1.0,1.0,1.0,2.0,4.0,1.0,1.0,1.0"): removed BENIGN's/
# UDPLag's now-unnecessary extra weight (both -> 1.0), added weight to
# NetBIOS (idx3 -> 2.0) and Portmap (idx4 -> 4.0, roughly proportional to
# how much further below ceiling it is). All other classes stay at 1.0.
#
# Everything else -- architecture, data, preprocessing, seed, class caps,
# epoch limit, patience, tokenizer, loss type/alpha, oversampling, mixup,
# label smoothing, lr schedule -- is byte-identical to the canonical
# command. Checkpoint selection remains solely internal val_BA-driven
# early stopping (unchanged training-script behavior); test/synthetic
# data is not touched until the separate, dependent eval job below runs.
set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"
export PYTORCH_ALLOC_CONF=expandable_segments:True

cd /path/to/repo/0508/CICDDoS2019/Detector/FT-Transformer
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log
mkdir -p output_ft_transformer_standardized_v2

python -u /path/to/repo/0508/_shared_detector_src/train_ft_transformer.py \
  --split_manifest_dataset CICDDoS2019 \
  --output output_ft_transformer_standardized_v2 \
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
  --class_recall_weights "1.0,1.0,1.0,2.0,4.0,1.0,1.0,1.0" \
  --dropout 0.15 \
  --feat_dropout 0.0 \
  --oversample_minority \
  --oversample_reshuffle \
  --per_class_caps "30000,30000,30000,30000,30000,30000,30000,1873" \
  --tokenizer qpl \
  --n_qpl_bins 128 \
  --drop_nan_thresh 0.5 \
  --drop_const_thresh 0.99 \
  --mixup_alpha 0.1 \
  --label_smoothing 0.0 \
  --lr_schedule cosine \
  --seed 42

echo "Done: D2Former standardized v2 (CICDDoS2019)"

#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=smoketest_d2f_std
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=00:45:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"
export PYTORCH_ALLOC_CONF=expandable_segments:True

cd /path/to/repo/core/APA/Detector/FT-Transformer
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log
mkdir -p output_ft_transformer_standardized

# SMOKE TEST: single GPU (no torchrun), small --epochs, mixup_alpha=0.1
# per instruction #8, patience=30 per instruction #7.
python -u /path/to/repo/core/_shared_detector_src/train_ft_transformer.py \
  --split_manifest_dataset APA \
  --output output_ft_transformer_standardized \
  --epochs 15 \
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
  --dropout 0.15 \
  --feat_dropout 0.0 \
  --tokenizer qpl \
  --n_qpl_bins 128 \
  --mixup_alpha 0.1 \
  --label_smoothing 0.0 \
  --lr_schedule cosine \
  --seed 42

echo "Done: D2Former standardized-protocol smoke test (APA)"

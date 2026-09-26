#!/bin/bash
#SBATCH -A PROJECT-ACCOUNT
#SBATCH --partition=cluster
#SBATCH --job-name=std_d2f_apa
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

cd ${PROJECT_ROOT}/0508/APA/Detector/FT-Transformer
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log
mkdir -p output_ft_transformer_standardized

# Original recipe preserved from run_train_ft_v14b_apa.sbatch (class_recall_weights,
# per_class_caps, oversample, drop_nan/const), + standardized protocol: manifest
# split, mixup_alpha=0.1 (instruction #5), patience=30 (instruction #7).
python -u ${PROJECT_ROOT}/0508/_shared_detector_src/train_ft_transformer.py \
  --split_manifest_dataset APA \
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
  --class_recall_weights "1.0,2.0,2.0" \
  --dropout 0.15 \
  --feat_dropout 0.0 \
  --oversample_minority \
  --oversample_reshuffle \
  --per_class_caps "75000,37000,37000" \
  --tokenizer qpl \
  --n_qpl_bins 128 \
  --drop_nan_thresh 0.5 \
  --drop_const_thresh 0.99 \
  --mixup_alpha 0.1 \
  --label_smoothing 0.0 \
  --lr_schedule cosine \
  --seed 42

echo "Done: D2Former standardized (APA)"

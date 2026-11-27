#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=feval_ftxt_bccc_tinybert
#SBATCH --output=models/final_eval_%j.out
#SBATCH --error=models/final_eval_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1

set -e
set -x

SCRIPT_DIR="${SLURM_SUBMIT_DIR}"
export PATH="/path/to/env/bin:$PATH"
export LD_PRELOAD="/path/to/env/lib/libstdc++.so.6"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_LAUNCH_BLOCKING=0
export TORCH_CUDNN_V8_API_ENABLED=1
export PYTORCH_DISABLE_TORCH_LOAD_SECURITY_CHECK=1
export TOKENIZERS_PARALLELISM=false

cd "$SCRIPT_DIR"

echo "=== GPU Information ==="
nvidia-smi
echo ""

# Hardcode best checkpoint by job ID to avoid lexicographic sort bugs
BEST_CHECKPOINT=$(find "$SCRIPT_DIR/models" -path "*/best_model_checkpoint.pt" | sort -V | tail -1)

if [ -z "$BEST_CHECKPOINT" ]; then
    echo "ERROR: No trained checkpoint found in $SCRIPT_DIR/models"
    exit 1
fi

echo "Found checkpoint: $BEST_CHECKPOINT"
echo ""

echo "=== Running Real-Data Evaluation ==="
mkdir -p "models/job_${SLURM_JOB_ID}/eval"

python -u ../../run_synthetic_eval.py \
  --src_dir ./src \
  --real_csv ../../../data/BCCC_merged.csv \
  --checkpoint "$BEST_CHECKPOINT" \
  --output_dir "models/job_${SLURM_JOB_ID}/eval" \
  --label_map "Attack:0,Benign:1,Suspicious:2" \
  --batch_size 128

echo ""
echo "=== Evaluation Complete ==="
echo "Results: models/job_${SLURM_JOB_ID}/eval/"

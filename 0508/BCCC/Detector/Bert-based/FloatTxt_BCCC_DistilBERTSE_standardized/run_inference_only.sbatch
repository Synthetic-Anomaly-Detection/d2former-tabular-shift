#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=infer_distil_bccc
#SBATCH --output=models/inference_%j.out
#SBATCH --error=models/inference_%j.err
#SBATCH --time=02:00:00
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
export PYTORCH_DISABLE_TORCH_LOAD_SECURITY_CHECK=1
export TOKENIZERS_PARALLELISM=false

cd "$SCRIPT_DIR"

# Point config.MODEL_SAVE_DIR at the training job's checkpoint directory
export SLURM_JOB_ID=16789710

echo "=== GPU Information ==="
nvidia-smi
echo ""

echo "=== Running Inference (DistilBERT BCCC) ==="
cd src
python -u inference.py

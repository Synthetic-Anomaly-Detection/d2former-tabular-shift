#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=ftxt_bccc_distilbert
#SBATCH --output=models/train_%j.out
#SBATCH --error=models/train_%j.err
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
mkdir -p models

echo "=== GPU Information ==="
nvidia-smi
echo ""

echo "=== Training FloatTxt_BCCC_DistilBERTSE ==="
echo "Float-text tokenization: MI top-80 features, MAX_SEQ_LEN=512, batch=32, accum=5, epochs=12"
cd src
python -u main.py

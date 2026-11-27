#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=tok_CIC_DistilBERT
#SBATCH --output=logs/job_%j/tok_CIC_DistilBERT_%j.out
#SBATCH --error=logs/job_%j/tok_CIC_DistilBERT_%j.err
#SBATCH --time=20:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1

mkdir -p logs/job_${SLURM_JOB_ID}

export PATH="/path/to/env/bin:$PATH"

export TOKENIZERS_PARALLELISM=false
export PYTORCH_DISABLE_TORCH_LOAD_SECURITY_CHECK=1

SCRIPT_DIR="$SLURM_SUBMIT_DIR"
cd "$SCRIPT_DIR/src"
export PYTHONPATH="$PWD:$PYTHONPATH"

echo "=== Starting GPU keepalive ==="
python -u gpu_keepalive.py &
GPU_KEEPALIVE_PID=$!

echo "=== Starting tokenization ==="
python -u preprocess_tokenize.py
TOK_EXIT=$?

echo "=== Tokenization finished (exit $TOK_EXIT), stopping keepalive ==="
kill $GPU_KEEPALIVE_PID 2>/dev/null
exit $TOK_EXIT

#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=CIC_DistilBERTSE   
#SBATCH --output=logs/job_%j/CIC_DistilBERTSE_%j.out
#SBATCH --error=logs/job_%j/CIC_DistilBERTSE_%j.err
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1

set -e  # stop script on first error
set -x  # print commands (for debugging)

# Create main logs directory and job-specific log directory
mkdir -p logs
mkdir -p logs/job_${SLURM_JOB_ID}


# # for the cluster cluster begin
# # Load the required Python module (not conda)
# module load Python/3.10.8-GCCcore-12.2.0
# # Activate your venv (not conda)
# source /path/to/env/bin/activate
# Load the CUDA module for nvcc
# module load CUDA
# # for the cluster cluster end


# for the cluster cluster begin
# Load the required Python module (not conda)
# Activate your venv (not conda)
export PATH="/path/to/env/bin:$PATH"
# Use conda env's libstdc++ to satisfy GLIBCXX_3.4.29 requirement
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH}"
# Load the CUDA module for nvcc
# for the cluster cluster end


# GPU Diagnostics and Optimization
echo "=== GPU Information ==="
nvidia-smi
echo ""
echo "=== GPU Memory Details ==="
nvidia-smi --query-gpu=name,memory.total,memory.free,memory.used --format=csv
echo ""
echo "=== CUDA Version ==="
nvcc --version
echo ""

# Set GPU memory growth to prevent OOM
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512,expandable_segments:True

# Set environment variables for better GPU efficiency
export CUDA_LAUNCH_BLOCKING=0
export TORCH_CUDNN_V8_API_ENABLED=1

# Fix PyTorch torch.load vulnerability (CVE-2025-32434)
export PYTORCH_DISABLE_TORCH_LOAD_SECURITY_CHECK=1
export TOKENIZERS_PARALLELISM=false

# Clear GPU memory before starting
echo "=== Clearing GPU Memory ==="
python -c "import torch; torch.cuda.empty_cache() if torch.cuda.is_available() else None"
echo ""

SCRIPT_DIR="$SLURM_SUBMIT_DIR"
cd "$SCRIPT_DIR/src"
export PYTHONPATH="$PWD:$PYTHONPATH"
python -u main.py

#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=CRCDDoS2022_DistilBERTSE
#SBATCH --output=/path/to/repo/0508/CRCDDoS2022/Detector/Bert-based/CRCDDoS2022_DistilBERTSE/logs/job_%j/CRCDDoS2022_DistilBERTSE_%j.out
#SBATCH --error=/path/to/repo/0508/CRCDDoS2022/Detector/Bert-based/CRCDDoS2022_DistilBERTSE/logs/job_%j/CRCDDoS2022_DistilBERTSE_%j.err
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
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
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="/path/to/env/lib/libstdc++.so.6"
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

# Clear GPU memory before starting
echo "=== Clearing GPU Memory ==="
python -c "import torch; torch.cuda.empty_cache() if torch.cuda.is_available() else None"
echo ""

SCRIPT_DIR="/path/to/repo/0508/CRCDDoS2022/Detector/Bert-based/CRCDDoS2022_DistilBERTSE"
cd "$SCRIPT_DIR/src"
export PYTHONPATH="$PWD:$PYTHONPATH"
python -u main.py

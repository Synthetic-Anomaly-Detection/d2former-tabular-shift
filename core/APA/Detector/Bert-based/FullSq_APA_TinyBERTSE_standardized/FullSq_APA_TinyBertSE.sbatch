#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=FullSq_APA_TinyBertSE
#SBATCH --output=logs/FullSq_APA_TinyBertSE_%j.out
#SBATCH --error=logs/FullSq_APA_TinyBertSE_%j.err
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

# Resolve the project directory from the submission directory (stable under SLURM).
# Support both submission from the project root and from the repository root.
if [ -f "$SLURM_SUBMIT_DIR/FullSq_APA_TinyBertSE.sbatch" ] && [ -d "$SLURM_SUBMIT_DIR/src" ]; then
	SCRIPT_DIR="$SLURM_SUBMIT_DIR"
else
	SCRIPT_DIR="$SLURM_SUBMIT_DIR/core/APA/Detector/Bert-based/FullSq_APA_TinyBERTSE"
fi
cd "$SCRIPT_DIR/src"
export PYTHONPATH="$PWD:$PYTHONPATH"

# Regenerate tokenized data inside the job so preprocessing stays in sync with the current code.
rm -f ../tokenized_data/*.pkl
python -u preprocess_tokenize.py

# Step-by-step import diagnostic to catch silent failures
python -u -c "
import sys, traceback, os
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
steps = [
    ('import torch', 'import torch'),
    ('DataLoader', 'from torch.utils.data import DataLoader'),
    ('transformers.optimization', 'from transformers.optimization import get_cosine_schedule_with_warmup, get_linear_schedule_with_warmup'),
    ('preprocess_tokenize', 'from preprocess_tokenize import TokenizedDataset'),
    ('config', 'import config'),
    ('sklearn', 'from sklearn.utils.class_weight import compute_class_weight'),
    ('torch.cuda.amp', 'from torch.cuda.amp import GradScaler, autocast'),
    ('se_distilbert', 'from se_distilbert import DistilBertSEForDDOS'),
    ('train_val', 'import train_val'),
    ('inference', 'import inference'),
]
for name, stmt in steps:
    try:
        exec(stmt)
        print(f'[IMPORT OK] {name}', flush=True)
    except BaseException as e:
        print(f'[IMPORT FAILED] {name}: {type(e).__name__}: {e}', flush=True)
        traceback.print_exc()
        sys.exit(1)
print('ALL IMPORTS OK', flush=True)
" 2>&1

python -u main.py

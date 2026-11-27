#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=smoketest_distilbertse_std
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=01:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512,expandable_segments:True

SCRIPT_DIR="/path/to/repo/0508/APA/Detector/Bert-based/FullSq_APA_DistilBERTSE_standardized"
cd "$SCRIPT_DIR"
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log

cd src
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

rm -f ../tokenized_data/*.pkl
python -u preprocess_tokenize.py
python -u -c "import train_val; train_val.main()"

echo "Done: DistilBERT-SE standardized-protocol smoke test (APA)"

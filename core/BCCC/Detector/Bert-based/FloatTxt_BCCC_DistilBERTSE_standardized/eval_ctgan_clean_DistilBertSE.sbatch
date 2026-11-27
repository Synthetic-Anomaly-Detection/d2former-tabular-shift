#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=eval_ctgan_clean_FT_Distil
#SBATCH --output=models/eval_ctgan_clean_%j.out
#SBATCH --error=models/eval_ctgan_clean_%j.err
#SBATCH --time=04:00:00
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

BEST_CHECKPOINT="$SCRIPT_DIR/models/job_16762939/best_model_checkpoint.pt"
EVAL_DIR="$SCRIPT_DIR/models/job_16781610/eval"

if [ ! -f "$BEST_CHECKPOINT" ]; then
    echo "ERROR: Checkpoint not found: $BEST_CHECKPOINT"
    exit 1
fi
if [ ! -d "$EVAL_DIR" ]; then
    echo "ERROR: Eval dir not found: $EVAL_DIR"
    exit 1
fi

echo "Adding ctgan_clean evals to: $EVAL_DIR"

# Remove stale ctgan/ctgan_mf2 metrics (wrong label encoding - all-Benign mapped to 0=Attack)
rm -f "$EVAL_DIR/metrics_synthetic_bccc_ctgan.json"
rm -f "$EVAL_DIR/metrics_synthetic_bccc_ctgan_mf2.json"

python -u ../../run_synthetic_eval.py \
  --src_dir ./src \
  --real_csv ../../../data/BCCC_merged.csv \
  --synthetic_csvs \
    ../../../Generator/CTGAN/output_ctgan_clean/synthetic_bccc_ctgan_clean.csv \
    ../../../Generator/CTGAN/output_ctgan_clean_mf2/synthetic_bccc_ctgan_clean_mf2.csv \
    ../../../Generator/CTGAN/output_ctgan/synthetic_bccc_ctgan.csv \
    ../../../Generator/CTGAN/output_ctgan_mf2/synthetic_bccc_ctgan_mf2.csv \
  --checkpoint "$BEST_CHECKPOINT" \
  --output_dir "$EVAL_DIR" \
  --label_map "Attack:0,Benign:1,Suspicious:2" \
  --batch_size 128

echo ""
echo "=== Supplementary Eval Complete ==="
echo "Results: $EVAL_DIR"

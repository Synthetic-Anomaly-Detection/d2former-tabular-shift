#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=final_eval_APA_DistilBERT
#SBATCH --output=models/final_eval_%j.out
#SBATCH --error=models/final_eval_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

set -e
set -x

export PATH="/path/to/env/bin:$PATH"

export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512,expandable_segments:True
export CUDA_LAUNCH_BLOCKING=0
export TORCH_CUDNN_V8_API_ENABLED=1
export PYTORCH_DISABLE_TORCH_LOAD_SECURITY_CHECK=1
export TOKENIZERS_PARALLELISM=false

echo "=== GPU Information ==="
nvidia-smi
echo ""

SCRIPT_DIR="$(pwd)"
BEST_CHECKPOINT=$(find "$SCRIPT_DIR/models" -path "*/best_model_checkpoint.pt" | sort | tail -1)
CHECKPOINT_KIND="best_model_checkpoint.pt"

if [ -z "$BEST_CHECKPOINT" ]; then
    BEST_CHECKPOINT=$(find "$SCRIPT_DIR/models" -path "*/distilbert_ddos_best/pytorch_model.bin" | sort | tail -1)
    CHECKPOINT_KIND="distilbert_ddos_best/pytorch_model.bin"
fi

if [ -z "$BEST_CHECKPOINT" ]; then
    BEST_CHECKPOINT=$(find "$SCRIPT_DIR/models" -path "*/distilbert_ddos_final/pytorch_model.bin" | sort | tail -1)
    CHECKPOINT_KIND="distilbert_ddos_final/pytorch_model.bin"
    if [ -n "$BEST_CHECKPOINT" ]; then
        echo "WARNING: No validation-best checkpoint found; using final model fallback: $BEST_CHECKPOINT"
    fi
fi

if [ -z "$BEST_CHECKPOINT" ]; then
    echo "ERROR: No trained detector checkpoint found in $SCRIPT_DIR/models"
    echo "Expected best_model_checkpoint.pt or distilbert_ddos_best/pytorch_model.bin"
    exit 1
fi

echo "Found checkpoint ($CHECKPOINT_KIND): $BEST_CHECKPOINT"
echo ""

echo "=== Running Synthetic Evaluation ==="
mkdir -p models/job_${SLURM_JOB_ID}/synthetic_eval

python -u ../../run_synthetic_eval.py \
  --src_dir ./src \
  --real_csv ../data/APA-DDoS-Dataset.csv \
  --synthetic_csvs ../../../Generator/CTGAN/output_ctgan/synthetic_apa_ctgan.csv \
                   ../../../Generator/TabbyFlow-OT/output_tabbyflow/synthetic_apa_tabbyflow.csv \
                   ../../../Generator/TabDDPM/output_tabddpm/synthetic_apa_tabddpm.csv \
                   ../../../Generator/TabDiff/output_tabdiff/synthetic_apa_tabdiff.csv \
                   ../../../Generator/TabSyn/output_tabsyn/synthetic_apa_tabsyn.csv \
                   ../../../Generator/CTGAN/output_ctgan_mf2/synthetic_apa_ctgan_mf2.csv \
                   ../../../Generator/TabbyFlow-OT/output_tabbyflow_mf2/synthetic_apa_tabbyflow_mf2.csv \
                   ../../../Generator/TabDDPM/output_tabddpm_mf2/synthetic_apa_tabddpm_mf2.csv \
                   ../../../Generator/TabDiff/output_tabdiff_mf2/synthetic_apa_tabdiff_mf2.csv \
                   ../../../Generator/TabSyn/output_tabsyn_mf2/synthetic_apa_tabsyn_mf2.csv \
  --checkpoint "$BEST_CHECKPOINT" \
  --output_dir models/job_${SLURM_JOB_ID}/synthetic_eval \
  --batch_size 16

echo ""
echo "=== Evaluation Complete ==="
echo "Results: models/job_${SLURM_JOB_ID}/synthetic_eval/"

#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=final_eval_SDN_TinyBERT
#SBATCH --chdir=/path/to/repo/0508/SDN/Detector/Bert-based/FullSeq_SDN_TinyBERTSE
#SBATCH --output=models/final_eval_%j.out
#SBATCH --error=models/final_eval_%j.err
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1

set -e
set -x

SCRIPT_DIR="/path/to/repo/0508/SDN/Detector/Bert-based/FullSeq_SDN_TinyBERTSE"
cd "$SCRIPT_DIR"

export PATH="/path/to/env/bin:$PATH"

export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512,expandable_segments:True
export CUDA_LAUNCH_BLOCKING=0
export TORCH_CUDNN_V8_API_ENABLED=1
export PYTORCH_DISABLE_TORCH_LOAD_SECURITY_CHECK=1
export TOKENIZERS_PARALLELISM=false

echo "=== GPU Information ==="
nvidia-smi
echo ""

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
    echo "Expected best_model_checkpoint.pt, distilbert_ddos_best/pytorch_model.bin, or distilbert_ddos_final/pytorch_model.bin"
    echo "Run the training job first: sbatch $SCRIPT_DIR/FullSeq_SDN_TinyBERTSE.sbatch"
    exit 1
fi

echo "Found checkpoint ($CHECKPOINT_KIND): $BEST_CHECKPOINT"
echo ""

echo "=== Running Real Data Evaluation ==="
mkdir -p models/job_${SLURM_JOB_ID}/eval

python -u ../../run_synthetic_eval.py \
  --src_dir ./src \
  --real_csv ../data/dataset_sdn.csv \
    --synthetic_csvs ../../../Generator/CTGAN/output_ctgan/synthetic_sdn_ctgan.csv \
                                     ../../../Generator/TabbyFlow-OT/output_tabbyflow/synthetic_sdn_tabbyflow.csv \
                                     ../../../Generator/TabDDPM/output_tabddpm/synthetic_sdn_tabddpm.csv \
                                     ../../../Generator/TabDiff/output_tabdiff/synthetic_sdn_tabdiff.csv \
                                     ../../../Generator/TabSyn/output_tabsyn/synthetic_sdn_tabsyn.csv \
                                     ../../../Generator/CTGAN/output_ctgan_mf2/synthetic_sdn_ctgan_mf2.csv \
                                     ../../../Generator/TabDDPM/output_tabddpm_mf2/synthetic_sdn_tabddpm_mf2.csv \
                                     ../../../Generator/TabDiff/output_tabdiff_mf2/synthetic_sdn_tabdiff_mf2.csv \
                                     ../../../Generator/TabSyn/output_tabsyn_mf2/synthetic_sdn_tabsyn_mf2.csv \
                                     ../../../Generator/TabbyFlow-OT/output_tabbyflow_mf2/synthetic_sdn_tabbyflow_mf2.csv \
  --checkpoint "$BEST_CHECKPOINT" \
  --output_dir models/job_${SLURM_JOB_ID}/eval \
  --label_map "Attack:1,Benign:0" \
  --batch_size 16

echo ""
echo "=== Evaluation Complete ==="
echo "Results: models/job_${SLURM_JOB_ID}/eval/"

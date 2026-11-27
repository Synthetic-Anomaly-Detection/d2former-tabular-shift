#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=std_bert_array
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --array=0-3%1
#SBATCH --time=40:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --gres=gpu:1

# NOT SUBMITTED. Staged for review only.
#
# %1 guarantees these 4 tasks never run concurrently with EACH OTHER.
# It does NOT, by itself, guarantee no overlap with jobs outside this
# array (e.g. the other session's ablation array) -- that is enforced by
# NOT submitting this script until `squeue -u $USER` shows zero abl_d2f_*
# jobs, per the standing "at most one concurrent GPU task across the
# user's entire workload" rule. See the submission command at the end of
# this file's companion report.
#
# Task 0: APA          plain-DistilBERT  train -> guard -> eval
# Task 1: CICDDoS2019  plain-DistilBERT  train -> guard -> eval
# Task 2: CRCDDoS2022  plain-DistilBERT  train -> guard -> eval
# Task 3: CICDDoS2019  TinyBERT-6L       guard -> eval only (checkpoint exists: job 17448943)
#
# A failure in one task preserves that task's logs/artifacts and does NOT
# mark that cell as promoted to STANDARDIZED_COMPLETE (guarded by the
# separate CPU-only collector, not by this script).

set -uo pipefail   # NOTE: no -e -- a failed task must not abort the array; each
                    # task's own internal steps use explicit exit-code checks below
                    # so partial failure is caught and reported, not silently ignored.

module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512,expandable_segments:True

BASE=/path/to/repo/core
DRIVER=$BASE/_shared_split_src/run_bert_synthetic_eval_standardized.py

fail_task () {
    echo "TASK $SLURM_ARRAY_TASK_ID FAILED at step: $1" >&2
    exit 1
}

case "$SLURM_ARRAY_TASK_ID" in

0)  # ---- APA plain-DistilBERT ----
    NAME="APA plain-DistilBERT"
    DIR=$BASE/APA/Detector/Bert-based/FullSq_APA_DistilBERT_plain_standardized
    mkdir -p "$DIR/logs/job_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exec 1>"$DIR/logs/job_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}/stdout.log" \
         2>"$DIR/logs/job_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}/stderr.log"
    echo "=== $NAME: train ==="
    cd "$DIR/src" && export PYTHONPATH="$PWD:${PYTHONPATH:-}"
    grep -q '^MODEL_NAME = "distilbert-base-uncased"$' config.py || fail_task "config guard: MODEL_NAME not plain distilbert-base-uncased"
    python -u preprocess_tokenize.py || fail_task "preprocess"
    python -u -c "import train_val; train_val.main()" || fail_task "train_val.main()"
    CKPT="$DIR/models/job_${SLURM_JOB_ID}/best_model_checkpoint.pt"
    [ -f "$CKPT" ] || fail_task "checkpoint not found after training: $CKPT"
    python -c "import torch; d=torch.load('$CKPT',map_location='cpu',weights_only=False); assert d.get('training_config',{}).get('selection_metric','val_balanced_accuracy')=='val_balanced_accuracy' or 'best_val_bal_acc' in d, 'selection-metric guard failed'" || fail_task "selection-metric guard"
    echo "=== $NAME: eval ==="
    mkdir -p "$DIR/final_eval_bert_standardized"
    python -u "$DRIVER" \
      --dataset APA --src_dir "$DIR/src" --checkpoint "$CKPT" \
      --synthetic_csvs $BASE/_shared_split_src/trts_eval_subsets/APA/ctgan.csv $BASE/_shared_split_src/trts_eval_subsets/APA/tabddpm.csv $BASE/_shared_split_src/trts_eval_subsets/APA/tabdiff.csv $BASE/_shared_split_src/trts_eval_subsets/APA/tabsyn.csv $BASE/_shared_split_src/trts_eval_subsets/APA/tabbyflow.csv \
      --output_dir "$DIR/final_eval_bert_standardized" --batch_size 64 || fail_task "eval"
    echo "Done: $NAME"
    ;;

1)  # ---- CICDDoS2019 plain-DistilBERT ----
    NAME="CICDDoS2019 plain-DistilBERT"
    DIR=$BASE/CICDDoS2019/Detector/Bert-based/CIC_DistilBERT_plain_standardized
    mkdir -p "$DIR/logs/job_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exec 1>"$DIR/logs/job_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}/stdout.log" \
         2>"$DIR/logs/job_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}/stderr.log"
    echo "=== $NAME: train ==="
    cd "$DIR/src" && export PYTHONPATH="$PWD:${PYTHONPATH:-}"
    grep -q '^MODEL_NAME = "distilbert-base-uncased"$' config.py || fail_task "config guard: MODEL_NAME not plain distilbert-base-uncased"
    grep -q "def print_confusion_matrix" train_val.py && grep -q "n_rows, n_cols = conf_matrix.shape" train_val.py || fail_task "confusion-matrix fix guard: the job_17440094 IndexError fix is not present in this copy"
    python -u preprocess_tokenize.py || fail_task "preprocess"
    python -u -c "import train_val; train_val.main()" || fail_task "train_val.main()"
    CKPT="$DIR/models/job_${SLURM_JOB_ID}/best_model_checkpoint.pt"
    [ -f "$CKPT" ] || fail_task "checkpoint not found after training: $CKPT"
    echo "=== $NAME: eval ==="
    mkdir -p "$DIR/final_eval_bert_standardized"
    python -u "$DRIVER" \
      --dataset CICDDoS2019 --src_dir "$DIR/src" --checkpoint "$CKPT" \
      --synthetic_csvs $BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabddpm.csv $BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabdiff.csv $BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabsyn.csv $BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabbyflow.csv \
      --output_dir "$DIR/final_eval_bert_standardized" --batch_size 64 || fail_task "eval"
    echo "Done: $NAME (CTGAN intentionally excluded: missing UDP/UDPLag classes)"
    ;;

2)  # ---- CRCDDoS2022 plain-DistilBERT ----
    NAME="CRCDDoS2022 plain-DistilBERT"
    DIR=$BASE/CRCDDoS2022/Detector/Bert-based/CRCDDoS2022_DistilBERT_plain_standardized
    mkdir -p "$DIR/logs/job_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exec 1>"$DIR/logs/job_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}/stdout.log" \
         2>"$DIR/logs/job_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}/stderr.log"
    echo "=== $NAME: train ==="
    cd "$DIR/src" && export PYTHONPATH="$PWD:${PYTHONPATH:-}"
    grep -q '^MODEL_NAME = "distilbert-base-uncased"$' config.py || fail_task "config guard: MODEL_NAME not plain distilbert-base-uncased"
    python -u preprocess_tokenize.py || fail_task "preprocess"
    python -u -c "import train_val; train_val.main()" || fail_task "train_val.main()"
    CKPT="$DIR/models/job_${SLURM_JOB_ID}/best_model_checkpoint.pt"
    [ -f "$CKPT" ] || fail_task "checkpoint not found after training: $CKPT"
    echo "=== $NAME: eval ==="
    mkdir -p "$DIR/final_eval_bert_standardized"
    python -u "$DRIVER" \
      --dataset CRCDDoS2022 --src_dir "$DIR/src" --checkpoint "$CKPT" \
      --synthetic_csvs $BASE/_shared_split_src/trts_eval_subsets/CRCDDoS2022/ctgan.csv $BASE/_shared_split_src/trts_eval_subsets/CRCDDoS2022/tabddpm.csv $BASE/_shared_split_src/trts_eval_subsets/CRCDDoS2022/tabdiff.csv $BASE/_shared_split_src/trts_eval_subsets/CRCDDoS2022/tabsyn.csv $BASE/_shared_split_src/trts_eval_subsets/CRCDDoS2022/tabbyflow.csv \
      --output_dir "$DIR/final_eval_bert_standardized" --batch_size 64 || fail_task "eval"
    echo "Done: $NAME"
    ;;

3)  # ---- CICDDoS2019 TinyBERT-6L: eval only (checkpoint already exists) ----
    NAME="CICDDoS2019 TinyBERT-6L (eval only)"
    DIR=$BASE/CICDDoS2019/Detector/Bert-based/CIC_TinyBERTSE_standardized
    mkdir -p "$DIR/logs/job_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exec 1>"$DIR/logs/job_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}/stdout.log" \
         2>"$DIR/logs/job_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}/stderr.log"
    CKPT="$DIR/models/job_17448943/best_model_checkpoint.pt"
    [ -f "$CKPT" ] || fail_task "expected checkpoint missing: $CKPT"
    echo "=== $NAME: eval ==="
    mkdir -p "$DIR/final_eval_bert_standardized"
    python -u "$DRIVER" \
      --dataset CICDDoS2019 --src_dir "$DIR/src" --checkpoint "$CKPT" \
      --synthetic_csvs $BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabddpm.csv $BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabdiff.csv $BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabsyn.csv $BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabbyflow.csv \
      --output_dir "$DIR/final_eval_bert_standardized" --batch_size 64 || fail_task "eval"
    echo "Done: $NAME (CTGAN intentionally excluded: missing UDP/UDPLag classes)"
    ;;

*) echo "Unknown SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID" >&2; exit 2 ;;
esac

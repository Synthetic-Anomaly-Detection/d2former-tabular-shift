#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=std_bert_array
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --array=0-7%1
#SBATCH --time=72:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=192G
#SBATCH --gres=gpu:1

# APPROVED. Auto-submitted once `squeue -u $USER` shows zero abl_d2f_*
# jobs (see watcher). Replaces every earlier array version.
#
# Tasks 0-2: plain-DistilBERT train+eval (APA, CIC, CRC).
# Tasks 3-7: TinySEED (official TinyBERT+SE, repo commit 97786c9a, HF
#            revision 8b6152f3) train+eval (APA, SDN, CIC, CRC, BCCC).
#
# BCCC TinySEED (task 7) uses a REPAIRED loader, not pristine upstream
# code -- see BCCC_TinySEED_standardized/PROVENANCE_BCCC_REPAIR.md. The
# pristine LongSeqtext_BCCC_TinyBERTSE code (verified directly from the
# cloned repo, unmodified) silently fails to load pretrained TinyBERT
# weights when EXPAND_POSITIONAL_EMBEDDINGS=True is combined with a
# BERT-architecture backbone name: DistilBertConfig.from_pretrained(name)
# + AutoModel.from_pretrained(name, config=model_config,
# ignore_mismatched_sizes=True) discards ALL transformer-layer weights
# (confirmed by direct tensor comparison against a freshly-loaded
# reference: word_embeddings do NOT match pretrained). The repair (this
# directory's se_distilbert.py, patched) loads the pinned backbone
# normally via plain AutoModel.from_pretrained(name, revision=...), then
# expands ONLY the positional embedding table (512->1400) in place using
# upstream's own stated policy (rows 0-511 exact, rows 512-1399 via
# position % 512) -- verified by 14/14 mandatory repair tests
# (test_bccc_repair.py), including tensor-identity of every non-positional
# parameter against the pinned checkpoint and a bit-identical
# save/reload round trip.
#
# LongSeqtext_BCCC_TinyBERTSE is used here as our PRE-REGISTERED
# standardized 6L+SE TinySEED configuration for BCCC (it preserves the
# same TinyBERT_General_6L_768D backbone as the other 4 datasets' official
# branches) -- NOT asserted to be the authors' own canonical BCCC choice
# or an exact reproduction of their reported result.
#
# %1 -> tasks never run concurrently with each other. Submission is
# gated on `squeue -u $USER` showing zero abl_d2f_* jobs (enforced by the
# watcher process, not by this script).
#
# Resumability: tasks 5 (CIC TinySEED) and 7 (BCCC TinySEED) save a
# job-ID-independent "latest" checkpoint every epoch to
# models/resume_state/latest_checkpoint.pt (model+optimizer+scheduler
# state, current best-val tracking) and auto-detect + resume from it on
# a fresh invocation, without altering best_model_checkpoint.pt's
# val-BA-driven selection. If a task times out at 72h, resubmitting the
# SAME array task index (`sbatch --array=5` or `--array=7` on this same
# script) continues from the last completed epoch rather than restarting.

set -uo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512,expandable_segments:True

BASE=/path/to/repo/0508
DRIVER=$BASE/_shared_split_src/run_bert_synthetic_eval_standardized.py

fail_task () { echo "TASK $SLURM_ARRAY_TASK_ID FAILED at step: $1" >&2; exit 1; }

run_train_eval () {
    # $1=NAME $2=DIR $3=DATASET $4=EXPECTED_MODEL_NAME_LINE_PREFIX $5=SYNTH_CSV_LIST
    NAME="$1"; DIR="$2"; DATASET="$3"; GUARD="$4"; SYNTH="$5"
    mkdir -p "$DIR/logs/job_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
    exec 1>"$DIR/logs/job_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}/stdout.log" \
         2>"$DIR/logs/job_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}/stderr.log"
    echo "=== $NAME: train ==="
    cd "$DIR/src" && export PYTHONPATH="$PWD:${PYTHONPATH:-}"
    grep -q "$GUARD" config.py || fail_task "config guard failed: expected '$GUARD' in config.py"
    python -u preprocess_tokenize.py || fail_task "preprocess"
    python -u -c "import train_val; train_val.main()" || fail_task "train_val.main()"
    # Checkpoint location depends on the dataset's config.MODEL_SAVE_DIR
    # convention: most use models/job_<SLURM_JOB_ID>/, but some (e.g. APA
    # TinySEED) hard-code models/latest/. Check both.
    CKPT="$DIR/models/job_${SLURM_JOB_ID}/best_model_checkpoint.pt"
    [ -f "$CKPT" ] || CKPT="$DIR/models/latest/best_model_checkpoint.pt"
    [ -f "$CKPT" ] || fail_task "checkpoint not found after training (checked models/job_${SLURM_JOB_ID}/ and models/latest/)"
    echo "=== $NAME: eval ==="
    mkdir -p "$DIR/final_eval_bert_standardized"
    python -u "$DRIVER" --dataset "$DATASET" --src_dir "$DIR/src" --checkpoint "$CKPT" \
      --synthetic_csvs $SYNTH \
      --output_dir "$DIR/final_eval_bert_standardized" --batch_size 64 || fail_task "eval"
    echo "Done: $NAME"
}

case "$SLURM_ARRAY_TASK_ID" in

0) run_train_eval "APA plain-DistilBERT" \
   "$BASE/APA/Detector/Bert-based/FullSq_APA_DistilBERT_plain_standardized" \
   "APA" 'MODEL_NAME = "distilbert-base-uncased"' \
   "$BASE/_shared_split_src/trts_eval_subsets/APA/ctgan.csv $BASE/_shared_split_src/trts_eval_subsets/APA/tabddpm.csv $BASE/_shared_split_src/trts_eval_subsets/APA/tabdiff.csv $BASE/_shared_split_src/trts_eval_subsets/APA/tabsyn.csv $BASE/_shared_split_src/trts_eval_subsets/APA/tabbyflow.csv" ;;

1) run_train_eval "CICDDoS2019 plain-DistilBERT" \
   "$BASE/CICDDoS2019/Detector/Bert-based/CIC_DistilBERT_plain_standardized" \
   "CICDDoS2019" 'MODEL_NAME = "distilbert-base-uncased"' \
   "$BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabddpm.csv $BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabdiff.csv $BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabsyn.csv $BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabbyflow.csv" ;;

2) run_train_eval "CRCDDoS2022 plain-DistilBERT" \
   "$BASE/CRCDDoS2022/Detector/Bert-based/CRCDDoS2022_DistilBERT_plain_standardized" \
   "CRCDDoS2022" 'MODEL_NAME = "distilbert-base-uncased"' \
   "$BASE/_shared_split_src/trts_eval_subsets/CRCDDoS2022/ctgan.csv $BASE/_shared_split_src/trts_eval_subsets/CRCDDoS2022/tabddpm.csv $BASE/_shared_split_src/trts_eval_subsets/CRCDDoS2022/tabdiff.csv $BASE/_shared_split_src/trts_eval_subsets/CRCDDoS2022/tabsyn.csv $BASE/_shared_split_src/trts_eval_subsets/CRCDDoS2022/tabbyflow.csv" ;;

3) run_train_eval "APA TinySEED" \
   "$BASE/APA/Detector/Bert-based/FullSq_APA_TinySEED_standardized" \
   "APA" 'MODEL_NAME = "huawei-noah/TinyBERT_General_6L_768D"' \
   "$BASE/_shared_split_src/trts_eval_subsets/APA/ctgan.csv $BASE/_shared_split_src/trts_eval_subsets/APA/tabddpm.csv $BASE/_shared_split_src/trts_eval_subsets/APA/tabdiff.csv $BASE/_shared_split_src/trts_eval_subsets/APA/tabsyn.csv $BASE/_shared_split_src/trts_eval_subsets/APA/tabbyflow.csv" ;;

4) run_train_eval "SDN TinySEED" \
   "$BASE/SDN/Detector/Bert-based/FullSeq_SDN_TinySEED_standardized" \
   "SDN" 'MODEL_NAME = "huawei-noah/TinyBERT_General_6L_768D"' \
   "$BASE/_shared_split_src/trts_eval_subsets/SDN/ctgan.csv $BASE/_shared_split_src/trts_eval_subsets/SDN/tabddpm.csv $BASE/_shared_split_src/trts_eval_subsets/SDN/tabdiff.csv $BASE/_shared_split_src/trts_eval_subsets/SDN/tabsyn.csv $BASE/_shared_split_src/trts_eval_subsets/SDN/tabbyflow.csv" ;;

5) run_train_eval "CICDDoS2019 TinySEED" \
   "$BASE/CICDDoS2019/Detector/Bert-based/CIC_TinySEED_standardized" \
   "CICDDoS2019" 'MODEL_NAME = "huawei-noah/TinyBERT_General_6L_768D"' \
   "$BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019/ctgan.csv $BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabddpm.csv $BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabdiff.csv $BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabsyn.csv $BASE/_shared_split_src/trts_eval_subsets/CICDDoS2019/tabbyflow.csv" ;;

6) run_train_eval "CRCDDoS2022 TinySEED" \
   "$BASE/CRCDDoS2022/Detector/Bert-based/CRCDDoS2022_TinySEED_standardized" \
   "CRCDDoS2022" 'MODEL_NAME = "huawei-noah/TinyBERT_General_6L_768D"' \
   "$BASE/_shared_split_src/trts_eval_subsets/CRCDDoS2022/ctgan.csv $BASE/_shared_split_src/trts_eval_subsets/CRCDDoS2022/tabddpm.csv $BASE/_shared_split_src/trts_eval_subsets/CRCDDoS2022/tabdiff.csv $BASE/_shared_split_src/trts_eval_subsets/CRCDDoS2022/tabsyn.csv $BASE/_shared_split_src/trts_eval_subsets/CRCDDoS2022/tabbyflow.csv" ;;

7) run_train_eval "BCCC TinySEED (repaired loader)" \
   "$BASE/BCCC/Detector/Bert-based/BCCC_TinySEED_standardized" \
   "BCCC" 'MODEL_NAME = "huawei-noah/TinyBERT_General_6L_768D"' \
   "$BASE/_shared_split_src/trts_eval_subsets/BCCC/ctgan.csv $BASE/_shared_split_src/trts_eval_subsets/BCCC/tabddpm.csv $BASE/_shared_split_src/trts_eval_subsets/BCCC/tabdiff.csv $BASE/_shared_split_src/trts_eval_subsets/BCCC/tabsyn.csv $BASE/_shared_split_src/trts_eval_subsets/BCCC/tabbyflow.csv" ;;

*) echo "Unknown SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID" >&2; exit 2 ;;
esac

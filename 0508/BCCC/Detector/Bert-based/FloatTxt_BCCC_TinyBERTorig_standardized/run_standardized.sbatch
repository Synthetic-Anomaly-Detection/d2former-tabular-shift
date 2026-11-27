#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=std_bccc_tinybertorig
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1

# PILOT: TinyBERT-orig = original (SE, no IFA, no RMT) TinyBERT-6L+SE architecture,
# byte-identical to TinySEED-lab/TinySEED-TinyBERT's se_distilbert.py
# (md5 f2773d9066f5af5d510cb4086eed52fa), trained under the CURRENT
# standardized manifest/checkpoint-selection protocol. See PROVENANCE.md in
# this directory for full details. Does not modify or compete with job
# 17448943 (separate job, separate GPU allocation request).

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512,expandable_segments:True

SCRIPT_DIR="/path/to/repo/0508/BCCC/Detector/Bert-based/FloatTxt_BCCC_TinyBERTorig_standardized"
cd "$SCRIPT_DIR"
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log

cd src
export PYTHONPATH="$PWD:${PYTHONPATH:-}"

# NOTE: unlike the standardized DistilBERTSE run_standardized.sbatch, this
# does NOT `rm -f ../tokenized_data/*.pkl` first -- the tokenized_data/ dir
# was seeded by copying FloatTxt_BCCC_DistilBERTSE_standardized's cache
# (verified byte-identical token IDs: TinyBERT_General_6L_768D and
# distilbert-base-uncased share the exact same 30522-token bert-base-uncased
# vocab, confirmed by direct AutoTokenizer comparison). preprocess_tokenize.py
# detects the existing cache and loads it rather than re-tokenizing 700K rows.
python -u preprocess_tokenize.py
python -u -c "import train_val; train_val.main()"

echo "Done: TinyBERT-orig (original SE architecture) standardized (BCCC)"

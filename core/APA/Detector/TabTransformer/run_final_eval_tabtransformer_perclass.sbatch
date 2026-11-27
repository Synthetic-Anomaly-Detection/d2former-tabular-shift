#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=eval_tabt_apa_pc
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"

cd "/path/to/repo/core/APA/Detector/TabTransformer"
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log

mkdir -p final_eval_tabtransformer_perclass

python /path/to/repo/core/_shared_detector_src/final_eval_tabtransformer.py \
  --model_dir output_tabtransformer \
  --real /path/to/repo/core/APA/data/APA-DDoS-Dataset.csv \
  --synthetic \
    ../../Generator/CTGAN/output_perclass/synthetic_apa_ctgan_perclass.csv \
    ../../Generator/TabDDPM/output_perclass/synthetic_apa_tabddpm_perclass.csv \
    ../../Generator/TabSyn/output_perclass/synthetic_apa_tabsyn_perclass.csv \
    ../../Generator/TabDiff/output_perclass/synthetic_apa_tabdiff_perclass.csv \
    ../../Generator/TabbyFlow-OT/output_perclass/synthetic_apa_tabbyflow_perclass.csv \
  --output final_eval_tabtransformer_perclass

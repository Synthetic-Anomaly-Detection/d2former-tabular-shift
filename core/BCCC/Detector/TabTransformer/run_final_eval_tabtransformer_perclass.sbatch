#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=eval_tab_bccc_pc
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

cd "/path/to/repo/core/BCCC/Detector/TabTransformer"
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log

mkdir -p final_eval_tabtransformer_perclass

ROOT=/path/to/repo/core
python $ROOT/_shared_detector_src/final_eval_tabtransformer.py \
  --model_dir output_tabtransformer \
  --real $ROOT/BCCC/data/BCCC_merged.csv \
  --synthetic \
    $ROOT/BCCC/Generator/CTGAN/output_ctgan_perclass/synthetic_bccc_ctgan_perclass.csv \
    $ROOT/BCCC/Generator/TabDDPM/output_tabddpm_perclass/synthetic_bccc_tabddpm_perclass.csv \
    $ROOT/BCCC/Generator/TabSyn/output_tabsyn_perclass/synthetic_bccc_tabsyn_perclass.csv \
    $ROOT/BCCC/Generator/TabDiff/output_tabdiff_perclass/synthetic_bccc_tabdiff_perclass.csv \
    $ROOT/BCCC/Generator/TabbyFlow-OT/output_tabbyflow_perclass/synthetic_bccc_tabbyflow_perclass.csv \
  --output final_eval_tabtransformer_perclass

echo "Done: BCCC TabTransformer perclass eval"

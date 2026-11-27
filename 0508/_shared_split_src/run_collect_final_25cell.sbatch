#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=std_25cell_collect
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=00:15:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
# NOTE: no --gres=gpu -- CPU-only, as required.

# NOT SUBMITTED. Must be submitted with:
#   sbatch --dependency=afterok:<ARRAY_JOBID> run_collect_final_25cell.sbatch
# (afterok on the array job ID waits for ALL 4 tasks to exit 0 -- if any
# task fails, this collector is never even launched by SLURM, and no
# partial/incomplete table can be produced.)

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"

BASE=/path/to/repo/0508
mkdir -p "$BASE/_shared_split_src/logs/job_${SLURM_JOB_ID}"
exec 1>"$BASE/_shared_split_src/logs/job_${SLURM_JOB_ID}/stdout.log" \
     2>"$BASE/_shared_split_src/logs/job_${SLURM_JOB_ID}/stderr.log"

python -u "$BASE/_shared_split_src/collect_final_25cell_table.py"

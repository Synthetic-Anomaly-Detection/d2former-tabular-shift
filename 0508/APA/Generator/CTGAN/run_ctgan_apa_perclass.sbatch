#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=ctga_apa_pc
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"

cd "/path/to/repo/0508/APA/Generator/CTGAN"
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log

mkdir -p output_perclass

python /path/to/repo/0508/_shared_generator_src/ctgan_perclass.py  --data /path/to/repo/0508/APA/data/APA-DDoS-Dataset.csv  --output /path/to/repo/0508/APA/Generator/CTGAN/output_perclass/synthetic_apa_ctgan_perclass.csv  --multiply_factor 1.0  --epochs 300 --batch_size 500 --no_sdv  --max_rows_per_class 30000

echo "Done: CTGAN per-class for APA"

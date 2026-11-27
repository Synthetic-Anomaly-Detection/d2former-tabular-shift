#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=prov_benign
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
set -uo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
P=/path/to/repo/extended/fix_generation/pilot
exec 1>$P/benign_provenance_${SLURM_JOB_ID}.out 2>$P/benign_provenance_${SLURM_JOB_ID}.err
python -u $P/benign_aware_provenance.py APA
python -u $P/benign_aware_provenance.py BCCC
echo done

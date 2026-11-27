#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=data_audit
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --gres=gpu:1
# Usage: sbatch --export=ALL,SUBSET_ROOT=<dir>,TAG=<name> run_audit.sbatch
set -uo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
H=/path/to/repo/extended/experiments/audit
mkdir -p $H/results; exec 1>$H/results/audit_${TAG}.out 2>$H/results/audit_${TAG}.err
python -u $H/data_audit.py --subset_root $SUBSET_ROOT --tag $TAG
echo done

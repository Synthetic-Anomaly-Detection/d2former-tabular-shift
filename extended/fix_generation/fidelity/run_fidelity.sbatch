#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=fidelity_fix
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --gres=gpu:1
#SBATCH --array=0-2
# 0: Fig. 2 + Table 8 metrics (W1, PCD, AUROC, TSTR) on the FIXED generated data (run_verification.py, unchanged logic)
# 1: class-conditional / prior-matched fidelity, FIXED data
# 2: class-conditional / prior-matched fidelity, ORIGINAL (paper) data
set -uo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
H=/path/to/repo/extended/fix_generation/fidelity
cd $H
exec 1>$H/results/task${SLURM_ARRAY_TASK_ID}_${SLURM_ARRAY_JOB_ID}.out 2>$H/results/task${SLURM_ARRAY_TASK_ID}_${SLURM_ARRAY_JOB_ID}.err
case $SLURM_ARRAY_TASK_ID in
  0) python -u run_verification.py ;;
  1) python -u fidelity_extended.py --variant fixed ;;
  2) python -u fidelity_extended.py --variant original ;;
esac
echo done

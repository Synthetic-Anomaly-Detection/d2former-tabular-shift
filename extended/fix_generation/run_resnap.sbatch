#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=resnap
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --gres=gpu:1
# Re-apply TabDDPM snapping (now also integer rounding of high-cardinality integer features),
# then re-run every evaluation that already consumed the fixed subsets.
set -euo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
REPO=/path/to/repo
FIX=$REPO/extended/fix_generation; EXP=$REPO/extended/experiments; SUB=$FIX/trts_eval_subsets_fixed
exec 1>$FIX/resnap_${SLURM_JOB_ID}.out 2>$FIX/resnap_${SLURM_JOB_ID}.err
python -u $FIX/snap_tabddpm.py --subset_root $SUB
cd $FIX && sbatch --export=ALL,SUBSET_TAG=fixed,SUBSET_ROOT=$SUB run_trts_reeval.sbatch
cd $EXP/xgb && sbatch --export=ALL,SUBSET_ROOT=$SUB,TAG=fixed_subsets run_xgb.sbatch
cd $EXP/audit && sbatch --export=ALL,SUBSET_ROOT=$SUB,TAG=fixed run_audit.sbatch
cd $FIX/fidelity && sbatch --array=0-1 run_fidelity.sbatch
echo done

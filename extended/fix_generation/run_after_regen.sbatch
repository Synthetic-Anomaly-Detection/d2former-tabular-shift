#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=after_regen
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=08:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=256G
#SBATCH --gres=gpu:1
# Runs after run_regen_nocopy.sbatch:
#  1. build fixed TRTS subsets (same common-budget rule, seed 42) -> trts_eval_subsets_fixed/
#  2. snap TabDDPM subset values (A6)
#  3. submit every downstream evaluation on the fixed subsets
set -euo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
REPO=/path/to/repo
FIX=$REPO/extended/fix_generation; EXP=$REPO/extended/experiments
SUB=$FIX/trts_eval_subsets_fixed
exec 1>$FIX/after_regen_${SLURM_JOB_ID}.out 2>$FIX/after_regen_${SLURM_JOB_ID}.err
for f in $FIX/output/{APA,SDN,CICDDoS2019,CRCDDoS2022,BCCC}/{tabdiff,tabsyn}/synthetic_*_nocopy.csv; do
  test -s "$f" || { echo "MISSING $f"; exit 1; }; done
for DS in APA SDN CICDDoS2019 CRCDDoS2022 BCCC; do python -u $FIX/build_subsets_fixed.py --dataset $DS; done
python -u $FIX/snap_tabddpm.py --subset_root $SUB
# budgets: compare with the paper's subsets
python -u - <<'EOF'
import json
for d in ['APA','SDN','CICDDoS2019','CRCDDoS2022','BCCC']:
    o=json.load(open(f'/path/to/repo/0508/_shared_split_src/trts_eval_subsets/{d}/manifest.json'))['common_budget_per_class']
    n=json.load(open(f'/path/to/repo/extended/fix_generation/trts_eval_subsets_fixed/{d}/manifest.json'))['common_budget_per_class']
    print(d,'budget unchanged' if o==n else f'BUDGET CHANGED {o} -> {n}')
EOF
cd $FIX && sbatch --export=ALL,SUBSET_TAG=fixed,SUBSET_ROOT=$SUB run_trts_reeval.sbatch
cd $EXP/xgb && sbatch --export=ALL,SUBSET_ROOT=$SUB,TAG=fixed_subsets run_xgb.sbatch
cd $EXP/audit && sbatch --export=ALL,SUBSET_ROOT=$SUB,TAG=fixed run_audit.sbatch
cd $FIX/fidelity && sbatch --array=0-1 run_fidelity.sbatch
cd $EXP/ablation_seeds && sbatch --dependency=afterany:${ABL_TRAIN_JOB:?} --export=ALL,SUBSET_ROOT=$SUB,TAG=fixed run_ablation_eval.sbatch
echo "all downstream submitted $(date)"

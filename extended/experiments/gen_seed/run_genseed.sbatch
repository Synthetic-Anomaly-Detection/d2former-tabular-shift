#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=gen_seed
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --array=0-7
# DSN: generator-seed variability. Fixed TabDiff/TabSyn (no copying), default budget, generator seeds 43/44,
# SDN + BCCC; same data/args as the main regeneration (seed 42 = fix_generation/output). Then the same subset budget.
set -euo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"; mkdir -p "$MPLCONFIGDIR"
R=/path/to/repo/core
FIX=/path/to/repo/extended/fix_generation
H=/path/to/repo/extended/experiments/gen_seed
DSS=(SDN BCCC); GS=(tabdiff tabsyn); SS=(43 44); I=$SLURM_ARRAY_TASK_ID
DS=${DSS[$((I / 4))]}; G=${GS[$(((I % 4) / 2))]}; S=${SS[$((I % 2))]}; TAG=${G}_gs${S}
case $DS in SDN) DATA=$R/SDN/data/SimplePreprocess_dataset_sdn.csv; EXTRA="" ;; BCCC) DATA=$R/BCCC/data/BCCC_merged.csv; EXTRA="--quantile_match" ;; esac
export GEN_SEED=$S   # read by tabdiff_ddos.py / tabsyn_ddos.py (they otherwise hard-code seed 42)
W=$H/gen/$DS/$TAG; mkdir -p $W $H/subsets/$DS; cd $W
exec 1>$W/log.out 2>$W/log.err
python $FIX/src/perclass_runner.py --data $DATA --output $W/synthetic.csv --multiply_factor 1.0 \
  --generator ${G}_ddos.py --gen_args '--multiply_factor 1.0' --seed $S $EXTRA
python -u $H/make_subset.py $DS $W/synthetic.csv $H/subsets/$DS/$TAG.csv
rm -f $W/synthetic.csv
echo done

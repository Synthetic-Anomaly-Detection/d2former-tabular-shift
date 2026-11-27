#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=fid_sweep
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --array=0-23
# ① controlled fidelity gradient: train-budget sweep of the FIXED TabDiff/TabSyn on SDN, CICDDoS2019, BCCC.
# Levels ~1%, 3%, 10%, 33% of the default budget (TabDiff 300 ep; TabSyn AE 150 / diffusion 250 ep).
# Same data, per-class runner, seed, CIC cap and BCCC quantile-matching as the main regeneration.
set -euo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1 MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"; mkdir -p "$MPLCONFIGDIR"
R=/path/to/repo/0508
FIX=/path/to/repo/extended/fix_generation
H=/path/to/repo/extended/experiments/fidelity_gradient
DSS=(SDN CICDDoS2019 BCCC); GS=(tabdiff tabsyn); I=$SLURM_ARRAY_TASK_ID
DS=${DSS[$((I / 8))]}; G=${GS[$(((I % 8) / 4))]}; L=$((I % 4))
DIFF_EP=(3 10 30 100); SYN_AE=(2 5 15 50); SYN_DF=(3 8 25 83)
if [ $G = tabdiff ]; then GA="--multiply_factor 1.0 --epochs ${DIFF_EP[$L]}"; TAG=${G}_ep${DIFF_EP[$L]}
else GA="--multiply_factor 1.0 --ae_epochs ${SYN_AE[$L]} --diff_epochs ${SYN_DF[$L]}"; TAG=${G}_ae${SYN_AE[$L]}_df${SYN_DF[$L]}; fi
case $DS in
  SDN)         DATA=$R/SDN/data/SimplePreprocess_dataset_sdn.csv; EXTRA="" ;;
  CICDDoS2019) DATA=$R/CICDDoS2019/data/CICDDoS2019_merged.csv;   EXTRA="--max_rows_per_class 30000" ;;
  BCCC)        DATA=$R/BCCC/data/BCCC_merged.csv;                 EXTRA="--quantile_match" ;;
esac
W=$H/gen/$DS/$TAG; mkdir -p $W $H/subsets/$DS; cd $W
exec 1>$W/log.out 2>$W/log.err
echo "ds=$DS gen=$G level=$L tag=$TAG args=$GA"
python $FIX/src/perclass_runner.py --data $DATA --output $W/synthetic.csv --multiply_factor 1.0 \
  --generator ${G}_ddos.py --gen_args "$GA" $EXTRA
python -u $H/make_subset.py $DS $W/synthetic.csv $H/subsets/$DS/$TAG.csv
rm -f $W/synthetic.csv   # full per-class output not needed after subsetting (CIC files are large)
echo done

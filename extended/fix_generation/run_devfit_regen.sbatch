#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=devfit_regen
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --array=0-9
# Regenerate the dev-fit generators used by the provenance experiment (paper Tables 1-2).
# Commands copied from 0508/<DS>/pilot_leakage_free/generators/<G>/run_*_devfit.sbatch.
# Only differences: TabDiff/TabSyn use the patched ./src (no static-feature copying);
# outputs go to ./pilot/<DS>/generators/... (originals were deleted and are not touched).
set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"; mkdir -p "$MPLCONFIGDIR"
R=/path/to/repo/0508
FIX=/path/to/repo/extended/fix_generation
DSS=(APA BCCC); GS=(CTGAN TabDDPM TabDiff TabSyn TabbyFlow-OT)
DS=${DSS[$((SLURM_ARRAY_TASK_ID / 5))]}; G=${GS[$((SLURM_ARRAY_TASK_ID % 5))]}
l=$(echo $DS | tr A-Z a-z); g=$(echo $G | tr A-Z a-z | sed 's/-ot//')
P=$FIX/pilot/$DS; WD=$P/generators/$G; mkdir -p $WD/logs $WD/output_perclass_devfit; cd $WD
exec 1>logs/job_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out 2>logs/job_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err
OUT=$WD/output_perclass_devfit/synthetic_${l}_${g}_devfit_attack_raw.csv
IN=$R/$DS/pilot_leakage_free/splits/${DS}_dev_attack_only.csv
if [ "$DS" = BCCC ]; then CAP="--max_rows_per_class 30000 --quantile_match"; else CAP=""; fi
case $G in
  CTGAN)   EP=300; [ "$DS" = BCCC ] && EP=150
           python $R/_shared_generator_src/ctgan_perclass.py --data $IN --output $OUT --multiply_factor 1.0 \
             --epochs $EP --batch_size 500 --no_sdv $CAP --seed 42 ;;
  TabDDPM) TS=""; [ "$DS" = BCCC ] && TS="--timesteps 1000"
           python $R/_shared_generator_src/tabddpm_perclass.py --data $IN --output $OUT --multiply_factor 1.0 \
             --epochs 300 --batch_size 512 $TS $CAP --seed 42 ;;
  TabDiff|TabSyn)
           python $FIX/src/perclass_runner.py --data $IN --output $OUT --multiply_factor 1.0 \
             --generator ${g}_ddos.py --gen_args '--multiply_factor 1.0' $CAP --seed 42 ;;
  TabbyFlow-OT)
           GA='--multiply_factor 1.0'; [ "$DS" = BCCC ] && GA='--multiply_factor 1.0 --epochs 300 --max_train_rows 100000'
           python $R/_shared_generator_src/perclass_runner.py --data $IN --output $OUT --multiply_factor 1.0 \
             --generator tabbyflow_ot_ddos.py --gen_args "$GA" $CAP --seed 42 ;;
esac
echo "done $(date)"

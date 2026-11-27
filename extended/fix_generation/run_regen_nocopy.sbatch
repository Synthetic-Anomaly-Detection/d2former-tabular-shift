#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=regen_nocopy
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --array=0-9
#
# Regenerate TabDiff / TabSyn per-class synthetic data WITHOUT nearest-neighbour
# copying of "static" features.
# Identical to the original core/<DS>/Generator/<Gen>/run_*_perclass.sbatch
# commands except: patched code in ./src, and outputs written under ./output.
# Existing results are not touched.
set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"; mkdir -p "$MPLCONFIGDIR"

FIX=/path/to/repo/extended/fix_generation
D=/path/to/repo/core
DATASETS=(APA SDN CICDDoS2019 CRCDDoS2022 BCCC)
GENS=(tabdiff tabsyn)
DS=${DATASETS[$((SLURM_ARRAY_TASK_ID / 2))]}
G=${GENS[$((SLURM_ARRAY_TASK_ID % 2))]}

case $DS in
  APA)         DATA=$D/APA/data/APA-DDoS-Dataset.csv;                 SHORT=apa;  EXTRA="" ;;
  SDN)         DATA=$D/SDN/data/SimplePreprocess_dataset_sdn.csv;     SHORT=sdn;  EXTRA="" ;;
  CICDDoS2019) DATA=$D/CICDDoS2019/data/CICDDoS2019_merged.csv;       SHORT=cic;  EXTRA="--max_rows_per_class 30000" ;;
  CRCDDoS2022) DATA=$D/CRCDDoS2022/data/DAY3.csv;                     SHORT=crc;  EXTRA="" ;;
  BCCC)        DATA=$D/BCCC/data/BCCC_merged.csv;                     SHORT=bccc; EXTRA="--quantile_match" ;;
esac

WD=$FIX/output/$DS/$G
mkdir -p $WD/logs
cd $WD
exec 1>logs/job_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.out 2>logs/job_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}.err
echo "task=$SLURM_ARRAY_TASK_ID dataset=$DS generator=$G start=$(date)"
python $FIX/src/perclass_runner.py \
  --data "$DATA" \
  --output $WD/synthetic_${SHORT}_${G}_perclass_nocopy.csv \
  --multiply_factor 1.0 \
  --generator ${G}_ddos.py --gen_args '--multiply_factor 1.0' \
  $EXTRA
echo "done $(date)"

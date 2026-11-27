#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=prov_rerun
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
# After run_devfit_regen.sbatch: validity filtering (04) + attack-vs-attack LOGO provenance
# (APA 11 / BCCC 10) on the regenerated dev-fit generators. Copied scripts, isolated pilot roots.
set -euo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
P=/path/to/repo/extended/fix_generation/pilot
exec 1>$P/provenance_rerun_${SLURM_JOB_ID}.out 2>$P/provenance_rerun_${SLURM_JOB_ID}.err
python $P/APA/scripts/04_check_generation_and_validity.py
python $P/APA/scripts/11_attack_vs_attack_reconcile.py
python $P/BCCC/scripts/04_check_generation_and_validity.py
python $P/BCCC/scripts/10_attack_vs_attack_reconcile.py
echo done

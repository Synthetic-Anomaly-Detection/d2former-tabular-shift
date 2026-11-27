#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=abl_d2f_smoke
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"

ABL=/path/to/repo/extended/ablation
cd "$ABL"
mkdir -p logs/smoke_${SLURM_JOB_ID}
exec 1>logs/smoke_${SLURM_JOB_ID}/stdout.log 2>logs/smoke_${SLURM_JOB_ID}/stderr.log

echo "=== ablation config_guard (all 25 cells) ==="
rc=0
for d in APA SDN CICDDoS2019 CRCDDoS2022 BCCC; do
  for v in base_transformer qpl_only stats_only featnorm_ctrl_cls_only featnorm_ctrl_stats; do
    python -u config_guard.py "$d" "$v" >/dev/null 2>&1 && echo "  PASS $d/$v" || { echo "  FAIL $d/$v"; rc=1; }
  done
done
[ $rc -eq 0 ] || { echo "config_guard FAILED"; exit 1; }

echo
echo "=== ablation smoke_test.py ==="
python -u smoke_test.py
echo "Done: ablation smoke tests"

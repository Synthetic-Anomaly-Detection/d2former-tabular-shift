#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=abl_d2f_collect
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=00:40:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#
# CPU-only (no GPU) -- never competes with the BERT jobs or the ablation array.
# Submit to run automatically once every eval task has finished (success or not):
#     sbatch --dependency=afterany:<EVAL_ARRAY_JOBID> run_collect.sbatch
# Also safe to run standalone at any time for an incremental snapshot.

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"; mkdir -p "$MPLCONFIGDIR"

ABL=/path/to/repo/extended/ablation
cd "$ABL"
mkdir -p logs/collect_${SLURM_JOB_ID}
exec 1>logs/collect_${SLURM_JOB_ID}/stdout.log 2>logs/collect_${SLURM_JOB_ID}/stderr.log

echo "=== exact parameter counts from instantiated models ==="
python -u compute_param_counts.py || echo "WARN: param-count cross-check flagged issues (see above)"

echo
echo "=== assemble result CSVs ==="
python -u collect_ablation_results.py

echo
echo "=== emit LaTeX tables (into ablation dir, NOT paper source) ==="
python -u emit_latex.py

echo
echo "=== component-contribution / rank / consistency analysis (items 7-10) ==="
python -u analyze_ablation.py

echo
echo "=== failed / timed-out training cells (logs preserved) ==="
python -u audit_cells.py

echo "Done: ablation collection"

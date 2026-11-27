#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=abl_d2f_final
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=05:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#
# FINAL collection + audit. CPU-only, no GPU -> never competes with anything.
# Submit AFTER the idx-10 recovery succeeds:
#   sbatch --dependency=afterok:<RECOVERY_JOBID> run_final_collect.sbatch
# Produces the deliverables with all 30 dataset x variant rows.

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"; mkdir -p "$MPLCONFIGDIR"

ABL=/path/to/repo/extended/ablation
cd "$ABL"
mkdir -p logs/final_${SLURM_JOB_ID}
exec 1>logs/final_${SLURM_JOB_ID}/stdout.log 2>logs/final_${SLURM_JOB_ID}/stderr.log

echo "=== 1. code provenance (script hashes + per-cell tagger version) ==="
python -u record_code_provenance.py

echo; echo "=== 2. version-independent correspondence re-verification (all cells) ==="
python -u verify_correspondence.py

echo; echo "=== 3. exact parameter counts from instantiated models ==="
python -u compute_param_counts.py || echo "WARN: param cross-check flagged (see above)"

echo; echo "=== 4. assemble result CSVs (all 30 rows) ==="
python -u collect_ablation_results.py

echo; echo "=== 5. LaTeX tables ==="
python -u emit_latex.py

echo; echo "=== 6. factorial / rank / consistency analysis (legacy -- see 6b) ==="
python -u analyze_ablation.py

echo; echo "=== 6b. FeatureNorm-confound reanalysis (production comparison; mechanism-"
echo "===      controlled 2x2 factorial; FeatureNorm sensitivity; BCCC per-generator diag) ==="
CR=/path/to/repo/core/paper_analyses/confound_reanalysis
python -u "$CR/confound_reanalysis.py"

echo; echo "=== 6c. FeatureNorm numerical test (formula + (F-1) denominator) ==="
python -u "$CR/test_featurenorm.py"

echo; echo "=== 7. cell status + integrity audit (informational; final_audit is the gate) ==="
python -u audit_cells.py || echo "audit_cells flagged an issue -- see step 8"

echo; echo "=== 8. FINAL close-out audit -- HARD GATE (no error suppression) ==="
python -u final_audit.py

echo "Done: final collection + audit (all steps passed)"

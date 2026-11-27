#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=abl_d2f_reaudit
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=00:40:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#
# CPU-only (no GPU) -> zero interaction with the ablation array or any BERT job.
# Re-audits the checkpoint-selection rule for every currently-tagged cell using
# the corrected v3.1 logic:
#   * verify_selection_rule.py   -- pure JSON: best_epoch = first argmin(val_loss)
#                                   = first argmax(val BA); val_loss range guard
#   * verify_correspondence.py   -- torch: + model_best.pt==checkpoint_best.pt
#                                   identity + empirical val-BA recompute
#   * record_code_provenance.py  -- refresh script hashes + per-cell tagger version
# Safe to run repeatedly. Run again (or rely on run_final_collect.sbatch) after
# the idx-10 recovery so indices 0-10 are all covered.

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"; mkdir -p "$MPLCONFIGDIR"

ABL=/path/to/repo/extended/ablation
cd "$ABL"
mkdir -p logs/reaudit_${SLURM_JOB_ID}
exec 1>logs/reaudit_${SLURM_JOB_ID}/stdout.log 2>logs/reaudit_${SLURM_JOB_ID}/stderr.log

echo "=== 1. pure-JSON selection-rule audit ==="
python -u verify_selection_rule.py || echo "SELECTION-RULE AUDIT FLAGGED FAILURES (see above)"

echo; echo "=== 2. torch correspondence audit (identity + empirical recompute) ==="
python -u verify_correspondence.py || echo "CORRESPONDENCE AUDIT FLAGGED FAILURES (see above)"

echo; echo "=== 3. code provenance refresh ==="
python -u record_code_provenance.py

echo "Done: re-audit"

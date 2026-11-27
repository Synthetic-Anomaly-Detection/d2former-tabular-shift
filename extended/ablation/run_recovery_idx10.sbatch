#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=abl_d2f_recover10
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=04:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#
# ONE-OFF recovery for array index 10 = CICDDoS2019 / base_transformer, whose
# TRAINING completed on 2026-09-03 but whose post-training tag step was
# OOM-killed (the pre-correction tagger reloaded the 20.36M-row canonical).
#
# SUBMIT ONLY:
#   * after BOTH ablation arrays 17450554 AND 17450555 have fully left the queue
#     (dependency below enforces this), AND
#   * with NO BERT training/evaluation job running or queued for this account
#     (submit_recovery.sh checks this before calling sbatch), AND
#   * as a single 1-GPU job  ->  total ablation GPU concurrency stays 1.
#
#   sbatch --dependency=afterany:17450554:17450555 run_recovery_idx10.sbatch
#
# Reuses the completed index-10 training artefacts EXACTLY (model_best.pt,
# checkpoint_best.pt, thresholds.npy, scaler.pkl, feature_names.pkl, classes.pkl,
# training_history.json, metrics_real.json). It re-runs ONLY:
#   1. tag_variant_meta.py  (post-correction v3: skips the empirical val-BA
#      recompute for CICDDoS2019 and records the reason; still verifies the
#      history tie rule + model_best.pt==checkpoint_best.pt identity)
#   2. ablation_eval_guard.py
#   3. final_eval_ft_transformer_standardized.py  (TRTR + TRTS)
# It does NOT retrain and does NOT modify any training artefact.

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"; mkdir -p "$MPLCONFIGDIR"

REPO=/path/to/repo
ABL="$REPO/extended/ablation"
EVAL="$REPO/core/_shared_detector_src/final_eval_ft_transformer_standardized.py"
DS=CICDDoS2019
VAR=base_transformer
cd "$ABL"

OUTDIR="$ABL/$VAR/$DS/output"
LOGDIR="$ABL/$VAR/$DS/logs"
EVALDIR="$ABL/$VAR/$DS/final_eval"
mkdir -p "$LOGDIR/recovery_${SLURM_JOB_ID}"
exec 1>"$LOGDIR/recovery_${SLURM_JOB_ID}/stdout.log" 2>"$LOGDIR/recovery_${SLURM_JOB_ID}/stderr.log"

echo "=== recovery idx 10 : $DS / $VAR ==="; date

# --- guard: training artefacts must already be complete (idempotent: OK if the
#     cell is already tagged -- the earlier recovery run tags before it dies) ---
python -u -c "
import json,os
m=json.load(open('$OUTDIR/model_meta.json'))
assert m.get('training_complete') is True, 'training_complete != True'
for f in ('model_best.pt','checkpoint_best.pt','thresholds.npy','scaler.pkl',
          'feature_names.pkl','classes.pkl','training_history.json','metrics_real.json'):
    assert os.path.exists(os.path.join('$OUTDIR',f)), f'missing {f}'
print('  pre-check OK: training artefacts complete '
      + ('(already tagged -- tag step will re-run idempotently)' if m.get('ablation_tagged') else '(untagged)'))
"

echo "--- record artefact hashes BEFORE recovery (must be unchanged after) ---"
sha256sum "$OUTDIR"/model_best.pt "$OUTDIR"/checkpoint_best.pt "$OUTDIR"/model.pt \
          "$OUTDIR"/thresholds.npy "$OUTDIR"/scaler.pkl "$OUTDIR"/feature_names.pkl \
          "$OUTDIR"/classes.pkl "$OUTDIR"/training_history.json "$OUTDIR"/metrics_real.json \
  | tee "$LOGDIR/recovery_${SLURM_JOB_ID}/artefact_hashes_before.txt"

echo
echo "=== step 1: OOM-safe tagging (FINAL v3.2) -- empirical val-BA recompute is"
echo "===         INTENTIONALLY skipped for the 20.36M-row CICDDoS2019 canonical ==="
python -u tag_variant_meta.py "$DS" "$VAR"

echo
echo "--- step 1b: record the CICDDoS2019 checkpoint-selection correspondence proof ---"
python -u -c "
import json, hashlib, os
o = '$OUTDIR'
m = json.load(open(os.path.join(o, 'model_meta.json')))
h = json.load(open(os.path.join(o, 'training_history.json')))
vl = [float(x) for x in h['val_loss']]
def sha(p):
    x = hashlib.sha256()
    x.update(open(p,'rb').read())
    return x.hexdigest()
import torch
bm = min(vl); ep = vl.index(bm) + 1
sd_a = torch.load(os.path.join(o,'model_best.pt'), map_location='cpu')
sd_b = torch.load(os.path.join(o,'checkpoint_best.pt'), map_location='cpu')
tensors_equal = (set(sd_a)==set(sd_b)) and all(torch.equal(sd_a[k], sd_b[k]) for k in sd_a)
print('  (1) training-code rule       : minimise 1 - validation_balanced_accuracy  (history[val_loss] = 1 - val_BA)')
print('  (2) tie handling             : first argmin(val_loss) == strict < ; n_ties =', sum(1 for v in vl if v == bm))
print('  (3) saved history sha256     :', sha(os.path.join(o,'training_history.json')), ' (%d epochs)' % len(vl))
print('  (4) best_epoch independent   :', ep, ' | model_meta.best_epoch :', m.get('best_epoch'),
      ' -> MATCH' if ep == m.get('best_epoch') else ' -> MISMATCH')
print('      1 - min(val_loss)        : %.10f | model_meta.best_val_balanced_accuracy : %s' % (1.0-bm, m.get('best_val_balanced_accuracy')))
print('  (5) model_best.pt   sha256   :', sha(os.path.join(o,'model_best.pt')))
print('      checkpoint_best.pt sha256:', sha(os.path.join(o,'checkpoint_best.pt')))
print('      state_dict tensors equal :', tensors_equal, ' (file bytes may differ -- torch.save zip metadata -- tensor values are what matters)')
print('  (6) SWA did not replace state: swa_start =', m.get('swa_start'), '(unset -> SWA never ran)')
print('  empirical val-BA recompute   :', 'SKIPPED (intentional)' if m.get('selection_rule_empirically_verified') is False else m.get('selection_rule_empirically_verified'))
print('  correspondence_method        :', m.get('correspondence_method'))
assert ep == m.get('best_epoch'), 'best_epoch mismatch'
assert abs((m.get('best_val_balanced_accuracy') or -9) - (1.0-bm)) < 1e-9, 'best_val_BA mismatch'
assert tensors_equal, 'model_best.pt vs checkpoint_best.pt state_dict tensors differ'
assert not m.get('swa_start'), 'SWA was configured'
print('  -> CICDDoS2019/base_transformer checkpoint selection correspondence: ESTABLISHED')
"

echo
echo "=== step 2: pre-eval metadata guard ==="
GUARD_OUT=$(python -u ablation_eval_guard.py "$DS" "$VAR")
echo "$GUARD_OUT"
SYN_CSVS=$(echo "$GUARD_OUT" | sed -n 's/^SYN_CSVS=//p')
[ -n "$SYN_CSVS" ] || { echo "guard produced no synthetic csv list"; exit 1; }

echo
echo "=== step 3: final TRTR + TRTS evaluation ==="
python -u "$EVAL" \
  --model_dir "$OUTDIR" \
  --dataset "$DS" \
  --synthetic $SYN_CSVS \
  --output "$EVALDIR"

echo
echo "--- verify training artefacts UNCHANGED by recovery ---"
sha256sum -c "$LOGDIR/recovery_${SLURM_JOB_ID}/artefact_hashes_before.txt" \
  && echo "  all training artefacts byte-identical to pre-recovery"

date
echo "Done: recovery idx 10 ($DS/$VAR)"

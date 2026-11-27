#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=ctga_cic_udp
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=48:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1

# RESUME run: the original per-class CTGAN job (17186059) timed out at its
# 24h wall clock after checkpointing only 6 of 8 CIC classes (BENIGN, LDAP,
# MSSQL, NetBIOS, Portmap, Syn). UDP was mid-training; UDPLag never started.
#
# ctgan_perclass.py resumes per class: it skips any class whose
# <output_basename>_ckpt_<CLASS>.csv already exists. So this run loads the
# 6 existing checkpoints untouched and trains ONLY UDP (~30k rows) and
# UDPLag (1873 rows), then writes the merged 8-class output.
#
# Uses a PRE-BUILT deterministic 8-class subsample (build_8class_subsample.py,
# seed=42, <=30k/class, UDPLag all 1873) instead of re-reading the 8.8 GB
# merged CSV in-job -- avoids the OOM that killed jobs 17169197/17184794/
# 17185782 and the 47s+ full-frame load in 17186059's heredoc.

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"

CT="/path/to/repo/core/CICDDoS2019/Generator/CTGAN"
cd "$CT"
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log

SUBSAMPLE="$CT/output_perclass/cic_8class_subsample_seed42.csv"
OUT="$CT/output_perclass/synthetic_cic_ctgan_perclass.csv"

test -s "$SUBSAMPLE" || { echo "FATAL: subsample missing: $SUBSAMPLE"; exit 1; }
for c in BENIGN LDAP MSSQL NetBIOS Portmap Syn; do
  test -s "$CT/output_perclass/synthetic_cic_ctgan_perclass_ckpt_${c}.csv" \
    || { echo "FATAL: expected existing checkpoint missing for $c"; exit 1; }
done
echo "Preflight OK: subsample + 6 existing class checkpoints present."

python /path/to/repo/core/_shared_generator_src/ctgan_perclass.py \
  --data "$SUBSAMPLE" \
  --output "$OUT" \
  --multiply_factor 1.0 --epochs 300 --batch_size 500 --no_sdv

echo "Verifying 8-class output ..."
python - <<'PYEOF'
import pandas as pd
d = pd.read_csv("/path/to/repo/core/CICDDoS2019/Generator/CTGAN/output_perclass/synthetic_cic_ctgan_perclass.csv", low_memory=False)
lc = next(c for c in d.columns if c.lower() == "label")
vc = d[lc].value_counts().to_dict()
print("output rows:", len(d), "classes:", vc)
need = {"BENIGN","LDAP","MSSQL","NetBIOS","Portmap","Syn","UDP","UDPLag"}
assert need.issubset(set(vc)), f"missing classes: {need - set(vc)}"
print("OK: all 8 classes present")
PYEOF

echo "Done: CTGAN per-class RESUME (UDP + UDPLag) for CICDDoS2019"

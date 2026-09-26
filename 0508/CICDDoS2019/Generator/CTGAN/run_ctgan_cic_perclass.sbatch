#!/bin/bash
#SBATCH -A PROJECT-ACCOUNT
#SBATCH --partition=cluster
#SBATCH --job-name=ctga_cic_pc
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=anonymous@example.com

set -euo pipefail
module purge || true
export PATH="${HOME}/.conda/envs/pytorch_env/bin:$PATH"
export LD_LIBRARY_PATH="${HOME}/.conda/envs/pytorch_env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"

cd "${PROJECT_ROOT}/0508/CICDDoS2019/Generator/CTGAN"
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log

mkdir -p output_perclass

# Pre-sample CIC (20M rows) to 30K per class so CTGAN fits in RAM
SUBSAMPLE="/tmp/cic_subsample_${SLURM_JOB_ID}.csv"
export SUBSAMPLE

python - <<'PYEOF'
import pandas as pd, os
src = "${PROJECT_ROOT}/0508/CICDDoS2019/data/CICDDoS2019_merged.csv"
dst = os.environ["SUBSAMPLE"]
cap = 30000
print(f"Reading {src} ...")
df = pd.read_csv(src, low_memory=False)
label_col = next(c for c in df.columns if c.lower() in ("label", "class", "attack_type", "traffic_type"))
print(f"Label col: {label_col!r}, shape: {df.shape}")
parts = []
for cls, grp in df.groupby(label_col):
    n = min(len(grp), cap)
    parts.append(grp.sample(n=n, random_state=42))
    print(f"  {cls}: {len(grp):,} -> {n:,}")
out = pd.concat(parts, ignore_index=True)
out.to_csv(dst, index=False)
print(f"Saved subsample: {out.shape} -> {dst}")
PYEOF

python ${PROJECT_ROOT}/0508/_shared_generator_src/ctgan_perclass.py \
  --data "$SUBSAMPLE" \
  --output ${PROJECT_ROOT}/0508/CICDDoS2019/Generator/CTGAN/output_perclass/synthetic_cic_ctgan_perclass.csv \
  --multiply_factor 1.0  --epochs 300 --batch_size 500 --no_sdv

rm -f "$SUBSAMPLE"
echo "Done: CTGAN per-class for CICDDoS2019"

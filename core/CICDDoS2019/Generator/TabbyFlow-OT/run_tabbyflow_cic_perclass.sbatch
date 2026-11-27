#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=tabb_cic_pc
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1

set -euo pipefail
module purge || true
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/mpl_$$"
mkdir -p "$MPLCONFIGDIR"

cd "/path/to/repo/core/CICDDoS2019/Generator/TabbyFlow-OT"
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log

mkdir -p output_perclass

python /path/to/repo/core/_shared_generator_src/perclass_runner.py  --data /path/to/repo/core/CICDDoS2019/data/CICDDoS2019_merged.csv  --output /path/to/repo/core/CICDDoS2019/Generator/TabbyFlow-OT/output_perclass/synthetic_cic_tabbyflow_perclass.csv  --multiply_factor 1.0  --generator tabbyflow_ot_ddos.py --gen_args '--multiply_factor 1.0'  --max_rows_per_class 30000

echo "Done: TabbyFlow-OT per-class for CICDDoS2019"

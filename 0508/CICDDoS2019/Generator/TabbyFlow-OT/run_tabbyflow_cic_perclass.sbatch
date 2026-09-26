#!/bin/bash
#SBATCH -A PROJECT-ACCOUNT
#SBATCH --partition=cluster
#SBATCH --job-name=tabb_cic_pc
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

cd "${PROJECT_ROOT}/0508/CICDDoS2019/Generator/TabbyFlow-OT"
mkdir -p logs/job_${SLURM_JOB_ID}
exec 1>logs/job_${SLURM_JOB_ID}/stdout.log 2>logs/job_${SLURM_JOB_ID}/stderr.log

mkdir -p output_perclass

python ${PROJECT_ROOT}/0508/_shared_generator_src/perclass_runner.py  --data ${PROJECT_ROOT}/0508/CICDDoS2019/data/CICDDoS2019_merged.csv  --output ${PROJECT_ROOT}/0508/CICDDoS2019/Generator/TabbyFlow-OT/output_perclass/synthetic_cic_tabbyflow_perclass.csv  --multiply_factor 1.0  --generator tabbyflow_ot_ddos.py --gen_args '--multiply_factor 1.0'  --max_rows_per_class 30000

echo "Done: TabbyFlow-OT per-class for CICDDoS2019"

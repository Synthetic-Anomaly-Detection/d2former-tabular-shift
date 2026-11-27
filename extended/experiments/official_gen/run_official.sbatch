#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=official_gen
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=3-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --array=0-3
# Official TabSyn / TabDDPM (amazon-science/tabsyn @cb5ac0f, default hyperparameters) on SDN and BCCC.
set -euo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
H=/path/to/repo/extended/experiments/official_gen
NAMES=(sdn_off sdn_off bccc_off bccc_off); METHODS=(tabsyn tabddpm tabsyn tabddpm)
N=${NAMES[$SLURM_ARRAY_TASK_ID]}; M=${METHODS[$SLURM_ARRAY_TASK_ID]}
mkdir -p $H/logs; exec 1>$H/logs/${N}_${M}.out 2>$H/logs/${N}_${M}.err
cd $H/tabsyn; mkdir -p synthetic/$N
if [ "$M" = tabsyn ]; then
  [ -f tabsyn/vae/ckpt/$N/encoder.pt ] || python main.py --dataname $N --method vae --mode train
  [ -f tabsyn/ckpt/$N/model.pt ] || python main.py --dataname $N --method tabsyn --mode train
  SAMPLE_MULT=2 python main.py --dataname $N --method tabsyn --mode sample --save_path synthetic/$N/tabsyn.csv
else
  python main.py --dataname $N --method tabddpm --mode train
  python main.py --dataname $N --method tabddpm --mode sample --save_path synthetic/$N/tabddpm.csv
fi
python $H/prep_official.py post $N $M synthetic/$N/$M.csv
echo done

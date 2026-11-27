#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=off_tabsyn_bccc
#SBATCH --output=/dev/null
#SBATCH --error=/dev/null
#SBATCH --time=2-00:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --gres=gpu:1
# Resume official TabSyn on bccc_off from the saved VAE: batched encoding -> latent diffusion -> sampling -> post.
set -euo pipefail
export PATH="/path/to/env/bin:$PATH"
export LD_LIBRARY_PATH="/path/to/env/lib:${LD_LIBRARY_PATH:-}"
export PYTHONUNBUFFERED=1
H=/path/to/repo/extended/experiments/official_gen
N=bccc_off; M=tabsyn
exec 1>$H/logs/${N}_${M}_resume.out 2>$H/logs/${N}_${M}_resume.err
cd $H/tabsyn; mkdir -p synthetic/$N
[ -f tabsyn/vae/ckpt/$N/train_z.npy ] || python $H/encode_bccc_vae.py
[ -f tabsyn/ckpt/$N/model.pt ] || python main.py --dataname $N --method tabsyn --mode train
SAMPLE_MULT=2 SAMPLE_CHUNK=30000 python main.py --dataname $N --method tabsyn --mode sample --save_path synthetic/$N/tabsyn.csv
python $H/prep_official.py post $N $M synthetic/$N/$M.csv
python -u $H/../fidelity_gradient/make_subset.py BCCC $H/gen/$N/$M/synthetic.csv $H/subsets/BCCC/official_tabsyn.csv
echo done

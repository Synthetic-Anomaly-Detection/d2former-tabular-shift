#!/bin/bash
#SBATCH -A <ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --job-name=tsne_tworegime
#SBATCH --output=/path/to/repo/logs/tsne_tworegime_%j.out
#SBATCH --error=/path/to/repo/logs/tsne_tworegime_%j.err
#SBATCH --time=00:30:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8

export PATH="/path/to/env/bin:$PATH"
cd /path/to/repo/core/generation_verification
python -c "from plot_fidelity import plot_tsne_tworegime; plot_tsne_tworegime()"

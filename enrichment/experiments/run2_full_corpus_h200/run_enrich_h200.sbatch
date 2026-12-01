#!/bin/bash
#SBATCH --job-name=enrich-h200
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=enrich_h200_%j.log

export OUT_DIR=~/enriched_h200
nvidia-smi
~/enrich-env/bin/python ~/scripts/enrich_all.py

# How it was submitted: a chain of six jobs, each starting when the one before it ends.
#   prev=$(sbatch --parsable ~/scripts/run_enrich_h200.sbatch)
#   for i in 2 3 4 5 6; do prev=$(sbatch --parsable --dependency=afterany:$prev ~/scripts/run_enrich_h200.sbatch); done

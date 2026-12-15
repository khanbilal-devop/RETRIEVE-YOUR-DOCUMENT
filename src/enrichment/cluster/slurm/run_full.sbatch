#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00

# This file never changes. The two things you edit later are model.txt and run_full.py.
# Slurm reads both when the job STARTS, so edits made while the job waits in the queue are used.
cd ~/enrichment

# model.txt holds one line: the full path of the model folder.
MODEL_PATH=$(head -n 1 model.txt | tr -d '[:space:]')
if [ -z "$MODEL_PATH" ]; then
  echo "model.txt is empty, stopping before the GPU is used."
  exit 1
fi
if [ ! -d "$MODEL_PATH" ]; then
  echo "model folder not found: $MODEL_PATH"
  exit 1
fi
if [ ! -s run_full.py ]; then
  echo "run_full.py is empty, stopping before the GPU is used."
  exit 1
fi
export MODEL_PATH

# vLLM and Triton write cache files. Keep them out of the 75 GB home folder.
mkdir -p /scratch/$USER/vllm-cache /scratch/$USER/triton-cache
export VLLM_CACHE_ROOT=/scratch/$USER/vllm-cache
export TRITON_CACHE_DIR=/scratch/$USER/triton-cache
export HF_HUB_OFFLINE=1   # the model is on disk, so never look it up online

echo "model: $MODEL_PATH"
nvidia-smi
~/vllm-env/bin/python ~/enrichment/run_full.py

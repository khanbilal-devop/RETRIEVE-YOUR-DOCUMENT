#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00

# This file never changes. The model folder comes from the submit command (MODEL_PATH).
# The script you edit later is ~/answering/run_answer.py. Slurm reads it when the job STARTS,
# so changes made while the job waits in the queue are used.
cd ~/answering

: "${MODEL_PATH:?MODEL_PATH is not set. Pass it with --export when you submit.}"
if [ ! -d "$MODEL_PATH" ]; then
  echo "model folder not found: $MODEL_PATH"
  exit 1
fi
if [ ! -s run_answer.py ]; then
  echo "run_answer.py is empty, stopping before the GPU is used."
  exit 1
fi
MODEL_NAME=$(basename "$MODEL_PATH")   # for example Qwen3-32B
export MODEL_PATH MODEL_NAME

# vLLM and Triton write cache files. Keep them out of the 75 GB home folder.
mkdir -p /scratch/$USER/vllm-cache /scratch/$USER/triton-cache
export VLLM_CACHE_ROOT=/scratch/$USER/vllm-cache
export TRITON_CACHE_DIR=/scratch/$USER/triton-cache
export HF_HUB_OFFLINE=1   # the model is on disk, so never look it up online

echo "model: $MODEL_PATH"
nvidia-smi
~/vllm-env/bin/python ~/answering/run_answer.py

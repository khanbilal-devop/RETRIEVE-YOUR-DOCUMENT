#!/bin/bash
#SBATCH --partition=gpu
#SBATCH --gres=gpu:h200:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:45:00

# MODEL_PATH (and the log file) come from the submit command, so one file serves every model.
: "${MODEL_PATH:?MODEL_PATH is not set. Pass it with --export when you submit.}"

# vLLM and Triton write cache files. Keep them out of the 75 GB home folder.
mkdir -p /scratch/$USER/vllm-cache /scratch/$USER/triton-cache
export VLLM_CACHE_ROOT=/scratch/$USER/vllm-cache
export TRITON_CACHE_DIR=/scratch/$USER/triton-cache
export HF_HUB_OFFLINE=1   # the model is on disk, so never look it up online

nvidia-smi
~/vllm-env/bin/python ~/expirements/enrichment/summary_and_questions_enrichment/summary_questions.py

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

# The job asks for an H200 above. Check that this is one, and that PyTorch can really use it.
# Some GPUs show up in nvidia-smi but are broken. Stopping now costs seconds, not the whole run.
echo "node: $(hostname)"
GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1)
case "$GPU_NAME" in
  *H200*) ;;
  *) echo "the GPU is not an H200 (found: '$GPU_NAME'). Stopping."; exit 1 ;;
esac
if ! ~/vllm-env/bin/python -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)"; then
  echo "PyTorch cannot use the GPU on $(hostname). Stopping."
  exit 1
fi

# Wait for the real input file. A placeholder (a tiny file) stands in until it is uploaded.
# Check every 30 seconds, and give up after 90 minutes. The real file is over 1 MB.
INPUT_PATH=${INPUT_FILE:-$HOME/answering/input/plain_chunks_top5.json}
waited=0
while [ ! -f "$INPUT_PATH" ] || [ "$(stat -c %s "$INPUT_PATH")" -lt 1000000 ]; do
  if [ "$waited" -ge 5400 ]; then
    echo "the real input file never arrived: $INPUT_PATH. Stopping."
    exit 1
  fi
  sleep 30
  waited=$((waited + 30))
done
echo "input file ready after ${waited}s: $INPUT_PATH"

# vLLM and Triton write cache files. Keep them out of the 75 GB home folder.
mkdir -p /scratch/$USER/vllm-cache /scratch/$USER/triton-cache
export VLLM_CACHE_ROOT=/scratch/$USER/vllm-cache
export TRITON_CACHE_DIR=/scratch/$USER/triton-cache
export HF_HUB_OFFLINE=1   # the model is on disk, so never look it up online

echo "model: $MODEL_PATH"
nvidia-smi
~/vllm-env/bin/python ~/answering/run_answer.py

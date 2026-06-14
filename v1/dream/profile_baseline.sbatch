#!/bin/bash
#SBATCH --job-name=fastdllm-prof
#SBATCH --partition=a100-4              # <-- adjust: `sinfo -s` to list GPU partitions
#SBATCH --gres=gpu:a100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64g
#SBATCH --time=02:00:00
#SBATCH --output=/scratch.global/%u/fastdllm/prof/slurm-%j.out
#SBATCH --error=/scratch.global/%u/fastdllm/prof/slurm-%j.err

# no `set -e`: let every profiling step run even if one profiler returns nonzero
set -uo pipefail

export WORK=/scratch.global/$USER/fastdllm
module load conda
source "$(conda info --base)/etc/profile.d/conda.sh"   # make `conda activate` work in batch
conda activate "$WORK/env"

which nsys ncu || conda install -c nvidia nsight-systems nsight-compute -y
nsys --version; ncu --version

export HF_ALLOW_CODE_EVAL=1 HF_DATASETS_TRUST_REMOTE_CODE=true
export HF_HOME="$WORK/hf_cache"
mkdir -p "$WORK/prof"
cd "$WORK/Fast-dLLM/v1/dream"

echo "=== GPU ==="; nvidia-smi

echo "=== 4) baseline speed ==="
python eval.py --model dream \
  --model_args pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,add_bos_token=true,alg=entropy,show_speed=True \
  --tasks gsm8k --num_fewshot 5 --batch_size 1 --limit 20

echo "=== 5) nsys timeline ==="
nsys profile -o "$WORK/prof/baseline_nsys" -t cuda,nvtx,cublas,cudnn -f true \
  python eval.py --model dream \
    --model_args pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=256,diffusion_steps=256,add_bos_token=true,alg=entropy,show_speed=True \
    --tasks gsm8k --num_fewshot 5 --batch_size 1 --limit 5

echo "=== 6) ncu per-kernel (tiny scope) ==="
ncu -o "$WORK/prof/baseline_ncu" -f \
    --section SpeedOfLight --section MemoryWorkloadAnalysis \
    --launch-skip 200 --launch-count 60 \
  python eval.py --model dream \
    --model_args pretrained=Dream-org/Dream-v0-Base-7B,max_new_tokens=64,diffusion_steps=64,add_bos_token=true,alg=entropy \
    --tasks gsm8k --num_fewshot 5 --batch_size 1 --limit 1

echo "=== done; reports in $WORK/prof ==="

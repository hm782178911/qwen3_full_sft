#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

torchrun --nproc_per_node 2 -m qwen_full_sft.train \
  --config configs/train_qwen3_8b_deepspeed.yaml "$@"

#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}"
export TOKENIZERS_PARALLELISM=false

torchrun --nproc_per_node 2 -m qwen_full_sft.train \
  --config configs/train_qwen3_8b_fsdp.yaml \
  --set training.max_steps=100 \
  --set training.logging_steps=1 \
  --set training.save_strategy=no \
  --set training.gradient_checkpointing=true \
  --set distributed.fsdp_config.activation_checkpointing=false \
  --set project.save_final_model=false \
  --set training.output_dir=outputs/bench-fsdp-matched-gc-100 "$@"

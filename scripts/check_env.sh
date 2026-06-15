#!/usr/bin/env bash
set -euo pipefail

echo "== hostname =="
hostname

echo "== gpu =="
nvidia-smi

echo "== python =="
which python
python --version

echo "== packages =="
python - <<'PY'
import importlib.metadata as md
import importlib.util

for package in [
    "torch",
    "transformers",
    "accelerate",
    "datasets",
    "deepspeed",
    "trl",
    "peft",
    "safetensors",
    "yaml",
]:
    module = "yaml" if package == "yaml" else package
    exists = importlib.util.find_spec(module) is not None
    if not exists:
        print(f"{package}: MISSING")
        continue
    try:
        print(f"{package}: {md.version(package)}")
    except md.PackageNotFoundError:
        print(f"{package}: installed")

import torch
print(f"cuda_available: {torch.cuda.is_available()}")
print(f"cuda_version: {torch.version.cuda}")
print(f"gpu_count: {torch.cuda.device_count()}")
for index in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(index)
    print(f"gpu_{index}: {props.name}, {props.total_memory / 1024**3:.1f} GiB")
PY

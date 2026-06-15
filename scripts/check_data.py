#!/usr/bin/env python
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from qwen_full_sft.config import load_yaml


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate chat JSONL dataset")
    parser.add_argument("--config", default="configs/train_qwen3_8b_fsdp.yaml")
    parser.add_argument("--max-samples", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    data = config["data"]
    model = config["model"]

    dataset_dir = Path(data["dataset_dir"])
    train_file = Path(data["train_file"])
    info_file = Path(data["dataset_info_file"])
    field = data.get("messages_field", "messages")

    print(f"dataset_dir: {dataset_dir}")
    print(f"train_file: {train_file}")
    print(f"dataset_info_file: {info_file}")

    if not dataset_dir.is_dir():
        raise SystemExit(f"Dataset directory not found: {dataset_dir}")
    if not train_file.is_file():
        raise SystemExit(f"Train file not found: {train_file}")
    if not info_file.is_file():
        raise SystemExit(f"Dataset info file not found: {info_file}")

    tokenizer = AutoTokenizer.from_pretrained(
        model["model_name_or_path"],
        trust_remote_code=bool(model.get("trust_remote_code", True)),
        use_fast=True,
    )

    total = 0
    checked = 0
    bad = 0
    max_tokens = 0
    with train_file.open("r", encoding="utf-8") as f:
        for line in f:
            total += 1
            if checked >= args.max_samples:
                continue
            try:
                item = json.loads(line)
                messages = item[field]
                if not isinstance(messages, list) or not messages:
                    raise ValueError("messages must be a non-empty list")
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                )
                tokens = tokenizer(text, truncation=False)["input_ids"]
                max_tokens = max(max_tokens, len(tokens))
            except Exception as exc:
                bad += 1
                print(f"bad sample at line {total}: {exc}")
            checked += 1

    print(f"total_lines: {total}")
    print(f"checked_samples: {checked}")
    print(f"bad_samples: {bad}")
    print(f"max_tokens_in_checked_samples: {max_tokens}")
    if bad:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

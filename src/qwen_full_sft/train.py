from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
    set_seed,
)

from qwen_full_sft.config import apply_overrides, load_yaml
from qwen_full_sft.data import DataConfig, load_chat_dataset, tokenize_chat_dataset


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Full-parameter Qwen SFT")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        help="Override config value, e.g. training.max_steps=10",
    )
    return parser.parse_args()


def resolve_dtype(name: str | None) -> torch.dtype | str:
    if not name or name == "auto":
        return "auto"
    mapping = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "float16": torch.float16,
        "fp16": torch.float16,
        "float32": torch.float32,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported torch dtype: {name}")
    return mapping[name]


def build_training_args(config: dict[str, Any]) -> TrainingArguments:
    training = dict(config["training"])
    distributed = config.get("distributed", {})

    backend = distributed.get("backend")
    if backend == "fsdp":
        training["fsdp"] = distributed.get("fsdp")
        training["fsdp_config"] = distributed.get("fsdp_config")
    elif backend == "deepspeed":
        training["deepspeed"] = distributed.get("deepspeed")
    elif backend not in {None, "none"}:
        raise ValueError(f"Unsupported distributed backend: {backend}")

    return TrainingArguments(**training)


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    args = parse_args()
    config = apply_overrides(load_yaml(args.config), args.set)

    seed = int(config.get("project", {}).get("seed", 42))
    set_seed(seed)

    model_config = config["model"]
    data_config = DataConfig(**{
        key: value
        for key, value in config["data"].items()
        if key in DataConfig.__dataclass_fields__
    })

    LOGGER.info("Loading tokenizer from %s", model_config["model_name_or_path"])
    tokenizer = AutoTokenizer.from_pretrained(
        model_config["model_name_or_path"],
        trust_remote_code=bool(model_config.get("trust_remote_code", True)),
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    LOGGER.info("Loading dataset from %s", data_config.train_file)
    raw_dataset = load_chat_dataset(data_config)
    train_dataset = tokenize_chat_dataset(raw_dataset, tokenizer, data_config)

    LOGGER.info("Loading model from %s", model_config["model_name_or_path"])
    model = AutoModelForCausalLM.from_pretrained(
        model_config["model_name_or_path"],
        torch_dtype=resolve_dtype(model_config.get("torch_dtype")),
        trust_remote_code=bool(model_config.get("trust_remote_code", True)),
        attn_implementation=model_config.get("attn_implementation"),
    )

    if config["training"].get("gradient_checkpointing"):
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    if config.get("distributed", {}).get("backend") == "fsdp":
        model.config.use_cache = False

    training_args = build_training_args(config)
    output_dir = Path(training_args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )

    resume = config["training"].get("resume_from_checkpoint")
    trainer.train(resume_from_checkpoint=resume)
    if config.get("project", {}).get("save_final_model", True):
        trainer.save_model()
        tokenizer.save_pretrained(training_args.output_dir)
    else:
        LOGGER.info("Skipping final save_model because project.save_final_model=false")


if __name__ == "__main__":
    main()

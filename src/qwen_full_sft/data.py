from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from datasets import Dataset, load_dataset
from transformers import PreTrainedTokenizerBase


@dataclass(frozen=True)
class DataConfig:
    train_file: str
    messages_field: str = "messages"
    max_seq_length: int = 4096
    preprocessing_num_workers: int = 8
    validation_split_ratio: float = 0.0
    max_train_samples: int | None = None


def load_chat_dataset(config: DataConfig) -> Dataset:
    path = Path(config.train_file)
    if not path.exists():
        raise FileNotFoundError(f"Training file not found: {path}")

    dataset = load_dataset("json", data_files=str(path), split="train")
    if config.max_train_samples:
        dataset = dataset.select(range(min(config.max_train_samples, len(dataset))))
    return dataset


def tokenize_chat_dataset(
    dataset: Dataset,
    tokenizer: PreTrainedTokenizerBase,
    config: DataConfig,
) -> Dataset:
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def tokenize_batch(batch: dict[str, list[Any]]) -> dict[str, Any]:
        messages_list = batch[config.messages_field]
        texts = [
            tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=False,
            )
            for messages in messages_list
        ]
        tokenized = tokenizer(
            texts,
            max_length=config.max_seq_length,
            truncation=True,
            padding=False,
        )
        tokenized["labels"] = [ids.copy() for ids in tokenized["input_ids"]]
        return tokenized

    if config.messages_field not in dataset.column_names:
        raise ValueError(
            f"Dataset is missing messages field '{config.messages_field}'. "
            f"Columns: {dataset.column_names}"
        )

    return dataset.map(
        tokenize_batch,
        batched=True,
        remove_columns=dataset.column_names,
        num_proc=config.preprocessing_num_workers,
        desc="Tokenizing chat dataset",
    )

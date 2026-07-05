from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from tokenizers import Tokenizer


def build_training_corpus(output_path: Path) -> Path:
    gutenberg_path = Path("data/processed/gutenberg_cleaned.txt")
    conversation_path = Path("data/processed/conversation_examples.txt")

    if not gutenberg_path.exists():
        raise FileNotFoundError(f"Missing training corpus: {gutenberg_path}")
    if not conversation_path.exists():
        raise FileNotFoundError(f"Missing conversation examples: {conversation_path}")

    gutenberg_text = gutenberg_path.read_text(encoding="utf-8")
    conversation_text = conversation_path.read_text(encoding="utf-8")

    combined_text = "\n\n".join(
        [
            conversation_text,
            conversation_text,
            gutenberg_text,
        ]
    )
    output_path.write_text(combined_text, encoding="utf-8")
    print(f"Wrote combined training corpus to {output_path}")
    return output_path


class GutenbergDataset(Dataset):
    def __init__(self, token_file: Path, context_length: int = 1024, stride: int = 512) -> None:
        self.context_length = context_length
        self.stride = stride
        self.tokens = np.memmap(token_file, dtype=np.uint16, mode="r")
        self.samples = []

        if len(self.tokens) < context_length + 1:
            raise ValueError("Token file is too short for the requested context length")

        start_positions = list(range(0, len(self.tokens) - context_length, stride))
        for start in start_positions:
            self.samples.append((start, start + context_length))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        start, end = self.samples[index]
        chunk = self.tokens[start:end].astype(np.int64)
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y


def tokenize_corpus(input_path: Path | list[Path], tokenizer_path: Path, output_path: Path) -> None:
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if isinstance(input_path, list):
        text = "\n\n".join(path.read_text(encoding="utf-8") for path in input_path)
    else:
        text = input_path.read_text(encoding="utf-8")

    token_ids = tokenizer.encode(text).ids
    array = np.memmap(output_path, dtype=np.uint16, mode="w+", shape=(len(token_ids),))
    array[:] = np.asarray(token_ids, dtype=np.uint16)
    print(f"Wrote {len(token_ids)} tokens to {output_path}")


def create_dataloader(
    token_path: Path,
    context_length: int = 1024,
    stride: int = 512,
    batch_size: int = 4,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> DataLoader:
    dataset = GutenbergDataset(token_path, context_length=context_length, stride=stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
    )


if __name__ == "__main__":
    tokenize_corpus(Path("data/processed/gutenberg_cleaned.txt"), Path("tokenizer/gutenberg_tokenizer.json"), Path("data/processed/gutenberg_tokens.dat"))

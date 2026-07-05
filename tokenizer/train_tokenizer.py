from __future__ import annotations

from pathlib import Path

from tokenizers import Tokenizer, models, pre_tokenizers, processors, trainers


def train_tokenizer(input_path: Path, output_dir: Path, vocab_size: int = 32000) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    text = input_path.read_text(encoding="utf-8")

    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["[UNK]", "[PAD]", "[BOS]", "[EOS]"],
        show_progress=True,
    )
    tokenizer.train_from_iterator([text], trainer=trainer)

    tokenizer.post_processor = processors.TemplateProcessing(
        single="[BOS] $A [EOS]",
        pair="[BOS] $A [EOS] [BOS] $B [EOS]",
        special_tokens=[
            ("[BOS]", tokenizer.token_to_id("[BOS]")),
            ("[EOS]", tokenizer.token_to_id("[EOS]")),
        ],
    )

    tokenizer.save(str(output_dir / "gutenberg_tokenizer.json"))
    tokenizer.model.save(str(output_dir), "gutenberg")
    print(f"Saved tokenizer to {output_dir}")


def main() -> None:
    input_path = Path("data/processed/gutenberg_cleaned.txt")
    output_dir = Path("tokenizer")
    if not input_path.exists():
        raise FileNotFoundError(f"Cleaned corpus not found: {input_path}")
    train_tokenizer(input_path, output_dir)


if __name__ == "__main__":
    main()

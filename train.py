from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path
from typing import Any, Optional

import torch
from torch import nn
from torch.optim import AdamW
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from data.dataset import build_training_corpus, create_dataloader, tokenize_corpus
from model.gpt import GPTConfig, GPTModel


def count_flops(model: nn.Module, input_ids: torch.Tensor) -> float:
    batch_size, seq_len = input_ids.shape
    return float(batch_size * seq_len * model.config.embed_dim * model.config.embed_dim * 2)


def find_latest_checkpoint(checkpoint_dir: Path) -> Optional[Path]:
    checkpoints = sorted(checkpoint_dir.glob("gpt_epoch_*.pt"))
    return checkpoints[-1] if checkpoints else None


def save_checkpoint(
    model: nn.Module,
    config: GPTConfig,
    optimizer: AdamW,
    checkpoint_path: Path,
    *,
    epoch: int,
    global_step: int,
    scaler: Optional[Any] = None,
) -> None:
    payload: dict[str, Any] = {
        "model": model.state_dict(),
        "config": config,
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
    }
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    torch.save(payload, checkpoint_path)


def train() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=80)
    parser.add_argument("--max-steps", type=int, default=1500)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument("--log-dir", type=str, default="outputs/runs")
    parser.add_argument("--context-length", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--use-amp", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Resume from the latest checkpoint if one exists")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    else:
        torch.backends.cuda.matmul.allow_tf32 = True
    print(f"Using device: {device}")

    config = GPTConfig(
        vocab_size=32000,
        context_length=args.context_length,
        embed_dim=320,
        num_heads=8,
        num_layers=6,
        dropout=0.1,
    )

    model = GPTModel(config).to(device)
    optimizer = AdamW(model.parameters(), lr=args.learning_rate, betas=(0.9, 0.95), weight_decay=0.05)
    writer = SummaryWriter(args.log_dir)

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    start_epoch = 0
    global_step = 0
    if args.resume:
        latest_checkpoint = find_latest_checkpoint(checkpoint_dir)
        if latest_checkpoint is None:
            print("No checkpoint found; starting training from scratch")
        else:
            print(f"Resuming from {latest_checkpoint}")
            checkpoint = torch.load(latest_checkpoint, map_location=device, weights_only=False)
            model.load_state_dict(checkpoint["model"])
            if "optimizer" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer"])
            else:
                print("Checkpoint does not contain optimizer state; continuing with a fresh optimizer")
            completed_epochs = checkpoint.get("epoch", -1) + 1
            start_epoch = completed_epochs
            global_step = checkpoint.get("global_step", 0)
            if args.epochs <= completed_epochs:
                args.epochs = completed_epochs + 1
                print(f"Resume target adjusted to {args.epochs} total epochs")

    combined_corpus = build_training_corpus(Path("data/processed/combined_corpus.txt"))
    tokenize_corpus(
        [Path("data/processed/conversation_examples.txt"), Path("data/processed/gutenberg_cleaned.txt")],
        Path("tokenizer/gutenberg_tokenizer.json"),
        Path("data/processed/gutenberg_tokens.dat"),
    )

    dataloader = create_dataloader(
        Path("data/processed/gutenberg_tokens.dat"),
        context_length=config.context_length,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    for epoch in range(start_epoch, args.epochs):
        model.train()
        start_time = time.time()
        scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp and device.type == "cuda")
        progress_bar = tqdm(
            total=min(args.max_steps, len(dataloader)),
            desc=f"Epoch {epoch + 1}/{args.epochs}",
            leave=True,
            dynamic_ncols=True,
        )

        epoch_steps = 0
        for step, (x, y) in enumerate(dataloader):
            x = x.to(device)
            y = y.to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=args.use_amp and device.type == "cuda"):
                _, loss = model(x, y)
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()

            if global_step < args.warmup_steps:
                lr = args.learning_rate * (global_step + 1) / args.warmup_steps
            else:
                progress = (global_step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
                lr = args.learning_rate * 0.5 * (1.0 + math.cos(math.pi * progress))
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            writer.add_scalar("train/loss", loss.item(), global_step)
            writer.add_scalar("train/lr", lr, global_step)

            flops = count_flops(model, x)
            tokens_per_sec = args.batch_size * x.size(1) / max(time.time() - start_time, 1e-6)
            writer.add_scalar("train/flops", flops, global_step)
            writer.add_scalar("train/tokens_per_sec", tokens_per_sec, global_step)

            progress_bar.set_postfix(
                loss=f"{loss.item():.4f}",
                lr=f"{lr:.2e}",
                tok_s=f"{tokens_per_sec:.1f}",
            )
            progress_bar.update(1)

            global_step += 1
            epoch_steps += 1
            if epoch_steps >= min(args.max_steps, len(dataloader)):
                break

        progress_bar.close()

        ckpt_path = checkpoint_dir / f"gpt_epoch_{epoch + 1}.pt"
        save_checkpoint(model, config, optimizer, ckpt_path, epoch=epoch, global_step=global_step, scaler=scaler)
        print(f"Saved checkpoint to {ckpt_path}")

        if global_step >= args.max_steps:
            break

    writer.close()


if __name__ == "__main__":
    import math

    train()

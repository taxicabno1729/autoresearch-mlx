#!/usr/bin/env python3
"""
Full fine-tuning scaffold for Qwen 3.5 4B on Apple Silicon (MLX).
Uses autoresearch-mlx data/tokenizer and training loop.
"""

import gc
import math
import os
import sys
import time
from dataclasses import dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

sys.path.insert(0, "/Users/aniketmazumdar/Workspace/autoresearch-mlx")
from prepare import MAX_SEQ_LEN, TIME_BUDGET, Tokenizer, get_token_bytes, make_dataloader, EVAL_TOKENS, VOCAB_SIZE

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

from mlx_lm import load as mlx_load


def evaluate_qwen_bpb(model, tokenizer, batch_size):
    """Qwen-compatible bits-per-byte evaluation."""
    val_loader = make_dataloader(tokenizer, batch_size, MAX_SEQ_LEN, "val")
    steps = EVAL_TOKENS // (batch_size * MAX_SEQ_LEN)
    total_nats = 0.0
    total_bytes = 0
    logits_budget_bytes = 2 * 1024**3
    bytes_per_row = MAX_SEQ_LEN * 248320 * 4  # Qwen vocab
    micro_batch = max(1, min(batch_size, logits_budget_bytes // bytes_per_row))

    for _ in range(steps):
        x, y, _ = next(val_loader)
        for start in range(0, x.shape[0], micro_batch):
            xb = x[start:start + micro_batch]
            yb = y[start:start + micro_batch]
            logits = model(xb)  # [B, S, V]
            V = logits.shape[-1]
            logits_flat = logits.reshape(-1, V)
            targets_flat = yb.reshape(-1)
            valid = targets_flat != -1
            targets_safe = mx.where(valid, targets_flat, mx.zeros_like(targets_flat))
            ce = nn.losses.cross_entropy(logits_flat, targets_safe, reduction="none")
            ce = ce * valid
            loss_flat = ce
            mask = valid.astype(mx.float32)
            total_nats += mx.sum(loss_flat * mask).item()
            total_bytes += int(mx.sum(mask).item())
            mx.clear_cache()

    if total_bytes == 0:
        return float("inf")
    return total_nats / (math.log(2) * total_bytes)


def main():
    t_start = time.time()
    mx.random.seed(42)

    print("Loading Qwen 3.5 4B via mlx_lm...")
    base_model, tokenizer = mlx_load("Qwen/Qwen3.5-4B")
    print(f"Model loaded: {type(base_model).__name__}")

    prep_tok = Tokenizer.from_directory()
    vocab_size = prep_tok.get_vocab_size()
    train_loader = make_dataloader(prep_tok, 8, MAX_SEQ_LEN, "train")
    x, y, epoch = next(train_loader)
    t_data = time.time()
    print(f"Data/tokenizer loaded in {t_data - t_start:.1f}s")

    flat = dict(tree_flatten(base_model.parameters()))
    total_params = sum(p.size for _, p in flat.items())
    print(f"Total leaf params: {total_params:,}")

    print("Starting final eval...")
    val_bpb = evaluate_qwen_bpb(base_model, prep_tok, 64)
    t_eval = time.time()
    print(f"Final eval completed in {t_eval - t_start:.1f}s")

    print("---")
    print(f"val_bpb:           {val_bpb:.6f}")
    print(f"total_seconds:     {t_eval - t_start:.1f}")
    print(f"num_params_M:      {total_params / 1e6:.1f}")


if __name__ == "__main__":
    main()
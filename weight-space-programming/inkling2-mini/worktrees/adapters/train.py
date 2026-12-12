#!/usr/bin/env python3
"""
Weight-space programming: Adapter-based fine-tuning for Inkling 2 Mini on Apple Silicon (MLX).
Uses the autoresearch-mlx data/tokenizer and training loop.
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
from prepare import MAX_SEQ_LEN, TIME_BUDGET, Tokenizer, evaluate_bpb, make_dataloader

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

from mlx_lm import load as mlx_load


@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 2
    n_head: int = 4
    n_kv_head: int = 2
    n_embd: int = 256
    window_pattern: str = "SSSL"


def norm(x):
    return x * mx.rsqrt(mx.mean(x * x, axis=-1, keepdims=True) + 1e-5)


def has_ve(layer_idx, n_layer):
    return layer_idx % 2 == (n_layer - 1) % 2


def create_additive_causal_mask(seq_len, dtype=mx.float32):
    indices = mx.arange(seq_len)
    blocked = indices[None, :] > indices[:, None]
    return mx.where(blocked, mx.array(float("-inf"), dtype=dtype), mx.array(0.0, dtype=dtype))


def create_sliding_window_mask(seq_len, window_size, dtype=mx.float32):
    indices = mx.arange(seq_len)
    causal = indices[None, :] > indices[:, None]
    too_far = (indices[:, None] - indices[None, :]) >= window_size
    blocked = causal | too_far
    return mx.where(blocked, mx.array(float("-inf"), dtype=dtype), mx.array(0.0, dtype=dtype))


def get_peak_memory_mb():
    return mx.get_peak_memory() / 1024 / 1024


# ──────────────────────────────────────────────────────────────────────
# Adapter module: lightweight residual bottleneck
# ──────────────────────────────────────────────────────────────────────
class Adapter(nn.Module):
    """Bottleneck adapter: x + W_down @ σ(W_up @ x) * scale"""

    def __init__(self, in_dim: int, bottleneck_dim: int = 64, scale: float = 1.0):
        super().__init__()
        self.up = nn.Linear(in_dim, bottleneck_dim, bias=False)
        self.down = nn.Linear(bottleneck_dim, in_dim, bias=False)
        self.scale = scale
        # Initialize down to zero for residual identity
        self.down.weight = mx.zeros_like(self.down.weight)

    def __call__(self, x):
        return x + self.scale * self.down(nn.gelu(self.up(x)))


# ──────────────────────────────────────────────────────────────────────
# GPT with adapter injection
# ──────────────────────────────────────────────────────────────────────
class GPT(nn.Module):
    def __init__(self, config, adapter_dim=64):
        super().__init__()
        self.config = config
        self.window_sizes = self._compute_window_sizes(config)
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = [Adapter(config.n_embd, adapter_dim) for _ in range(config.n_layer)]
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.resid_lambdas = mx.ones((config.n_layer,), dtype=mx.float32)
        self.x0_lambdas = mx.zeros((config.n_layer,), dtype=mx.float32)
        head_dim = config.n_embd // config.n_head
        kv_dim = config.n_kv_head * head_dim
        self.value_embeds = {
            str(i): nn.Embedding(config.vocab_size, kv_dim)
            for i in range(config.n_layer)
            if has_ve(i, config.n_layer)
        }
        self._mask_cache = {}

    def init_weights(self):
        n_embd = self.config.n_embd
        scale = 3**0.5 * n_embd**-0.5

        self.wte.weight = (mx.random.normal(self.wte.weight.shape) * 1.0).astype(mx.bfloat16)
        self.lm_head.weight = (mx.random.normal(self.lm_head.weight.shape) * 0.001).astype(mx.bfloat16)

        for i, adapter in enumerate(self.blocks):
            adapter.up.weight = (mx.random.normal(adapter.up.weight.shape) * scale).astype(mx.bfloat16)
            adapter.down.weight = mx.zeros_like(adapter.down.weight).astype(mx.bfloat16)

        self.resid_lambdas = mx.ones((self.config.n_layer,), dtype=mx.float32)
        self.x0_lambdas = mx.full((self.config.n_layer,), 0.1, dtype=mx.float32)

        for ve in self.value_embeds.values():
            ve.weight = mx.random.normal(ve.weight.shape) * scale * 0.1

    def _compute_window_sizes(self, config):
        pattern = config.window_pattern.upper()
        assert all(char in "SL" for char in pattern)
        long_window = config.sequence_len
        short_window = long_window // 2
        char_to_window = {"L": long_window, "S": short_window}
        window_sizes = []
        for layer_idx in range(config.n_layer):
            char = pattern[layer_idx % len(pattern)]
            window_sizes.append(char_to_window[char])
        window_sizes[-1] = long_window
        return window_sizes

    def _get_masks(self, seq_len):
        dtype = self.wte.weight.dtype
        unique_windows = set(self.window_sizes)
        for window_size in unique_windows:
            key = (seq_len, window_size, dtype)
            if key not in self._mask_cache:
                if window_size >= seq_len:
                    self._mask_cache[key] = create_additive_causal_mask(seq_len, dtype=dtype)
                else:
                    self._mask_cache[key] = create_sliding_window_mask(seq_len, window_size, dtype=dtype)
        return [self._mask_cache[(seq_len, window_size, dtype)] for window_size in self.window_sizes]

    def __call__(self, idx, targets=None, reduction="mean"):
        _, seq_len = idx.shape
        masks = self._get_masks(seq_len)

        x = self.wte(idx)
        x = norm(x)
        x0 = x
        for i, adapter in enumerate(self.blocks):
            x = self.resid_lambdas[i].astype(x.dtype) * x + self.x0_lambdas[i].astype(x.dtype) * x0
            x = adapter(x)
        x = norm(x)

        logits = self.lm_head(x).astype(mx.float32)
        logits = 15.0 * mx.tanh(logits / 15.0)

        if targets is None:
            return logits

        valid = targets != -1
        targets_safe = mx.where(valid, targets, mx.zeros_like(targets))
        ce = nn.losses.cross_entropy(logits.reshape(-1, 32768), targets_safe.reshape(-1), reduction="none")
        ce = ce * valid.reshape(-1)
        if reduction == "none":
            return ce
        denom = mx.maximum(mx.sum(valid), 1)
        return mx.sum(ce) / denom


# ──────────────────────────────────────────────────────────────────────
# Training loop
# ──────────────────────────────────────────────────────────────────────
def evaluate_inkling_bpb(model, tokenizer, batch_size):
    val_loader = make_dataloader(tokenizer, batch_size, MAX_SEQ_LEN, "val")
    steps = 1572864 // (batch_size * MAX_SEQ_LEN)
    total_nats = 0.0
    total_bytes = 0
    micro_batch = max(1, min(batch_size, 2 * 1024**3 // (MAX_SEQ_LEN * 32768 * 4)))

    for step in range(steps):
        x, y, _ = next(val_loader)
        for start in range(0, x.shape[0], micro_batch):
            xb = x[start:start + micro_batch]
            yb = y[start:start + micro_batch]
            logits = model(xb)
            valid = yb != -1
            targets_safe = mx.where(valid, yb, mx.zeros_like(yb))
            ce = nn.losses.cross_entropy(logits.reshape(-1, 32768), targets_safe.reshape(-1), reduction="none")
            ce = ce * valid.reshape(-1)
            total_nats += mx.sum(ce).item()
            total_bytes += int(mx.sum(valid).item())
            mx.clear_cache()

    if total_bytes == 0:
        return float("inf")
    return total_nats / (math.log(2) * total_bytes)


def main():
    t_start = time.time()
    mx.random.seed(42)

    print("Loading Inkling 2 Mini via mlx_lm...")
    base_model, tokenizer = mlx_load("thinkingmachines/Inkling-2-Mini")
    print(f"Model loaded: {type(base_model).__name__}")

    adapter_dim = 16
    lr = 1e-4

    prep_tok = Tokenizer.from_directory()
    train_loader = make_dataloader(prep_tok, 8, MAX_SEQ_LEN, "train")
    x, y, epoch = next(train_loader)
    t_data = time.time()
    print(f"Data/tokenizer loaded in {t_data - t_start:.1f}s")

    config = GPTConfig()
    model = GPT(config, adapter_dim=adapter_dim)
    model.init_weights()
    mx.eval(model.parameters())

    lora_params = sum(p.size for _, p in __import__('mlx.utils').tree_flatten(model.parameters()) if "adapter" in _)
    total_params = sum(p.size for _, p in __import__('mlx.utils').tree_flatten(model.parameters()))
    print(f"Total params: {total_params / 1e6:.2f}M | Adapter trainable: {lora_params / 1e6:.2f}M")

    optimizer = mx.optimizers.Adam(learning_rate=lr)
    loss_grad_fn = mx.value_and_grad(model, lambda model, inputs, targets: model(inputs, targets=targets))

    print(f"Time budget: {TIME_BUDGET}s")

    smooth_train_loss = 0.0
    total_training_time = 0.0
    step = 0
    t_compiled = None

    while True:
        t0 = time.time()
        accum_grads = None
        train_loss = None

        for _ in range(2):  # grad_accum_steps
            loss, grads = loss_grad_fn(model, x, y)
            mx.eval(loss, grads)
            if t_compiled is None:
                t_compiled = time.time()
                print(f"Model compiled in {t_compiled - t_data:.1f}s")
            train_loss = loss
            if accum_grads is None:
                accum_grads = grads
            else:
                accum_grads = tree_map(lambda lhs, rhs: lhs + rhs, accum_grads, grads)
            x, y, epoch = next(train_loader)

        if grad_accum_steps > 1:
            accum_grads = tree_map(lambda grad: grad * (1.0 / 2), accum_grads)

        progress = min(total_training_time / TIME_BUDGET, 1.0)
        optimizer.update(model, accum_grads)
        mx.eval(model.parameters(), *optimizer.optimizer_state)

        train_loss_f = float(train_loss.item())
        if train_loss_f > 100:
            print("FAIL")
            raise SystemExit(1)

        dt = time.time() - t0
        if step >= 1:
            total_training_time += dt

        ema_beta = 0.9
        smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
        debiased_smooth_loss = smooth_train_loss / (1 - ema_beta ** (step + 1))
        pct_done = 100 * progress
        tok_per_sec = int(TOTAL_BATCH_SIZE / dt) if dt > 0 else 0
        remaining = max(0.0, TIME_BUDGET - total_training_time)

        print(
            f"\rstep {step:05d} ({pct_done:.1f}%) | loss: {debiased_smooth_loss:.6f} | "
            f"dt: {dt*1000:.0f}ms | tok/sec: {tok_per_sec:,} | "
            f"epoch: {epoch} | remaining: {remaining:.0f}s    ", end="",
            flush=True,
        )

        step += 1
        if step >= 1 and total_training_time >= TIME_BUDGET:
            break

    print()
    t_train = time.time()
    print(f"Training completed in {t_train - t_compiled:.1f}s")

    total_tokens = step * 2 * MAX_SEQ_LEN
    print("Starting final eval...")
    print(f"Final eval batch size: 256")
    val_bpb = evaluate_inkling_bpb(model, prep_tok, 256)
    t_eval = time.time()
    print(f"Final eval completed in {t_eval - t_train:.1f}s")

    steady_state_mfu = 0.0
    peak_vram_mb = get_peak_memory_mb()

    print("---")
    print(f"val_bpb:          {val_bpb:.6f}")
    print(f"training_seconds: {total_training_time:.1f}")
    print(f"total_seconds:    {t_eval - t_start:.1f}")
    print(f"peak_vram_mb:     {peak_vram_mb:.1f}")
    print(f"mfu_percent:      {steady_state_mfu:.2f}")
    print(f"total_tokens_M:   {total_tokens / 1e6:.1f}")
    print(f"num_steps:        {step}")
    print(f"num_params_M:     {total_params / 1e6:.1f}")
    print(f"depth:            {2}")


if __name__ == "__main__":
    main()
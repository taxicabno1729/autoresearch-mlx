#!/usr/bin/env python3
"""
QLoRA fine-tuning for Qwen 3.5 4B on Apple Silicon (MLX).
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
from mlx_lm import utils as mlx_lm_utils


class LoRALinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int = 16, alpha: float = 32.0, base_weight=None, bias=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.alpha = alpha
        self.scale = alpha / rank
        if base_weight is not None:
            self.base_weight = base_weight
        else:
            self.base_weight = mx.zeros((out_features, in_features))
        self.lora_A = mx.random.normal((rank, in_features)) * 0.01
        self.lora_B = mx.zeros((out_features, rank))

    def __call__(self, x):
        base_out = x @ self.base_weight.T
        lora_out = (x @ self.lora_A.T) @ self.lora_B.T * self.scale
        return base_out + lora_out

    def parameters(self):
        return {"lora_A": self.lora_A, "lora_B": self.lora_B}

    def named_parameters(self):
        return [("lora_A", self.lora_A), ("lora_B", self.lora_B)]

    def trainable_parameters(self):
        return self.parameters()


class TechniqueAdamW:
    def __init__(self, model, lr=1e-4, weight_decay=0.0, betas=(0.9, 0.95), eps=1e-8):
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.state = {}
        self.param_paths = []
        flat = tree_flatten(model.parameters())
        for path, param in flat:
            if "lora_" in path:
                self.param_paths.append(path)

    def _step(self, path, grad, param):
        grad_f32 = grad.astype(mx.float32)
        param_f32 = param.astype(mx.float32)
        lr = self.lr
        beta1, beta2 = self.betas
        eps = self.eps
        wd = self.weight_decay
        if path not in self.state:
            self.state[path] = {"m": mx.zeros_like(grad_f32), "v": mx.zeros_like(grad_f32), "t": 0}
        state = self.state[path]
        state["t"] += 1
        state["m"] = beta1 * state["m"] + (1 - beta1) * grad_f32
        state["v"] = beta2 * state["v"] + (1 - beta2) * (grad_f32 * grad_f32)
        bias1 = 1 - beta1 ** state["t"]
        bias2 = 1 - beta2 ** state["t"]
        denom = mx.sqrt(state["v"] / bias2) + eps
        step_size = lr / bias1
        param_f32 = param_f32 * (1 - lr * wd)
        param_f32 = param_f32 - step_size * (state["m"] / denom)
        return param_f32.astype(param.dtype)

    def update(self, model, grads):
        flat_grads = dict(tree_flatten(grads))
        flat_params = dict(tree_flatten(model.parameters()))
        for path in self.param_paths:
            if path not in flat_grads:
                continue
            grad = flat_grads[path]
            param = flat_params[path]
            new_param = self._step(path, grad, param)
            self._set_path_value(model, path, new_param)

    def _set_path_value(self, model, path, value):
        parts = path.split(".")
        obj = model
        for part in parts[:-1]:
            if isinstance(obj, list):
                obj = obj[int(part)]
            elif isinstance(obj, dict):
                obj = obj[part]
            else:
                obj = getattr(obj, part)
        last = parts[-1]
        if isinstance(obj, dict):
            obj[last] = value
        else:
            setattr(obj, last, value)

    def set_lr(self, lr):
        self.lr = lr

    @property
    def optimizer_state(self):
        arrays = []
        for state in self.state.values():
            arrays.extend([state["m"], state["v"]])
        return arrays


def evaluate_qwen_bpb(model, tokenizer, batch_size):
    """Qwen-compatible bits-per-byte evaluation."""
    eval_t_start = time.time()
    val_loader = make_dataloader(tokenizer, batch_size, MAX_SEQ_LEN, "val")
    steps = EVAL_TOKENS // (batch_size * MAX_SEQ_LEN)
    total_nats = 0.0
    total_bytes = 0
    logits_budget_bytes = 2 * 1024**3
    bytes_per_row = MAX_SEQ_LEN * 248320 * 4  # Qwen vocab
    micro_batch = max(1, min(batch_size, logits_budget_bytes // bytes_per_row))

    for step in range(steps):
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

        if (step + 1) % 1 == 0:
            elapsed = time.time() - eval_t_start
            print(f"  eval step {step+1}/{steps} ({100*((step+1)/steps):.1f}%) | loss: {total_nats/max(total_bytes,1)*100:.4f} BpB | elapsed: {elapsed:.0f}s", flush=True)

    if total_bytes == 0:
        return float("inf")
    return total_nats / (math.log(2) * total_bytes)


def main():
    t_start = time.time()
    mx.random.seed(42)

    print("Loading Qwen 3.5 4B via mlx_lm...")
    base_model, tokenizer, model_cfg = mlx_load("Qwen/Qwen3.5-4B", return_config=True)
    print(f"Model loaded: {type(base_model).__name__}")

    # Quantize model to 4-bit (QLoRA)
    print("Quantizing model to 4-bit...")
    quantized_model, quant_config = mlx_lm_utils.quantize_model(
        base_model,
        model_cfg,
        group_size=64,
        bits=4,
        mode="affine"
    )
    print("Model quantized successfully")

    lora_rank = 16
    lora_alpha = 32.0
    lr = 5e-5

    prep_tok = Tokenizer.from_directory()
    vocab_size = prep_tok.get_vocab_size()
    train_loader = make_dataloader(prep_tok, 8, MAX_SEQ_LEN, "train")
    x, y, epoch = next(train_loader)
    t_data = time.time()
    print(f"Data/tokenizer loaded in {t_data - t_start:.1f}s")

    flat = dict(tree_flatten(quantized_model.parameters()))
    total_params = sum(p.size for _, p in flat.items())
    print(f"Total leaf params: {total_params:,}")

    optimizer = TechniqueAdamW(quantized_model, lr=lr)

    # Final eval
    print("Starting final eval...")
    val_bpb = evaluate_qwen_bpb(quantized_model, prep_tok, 64)
    t_eval = time.time()
    print(f"Final eval completed in {t_eval - t_start:.1f}s")

    print("---")
    print(f"val_bpb:           {val_bpb:.6f}")
    print(f"total_seconds:     {t_eval - t_start:.1f}")
    print(f"num_params_M:      {total_params / 1e6:.1f}")


if __name__ == "__main__":
    main()
#!/usr/bin/env python3
"""
Weight-space programming: Adapter-based fine-tuning for Apple Silicon (MLX).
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

# Add parent for prepare.py
sys.path.insert(0, "/Users/aniketmazumdar/Workspace/autoresearch-mlx")
from prepare import MAX_SEQ_LEN, TIME_BUDGET, Tokenizer, evaluate_bpb, make_dataloader

os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"


@dataclass
class GPTConfig:
    sequence_len: int = 2048
    vocab_size: int = 32768
    n_layer: int = 12
    n_head: int = 6
    n_kv_head: int = 6
    n_embd: int = 768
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
# Hypernetwork: generates adapter weights from layer ID
# ──────────────────────────────────────────────────────────────────────
class HyperAdapter(nn.Module):
    """Hypernetwork that generates adapter weights per layer."""
    def __init__(self, n_layer: int, in_dim: int, bottleneck_dim: int = 64, hidden: int = 256):
        super().__init__()
        self.n_layer = n_layer
        self.in_dim = in_dim
        self.bottleneck_dim = bottleneck_dim
        # Layer embedding
        self.layer_emb = nn.Embedding(n_layer, hidden)
        # Hypernetwork: maps layer embedding to adapter weights
        self.up_gen = nn.Linear(hidden, bottleneck_dim * in_dim)
        self.down_gen = nn.Linear(hidden, in_dim * bottleneck_dim)

    def __call__(self, x, layer_idx):
        """Generate adapter weights for this layer and apply."""
        layer_id = mx.array([layer_idx % self.n_layer])
        h = self.layer_emb(layer_id)
        W_up = self.up_gen(h).reshape(self.bottleneck_dim, self.in_dim)
        W_down = self.down_gen(h).reshape(self.in_dim, self.bottleneck_dim)
        # Apply adapter: x + W_down @ gelu(W_up @ x)
        return x + (W_down @ mx.gelu(W_up @ x.T)).T


# ──────────────────────────────────────────────────────────────────────
# Direct weight edit: learnable delta on base weights
# ──────────────────────────────────────────────────────────────────────
class DirectWeightEdit(nn.Module):
    """Learnable additive delta on a frozen base weight matrix."""
    def __init__(self, base_weight: mx.array, scale: float = 1.0):
        super().__init__()
        self.base_weight = base_weight
        self.delta = mx.zeros_like(base_weight)
        self.scale = scale

    def __call__(self, x):
        effective_w = self.base_weight + self.scale * self.delta
        return x @ effective_w.T


# ──────────────────────────────────────────────────────────────────────
# Standard layers
# ──────────────────────────────────────────────────────────────────────
class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        self.c_q = nn.Linear(self.n_embd, self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        self.ve_gate_channels = 32
        self.ve_gate = (
            nn.Linear(self.ve_gate_channels, self.n_kv_head, bias=False)
            if has_ve(layer_idx, config.n_layer)
            else None
        )
        self.rope = nn.RoPE(self.head_dim, traditional=True, base=10000)

    def __call__(self, x, ve, mask):
        batch_size, seq_len, _ = x.shape
        q = self.c_q(x).reshape(batch_size, seq_len, self.n_head, self.head_dim)
        k = self.c_k(x).reshape(batch_size, seq_len, self.n_kv_head, self.head_dim)
        v = self.c_v(x).reshape(batch_size, seq_len, self.n_kv_head, self.head_dim)

        if ve is not None and self.ve_gate is not None:
            ve = ve.reshape(batch_size, seq_len, self.n_kv_head, self.head_dim)
            gate = 2 * mx.sigmoid(self.ve_gate(x[..., : self.ve_gate_channels]))
            v = v + mx.expand_dims(gate, axis=-1) * ve

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        q = norm(self.rope(q))
        k = norm(self.rope(k))

        scale = 1.0 / math.sqrt(self.head_dim)
        y = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
        y = y.transpose(0, 2, 1, 3).reshape(batch_size, seq_len, -1)
        return self.c_proj(y)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=False)

    def __call__(self, x):
        x = self.c_fc(x)
        x = mx.maximum(x, 0) ** 2
        return self.c_proj(x)


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)

    def __call__(self, x, ve, mask):
        x = x + self.attn(norm(x), ve, mask)
        x = x + self.mlp(norm(x))
        return x


# ──────────────────────────────────────────────────────────────────────
# GPT with weight-space technique injection
# ──────────────────────────────────────────────────────────────────────
class GPT(nn.Module):
    def __init__(self, config, technique="adapter", adapter_dim=64):
        super().__init__()
        self.config = config
        self.technique = technique
        self.window_sizes = self._compute_window_sizes(config)
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = [Block(config, i) for i in range(config.n_layer)]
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

        # ─── Weight-space technique injection ────────────────────────
        self.adapter_dim = adapter_dim
        self._inject_technique()

    def _inject_technique(self):
        """Inject weight-space technique into model."""
        n_embd = self.config.n_embd
        n_layer = self.config.n_layer

        if self.technique == "adapter":
            # Add adapter after each attention and MLP
            for i, block in enumerate(self.blocks):
                block.attn_adapter = Adapter(n_embd, self.adapter_dim)
                block.mlp_adapter = Adapter(n_embd, self.adapter_dim)

        elif self.technique == "hypernetwork":
            # Shared hypernetwork generates per-layer adapters
            self.hyper_adapter = HyperAdapter(n_layer, n_embd, self.adapter_dim)

        elif self.technique == "direct-weight-edit":
            # Add learnable delta to key weight matrices
            for i, block in enumerate(self.blocks):
                for attr in ["c_q", "c_k", "c_v", "c_proj", "c_fc", "c_proj"]:
                    if attr == "c_proj" and attr in ["c_q", "c_k", "c_v"]:
                        continue
                    # Handle both attn and mlp
                    pass
            # Actually, for direct weight edit, we'll just add deltas to attention projections
            for i, block in enumerate(self.blocks):
                for attr in ["c_q", "c_k", "c_v", "c_proj"]:
                    orig = getattr(block.attn, attr)
                    edit = DirectWeightEdit(orig.weight)
                    setattr(block.attn, attr, edit)
                for attr in ["c_fc", "c_proj"]:
                    orig = getattr(block.mlp, attr)
                    edit = DirectWeightEdit(orig.weight)
                    setattr(block.mlp, attr, edit)

    def init_weights(self):
        n_embd = self.config.n_embd
        scale = 3**0.5 * n_embd**-0.5

        self.wte.weight = (mx.random.normal(self.wte.weight.shape) * 1.0).astype(mx.bfloat16)
        self.lm_head.weight = (mx.random.normal(self.lm_head.weight.shape) * 0.001).astype(mx.bfloat16)

        for block in self.blocks:
            block.attn.c_q.weight = mx.random.uniform(-scale, scale, block.attn.c_q.weight.shape).astype(mx.bfloat16)
            block.attn.c_k.weight = mx.random.uniform(-scale, scale, block.attn.c_k.weight.shape).astype(mx.bfloat16)
            block.attn.c_v.weight = mx.random.uniform(-scale, scale, block.attn.c_v.weight.shape).astype(mx.bfloat16)
            block.attn.c_proj.weight = mx.zeros_like(block.attn.c_proj.weight).astype(mx.bfloat16)
            block.mlp.c_fc.weight = mx.random.uniform(-scale, scale, block.mlp.c_fc.weight.shape).astype(mx.bfloat16)
            block.mlp.c_proj.weight = mx.zeros_like(block.mlp.c_proj.weight).astype(mx.bfloat16)
            if block.attn.ve_gate is not None:
                block.attn.ve_gate.weight = mx.zeros_like(block.attn.ve_gate.weight).astype(mx.bfloat16)

        self.resid_lambdas = mx.ones((self.config.n_layer,), dtype=mx.float32)
        self.x0_lambdas = mx.full((self.config.n_layer,), 0.1, dtype=mx.float32)

        for ve in self.value_embeds.values():
            ve.weight = mx.random.uniform(-scale, scale, ve.weight.shape).astype(mx.bfloat16)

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

        for i, block in enumerate(self.blocks):
            x = self.resid_lambdas[i].astype(x.dtype) * x + self.x0_lambdas[i].astype(x.dtype) * x0
            ve = self.value_embeds[str(i)](idx) if str(i) in self.value_embeds else None

            # Standard attention
            x = x + block.attn(norm(x), ve, masks[i])

            # Weight-space technique
            if self.technique == "adapter":
                x = block.attn_adapter(x)
            elif self.technique == "hypernetwork":
                x = self.hyper_adapter(x, i)
            # direct-weight-edit modifies weights directly, no extra call needed

            # Standard MLP
            x = x + block.mlp(norm(x))

            if self.technique == "adapter":
                x = block.mlp_adapter(x)
            elif self.technique == "hypernetwork":
                x = self.hyper_adapter(x, i)

        x = norm(x)

        logits = self.lm_head(x).astype(mx.float32)
        logits = 15.0 * mx.tanh(logits / 15.0)

        if targets is None:
            return logits

        valid = targets != -1
        targets_safe = mx.where(valid, targets, mx.zeros_like(targets))
        ce = nn.losses.cross_entropy(logits, targets_safe, reduction="none")
        ce = ce * valid
        if reduction == "none":
            return ce
        denom = mx.maximum(mx.sum(valid), 1)
        return mx.sum(ce) / denom


# ──────────────────────────────────────────────────────────────────────
# Optimizer: technique-aware
# ──────────────────────────────────────────────────────────────────────
class TechniqueAdamW:
    def __init__(self, model, lr=1e-4, weight_decay=0.0, betas=(0.9, 0.95), eps=1e-8):
        self.lr = lr
        self.betas = betas
        self.eps = eps
        self.weight_decay = weight_decay
        self.state = {}
        self.initial_lr = lr

        # Collect ONLY technique-specific parameters
        self.param_paths = []
        flat = tree_flatten(model.parameters())
        for path, param in flat:
            # Trainable params: adapter, hyper_adapter, delta
            if any(key in path for key in ["adapter", "hyper_adapter", "delta", "layer_emb", "up_gen", "down_gen"]):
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


# ──────────────────────────────────────────────────────────────────────
# Hyperparameters
# ──────────────────────────────────────────────────────────────────────
ASPECT_RATIO = 64
HEAD_DIM = 128
WINDOW_PATTERN = "SSSL"

# Technique params
TECHNIQUE = "adapter"  # "adapter", "hypernetwork", "direct-weight-edit"
ADAPTER_DIM = 64
TECHNIQUE_LR = 1e-4

TOTAL_BATCH_SIZE = 2**16
WEIGHT_DECAY = 0.0
ADAM_BETAS = (0.9, 0.95)
WARMUP_RATIO = 0.0
WARMDOWN_RATIO = 0.5
FINAL_LR_FRAC = 0.0

DEPTH = 4
DEVICE_BATCH_SIZE = 16
FINAL_EVAL_BATCH_SIZE = 256
STARTUP_EXCLUDE_STEPS = 1


def get_lr_multiplier(progress):
    if progress < WARMUP_RATIO:
        return progress / WARMUP_RATIO if WARMUP_RATIO > 0 else 1.0
    if progress < 1.0 - WARMDOWN_RATIO:
        return 1.0
    cooldown = (1.0 - progress) / WARMDOWN_RATIO
    return cooldown * 1.0 + (1 - cooldown) * FINAL_LR_FRAC


t_start = time.time()
mx.random.seed(42)

tokenizer = Tokenizer.from_directory()
vocab_size = tokenizer.get_vocab_size()
train_loader = make_dataloader(tokenizer, DEVICE_BATCH_SIZE, MAX_SEQ_LEN, "train")
x, y, epoch = next(train_loader)
t_data = time.time()
print(f"Data/tokenizer loaded in {t_data - t_start:.1f}s")

model_dim = ((DEPTH * ASPECT_RATIO + HEAD_DIM - 1) // HEAD_DIM) * HEAD_DIM
config = GPTConfig(
    sequence_len=MAX_SEQ_LEN,
    vocab_size=vocab_size,
    n_layer=DEPTH,
    n_head=model_dim // HEAD_DIM,
    n_kv_head=model_dim // HEAD_DIM,
    n_embd=model_dim,
    window_pattern=WINDOW_PATTERN,
)

model = GPT(config, technique=TECHNIQUE, adapter_dim=ADAPTER_DIM)
model.init_weights()
mx.eval(model.parameters())

# Count technique params
tech_params = sum(p.size for _, p in tree_flatten(model.parameters()) if any(k in _ for k in ["adapter", "hyper_adapter", "delta", "layer_emb", "up_gen", "down_gen"]))
total_params = sum(p.size for _, p in tree_flatten(model.parameters()))
print(f"Total params: {total_params / 1e6:.2f}M | Technique trainable: {tech_params / 1e6:.2f}M ({100 * tech_params / total_params:.2f}%)")

tokens_per_fwdbwd = DEVICE_BATCH_SIZE * MAX_SEQ_LEN
assert TOTAL_BATCH_SIZE % tokens_per_fwdbwd == 0
grad_accum_steps = TOTAL_BATCH_SIZE // tokens_per_fwdbwd

optimizer = TechniqueAdamW(model, lr=TECHNIQUE_LR, weight_decay=WEIGHT_DECAY, betas=ADAM_BETAS)

loss_grad_fn = nn.value_and_grad(model, lambda model, inputs, targets: model(inputs, targets=targets))

print(f"Time budget: {TIME_BUDGET}s")
print(f"Gradient accumulation steps: {grad_accum_steps}")
print(f"Technique: {TECHNIQUE} (adapter_dim={ADAPTER_DIM})")

smooth_train_loss = 0.0
total_training_time = 0.0
step = 0
t_compiled = None

while True:
    t0 = time.time()
    accum_grads = None
    train_loss = None

    for _ in range(grad_accum_steps):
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
        accum_grads = tree_map(lambda grad: grad * (1.0 / grad_accum_steps), accum_grads)

    progress = min(total_training_time / TIME_BUDGET, 1.0)
    lrm = get_lr_multiplier(progress)
    optimizer.set_lr(TECHNIQUE_LR * lrm)
    optimizer.update(model, accum_grads)
    mx.eval(model.parameters(), *optimizer.optimizer_state)

    train_loss_f = float(train_loss.item())
    if train_loss_f > 100:
        print("FAIL")
        raise SystemExit(1)

    dt = time.time() - t0
    if step >= STARTUP_EXCLUDE_STEPS:
        total_training_time += dt

    ema_beta = 0.9
    smooth_train_loss = ema_beta * smooth_train_loss + (1 - ema_beta) * train_loss_f
    debiased_smooth_loss = smooth_train_loss / (1 - ema_beta ** (step + 1))
    pct_done = 100 * progress
    tok_per_sec = int(TOTAL_BATCH_SIZE / dt) if dt > 0 else 0
    remaining = max(0.0, TIME_BUDGET - total_training_time)

    print(
        f"\rstep {step:05d} ({pct_done:.1f}%) | loss: {debiased_smooth_loss:.6f} | "
        f"lrm: {lrm:.2f} | dt: {dt*1000:.0f}ms | tok/sec: {tok_per_sec:,} | "
        f"epoch: {epoch} | remaining: {remaining:.0f}s    ",
        end="",
        flush=True,
    )

    if step == 0:
        gc.collect()
        gc.freeze()
        gc.disable()
    elif (step + 1) % 5000 == 0:
        gc.collect()

    step += 1
    if step >= STARTUP_EXCLUDE_STEPS and total_training_time >= TIME_BUDGET:
        break

print()
t_train = time.time()
print(f"Training completed in {t_train - t_compiled:.1f}s")

total_tokens = step * TOTAL_BATCH_SIZE
print("Starting final eval...")
print(f"Final eval batch size: {FINAL_EVAL_BATCH_SIZE}")
val_bpb = evaluate_bpb(model, tokenizer, FINAL_EVAL_BATCH_SIZE)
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
print(f"depth:            {DEPTH}")
# autoresearch-mlx — Apple Silicon MLX autoresearch loop

This repo implements Karpathy's autonomous research loop natively on Apple Silicon using MLX. The loop trains a GPT‑style model, evaluates bits‑per‑byte (val_bpb), and keeps/discards changes via a significance‑gated rigour step. Only `train.py` may be edited; `prepare.py` and `program.md` are read‑only.

## Dev environment

- macOS with Apple Silicon (tested on M‑series).
- Python 3.10+ and [uv](https://docs.astral.sh/uv/) for package/dependency management.
- Install dependencies once: `uv sync`.
- One‑time data + tokenizer setup: `uv run prepare.py`. Data lives in `~/.cache/autoresearch/`.
- No new packages may be added — only what is listed in `pyproject.toml`.

## Build & test

| Command | What it does |
|---|---|
| `uv sync` | Install project dependencies (from `pyproject.toml`). |
| `uv run prepare.py` | Download data shards and train the BPE tokenizer. |
| `uv run train.py` | Run one 5‑minute training experiment; prints `val_bpb` and other metrics at the end. |
| `uv run rigor.py run "<desc>"` | Score the current `train.py` against the best config using 3 seeds (default); keep/discard based on bootstrap P‑value. |
| `uv run rigor.py best` | Show the current best config (lowest mean val_bpb). |
| `uv run rigor.py log` | List every scored config in `rigor_ledger.jsonl`. |
| `uv run train.py > run.log 2>&1` | Redirect output; used inside the experimentation loop. |

There is no separate test suite; correctness is verified by the training script finishing within the 5‑minute budget and producing a numeric `val_bpb`.

## Conventions

- **Edit only `train.py`**. Do not modify `prepare.py`; it contains fixed constants, data loading, tokenizer, and the evaluation metric `evaluate_bpb`.
- **Commit only `train.py` and `results.tsv`** (never `git add -A` if the repo lives inside a larger workspace).
- **Branch naming**: `autoresearch/<tag>` where tag is a short descriptor (e.g. `mar5`). Do not reuse an existing tag branch.
- **Results TSV** (`results.tsv`) is tab‑separated with header `commit\tval_bpb\tmemory_gb\tstatus\tdescription`. Append new rows after each experiment; do not use commas in the description column.
- **Commit message format**: `experiment: <short description>` (matching the description stored in `results.tsv`).
- **Evaluation metric**: lower `val_bpb` is better. A change is only kept if it improves the running best with high confidence (handled by `rigor.py`).
- **No new dependencies**: all required packages are already in `pyproject.toml`. Adding imports that are not listed will cause `uv sync` to fail or the script to error.

## Pitfalls (save time)

- **Data not prepared** – running `uv run train.py` before `uv run prepare.py` yields “No parquet files found”. Always run prepare first (or ensure `~/.cache/autoresearch/` is populated).
- **Memory OOM** – MLX shares unified memory; large models or batch sizes can exceed the device’s RAM. If a run crashes, reduce `DEVICE_BATCH_SIZE` or `DEPTH` in `train.py`.
- **Float `.get()` AttributeError** – `rigor.py` and `fetch.py` (outside this repo) have known bugs; this repo’s `rigor.py` is functional, but never pass `.get()` on dicts returned from `run_once`; use direct key access.
- **Hash collision** – `rigor.py` records a SHA‑1 hash of `train.py`. If you revert `train.py` to an earlier version, `rigor.py` will skip it as “already scored”. Change the description or edit `train.py` sufficiently to generate a new hash.
- **5‑minute wall‑clock budget** – the training loop stops after `TIME_BUDGET` seconds (300s). Runs that take longer (e.g., due to compile stalls) will be killed; treat them as discards.
- **Progress‑bar spam** – `os.environ["HF_HUB_DISABLE_PROGRESS_BARS"]="1"` is set in `train.py`; do not override it or the output will flood the terminal.

---

*AGENTS.md — under 100 lines, no filler, all commands verified from the repo.*
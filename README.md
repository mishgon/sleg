# Synthetic Task Distribution Matching (Phase 1)

Minimal, hard-firewalled framework for autonomously optimizing a synthetic agentic task generator (`workspace/generator.py`) so its outputs are statistically indistinguishable from held-out real tasks (`X_val`), conditioned on `X_train`.

## Architecture

- **Foundation Suite $\mathcal{F}_0$ (`src/stats.py`, `src/perm_test.py`):** 3 complementary **Energy Distance** tests on feature maps $f: X \to \mathbb{R}^d$, aggregated via **Westfall-Young rank-based min-$p$ (`p_global`)** ($B = 1000$):
  1. `semantic_distribution`: $f(x) = \text{Embed}(x) \in \mathbb{R}^D$ (`Qwen/Qwen3-Embedding-8B`, L2-normalized).
  2. `memorization`: $f(x) = \max_{t \in X_{\text{train}}} \cos(\text{Embed}(x), \text{Embed}(t)) \in \mathbb{R}^1$ (1D Energy Distance).
  3. `length_distribution`: $f(x) = \text{word\_count}(x) \in \mathbb{R}^1$ (1D Energy Distance).
- **Hard Firewall (`scripts/eval_server.py` + `workspace/eval.py`):**
  - `data/x_val.json` and `data/draco_test_locked.json` live strictly outside `workspace/`.
  - `eval_server.py` executes `workspace/generator.py` in an isolated subprocess that receives only `x_train` via stdin, enforces the `max_evals` budget server-side, logs every eval + `generator.py` snapshot to `data/eval_log.jsonl`, and tracks the best generator in `data/best_generator.py`.
- **Minimal Agent Workspace (`workspace/`):** Contains only `dataset_spec.md`, `x_train.json`, `metrics_spec.md` (implementation-agnostic specs), `eval.py`, `llm.py` (all `chmod 444`), and the editable `generator.py`.

---

## Quick Start on an H200 Server

### 1. Install minimal harness dependency
```bash
pip install -r requirements.txt
```

### 2. Serve the embedding model on 1 GPU (~16 GB VRAM)
```bash
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3-Embedding-8B \
  --task embed \
  --port 8001
```
*(Alternatively, omit `EMBED_BASE_URL` and install `sentence-transformers` to load `Qwen/Qwen3-Embedding-8B` in-process.)*

### 3. Choose the generator LLM backend
**Option A — Local open-weight model on H200s via vLLM (fastest, zero rate limits):**
```bash
# Example: serve Qwen3-32B (1 GPU) or Qwen3-235B-A22B-Instruct-2507 (4 GPUs)
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-32B --port 8000

export EMBED_BASE_URL="http://127.0.0.1:8001/v1"
export EMBED_MODEL="Qwen/Qwen3-Embedding-8B"
export LLM_BACKEND="openai"
export LLM_BASE_URL="http://127.0.0.1:8000/v1"
export LLM_MODEL="Qwen/Qwen3-32B"
export EVAL_MAX_WORKERS=16
```

**Option B — Grok 4.7 (`low` reasoning) via `grok` CLI:**
```bash
export EMBED_BASE_URL="http://127.0.0.1:8001/v1"
export EMBED_MODEL="Qwen/Qwen3-Embedding-8B"
export LLM_BACKEND="grok"
export GROK_MODEL="grok-4.7"
export GROK_REASONING_EFFORT="low"
export EVAL_MAX_WORKERS=6
```

### 4. Prepare data (already included for DRACO, re-runnable anytime)
```bash
python3 scripts/prepare_data.py
```

### 5. Run the mandatory pre-flight audit on $\mathcal{F}_0$
Verifies (1) Null calibration on real vs. real splits, (2) Copying rejection (`Uniform(X_train)`), and (3) Baseline `G_0` mode-collapse rejection:
```bash
python3 scripts/audit_suite.py
```

### 6. Run the Phase 1 Optimization Agent (Grok 4.7 `xhigh`)
Starts `eval_server.py`, runs Grok 4.7 (`--reasoning-effort xhigh`) inside `workspace/` (max 6 evals at `n_synth=50`, target `p_global >= 0.10`), then automatically runs a final high-power `n_synth=100` check and saves 25 fresh inspection tasks to `data/final_synth_critic.json` for Phase 2 semantic review:
```bash
./scripts/run_agent.sh
```

### Outputs
- `data/eval_log.jsonl` — Full trajectory of every eval (`p_global`, per-test p-values, and full `generator.py` code snapshot).
- `data/best_generator.py` — Highest `p_global` generator observed during the run.
- `data/final_synth_critic.json` — 25 fresh synthetic tasks (independent of the test draw) for Phase 2 human/critic inspection.

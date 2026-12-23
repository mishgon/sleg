# Synthetic Task Distribution Matching (Phase 1)

Minimal, isolated-evaluator framework for autonomously optimizing a synthetic agentic task generator (`workspace/generator.py`) so its outputs are statistically indistinguishable from held-out real tasks (`X_val`), conditioned on `X_train`.

## Architecture

- **Foundation Suite $\mathcal{F}_0$ (`src/stats.py`, `src/perm_test.py`):** 3 complementary **Energy Distance** tests on feature maps $f: X \to \mathbb{R}^d$, aggregated via **Westfall-Young rank-based min-p (`p_global`)** ($B = 1000$):
  1. `semantic_distribution`: $f(x) = \text{Embed}(x) \in \mathbb{R}^D$ (`Qwen/Qwen3-Embedding-8B`, L2-normalized).
  2. `memorization`: $f(x) = \max_{t \in X_{\text{train}}} \cos(\text{Embed}(x), \text{Embed}(t)) \in \mathbb{R}^1$ (1D Energy Distance).
  3. `length_distribution`: $f(x) = \text{wordcount}(x) \in \mathbb{R}^1$ (1D Energy Distance).
- **Isolated Evaluator (`scripts/eval_server.py` + `workspace/eval.py`):**
  - `data/x_val.json` and `data/draco_test_locked.json` live strictly outside `workspace/` (trusted-server isolation).
  - `eval_server.py` executes `workspace/generator.py` in an isolated subprocess that receives only `x_train` via stdin, enforces `max_evals` server-side, logs every attempt + `generator.py` snapshot to `data/runs/<run_id>/eval_log.jsonl`, and tracks the best generator in `data/runs/<run_id>/best_generator.py` (with Pareto tie-breaking on raw Energy Distances).
- **4-Way Domain-Stratified Split (`25 / 25 / 25 / 25`):**
  - `X_train` (`workspace/x_train.json`): 25 real tasks passed as input to `generate_one`.
  - `X_val` (`workspace/x_val.json`): 25 real tasks visible to the Researcher for local validation and failure analysis.
  - `X_test_public` (`data/x_test_public.json`): 25 hidden real tasks behind `eval_server.py` used during search (stops on first PASS).
  - `X_test_private` (`data/x_test_private.json`): 25 locked real tasks evaluated **once** after PASS to confirm no overfitting to `X_test_public`.
- **White-Box Metrics / Black-Box Test Splits (`workspace/`):** Contains `dataset_spec.md`, `x_train.json`, `x_val.json`, `eval.py`, `llm.py`, and the exact metric implementation (`embed.py`, `stats.py`, `perm_test.py`, all synced from `src/` and `chmod 444`), plus the editable `generator.py`. The Researcher may use `embed.py`/`stats.py`/`perm_test.py` for local analysis on `X_train`/`X_val`, while `eval_server.py` blocks importing them inside `generate_one` at eval time.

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
**Option A — OpenRouter (lets the agent try or mix an allowlisted pool of models):**
```bash
export EMBED_BASE_URL="http://127.0.0.1:8001/v1"
export EMBED_MODEL="Qwen/Qwen3-Embedding-8B"
export LLM_BACKEND="openai"
export LLM_BASE_URL="https://openrouter.ai/api/v1"
export LLM_API_KEY="$OPENROUTER_API_KEY"
export LLM_MODEL="x-ai/grok-4.7"   # default model if generator.py omits model=...
# Recommended 5-lab pool (verify exact OpenRouter slugs via GET /api/v1/models):
export LLM_ALLOWED_MODELS="anthropic/claude-sonnet-5.5,google/gemini-helium,openai/gpt-6.1-terra,x-ai/grok-4.7,z-ai/glm-5.3-flash"
export EVAL_MAX_WORKERS=8
```

**Option B — Local open-weight model on H200s via vLLM (fastest, zero rate limits):**
```bash
# Example: serve Qwen4-35B or DeepSeek-V4 / GLM-5.3 on H200s
CUDA_VISIBLE_DEVICES=1 vllm serve <hf-model-id> --port 8000

export EMBED_BASE_URL="http://127.0.0.1:8001/v1"
export EMBED_MODEL="Qwen/Qwen3-Embedding-8B"
export LLM_BACKEND="openai"
export LLM_BASE_URL="http://127.0.0.1:8000/v1"
export LLM_MODEL="<hf-model-id>"
export EVAL_MAX_WORKERS=16
```

**Option C — Grok 4.7 (`low` reasoning) via `grok` CLI:**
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

### 5. Run the pre-flight audit & one-time `G_0` baseline
Verifies (1) Null calibration on real vs. real splits, (2) Per-test sensitivity on controlled defects (copying, diversity/domain collapse, length collapse), and (3) measures the immutable `G_0` baseline once before a series of runs (re-run whenever the default model, `G_0` prompt, data split, or evaluation suite changes):
```bash
python3 scripts/audit_suite.py --eval-g0
```

### 6. Run the Phase 1 Optimization Agent (Grok 4.7 `xhigh`)
Starts `eval_server.py` in a fresh `data/runs/<run_id>/` directory, resets `workspace/generator.py` to immutable `scripts/g0_baseline.py`, runs Grok 4.7 (`--reasoning-effort xhigh`, `max_turns=300`) inside `workspace/` (defaults: `30` completed evals, `40` total attempts, `n_synth=50`, stops immediately on first `p_global >= 0.10`). On PASS, generates 25 fresh tasks into `data/runs/<run_id>/final_synth_critic.json` for manual inspection (no extra scoring; `draco_test_locked.json` remains untouched). If budget is exhausted without PASS, saves the best candidate and history without generating the final 25-task sample:
```bash
./scripts/run_agent.sh
```

### Outputs (per run in `data/runs/<run_id>/`)
- `run_config.json` — Resolved `llm_config`, budgets (`max_evals`, `max_attempts`, `agent_max_turns`), and `n_synth`.
- `eval_log.jsonl` — Full trajectory of every attempt (`attempt_id`, `eval_index`, `p_global`, raw `ED`, per-test p-values, `batch_file`, and `generator.py` snapshot).
- `batches/` — Exact persisted synthetic task arrays + `task_seeds` for every completed eval.
- `best_generator.py` & `best_metadata.json` — Locked finalist (`status: PASS | NO_PASS`, `run_id`, `eval_index`, `sha256`, `llm_config`, metrics).
- `private_test_report.json` — Single-shot confirmation report on locked `X_test_private` (run automatically on PASS).
- `final_synth_critic.json` — 25 fresh synthetic tasks generated on PASS (separate seed stream, no scoring) for manual inspection.

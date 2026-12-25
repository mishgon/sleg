# Synthetic Task Distribution Matching (Phase 1)

Minimal, isolated-evaluator framework for autonomously designing a synthetic agentic task generator (`workspace/generator.py`) so its outputs are statistically indistinguishable from held-out real tasks (`X_test_public` / `X_test_private`), conditioned on `X_dev`.

## Architecture

- **Foundation Suite $\mathcal{F}_0$ (`src/stats.py`, `src/perm_test.py`):** 6 complementary permutation tests (all computed from texts + `Qwen/Qwen3-Embedding-8B` embeddings, zero extra LLM calls), aggregated via **Westfall-Young rank-based min-p (`p_global`)** ($B = 1000$):
  1. `semantic_distribution`: Energy Distance on $f(x) = \text{Embed}(x) \in \mathbb{R}^D$ (L2-normalized).
  2. `memorization`: 1D Energy Distance on $f(x) = \max_{t \in X_{\text{dev}}} \cos(\text{Embed}(x), \text{Embed}(t))$.
  3. `length_distribution`: 1D Energy Distance on $f(x) = \text{wordcount}(x)$.
  4. `tail_coverage`: Mean embedding distance of the worst-covered 20% real tasks to their nearest synthetic task (catches missing rare modes).
  5. `local_diversity`: 1D Wasserstein-1 distance between intra-group nearest-neighbor embedding distances (catches template clusters & near-duplicates).
  6. `lexical_copying`: 1D Energy Distance on max 5-gram Jaccard overlap with $X_{\text{dev}}$ (catches verbatim phrase reuse).
- **Isolated Evaluator (`scripts/eval_server.py` + `workspace/eval.py`):**
  - `data/x_test_public.json` and `data/x_test_private.json` live outside `workspace/` (process/contract isolation for trusted-agent experiments; not an OS container sandbox).
  - `eval_server.py` stages the exact submitted `generator.py` source in a fresh temporary directory containing ONLY `{generator.py, llm.py, query-only x_dev.json}` (with `EMBED_*` and `PYTHONPATH` stripped), enforces the public leaderboard submission budget (`max_evals = 5`, `max_attempts = 10`), logs every attempt + `generator.py` snapshot to `data/runs/<run_id>/eval_log.jsonl`, and tracks the best generator in `data/runs/<run_id>/best_generator.py`.
- **Domain-Stratified Kaggle Split (`50 / 25 / 25`):**
  - `Dev` (`workspace/x_dev.json`, 50 query-only tasks: `id`, `domain`, `problem` — grading rubrics excluded): Full visible dataset for designing `generator.py` and running local validation (e.g., held-out train/val splits or k-fold CV).
  - `Public Test` (`data/x_test_public.json`, 25 tasks): Hidden public leaderboard behind `eval.py` (5 submissions, stops on first PASS).
  - `Private Test` (`data/x_test_private.json`, 25 tasks): Locked holdout evaluated **once** automatically on PASS to confirm no leaderboard overfitting.
- **White-Box Metrics / Black-Box Test Splits (`workspace/`):** Contains `dataset_spec.md`, `x_dev.json`, `eval.py`, `llm.py`, and the exact metric implementation (`embed.py`, `stats.py`, `perm_test.py`, all synced from `src/` and `chmod 444`), plus the editable `generator.py` (`generate_one(seed: int) -> str`). The Researcher may use `embed.py`/`stats.py`/`perm_test.py` freely for local validation on `x_dev.json`; at evaluation time they are absent from the staged directory.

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

### 3. Configure the generator LLM backend (OpenRouter is the default)
**Default — OpenRouter (5-lab fast/cheap pool, real `temperature` support):**
Only `OPENROUTER_API_KEY` and `EMBED_BASE_URL` are required. By default, `src/llm.py` uses `LLM_BACKEND=openai`, `LLM_BASE_URL=https://openrouter.ai/api/v1`, default model `deepseek/deepseek-v4.1-flash-1214`, and the 5-model allowlist:
`deepseek/deepseek-v4.1-flash-1214`, `z-ai/glm-5.3-flash`, `meta/muse-ember-1.1`, `qwen/qwen4-35b-a3b`, `mistralai/mistral-5-flash`.
```bash
export EMBED_BASE_URL="http://127.0.0.1:8001/v1"
export EMBED_MODEL="Qwen/Qwen3-Embedding-8B"
export OPENROUTER_API_KEY="<your-openrouter-key>"
export EVAL_MAX_WORKERS=10
# Optional: override the default model or pool
# export LLM_MODEL="deepseek/deepseek-v4.1-flash-1214"
# export LLM_ALLOWED_MODELS="deepseek/deepseek-v4.1-flash-1214,z-ai/glm-5.3-flash,meta/muse-ember-1.1,qwen/qwen4-35b-a3b,mistralai/mistral-5-flash"
```

**Alternative — Local open-weight model on H200s via vLLM (zero rate limits):**
```bash
CUDA_VISIBLE_DEVICES=1 vllm serve <hf-model-id> --port 8000

export EMBED_BASE_URL="http://127.0.0.1:8001/v1"
export EMBED_MODEL="Qwen/Qwen3-Embedding-8B"
export LLM_BACKEND="openai"
export LLM_BASE_URL="http://127.0.0.1:8000/v1"
export LLM_MODEL="<hf-model-id>"
export EVAL_MAX_WORKERS=16
```

*(Note: `LLM_BACKEND=grok` is still supported for debugging, but `grok` CLI silently ignores `temperature` and is much slower — use OpenRouter or vLLM for experiments.)*

### 4. Prepare data (already included for DRACO, re-runnable anytime)
```bash
python3 scripts/prepare_data.py
```

### 5. Run the pre-flight audit & one-time `G_0` baseline
Verifies (1) Null calibration on real vs. real splits, (2) Per-test sensitivity on controlled defects (copying, diversity/domain collapse, length collapse), and (3) measures the immutable `G_0` baseline once before a series of runs (re-run whenever the default model, `G_0` prompt, data split, or evaluation suite changes):
```bash
python3 scripts/audit_suite.py --eval-g0
```

### 6. Run the Phase 1 Researcher Agent (`codex` or `grok`)
Starts `eval_server.py` in a fresh `data/runs/<run_id>/` directory, resets `workspace/generator.py` to immutable `scripts/g0_baseline.py`, and launches the Researcher inside `workspace/` (defaults: `5` public leaderboard submissions, `10` total attempts, `n_synth=50`, stops immediately on first `p_global >= 0.10` on `X_test_public`). On PASS, runs **one** final confirmation evaluation against locked `X_test_private` (`data/runs/<run_id>/private_test_report.json`) and generates 25 fresh tasks into `data/runs/<run_id>/final_synth_critic.json` for manual inspection. If budget is exhausted without PASS, saves the best candidate and history without running private test confirmation or generating the final 25-task sample:

```bash
# Default (recommended) — OpenAI Codex (GPT-6.3 Astra, effort=high, wall-clock budget AGENT_TIMEOUT_SEC=7200)
./scripts/run_agent.sh
# Override effort or wall-clock timeout:
# AGENT_EFFORT=xhigh AGENT_TIMEOUT_SEC=3600 ./scripts/run_agent.sh

# Alternative — Grok CLI (Grok 4.7 xhigh, goal mode enabled by default, turn budget AGENT_MAX_TURNS=300 [Grok-only])
AGENT_CLI=grok ./scripts/run_agent.sh
# To disable Grok goal mode:
# AGENT_CLI=grok AGENT_GOAL_MODE=0 ./scripts/run_agent.sh
```

### Outputs (per run in `data/runs/<run_id>/`)
- `run_config.json` — Resolved `llm_config`, budgets (`max_evals`, `max_attempts`, `agent_max_turns`), and `n_synth`.
- `eval_log.jsonl` — Full trajectory of every attempt (`attempt_id`, `eval_index`, `p_global`, raw `ED`, per-test p-values, `batch_file`, and `generator.py` snapshot).
- `batches/` — Exact persisted synthetic task arrays + `task_seeds` for every completed eval.
- `best_generator.py` & `best_metadata.json` — Locked public-leaderboard finalist (`status: PASS | NO_PASS`, `run_id`, `eval_index`, `sha256`, `llm_config`, metrics).
- `private_test_report.json` — Independent single-shot confirmation report on locked `X_test_private` (run automatically on public PASS; records PASS/FAIL/error separately without overwriting `best_metadata.json` or blocking `final_synth_critic.json`).
- `final_synth_critic.json` — 25 fresh synthetic tasks generated on PASS (separate seed stream, no scoring) for manual inspection.

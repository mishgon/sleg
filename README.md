# Synthetic Task Distribution Matching (Phase 1)

## Research hypothesis

Pretrained language models may already know enough to generate a wide variety of
realistic agentic tasks. Given a small sample of real tasks, an autonomous researcher
may be able to develop a program that draws on this knowledge and calibrates the
distribution of generated tasks to match the target distribution.

We study this question on DRACO. The Researcher sees 50 real user requests and
chooses how to generate new ones. The challenge is to match the distribution
across many independent requests. A single convincing example tells us little
about how often the generator repeats a topic or misses a type of request.

We compare generated requests with held-out examples using six statistics.
The public test guides the search. A separate private test checks the selected
program once. Passing these tests alone cannot establish that the distributions
are identical or explain which model capabilities the program used.

## Architecture

- **Foundation Suite $\mathcal{F}_0$ (`src/stats.py`, `src/perm_test.py`):** 6 complementary permutation tests (all computed from texts + `Qwen/Qwen3-Embedding-8B` embeddings, zero extra LLM calls), aggregated via **Westfall-Young rank-based min-p (`p_global`)** ($B = 1000$):
  1. `semantic_distribution`: Energy Distance on $f(x) = \text{Embed}(x) \in \mathbb{R}^D$ (L2-normalized).
  2. `memorization`: 1D Energy Distance on $f(x) = \max_{t \in X_{\text{dev}}} \cos(\text{Embed}(x), \text{Embed}(t))$.
  3. `length_distribution`: 1D Energy Distance on $f(x) = \text{wordcount}(x)$.
  4. `tail_coverage`: Mean embedding distance of the worst-covered 20% real tasks to their nearest synthetic task (catches missing rare modes).
  5. `local_diversity`: 1D Wasserstein-1 distance between intra-group nearest-neighbor embedding distances (catches template clusters & near-duplicates).
  6. `lexical_copying`: 1D Energy Distance on max 5-gram Jaccard overlap with $X_{\text{dev}}$ (catches verbatim phrase reuse).

## Experiment

All task generation runs locally on two vLLM servers — a raw pretrained base
model and its instruction-tuned sibling — exposed via `llm.py`:
- `llm.call_pretrained_llm(prompt, *, temperature=1.0, top_p=1.0, max_tokens=512, stop=None, seed=None)`
  $\to$ `google/gemma-4-31B` (`/v1/completions`, raw next-token continuation, no chat template).
- `llm.call_instruct_llm(prompt, *, system_prompt=None, temperature=1.0, top_p=1.0, max_tokens=1024, seed=None)`
  $\to$ `google/gemma-4-31B-it` (`/v1/chat/completions`, thinking disabled).

Select the Researcher CLI backend per run (`--backend codex` or `--backend grok`):

| Backend | Researcher | Monitored CLI quota |
| --- | --- | --- |
| `codex` (default) | GPT-6.3 Astra Persistent | 5 hours, week |
| `grok` | Grok 4.7 xhigh with `/goal` | Ultra weekly |

Any algorithm satisfying the independent `generate_one(seed: int) -> str`
contract is allowed. Each request may use zero, one or multiple calls to
`llm.call_pretrained_llm` and/or `llm.call_instruct_llm`.
The Researcher can run local experiments and create helper scripts, data files
and notes. The final method must fit in `generator.py` and keep no state
between calls.

Each research run starts with 50 dev queries, the metric sources and a
`generator.py` stub containing only the required function signature and
`raise NotImplementedError`. Only the probe and audit use G₀.
The evaluator stages only the candidate, client and dev queries. Each public
submission compares 25 fresh samples with the same 25 hidden queries. Search
ends on the first `p_global >= 0.10`, 20 scored submissions or 25 attempts
including errors. A public PASS locks the source for one evaluation on 25
private queries and 25 independent inspection samples. Both require remaining
quota and time. A PASS means the tests did not detect a difference at this
threshold. Adaptive selection makes the public score exploratory.

## Network and workspace

Researcher commands run offline with Codex workspace-write networking disabled
or Grok strict on Linux. Web tools are disabled. The model clients themselves
still need connectivity. Inside the workspace, `python3 budget.py` shows the
remaining time, submissions, attempts, quota headroom in percentage points
and the age of the last reading. The supervisor accepts four operations via
the workspace's `.requests/` directory. They are budget, submit, generate and
embed. The service accepts no destination URLs.

The staged Python worker runs under Bubblewrap in a separate network namespace
with the system Python standard library, staged files and one generator socket.
There is no unisolated fallback. This benchmark assumes a trusted Researcher.
The CLI sandbox determines file visibility, so the workspace rule still applies.

## Run on H200

Use Linux with user namespaces, Bubblewrap (`bwrap`), a merged `/usr` layout
with `/usr/bin/python3`, Python 3.11+, NumPy, and vLLM with Gemma 4 support
(verified on H200 with `vllm 0.24.0` + `transformers 5.14.1`). Sign in to the
chosen Researcher CLI (`codex` or `grok`). The DRACO split is already included.

From the repository root run:

```bash
python3 -m pip install -r requirements.txt
source scripts/h200_env.sh
codex login status  # Codex only
grok usage --json   # Grok only
```

Start the three local vLLM servers on free H200 GPUs (ports `8001`, `8002`, `8003`):

```bash
# 1. Embedding model (port 8001, ~16 GB VRAM)
CUDA_VISIBLE_DEVICES="$GPU_EMBED" vllm serve Qwen/Qwen3-Embedding-8B \
  --runner pooling --host 127.0.0.1 --port 8001 --gpu-memory-utilization 0.25

# 2. Pretrained base model (port 8002, ~65 GB BF16)
CUDA_VISIBLE_DEVICES="$GPU_BASE" vllm serve google/gemma-4-31B \
  --host 127.0.0.1 --port 8002 --max-model-len 16384 \
  --limit-mm-per-prompt '{"image": 0, "audio": 0}' --gpu-memory-utilization 0.90

# 3. Instruction-tuned model (port 8003, ~65 GB BF16)
CUDA_VISIBLE_DEVICES="$GPU_IT" vllm serve google/gemma-4-31B-it \
  --host 127.0.0.1 --port 8003 --max-model-len 16384 \
  --limit-mm-per-prompt '{"image": 0, "audio": 0}' --gpu-memory-utilization 0.90
```

Run the probe, audit, and research runs:

```bash
python3 scripts/audit_suite.py       # calibration & sensitivity (no generator calls)
python3 scripts/run.py probe         # one G0 sample via local vLLM (no CLI login needed)
python3 scripts/run.py audit         # 25 G0 samples + calibration (no CLI login needed)
./scripts/run_agent.sh --backend codex
./scripts/run_agent.sh --backend grok
```

Each invocation starts a new budget. Defaults are 8 concurrent local vLLM
generation calls, 10800 seconds total, and (during `agent` runs) +3 percentage
points weekly and, for Codex only, +10 points in the 5-hour window. Polling
runs every 45 seconds. The supervisor stops on either threshold, 80% usage in a
monitored window, a reported decrease, a failed read or a change in Grok
pay-as-you-go spend. Local vLLM generation consumes no CLI subscription quota.
See `./scripts/run_agent.sh --help` for overrides.

## Outputs

Each invocation prints its directory under `data/runs/`.

- `run_config.json`, `quota.jsonl`, `generation.jsonl` and `stop.json` record
  settings, quota readings, generation timings/errors and the stop reason.
- `researcher.jsonl` records CLI events including command output. The
  per-run `workspace/` remains available. `history/` snapshots changed Python
  files about once a second and can miss short-lived files.
- `eval_log.jsonl`, `batches/`, `best_generator.py` and `best_metadata.json`
  record submissions, seeds and the selected candidate.
- `private_test_report.json` and `final_synth_critic.json` follow public PASS.
  A nonzero Researcher exit is recorded in `researcher_error.json`. Accepted
  submissions finish before the runner checks for PASS, even on CLI failure.
  A quota stop or deadline cancels active generation and scoring workers.

Treat logs and generated data as private. Run offline tests with
`python3 -m unittest discover -s scripts -p 'test_*.py'`.

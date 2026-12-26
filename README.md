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

## Experiment

Astra 6.3 Persistent writes a single `generate_one(seed: int) -> str` function.
The only model interface is `llm.call_llm(prompt)`. Every call uses a fresh,
tool-free GPT-6.1 Terra low thread via Codex App Server and the ChatGPT login.
There is no model argument, fallback, or application token cap.

Each research run starts with 50 dev queries, the metric sources and a
`generator.py` stub containing only the required function signature and
`raise NotImplementedError`. Only the probe and audit use G₀.
The evaluator stages only the candidate, client and dev queries. Each public
submission compares 50 fresh samples with the same 25 hidden queries. Search
ends on the first `p_global >= 0.10`, 20 scored submissions or 25 attempts
including errors. A public PASS locks the source for one evaluation on 25
private queries and 25 independent inspection samples. Both require remaining
quota and time. A PASS means the tests did not detect a difference at this
threshold. Adaptive selection makes the public score exploratory.

This is a trusted-agent experiment. The workspace and staging rules provide
process and contract isolation. They cannot prevent arbitrary Python from
reading other files or making independent network calls.

## Run on H200

Use Linux, Python 3.11+, NumPy and a recent Codex CLI with ChatGPT login
(tested with CLI 0.180.0). The subscription must support both models.
The DRACO split is already included. From the repository root run

```bash
python3 -m pip install -r requirements.txt
codex login status
source scripts/h200_env.sh
```

If the local embedding endpoint is down, start it on a free GPU in a separate
terminal. Set GPU to its index before running this command.

```bash
CUDA_VISIBLE_DEVICES="$GPU" vllm serve Qwen/Qwen3-Embedding-8B \
  --runner pooling --host 127.0.0.1 --port 8001 --gpu-memory-utilization 0.25
```

Run these steps separately. Inspect quota usage after the probe before scaling up.

```bash
python3 scripts/audit_suite.py        # calibration and sensitivity only
python3 scripts/run.py probe          # one G0 sample, accepts --samples N
python3 scripts/run.py audit          # also score 50 G0 samples once per setup
./scripts/run_agent.sh                # start a fresh research run
```

Each invocation of `run.py` starts its own budget. By default the supervisor
allows two concurrent Terra calls, 2700 seconds total, and increases of 10 and
3 percentage points in the 5-hour and weekly windows. It polls the account
every 45 seconds and stops on either threshold, 80% usage in either window,
a reported decrease, or a failed read. Usage includes other sessions and can
lag. These are approximate limits. See `./scripts/run_agent.sh --help` for
overrides. Local model calls and both evaluation stages share the same service.

## Outputs

Each invocation prints its directory under `data/runs/`.

- `run_config.json`, `quota.jsonl`, `generation.jsonl` and `stop.json` record
  settings, quota readings, generation timings/errors and the stop reason.
- `researcher.jsonl` records Codex events including command output. The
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

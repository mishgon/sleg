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

Select one fixed pair per run. The same pair applies to local calls, public
scoring, private confirmation and the inspection sample.

| Backend | Researcher | Generator | Quota windows |
| --- | --- | --- | --- |
| `codex` (default) | GPT-6.3 Astra Persistent | GPT-6.1 Terra low | 5 hours, week |
| `grok` | Grok 4.7 xhigh with `/goal` | Grok 4.7 low | Ultra weekly |

Any algorithm satisfying the independent `generate_one(seed: int) -> str`
contract is allowed. Each request may use zero, one or multiple calls to
`llm.call_llm(prompt)`. The generation model is fixed before the run.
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
with `/usr/bin/python3`, Python 3.11+ and NumPy. Sign in to the chosen CLI.
Tested with Codex 0.180.0 (ChatGPT login) and Grok 2.0.25 (Ultra).
The DRACO split is already included. From the repository root run

```bash
python3 -m pip install -r requirements.txt
source scripts/h200_env.sh
codex login status  # Codex only
grok usage --json   # Grok only
```

If the local embedding endpoint is down, start it on a free GPU in a separate
terminal. Set GPU to its index before running this command.

```bash
CUDA_VISIBLE_DEVICES="$GPU" vllm serve Qwen/Qwen3-Embedding-8B \
  --runner pooling --host 127.0.0.1 --port 8001 --gpu-memory-utilization 0.25
```

Run the probe and audit separately for each backend. Check usage before
scaling up. The two research commands below are alternatives.

```bash
python3 scripts/audit_suite.py                  # no generator calls
python3 scripts/run.py probe --backend grok     # one G0 sample
python3 scripts/run.py audit --backend grok     # 25 G0 samples plus calibration
./scripts/run_agent.sh --backend grok
./scripts/run_agent.sh --backend codex
```

To override the default generator, pass a fixed OpenRouter model ID to
each command. The supervisor reads OPENROUTER_API_KEY from the environment
or the repository .env file. OpenRouter usage is billed separately and
is outside the CLI quota limits. Use a key with a spending limit.

```bash
source scripts/h200_proxy.sh
python3 scripts/run.py probe --backend grok --openrouter-model vendor/model
./scripts/run_agent.sh --backend grok --openrouter-model vendor/model
```

Each invocation starts a new budget. Defaults are two concurrent generation
calls, 10800 seconds total, +3 percentage points weekly and, for Codex only,
+10 points in the 5-hour window. Polling runs every 45 seconds. The supervisor
stops on either threshold, 80% usage in a monitored window, a reported decrease,
a failed read or a change in Grok pay-as-you-go spend. These limits are approximate.
They include other sessions and usage can lag. Disable pay-as-you-go on the
account if you need to exclude extra charges. See `./scripts/run_agent.sh --help`
for overrides.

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

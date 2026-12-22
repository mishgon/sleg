#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE="$ROOT/workspace"

EVAL_PORT="${EVAL_SERVER_PORT:-8765}"
EVAL_N_SYNTH="${EVAL_N_SYNTH:-50}"
EVAL_MAX_EVALS="${EVAL_MAX_EVALS:-6}"
EVAL_MAX_WORKERS="${EVAL_MAX_WORKERS:-16}"
AGENT_MODEL="${AGENT_MODEL:-grok-4.7}"
AGENT_EFFORT="${AGENT_EFFORT:-xhigh}"
AGENT_MAX_TURNS="${AGENT_MAX_TURNS:-60}"

# Ensure immutable workspace files are read-only
chmod 444 "$WORKSPACE/dataset_spec.md" "$WORKSPACE/x_train.json" "$WORKSPACE/metrics_spec.md" "$WORKSPACE/eval.py" "$WORKSPACE/llm.py"

# Start hard-firewall eval server outside workspace/
python3 "$ROOT/scripts/eval_server.py" \
  --port "$EVAL_PORT" \
  --n-synth "$EVAL_N_SYNTH" \
  --max-evals "$EVAL_MAX_EVALS" \
  --max-workers "$EVAL_MAX_WORKERS" &
SERVER_PID=$!

cleanup() {
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

# Wait for eval_server health
for _ in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:${EVAL_PORT}/health" >/dev/null; then
    break
  fi
  sleep 0.5
done

PROMPT="Task: Edit ./generator.py to generate i.i.d. synthetic tasks from the same distribution as the DRACO dataset described in ./dataset_spec.md and sampled in ./x_train.json (25 i.i.d. tasks).

Contract:
- ./generator.py must define generate_one(x_train: list[str], seed: int) -> str, returning one independent task per call (no cross-call state; use seed for randomness).
- Use Python stdlib and call_llm(...) from ./llm.py.

Goal:
- Running 'python3 eval.py' evaluates ./generator.py on n_synth = ${EVAL_N_SYNTH} freshly generated tasks against a hidden validation set X_val (25 tasks) using the 3 permutation tests specified in ./metrics_spec.md, aggregated into an exact global p-value (p_global).
- Achieve p_global >= 0.10.

Firewall & Budget:
- Stay strictly inside the current working directory. Do not access files outside it, and do not modify eval.py, llm.py, x_train.json, dataset_spec.md, or metrics_spec.md.
- You have at most ${EVAL_MAX_EVALS} calls to 'python3 eval.py' (enforced by the server). Stop once p_global >= 0.10 and leave the best-performing generator in ./generator.py."

echo "=== Launching Phase 1 Agent ($AGENT_MODEL, effort=$AGENT_EFFORT, max_turns=$AGENT_MAX_TURNS) ==="
grok -m "$AGENT_MODEL" \
  --reasoning-effort "$AGENT_EFFORT" \
  --always-approve \
  --no-memory \
  --disable-web-search \
  --cwd "$WORKSPACE" \
  --max-turns "$AGENT_MAX_TURNS" \
  -p "$PROMPT"

echo ""
echo "=== Final High-Power Verification (n_synth=100) + Phase 2 Critic Sample ==="
python3 "$ROOT/scripts/eval_server.py" \
  --run-once \
  --n-synth 100 \
  --max-workers "$EVAL_MAX_WORKERS" \
  --save-critic-sample "$ROOT/data/final_synth_critic.json"

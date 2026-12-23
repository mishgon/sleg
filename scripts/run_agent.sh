#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE="$ROOT/workspace"

EVAL_PORT="${EVAL_SERVER_PORT:-8765}"
EVAL_N_SYNTH="${EVAL_N_SYNTH:-50}"
EVAL_MAX_EVALS="${EVAL_MAX_EVALS:-6}"
EVAL_MAX_ATTEMPTS=$((EVAL_MAX_EVALS * 3))
EVAL_MAX_WORKERS="${EVAL_MAX_WORKERS:-16}"
AGENT_MODEL="${AGENT_MODEL:-grok-4.7}"
AGENT_EFFORT="${AGENT_EFFORT:-xhigh}"
AGENT_MAX_TURNS="${AGENT_MAX_TURNS:-60}"
SKIP_BLIND_JUDGE="${SKIP_BLIND_JUDGE:-0}"

# 1. Fail fast: resolve and validate LLM config BEFORE touching workspace/ or making paid calls
LLM_CONFIG_JSON="$(PYTHONPATH="$ROOT/src" python3 -c 'import json; from llm import resolve_llm_config; print(json.dumps(resolve_llm_config()))')"
LLM_BACKEND_RES="$(python3 -c 'import json, sys; print(json.loads(sys.argv[1])["backend"])' "$LLM_CONFIG_JSON")"
LLM_DEFAULT_RES="$(python3 -c 'import json, sys; print(json.loads(sys.argv[1])["default_model"])' "$LLM_CONFIG_JSON")"
LLM_POOL_RES="$(python3 -c 'import json, sys; print(", ".join(json.loads(sys.argv[1])["allowed_models"]))' "$LLM_CONFIG_JSON")"

# 2. Create fresh per-run directory (fail fast on duplicate RUN_ID)
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_DIR="$ROOT/data/runs/$RUN_ID"
mkdir -p "$ROOT/data/runs"
mkdir "$RUN_DIR"

python3 - "$RUN_DIR/run_config.json" "$RUN_ID" "$LLM_CONFIG_JSON" "$EVAL_N_SYNTH" "$EVAL_MAX_EVALS" "$EVAL_MAX_ATTEMPTS" << 'EOF'
import json, sys
out, run_id, cfg_json, n_synth, max_evals, max_attempts = sys.argv[1:]
with open(out, "w", encoding="utf-8") as f:
    json.dump({
        "run_id": run_id,
        "llm_config": json.loads(cfg_json),
        "n_synth": int(n_synth),
        "max_evals": int(max_evals),
        "max_attempts": int(max_attempts),
    }, f, indent=2)
EOF

# 3. Reset workspace to immutable G_0 baseline and single-source-of-truth llm.py
chmod u+w "$WORKSPACE/llm.py" 2>/dev/null || true
cp "$ROOT/src/llm.py" "$WORKSPACE/llm.py"
cp "$ROOT/scripts/g0_baseline.py" "$WORKSPACE/generator.py"
chmod 444 "$WORKSPACE/dataset_spec.md" "$WORKSPACE/x_train.json" "$WORKSPACE/metrics_spec.md" "$WORKSPACE/eval.py" "$WORKSPACE/llm.py"

# 4. Automatically measure immutable G_0 baseline BEFORE the agent edits anything (outside 6-eval budget)
echo "=== Measuring Immutable Baseline G_0 (n_synth=${EVAL_N_SYNTH}) ==="
python3 "$ROOT/scripts/eval_server.py" \
  --run-once \
  --phase "baseline_g0" \
  --gen-path "$ROOT/scripts/g0_baseline.py" \
  --n-synth "$EVAL_N_SYNTH" \
  --seed 100000 \
  --max-workers "$EVAL_MAX_WORKERS" \
  --save-batch "$RUN_DIR/batches/baseline_g0.json" \
  | tee "$RUN_DIR/baseline_g0.json"

# 5. Start isolated eval server outside workspace/
python3 "$ROOT/scripts/eval_server.py" \
  --port "$EVAL_PORT" \
  --run-dir "$RUN_DIR" \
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

READY=0
for _ in $(seq 1 30); do
  if curl -sf "http://127.0.0.1:${EVAL_PORT}/health" >/dev/null; then
    READY=1
    break
  fi
  sleep 0.5
done
if [ "$READY" -ne 1 ]; then
  echo "ERROR: eval_server did not become healthy on port ${EVAL_PORT}" >&2
  exit 1
fi

PROMPT="Task: Edit ./generator.py to generate i.i.d. synthetic tasks from the same distribution as the DRACO dataset described in ./dataset_spec.md and sampled in ./x_train.json (25 i.i.d. tasks).

Contract:
- ./generator.py must define generate_one(x_train: list[str], seed: int) -> str, returning one independent task per call (no cross-call state; use random.Random(seed).choice(...) for independent sampling, never round-robin seed % k).
- Use Python stdlib and call_llm(prompt, system_prompt=..., temperature=..., model=...) from ./llm.py.
- Fixed LLM pool for this run (backend=${LLM_BACKEND_RES}, default=${LLM_DEFAULT_RES}): [${LLM_POOL_RES}]. You may use the default or sample independently from this pool; do not query external model catalogs inside generate_one.

Goal:
- Running 'python3 eval.py' evaluates ./generator.py on n_synth = ${EVAL_N_SYNTH} freshly generated tasks against a hidden validation set X_val (25 tasks) using the 3 permutation tests specified in ./metrics_spec.md, aggregated into a global p-value (p_global).
- Achieve p_global >= 0.10.

Firewall & Budget:
- Stay strictly inside the current working directory. Do not access files outside it, and do not modify eval.py, llm.py, x_train.json, dataset_spec.md, or metrics_spec.md.
- Budget: at most ${EVAL_MAX_EVALS} successful evals and ${EVAL_MAX_ATTEMPTS} total attempts (enforced server-side). Stop once p_global >= 0.10 and leave your best generator in ./generator.py."

echo "=== Launching Phase 1 Agent ($AGENT_MODEL, effort=$AGENT_EFFORT, max_turns=$AGENT_MAX_TURNS) ==="
grok -m "$AGENT_MODEL" \
  --reasoning-effort "$AGENT_EFFORT" \
  --always-approve \
  --no-memory \
  --disable-web-search \
  --cwd "$WORKSPACE" \
  --max-turns "$AGENT_MAX_TURNS" \
  -p "$PROMPT"

BEST_GEN="$RUN_DIR/best_generator.py"
if [ ! -f "$BEST_GEN" ]; then
  echo ""
  echo "=== Run $RUN_ID finished with NO successful evaluations; skipping Validation Confirmation. ===" >&2
  exit 1
fi

echo ""
echo "=== Validation Confirmation on X_val (run=$RUN_ID, n_synth=100) + Phase 2 Critic Sample ==="
cat "$RUN_DIR/best_metadata.json"
python3 "$ROOT/scripts/eval_server.py" \
  --run-once \
  --phase "confirmation" \
  --gen-path "$BEST_GEN" \
  --n-synth 100 \
  --seed 200000 \
  --max-workers "$EVAL_MAX_WORKERS" \
  --save-batch "$RUN_DIR/batches/confirmation.json" \
  --save-critic-sample "$RUN_DIR/final_synth_critic.json" \
  | tee "$RUN_DIR/validation_confirmation.json"

if [ "$SKIP_BLIND_JUDGE" -ne 1 ]; then
  echo ""
  echo "=== Post-Run Blind Judge Diagnostic (25 X_val vs 25 fresh synthetic) ==="
  python3 "$ROOT/scripts/blind_judge.py" \
    --synth-file "$RUN_DIR/final_synth_critic.json" \
    --out-dir "$RUN_DIR/blind_judge" \
    --max-workers "$EVAL_MAX_WORKERS"
fi

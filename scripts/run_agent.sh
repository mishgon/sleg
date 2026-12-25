#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
WORKSPACE="$ROOT/workspace"

EVAL_PORT="${EVAL_SERVER_PORT:-8765}"
EVAL_N_SYNTH="${EVAL_N_SYNTH:-50}"
EVAL_MAX_EVALS="${EVAL_MAX_EVALS:-5}"
EVAL_MAX_ATTEMPTS="${EVAL_MAX_ATTEMPTS:-10}"
EVAL_MAX_WORKERS="${EVAL_MAX_WORKERS:-16}"
AGENT_CLI="${AGENT_CLI:-codex}"
if [ "$AGENT_CLI" = "codex" ]; then
  AGENT_MODEL="${AGENT_MODEL:-gpt-6.3-astra}"
  AGENT_EFFORT="${AGENT_EFFORT:-high}"
  AGENT_GOAL_MODE="${AGENT_GOAL_MODE:-0}"
  AGENT_TIMEOUT_SEC="${AGENT_TIMEOUT_SEC:-7200}"
  AGENT_MAX_TURNS=""
elif [ "$AGENT_CLI" = "grok" ]; then
  AGENT_MODEL="${AGENT_MODEL:-grok-4.7}"
  AGENT_EFFORT="${AGENT_EFFORT:-xhigh}"
  AGENT_GOAL_MODE="${AGENT_GOAL_MODE:-1}"
  AGENT_TIMEOUT_SEC=""
  AGENT_MAX_TURNS="${AGENT_MAX_TURNS:-300}"
else
  echo "ERROR: Unsupported AGENT_CLI='$AGENT_CLI' (expected 'grok' or 'codex')" >&2
  exit 1
fi

# 1. Fail fast: resolve and validate LLM config + credentials BEFORE touching workspace/ or making paid calls
LLM_CONFIG_JSON="$(PYTHONPATH="$ROOT/src" python3 -c 'import json; from llm import resolve_llm_config, validate_llm_credentials; validate_llm_credentials(); print(json.dumps(resolve_llm_config()))')"
LLM_BACKEND_RES="$(python3 -c 'import json, os, sys; print(json.loads(sys.argv[1])["backend"])' "$LLM_CONFIG_JSON")"
LLM_DEFAULT_RES="$(python3 -c 'import json, os, sys; print(json.loads(sys.argv[1])["default_model"])' "$LLM_CONFIG_JSON")"
LLM_POOL_RES="$(python3 -c 'import json, os, sys; print(", ".join(json.loads(sys.argv[1])["allowed_models"]))' "$LLM_CONFIG_JSON")"

# 2. Create fresh per-run directory (fail fast on duplicate RUN_ID)
RUN_ID="${RUN_ID:-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN_DIR="$ROOT/data/runs/$RUN_ID"
mkdir -p "$ROOT/data/runs"
mkdir "$RUN_DIR"

python3 - "$RUN_DIR/run_config.json" "$RUN_ID" "$LLM_CONFIG_JSON" "$EVAL_N_SYNTH" "$EVAL_MAX_EVALS" "$EVAL_MAX_ATTEMPTS" "$AGENT_CLI" "$AGENT_MODEL" "$AGENT_EFFORT" "$AGENT_MAX_TURNS" "$AGENT_TIMEOUT_SEC" "$AGENT_GOAL_MODE" << 'EOF'
import json, sys
out, run_id, cfg_json, n_synth, max_evals, max_attempts, agent_cli, agent_model, agent_effort, max_turns, timeout_sec, goal_mode = sys.argv[1:]
cfg = {
    "run_id": run_id,
    "metric_visibility": "whitebox",
    "split": "50/25/25 (dev/public_test/private_test)",
    "llm_config": json.loads(cfg_json),
    "n_synth": int(n_synth),
    "max_evals": int(max_evals),
    "max_attempts": int(max_attempts),
    "agent_cli": agent_cli,
    "agent_model": agent_model,
    "agent_effort": agent_effort,
}
if agent_cli == "codex":
    cfg["agent_timeout_sec"] = int(timeout_sec)
else:
    cfg["agent_max_turns"] = int(max_turns)
    cfg["agent_goal_mode"] = goal_mode == "1"
with open(out, "w", encoding="utf-8") as f:
    json.dump(cfg, f, indent=2)
EOF

# 3. Reset workspace to immutable G_0 baseline and single-source-of-truth src/ modules
READONLY_SRC_FILES=(llm.py embed.py stats.py perm_test.py)
for f in "${READONLY_SRC_FILES[@]}"; do
  chmod u+w "$WORKSPACE/$f" 2>/dev/null || true
  cp "$ROOT/src/$f" "$WORKSPACE/$f"
done
chmod u+w "$WORKSPACE/generator.py" 2>/dev/null || true
cp "$ROOT/scripts/g0_baseline.py" "$WORKSPACE/generator.py"
chmod 444 \
  "$WORKSPACE/dataset_spec.md" \
  "$WORKSPACE/x_dev.json" \
  "$WORKSPACE/eval.py" \
  "$WORKSPACE/llm.py" \
  "$WORKSPACE/embed.py" \
  "$WORKSPACE/stats.py" \
  "$WORKSPACE/perm_test.py"

# 4. Start isolated eval server outside workspace/ (in its own session/process group)
python3 -c 'import os, sys; os.setsid(); os.execv(sys.executable, [sys.executable] + sys.argv[1:])' \
  "$ROOT/scripts/eval_server.py" \
  --port "$EVAL_PORT" \
  --run-dir "$RUN_DIR" \
  --n-synth "$EVAL_N_SYNTH" \
  --max-evals "$EVAL_MAX_EVALS" \
  --max-attempts "$EVAL_MAX_ATTEMPTS" \
  --max-workers "$EVAL_MAX_WORKERS" &
SERVER_PID=$!

cleanup() {
  if kill -0 "$SERVER_PID" 2>/dev/null || kill -0 -- "-$SERVER_PID" 2>/dev/null; then
    kill -TERM -- "-$SERVER_PID" 2>/dev/null || kill -TERM "$SERVER_PID" 2>/dev/null || true
    for _ in 1 2 3 4 5; do
      kill -0 -- "-$SERVER_PID" 2>/dev/null || break
      sleep 0.2
    done
    kill -KILL -- "-$SERVER_PID" 2>/dev/null || kill -KILL "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

READY=0
for _ in $(seq 1 30); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "ERROR: eval_server (pid=$SERVER_PID) exited prematurely (is port ${EVAL_PORT} already in use?)" >&2
    exit 1
  fi
  HEALTH_JSON="$(curl -sf "http://127.0.0.1:${EVAL_PORT}/health" 2>/dev/null || true)"
  if [ -n "$HEALTH_JSON" ] && python3 -c 'import json, os, sys; d = json.loads(sys.argv[1]); sys.exit(0 if d.get("run_id") == sys.argv[2] else 1)' "$HEALTH_JSON" "$RUN_ID" 2>/dev/null; then
    READY=1
    break
  fi
  sleep 0.5
done
if [ "$READY" -ne 1 ]; then
  echo "ERROR: eval_server for run_id=${RUN_ID} did not become healthy on port ${EVAL_PORT}" >&2
  exit 1
fi

PROMPT="You are a Researcher competing in a synthetic data generation benchmark for the DRACO dataset (./dataset_spec.md).

## Objective
Write a self-contained Python generator in ./generator.py that uses Python and the pretrained LLMs in ./llm.py to draw i.i.d. synthetic tasks from the same distribution as real DRACO tasks.

## Data (Domain-Stratified Kaggle Split)
- Dev (./x_dev.json, 50 tasks): Your full visible development dataset. Use it both to design your generator and for local validation (e.g., via held-out train/val splits or k-fold cross-validation).
- Public Test (25 tasks, hidden): The public leaderboard scored by \`python3 eval.py\`.
- Private Test (25 tasks, locked): Evaluated once after you pass the public leaderboard to confirm generalization without leaderboard overfitting.

## Evaluation Metric (White-Box)
The exact evaluation code is in ./embed.py, ./stats.py, and ./perm_test.py. Given n_synth = ${EVAL_N_SYNTH} freshly generated tasks and 25 held-out test tasks, the evaluator runs 6 joint permutation tests — semantic_distribution, memorization (nearest-neighbor cosine similarity to ./x_dev.json), length_distribution, tail_coverage (worst-covered 20% real tasks), local_diversity (intra-group nearest-neighbor spacing), and lexical_copying (5-gram Jaccard overlap with ./x_dev.json) — aggregated into a Westfall-Young global p-value (p_global).
- Pass criterion: p_global >= 0.10.
- You may read and import ./embed.py, ./stats.py, and ./perm_test.py in your own local scripts to evaluate and analyze your generator before submitting.

## Submission Contract (./generator.py)
- Define \`generate_one(seed: int) -> str\`. Each call receives an independent random integer \`seed\` and must return one i.i.d. synthetic task string with no cross-call state.
- Evaluation runs ./generator.py in an isolated directory containing only ./generator.py, ./llm.py, and ./x_dev.json (Python stdlib only; ./embed.py, ./stats.py, ./perm_test.py, and any extra local files are unavailable at evaluation time).
- Allowed LLM backend & models for \`call_llm(...)\` in ./llm.py: backend=${LLM_BACKEND_RES}, default=${LLM_DEFAULT_RES}, pool=[${LLM_POOL_RES}].

## Rules & Leaderboard Budget
- You have ${EVAL_MAX_EVALS} public leaderboard submissions (at most ${EVAL_MAX_ATTEMPTS} total attempts including runtime errors) via \`python3 eval.py\`. Validate and iterate locally first; submit only when ready.
- The run ends immediately on your first PASS (p_global >= 0.10).
- Stay strictly inside the current working directory. Do not modify ./eval.py, ./llm.py, ./embed.py, ./stats.py, ./perm_test.py, ./x_dev.json, or ./dataset_spec.md."

if [ "$AGENT_CLI" = "grok" ] && [ "$AGENT_GOAL_MODE" = "1" ]; then
  PROMPT="/goal

${PROMPT}"
fi

echo "=== Launching Phase 1 Agent (cli=$AGENT_CLI, model=$AGENT_MODEL, effort=$AGENT_EFFORT, budget=${AGENT_TIMEOUT_SEC:+timeout=${AGENT_TIMEOUT_SEC}s}${AGENT_MAX_TURNS:+max_turns=${AGENT_MAX_TURNS}}) ==="
AGENT_EXIT=0
if [ "$AGENT_CLI" = "codex" ]; then
  python3 - "$AGENT_TIMEOUT_SEC" \
    codex exec \
    -m "$AGENT_MODEL" \
    --effort "$AGENT_EFFORT" \
    --dangerously-bypass-approvals-and-sandbox \
    --web-search disabled \
    --no-read-memories \
    -C "$WORKSPACE" \
    "$PROMPT" << 'EOF' || AGENT_EXIT=$?
import os, signal, subprocess, sys, time

timeout_sec = float(sys.argv[1])
cmd = sys.argv[2:]
proc = subprocess.Popen(cmd, start_new_session=True)

def _kill_group():
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        proc.wait()
        return
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        proc.poll()
        try:
            os.killpg(proc.pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait()

def _handle_sig(signum, _frame):
    _kill_group()
    sys.exit(128 + signum)

signal.signal(signal.SIGTERM, _handle_sig)
signal.signal(signal.SIGINT, _handle_sig)

try:
    sys.exit(proc.wait(timeout=timeout_sec))
except subprocess.TimeoutExpired:
    print(f"=== Codex wall-clock budget ({int(timeout_sec)}s) reached; stopping process group ===", file=sys.stderr, flush=True)
    _kill_group()
    sys.exit(124)
EOF
else
  grok -m "$AGENT_MODEL" \
    --reasoning-effort "$AGENT_EFFORT" \
    --always-approve \
    --no-memory \
    --disable-web-search \
    --cwd "$WORKSPACE" \
    --max-turns "$AGENT_MAX_TURNS" \
    -p "$PROMPT" || AGENT_EXIT=$?
fi

# Bounded drain: eval_server uses single-threaded HTTPServer, so GET /health acts as a
# completion barrier behind any accepted POST /eval. Bound curl with remaining drain budget.
EVAL_DRAIN_SEC="${EVAL_DRAIN_SEC:-960}"
DRAIN_DEADLINE=$(( $(date +%s) + EVAL_DRAIN_SEC ))
DRAINED=0
while kill -0 "$SERVER_PID" 2>/dev/null; do
  REMAINING=$(( DRAIN_DEADLINE - $(date +%s) ))
  if [ "$REMAINING" -le 0 ]; then
    break
  fi
  HEALTH_JSON="$(curl -sf --max-time "$REMAINING" "http://127.0.0.1:${EVAL_PORT}/health" 2>/dev/null || true)"
  if [ -n "$HEALTH_JSON" ] && python3 -c 'import json, sys; d = json.loads(sys.argv[1]); sys.exit(0 if d.get("run_id") == sys.argv[2] and not d.get("in_flight") else 1)' "$HEALTH_JSON" "$RUN_ID" 2>/dev/null; then
    DRAINED=1
    break
  fi
  sleep 0.5
done
if [ "$DRAINED" -ne 1 ]; then
  if kill -0 "$SERVER_PID" 2>/dev/null; then
    INTERRUPT_REASON="eval_drain_timeout"
    INTERRUPT_EXIT=124
    echo "ERROR: In-flight /eval did not finish within ${EVAL_DRAIN_SEC}s drain window; stopping evaluator process group." >&2
  else
    INTERRUPT_REASON="evaluator_exited"
    INTERRUPT_EXIT=1
    echo "ERROR: eval_server exited before confirming drain; treating run as interrupted." >&2
  fi
  cleanup
  python3 - "$RUN_DIR/interrupted.json" "$RUN_ID" "$INTERRUPT_REASON" "$EVAL_DRAIN_SEC" "$AGENT_EXIT" << 'EOF'
import json, sys
from pathlib import Path
out, run_id, reason, drain_sec, agent_exit = sys.argv[1:]
Path(out).write_text(json.dumps({
    "run_id": run_id,
    "status": "interrupted",
    "reason": reason,
    "eval_drain_sec": int(drain_sec),
    "agent_exit": int(agent_exit),
}, indent=2), encoding="utf-8")
EOF
  exit "$INTERRUPT_EXIT"
fi

BEST_GEN="$RUN_DIR/best_generator.py"
BEST_META="$RUN_DIR/best_metadata.json"
LOG_FILE="$RUN_DIR/eval_log.jsonl"

# Count actual attempts and completed evals from eval_log.jsonl
COUNTS="$(python3 - "$LOG_FILE" << 'EOF'
import json, os, sys
from pathlib import Path
p = Path(sys.argv[1])
attempts = evals = 0
if p.exists():
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        attempts += 1
        if json.loads(line).get("status") == "ok":
            evals += 1
print(f"{evals} {attempts}")
EOF
)"
COMPLETED_EVALS="${COUNTS%% *}"
TOTAL_ATTEMPTS="${COUNTS##* }"

if [ "$COMPLETED_EVALS" -eq 0 ] || [ ! -f "$BEST_META" ] || [ ! -f "$BEST_GEN" ]; then
  echo ""
  echo "=== Run $RUN_ID: TECHNICAL FAILURE (0/$EVAL_MAX_EVALS completed evals, $TOTAL_ATTEMPTS/$EVAL_MAX_ATTEMPTS attempts, agent_exit=$AGENT_EXIT). Skipping final generation. ===" >&2
  if [ "$AGENT_EXIT" -ne 0 ]; then
    exit "$AGENT_EXIT"
  fi
  exit 1
fi

PASSED="$(python3 -c 'import json, os, sys; print("1" if json.load(open(sys.argv[1]))["passed_global"] else "0")' "$BEST_META")"

echo ""
cat "$BEST_META"
if [ "$PASSED" = "1" ]; then
  echo ""
  echo "=== PASS achieved on X_test_public ($COMPLETED_EVALS/$EVAL_MAX_EVALS evals, $TOTAL_ATTEMPTS/$EVAL_MAX_ATTEMPTS attempts, agent_exit=$AGENT_EXIT)! ==="
  echo "=== Running single-shot final confirmation on locked X_test_private ==="
  PRIVATE_EXIT=0
  PRIVATE_TMP="$RUN_DIR/private_test_report.tmp"
  python3 "$ROOT/scripts/eval_server.py" \
    --run-once \
    --eval-split private \
    --phase "private_test_confirmation" \
    --gen-path "$BEST_GEN" \
    --n-synth "$EVAL_N_SYNTH" \
    --seed 200000 \
    --max-workers "$EVAL_MAX_WORKERS" \
    --save-batch "$RUN_DIR/batches/private_test_confirmation.json" \
    > "$PRIVATE_TMP" 2> "$RUN_DIR/private_test_error.log" || PRIVATE_EXIT=$?
  PRIVATE_STATUS=""
  if [ "$PRIVATE_EXIT" -eq 0 ] && [ -s "$PRIVATE_TMP" ]; then
    PRIVATE_STATUS="$(python3 -c 'import json, os, sys; r = json.load(open(sys.argv[1])); p = float(r["p_global"]); print(("PASS" if bool(r["passed_global"]) else "FAIL") + f" (p_global={p:.4f})")' "$PRIVATE_TMP" 2>/dev/null || true)"
  fi
  if [ "$PRIVATE_EXIT" -eq 0 ] && [ -n "$PRIVATE_STATUS" ]; then
    mv "$PRIVATE_TMP" "$RUN_DIR/private_test_report.json"
    rm -f "$RUN_DIR/private_test_error.log"
    cat "$RUN_DIR/private_test_report.json"
    echo "=== Private confirmation result: $PRIVATE_STATUS (public PASS remains preserved in $BEST_META) ==="
  else
    if [ "$PRIVATE_EXIT" -eq 0 ]; then
      PRIVATE_EXIT=1
    fi
    python3 - "$RUN_DIR/private_test_report.json" "$PRIVATE_EXIT" "$RUN_DIR/private_test_error.log" "$PRIVATE_TMP" << 'EOF'
import json, os, sys
from pathlib import Path
out, code, err_path, tmp_path = sys.argv[1:]
err = Path(err_path).read_text(encoding="utf-8", errors="replace").strip() if Path(err_path).exists() else ""
raw = Path(tmp_path).read_text(encoding="utf-8", errors="replace").strip()[:500] if Path(tmp_path).exists() else ""
if not err and raw:
    err = f"Invalid private confirmation JSON output: {raw}"
elif not err:
    err = "Private confirmation produced empty output"
Path(out).write_text(json.dumps({"status": "error", "exit_code": int(code), "error": err}, indent=2), encoding="utf-8")
EOF
    rm -f "$PRIVATE_TMP"
    echo "WARNING: Private confirmation failed (exit=$PRIVATE_EXIT); recorded error in $RUN_DIR/private_test_report.json. Public PASS remains preserved in $BEST_META." >&2
  fi
  echo ""
  echo "=== Generating 25 fresh tasks for manual inspection (no extra scoring) ==="
  SAMPLE_EXIT=0
  python3 "$ROOT/scripts/eval_server.py" \
    --sample-only \
    --phase "final_inspection_sample" \
    --gen-path "$BEST_GEN" \
    --n-synth 25 \
    --seed 300000 \
    --max-workers "$EVAL_MAX_WORKERS" \
    --save-critic-sample "$RUN_DIR/final_synth_critic.json" || SAMPLE_EXIT=$?
  if [ "$PRIVATE_EXIT" -ne 0 ]; then
    exit "$PRIVATE_EXIT"
  fi
  if [ "$SAMPLE_EXIT" -ne 0 ]; then
    exit "$SAMPLE_EXIT"
  fi
  if [ "$AGENT_EXIT" -ne 0 ]; then
    echo "NOTE: Public PASS was locked, private confirmation ran, and 25 fresh tasks were generated, but grok CLI exited with code $AGENT_EXIT." >&2
    exit "$AGENT_EXIT"
  fi
else
  echo ""
  if [ "$COMPLETED_EVALS" -ge "$EVAL_MAX_EVALS" ] || [ "$TOTAL_ATTEMPTS" -ge "$EVAL_MAX_ATTEMPTS" ]; then
    echo "=== Budget exhausted WITHOUT PASS ($COMPLETED_EVALS/$EVAL_MAX_EVALS evals, $TOTAL_ATTEMPTS/$EVAL_MAX_ATTEMPTS attempts, agent_exit=$AGENT_EXIT). Best candidate saved in $BEST_GEN; skipping final 25-task generation. ==="
  else
    echo "=== Agent exited early WITHOUT PASS ($COMPLETED_EVALS/$EVAL_MAX_EVALS evals, $TOTAL_ATTEMPTS/$EVAL_MAX_ATTEMPTS attempts, agent_exit=$AGENT_EXIT). Best candidate saved in $BEST_GEN; skipping final 25-task generation. ==="
  fi
  if [ "$AGENT_EXIT" -ne 0 ]; then
    exit "$AGENT_EXIT"
  fi
fi

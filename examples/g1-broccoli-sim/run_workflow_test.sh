#!/usr/bin/env bash
# End-to-end workflow test for G1 Inspire broccoli manipulation pipeline.
# Runs: preflight → open-loop inference → policy server → alignment → closed-loop sim.
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$DEMO_DIR/../.." && pwd)"
export PYTHONPATH="$DEMO_DIR${PYTHONPATH:+:$PYTHONPATH}"

MODEL="${BROCCOLI_MODEL_PATH:-$REPO_ROOT/gr00t-n17-g1-inspire-broccoli-tray-20k}"
DATASET="${BROCCOLI_DATASET_PATH:-$REPO_ROOT/datasets/g1-inspire-pick-cube-lerobot}"
ROBOCASA_VENV="$REPO_ROOT/gr00t/eval/sim/robocasa-gr1-tabletop-tasks/robocasa_uv/.venv"
MAIN_PY="$REPO_ROOT/.venv/bin/python"
SIM_PY="$ROBOCASA_VENV/bin/python"
OBJAVERSE="$REPO_ROOT/external_dependencies/robocasa-gr1-tabletop-tasks/robocasa/models/assets/objects/objaverse"
HOST="${GR00T_SERVER_HOST:-127.0.0.1}"
PORT="${GR00T_SERVER_PORT:-5555}"
N_EPISODES="${N_EPISODES:-3}"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/demos/broccoli_sim/logs}"
VIDEO_DIR="${VIDEO_DIR:-$REPO_ROOT/demos/broccoli_sim/videos}"

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export DISPLAY="${DISPLAY:-:1}"

mkdir -p "$LOG_DIR" "$VIDEO_DIR"

PASS=0
FAIL=0
SKIP=0

log() { echo "[$(date +%H:%M:%S)] $*"; }
pass() { PASS=$((PASS + 1)); log "PASS: $*"; }
fail() { FAIL=$((FAIL + 1)); log "FAIL: $*"; }
skip() { SKIP=$((SKIP + 1)); log "SKIP: $*"; }

server_up() {
  "$MAIN_PY" -c "import socket; s=socket.socket(); s.settimeout(2); s.connect(('$HOST', $PORT)); s.close()" 2>/dev/null
}

start_server() {
  log "Starting GR00T policy server on $HOST:$PORT ..."
  "$MAIN_PY" "$REPO_ROOT/gr00t/eval/run_gr00t_server.py" \
    --model-path "$MODEL" \
    --embodiment-tag NEW_EMBODIMENT \
    --use-sim-policy-wrapper \
    --host "$HOST" \
    --port "$PORT" \
    >"$LOG_DIR/server.log" 2>&1 &
  SERVER_PID=$!
  for _ in $(seq 1 120); do
    if server_up; then
      log "Server ready (pid $SERVER_PID)"
      return 0
    fi
    sleep 2
  done
  tail -20 "$LOG_DIR/server.log" || true
  return 1
}

echo "=============================================="
echo " Broccoli VLM Manipulation — Full Workflow Test"
echo "=============================================="
echo "Model:   $MODEL"
echo "Dataset: $DATASET"
echo "Logs:    $LOG_DIR"
echo ""

log "Step 0/5: Preflight checks"
if [[ -f "$MODEL/config.json" ]]; then pass "checkpoint config.json"; else fail "missing $MODEL/config.json"; fi
if [[ -d "$DATASET" ]]; then pass "training dataset"; else fail "missing $DATASET"; fi
if [[ -d "$ROBOCASA_VENV" ]]; then pass "robocasa_uv venv"; else fail "missing $ROBOCASA_VENV"; fi
if [[ -d "$OBJAVERSE" ]]; then pass "objaverse assets"; else fail "missing $OBJAVERSE"; fi
if [[ -f "$REPO_ROOT/Cosmos-Reason2-2B-full/config.json" ]] || [[ -d "$REPO_ROOT/Cosmos-Reason2-2B-full" ]]; then
  pass "Cosmos VLM cache"
else
  skip "Cosmos cache not local (may need HF network)"
fi
"$MAIN_PY" -c "import torch; assert torch.cuda.is_available()" && pass "CUDA available" || fail "CUDA unavailable"
echo ""

log "Step 1/5: Open-loop inference on training trajectories"
if "$MAIN_PY" "$REPO_ROOT/scripts/deployment/standalone_inference_script.py" \
  --model-path "$MODEL" \
  --dataset-path "$DATASET" \
  --embodiment-tag NEW_EMBODIMENT \
  --traj-ids 0 1 2 \
  --inference-mode pytorch \
  --action-horizon 16 \
  2>&1 | tee "$LOG_DIR/open_loop.log" | tail -15; then
  pass "open-loop inference completed"
else
  fail "open-loop inference"
fi
echo ""

log "Step 2/5: Policy server"
if server_up; then
  pass "policy server already listening on $HOST:$PORT"
else
  if start_server; then
    pass "policy server started"
  else
    fail "policy server failed to start"
  fi
fi
echo ""

log "Step 3/5: Task & modality alignment (checkpoint ↔ sim)"
if "$SIM_PY" "$DEMO_DIR/verify_broccoli_alignment.py" --skip-server \
  2>&1 | tee "$LOG_DIR/alignment.log" | tail -20; then
  if grep -q "FAIL:" "$LOG_DIR/alignment.log" && grep "✗" "$LOG_DIR/alignment.log" >/dev/null 2>&1; then
    fail "alignment verification (see $LOG_DIR/alignment.log)"
  else
    pass "task/modality/robot alignment"
    grep "^Result:" "$LOG_DIR/alignment.log" | tail -1 || true
  fi
else
  fail "alignment verification script"
fi
echo ""

log "Step 4/5: Closed-loop VLM sim rollout ($N_EPISODES episodes)"
if "$SIM_PY" "$DEMO_DIR/gr00t_broccoli_sim_rollout.py" \
  --model-path "$MODEL" \
  --n-episodes "$N_EPISODES" \
  --n-action-steps 16 \
  --max-episode-steps 720 \
  --no-start-server \
  --video-dir "$VIDEO_DIR" \
  2>&1 | tee "$LOG_DIR/closed_loop.log" | tail -10; then
  if grep -q "Success rate:" "$LOG_DIR/closed_loop.log"; then
    pass "closed-loop rollout completed"
    grep "Success rate:" "$LOG_DIR/closed_loop.log" | tail -1
  else
    fail "closed-loop rollout (no success rate line)"
  fi
else
  fail "closed-loop rollout"
fi
echo ""

log "Step 5/5: Rollout video outputs"
N_VIDS=$(find "$VIDEO_DIR" -maxdepth 1 -name '*.mp4' 2>/dev/null | wc -l)
if [[ "$N_VIDS" -ge 1 ]]; then
  pass "found $N_VIDS mp4 file(s) in $VIDEO_DIR"
  ls -lh "$VIDEO_DIR"/*.mp4 2>/dev/null | tail -5
else
  skip "no mp4 videos in $VIDEO_DIR (rollout may still be valid)"
fi
echo ""

echo "=============================================="
echo " Summary: $PASS passed, $FAIL failed, $SKIP skipped"
echo " Logs:    $LOG_DIR/"
echo " Videos:  $VIDEO_DIR/"
echo "=============================================="

if [[ "$FAIL" -gt 0 ]]; then
  exit 1
fi
exit 0

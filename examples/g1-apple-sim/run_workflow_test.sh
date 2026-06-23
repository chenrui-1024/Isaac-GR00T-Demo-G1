#!/usr/bin/env bash
# End-to-end G1 Apple-to-Plate N1.6 baseline workflow.
# Preflight → WBC env sanity → policy server → 10-episode closed-loop eval.
#
# Usage:
#   bash examples/g1-apple-sim/run_workflow_test.sh              # headless benchmark
#   bash examples/g1-apple-sim/run_workflow_test.sh --live       # with MuJoCo 3D + ego view
#   N_EPISODES=3 bash examples/g1-apple-sim/run_workflow_test.sh --live
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$DEMO_DIR/../.." && pwd)"
BASELINE="$DEMO_DIR/run_baseline.sh"

LIVE=0
if [[ "${1:-}" == "--live" ]]; then
  LIVE=1
  shift
fi
if [[ "${MUJOCO_LIVE:-0}" == "1" ]]; then
  LIVE=1
fi

WORKTREE="${G1_APPLE_N16_WORKTREE:-$REPO_ROOT/../Isaac-GR00T-n1d6}"
MODEL="${G1_APPLE_MODEL_PATH:-$REPO_ROOT/checkpoints/GR00T-N1.6-G1-PnPAppleToPlate-CW}"
WBC_VENV="$WORKTREE/gr00t/eval/sim/GR00T-WholeBodyControl/GR00T-WholeBodyControl_uv/.venv"
MAIN_PY="$WORKTREE/.venv/bin/python"
SIM_PY="$WBC_VENV/bin/python"
WBC_REPO="$WORKTREE/external_dependencies/GR00T-WholeBodyControl"
HOST="${GR00T_SERVER_HOST:-127.0.0.1}"
PORT="${GR00T_SERVER_PORT:-5556}"
N_EPISODES="${N_EPISODES:-10}"
MAX_STEPS=1440
N_ACTION_STEPS=20
STEP_DELAY="${STEP_DELAY:-0.02}"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/demos/g1_apple_baseline/logs}"
VIDEO_GLOB="/tmp/sim_eval_videos_gr00tlocomanip_g1_sim_LMPnPAppleToPlateDC_G1_gear_wbc_*"

export DISPLAY="${DISPLAY:-:1}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export G1_APPLE_N16_WORKTREE="$WORKTREE"
export PYTHONPATH="$WORKTREE${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$LIVE" == "1" ]]; then
  unset MUJOCO_GL PYOPENGL_PLATFORM || true
  export MUJOCO_GL=glfw
else
  export MUJOCO_GL="${MUJOCO_GL:-egl}"
  export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
fi

mkdir -p "$LOG_DIR"

PASS=0
FAIL=0
SKIP=0
SERVER_PID=""

log() { echo "[$(date +%H:%M:%S)] $*"; }
pass() { PASS=$((PASS + 1)); log "PASS: $*"; }
fail() { FAIL=$((FAIL + 1)); log "FAIL: $*"; }
skip() { SKIP=$((SKIP + 1)); log "SKIP: $*"; }

server_up() {
  "$MAIN_PY" -c "import socket; s=socket.socket(); s.settimeout(2); s.connect(('$HOST', $PORT)); s.close()" 2>/dev/null
}

stop_server() {
  if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
  if command -v fuser >/dev/null 2>&1; then
    fuser -k "${PORT}/tcp" 2>/dev/null || true
  fi
}

ensure_wbc_venv() {
  if [[ ! -x "$SIM_PY" ]]; then
    fail "WBC venv missing — run: bash $BASELINE --setup"
    return 1
  fi
  "$SIM_PY" -c "import pip" 2>/dev/null || "$SIM_PY" -m ensurepip --upgrade >/dev/null 2>&1 || true
  if ! "$SIM_PY" -c "import torch, gymnasium, transformers, gr00t, gr00t_wbc" 2>/dev/null; then
    log "Repairing WBC venv dependencies..."
    "$SIM_PY" -m pip install -q "mujoco==3.2.6" "transformers==4.51.3" 2>&1 | tail -3
    "$SIM_PY" -m pip install -q -e "$WORKTREE" --no-deps 2>&1 | tail -3
    if [[ -d "$WBC_REPO/gr00t_wbc/dexmg/gr00trobocasa" ]]; then
      "$SIM_PY" -m pip install -q -e "$WBC_REPO/gr00t_wbc/dexmg/gr00trobocasa" --no-deps 2>&1 | tail -3
    fi
  fi
  if "$SIM_PY" -c "import torch, gymnasium, transformers, gr00t, gr00t_wbc; print('ok')" 2>/dev/null; then
    pass "WBC venv imports (torch, gymnasium, gr00t, gr00t_wbc)"
  else
    fail "WBC venv imports"
    return 1
  fi
}

start_server() {
  stop_server
  sleep 1
  log "Starting GR00T N1.6 policy server on $HOST:$PORT ..."
  (cd "$WORKTREE" && "$MAIN_PY" gr00t/eval/run_gr00t_server.py \
    --model-path "$MODEL" \
    --embodiment-tag UNITREE_G1 \
    --use-sim-policy-wrapper \
    --host "$HOST" \
    --port "$PORT" \
    --device cuda:0 \
    >"$LOG_DIR/server.log" 2>&1) &
  SERVER_PID=$!
  for _ in $(seq 1 180); do
    if server_up; then
      if grep -q "Loading checkpoint shards: 100%" "$LOG_DIR/server.log" 2>/dev/null; then
        pass "policy server ready (pid $SERVER_PID)"
        return 0
      fi
    fi
    sleep 2
  done
  tail -20 "$LOG_DIR/server.log" || true
  fail "policy server failed to start"
  return 1
}

echo "=============================================="
echo " G1 Apple PnP N1.6 — Full Workflow Test"
echo "=============================================="
echo "Worktree: $WORKTREE"
echo "Model:    $MODEL"
echo "Episodes: $N_EPISODES"
echo "Mode:     $([[ "$LIVE" == "1" ]] && echo "LIVE (MuJoCo 3D + ego view)" || echo "headless (EGL, saves /tmp videos)")"
echo "Logs:     $LOG_DIR"
if [[ "$LIVE" == "1" ]]; then
  echo ""
  echo "Live mode: MuJoCo orbit window + small robot camera window."
  echo "  MuJoCo: LEFT drag=orbit  RIGHT=pan  scroll=zoom"
fi
echo ""

log "Step 0/5: Preflight"
[[ -d "$WORKTREE" ]] && pass "N1.6 worktree" || fail "missing worktree $WORKTREE"
[[ -f "$MODEL/config.json" ]] && pass "CloudWalk checkpoint" || fail "missing checkpoint — run: bash $BASELINE --download"
[[ -x "$MAIN_PY" ]] && pass "N1.6 main venv" || fail "missing N1.6 venv — run: bash $BASELINE --setup"
"$MAIN_PY" -c "import torch; assert torch.cuda.is_available()" && pass "CUDA available" || fail "CUDA unavailable"
echo ""

log "Step 1/5: WBC sim venv"
ensure_wbc_venv || true
echo ""

log "Step 2/5: MuJoCo env sanity"
if "$SIM_PY" - <<'PY' 2>&1 | tee "$LOG_DIR/env_sanity.log" | tail -5
import os
os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
import gymnasium as gym
import gr00t_wbc.control.envs.robocasa.sync_env  # noqa: F401
env = gym.make("gr00tlocomanip_g1_sim/LMPnPAppleToPlateDC_G1_gear_wbc", enable_render=False)
obs, _ = env.reset()
print("Env OK:", type(env).__name__, "obs keys:", len(obs))
env.close()
PY
then
  pass "LMPnPAppleToPlateDC env loads"
else
  fail "env sanity check"
fi
echo ""

log "Step 3/5: Policy server"
trap stop_server EXIT
if start_server; then
  :
else
  echo "Cannot continue without server."
  exit 1
fi
echo ""

if [[ "$LIVE" == "1" ]]; then
  log "Step 4/5: Live closed-loop rollout ($N_EPISODES episodes, MuJoCo ON)"
  ROLLOUT_OK=0
  if "$SIM_PY" "$DEMO_DIR/gr00t_apple_sim_viewer.py" \
    --model-path "$MODEL" \
    --host "$HOST" \
    --port "$PORT" \
    --n-episodes "$N_EPISODES" \
    --max-episode-steps "$MAX_STEPS" \
    --n-action-steps "$N_ACTION_STEPS" \
    --step-delay-s "$STEP_DELAY" \
    --mujoco-onscreen \
    --show-ego-preview \
    --no-start-server \
    --no-continuous \
    --no-wait-for-exit \
    --hold-after-episode-s 0 \
    --hold-after-success-s 0 \
    2>&1 | tee "$LOG_DIR/workflow_rollout.log" | tail -25; then
    ROLLOUT_OK=1
  fi
  if [[ "$ROLLOUT_OK" == "1" ]] && grep -qi "Success rate" "$LOG_DIR/workflow_rollout.log"; then
    pass "live closed-loop rollout completed"
    grep -i "Success rate" "$LOG_DIR/workflow_rollout.log" | tail -1
    grep "^Episode " "$LOG_DIR/workflow_rollout.log" || true
  else
    fail "live closed-loop rollout"
  fi
else
  log "Step 4/5: Closed-loop rollout ($N_EPISODES episodes, headless)"
  if (cd "$WORKTREE" && "$SIM_PY" gr00t/eval/rollout_policy.py \
    --n_episodes "$N_EPISODES" \
    --max_episode_steps "$MAX_STEPS" \
    --env_name gr00tlocomanip_g1_sim/LMPnPAppleToPlateDC_G1_gear_wbc \
    --policy_client_host "$HOST" \
    --policy_client_port "$PORT" \
    --n_action_steps "$N_ACTION_STEPS" \
    --n_envs 1 \
    2>&1 | tee "$LOG_DIR/workflow_rollout.log" | tail -15); then
    if grep -qi "success rate" "$LOG_DIR/workflow_rollout.log"; then
      pass "closed-loop rollout completed"
      grep -i "success rate" "$LOG_DIR/workflow_rollout.log" | tail -1
      grep "^results:" "$LOG_DIR/workflow_rollout.log" | tail -1 || true
    else
      fail "closed-loop rollout (no success rate line)"
    fi
  else
    fail "closed-loop rollout crashed"
  fi
fi
echo ""

log "Step 5/5: Rollout videos"
if [[ "$LIVE" == "1" ]]; then
  skip "live mode — watch MuJoCo windows during rollout (no /tmp headless videos)"
else
  N_VIDS=$(ls -d $VIDEO_GLOB 2>/dev/null | wc -l || echo 0)
  if [[ "$N_VIDS" -ge 1 ]]; then
    pass "found rollout video dir(s) under /tmp/sim_eval_videos_*"
    ls -ld $VIDEO_GLOB 2>/dev/null | tail -3
  else
    skip "no video dirs in /tmp/sim_eval_videos_*"
  fi
fi
echo ""

echo "=============================================="
echo " Summary: $PASS passed, $FAIL failed, $SKIP skipped"
echo " Logs:    $LOG_DIR/"
echo "=============================================="

[[ "$FAIL" -eq 0 ]]

#!/usr/bin/env bash
# Closed-loop G1 Apple-to-Plate baseline using GR00T N1.6 + CloudWalk checkpoint.
# Runs in a separate n1.6-release git worktree (N1.7 cannot load Gr00tN1d6 weights).
#
# Usage:
#   bash examples/g1-apple-sim/run_baseline.sh --setup     # one-time: worktree + WBC sim venv
#   bash examples/g1-apple-sim/run_baseline.sh --download    # fetch ~9GB checkpoint
#   bash examples/g1-apple-sim/run_baseline.sh               # smoke: 3 episodes
#   bash examples/g1-apple-sim/run_baseline.sh --episodes 10 # full eval per CloudWalk card
#
# Model card: https://huggingface.co/cloudwalk-research/GR00T-N1.6-G1-PnPAppleToPlate
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$DEMO_DIR/../.." && pwd)"
WORKTREE="${G1_APPLE_N16_WORKTREE:-$REPO_ROOT/../Isaac-GR00T-n1d6}"
TAG="${G1_APPLE_N16_TAG:-n1.6-release}"
MODEL="${G1_APPLE_MODEL_PATH:-$REPO_ROOT/checkpoints/GR00T-N1.6-G1-PnPAppleToPlate-CW}"
WBC_VENV="$WORKTREE/gr00t/eval/sim/GR00T-WholeBodyControl/GR00T-WholeBodyControl_uv/.venv"
SIM_PY="$WBC_VENV/bin/python"
MAIN_PY="$WORKTREE/.venv/bin/python"
HOST="${GR00T_SERVER_HOST:-127.0.0.1}"
PORT="${GR00T_SERVER_PORT:-5556}"
N_EPISODES=3
MAX_STEPS=1440
N_ACTION_STEPS=20
N_ENVS=1
SETUP=0
DOWNLOAD=0
LOG_DIR="${LOG_DIR:-$REPO_ROOT/demos/g1_apple_baseline/logs}"

export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export DISPLAY="${DISPLAY:-:1}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

usage() {
  sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage ;;
    --setup) SETUP=1 ;;
    --download) DOWNLOAD=1 ;;
    --episodes) N_EPISODES="${2:?need N}"; shift ;;
    --port) PORT="${2:?need port}"; shift ;;
    --model-path) MODEL="${2:?need path}"; shift ;;
    --worktree) WORKTREE="${2:?need path}"; shift ;;
    *) echo "Unknown argument: $1"; usage ;;
  esac
  shift
done

ensure_worktree() {
  if [[ -d "$WORKTREE/.git" || -f "$WORKTREE/.git" ]]; then
    echo "Worktree OK: $WORKTREE"
    return 0
  fi
  echo "Creating N1.6 worktree at $WORKTREE (tag $TAG) ..."
  git -C "$REPO_ROOT" worktree add "$WORKTREE" "$TAG"
}

setup_meshes() {
  echo "=== Unitree G1 meshes ==="
  PY="${REPO_ROOT}/.venv/bin/python"
  [[ -x "$PY" ]] || PY="$(command -v python3)"
  "$PY" "$DEMO_DIR/setup_unitree_g1_meshes.py"
}

setup_n16() {
  ensure_worktree
  setup_meshes
  echo "=== Initializing submodules in N1.6 worktree ==="
  WBC_DST="$WORKTREE/external_dependencies/GR00T-WholeBodyControl"
  WBC_SRC="$REPO_ROOT/external_dependencies/GR00T-WholeBodyControl"
  if [[ ! -d "$WBC_DST" && -d "$WBC_SRC/gr00t_wbc" ]]; then
    echo "Reusing WholeBodyControl from main repo via symlink: $WBC_SRC"
    mkdir -p "$WORKTREE/external_dependencies"
    ln -sfn "$WBC_SRC" "$WBC_DST"
  else
    git -C "$WORKTREE" submodule update --init --recursive external_dependencies/GR00T-WholeBodyControl
  fi

  if [[ ! -x "$WORKTREE/.venv/bin/python" ]]; then
    echo "=== Creating N1.6 main venv ==="
    (cd "$WORKTREE" && uv sync --extra gpu)
  fi

  mkdir -p "$LOG_DIR"
  if [[ ! -x "$SIM_PY" ]]; then
    echo "=== Setting up GR00T-WholeBodyControl sim (may take 10-20 min) ==="
    bash "$WORKTREE/gr00t/eval/sim/GR00T-WholeBodyControl/setup_GR00T_WholeBodyControl.sh" \
      2>&1 | tee "$LOG_DIR/wbc_setup.log"
  else
    echo "WBC sim venv already exists: $WBC_VENV"
  fi
  ensure_wbc_venv
}

ensure_wbc_venv() {
  [[ -x "$SIM_PY" ]] || return 0
  WBC_REPO="$WORKTREE/external_dependencies/GR00T-WholeBodyControl"
  "$SIM_PY" -c "import pip" 2>/dev/null || "$SIM_PY" -m ensurepip --upgrade >/dev/null 2>&1 || true
  if ! "$SIM_PY" -c "import torch, gymnasium, transformers, gr00t, gr00t_wbc" 2>/dev/null; then
    echo "=== Repairing WBC venv dependencies ==="
    "$SIM_PY" -m pip install -q "mujoco==3.2.6" "transformers==4.51.3"
    "$SIM_PY" -m pip install -q -e "$WORKTREE" --no-deps
    [[ -d "$WBC_REPO/gr00t_wbc/dexmg/gr00trobocasa" ]] && \
      "$SIM_PY" -m pip install -q -e "$WBC_REPO/gr00t_wbc/dexmg/gr00trobocasa" --no-deps
  fi
}

download_model() {
  mkdir -p "$(dirname "$MODEL")"
  if [[ -f "$MODEL/config.json" ]]; then
    echo "Checkpoint already present: $MODEL"
    return 0
  fi
  echo "=== Downloading CloudWalk GR00T-N1.6-G1-PnPAppleToPlate (~9 GB) ==="
  HF="${REPO_ROOT}/.venv/bin/hf"
  [[ -x "$HF" ]] || HF="$(command -v hf)"
  "$HF" download cloudwalk-research/GR00T-N1.6-G1-PnPAppleToPlate \
    --local-dir "$MODEL"
}

server_up() {
  "$MAIN_PY" -c "import socket; s=socket.socket(); s.settimeout(2); s.connect(('$HOST', $PORT)); s.close()" \
    2>/dev/null
}

stop_server() {
  if [[ -n "${SERVER_PID:-}" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}

start_server() {
  mkdir -p "$LOG_DIR"
  if server_up; then
    echo "Policy server already on $HOST:$PORT"
    return 0
  fi
  echo "Starting GR00T N1.6 policy server on $HOST:$PORT ..."
  (cd "$WORKTREE" && "$MAIN_PY" gr00t/eval/run_gr00t_server.py \
    --model-path "$MODEL" \
    --embodiment-tag UNITREE_G1 \
    --use-sim-policy-wrapper \
    --host "$HOST" \
    --port "$PORT" \
    --device cuda:0 \
    >"$LOG_DIR/server.log" 2>&1) &
  SERVER_PID=$!
  for _ in $(seq 1 120); do
    if server_up; then
      echo "Server ready (pid $SERVER_PID)"
      return 0
    fi
    sleep 2
  done
  tail -30 "$LOG_DIR/server.log" || true
  return 1
}

run_rollout() {
  mkdir -p "$LOG_DIR"
  echo "=== Closed-loop rollout: $N_EPISODES episodes, n_action_steps=$N_ACTION_STEPS ==="
  (cd "$WORKTREE" && "$SIM_PY" gr00t/eval/rollout_policy.py \
    --n_episodes "$N_EPISODES" \
    --max_episode_steps "$MAX_STEPS" \
    --env_name gr00tlocomanip_g1_sim/LMPnPAppleToPlateDC_G1_gear_wbc \
    --policy_client_host "$HOST" \
    --policy_client_port "$PORT" \
    --n_action_steps "$N_ACTION_STEPS" \
    --n_envs "$N_ENVS" \
    2>&1 | tee "$LOG_DIR/rollout.log")
  grep -E "Success rate|success" "$LOG_DIR/rollout.log" | tail -5 || true
}

if [[ "$SETUP" == 1 ]]; then
  setup_n16
fi

if [[ "$DOWNLOAD" == 1 ]]; then
  download_model
fi

if [[ "$SETUP" == 1 && "$DOWNLOAD" == 0 ]]; then exit 0; fi
if [[ "$DOWNLOAD" == 1 && "$SETUP" == 0 ]]; then exit 0; fi
if [[ "$SETUP" == 1 && "$DOWNLOAD" == 1 ]]; then exit 0; fi

[[ -d "$WORKTREE" ]] || ensure_worktree
[[ -x "$SIM_PY" ]] || { echo "Run setup first: bash $0 --setup"; exit 1; }
[[ -f "$MODEL/config.json" ]] || { echo "Run download: bash $0 --download"; exit 1; }

ensure_wbc_venv
mkdir -p "$LOG_DIR"

trap stop_server EXIT
start_server
run_rollout

echo ""
echo "Done. Logs: $LOG_DIR/"

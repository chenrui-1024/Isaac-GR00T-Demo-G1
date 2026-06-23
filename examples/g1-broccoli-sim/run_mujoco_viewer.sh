#!/usr/bin/env bash
# Broccoli sim with live MuJoCo views:
#   1) MuJoCo 3D scene window — drag mouse to orbit / scroll to zoom (default ON)
#   2) Ego preview — fixed robot camera (what the VLA sees)
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$DEMO_DIR/../.." && pwd)"
export PYTHONPATH="$DEMO_DIR${PYTHONPATH:+:$PYTHONPATH}"

export DISPLAY="${DISPLAY:-:1}"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

MODEL="${BROCCOLI_MODEL_PATH:-$REPO_ROOT/gr00t-n17-g1-inspire-broccoli-tray-20k}"
ROBOCASA_VENV="$REPO_ROOT/gr00t/eval/sim/robocasa-gr1-tabletop-tasks/robocasa_uv/.venv"
MAIN_PY="$REPO_ROOT/.venv/bin/python"
SIM_PY="$ROBOCASA_VENV/bin/python"
N_EPISODES="${N_EPISODES:-1}"
STEP_DELAY="${STEP_DELAY:-0.02}"
MAX_SIM_STEPS="${MAX_SIM_STEPS:-2880}"
HOLD_SECONDS="${HOLD_SECONDS:-15}"
HOST="${GR00T_SERVER_HOST:-127.0.0.1}"
PORT="${GR00T_SERVER_PORT:-5555}"
VIDEO_DIR="${VIDEO_DIR:-$REPO_ROOT/demos/broccoli_sim/videos}"
LOG_DIR="${LOG_DIR:-$REPO_ROOT/demos/broccoli_sim/logs}"
MUJOCO_3D="${MUJOCO_3D:-1}"
SHOW_EGO="${SHOW_EGO:-1}"

mkdir -p "$VIDEO_DIR" "$LOG_DIR"

if [[ "$MUJOCO_3D" == "1" ]]; then
  unset MUJOCO_GL PYOPENGL_PLATFORM || true
  export MUJOCO_GL=glfw
else
  export MUJOCO_GL="${MUJOCO_GL:-egl}"
  export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
fi

echo "=== Broccoli sim — live views ==="
echo "DISPLAY=$DISPLAY  episodes=$N_EPISODES  MUJOCO_3D=$MUJOCO_3D  SHOW_EGO=$SHOW_EGO"
echo "Videos: $VIDEO_DIR  logs: $LOG_DIR"
echo ""

"$MAIN_PY" "$DEMO_DIR/setup_unitree_g1_meshes.py" || true

"$SIM_PY" "$DEMO_DIR/verify_broccoli_alignment.py" --skip-server \
  > "$LOG_DIR/align_preflight.log" 2>&1 || {
  echo "Alignment check failed — see $LOG_DIR/align_preflight.log"
  tail -20 "$LOG_DIR/align_preflight.log"
  exit 1
}

if ! "$MAIN_PY" -c "import socket; s=socket.socket(); s.settimeout(2); s.connect(('$HOST', $PORT))" 2>/dev/null; then
  echo "Starting policy server..."
  "$MAIN_PY" "$REPO_ROOT/gr00t/eval/run_gr00t_server.py" \
    --model-path "$MODEL" \
    --embodiment-tag NEW_EMBODIMENT \
    --use-sim-policy-wrapper \
    --host "$HOST" --port "$PORT" \
    > "$LOG_DIR/server.log" 2>&1 &
  for _ in $(seq 1 90); do
    "$MAIN_PY" -c "import socket; s=socket.socket(); s.settimeout(1); s.connect(('$HOST', $PORT))" 2>/dev/null && break
    sleep 2
  done
fi

ARGS=(
  --model-path "$MODEL"
  --n-episodes "$N_EPISODES"
  --n-action-steps 16
  --max-episode-steps "$MAX_SIM_STEPS"
  --hold-after-episode-s "$HOLD_SECONDS"
  --no-start-server
  --video-dir "$VIDEO_DIR"
)
[[ "$MUJOCO_3D" == "1" ]] && ARGS+=(--mujoco-3d-viewer --step-delay-s "$STEP_DELAY")
[[ "$SHOW_EGO" == "1" ]] && ARGS+=(--show-ego-preview)

"$SIM_PY" "$DEMO_DIR/gr00t_broccoli_sim_rollout.py" "${ARGS[@]}"

PLAYABLE="$REPO_ROOT/demos/broccoli_sim/vision_playable.mp4"
if [[ -f "$PLAYABLE" ]]; then
  echo ""
  echo "Playable video: $PLAYABLE"
fi

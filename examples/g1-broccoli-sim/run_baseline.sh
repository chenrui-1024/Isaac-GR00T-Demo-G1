#!/usr/bin/env bash
# Closed-loop G1 Inspire broccoli-tray baseline using GR00T N1.7 + real-teleop checkpoint.
#
# Usage:
#   bash examples/g1-broccoli-sim/run_baseline.sh --setup      # RoboCasa venv + patches + meshes
#   bash examples/g1-broccoli-sim/run_baseline.sh --download   # fetch ~6.5 GB checkpoint
#   bash examples/g1-broccoli-sim/run_baseline.sh              # smoke: 3 episodes (headless)
#   bash examples/g1-broccoli-sim/run_baseline.sh --episodes 5
#
# Model: https://huggingface.co/PID0930/gr00t-n17-g1-inspire-broccoli-tray-20k
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$DEMO_DIR/../.." && pwd)"
export PYTHONPATH="$DEMO_DIR${PYTHONPATH:+:$PYTHONPATH}"

MODEL="${BROCCOLI_MODEL_PATH:-$REPO_ROOT/gr00t-n17-g1-inspire-broccoli-tray-20k}"
ROBOCASA_VENV="$REPO_ROOT/gr00t/eval/sim/robocasa-gr1-tabletop-tasks/robocasa_uv/.venv"
MAIN_PY="$REPO_ROOT/.venv/bin/python"
SIM_PY="$ROBOCASA_VENV/bin/python"
HOST="${GR00T_SERVER_HOST:-127.0.0.1}"
PORT="${GR00T_SERVER_PORT:-5555}"
N_EPISODES=3
MAX_STEPS=720
SETUP=0
DOWNLOAD=0
LOG_DIR="${LOG_DIR:-$REPO_ROOT/demos/broccoli_sim/logs}"
VIDEO_DIR="${VIDEO_DIR:-$REPO_ROOT/demos/broccoli_sim/videos}"

export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export DISPLAY="${DISPLAY:-:1}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

usage() {
  sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage ;;
    --setup) SETUP=1 ;;
    --download) DOWNLOAD=1 ;;
    --episodes) N_EPISODES="${2:?need N}"; shift ;;
    --model-path) MODEL="${2:?need path}"; shift ;;
    --port) PORT="${2:?need port}"; shift ;;
    *) echo "Unknown argument: $1"; usage ;;
  esac
  shift
done

setup_sim() {
  if [[ ! -x "$MAIN_PY" ]]; then
    echo "Creating GR00T N1.7 venv ..."
    (cd "$REPO_ROOT" && uv sync --extra gpu)
  fi

  if [[ ! -x "$SIM_PY" ]]; then
    echo "=== Setting up RoboCasa GR1 tabletop sim (10–20 min) ==="
    bash "$REPO_ROOT/gr00t/eval/sim/robocasa-gr1-tabletop-tasks/setup_RoboCasaGR1TabletopTasks.sh"
  else
    echo "RoboCasa venv OK: $ROBOCASA_VENV"
  fi

  bash "$DEMO_DIR/apply_robocasa_patches.sh"
  "$MAIN_PY" "$DEMO_DIR/setup_unitree_g1_meshes.py" || true
}

download_model() {
  mkdir -p "$(dirname "$MODEL")"
  if [[ -f "$MODEL/config.json" ]]; then
    echo "Checkpoint already present: $MODEL"
    return 0
  fi
  echo "Downloading PID0930/gr00t-n17-g1-inspire-broccoli-tray-20k → $MODEL"
  "$MAIN_PY" -m pip install -q "huggingface_hub[cli]" 2>/dev/null || true
  hf download PID0930/gr00t-n17-g1-inspire-broccoli-tray-20k --local-dir "$MODEL"
}

[[ "$SETUP" == "1" ]] && setup_sim
[[ "$DOWNLOAD" == "1" ]] && download_model

if [[ ! -x "$SIM_PY" ]]; then
  echo "RoboCasa sim venv missing. Run: bash $0 --setup"
  exit 1
fi
if [[ ! -f "$MODEL/config.json" ]]; then
  echo "Checkpoint missing at $MODEL. Run: bash $0 --download"
  exit 1
fi

mkdir -p "$LOG_DIR" "$VIDEO_DIR"

echo "=== Broccoli VLA sim rollout ($N_EPISODES episodes) ==="
echo "Model: $MODEL"
echo "Videos: $VIDEO_DIR"

"$SIM_PY" "$DEMO_DIR/gr00t_broccoli_sim_rollout.py" \
  --model-path "$MODEL" \
  --host "$HOST" \
  --port "$PORT" \
  --n-episodes "$N_EPISODES" \
  --n-action-steps 16 \
  --max-episode-steps "$MAX_STEPS" \
  --video-dir "$VIDEO_DIR" \
  2>&1 | tee "$LOG_DIR/baseline.log"

echo ""
echo "Logs: $LOG_DIR/baseline.log"
echo "Videos: $VIDEO_DIR"

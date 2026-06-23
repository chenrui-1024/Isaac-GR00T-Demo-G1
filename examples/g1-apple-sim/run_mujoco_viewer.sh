#!/usr/bin/env bash
# Live MuJoCo 3D + ego-view for G1 Apple-to-Plate (N1.6 CloudWalk checkpoint).
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$DEMO_DIR/../.." && pwd)"
N16="${G1_APPLE_N16_WORKTREE:-$REPO_ROOT/../Isaac-GR00T-n1d6}"
WBC_PY="$N16/gr00t/eval/sim/GR00T-WholeBodyControl/GR00T-WholeBodyControl_uv/.venv/bin/python"
export DISPLAY="${DISPLAY:-:1}"
export G1_APPLE_N16_WORKTREE="$N16"
export PYTHONPATH="$N16${PYTHONPATH:+:$PYTHONPATH}"

unset MUJOCO_GL PYOPENGL_PLATFORM || true
export MUJOCO_GL=glfw

fuser -k 5556/tcp 2>/dev/null || true
sleep 1

echo "=== Apple sim — live MuJoCo + ego view ==="
echo "DISPLAY=$DISPLAY"
echo "  Main window: free orbit camera (mouse drag)"
echo "  Robot auto-restarts each episode. Press Enter in terminal to quit."

if ! "$WBC_PY" -c "import torch, gr00t, gr00t_wbc" 2>/dev/null; then
  bash "$DEMO_DIR/run_baseline.sh" --setup
fi

exec "$WBC_PY" "$DEMO_DIR/gr00t_apple_sim_viewer.py" \
  --mujoco-onscreen \
  --show-ego-preview \
  --continuous \
  --pause-between-episodes-s 1 \
  "$@"

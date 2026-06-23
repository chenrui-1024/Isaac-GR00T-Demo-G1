#!/usr/bin/env bash
# ============================================================================
# GR00T → SONIC → G1  — One-command demo (all prompts + MuJoCo overlay)
# ============================================================================
# Usage:
#   bash examples/g1-sonic-lafan/run_demo.sh                  # circle prompts
#   bash examples/g1-sonic-lafan/run_demo.sh --stable         # only stable run prompts
#   bash examples/g1-sonic-lafan/run_demo.sh --prompt run3    # single prompt
#   bash examples/g1-sonic-lafan/run_demo.sh --benchmark 12   # benchmark all, 12s each
#   bash examples/g1-sonic-lafan/run_demo.sh --flow3          # flow3 demo sequence
#   bash examples/g1-sonic-lafan/run_demo.sh --interval 15    # seconds per prompt (default 15)
# ============================================================================
set -euo pipefail

DEMO_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$DEMO_DIR/../.." && pwd)"
GR00T_DIR="$REPO_ROOT"
WBC_DIR="${GR00T_WBC_DIR:-$HOME/GR00T-WholeBodyControl}"
DDS_URI="${CYCLONEDDS_URI:-file:///home/ubuntu/cyclonedds.xml}"
DISPLAY="${DISPLAY:-:1}"
export GR00T_SONIC_MODEL="${GR00T_SONIC_MODEL:-$REPO_ROOT/GR00T-N1.7-G1-SONIC-LAFAN}"
export PYTHONPATH="$DEMO_DIR${PYTHONPATH:+:$PYTHONPATH}"

MODE="circle"
PROMPT_KEY=""
INTERVAL=15
BENCHMARK=""
BRIDGE_EXTRA=()
LOG_FILE="/tmp/gr00t_prompt_stats.jsonl"

usage() {
  sed -n '4,12p' "$0" | sed 's/^# \{0,1\}//'
  exit 0
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage ;;
    --all) MODE="all" ;;
    --circle) MODE="circle" ;;
    --stable) MODE="stable" ;;
    --flow3) MODE="flow3" ;;
    --fight-all) MODE="fight-all" ;;
    --run-all) MODE="run-all" ;;
    --dance-all) MODE="dance-all" ;;
    --benchmark)
      MODE="benchmark"
      BENCHMARK="${2:-12}"
      shift
      ;;
    --prompt|--prompt-key)
      MODE="single"
      PROMPT_KEY="${2:?need prompt key e.g. run3}"
      shift
      ;;
    --interval)
      INTERVAL="${2:?need seconds}"
      shift
      ;;
    *) echo "Unknown option: $1"; usage ;;
  esac
  shift
done

# ~55 steps/s → steps per prompt interval
PROMPT_INTERVAL=$((INTERVAL * 55))

case "$MODE" in
  all)        BRIDGE_EXTRA=(--all) ;;
  circle)     BRIDGE_EXTRA=(--circle) ;;
  stable)     BRIDGE_EXTRA=(--stable) ;;
  flow3)      BRIDGE_EXTRA=(--flow3) ;;
  fight-all)  BRIDGE_EXTRA=(--fight-all) ;;
  run-all)    BRIDGE_EXTRA=(--run-all) ;;
  dance-all)  BRIDGE_EXTRA=(--dance-all) ;;
  benchmark)  BRIDGE_EXTRA=(--benchmark-all --benchmark-duration "$BENCHMARK" --log-file "$LOG_FILE") ;;
  single)     BRIDGE_EXTRA=(--prompt-key "$PROMPT_KEY") ;;
esac
BRIDGE_EXTRA+=(--prompt-interval "$PROMPT_INTERVAL" --log-file "$LOG_FILE")

cleanup() {
  echo ""
  echo "Cleaning up..."
  kill "$SIM_PID" "$CPP_PID" "$BRIDGE_PID" 2>/dev/null || true
  wait "$SIM_PID" "$CPP_PID" "$BRIDGE_PID" 2>/dev/null || true
}
trap cleanup EXIT INT TERM

pkill -f "python -m gear_sonic.scripts.run_sim_loop" 2>/dev/null || true
pkill -f "./target/release/g1_deploy_onnx_ref" 2>/dev/null || true
pkill -f "gr00t_sonic_live_bridge.py" 2>/dev/null || true
sleep 2
rm -f /tmp/gr00t_current_prompt.txt

export DISPLAY CYCLONEDDS_URI="$DDS_URI"

echo "╔══════════════════════════════════════════════════════════════╗"
echo "║  GR00T → SONIC → G1   (mode: $MODE, ${INTERVAL}s/prompt)          ║"
echo "║  Prompt text shown in MuJoCo viewer (top-left overlay)       ║"
echo "╚══════════════════════════════════════════════════════════════╝"
echo ""

wait_for_lowstate() {
  echo -n "  Waiting for DDS rt/lowstate"
  cd "$WBC_DIR"
  source .venv_teleop/bin/activate
  if env CYCLONEDDS_URI="$DDS_URI" python3 - <<'PY'
import os, sys, time
os.environ["CYCLONEDDS_URI"] = "file:///home/ubuntu/cyclonedds.xml"
from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_
ChannelFactoryInitialize(0, "lo")
sub = ChannelSubscriber("rt/lowstate", LowState_)
sub.Init(lambda m: None, 10)
for _ in range(40):
    if sub.Read(timeout=0.5):
        sys.exit(0)
    time.sleep(0.5)
sys.exit(1)
PY
  then
    echo " ✓"
    return 0
  fi
  echo " ✗ timeout"
  tail -15 /tmp/pipeline_sim.log
  return 1
}

wait_for_cpp_healthy() {
  echo -n "  Verifying C++ control loop"
  for i in $(seq 1 20); do
    sleep 2
    if ! kill -0 "$CPP_PID" 2>/dev/null; then
      echo " ✗ crashed"
      tail -25 /tmp/pipeline_cpp.log | strings
      return 1
    fi
    if grep -q "Safety check failed\|Lost LowState" /tmp/pipeline_cpp.log 2>/dev/null; then
      echo " ✗ safety fail"
      tail -25 /tmp/pipeline_cpp.log | strings
      return 1
    fi
    if grep -q "transitioning to CONTROL state\|Streamed motion: control started" /tmp/pipeline_cpp.log 2>/dev/null; then
      echo " ✓ control active"
      return 0
    fi
    if ss -tlnp 2>/dev/null | grep -q ":5557"; then
      echo -n "."
    fi
  done
  # Port up and no crash = ok even if control not started yet (bridge will send start)
  if kill -0 "$CPP_PID" 2>/dev/null && ss -tlnp 2>/dev/null | grep -q ":5557"; then
    echo " ✓ (port 5557 up)"
    return 0
  fi
  echo " ✗ unhealthy"
  tail -25 /tmp/pipeline_cpp.log | strings
  return 1
}

# --- Step 1: MuJoCo Sim ---
echo "[1/3] MuJoCo simulation..."
cd "$WBC_DIR"
source .venv_teleop/bin/activate
env CYCLONEDDS_URI="$DDS_URI" DISPLAY="$DISPLAY" \
  python -m gear_sonic.scripts.run_sim_loop --interface sim --env_name default --no-enable-elastic-band \
  > /tmp/pipeline_sim.log 2>&1 &
SIM_PID=$!

for i in $(seq 1 20); do
  sleep 1
  kill -0 "$SIM_PID" 2>/dev/null || { tail -10 /tmp/pipeline_sim.log; exit 1; }
done
wait_for_lowstate || exit 1
echo "  ✓ Sim PID=$SIM_PID"

# --- Step 2: C++ SONIC WBC ---
echo "[2/3] C++ SONIC WBC..."
export TensorRT_ROOT="$HOME/TensorRT-10.13.3.9"
export LD_LIBRARY_PATH="$TensorRT_ROOT/lib:${LD_LIBRARY_PATH:-}"
cd "$WBC_DIR/gear_sonic_deploy"
( sleep 3; printf '\n' ) | env CYCLONEDDS_URI="$DDS_URI" \
  ./target/release/g1_deploy_onnx_ref lo policy/release/model_decoder.onnx reference/example/ \
  --obs-config policy/release/observation_config.yaml \
  --encoder-file policy/release/model_encoder.onnx \
  --planner-file planner/target_vel/V2/planner_sonic.onnx \
  --input-type zmq_manager --output-type all --zmq-host localhost --disable-crc-check \
  > /tmp/pipeline_cpp.log 2>&1 &
CPP_PID=$!

for i in $(seq 1 40); do
  sleep 3
  kill -0 "$CPP_PID" 2>/dev/null || { tail -20 /tmp/pipeline_cpp.log; exit 1; }
  if ss -tlnp 2>/dev/null | grep -q ":5557"; then
    echo "  ✓ C++ port ready (${i}x3s) PID=$CPP_PID"
    break
  fi
done
wait_for_cpp_healthy || exit 1

# --- Step 3: GR00T Bridge ---
echo "[3/3] GR00T bridge (${MODE})..."
cd "$GR00T_DIR"
source .venv/bin/activate
HF_HUB_OFFLINE=1 python -u "$DEMO_DIR/gr00t_sonic_live_bridge.py" "${BRIDGE_EXTRA[@]}" \
  > /tmp/pipeline_bridge.log 2>&1 &
BRIDGE_PID=$!
echo "  ✓ Bridge PID=$BRIDGE_PID"
echo ""
echo "Logs:  /tmp/pipeline_sim.log  /tmp/pipeline_cpp.log  /tmp/pipeline_bridge.log"
echo "Prompt overlay file: /tmp/gr00t_current_prompt.txt"
echo ""
echo "Press Ctrl+C to stop."

if [[ "$MODE" == "benchmark" ]]; then
  wait "$BRIDGE_PID" || true
  echo ""
  echo "Benchmark report: /tmp/gr00t_prompt_report.json"
  python3 -c "import json; r=json.load(open('/tmp/gr00t_prompt_report.json')); print('Ranking:', ' > '.join(r['ranking']))" 2>/dev/null || true
else
  wait "$BRIDGE_PID" "$CPP_PID" "$SIM_PID" 2>/dev/null || true
fi

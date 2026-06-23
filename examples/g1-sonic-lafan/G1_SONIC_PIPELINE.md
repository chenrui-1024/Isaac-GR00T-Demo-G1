# GR00T → SONIC → G1 Pipeline Guide

End-to-end guide for running the G1 humanoid dance/locomotion pipeline:
**GR00T VLA → Python Bridge → SONIC WBC (C++) → MuJoCo Sim**

Last updated: 2026-06-18

---

## Is this a VLA or LA?

The checkpoint [wsagi/GR00T-N1.7-G1-SONIC-LAFAN](https://huggingface.co/wsagi/GR00T-N1.7-G1-SONIC-LAFAN) is a **VLA model** (vision + language + proprio → action tokens). Its training inputs include `ego_view` camera, proprioception, and text prompt.

**Our live bridge currently runs in LA mode** (language + proprio only):

```python
"video": {"ego_view": np.zeros((1, 1, 224, 224, 3), dtype=np.uint8)}  # dummy black image
```

So in practice: **prompt + robot joint state → motion tokens → SONIC WBC**. No real camera is fed. The vision encoder sees zeros, so behavior is driven almost entirely by the **memorized text phrases** and current `body_q`.

| Term | What we have |
|------|----------------|
| Model architecture | VLA (GR00T N1.7 with frozen VLM) |
| Live deployment | **LA** — language + proprio, no real vision |
| Action output | 64-dim SONIC `motion_token` (not direct joint targets) |
| Downstream | GEAR-SONIC WBC decodes tokens → 29-DoF G1 control |

To run as a **full VLA**, you would need to pipe a real `ego_view` camera stream into the bridge (same shape as training: resized to model input).

### Comparison: [PID0930/gr00t-n17-g1-inspire-broccoli-tray-20k](https://huggingface.co/PID0930/gr00t-n17-g1-inspire-broccoli-tray-20k)

| | LAFAN (ours) | Broccoli tray (PID0930) |
|--|-------------|-------------------------|
| **Type** | VLA → SONIC tokens | VLA → direct joint actions |
| **Robot** | Unitree G1 SONIC (29-DoF WBC) | G1 + Inspire DFX56 hands (26-DOF) |
| **Task** | Whole-body dance/locomotion | Pick broccoli plush → red tray |
| **Vision in training** | Yes (`ego_view`) | Yes (ego-view camera) |
| **Our live vision** | No (zeros) | Would need real camera for full VLA |
| **Workflow** | GR00T → bridge → SONIC C++ → MuJoCo | `run_gr00t_server.py` → manipulation env |
| **Same pipeline?** | **No** — different embodiment, action space, and no SONIC WBC |

The broccoli model is a **real manipulation VLA** (camera + language + proprio → end-effector/hand joints), but it is **not compatible** with our SONIC MuJoCo pipeline without major changes (different checkpoint, embodiment tag `new_embodiment`, 26-dim actions, Inspire hands, manipulation sim/real robot).

**Should you try it?** Only if you want a **pick-and-place manipulation** task on a G1 with Inspire hands and a real/sim camera — not for whole-body dance. Different goal, different stack.

---

## Quick Start (read this first)

### One command — starts everything

```bash
bash ~/Isaac-GR00T/run_demo.sh
```

This automatically:
1. Starts MuJoCo simulation
2. Waits for DDS robot state (`rt/lowstate`)
3. Starts C++ SONIC whole-body controller (WBC)
4. Starts GR00T bridge with **circle demo** (all prompts, one by one)

**Default:** cycles 7 prompts every **15 seconds**, loops forever.

### What you should do after running

1. **Look at the MuJoCo 3D window** (`DISPLAY=:1`)
2. **Read the top-left overlay** — shows current prompt, e.g.:
   ```
   [1/7] run1  jog forward then run backward
   stability score: 93.0
   ```
3. **Just watch** — prompts switch automatically, no typing needed
4. **Don't close the terminal** where `run_demo.sh` is running

### Stop the demo

Press **Ctrl+C** in the terminal running `run_demo.sh`, or:

```bash
pkill -f "run_sim_loop|g1_deploy_onnx|gr00t_sonic_live"
```

### Run again later

```bash
bash ~/Isaac-GR00T/run_demo.sh
```

---

## Circle Demo Sequence (default)

Prompts play **one by one**, then repeat:

| Order | Key | Prompt | ~Duration |
|-------|-----|--------|-----------|
| 1 | run1 | jog forward then run backward | 15s |
| 2 | run2 | sprint back and forth then backpedal | 15s |
| 3 | run3 | run in a circle | 15s |
| 4 | dance1 | moonwalk | 15s |
| 5 | fight1 | combat strikes and combo kicks | 15s |
| 6 | fight2 | block and push-kick | 15s |
| 7 | fight3 | fierce swings | 15s |
| → | | loops back to run1 | |

Change duration per prompt:

```bash
bash ~/Isaac-GR00T/run_demo.sh --interval 20   # 20 seconds each
```

---

## All Run Modes

`run_demo.sh` and `run_all.sh` are the same launcher (`run_all.sh` calls `run_demo.sh`).

```bash
# Default — circle demo (run1→run2→run3→dance1→fight1→2→3)
bash ~/Isaac-GR00T/run_demo.sh

# Most stable — only run prompts (best if robot keeps falling)
bash ~/Isaac-GR00T/run_demo.sh --stable

# Single prompt
bash ~/Isaac-GR00T/run_demo.sh --prompt run3

# Original flow3 sequence from model card
bash ~/Isaac-GR00T/run_demo.sh --flow3

# Benchmark all 8 prompts, rank stability, then exit
bash ~/Isaac-GR00T/run_demo.sh --benchmark 12

# Help
bash ~/Isaac-GR00T/run_demo.sh --help
```

### Bridge-only modes (if sim + C++ already running)

```bash
cd ~/Isaac-GR00T && source .venv/bin/activate

python gr00t_sonic_live_bridge.py --circle          # default demo loop
python gr00t_sonic_live_bridge.py --stable          # stable run prompts
python gr00t_sonic_live_bridge.py --prompt-key run3 # single prompt
python gr00t_sonic_live_bridge.py --flow3           # flow3 sequence
python gr00t_sonic_live_bridge.py --fight-all       # all 3 fight prompts
python gr00t_sonic_live_bridge.py --run-all         # all 3 run prompts
python gr00t_sonic_live_bridge.py --list-prompts    # show all 8 phrases

# Custom order
python gr00t_sonic_live_bridge.py --sequence run1,run2,run3,dance1,fight1,fight2,fight3
```

---

## Official Prompts (8 memorized LAFAN windows)

Use **exact phrases** — the model memorized these 8 clips only.
Generic text like `"dance"` or `"jump"` will not work reliably.

| Key | Prompt | Category | Live stability |
|-----|--------|----------|----------------|
| `run3` | run in a circle | Run | ★★★ Best (92.1) |
| `run2` | sprint back and forth then backpedal | Run | ★★★ (90.5) |
| `dance1` | moonwalk | Dance | ★★☆ (89.5) |
| `run1` | jog forward then run backward | Run | ★★☆ (89.4) |
| `dance2` | spin, step back, and clap | Dance | ★★☆ (88.0) |
| `fight3` | fierce swings | Fight | ★★☆ (85.7) |
| `fight2` | block and push-kick | Fight | ★★☆ (84.7) |
| `fight1` | combat strikes and combo kicks | Fight | ★☆☆ Worst — falls fast (2.1) |

**Tip:** Use `--stable` or `--prompt run3` if the robot keeps falling.

---

## MuJoCo Prompt Overlay

The current prompt is shown **top-left** in the MuJoCo viewer.

- Bridge writes: `/tmp/gr00t_current_prompt.txt`
- Sim reads it in `base_sim.py` via `viewer.set_texts()`
- Updates every prompt switch + every ~4 seconds with stability score

Example overlay:
```
[3/7] run3  run in a circle
stability score: 92.1
```

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────┐
│                         GR00T (Vision-Language-Action)                  │
│  Model: GR00T-N1.7-G1-SONIC-LAFAN (UNITREE_G1_SONIC embodiment)       │
│  Output: 40 × 64-dim motion_token (latent dance motion)                │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│              Python Bridge (gr00t_sonic_live_bridge.py)                 │
│  • Subscribes C++ debug output (ZMQ :5557) → reads body_q               │
│  • Runs GR00T inference every 40 steps → 40 new tokens                  │
│  • Publishes tokens to C++ (ZMQ :5556, pose topic, Protocol v4)         │
│  • Sends command: start=True, planner=False (streamed-motion mode)      │
│  • Writes prompt overlay to /tmp/gr00t_current_prompt.txt               │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│              C++ SONIC WBC (g1_deploy_onnx_ref)                         │
│  • Reads robot state via DDS (rt/lowstate)                              │
│  • Receives GR00T tokens via ZMQ pose topic                             │
│  • TensorRT policy decoder: 994-dim obs → 29-dim joint action           │
│  • Whole-body controller: balance + track joint targets                 │
│  • Publishes motor commands via DDS (rt/lowcmd)                         │
│  • Publishes debug state via ZMQ (:5557, topic g1_debug)                │
└────────────────────────────────┬────────────────────────────────────────┘
                                 │ DDS
                                 ▼
┌─────────────────────────────────────────────────────────────────────────┐
│              MuJoCo Simulation (run_sim_loop)                           │
│  • G1 29-DOF + floating pelvis (floating_base_joint)                    │
│  • PD motor control, physics at 200 Hz                                  │
│  • Publishes state: rt/lowstate, rt/odostate                            │
│  • Receives commands: rt/lowcmd                                        │
│  • Shows prompt overlay in viewer (top-left)                            │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## What Each Component Does

### 1. MuJoCo Sim (`run_sim_loop`)

| Item | Detail |
|------|--------|
| **Role** | Physics simulator for the G1 humanoid |
| **Model** | 29 body joints + 7×2 hand joints, floating pelvis |
| **Communication** | DDS: `rt/lowstate`, `rt/odostate` (out), `rt/lowcmd` (in) |
| **Critical flag** | `--no-enable-elastic-band` — without this, a virtual spring locks the pelvis |

### 2. C++ SONIC WBC (`g1_deploy_onnx_ref`)

| Item | Detail |
|------|--------|
| **Role** | Real-time whole-body controller (50 Hz) |
| **Input** | Robot state (DDS) + motion tokens (ZMQ) |
| **Policy** | TensorRT decoder: 994-dim observation → 29-dim joint targets |
| **Output** | Motor commands to sim + debug on ZMQ port 5557 |
| **Mode** | `zmq_manager` with **STREAMED_MOTION** (`planner=False`) |

> **Note:** This pipeline uses **streamed-motion mode**, not the locomotion planner.
> GR00T sends motion tokens; the WBC decodes them and keeps balance.
> `planner=True` makes C++ ignore GR00T tokens — don't use it.

### 3. GR00T Bridge (`gr00t_sonic_live_bridge.py`)

| Item | Detail |
|------|--------|
| **Role** | Connects the VLA model to the C++ pipeline |
| **Loop** | Read `body_q` from :5557 → GR00T inference every 40 steps → send tokens to :5556 |
| **Command** | `start=True, planner=False` to enable streamed-motion control |
| **Logging** | Per-prompt stability stats → `/tmp/gr00t_prompt_stats.jsonl` |

### 4. GR00T Model (`GR00T-N1.7-G1-SONIC-LAFAN`)

| Item | Detail |
|------|--------|
| **Role** | Vision-language-action model fine-tuned on LAFAN dance motion |
| **Input** | Robot state (29 joints) + language prompt + dummy video |
| **Output** | 40-step motion latent tokens (64-dim each) |
| **Note** | Only 8 exact prompts are reliable (memorized LAFAN clips) |

---

## How to Verify It's Working

| Check | Expected log / behavior |
|-------|-------------------------|
| Sim started | No `error in simulator` in sim log |
| DDS ready | `Waiting for DDS rt/lowstate ✓` in run_demo output |
| C++ port open | Port 5557 listening |
| C++ control started | `Streamed motion: control started` |
| C++ in control loop | `transitioning to CONTROL state` |
| Tokens received | `Protocol v4: Received 64D token` |
| Tokens used by policy | `[Token Flow] Copied external tokens` |
| Bridge inferring | `[N] GR00T inference... Token: range=[...]` |
| Prompt overlay | `/tmp/gr00t_current_prompt.txt` updates |
| Robot moving | Joints animating in MuJoCo viewer |

### Monitor logs

```bash
tail -f /tmp/pipeline_bridge.log   # GR00T token inference + prompt switches
tail -f /tmp/pipeline_cpp.log      # C++ control + token reception
tail -f /tmp/pipeline_sim.log      # MuJoCo sim
tail -f /tmp/run_demo_user.log     # launcher output (if using tee)
```

### Check processes are alive

```bash
pgrep -af "run_sim_loop|g1_deploy_onnx|gr00t_sonic_live"
ss -tlnp | grep -E "5556|5557"
cat /tmp/gr00t_current_prompt.txt
```

All 3 processes must be running. Port **5557** must be open (C++ debug).

---

## Manual Start (3 terminals)

Use this if `run_demo.sh` fails or you want more control.

**Terminal 1 — MuJoCo Sim** (wait ~15s, viewer appears)

```bash
cd ~/GR00T-WholeBodyControl
source .venv_teleop/bin/activate

env CYCLONEDDS_URI=file:///home/ubuntu/cyclonedds.xml DISPLAY=:1 \
  python -m gear_sonic.scripts.run_sim_loop \
    --interface sim --env_name default --no-enable-elastic-band
```

**Terminal 2 — C++ SONIC WBC** (wait until `Binding to port: 5557`)

```bash
export TensorRT_ROOT=$HOME/TensorRT-10.13.3.9
export LD_LIBRARY_PATH=$TensorRT_ROOT/lib:$LD_LIBRARY_PATH
export CYCLONEDDS_URI=file:///home/ubuntu/cyclonedds.xml

cd ~/GR00T-WholeBodyControl/gear_sonic_deploy
( sleep 3; printf '\n' ) | ./target/release/g1_deploy_onnx_ref lo \
    policy/release/model_decoder.onnx reference/example/ \
    --obs-config policy/release/observation_config.yaml \
    --encoder-file policy/release/model_encoder.onnx \
    --planner-file planner/target_vel/V2/planner_sonic.onnx \
    --input-type zmq_manager --output-type all \
    --zmq-host localhost --disable-crc-check
```

**Terminal 3 — GR00T Bridge** (first run loads model ~10–15s)

```bash
cd ~/Isaac-GR00T
source .venv/bin/activate
HF_HUB_OFFLINE=1 python -u gr00t_sonic_live_bridge.py --circle
```

---

## Prompt Benchmarking

Test all 8 prompts and get a stability ranking:

```bash
bash ~/Isaac-GR00T/run_prompt_benchmark.sh 12   # 12 seconds per prompt
# or
bash ~/Isaac-GR00T/run_demo.sh --benchmark 12
```

Results:
- `/tmp/gr00t_prompt_report.json` — ranked summary
- `/tmp/gr00t_prompt_stats.jsonl` — per-step JSONL log

Offline token comparison (no sim needed):

```bash
cd ~/Isaac-GR00T && source .venv/bin/activate
HF_HUB_OFFLINE=1 python gr00t_sonic_prompt_test.py
```

---

## ZMQ Protocol

| Port | Direction | Topic | Format |
|------|-----------|-------|--------|
| **5556** | Bridge → C++ | `command` | `{start: u8, stop: u8, planner: u8}` |
| **5556** | Bridge → C++ | `pose` | Protocol v4: `token_state` (64×f32) + `frame_index` (i64) |
| **5557** | C++ → Bridge | `g1_debug` | msgpack payload after topic prefix |

**Critical:** Use `planner=False` (0) for GR00T token injection.
`planner=True` makes C++ ignore the pose topic.

---

## File Map

### Isaac-GR00T repo (this project)

| File | Purpose |
|------|---------|
| **`run_demo.sh`** | **Main launcher** — one command, all prompts, MuJoCo overlay |
| `run_all.sh` | Alias → calls `run_demo.sh` |
| `run_prompt_benchmark.sh` | Benchmark all 8 prompts, rank stability |
| `gr00t_sonic_live_bridge.py` | GR00T → SONIC bridge (prompts, logging, overlay) |
| `gr00t_sonic_prompt_log.py` | Per-prompt stability logging + MuJoCo overlay writer |
| `gr00t_sonic_prompt_test.py` | Offline prompt token comparison |
| `gr00t_sonic_e2e.py` | Python-only test (no WBC — robot may fall) |
| `PIPELINE.md` | **This guide** |
| `project_status.md` | Detailed troubleshooting history |
| `GR00T-N1.7-G1-SONIC-LAFAN/` | Fine-tuned model weights (~6.3 GB, not in git) |

### GR00T-WholeBodyControl repo (separate, patched)

| File | Purpose |
|------|---------|
| `gear_sonic_deploy/target/release/g1_deploy_onnx_ref` | C++ WBC binary |
| `gear_sonic_deploy/policy/release/model_decoder.onnx` | SONIC policy decoder (994→29) |
| `gear_sonic/utils/mujoco_sim/base_sim.py` | MuJoCo sim + **prompt overlay** in viewer |
| `gear_sonic/utils/mujoco_sim/wbc_configs/g1_29dof_sonic_model12.yaml` | `ENABLE_ELASTIC_BAND: False` |
| `gear_sonic_deploy/.../zmq_manager.hpp` | Patched: `start_control_` in STREAMED_MOTION |

### Runtime files

| File | Purpose |
|------|---------|
| `/tmp/gr00t_current_prompt.txt` | Current prompt for MuJoCo overlay |
| `/tmp/pipeline_sim.log` | Sim log |
| `/tmp/pipeline_cpp.log` | C++ WBC log |
| `/tmp/pipeline_bridge.log` | GR00T bridge log |
| `/tmp/gr00t_prompt_report.json` | Benchmark ranking |
| `/home/ubuntu/cyclonedds.xml` | DDS config (localhost) |

---

## Environment Requirements

| Component | Version / Path |
|-----------|----------------|
| OS | Ubuntu 24.04 |
| GPU | NVIDIA RTX 4090 (or similar CUDA GPU) |
| CUDA | 13.0 |
| TensorRT | 10.13.3.9 (`$HOME/TensorRT-10.13.3.9`) |
| Python (GR00T) | 3.10 — `~/Isaac-GR00T/.venv` |
| Python (WBC sim) | 3.10 — `~/GR00T-WholeBodyControl/.venv_teleop` |
| MuJoCo | 3.6.0+ |
| Display | `:1` (for MuJoCo viewer) |

---

## Troubleshooting

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| Robot falls immediately | C++ WBC not running (check log for `Lost LowState`) | Re-run `run_demo.sh` — it waits for `Init Done` and retries once; check `pgrep -af g1_deploy_onnx` |
| `Lost LowState` / `Safety check failed` | C++ lost DDS sync during TensorRT load | Script re-verifies `rt/lowstate` and retries C++ once; ensure MuJoCo sim is running (`/tmp/pipeline_sim.log`) |
| No port 5557 | C++ crashed or not started | Check `/tmp/pipeline_cpp.log` |
| Planner timeout | `planner=True` by mistake | Bridge must use `planner=False` (default) |
| Base / pelvis locked | Elastic band enabled | `--no-enable-elastic-band` |
| No MuJoCo window | Wrong DISPLAY | `export DISPLAY=:1` before starting |
| Bridge stuck loading | Model missing | Check `GR00T-N1.7-G1-SONIC-LAFAN/` exists (~6.3 GB) |
| Fight prompts cause fall | fight1 unstable live | Use `--stable` or `--prompt run3` |
| Prompt overlay missing | Bridge not running | Check `/tmp/gr00t_current_prompt.txt` |
| `run_demo.sh` exits immediately | Don't Ctrl+C during startup | Wait ~2 min for GR00T model load |

### Restart from scratch

```bash
pkill -f "run_sim_loop|g1_deploy_onnx|gr00t_sonic_live"
sleep 2
bash ~/Isaac-GR00T/run_demo.sh
```

### Check C++ is healthy

```bash
strings /tmp/pipeline_cpp.log | grep -E "CONTROL|Streamed|Safety|ERROR|LowState" | tail -10
```

Good signs: `Streamed motion: control started`, `transitioning to CONTROL state`, `Protocol v4: Received 64D token`

Bad signs: `Safety check failed`, `Lost LowState`, `Program exiting normally`

---

## Key Fixes Applied

| Issue | Root Cause | Fix |
|-------|-----------|-----|
| Robot not dancing | Bridge sent `planner=True` | `planner=False` in bridge |
| Base locked | Elastic band holds pelvis | `--no-enable-elastic-band` |
| Control never starts | `start=True` ignored in STREAMED_MOTION | Patch `zmq_manager.hpp` |
| DDS failures | Missing `CYCLONEDDS_URI` | Set in all child processes |
| C++ dies on startup | No LowState yet | `run_demo.sh` waits for DDS first |
| Wrong prompt order | Manual switching | `--circle` mode loops all prompts |

---

## Known Limitations

1. **Only 8 prompts work** — model memorized LAFAN clips; new text won't generalize
2. **Fight1 falls fast** in live closed-loop — use run prompts for stability
3. **Live ≠ offline demo** — HuggingFace videos use offline concatenation (smoother)
4. **WBC patches outside git** — fixes in `~/GR00T-WholeBodyControl/`
5. **Model weights not in git** — `GR00T-N1.7-G1-SONIC-LAFAN/` must exist locally
6. **First C++ run** — TensorRT engine build can take 1–2 minutes

See `project_status.md` for detailed fix history and log examples.

---

## Cheat Sheet

```bash
# START (everything, circle demo)
bash ~/Isaac-GR00T/run_demo.sh

# STOP
pkill -f "run_sim_loop|g1_deploy_onnx|gr00t_sonic_live"

# STABLE mode (if robot keeps falling)
bash ~/Isaac-GR00T/run_demo.sh --stable

# SINGLE prompt
bash ~/Isaac-GR00T/run_demo.sh --prompt run3

# CHECK status
pgrep -af "run_sim_loop|g1_deploy_onnx|gr00t_sonic_live"
cat /tmp/gr00t_current_prompt.txt

# WATCH logs
tail -f /tmp/pipeline_bridge.log
```

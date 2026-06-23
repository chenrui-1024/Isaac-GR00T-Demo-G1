# G1 SONIC-LAFAN Motion — Guide

Whole-body **dance / locomotion** in MuJoCo: GR00T N1.7 VLA generates motion tokens, GEAR-SONIC C++ WBC keeps the G1 balanced, MuJoCo simulates physics.

**Model:** [wsagi/GR00T-N1.7-G1-SONIC-LAFAN](https://huggingface.co/wsagi/GR00T-N1.7-G1-SONIC-LAFAN) · **Commands:** [README.md](README.md)

---

## Downloads

| Item | Size | Notes |
|------|------|-------|
| GR00T N1.7 checkpoint | **~5.9 GB** | `GR00T-N1.7-G1-SONIC-LAFAN/` — set `GR00T_SONIC_MODEL` if elsewhere |
| Cosmos-Reason2-2B | **~4 GB** | VLM backbone required by N1.7 |
| GEAR-SONIC WBC | build | `~/GR00T-WholeBodyControl` + TensorRT 10.13.3.9 |

**Total disk: ~12–15 GB.**

| Requirement | Path / version |
|-------------|----------------|
| OS / GPU | Ubuntu 24.04, NVIDIA CUDA GPU |
| GR00T Python | `Isaac-GR00T/.venv` (3.10) |
| Sim Python | `~/GR00T-WholeBodyControl/.venv_teleop` |
| DDS config | `~/cyclonedds.xml` |
| Display | `DISPLAY=:1` (MuJoCo viewer) |

---

## Commands

| Goal | Command |
|------|---------|
| **Default** (stable run prompts) | `bash examples/g1-sonic-lafan/run_demo.sh` |
| All prompts (includes fight) | `bash examples/g1-sonic-lafan/run_demo.sh --circle` |
| Single prompt | `bash examples/g1-sonic-lafan/run_demo.sh --prompt run3` |
| Flow3 sequence (model card) | `bash examples/g1-sonic-lafan/run_demo.sh --flow3` |
| Benchmark all prompts | `bash examples/g1-sonic-lafan/run_demo.sh --benchmark 12` |
| Stop | `pkill -f "run_sim_loop\|g1_deploy_onnx\|gr00t_sonic_live"` |

Logs: `/tmp/pipeline_sim.log` · `/tmp/pipeline_cpp.log` · `/tmp/pipeline_bridge.log`

**Startup ~2 min** (TensorRT + GR00T load). Wait for `Init Done ✓` before the bridge runs.

---

## How it works

This is the core of the demo. Read this section carefully.

### Big picture: three processes

The pipeline is **not a single Python script**. Three programs run in parallel:

```mermaid
flowchart LR
  subgraph Bridge["GR00T bridge (N1.7 venv, GPU)"]
    VLA["GR00T N1.7 VLA\n64-dim motion tokens"]
  end
  subgraph WBC["SONIC C++ WBC"]
    TRT["TensorRT decoder\n994-dim obs → 29-DoF"]
  end
  subgraph Sim["MuJoCo sim (teleop venv)"]
    MUJ["G1 29-DoF + floating pelvis"]
  end
  Sim <-->|"DDS rt/lowstate / rt/lowcmd"| WBC
  Bridge <-->|"ZMQ :5556 / :5557"| WBC
  WBC --> MUJ
```

| Process | What it runs | Role |
|---------|--------------|------|
| **MuJoCo sim** | `gear_sonic.scripts.run_sim_loop` | Physics, viewer, publishes robot state on DDS |
| **C++ SONIC WBC** | `g1_deploy_onnx_ref` | 50 Hz balance + token tracking; motor commands |
| **GR00T bridge** | `gr00t_sonic_live_bridge.py` | Reads `body_q` from C++, runs VLA, streams tokens back |

`run_demo.sh` starts them in order: sim → wait for DDS → C++ (wait for **Init Done**) → bridge.

### Three layers

```
┌─────────────────────────────────────────────────────────┐
│  Layer 1 — VLA policy (GR00T N1.7, GPU)                 │
│  Input:  language prompt + body_q (29 joints) + dummy cam│
│  Output: 40 × 64-dim motion_token                       │
└───────────────────────────┬─────────────────────────────┘
                            │ ZMQ :5556 (pose topic)
┌───────────────────────────▼─────────────────────────────┐
│  Layer 2 — Python bridge                                │
│  Reads body_q from :5557; re-infers every 40 steps      │
│  Sends start=True, planner=False (streamed-motion)      │
└───────────────────────────┬─────────────────────────────┘
                            │ ZMQ + DDS
┌───────────────────────────▼─────────────────────────────┐
│  Layer 3 — C++ SONIC WBC + MuJoCo                        │
│  DDS state in → TensorRT decoder → motor torques out    │
└─────────────────────────────────────────────────────────┘
```

**Key point:** GR00T outputs **motion tokens**, not joint torques. SONIC WBC decodes tokens and keeps the robot upright in closed loop.

### One control step (repeats forever)

```mermaid
sequenceDiagram
  participant Sim as MuJoCo sim
  participant WBC as C++ SONIC WBC
  participant Bridge as GR00T bridge

  loop Each sim step
    Sim->>WBC: DDS rt/lowstate
    WBC->>Sim: DDS rt/lowcmd
    WBC->>Bridge: ZMQ g1_debug (body_q)
    alt every 40 steps
      Bridge->>Bridge: VLA inference
      Bridge->>WBC: ZMQ pose (64-dim token)
    else
      Bridge->>WBC: ZMQ pose (token from buffer)
    end
  end
```

| Timing | Value |
|--------|-------|
| Sim physics | **200 Hz** |
| C++ control loop | **50 Hz** |
| GR00T re-inference | every **40** sim steps (~0.2 s) |
| Default prompt hold | **15 s** (`--interval 15`) |

### Observation → Policy (INPUT)

Embodiment tag: **`UNITREE_G1_SONIC`**.

| Modality | Key | Meaning |
|----------|-----|---------|
| Video | `video.ego_view` | **Zeros in live demo** (see VLA vs LA below) |
| State | `state.left_leg`, `state.right_leg`, `state.waist`, `state.left_arm`, `state.right_arm`, `state.left_hand`, `state.right_hand`, `state.projected_gravity` | 29 joints from C++ `body_q` |
| Language | `language.annotation.human.task_description` | One of **8 exact memorized phrases** |

### Policy → WBC (OUTPUT)

| Modality | Key | Shape | Meaning |
|----------|-----|-------|---------|
| Motion | `motion_token` | `(40, 64)` | Latent chunk; bridge sends one 64-d vector per step |

WBC TensorRT decoder turns tokens + proprio into **29-DoF joint targets** and balance torques.

**Critical:** Bridge sends `planner=False`. With `planner=True`, C++ ignores GR00T tokens.

### VLA vs LA (live demo)

| | |
|-|-|
| Model architecture | VLA (vision + language + proprio → tokens) |
| **Live demo today** | **LA** — language + proprio; camera is all zeros |
| Full VLA | Pipe real `ego_view` RGB (224×224) into the bridge |

### Prompts (8 memorized LAFAN clips)

Use **exact phrases** only — generic text like `"dance"` will not work.

| Key | Prompt | Live stability |
|-----|--------|----------------|
| `run3` | run in a circle | ★★★ Best |
| `run2` | sprint back and forth then backpedal | ★★★ |
| `run1` | jog forward then run backward | ★★☆ |
| `dance1` | moonwalk | ★★☆ |
| `dance2` | spin, step back, and clap | ★★☆ |
| `fight3` | fierce swings | ★★☆ |
| `fight2` | block and push-kick | ★★☆ |
| `fight1` | combat strikes and combo kicks | ★☆☆ Falls fast |

**Stable (default):** `run1` → `run3` → repeat  
**Circle (`--circle`):** `run1` → `run2` → `run3` → `dance1` → `fight1` → `fight2` → `fight3` → repeat

MuJoCo viewer shows the current prompt **top-left** via `/tmp/gr00t_current_prompt.txt`.

### Why two venvs + external WBC repo?

| Piece | Where | Why |
|-------|-------|-----|
| Demo scripts | `examples/g1-sonic-lafan/` | Entry points in this repo |
| GR00T venv | `Isaac-GR00T/.venv` | N1.7 VLA on GPU |
| Sim venv | `~/GR00T-WholeBodyControl/.venv_teleop` | MuJoCo + unitree DDS |
| C++ binary | `~/GR00T-WholeBodyControl/gear_sonic_deploy/.../g1_deploy_onnx_ref` | Real-time SONIC WBC |

### ZMQ ports

| Port | Direction | Topic | Purpose |
|------|-----------|-------|---------|
| **5556** | Bridge → C++ | `command` | `{start, stop, planner}` — use `planner=0` |
| **5556** | Bridge → C++ | `pose` | 64-d `token_state` + frame index |
| **5557** | C++ → Bridge | `g1_debug` | msgpack incl. `body_q` |

---

## Verify it's working

| Check | Expected |
|-------|----------|
| Sim | `✓ Sim PID=...` |
| DDS | `Waiting for DDS rt/lowstate ✓` |
| C++ | `Waiting for C++ Init Done ✓` — process stays alive |
| Control | `Streamed motion: control started` in cpp log |
| Tokens | `Protocol v4: Received 64D token` in cpp log |
| Bridge | `[N] GR00T inference... Token: range=[...]` |
| Motion | Joints animate in MuJoCo (`DISPLAY=:1`) |

```bash
pgrep -af "run_sim_loop|g1_deploy_onnx|gr00t_sonic_live"
ss -tlnp | grep -E "5556|5557"
grep -a "Init Done\|Streamed motion\|Safety\|Lost LowState" /tmp/pipeline_cpp.log | tail -5
```

Good: `Init Done`, `Streamed motion: control started`  
Bad: `Lost LowState`, `Safety check failed`, `Program exiting normally`

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Robot falls immediately | C++ dead — `pgrep -af g1_deploy_onnx`. Re-run `run_demo.sh` (waits **Init Done**, retries on LowState) |
| `Lost LowState` / `Safety check failed` | Check `/tmp/pipeline_sim.log`; restart demo |
| Startup exits early | Wait ~2 min; don't Ctrl+C until bridge PID appears |
| No MuJoCo window | `export DISPLAY=:1` |
| Missing model | Verify checkpoint (~5.9 GB) + Cosmos weights |
| Pelvis locked | Use `--no-enable-elastic-band` (default in `run_demo.sh`) |
| Fight prompts fall | Use default stable mode or `--prompt run3` |
| First C++ run slow | TensorRT engine build can take 1–2 min |

Restart:

```bash
pkill -f "run_sim_loop|g1_deploy_onnx|gr00t_sonic_live"; sleep 2
bash examples/g1-sonic-lafan/run_demo.sh
```

**Known limits:** 8 prompts only; live sim ≠ offline HuggingFace videos; WBC lives outside this repo; weights not in git.

---

## Files

| File | Role |
|------|------|
| `run_demo.sh` | Launcher (sim + C++ + bridge) |
| `gr00t_sonic_live_bridge.py` | VLA → motion tokens over ZMQ |
| `gr00t_sonic_prompt_log.py` | Stability logging + overlay |
| `README.md` | Quick start |

External: `~/GR00T-WholeBodyControl/` (WBC binary), `GR00T-N1.7-G1-SONIC-LAFAN/` (weights), `~/cyclonedds.xml`.

---

*Last updated: 2026-06-23*

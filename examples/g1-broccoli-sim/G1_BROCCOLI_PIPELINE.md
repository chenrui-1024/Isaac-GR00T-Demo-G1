# G1 Inspire Broccoli-Tray — Guide

Vision-language-action **manipulation** in MuJoCo: GR00T N1.7 reads ego camera + language, outputs 26-d Inspire hand actions for pick-and-place.

**Model:** [PID0930/gr00t-n17-g1-inspire-broccoli-tray-20k](https://huggingface.co/PID0930/gr00t-n17-g1-inspire-broccoli-tray-20k) · **Commands:** [README.md](README.md)

---

## Downloads

| Item | Size | Notes |
|------|------|-------|
| GR00T N1.7 checkpoint | **~6.5 GB** | `gr00t-n17-g1-inspire-broccoli-tray-20k/` |
| Cosmos-Reason2-2B | **~4 GB** | VLM backbone required by N1.7 |
| RoboCasa tabletop assets | **~6 GB** | Kitchen meshes, objaverse objects |
| Training dataset (optional) | ~43 MB | Open-loop / workflow test only |

**Total disk: ~15–20 GB.**

| Requirement | Path / version |
|-------------|----------------|
| OS / GPU | Ubuntu 24.04, NVIDIA CUDA GPU |
| GR00T Python | `Isaac-GR00T/.venv` (3.10, N1.7) |
| Sim Python | `gr00t/eval/sim/robocasa-gr1-tabletop-tasks/robocasa_uv/.venv` |
| Embodiment tag | `NEW_EMBODIMENT` |
| Display | `DISPLAY=:1` (MuJoCo viewer) |

---

## Commands

| Goal | Command |
|------|---------|
| **One-time setup** | `bash examples/g1-broccoli-sim/run_baseline.sh --setup` |
| Download checkpoint | `bash examples/g1-broccoli-sim/run_baseline.sh --download` |
| **Headless smoke test** (3 ep) | `bash examples/g1-broccoli-sim/run_baseline.sh` |
| Full workflow benchmark | `bash examples/g1-broccoli-sim/run_workflow_test.sh` |
| Live 3D + ego view | `bash examples/g1-broccoli-sim/run_mujoco_viewer.sh` |
| Alignment check only | `robocasa_uv/.venv/bin/python examples/g1-broccoli-sim/verify_broccoli_alignment.py --skip-server` |

Logs: `demos/broccoli_sim/logs/` · Videos: `demos/broccoli_sim/videos/`

**Startup ~1–2 min** (Cosmos + checkpoint load on first server start).

---

## How it works

### Big picture: two processes

Unlike SONIC (three-process whole-body dance), broccoli manipulation uses a **policy server + sim** loop:

```mermaid
flowchart LR
  subgraph Server["GR00T server (N1.7 venv, GPU)"]
    VLA["GR00T N1.7 VLA\nego_view + language → 26-d actions"]
  end
  subgraph Sim["RoboCasa MuJoCo (robocasa_uv)"]
    ENV["G1ArmsOnlyInspireHands\nPnPBroccoliToTray"]
  end
  Sim -->|"obs: state + ego_view + task"| Server
  Server -->|"action: 16-step horizon"| Sim
```

| Process | What it runs | Role |
|---------|--------------|------|
| **GR00T server** | `run_gr00t_server.py --embodiment-tag NEW_EMBODIMENT` | VLA inference on GPU |
| **MuJoCo sim** | `gr00t_broccoli_sim_rollout.py` | RoboCasa env, observation adapter, video recording |

`run_baseline.sh` starts the server inside the rollout script (or workflow test starts it once and reuses it).

### Observation adapter

The checkpoint was trained on **real G1 + Inspire DFX56** teleop data. RoboCasa uses slightly different key names. `BroccoliNewEmbodimentAdapter` remaps:

| RoboCasa key | Checkpoint key |
|--------------|----------------|
| `video.ego_view_pad_res256_freq20` | `video.ego_view` |
| `state.left_arm`, etc. | same (7+7+6+6 = 26-d) |
| (override) | `annotation.human.task_description` = broccoli prompt |

**Task language** is always:

> Pick up the broccoli plush with the right hand and place it on the red tray.

Even though the MuJoCo scene uses a tray→plate proxy layout (RoboCasa does not ship the exact broccoli plush mesh), the VLA prompt matches training.

### Action horizon

- Policy outputs **16 steps** per inference call (`n_action_steps=16`)
- Default episode: **720 sim steps** = **45 policy calls**
- Viewer mode can extend to 2880 sim steps (~180 policy calls) for longer observation

---

## Sim vs real robot

| | Real hardware | MuJoCo sim |
|---|---------------|------------|
| Body | Unitree G1 | Unitree G1 (29-DoF MJCF) |
| Hands | Inspire DFX56 | InspireLeftHand / InspireRightHand |
| Camera | RealSense ego | Fixed head-mounted sim camera |
| Scene | Broccoli plush + red tray | Tray→plate proxy objects |
| Success rate | Trained on real demos | Often 0% in sim (expected) |

Low sim success is **not a pipeline failure** — the sim scene is a proxy. The goal of Phase 1 is validating the full VLA closed loop before deploying to real hardware.

---

## Setup details

### 1. RoboCasa patches

Upstream RoboCasa does not include `G1ArmsOnlyInspireHands` or `PnPBroccoliToTray`. Apply bundled patches:

```bash
bash examples/g1-broccoli-sim/apply_robocasa_patches.sh
```

Re-run after `setup_RoboCasaGR1TabletopTasks.sh` (which resets the submodule pin).

### 2. Unitree G1 meshes

Without real G1 STL meshes, sim falls back to a Fourier GR-1 visual proxy (still Inspire hands). Install meshes:

```bash
python examples/g1-broccoli-sim/setup_unitree_g1_meshes.py
```

### 3. Cosmos offline mode

If Cosmos is cached locally:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
```

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `Policy server not reachable` | Wait longer; check `/tmp/broccoli_server.log` or `demos/broccoli_sim/logs/server.log` |
| `Unitree G1 meshes not installed` | Run `setup_unitree_g1_meshes.py`; or accept Fourier GR-1 proxy |
| `PnPBroccoliToTray` import error | Run `apply_robocasa_patches.sh` |
| CUDA OOM on server start | Close other GPU jobs; N1.7 + Cosmos needs ~12 GB VRAM |
| MuJoCo black window | Set `DISPLAY=:1`; for 3D viewer use `MUJOCO_GL=glfw` (see `run_mujoco_viewer.sh`) |
| 0% success in sim | Expected — proxy scene; check videos in `demos/broccoli_sim/videos/` |

---

## Not compatible with SONIC pipeline

This checkpoint uses **NEW_EMBODIMENT** manipulation (26-d hand actions + ego_view). It does **not** work with the SONIC whole-body motion-token pipeline (`examples/g1-sonic-lafan/`). Use separate branches/demos for each task.

---

## Next: real robot (Phase 2)

1. Deploy `run_gr00t_server.py` on robot compute
2. Stream RealSense ego_view + joint states in checkpoint layout
3. Send 26-d actions to Inspire hand + arm controllers
4. Use the same task prompt and embodiment tag

Sim validates the policy stack; real deployment adds hardware drivers and safety limits.

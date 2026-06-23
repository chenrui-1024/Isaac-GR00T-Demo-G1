# G1 Apple Pick-and-Place — Guide

CloudWalk **Apple-to-Plate** sim: G1 humanoid picks an apple, walks to a plate, places it down — in MuJoCo, driven by GR00T N1.6 VLA.

**Commands:** [README.md](README.md)

---

## Downloads

| Item | Size | Command |
|------|------|---------|
| GR00T N1.6 VLA (Apple) | **9.2 GB** | `--download` |
| WBC Balance + Walk ONNX | 4 MB | `--setup` |
| G1 meshes + sim objects | ~0.5 GB | `--setup` |

**Total disk: ~15–25 GB.** Not needed: Cosmos, N1.7, base N1.6-3B, training dataset. **~50% success** over 10 episodes is normal.

---

## Commands

| Goal | Command |
|------|---------|
| Setup | `bash examples/g1-apple-sim/run_baseline.sh --setup` |
| Download VLA | `bash examples/g1-apple-sim/run_baseline.sh --download` |
| Headless test | `bash examples/g1-apple-sim/run_baseline.sh` |
| Benchmark (10 ep) | `bash examples/g1-apple-sim/run_workflow_test.sh` |
| Benchmark + 3D view | `bash examples/g1-apple-sim/run_workflow_test.sh --live` |
| Live loop | `bash examples/g1-apple-sim/run_mujoco_viewer.sh` |

Logs: `demos/g1_apple_baseline/logs/`

---

## How it works

This is the core of the demo. Read this section carefully.

### Big picture: two processes, one loop

The pipeline is **not a single Python script**. Two programs run in parallel and talk over the network (ZMQ port **5556**):

```mermaid
flowchart LR
  subgraph Server["Policy server (N1.6 venv, GPU)"]
    VLA["GR00T N1.6 VLA\nCloudWalk checkpoint"]
  end
  subgraph Sim["Sim client (WBC venv)"]
    MUJ["MuJoCo + RoboCasa scene"]
    WBC["GEAR whole-body control\nBalance + Walk ONNX"]
    WRAP["MultiStepWrapper\n20 sim steps / policy step"]
  end
  Sim <-->|"obs dict ↔ action dict"| Server
  WRAP --> MUJ
  MUJ --> WBC
  WBC --> MUJ
```

| Process | What it runs | Role |
|---------|--------------|------|
| **Policy server** | `run_gr00t_server.py` in N1.6 worktree | Loads the 9 GB VLA on GPU; answers "what should the robot do next?" |
| **Sim client** | `rollout_policy.py` or `gr00t_apple_sim_viewer.py` | Runs MuJoCo physics, cameras, WBC; sends observations, applies actions |

This mirrors real-robot deploy: **brain on GPU box**, **body on control PC**.

### Three layers inside the sim

```
┌─────────────────────────────────────────────────────────┐
│  Layer 1 — VLA policy (GR00T N1.6, GPU)                 │
│  Input:  camera + joints + task text                    │
│  Output: 20-step action chunk (arms, hands, nav, height)│
└───────────────────────────┬─────────────────────────────┘
                            │ ZMQ
┌───────────────────────────▼─────────────────────────────┐
│  Layer 2 — Whole-body controller (WBC, CPU/GPU)         │
│  Input:  upper-body targets + navigate_command          │
│  Output: full G1 joint torques (legs + arms + waist)    │
│  Uses:   Balance.onnx + Walk.onnx                       │
└───────────────────────────┬─────────────────────────────┘
                            │
┌───────────────────────────▼─────────────────────────────┐
│  Layer 3 — MuJoCo physics (RoboCasa env)                │
│  Simulates G1 body, apple, plate, contact, cameras      │
└─────────────────────────────────────────────────────────┘
```

**Key point:** The VLA does **not** output leg torques. It commands arms, hands, waist, and high-level walk/height. **WBC** executes locomotion and balance underneath.

### One policy step (repeats until episode ends)

```mermaid
sequenceDiagram
  participant Sim as MuJoCo + WBC
  participant Client as PolicyClient
  participant Server as GR00T server :5556

  loop Each policy step
    Sim->>Client: observation dict
    Client->>Server: ZMQ get_action
    Server->>Server: VLA forward pass
    Server->>Client: action dict (20 steps)
    loop 20 inner sim steps
      Client->>Sim: apply action chunk
      Sim->>Sim: WBC + physics step
    end
  end
```

| Timing | Value |
|--------|-------|
| Sim steps per policy call | **20** (`n_action_steps=20`) |
| Max sim steps per episode | **1440** |
| Policy calls per episode (max) | ~72 |

### Observation → Policy (INPUT contract)

The server expects **flat string keys** with batch shape `B=1`. Wrong key names cause cryptic errors.

| Modality | Key | Meaning |
|----------|-----|---------|
| Video | `video.ego_view` | Head-mounted RGB — what the VLA sees |
| State | `state.left_leg`, `state.right_leg`, `state.waist`, `state.left_arm`, `state.right_arm`, `state.left_hand`, `state.right_hand` | Joint groups |
| Language | `annotation.human.task_description` | Fixed task text (see below) |

Server embodiment tag: **`UNITREE_G1`**.

Task instruction (always the same):

```text
pick up the apple, walk left and place the apple on the plate.
```

### Policy → Sim (OUTPUT contract)

| Modality | Key | Shape | Meaning |
|----------|-----|-------|---------|
| Arms / hands | `action.left_arm`, `action.right_arm`, `action.left_hand`, `action.right_hand` | `(1, 20, D)` | 20-step joint targets |
| Torso | `action.waist` | `(1, 20, D)` | Waist motion |
| Locomotion | `action.navigate_command` | `(1, 20, D)` | Walk direction |
| Height | `action.base_height_command` | `(1, 20, D)` | Pelvis height |

WBC converts these into full-body motion including leg torques.

### Success and episode end

| | |
|-|-|
| **Success** | Apple **contacts** plate (sim contact sensor, not human eye) |
| **Failure** | No contact when time runs out — logs show `success=False` |
| **Early stop** | Success triggers `terminate_on_success=True` |
| **Benchmark** | 10 episodes → report success rate (~**50%** typical) |

### Why N1.6 worktree + two Python venvs?

| Piece | Where | Why |
|-------|-------|-----|
| Demo scripts | `examples/g1-apple-sim/` | Entry points in this repo |
| N1.6 worktree | `../Isaac-GR00T-n1d6` | Apple checkpoint is **N1.6 only** — N1.7 cannot load these weights |
| Policy venv | `Isaac-GR00T-n1d6/.venv` | Runs VLA server |
| Sim venv | `.../GR00T-WholeBodyControl_uv/.venv` | Runs MuJoCo + WBC + robocasa |

`run_baseline.sh --setup` creates all of this. The viewer script removes N1.7 from `sys.path` so the wrong `gr00t` package is never imported.

### Sim scene

| Object | Notes |
|--------|-------|
| Apple table | Center; apple spawns randomly each episode |
| Plate table | ~1.2 m left; robot walks there |
| Live view | MuJoCo 3D window + small ego camera preview |

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| Setup / download missing | `--setup` / `--download` |
| `success=False` but looked good | Normal — success = contact sensor |
| No MuJoCo window | Use `--live` or `run_mujoco_viewer.sh` |
| Key / shape errors | Use provided scripts (N1.6 path enforced) |
| Broken G1 mesh | Re-run `--setup` |

---

## Files

| File | Role |
|------|------|
| `run_baseline.sh` | Setup, download, headless rollout |
| `run_workflow_test.sh` | 5-step benchmark |
| `run_mujoco_viewer.sh` | Continuous live demo |
| `gr00t_apple_sim_viewer.py` | Live loop + cameras |
| `setup_unitree_g1_meshes.py` | G1 STL download |

N1.6 worktree: `run_gr00t_server.py` (server), `rollout_policy.py` (headless eval).

---

*Last updated: 2026-06-23*

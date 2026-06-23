# G1 Apple Pick-and-Place — Teaching Guide (VLA + MuJoCo Sim)

**Audience:** Engineers with robotics background (kinematics, sensors, control loops) but new to GR00T VLA deployment.

**What this doc covers:** The **CloudWalk Apple-to-Plate** closed-loop sim pipeline — how complex it is, what each step does, and what goes in/out at every boundary.

**Related:** Broccoli (N1.7, real-robot target) is documented in `BROCCOLI_PIPELINE.md`. This doc focuses on **Apple N1.6** as the validated whole-body sim benchmark.

---

## 1. One-sentence summary

A **vision-language-action (VLA) neural policy** runs on GPU as a **network server**; a **MuJoCo whole-body sim** sends camera + joint state + task text over **ZMQ**, receives **20-step action chunks**, and a **lower-level walking/balance controller** turns those into full G1 joint torques — repeating until the apple touches the plate or time runs out.

---

## 2. How complex is this? (Honest scale)

| Layer | Difficulty | Why |
|-------|------------|-----|
| Concept (sense → plan → act) | **Low** | Same as any robot stack: obs in, actions out |
| Single-process pick-and-place | **Medium** | One Python process, one env — like ROS + MoveIt |
| **This pipeline** | **High** | Multiple repos, two GR00T versions, two venvs, WBC layer, key naming contracts, server/client |
| Real G1 deploy | **Very high** | Adds RealSense, latency, safety, calibration |

**Rough setup cost (first time):** 1–2 hours download + WBC venv build; **~9 GB** checkpoint; **two Python environments** (policy server vs sim).

**Runtime complexity:** Once running, the *loop itself* is simple (see §5). Most pain is **integration** (wrong `gr00t` package imported, wrong observation keys, headless vs GUI MuJoCo).

**Expected task performance:** ~**50% success** on 10-episode benchmark (CloudWalk N1.6 checkpoint in this sim). A single run often fails — that is normal, not a broken pipeline.

---

## 3. Big-picture architecture

```mermaid
flowchart TB
  subgraph Human["Operator"]
    CMD["bash examples/g1-apple-sim/run_*.sh"]
  end

  subgraph GPU["GPU machine"]
    subgraph PolicyServer["Policy server (N1.6 venv)"]
      VLA["GR00T N1.6 VLA\nCloudWalk checkpoint\n~9 GB"]
      ZMQ_IN["ZMQ REQ/REP :5556"]
    end

    subgraph SimStack["Sim client (WBC venv)"]
      MUJ["MuJoCo + RoboCasa\nLMPnPAppleToPlateDC"]
      WBC["GEAR Whole-Body Control\nbalance + walk ONNX"]
      WRAP["MultiStepWrapper\n20 sim steps / policy step"]
      CLIENT["PolicyClient"]
    end
  end

  subgraph Display["Optional display"]
    WIN3D["MuJoCo 3D window\nfree orbit camera"]
    EGO["Ego preview window\nrobot head camera"]
  end

  CMD --> PolicyServer
  CMD --> SimStack
  CLIENT <-->|"obs dict → action dict"| ZMQ_IN
  VLA --> ZMQ_IN
  WRAP --> MUJ
  MUJ --> WBC
  CLIENT --> WRAP
  MUJ --> WIN3D
  WRAP --> EGO
```

**Key idea:** Policy and sim are **separate processes**. That mirrors real-robot deploy (policy on a GPU box, control on the robot PC).

---

## 4. Software stack (what talks to what)

| Component | Path / version | Role |
|-----------|----------------|------|
| Main repo | `Isaac-GR00T` (N1.7 tree) | Scripts, checkpoint storage, viewer entrypoints |
| N1.6 worktree | `Isaac-GR00T-n1d6` (tag `n1.6-release`) | **Only** N1.6 can load the Apple weights |
| Policy venv | `Isaac-GR00T-n1d6/.venv` | Runs `run_gr00t_server.py` |
| WBC sim venv | `.../GR00T-WholeBodyControl_uv/.venv` | MuJoCo, robocasa, `gr00t_wbc` |
| Checkpoint | `checkpoints/GR00T-N1.6-G1-PnPAppleToPlate-CW/` | [CloudWalk HF model](https://huggingface.co/cloudwalk-research/GR00T-N1.6-G1-PnPAppleToPlate) |
| WBC assets | `external_dependencies/GR00T-WholeBodyControl` | G1 sim, walking ONNX, robocasa envs |

---

## 5. Closed-loop control (one policy step)

This is the core loop your audience should understand — everything else is setup around it.

```mermaid
sequenceDiagram
  participant Sim as MuJoCo sim
  participant WBC as Whole-body controller
  participant Wrap as MultiStepWrapper
  participant Client as PolicyClient
  participant Server as GR00T server :5556

  loop Every policy step (~20 sim steps)
    Wrap->>Client: observation dict (batched)
    Client->>Server: ZMQ get_action
    Server->>Server: VLA forward pass
    Server->>Client: action dict (20-step horizon)
    Client->>Wrap: actions
    loop 20 inner steps
      Wrap->>WBC: upper-body + nav commands
      WBC->>Sim: joint targets / torques
      Sim->>Sim: physics + cameras
      Sim->>Wrap: raw obs
    end
  end
```

### 5.1 Observation → Policy (INPUT)

Flat keys (Gr00t sim format). Batch dimension `B=1`, time horizon `T=1` for video/state.

| Modality | Key(s) | Shape (typical) | Dtype | Meaning |
|----------|--------|-----------------|-------|---------|
| **Video** | `video.ego_view` | `(1, 1, H, W, 3)` | uint8 | Head-mounted RGB (what VLA sees) |
| **State** | `state.left_leg`, `state.right_leg`, `state.waist`, `state.left_arm`, `state.right_arm`, `state.left_hand`, `state.right_hand` | `(1, 1, D_i)` | float32 | Joint groups |
| **Language** | `annotation.human.task_description` | string | — | *"pick up the apple, walk left and place the apple on the plate."* |

Embodiment tag on server: **`UNITREE_G1`**.

### 5.2 Policy → Sim (OUTPUT)

| Modality | Key(s) | Shape (typical) | Meaning |
|----------|--------|-----------------|---------|
| **Action** | `action.left_arm`, `action.right_arm`, `action.left_hand`, `action.right_hand`, `action.waist`, `action.base_height_command`, `action.navigate_command` | `(1, 20, D_i)` | **20-step chunk** per policy call |
| **Horizon** | 20 policy steps × 20 sim steps = up to **400 sim steps** before repeat; max episode **1440 sim steps** |

The **WBC layer** converts upper-body targets + `navigate_command` into full-body motion (legs walk, pelvis height, balance ONNX).

### 5.3 Success criterion (OUTPUT metric)

| Metric | Definition |
|--------|------------|
| **Success** | Apple body **in contact with plate** (`IsInContact`) |
| **Reward** | 1.0 if success else 0.0 |
| **Benchmark** | 10 episodes → report success rate (~50% typical) |

Visual “almost placed” ≠ success. Logs use env physics contact, not human judgment.

---

## 6. Workflow steps (setup → eval)

Full automated test: `bash examples/g1-apple-sim/run_workflow_test.sh`

```mermaid
flowchart LR
  S0["Step 0\nPreflight"]
  S1["Step 1\nWBC venv"]
  S2["Step 2\nEnv sanity"]
  S3["Step 3\nPolicy server"]
  S4["Step 4\nRollout"]
  S5["Step 5\nVideos"]

  S0 --> S1 --> S2 --> S3 --> S4 --> S5
```

| Step | What it does | Input | Output | Pass criteria |
|------|--------------|-------|--------|---------------|
| **0 Preflight** | Check worktree, checkpoint, CUDA | — | Log lines | N1.6 tree exists, ~9 GB model, GPU OK |
| **1 WBC venv** | Import torch, gr00t, gr00t_wbc | WBC venv | `ok` | All imports succeed |
| **2 Env sanity** | `gym.make(LMPnPAppleToPlateDC...)` + reset | EGL headless | obs with 24 keys | Env loads without crash |
| **3 Policy server** | Load VLA on GPU, bind :5556 | Checkpoint path | ZMQ listening | "checkpoint shards 100%" in log |
| **4 Rollout** | 10-episode closed loop | obs ↔ actions | success list, rate | `success rate: 0.x` in log |
| **5 Videos** | Headless only | rollout recorder | MP4 under `/tmp/sim_eval_videos_*` | Directory exists |

### Step 4 detail (where the robot “lives”)

**Headless (benchmark):**

```bash
bash examples/g1-apple-sim/run_workflow_test.sh
```

- Uses `rollout_policy.py` inside N1.6 worktree
- `MUJOCO_GL=egl` — **no window**
- Saves ego-view videos to `/tmp/`

**Live (same benchmark, visible MuJoCo):**

```bash
bash examples/g1-apple-sim/run_workflow_test.sh --live
```

- Uses `examples/g1-apple-sim/gr00t_apple_sim_viewer.py`
- `MUJOCO_GL=glfw` — **3D window + ego preview**
- Same 10 episodes, then exits

**Continuous demo (watch robot loop forever):**

```bash
bash examples/g1-apple-sim/run_mujoco_viewer.sh
```

- Auto-restarts each episode until **Enter** in terminal
- Starts its own policy server on :5556

---

## 7. Sim scene (what the robot sees)

| Object | Placement | Notes |
|--------|-----------|-------|
| **Table A (apple)** | ~(0.5, 0, 0) ± 2 cm | Fixed layout |
| **Table B (plate)** | ~(0.5, 1.2, 0) ± 2 cm | Robot walks ~1.2 m “left” |
| **Apple** | Random on table A | Respawns each episode |
| **Plate** | On table B | Success = apple contacts plate |
| **Arena** | Lab floor, **no wall** (viewer tweak) | Was a grey wall in default lab XML |

Task instruction (fixed):

```text
pick up the apple, walk left and place the apple on the plate.
```

---

## 8. Apple vs Broccoli (same lab, different pipelines)

Use this table when teaching “which stack are we on?”

| | **Apple (this doc)** | **Broccoli (`BROCCOLI_PIPELINE.md`)** |
|--|----------------------|----------------------------------------|
| **Purpose** | Sim benchmark / teach WBC+VLA | **Real G1 deploy target** |
| **GR00T version** | N1.6 | N1.7 |
| **Checkpoint** | CloudWalk Apple N1.6 | `gr00t-n17-g1-inspire-broccoli-tray-20k` |
| **Robot in sim** | Full G1 + legs + walk | G1 arms + Inspire hands (tabletop) |
| **Action** | Arms + hands + waist + **nav + height** | 26-dim Inspire arms+hands |
| **Sim success** | ~**50%** | ~**0%** (sim ≠ real scene) |
| **Server port** | **5556** | **5555** |
| **Live viewer** | `examples/g1-apple-sim/run_mujoco_viewer.sh` | `run_broccoli_mujoco_viewer.sh` |

---

## 9. Common confusions (teach these explicitly)

| Symptom | Explanation |
|---------|-------------|
| **Log says `success=False` but robot looked good** | Success = contact sensor, not human eye; ~50% fail rate normal |
| **MuJoCo opens then robot freezes** | Episode ended; old `--wait-for-exit` showed last frame. Use **continuous mode** (default viewer now) |
| **“New window” appears, robot won’t move** | Ego preview (matplotlib) ≠ main sim; or policy loop stopped |
| **Headless workflow — no MuJoCo** | By design (`MUJOCO_GL=egl`). Use `--live` or viewer script |
| **`Video key ego_view must be numpy array Got dict`** | Wrong N1.7 `gr00t` imported; viewer forces N1.6 path |
| **Episode ends quickly** | Success triggers `terminate_on_success`; or 1440 sim step cap |

---

## 10. Command cheat sheet (for demos)

```bash
# One-time setup (~20 min first time)
bash examples/g1-apple-sim/run_baseline.sh --setup
bash examples/g1-apple-sim/run_baseline.sh --download

# Full 10-ep benchmark (headless, ~5 min, saves videos)
bash examples/g1-apple-sim/run_workflow_test.sh

# Same benchmark WITH MuJoCo windows
bash examples/g1-apple-sim/run_workflow_test.sh --live

# Continuous live demo (loops until Enter)
bash examples/g1-apple-sim/run_mujoco_viewer.sh

# Short live smoke (3 episodes)
N_EPISODES=3 bash examples/g1-apple-sim/run_workflow_test.sh --live
```

**Logs:** `demos/g1_apple_baseline/logs/`  
**Videos (headless):** `/tmp/sim_eval_videos_gr00tlocomanip_g1_sim_LMPnPAppleToPlateDC_G1_gear_wbc_*`

---

## 11. Teaching narrative (5-minute verbal walkthrough)

1. **“This is not one program.”** Policy server and sim are two processes — like separating perception/planning from control on a real robot.

2. **“The VLA is a mapping.”** `(image, joints, text) → future joint commands` for 20 steps at a time — not joint-by-joint PID.

3. **“Whole-body control sits under the VLA.”** The VLA does not output leg torques directly; GEAR WBC + ONNX walk policies execute locomotion while arms follow VLA targets.

4. **“Keys matter more than code.”** `video.ego_view`, `state.left_arm`, flat string keys — mismatch breaks the server with cryptic errors.

5. **“Sim validates the plumbing, not the product.”** Apple ~50% here is a known benchmark. Broccoli sim ~0% is expected; real broccoli target is hardware Phase 2.

6. **“Show live with continuous viewer; measure with workflow test.”** Demo ≠ benchmark.

---

## 12. File map (where to look in the repo)

| File | Purpose |
|------|---------|
| `examples/g1-apple-sim/run_workflow_test.sh` | 5-step automated benchmark |
| `examples/g1-apple-sim/run_mujoco_viewer.sh` | Continuous live MuJoCo + ego view |
| `examples/g1-apple-sim/run_baseline.sh` | Setup, download, headless rollout |
| `examples/g1-apple-sim/gr00t_apple_sim_viewer.py` | Live loop, camera tweaks, continuous mode |
| `Isaac-GR00T-n1d6/gr00t/eval/rollout_policy.py` | Headless parallel eval |
| `Isaac-GR00T-n1d6/gr00t/eval/run_gr00t_server.py` | Policy server entry |
| `BROCCOLI_PIPELINE.md` | Real-robot broccoli path (N1.7) |

---

*Last updated: 2026-06-22 — matches continuous viewer, `--live` workflow, wall removed, success detection with `final_info`.*

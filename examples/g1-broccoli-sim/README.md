# G1 Inspire Broccoli-Tray Sim Demo

Closed-loop MuJoCo sim for the **gr00t-n17-g1-inspire-broccoli-tray-20k** checkpoint (pick broccoli plush → place on red tray). Full VLA: ego camera + language prompt + 26-d Inspire hand actions — closest path to real-robot deployment.

**Model:** [PID0930/gr00t-n17-g1-inspire-broccoli-tray-20k](https://huggingface.co/PID0930/gr00t-n17-g1-inspire-broccoli-tray-20k)

## Downloads

| Item | Size | How |
|------|------|-----|
| GR00T N1.7 checkpoint | **~6.5 GB** | `run_baseline.sh --download` |
| Cosmos-Reason2-2B | **~4 GB** | Required by N1.7 (HF cache) |
| RoboCasa kitchen assets | **~6 GB** | `run_baseline.sh --setup` |
| Training dataset (optional) | ~43 MB | For workflow test / open-loop only |

**~15–20 GB** disk total. Requires GR00T N1.7 `.venv` + RoboCasa sim venv.

## Quick start

```bash
# One-time: RoboCasa venv, G1 meshes, robocasa patches
bash examples/g1-broccoli-sim/run_baseline.sh --setup

# Download checkpoint
bash examples/g1-broccoli-sim/run_baseline.sh --download

# Headless smoke test (3 episodes)
bash examples/g1-broccoli-sim/run_baseline.sh

# Full automated benchmark (needs training dataset)
bash examples/g1-broccoli-sim/run_workflow_test.sh

# Live MuJoCo 3D + ego camera view
bash examples/g1-broccoli-sim/run_mujoco_viewer.sh
```

## Files

| Script | Purpose |
|--------|---------|
| `run_baseline.sh` | Setup, download model, headless rollout |
| `run_workflow_test.sh` | End-to-end PASS/FAIL benchmark |
| `run_mujoco_viewer.sh` | Live 3D + ego preview |
| `gr00t_broccoli_sim_rollout.py` | Closed-loop rollout loop |
| `verify_broccoli_alignment.py` | Checkpoint ↔ sim modality alignment |
| `setup_unitree_g1_meshes.py` | Download G1 STL meshes for sim |
| `apply_robocasa_patches.sh` | G1 + InspireHands + broccoli task patches |

See [G1_BROCCOLI_PIPELINE.md](G1_BROCCOLI_PIPELINE.md) for architecture and troubleshooting.

## Environment variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `BROCCOLI_MODEL_PATH` | `$REPO/gr00t-n17-g1-inspire-broccoli-tray-20k` | Checkpoint path |
| `BROCCOLI_DATASET_PATH` | `$REPO/datasets/g1-inspire-pick-cube-lerobot` | Training data for workflow test |
| `GR00T_SERVER_PORT` | `5555` | Policy server port |
| `DISPLAY` | `:1` | MuJoCo viewer display |

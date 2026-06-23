# G1 Apple Pick-and-Place Sim Demo

Closed-loop MuJoCo sim for the CloudWalk **GR00T-N1.6-G1-PnPAppleToPlate** checkpoint (pick apple → place on plate).

**Model:** [cloudwalk-research/GR00T-N1.6-G1-PnPAppleToPlate](https://huggingface.co/cloudwalk-research/GR00T-N1.6-G1-PnPAppleToPlate)

## Downloads

| Item | Size | How |
|------|------|-----|
| GR00T N1.6 VLA | **9.2 GB** | `run_baseline.sh --download` |
| WBC + meshes + objects | ~0.5 GB | `run_baseline.sh --setup` |

**~15–25 GB** disk total. No Cosmos or N1.7 needed.

## Quick start

```bash
# One-time setup (N1.6 worktree + WBC sim venv + G1 meshes)
bash examples/g1-apple-sim/run_baseline.sh --setup

# Download ~9.2 GB VLA checkpoint
bash examples/g1-apple-sim/run_baseline.sh --download

# Headless smoke test (3 episodes)
bash examples/g1-apple-sim/run_baseline.sh

# Full automated benchmark (10 episodes)
bash examples/g1-apple-sim/run_workflow_test.sh

# Live MuJoCo 3D + robot camera view
bash examples/g1-apple-sim/run_mujoco_viewer.sh
```

## Files

| Script | Purpose |
|--------|---------|
| `run_baseline.sh` | Setup, download model, headless rollout |
| `run_workflow_test.sh` | End-to-end PASS/FAIL benchmark |
| `run_mujoco_viewer.sh` | Continuous live 3D viewer |
| `gr00t_apple_sim_viewer.py` | Live rollout loop (called by viewer script) |
| `setup_unitree_g1_meshes.py` | Download G1 STL meshes for sim rendering |

See [G1_APPLE_PIPELINE_TEACHING.md](G1_APPLE_PIPELINE_TEACHING.md) for architecture and troubleshooting.

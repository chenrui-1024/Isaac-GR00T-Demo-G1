# G1 SONIC-LAFAN Motion Demo

**GR00T N1.7 → GEAR-SONIC → G1 MuJoCo** using
[GR00T-N1.7-G1-SONIC-LAFAN](https://huggingface.co/wsagi/GR00T-N1.7-G1-SONIC-LAFAN).

**Not the apple demo** — see [g1-apple-sim](../g1-apple-sim/).

## Downloads

| Item | Size |
|------|------|
| `GR00T-N1.7-G1-SONIC-LAFAN` | ~5.9 GB |
| `Cosmos-Reason2-2B` | ~4 GB |
| GEAR-SONIC (WBC repo) | build locally |

## Quick start

```bash
bash examples/g1-sonic-lafan/run_demo.sh              # stable run prompts (default)
bash examples/g1-sonic-lafan/run_demo.sh --circle     # all prompts (includes unstable fight)
bash examples/g1-sonic-lafan/run_demo.sh --prompt run3
bash examples/g1-sonic-lafan/run_demo.sh --flow3
```

**Prerequisites:** `~/GR00T-WholeBodyControl`, TensorRT, `cyclonedds.xml`, N1.7 `.venv`

See [G1_SONIC_PIPELINE.md](G1_SONIC_PIPELINE.md) for architecture and troubleshooting.

## Files

| File | Role |
|------|------|
| `run_demo.sh` | Sim + SONIC C++ + GR00T bridge |
| `gr00t_sonic_live_bridge.py` | VLA → motion tokens |
| `gr00t_sonic_prompt_log.py` | Prompt logging / stats |
| `G1_SONIC_PIPELINE.md` | Full pipeline guide |

## Prompts

`run1`–`run3`, `fight1`–`fight3`, `dance1`–`dance2` — see pipeline doc.

**Note:** PoC model — 8 memorized LAFAN motions only.

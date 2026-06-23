#!/usr/bin/env python3
"""Verify broccoli closed-loop sim matches checkpoint task, modalities, and embodiment."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DEMO_DIR = Path(__file__).resolve().parent
REPO = DEMO_DIR.parents[1]
if str(DEMO_DIR) not in sys.path:
    sys.path.insert(0, str(DEMO_DIR))
MODEL = Path(
    os.environ.get(
        "BROCCOLI_MODEL_PATH",
        os.environ.get("BROCCOLI_MODEL", str(REPO / "gr00t-n17-g1-inspire-broccoli-tray-20k")),
    )
)
DATASET = Path(
    os.environ.get(
        "BROCCOLI_DATASET_PATH",
        str(REPO / "datasets/g1-inspire-pick-cube-lerobot"),
    )
)
TASKS_JSONL = DATASET / "meta/tasks.jsonl"

# From gr00t_broccoli_sim_rollout.py — must stay in sync
BROCCOLI_TASK = (
    "Pick up the broccoli plush with the right hand and place it on the red tray."
)
EXPECTED_STATE_DIMS = {"left_arm": 7, "right_arm": 7, "left_hand": 6, "right_hand": 6}
EXPECTED_VIDEO_KEY = "video.ego_view"
EXPECTED_TASK_KEY = "annotation.human.task_description"
EXPECTED_ACTION_HORIZON = 16
EXPECTED_EMBODIMENT = "NEW_EMBODIMENT"


@dataclass
class Report:
    ok: list[str] = field(default_factory=list)
    warn: list[str] = field(default_factory=list)
    fail: list[str] = field(default_factory=list)

    def pass_(self, msg: str) -> None:
        self.ok.append(msg)

    def warn_(self, msg: str) -> None:
        self.warn.append(msg)

    def fail_(self, msg: str) -> None:
        self.fail.append(msg)

    def exit_code(self) -> int:
        return 1 if self.fail else 0


def load_training_task() -> str:
    for line in TASKS_JSONL.read_text().splitlines():
        if line.strip():
            return json.loads(line)["task"]
    raise RuntimeError(f"no tasks in {TASKS_JSONL}")


def load_new_embodiment_modality_keys() -> dict[str, list[str]]:
    cfg = json.loads((MODEL / "processor_config.json").read_text())
    ne = cfg["processor_kwargs"]["modality_configs"]["new_embodiment"]
    return {k: ne[k]["modality_keys"] for k in ("video", "state", "action", "language")}


def check_task_and_config(r: Report) -> None:
    train_task = load_training_task()
    if train_task == BROCCOLI_TASK:
        r.pass_(f"Task prompt matches training data: {BROCCOLI_TASK!r}")
    else:
        r.fail_(f"Task mismatch: sim={BROCCOLI_TASK!r} train={train_task!r}")

    keys = load_new_embodiment_modality_keys()
    if keys["video"] == ["ego_view"]:
        r.pass_("Video modality: ego_view")
    else:
        r.fail_(f"Unexpected video keys: {keys['video']}")

    if keys["state"] == ["left_arm", "right_arm", "left_hand", "right_hand"]:
        r.pass_("State modality order: left_arm, right_arm, left_hand, right_hand")
    else:
        r.fail_(f"Unexpected state keys: {keys['state']}")

    if keys["language"] == ["annotation.human.task_description"]:
        r.pass_("Language key: annotation.human.task_description")
    else:
        r.fail_(f"Unexpected language keys: {keys['language']}")

    proc = json.loads((MODEL / "processor_config.json").read_text())
    ne_action = proc["processor_kwargs"]["modality_configs"]["new_embodiment"]["action"]
    ah = len(ne_action["delta_indices"])
    if ah == EXPECTED_ACTION_HORIZON:
        r.pass_(f"Action horizon: {EXPECTED_ACTION_HORIZON}")
    else:
        r.fail_(f"Action horizon mismatch: config={ah} expected={EXPECTED_ACTION_HORIZON}")

    info = json.loads((DATASET / "meta/info.json").read_text())
    if info.get("robot_type") == "unitree_g1_inspire_dfx56":
        r.pass_("Training robot_type: unitree_g1_inspire_dfx56")
    else:
        r.warn_(f"Training robot_type: {info.get('robot_type')}")

    if info["features"]["observation.state"]["shape"] == [26]:
        r.pass_("Training state dim: 26 (7+7+6+6)")
    else:
        r.fail_(f"Training state shape: {info['features']['observation.state']['shape']}")


def check_sim_obs_action(r: Report) -> None:
    import robocasa  # noqa: F401
    import robocasa.utils.gym_utils.gymnasium_groot  # noqa: F401

    from gr00t_broccoli_sim_rollout import (
        DEFAULT_ENV,
        BroccoliNewEmbodimentAdapter,
        add_batch_dim,
        make_broccoli_env,
        resolve_env_name,
        _find_robosuite_env,
    )

    env_name = resolve_env_name(DEFAULT_ENV)
    env = BroccoliNewEmbodimentAdapter(make_broccoli_env(env_name, 16, 160, mujoco_3d_viewer=False))
    obs, _ = env.reset(seed=0)

    if obs.get(EXPECTED_TASK_KEY) == BROCCOLI_TASK:
        r.pass_("Sim feeds checkpoint task text to policy (not RoboCasa tray→plate lang)")
    else:
        r.fail_(f"Task in obs: {obs.get(EXPECTED_TASK_KEY)!r}")

    if EXPECTED_VIDEO_KEY in obs:
        img = np.asarray(obs[EXPECTED_VIDEO_KEY])
        if img.ndim >= 3 and img.shape[-1] == 3:
            r.pass_(f"Sim ego_view present shape={img.shape}")
        else:
            r.fail_(f"Bad ego_view shape: {img.shape}")
    else:
        r.fail_(f"Missing {EXPECTED_VIDEO_KEY}; keys={sorted(obs)}")

    for key, dim in EXPECTED_STATE_DIMS.items():
        sk = f"state.{key}"
        if sk not in obs:
            r.fail_(f"Missing {sk}")
            continue
        v = np.asarray(obs[sk])
        if v.shape[-1] == dim:
            r.pass_(f"{sk} dim={dim}")
        else:
            r.fail_(f"{sk} dim={v.shape[-1]} expected={dim}")

    rs = _find_robosuite_env(env)
    model_name = type(rs.robots[0].robot_model).__name__
    gripper = type(rs.robots[0].gripper["right"]).__name__
    if "G1" in model_name and "Inspire" in gripper:
        r.pass_(f"Robot: {model_name} + {gripper}")
    elif "Inspire" in gripper:
        r.warn_(f"Robot mesh is {model_name} (Fourier proxy), hands={gripper}")
    else:
        r.fail_(f"Unexpected robot: {model_name} gripper={gripper}")

    # Native RoboCasa language is tray→plate; we intentionally override for broccoli checkpoint.
    base = env.unwrapped
    while hasattr(base, "env"):
        base = base.env
    native_lang = ""
    try:
        native_lang = base.env.get_ep_meta().get("lang", "")
    except Exception:
        pass
    if native_lang and "broccoli" not in native_lang.lower():
        r.warn_(
            f"Sim scene language is proxy PnP ({native_lang!r}), not broccoli — "
            "objects are tray→plate; task text override is correct for the VLA prompt."
        )
    else:
        r.pass_(f"Sim scene language: {native_lang!r}")

    # Policy wrapper contract (batched obs)
    batched = add_batch_dim(obs)
    for key, dim in EXPECTED_STATE_DIMS.items():
        bk = f"state.{key}"
        b = batched[bk]
        if b.ndim == 3 and b.shape == (1, 1, dim):
            r.pass_(f"Policy batch shape {bk}: {b.shape}")
        else:
            r.fail_(f"Policy batch shape {bk}: {b.shape} expected (1,1,{dim})")

    vid = np.asarray(batched[EXPECTED_VIDEO_KEY])
    if vid.ndim == 5 and vid.shape[0] == 1 and vid.shape[-1] == 3:
        r.pass_(f"Policy batch video shape: {vid.shape}")
    else:
        r.fail_(f"Policy batch video shape: {vid.shape}")

    task_b = batched[EXPECTED_TASK_KEY]
    if isinstance(task_b, tuple) and task_b[0] == BROCCOLI_TASK:
        r.pass_("Policy batch task annotation OK")
    else:
        r.fail_(f"Policy batch task: {task_b!r}")

    env.close()


def check_policy_server(r: Report, host: str, port: int) -> None:
    import socket

    try:
        with socket.create_connection((host, port), timeout=2):
            pass
    except OSError:
        r.warn_(f"Policy server not on {host}:{port} — skip live policy check")
        return

    from gr00t.policy.server_client import PolicyClient
    from gr00t_broccoli_sim_rollout import (
        DEFAULT_ENV,
        BroccoliNewEmbodimentAdapter,
        add_batch_dim,
        make_broccoli_env,
        remove_batch_dim,
        resolve_env_name,
    )

    env = BroccoliNewEmbodimentAdapter(
        make_broccoli_env(resolve_env_name(DEFAULT_ENV), 16, 160, mujoco_3d_viewer=False)
    )
    obs, _ = env.reset(seed=0)
    client = PolicyClient(host=host, port=port)
    client.reset()
    actions, _ = client.get_action(add_batch_dim(obs))
    act = remove_batch_dim(actions)
    total = sum(np.asarray(v).shape[-1] for k, v in act.items() if k.startswith("action."))
    if total == 26:
        r.pass_(f"Policy returned 26-dim actions (7+7+6+6)")
    else:
        r.fail_(f"Policy action total dim={total}, keys={list(act)}")
    env.close()


def main() -> int:
    import argparse

    p = argparse.ArgumentParser(description="Verify broccoli sim ↔ checkpoint alignment")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--skip-server", action="store_true")
    args = p.parse_args()

    r = Report()
    print("=== Broccoli alignment verification ===\n")
    check_task_and_config(r)
    print()
    check_sim_obs_action(r)
    if not args.skip_server:
        print()
        check_policy_server(r, args.host, args.port)

    print("\n--- PASS ---")
    for line in r.ok:
        print(f"  ✓ {line}")
    if r.warn:
        print("\n--- WARN (expected limitations) ---")
        for line in r.warn:
            print(f"  ! {line}")
    if r.fail:
        print("\n--- FAIL ---")
        for line in r.fail:
            print(f"  ✗ {line}")

    out = REPO / "demos/broccoli_alignment_summary.txt"
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = ["PASS:"] + r.ok + ["WARN:"] + r.warn + ["FAIL:"] + r.fail
    out.write_text("\n".join(lines) + "\n")
    print(f"\nReport: {out}")
    print(f"Result: {len(r.ok)} pass, {len(r.warn)} warn, {len(r.fail)} fail")
    return r.exit_code()


if __name__ == "__main__":
    sys.exit(main())

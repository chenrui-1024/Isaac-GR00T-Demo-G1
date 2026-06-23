#!/usr/bin/env python3
"""Closed-loop MuJoCo rollout for the G1 Inspire broccoli-tray checkpoint.

Maps RoboCasa GR1 + InspireHands observations to NEW_EMBODIMENT keys expected by
PID0930/gr00t-n17-g1-inspire-broccoli-tray-20k, then runs policy server + sim loop.

Scene note: RoboCasa does not ship the exact broccoli plush + red tray layout from
real-robot training. We use the closest tabletop PnP task (tray -> plate) with the
broccoli task language to exercise the full closed-loop pipeline.
"""

from __future__ import annotations

import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import copy

import gymnasium as gym
import numpy as np
import tyro
from gymnasium import spaces

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MODEL = Path(
    os.environ.get(
        "BROCCOLI_MODEL_PATH",
        os.environ.get("BROCCOLI_MODEL", str(REPO_ROOT / "gr00t-n17-g1-inspire-broccoli-tray-20k")),
    )
)
DEFAULT_VIDEO_DIR = str(REPO_ROOT / "demos/broccoli_sim/videos")
DEFAULT_PLAYABLE_VIDEO = REPO_ROOT / "demos/broccoli_sim/vision_playable.mp4"
DEFAULT_ENV = (
    "robocasa_g1_arms_only_inspire_hands/"
    "PnPBroccoliToTray_G1ArmsOnlyInspireHands_Env"
)
# Legacy RoboCasa tray→plate + random novel objects (not broccoli):
LEGACY_TRAY_TO_PLATE_ENV = (
    "robocasa_g1_arms_only_inspire_hands/"
    "PosttrainPnPNovelFromTrayToPlateSplitA_G1ArmsOnlyInspireHands_Env"
)
# Legacy Fourier GR-1 proxy (not Unitree G1 mesh):
FOURIER_GR1_ARMS_ONLY_ENV = (
    "robocasa_gr1_arms_only_inspire_hands/"
    "PosttrainPnPNovelFromTrayToPlateSplitA_GR1ArmsOnlyInspireHands_Env"
)
BROCCOLI_TASK = (
    "Pick up the broccoli plush with the right hand and place it on the red tray."
)


def resolve_env_name(env_name: str) -> str:
    """Use Unitree G1 env when meshes are installed; else fall back to Fourier GR-1."""
    if "g1_arms_only_inspire" not in env_name:
        return env_name
    try:
        from robocasa.models.robots.manipulators.g1_robot import _unitree_g1_assets_root

        _unitree_g1_assets_root()
        return env_name
    except FileNotFoundError as exc:
        print("")
        print("WARNING: Unitree G1 meshes not installed — using Fourier GR-1 sim proxy.")
        print(str(exc))
        print("")
        return FOURIER_GR1_ARMS_ONLY_ENV


class BroccoliNewEmbodimentAdapter(gym.Wrapper):
    """Remap RoboCasa GR1 obs keys to NEW_EMBODIMENT broccoli checkpoint keys."""

    def __init__(self, env: gym.Env, task: str = BROCCOLI_TASK):
        super().__init__(env)
        self.task = task
        obs_space = copy.deepcopy(env.observation_space)
        if isinstance(obs_space, spaces.Dict):
            if "video.ego_view_pad_res256_freq20" in obs_space.spaces:
                box = obs_space.spaces.pop("video.ego_view_pad_res256_freq20")
                obs_space.spaces["video.ego_view"] = box
            obs_space.spaces.pop("video.ego_view_bg_crop_pad_res256_freq20", None)
            obs_space.spaces.pop("annotation.human.coarse_action", None)
            obs_space.spaces.pop("annotation.human.action.task_description", None)
            obs_space.spaces["annotation.human.task_description"] = spaces.Text(
                max_length=256,
                charset="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ,.\n\t[]{}()!?'_:",
            )
        self.observation_space = obs_space

    def _adapt_obs(self, obs: dict) -> dict:
        out = dict(obs)
        if "video.ego_view_pad_res256_freq20" in out:
            img = out.pop("video.ego_view_pad_res256_freq20")
            out["video.ego_view"] = img
        out.pop("video.ego_view_bg_crop_pad_res256_freq20", None)
        out["annotation.human.task_description"] = self.task
        out.pop("annotation.human.coarse_action", None)
        out.pop("annotation.human.action.task_description", None)
        return out

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._adapt_obs(obs), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._adapt_obs(obs), reward, terminated, truncated, info


def add_batch_dim(obs: dict) -> dict:
    batched: dict = {}
    for key, value in obs.items():
        if key.startswith("annotation"):
            batched[key] = (value,) if isinstance(value, str) else value
        else:
            batched[key] = np.asarray(value)[np.newaxis, ...]
    return batched


def remove_batch_dim(action: dict) -> dict:
    return {key: np.asarray(value)[0] for key, value in action.items()}


def _squeeze_video_frame(img: np.ndarray) -> np.ndarray:
    """Drop batch/horizon dims so H.264 recorder gets (H, W, 3) uint8."""
    frame = np.asarray(img)
    while frame.ndim > 3:
        frame = frame[0]
    if frame.ndim == 2:
        frame = np.stack([frame] * 3, axis=-1)
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(frame)


class BroccoliVideoFixWrapper(gym.Wrapper):
    """Squeeze video tensors to (H, W, 3) uint8 before the H.264 recorder."""

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        return self._fix_obs(obs), reward, terminated, truncated, info

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        return self._fix_obs(obs), info

    def _fix_obs(self, obs: dict) -> dict:
        out = dict(obs)
        for key in list(out):
            if key.startswith("video."):
                out[key] = _squeeze_video_frame(out[key])
        return out


def _find_video_wrapper(env: gym.Env):
    seen = set()
    base = env
    while base is not None and id(base) not in seen:
        seen.add(id(base))
        if base.__class__.__name__ == "VideoRecordingWrapper":
            return base
        if hasattr(base, "env"):
            base = base.env
        else:
            break
    return None


def _finalize_episode_video(env: gym.Env, episode_idx: int, success: bool) -> Path | None:
    """Stop encoder and write a playable MP4 under demos/broccoli_sim/."""
    import subprocess

    vw = _find_video_wrapper(env)
    if vw is None or vw.file_path is None:
        return None
    raw_path = Path(vw.file_path)
    if vw.video_recorder.is_ready():
        vw.video_recorder.stop()
    if not raw_path.exists() or raw_path.stat().st_size < 4096:
        return None

    playable_dir = REPO_ROOT / "demos/broccoli_sim"
    playable_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_path = playable_dir / f"broccoli_ep{episode_idx + 1}_{stamp}_s{int(success)}.mp4"
    latest = DEFAULT_PLAYABLE_VIDEO
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(raw_path),
        "-c:v",
        "libx264",
        "-profile:v",
        "baseline",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out_path),
    ]
    try:
        subprocess.run(cmd, check=True, timeout=120)
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", str(out_path), "-c", "copy", str(latest)],
            check=True,
            timeout=60,
        )
        print(f"Saved video: {out_path} ({out_path.stat().st_size // 1024} KB)")
        print(f"Latest copy:  {latest}")
        return out_path
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        print(f"ffmpeg re-encode failed ({exc}); raw at {raw_path}")
        return raw_path


def make_broccoli_env(
    env_name: str,
    n_action_steps: int,
    max_episode_steps: int,
    video_dir: str | None = None,
    mujoco_3d_viewer: bool = False,
) -> gym.Env:
    import robocasa  # noqa: F401
    import robocasa.utils.gym_utils.gymnasium_groot  # noqa: F401
    from gr00t.eval.sim.wrapper.multistep_wrapper import MultiStepWrapper

    env = gym.make(
        env_name,
        enable_render=True,
        show_window=mujoco_3d_viewer,
        free_camera=mujoco_3d_viewer,
    )
    env = BroccoliNewEmbodimentAdapter(env)
    if video_dir is not None:
        env = BroccoliVideoFixWrapper(env)
        from gr00t.eval.sim.wrapper.video_recording_wrapper import (
            VideoRecorder,
            VideoRecordingWrapper,
        )

        # baseline + yuv420p for broad player compatibility (Windows/VLC/browser)
        video_recorder = VideoRecorder.create_h264(
            fps=20,
            codec="h264",
            input_pix_fmt="rgb24",
            output_pix_fmt="yuv420p",
            crf=23,
            profile="baseline",
        )
        env = VideoRecordingWrapper(
            env,
            video_recorder,
            video_dir=Path(video_dir),
            steps_per_render=1,
            # Inner sim steps; save if episode ran ≥5% (wrapper deletes "unfinished" below this).
            max_episode_steps=max(n_action_steps, max_episode_steps // 20),
            record_video_keys=("video.ego_view",),
            overlay_text=False,
        )
    return MultiStepWrapper(
        env,
        video_delta_indices=np.array([0]),
        state_delta_indices=np.array([0]),
        n_action_steps=n_action_steps,
        max_episode_steps=max_episode_steps,
        terminate_on_success=True,
    )


def _print_sim_robot_notice(env: gym.Env) -> None:
    """Print which MuJoCo robot model is loaded."""
    rs = _find_robosuite_env(env)
    if rs is None or not rs.robots:
        return
    robot = rs.robots[0]
    model_name = type(robot.robot_model).__name__
    grippers = robot.gripper
    if isinstance(grippers, dict):
        gripper_name = type(grippers.get("right", grippers.get("left"))).__name__
    else:
        gripper_name = type(grippers).__name__
    print("")
    print("=== Sim robot (visual) ===")
    print(f"  MuJoCo model: {model_name}  |  hands: {gripper_name}")
    if model_name.startswith("G1"):
        print("  Unitree G1 mesh (29-DoF body + Inspire hands) — matches real-robot hardware.")
    elif "GR1" in model_name:
        print(
            "  WARNING: Fourier GR-1 proxy, NOT Unitree G1."
            " Pass --env-name with g1_arms_only_inspire_hands for the real G1 mesh."
        )
    print("")


def _find_robosuite_env(env: gym.Env):
    """Walk wrapper chain to the underlying robosuite MujocoEnv."""
    seen = set()
    base = env
    while base is not None and id(base) not in seen:
        seen.add(id(base))
        if hasattr(base, "sim") and hasattr(base, "has_renderer"):
            return base
        if hasattr(base, "env"):
            base = base.env
        elif hasattr(base, "unwrapped"):
            base = base.unwrapped
        else:
            break
    return None


class EgoViewPreviewWindow:
    """Live OpenCV window showing the fixed VLA ego camera."""

    def __init__(self, title: str = "VLA ego_view (fixed camera) [q=quit]"):
        self.title = title
        self._shown = False

    def show(self, obs: dict, step: int, success: bool) -> bool:
        import cv2

        img = obs.get("video.ego_view")
        if img is None:
            return True
        frame = np.asarray(img)
        while frame.ndim > 3:
            frame = frame[-1] if frame.shape[0] == 1 else frame[0]
        if frame.ndim == 2:
            frame = np.stack([frame] * 3, axis=-1)
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        frame = np.ascontiguousarray(frame)
        if frame.ndim == 3 and frame.shape[-1] == 3:
            frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        cv2.putText(
            frame,
            f"ego cam | step {step} | success={success}",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            "fixed robot camera (what VLA sees)",
            (8, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
        cv2.imshow(self.title, frame)
        key = cv2.waitKey(1) & 0xFF
        self._shown = True
        return key != ord("q")

    def close(self) -> None:
        if not self._shown:
            return
        import cv2

        cv2.destroyWindow(self.title)
        cv2.waitKey(1)


def _update_mujoco_3d_viewer(env: gym.Env) -> None:
    """Refresh robosuite MuJoCo 3D viewer with free orbit camera (mouse drag to rotate)."""
    rs = _find_robosuite_env(env)
    if rs is None:
        return
    if not rs.has_renderer:
        return
    if rs.viewer is None:
        try:
            if hasattr(rs, "initialize_renderer"):
                rs.initialize_renderer()
            elif hasattr(rs, "render"):
                rs.render()
        except Exception as exc:
            print(f"WARNING: MuJoCo viewer init failed: {exc}")
            return
    if rs.viewer is not None:
        # Use free camera (not locked to robot ego cam). Only set pose once at launch.
        if rs.viewer.viewer is None:
            rs.viewer.update()
        if rs.viewer.viewer is not None and not getattr(rs, "_broccoli_free_cam", False):
            cam = rs.viewer.viewer.cam
            cam.type = 0  # mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = [0.15, 0.0, 1.05]
            cam.distance = 2.4
            cam.azimuth = 140
            cam.elevation = -22
            rs._broccoli_free_cam = True
        rs.viewer.update()
    elif hasattr(rs, "render"):
        rs.render()


def wait_for_server(host: str, port: int, timeout_s: float = 240.0) -> None:
    import socket

    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return
        except OSError:
            time.sleep(1.0)
    raise TimeoutError(f"Policy server not reachable at {host}:{port}")


@dataclass
class Config:
    model_path: str = str(DEFAULT_MODEL)
    env_name: str = DEFAULT_ENV
    host: str = "127.0.0.1"
    port: int = 5555
    n_episodes: int = 3
    # Inner MuJoCo control steps before truncation.
    # Policy calls per episode ≈ max_episode_steps // n_action_steps (e.g. 720/16 = 45).
    max_episode_steps: int = 720
    n_action_steps: int = 16
    video_dir: str = DEFAULT_VIDEO_DIR
    record_video: bool = True
    show_window: bool = False
    show_ego_preview: bool = False
    mujoco_3d_viewer: bool = False
    step_delay_s: float = 0.0
    hold_after_episode_s: float = 0.0
    start_server: bool = True
    display: str = os.environ.get("DISPLAY", ":1")


def run_rollout(cfg: Config) -> None:
    from gr00t.policy.server_client import PolicyClient

    os.environ["DISPLAY"] = cfg.display
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    # Native MuJoCo GUI needs GLX/GLFW — never force EGL when 3D viewer is on.
    if cfg.mujoco_3d_viewer:
        os.environ.pop("MUJOCO_GL", None)
        os.environ.pop("PYOPENGL_PLATFORM", None)
        os.environ.setdefault("MUJOCO_GL", "glfw")
    else:
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

    server_proc = None
    if cfg.start_server:
        print(f"Starting GR00T server: {cfg.model_path}")
        server_py = REPO_ROOT / ".venv/bin/python"
        server_proc = subprocess.Popen(
            [
                str(server_py),
                str(REPO_ROOT / "gr00t/eval/run_gr00t_server.py"),
                "--model-path",
                cfg.model_path,
                "--embodiment-tag",
                "NEW_EMBODIMENT",
                "--use-sim-policy-wrapper",
                "--host",
                cfg.host,
                "--port",
                str(cfg.port),
            ],
            cwd=str(REPO_ROOT),
            stdout=open("/tmp/broccoli_server.log", "w"),
            stderr=subprocess.STDOUT,
        )
        try:
            wait_for_server(cfg.host, cfg.port)
        except Exception:
            if server_proc.poll() is not None:
                print(open("/tmp/broccoli_server.log").read())
            raise

    policy = PolicyClient(host=cfg.host, port=cfg.port)
    max_sim_steps = cfg.max_episode_steps
    max_policy_steps = max(1, max_sim_steps // cfg.n_action_steps)
    env_name = resolve_env_name(cfg.env_name)
    env = make_broccoli_env(
        env_name,
        cfg.n_action_steps,
        max_sim_steps,
        video_dir=cfg.video_dir if cfg.record_video else None,
        mujoco_3d_viewer=cfg.mujoco_3d_viewer,
    )

    Path(cfg.video_dir).mkdir(parents=True, exist_ok=True)
    ep_successes = []
    want_ego = cfg.show_ego_preview or (cfg.show_window and not cfg.mujoco_3d_viewer)
    preview = EgoViewPreviewWindow() if want_ego else None
    print(f"Env: {env_name}")
    print(f"Task: {BROCCOLI_TASK}")
    print(
        f"Episode length: up to {max_policy_steps} policy steps "
        f"({max_sim_steps} sim steps, horizon={cfg.n_action_steps})"
    )
    _print_sim_robot_notice(env)
    if want_ego:
        print("Ego preview ON — fixed robot camera (what VLA sees). Press q to quit.")
    if cfg.mujoco_3d_viewer:
        print(
            f"MuJoCo 3D scene view ON — drag mouse to orbit/zoom (DISPLAY={cfg.display}). "
            f"step_delay={cfg.step_delay_s}s"
        )
        _update_mujoco_3d_viewer(env)

    try:
        for ep in range(cfg.n_episodes):
            obs, _ = env.reset(seed=ep)
            if cfg.mujoco_3d_viewer:
                _update_mujoco_3d_viewer(env)
            policy.reset()
            done = False
            steps = 0
            ep_reward = 0.0
            success = False
            quit_early = False

            while not done and steps < max_policy_steps:
                actions, _ = policy.get_action(add_batch_dim(obs))
                act = remove_batch_dim(actions)
                obs, reward, terminated, truncated, info = env.step(act)
                ep_reward += float(reward)
                steps += 1
                done = bool(terminated) or bool(truncated)
                step_success = info.get("success")
                if isinstance(step_success, np.ndarray):
                    step_success = step_success.any()
                elif step_success is not None:
                    step_success = bool(step_success)
                else:
                    step_success = False
                success = success or step_success
                if preview is not None and not preview.show(obs, steps, success):
                    quit_early = True
                    done = True
                if cfg.mujoco_3d_viewer:
                    _update_mujoco_3d_viewer(env)
                    if cfg.step_delay_s > 0:
                        time.sleep(cfg.step_delay_s)
            ep_successes.append(success)
            print(
                f"Episode {ep + 1}/{cfg.n_episodes}: steps={steps}/{max_policy_steps} "
                f"reward={ep_reward:.3f} success={success}"
                + (" (quit early)" if quit_early else "")
            )
            if cfg.hold_after_episode_s > 0 and (cfg.mujoco_3d_viewer or want_ego):
                print(f"Holding viewer open for {cfg.hold_after_episode_s:.0f}s …")
                hold_until = time.time() + cfg.hold_after_episode_s
                while time.time() < hold_until:
                    if cfg.mujoco_3d_viewer:
                        _update_mujoco_3d_viewer(env)
                    if preview is not None and not preview.show(obs, steps, success):
                        quit_early = True
                        break
                    time.sleep(0.05)
            _finalize_episode_video(env, ep, success)
            if quit_early:
                break

        rate = 100.0 * sum(ep_successes) / max(len(ep_successes), 1)
        print(f"Success rate: {sum(ep_successes)}/{len(ep_successes)} ({rate:.1f}%)")
        print(f"Videos: {cfg.video_dir}  playable: {DEFAULT_PLAYABLE_VIDEO}")
    finally:
        if preview is not None:
            preview.close()
        if cfg.record_video and ep_successes:
            _finalize_episode_video(env, len(ep_successes) - 1, ep_successes[-1])
        env.close()
        if server_proc is not None and server_proc.poll() is None:
            server_proc.terminate()
            server_proc.wait(timeout=10)


def main() -> None:
    cfg = tyro.cli(Config)
    run_rollout(cfg)


if __name__ == "__main__":
    main()

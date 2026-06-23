#!/usr/bin/env python3
"""Live MuJoCo + ego-view closed-loop rollout for G1 Apple-to-Plate (N1.6)."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

# Running from the repo root puts the N1.7 tree on sys.path[0] and shadows the N1.6
# gr00t package that the Apple checkpoint and sim wrappers require.
DEMO_DIR = Path(__file__).resolve().parent
REPO_ROOT = DEMO_DIR.parents[1]
N16_ROOT = Path(os.environ.get("G1_APPLE_N16_WORKTREE", REPO_ROOT.parent / "Isaac-GR00T-n1d6"))
if str(REPO_ROOT) in sys.path:
    sys.path.remove(str(REPO_ROOT))
sys.path.insert(0, str(N16_ROOT))

import gymnasium as gym
import numpy as np
import tyro

DEFAULT_MODEL = REPO_ROOT / "checkpoints/GR00T-N1.6-G1-PnPAppleToPlate-CW"
ENV_NAME = "gr00tlocomanip_g1_sim/LMPnPAppleToPlateDC_G1_gear_wbc"


def find_sync_env(env: gym.Env):
    if isinstance(env, gym.vector.VectorEnv):
        return find_sync_env(env.envs[0])
    e: gym.Env | None = env
    while e is not None:
        if e.__class__.__name__.endswith("SyncEnv") or (
            hasattr(e, "render") and hasattr(e, "onscreen")
        ):
            return e
        e = getattr(e, "env", None)
    return None


def _find_robosuite_env(env: gym.Env):
    """Walk wrappers to the robosuite RobotEnv for viewer camera control."""
    base = env
    if isinstance(env, gym.vector.VectorEnv):
        base = env.envs[0]
    seen: set[int] = set()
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
    sync = find_sync_env(env)
    if sync is not None:
        return getattr(sync, "base_env", None)
    return None


def update_mujoco_viewer(env: gym.Env, *, free_camera: bool = True) -> None:
    """Refresh MuJoCo 3D window; optionally use free orbit camera (mouse drag)."""
    rs = _find_robosuite_env(env)
    if rs is None:
        sync = find_sync_env(env)
        if sync is None:
            return
        try:
            sync.render()
        except Exception as exc:
            print(f"WARNING: render failed: {exc}")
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
        if rs.viewer.viewer is None and hasattr(rs.viewer, "update"):
            rs.viewer.update()
        inner = getattr(rs.viewer, "viewer", None)
        if inner is not None and free_camera and not getattr(rs, "_apple_free_cam", False):
            cam = inner.cam
            cam.type = 0  # mujoco.mjtCamera.mjCAMERA_FREE
            cam.lookat[:] = [0.15, 0.0, 1.05]
            cam.distance = 2.4
            cam.azimuth = 140
            cam.elevation = -22
            rs._apple_free_cam = True
        if hasattr(rs.viewer, "update"):
            rs.viewer.update()
    elif hasattr(rs, "render"):
        rs.render()


def _hide_arena_wall(env: gym.Env) -> None:
    """Hide lab arena wall geoms (viewer-only tweak; also removed from gear_lab.xml)."""
    rs = _find_robosuite_env(env)
    if rs is None:
        return
    model = rs.sim.model
    for geom_name in ("wall",):
        try:
            gid = model.geom_name2id(geom_name)
            model.geom_rgba[gid] = np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32)
            model.geom_contype[gid] = 0
            model.geom_conaffinity[gid] = 0
        except Exception:
            pass
    rs.sim.forward()


class AppleSceneViewerWrapper(gym.Wrapper):
    """Viewer tweaks: hide wall, optional deterministic layout."""

    def __init__(
        self,
        env: gym.Env,
        *,
        hide_wall: bool = True,
        deterministic_reset: bool = False,
    ):
        super().__init__(env)
        self.hide_wall = hide_wall
        if deterministic_reset:
            rs = _find_robosuite_env(env)
            if rs is not None:
                rs.deterministic_reset = True

    def reset(self, *, seed=None, options=None):
        obs, info = self.env.reset(seed=seed, options=options)
        if self.hide_wall:
            _hide_arena_wall(self.env)
        return obs, info


def _coerce_success(value) -> bool:
    if isinstance(value, (list, tuple, np.ndarray)):
        return bool(np.any(value))
    if isinstance(value, (bool, np.integer, int, float)):
        return bool(value)
    return bool(value)


def extract_success_from_infos(infos: dict, env_idx: int = 0) -> bool:
    """Match rollout_policy success aggregation (includes final_info on episode end)."""
    success = False
    if "success" in infos:
        try:
            success |= _coerce_success(infos["success"][env_idx])
        except (KeyError, IndexError, TypeError):
            pass
    if "final_info" in infos:
        try:
            final = infos["final_info"][env_idx]
            if isinstance(final, dict) and "success" in final:
                success |= _coerce_success(final["success"])
        except (KeyError, IndexError, TypeError):
            pass
    return success


def hold_viewer(
    env: gym.Env,
    preview: "EgoPreview | None",
    observations: dict,
    steps: int,
    success: bool,
    hold_s: float,
    wait_for_key: bool,
    *,
    free_camera: bool = True,
    wait_for_exit: bool = False,
) -> bool:
    """Keep MuJoCo visible after episode end. Returns True if user requested quit."""
    if not wait_for_exit and hold_s <= 0 and not wait_for_key:
        return False

    label = "SUCCESS" if success else "episode ended"
    if wait_for_exit or wait_for_key:
        print(f"{label} — viewer stays open. Press Enter in this terminal to close …")
        deadline = None
    elif hold_s > 0:
        print(f"{label} — holding MuJoCo view for {hold_s:.0f}s …")
        deadline = time.time() + hold_s
    else:
        return False

    quit_early = False
    while True:
        update_mujoco_viewer(env, free_camera=free_camera)
        if preview is not None and not preview.show(observations, steps, success):
            quit_early = True
            break
        if (wait_for_exit or wait_for_key) and _stdin_ready(timeout_s=0.05):
            break
        if deadline is not None and time.time() >= deadline:
            break
        time.sleep(0.05)
    return quit_early


def _stdin_ready(timeout_s: float) -> bool:
    try:
        import select
        import sys

        return bool(select.select([sys.stdin], [], [], timeout_s)[0])
    except Exception:
        return False


def extract_ego_image(obs: dict) -> np.ndarray | None:
    for key in (
        "video.ego_view",
        "video.ego_view_pad_res256_freq20",
        "ego_view_image",
    ):
        if key not in obs:
            continue
        frame = np.asarray(obs[key])
        if frame.ndim >= 4:
            frame = frame[0]
        while frame.ndim > 3:
            frame = frame[-1] if frame.shape[0] == 1 else frame[0]
        return frame
    return None


class EgoPreview:
    """Small window showing the fixed robot ego camera (what the VLA sees)."""

    def __init__(
        self,
        title: str = "Robot ego_view (VLA camera)",
        width: int = 320,
        height: int = 240,
    ):
        self.title = title
        self.width = width
        self.height = height
        self._shown = False
        self._backend: str | None = None
        self._mpl_fig = None
        self._mpl_ax = None
        self._mpl_img = None

    def _prepare_frame(self, obs: dict, step: int, success: bool) -> np.ndarray | None:
        frame = extract_ego_image(obs)
        if frame is None:
            return None
        if frame.ndim == 2:
            frame = np.stack([frame] * 3, axis=-1)
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        return np.ascontiguousarray(frame)

    def _init_cv2(self) -> bool:
        import cv2

        cv2.namedWindow(self.title, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.title, self.width, self.height)
        self._backend = "cv2"
        return True

    def _init_matplotlib(self) -> bool:
        import matplotlib

        for backend in ("TkAgg", "Qt5Agg", "GTK3Agg"):
            try:
                matplotlib.use(backend, force=True)
                import matplotlib.pyplot as plt

                self._mpl_fig, self._mpl_ax = plt.subplots(
                    figsize=(self.width / 100, self.height / 100), dpi=100
                )
                self._mpl_fig.canvas.manager.set_window_title(self.title)
                self._mpl_ax.set_axis_off()
                self._mpl_ax.set_title("Robot ego_view (VLA camera)", fontsize=8)
                plt.tight_layout(pad=0.2)
                self._backend = "matplotlib"
                return True
            except Exception:
                continue
        return False

    def _ensure_backend(self) -> bool:
        if self._backend is not None:
            return self._backend != "disabled"
        try:
            if self._init_cv2():
                return True
        except Exception:
            pass
        if self._init_matplotlib():
            print(f"Ego preview: using matplotlib window ({self.width}x{self.height})")
            return True
        self._backend = "disabled"
        print(
            "WARNING: ego preview unavailable (no OpenCV GUI or matplotlib backend). "
            "MuJoCo 3D view still works."
        )
        return False

    def show(self, obs: dict, step: int, success: bool) -> bool:
        if not self._ensure_backend():
            return True

        frame = self._prepare_frame(obs, step, success)
        if frame is None:
            return True

        if self._backend == "cv2":
            import cv2

            display = frame
            if display.shape[-1] == 3:
                display = cv2.cvtColor(display, cv2.COLOR_RGB2BGR)
            cv2.putText(
                display,
                f"step {step} | success={success}",
                (6, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                display,
                "VLA camera (fixed)",
                (6, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (200, 200, 200),
                1,
                cv2.LINE_AA,
            )
            try:
                cv2.imshow(self.title, display)
                key = cv2.waitKey(1) & 0xFF
            except cv2.error as exc:
                self._backend = None
                print(f"WARNING: OpenCV ego preview failed, trying matplotlib … ({exc})")
                return self.show(obs, step, success)
            self._shown = True
            return key != ord("q")

        if self._backend == "matplotlib" and self._mpl_ax is not None:
            import matplotlib.pyplot as plt

            if self._mpl_img is None:
                self._mpl_img = self._mpl_ax.imshow(frame)
            else:
                self._mpl_img.set_data(frame)
            self._mpl_ax.set_xlabel(
                f"step {step} | success={success}",
                fontsize=7,
                color="green",
            )
            self._mpl_fig.canvas.draw_idle()
            self._mpl_fig.canvas.flush_events()
            plt.pause(0.001)
            self._shown = True
            return True

        return True

    def close(self) -> None:
        if not self._shown:
            return
        if self._backend == "cv2":
            import cv2

            try:
                cv2.destroyWindow(self.title)
                cv2.waitKey(1)
            except cv2.error:
                pass
        elif self._backend == "matplotlib" and self._mpl_fig is not None:
            import matplotlib.pyplot as plt

            plt.close(self._mpl_fig)
            self._mpl_fig = None
            self._mpl_ax = None
            self._mpl_img = None


def make_eval_env(
    onscreen: bool,
    n_action_steps: int,
    max_episode_steps: int,
    *,
    free_camera: bool,
    deterministic_reset: bool,
    hide_arena_wall: bool,
) -> gym.Env:
    import gr00t_wbc.control.envs.robocasa.sync_env  # noqa: F401
    from gr00t_wbc.control.main.teleop.configs.configs import BaseConfig
    from gr00t_wbc.control.utils.n1_utils import WholeBodyControlWrapper
    from gr00t.eval.sim.wrapper.multistep_wrapper import MultiStepWrapper

    gym_env = gym.make(
        ENV_NAME,
        onscreen=onscreen,
        offscreen=True,
        enable_waist=True,
        randomize_cameras=False,
        # Scene overview for 3D window; free orbit applied in update_mujoco_viewer().
        render_camera="frontview" if free_camera else "robot0_oak_egoview",
        camera_names=["robot0_oak_egoview", "robot0_rs_tppview"],
    )
    wbc_config = BaseConfig(wbc_version="gear_wbc", enable_waist=True).to_dict()
    gym_env = WholeBodyControlWrapper(gym_env, wbc_config)
    gym_env = MultiStepWrapper(
        gym_env,
        video_delta_indices=np.array([0]),
        state_delta_indices=np.array([0]),
        n_action_steps=n_action_steps,
        max_episode_steps=max_episode_steps,
        terminate_on_success=True,
    )
    if hide_arena_wall or deterministic_reset:
        gym_env = AppleSceneViewerWrapper(
            gym_env,
            hide_wall=hide_arena_wall,
            deterministic_reset=deterministic_reset,
        )
    return gym_env


def make_vector_env(
    onscreen: bool,
    n_action_steps: int,
    max_episode_steps: int,
    *,
    free_camera: bool,
    deterministic_reset: bool,
    hide_arena_wall: bool,
) -> gym.Env:
    return gym.vector.SyncVectorEnv(
        [
            partial(
                make_eval_env,
                onscreen=onscreen,
                n_action_steps=n_action_steps,
                max_episode_steps=max_episode_steps,
                free_camera=free_camera,
                deterministic_reset=deterministic_reset,
                hide_arena_wall=hide_arena_wall,
            )
        ]
    )


def wait_for_server(host: str, port: int, timeout_s: float = 180) -> None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            s = socket.socket()
            s.settimeout(2)
            s.connect((host, port))
            s.close()
            return
        except OSError:
            time.sleep(2)
    raise TimeoutError(f"Policy server not ready on {host}:{port}")


def start_server(model: Path, host: str, port: int, log: Path) -> subprocess.Popen:
    main_py = N16_ROOT / ".venv/bin/python"
    log.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(
        [
            str(main_py),
            "gr00t/eval/run_gr00t_server.py",
            "--model-path",
            str(model),
            "--embodiment-tag",
            "UNITREE_G1",
            "--use-sim-policy-wrapper",
            "--host",
            host,
            "--port",
            str(port),
            "--device",
            "cuda:0",
        ],
        cwd=str(N16_ROOT),
        stdout=log.open("w"),
        stderr=subprocess.STDOUT,
    )
    wait_for_server(host, port)
    return proc


@dataclass
class ViewerConfig:
    model_path: str = str(DEFAULT_MODEL)
    host: str = "127.0.0.1"
    port: int = 5556
    n_episodes: int = 1
    seed: int | None = None
    n_action_steps: int = 20
    max_episode_steps: int = 1440
    step_delay_s: float = 0.02
    hold_after_episode_s: float = 0.0
    hold_after_success_s: float = 0.0
    continuous: bool = True
    pause_between_episodes_s: float = 1.0
    wait_for_exit: bool = False
    wait_for_key_on_success: bool = False
    deterministic_reset: bool = True
    hide_arena_wall: bool = True
    show_ego_preview: bool = True
    ego_preview_width: int = 320
    ego_preview_height: int = 240
    free_camera: bool = True
    mujoco_onscreen: bool = True
    start_server: bool = True
    display: str = ":1"


def main(cfg: ViewerConfig) -> None:
    import gr00t

    print(f"Using gr00t from {gr00t.__file__}")
    assert str(N16_ROOT) in gr00t.__file__, f"Expected N1.6 gr00t under {N16_ROOT}"

    os.environ["DISPLAY"] = cfg.display
    if cfg.mujoco_onscreen:
        os.environ["MUJOCO_GL"] = "glfw"
        os.environ.pop("PYOPENGL_PLATFORM", None)
    else:
        os.environ["MUJOCO_GL"] = "egl"
        os.environ["PYOPENGL_PLATFORM"] = "egl"

    from gr00t.policy.server_client import PolicyClient

    log_dir = REPO_ROOT / "demos/g1_apple_baseline/logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    server_proc = None
    if cfg.start_server:
        print(f"Starting N1.6 policy server on {cfg.host}:{cfg.port} ...")
        server_proc = start_server(
            Path(cfg.model_path), cfg.host, cfg.port, log_dir / "viewer_server.log"
        )

    policy = PolicyClient(host=cfg.host, port=cfg.port)
    env = make_vector_env(
        cfg.mujoco_onscreen,
        cfg.n_action_steps,
        cfg.max_episode_steps,
        free_camera=cfg.free_camera,
        deterministic_reset=cfg.deterministic_reset,
        hide_arena_wall=cfg.hide_arena_wall,
    )
    preview = (
        EgoPreview(width=cfg.ego_preview_width, height=cfg.ego_preview_height)
        if cfg.show_ego_preview
        else None
    )
    max_policy_steps = max(1, cfg.max_episode_steps // cfg.n_action_steps)

    print(f"Env: {ENV_NAME}")
    print(f"MuJoCo 3D ON={cfg.mujoco_onscreen}  free orbit cam={cfg.free_camera}")
    print(f"Ego preview ON={cfg.show_ego_preview}  size={cfg.ego_preview_width}x{cfg.ego_preview_height}")
    if cfg.mujoco_onscreen and cfg.free_camera:
        print("MuJoCo 3D: LEFT drag=orbit  RIGHT drag=pan  scroll=zoom")
    if cfg.show_ego_preview:
        print("Ego preview: small window = fixed robot camera (what VLA sees). Press q to quit.")
    if cfg.deterministic_reset:
        print("Scene: fixed table layout (deterministic_reset=True, ±2cm table jitter only).")
    if cfg.hide_arena_wall:
        print("Scene: lab wall hidden.")
    if cfg.continuous:
        print(
            "Continuous mode: new episode starts automatically after each run. "
            "Press Enter in this terminal (or q in ego preview) to quit."
        )
    elif cfg.wait_for_exit:
        print("After episode: viewer stays open (frozen) until you press Enter in this terminal.")
    print("Note: CloudWalk Apple checkpoint succeeds ~50% of episodes (see workflow log).")

    successes: list[bool] = []
    ep = 0
    try:
        while True:
            if not cfg.continuous and ep >= cfg.n_episodes:
                break

            reset_seed = None if cfg.seed is None else cfg.seed + ep
            observations, _ = env.reset(seed=reset_seed)
            policy.reset()
            update_mujoco_viewer(env, free_camera=cfg.free_camera)
            done = False
            steps = 0
            success = False
            quit_early = False
            last_infos: dict | None = None
            last_reward = 0.0

            while not done and steps < max_policy_steps:
                actions, _ = policy.get_action(observations)
                observations, reward, terminations, truncations, infos = env.step(actions)
                last_infos = infos
                last_reward = float(reward[0]) if hasattr(reward, "__getitem__") else float(reward)
                steps += 1
                done = bool(terminations[0]) or bool(truncations[0])
                success |= extract_success_from_infos(infos, env_idx=0)
                if preview is not None and not preview.show(observations, steps, success):
                    quit_early = True
                    done = True
                update_mujoco_viewer(env, free_camera=cfg.free_camera)
                if cfg.step_delay_s > 0:
                    time.sleep(cfg.step_delay_s)

            if last_infos is not None:
                success |= extract_success_from_infos(last_infos, env_idx=0)
            if last_reward > 0:
                success = True

            successes.append(success)
            ep += 1
            seed_label = "random" if reset_seed is None else str(reset_seed)
            print(
                f"Episode {ep} (seed={seed_label}): steps={steps} "
                f"success={success} final_reward={last_reward:.3f}"
            )

            if quit_early:
                break

            if cfg.continuous:
                if _stdin_ready(timeout_s=0.0):
                    print("Enter pressed — stopping after this episode.")
                    break
                if cfg.pause_between_episodes_s > 0:
                    print(f"Next episode in {cfg.pause_between_episodes_s:.0f}s …")
                    pause_until = time.time() + cfg.pause_between_episodes_s
                    while time.time() < pause_until:
                        update_mujoco_viewer(env, free_camera=cfg.free_camera)
                        if preview is not None and not preview.show(observations, steps, success):
                            quit_early = True
                            break
                        if _stdin_ready(timeout_s=0.05):
                            quit_early = True
                            print("Enter pressed — stopping.")
                            break
                        time.sleep(0.05)
                    if quit_early:
                        break
                continue

            hold_s = cfg.hold_after_success_s if success else cfg.hold_after_episode_s
            wait_for_key = cfg.wait_for_key_on_success and success
            if cfg.wait_for_exit or hold_s > 0 or wait_for_key:
                if quit_early := hold_viewer(
                    env,
                    preview,
                    observations,
                    steps,
                    success,
                    hold_s,
                    wait_for_key,
                    free_camera=cfg.free_camera,
                    wait_for_exit=cfg.wait_for_exit,
                ):
                    break
            elif cfg.mujoco_onscreen or cfg.show_ego_preview:
                for _ in range(5):
                    update_mujoco_viewer(env, free_camera=cfg.free_camera)
                    if preview is not None:
                        preview.show(observations, steps, success)
                    time.sleep(0.05)
            break

        if successes:
            rate = 100.0 * sum(successes) / len(successes)
            print(f"Success rate: {sum(successes)}/{len(successes)} ({rate:.1f}%)")
    finally:
        if preview is not None:
            preview.close()
        env.close()
        if server_proc is not None:
            server_proc.terminate()
            server_proc.wait(timeout=10)


if __name__ == "__main__":
    main(tyro.cli(ViewerConfig))

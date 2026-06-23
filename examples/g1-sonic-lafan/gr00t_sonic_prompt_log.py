"""Shared per-prompt stability logging for GR00T → SONIC live bridge."""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PROMPT_KEY_BY_TEXT = {
    "combat strikes and combo kicks": "fight1",
    "block and push-kick": "fight2",
    "fierce swings": "fight3",
    "jog forward then run backward": "run1",
    "sprint back and forth then backpedal": "run2",
    "run in a circle": "run3",
    "moonwalk": "dance1",
    "spin, step back, and clap": "dance2",
}

PROMPT_DISPLAY_FILE = "/tmp/gr00t_current_prompt.txt"


def write_prompt_display(
    prompt_text: str,
    prompt_key: str | None = None,
    score: float | None = None,
    index: int | None = None,
    total: int | None = None,
) -> None:
    """Write current prompt for MuJoCo viewer overlay (read by base_sim.py)."""
    key = prompt_key or PROMPT_KEY_BY_TEXT.get(prompt_text, "custom")
    if index is not None and total is not None:
        header = f"[{index}/{total}] {key}"
    else:
        header = f"[{key}]"
    line1 = f"{header}  {prompt_text}"
    if score is not None:
        line2 = f"stability score: {score:.1f}"
    else:
        line2 = "GR00T → SONIC live"
    Path(PROMPT_DISPLAY_FILE).write_text(f"{line1}\n{line2}\n", encoding="utf-8")


FALL_Z_THRESHOLD = 0.40
TILT_FALL_DEG = 55.0


def quat_tilt_deg(quat_wxyz: list[float] | np.ndarray) -> float:
    """Tilt angle (degrees) of base z-axis away from world upright."""
    w, x, y, z = quat_wxyz
    # Rotate world +Z by quaternion; use resulting z component.
    z_world = 1 - 2 * (x * x + y * y)
    z_world = max(-1.0, min(1.0, z_world))
    return math.degrees(math.acos(z_world))


@dataclass
class PromptSessionStats:
    prompt_key: str
    prompt_text: str
    started_at: float = field(default_factory=time.time)
    steps: int = 0
    infer_count: int = 0
    token_ranges: list[list[float]] = field(default_factory=list)
    body_q_std: list[float] = field(default_factory=list)
    body_q_delta: list[float] = field(default_factory=list)
    base_tilt_deg: list[float] = field(default_factory=list)
    torso_tilt_deg: list[float] = field(default_factory=list)
    odo_z: list[float] = field(default_factory=list)
    odo_xy: list[list[float]] = field(default_factory=list)
    fall_detected: bool = False
    fall_step: int | None = None
    _last_body_q: np.ndarray | None = field(default=None, repr=False)

    def update(self, data: dict[str, Any], odo_pos: list[float] | None = None) -> None:
        body_q = np.asarray(data["body_q"], dtype=np.float64)
        self.body_q_std.append(float(body_q.std()))
        if self._last_body_q is not None:
            self.body_q_delta.append(float(np.linalg.norm(body_q - self._last_body_q)))
        self._last_body_q = body_q.copy()

        if "base_quat" in data and len(data["base_quat"]) == 4:
            self.base_tilt_deg.append(quat_tilt_deg(data["base_quat"]))
        if "body_torso_quat" in data and len(data["body_torso_quat"]) == 4:
            self.torso_tilt_deg.append(quat_tilt_deg(data["body_torso_quat"]))

        if odo_pos is not None and len(odo_pos) >= 3:
            self.odo_z.append(float(odo_pos[2]))
            self.odo_xy.append([float(odo_pos[0]), float(odo_pos[1])])

        self.steps += 1
        self._check_fall()

    def note_inference(self, token_min: float, token_max: float) -> None:
        self.infer_count += 1
        self.token_ranges.append([token_min, token_max])

    def _check_fall(self) -> None:
        if self.fall_detected:
            return
        if self.odo_z and min(self.odo_z) < FALL_Z_THRESHOLD:
            self.fall_detected = True
            self.fall_step = self.steps
            return
        if self.base_tilt_deg and max(self.base_tilt_deg) > TILT_FALL_DEG:
            self.fall_detected = True
            self.fall_step = self.steps

    def stability_score(self) -> float:
        """Higher = more stable. 0–100 heuristic for ranking prompts."""
        score = 100.0
        if self.fall_detected:
            score -= 50.0
            if self.fall_step is not None and self.steps > 0:
                score -= 30.0 * (1.0 - self.fall_step / max(self.steps, 1))
        if self.base_tilt_deg:
            score -= min(25.0, max(self.base_tilt_deg) * 0.35)
        if self.body_q_std:
            score -= min(15.0, np.mean(self.body_q_std) * 8.0)
        if self.odo_z:
            z_drop = 0.75 - min(self.odo_z)
            if z_drop > 0:
                score -= min(20.0, z_drop * 40.0)
        return max(0.0, round(score, 1))

    def summary(self) -> dict[str, Any]:
        xy_drift = 0.0
        if len(self.odo_xy) >= 2:
            a, b = np.array(self.odo_xy[0]), np.array(self.odo_xy[-1])
            xy_drift = float(np.linalg.norm(b - a))

        return {
            "prompt_key": self.prompt_key,
            "prompt": self.prompt_text,
            "duration_s": round(time.time() - self.started_at, 1),
            "steps": self.steps,
            "infer_count": self.infer_count,
            "stability_score": self.stability_score(),
            "fall_detected": self.fall_detected,
            "fall_step": self.fall_step,
            "base_tilt_max_deg": round(max(self.base_tilt_deg), 1) if self.base_tilt_deg else None,
            "torso_tilt_max_deg": round(max(self.torso_tilt_deg), 1) if self.torso_tilt_deg else None,
            "body_q_std_mean": round(float(np.mean(self.body_q_std)), 4) if self.body_q_std else None,
            "odo_z_min": round(min(self.odo_z), 3) if self.odo_z else None,
            "odo_z_max": round(max(self.odo_z), 3) if self.odo_z else None,
            "xy_drift_m": round(xy_drift, 3),
        }


class PromptLogger:
    def __init__(self, log_file: str | None = None):
        self.log_file = Path(log_file) if log_file else None
        self.sessions: list[PromptSessionStats] = []
        self.current: PromptSessionStats | None = None
        if self.log_file:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)

    def start_prompt(self, prompt_text: str, prompt_key: str | None = None) -> PromptSessionStats:
        key = prompt_key or PROMPT_KEY_BY_TEXT.get(prompt_text, "custom")
        if self.current is not None:
            self._finalize_current("switch")
        self.current = PromptSessionStats(prompt_key=key, prompt_text=prompt_text)
        self._write({"event": "prompt_start", **self.current.summary()})
        return self.current

    def update(self, data: dict[str, Any], odo_pos: list[float] | None = None) -> None:
        if self.current is not None:
            self.current.update(data, odo_pos)

    def note_inference(self, token_min: float, token_max: float) -> None:
        if self.current is not None:
            self.current.note_inference(token_min, token_max)

    def periodic_log(self, step: int, every: int = 500) -> None:
        if self.current is None or step % every != 0 or step == 0:
            return
        row = {"event": "periodic", "step": step, **self.current.summary()}
        self._write(row)
        self._print_status(row, prefix=f"[step {step}]")

    def finalize(self, reason: str = "done") -> dict[str, Any] | None:
        return self._finalize_current(reason)

    def _finalize_current(self, reason: str) -> dict[str, Any] | None:
        if self.current is None:
            return None
        summary = self.current.summary()
        summary["event"] = "prompt_end"
        summary["reason"] = reason
        self.sessions.append(self.current)
        self._write(summary)
        self._print_status(summary, prefix="[PROMPT END]")
        self.current = None
        return summary

    def print_ranking(self) -> None:
        if not self.sessions:
            return
        ranked = sorted(self.sessions, key=lambda s: s.stability_score(), reverse=True)
        print("\n" + "=" * 72)
        print("PROMPT STABILITY RANKING (higher score = more stable)")
        print("=" * 72)
        print(f"{'rank':<5} {'key':<8} {'score':>6} {'fall':>5} {'tilt°':>6} {'z_min':>6} {'steps':>6}  prompt")
        for i, s in enumerate(ranked, 1):
            sm = s.summary()
            print(
                f"{i:<5} {sm['prompt_key']:<8} {sm['stability_score']:>6.1f} "
                f"{'YES' if sm['fall_detected'] else 'no':>5} "
                f"{sm['base_tilt_max_deg'] or 0:>6.1f} "
                f"{sm['odo_z_min'] or 0:>6.3f} {sm['steps']:>6}  "
                f"{sm['prompt'][:36]}"
            )
        print("=" * 72)

    def save_report(self, path: str) -> None:
        report = {
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "sessions": [s.summary() for s in self.sessions],
            "ranking": [
                s.summary()["prompt_key"]
                for s in sorted(self.sessions, key=lambda x: x.stability_score(), reverse=True)
            ],
        }
        Path(path).write_text(json.dumps(report, indent=2))
        print(f"✓ Report saved to {path}")

    def _write(self, row: dict[str, Any]) -> None:
        if not self.log_file:
            return
        row["ts"] = time.time()
        with self.log_file.open("a") as f:
            f.write(json.dumps(row) + "\n")

    @staticmethod
    def _print_status(row: dict[str, Any], prefix: str) -> None:
        print(
            f"{prefix} {row.get('prompt_key', '?'):<8} "
            f"score={row.get('stability_score', 0):.1f} "
            f"fall={row.get('fall_detected')} "
            f"tilt={row.get('base_tilt_max_deg')}° "
            f"z_min={row.get('odo_z_min')} "
            f"steps={row.get('steps')}"
        )

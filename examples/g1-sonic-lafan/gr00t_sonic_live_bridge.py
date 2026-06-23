#!/usr/bin/env python3
"""GR00T → SONIC Bridge — sends tokens to C++ pipeline via ZMQ (correct binary protocol)."""
import argparse
import os, sys, time
import threading
import numpy as np
import torch
import zmq
import json
import struct
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
from gr00t.policy.gr00t_policy import Gr00tPolicy
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t_sonic_prompt_log import PROMPT_KEY_BY_TEXT, PromptLogger, write_prompt_display

REPO_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = os.environ.get(
    "GR00T_SONIC_MODEL", str(REPO_ROOT / "GR00T-N1.7-G1-SONIC-LAFAN")
)
CPP_OUT_HOST, CPP_OUT_PORT, CPP_OUT_TOPIC = "localhost", 5557, "g1_debug"
CPP_IN_PORT = 5556
HEADER_SIZE = 1280

# Official prompts from https://huggingface.co/wsagi/GR00T-N1.7-G1-SONIC-LAFAN
OFFICIAL_PROMPTS = {
    "fight1": "combat strikes and combo kicks",
    "fight2": "block and push-kick",
    "fight3": "fierce swings",
    "run1": "jog forward then run backward",
    "run2": "sprint back and forth then backpedal",
    "run3": "run in a circle",
    "dance1": "moonwalk",
    "dance2": "spin, step back, and clap",
}
FLOW3_SEQUENCE = [
    "combat strikes and combo kicks",
    "jog forward then run backward",
    "block and push-kick",
    "sprint back and forth then backpedal",
    "moonwalk",
    "run in a circle",
]
FIGHT_SEQUENCE = [
    "combat strikes and combo kicks",
    "block and push-kick",
    "fierce swings",
]
RUN_SEQUENCE = [
    "jog forward then run backward",
    "sprint back and forth then backpedal",
    "run in a circle",
]
DANCE_SEQUENCE = [
    "moonwalk",
    "spin, step back, and clap",
]
# Run prompts passed the model's "never fell" screening; fight is least stable live.
STABLE_SEQUENCE = [
    "jog forward then run backward",
    "run in a circle",
]
# Stability-ranked (best first) from live benchmark
ALL_SEQUENCE = [
    "run in a circle",
    "sprint back and forth then backpedal",
    "moonwalk",
    "jog forward then run backward",
    "spin, step back, and clap",
    "fierce swings",
    "block and push-kick",
    "combat strikes and combo kicks",
]
# Demo circle: run1→run2→run3→dance1→fight1→fight2→fight3 (loops forever)
CIRCLE_KEYS = ["run1", "run2", "run3", "dance1", "fight1", "fight2", "fight3"]
CIRCLE_SEQUENCE = [OFFICIAL_PROMPTS[k] for k in CIRCLE_KEYS]
DEFAULT_LOG_FILE = "/tmp/gr00t_prompt_stats.jsonl"
DEFAULT_REPORT_FILE = "/tmp/gr00t_prompt_report.json"
BENCHMARK_KEYS = list(OFFICIAL_PROMPTS.keys())


class OdoReader:
    """Background DDS reader for rt/odostate (base position)."""

    def __init__(self):
        self._pos: list[float] | None = None
        self._lock = threading.Lock()
        self._ready = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        try:
            os.environ.setdefault("CYCLONEDDS_URI", "file:///home/ubuntu/cyclonedds.xml")
            teleop_site = os.path.expanduser(
                "~/GR00T-WholeBodyControl/.venv_teleop/lib/python3.10/site-packages"
            )
            if teleop_site not in sys.path:
                sys.path.insert(0, teleop_site)
            from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
            from unitree_sdk2py.idl.unitree_hg.msg.dds_ import OdoState_

            ChannelFactoryInitialize(0, "lo")
            sub = ChannelSubscriber("rt/odostate", OdoState_)

            def on_msg(msg):
                with self._lock:
                    self._pos = [float(msg.position[i]) for i in range(3)]
                self._ready.set()

            sub.Init(on_msg, 10)
            while True:
                time.sleep(0.05)
        except Exception as exc:
            print(f"⚠ OdoReader disabled: {exc}")

    def get(self) -> list[float] | None:
        with self._lock:
            return list(self._pos) if self._pos is not None else None

    def wait_ready(self, timeout: float = 5.0) -> bool:
        return self._ready.wait(timeout)


def _build_header(fields, version=1):
    h = {"v": version, "endian": "le", "count": 1, "fields": fields}
    return json.dumps(h, separators=(",", ":")).encode().ljust(HEADER_SIZE, b"\x00")


def send_command(sock, start=True, planner=False):
    """Send start/stop/mode command. planner=False → STREAMED_MOTION (pose topic)."""
    fields = [
        {"name": "start", "dtype": "u8", "shape": [1]},
        {"name": "stop", "dtype": "u8", "shape": [1]},
        {"name": "planner", "dtype": "u8", "shape": [1]},
    ]
    payload = struct.pack("BBB", 1 if start else 0, 0, 1 if planner else 0)
    sock.send(b"command" + _build_header(fields) + payload)


def send_token(sock, token, frame_idx=0):
    """Send token_state via pose topic (Protocol v4)."""
    token_f32 = np.ascontiguousarray(token.astype(np.float32))
    frame = np.array([frame_idx], dtype=np.int64)
    fields = [
        {"name": "token_state", "dtype": "f32", "shape": list(token_f32.shape)},
        {"name": "frame_index", "dtype": "i64", "shape": [1]},
    ]
    payload = token_f32.tobytes() + frame.tobytes()
    msg = b"pose" + _build_header(fields, version=4) + payload
    sock.send(msg)


def load_policy():
    print("Loading GR00T...")
    p = Gr00tPolicy(EmbodimentTag.UNITREE_G1_SONIC, model_path=MODEL_PATH, device=0, strict=True)
    print("✓ GR00T loaded")
    return p


def predict(policy, body_q, prompt: str):
    leg_l, leg_r = body_q[0:6].astype(np.float32), body_q[6:12].astype(np.float32)
    waist = body_q[12:15].astype(np.float32)
    arm_l, arm_r = body_q[15:22].astype(np.float32), body_q[22:29].astype(np.float32)
    obs = {
        "video": {"ego_view": np.zeros((1, 1, 224, 224, 3), dtype=np.uint8)},
        "state": {
            "left_leg": leg_l.reshape(1, 1, 6), "right_leg": leg_r.reshape(1, 1, 6),
            "waist": waist.reshape(1, 1, 3),
            "left_arm": arm_l.reshape(1, 1, 7), "right_arm": arm_r.reshape(1, 1, 7),
            "left_hand": np.zeros((1, 1, 7), dtype=np.float32),
            "right_hand": np.zeros((1, 1, 7), dtype=np.float32),
            "projected_gravity": np.array([0, 0, -1], dtype=np.float32).reshape(1, 1, 3),
        },
        "language": {"annotation.human.task_description": [[prompt]]},
    }
    with torch.no_grad():
        ad, _ = policy._get_action(obs)
    t = ad["motion_token"]
    if isinstance(t, torch.Tensor): t = t.cpu().numpy()
    if t.ndim == 3: t = t[0]
    return t


def parse_args():
    parser = argparse.ArgumentParser(description="GR00T → SONIC live bridge")
    parser.add_argument(
        "--prompt", type=str, default="moonwalk",
        help="Task prompt (use exact training phrases for best results)",
    )
    parser.add_argument(
        "--prompt-key",
        choices=list(OFFICIAL_PROMPTS.keys()),
        default=None,
        help="Shortcut for official prompts: fight1, run2, dance1, ...",
    )
    parser.add_argument(
        "--flow3", action="store_true",
        help="Cycle through the flow3 demo sequence (fight→run→dance)",
    )
    parser.add_argument(
        "--fight-all", action="store_true",
        help="Cycle all 3 fight prompts (combat / block-kick / fierce swings)",
    )
    parser.add_argument(
        "--run-all", action="store_true", help="Cycle all 3 run prompts",
    )
    parser.add_argument(
        "--dance-all", action="store_true", help="Cycle both dance prompts",
    )
    parser.add_argument(
        "--stable", action="store_true",
        help="Use gentler run prompts (most stable in live sim; avoids fight motions)",
    )
    parser.add_argument(
        "--all", action="store_true",
        help="Cycle all 8 prompts (stability-ranked: run → dance → fight)",
    )
    parser.add_argument(
        "--circle", action="store_true",
        help="Cycle demo circle: run1→run2→run3→dance1→fight1→fight2→fight3 (loops)",
    )
    parser.add_argument(
        "--sequence",
        type=str,
        default=None,
        help="Comma-separated prompt keys or raw prompts, e.g. fight1,fight2,fight3",
    )
    parser.add_argument(
        "--interactive", action="store_true",
        help="Type prompts at runtime (Enter=new prompt, q=quit)",
    )
    parser.add_argument(
        "--prompt-interval", type=int, default=1200,
        help="Steps between prompt changes when cycling (default 1200 ≈ 24s)",
    )
    parser.add_argument(
        "--benchmark-all", action="store_true",
        help="Test all 8 official prompts sequentially and rank stability",
    )
    parser.add_argument(
        "--benchmark-duration", type=int, default=15,
        help="Seconds per prompt in --benchmark-all mode (default 15)",
    )
    parser.add_argument(
        "--log-file", type=str, default=None,
        help=f"JSONL log file for per-prompt stats (default: on with --benchmark-all)",
    )
    parser.add_argument(
        "--report-file", type=str, default=DEFAULT_REPORT_FILE,
        help="JSON summary report path (benchmark mode)",
    )
    parser.add_argument("--list-prompts", action="store_true", help="List official prompts and exit")
    return parser.parse_args()


def resolve_sequence_arg(sequence: str) -> list[str]:
    parts = [p.strip() for p in sequence.split(",") if p.strip()]
    resolved = []
    for part in parts:
        resolved.append(OFFICIAL_PROMPTS.get(part, part))
    return resolved


def build_prompt_sequence(args) -> list[str]:
    if args.benchmark_all:
        return [OFFICIAL_PROMPTS[k] for k in BENCHMARK_KEYS]
    if args.interactive:
        return []
    if args.sequence:
        return resolve_sequence_arg(args.sequence)
    if args.fight_all:
        return FIGHT_SEQUENCE
    if args.run_all:
        return RUN_SEQUENCE
    if args.dance_all:
        return DANCE_SEQUENCE
    if args.stable:
        return STABLE_SEQUENCE
    if getattr(args, "circle", False):
        return CIRCLE_SEQUENCE
    if getattr(args, "all", False):
        return ALL_SEQUENCE
    if args.flow3:
        return FLOW3_SEQUENCE
    if args.prompt_key:
        return [OFFICIAL_PROMPTS[args.prompt_key]]
    return [args.prompt]


def update_prompt_display(
    prompt_text: str,
    prompt_logger: PromptLogger,
    prompt_seq: list[str] | None = None,
    prompt_idx: int = 0,
) -> None:
    score = prompt_logger.current.stability_score() if prompt_logger.current else None
    total = len(prompt_seq) if prompt_seq and len(prompt_seq) > 1 else None
    index = (prompt_idx + 1) if total else None
    write_prompt_display(
        prompt_text,
        prompt_key=PROMPT_KEY_BY_TEXT.get(prompt_text),
        score=score,
        index=index,
        total=total,
    )


def main():
    args = parse_args()
    if args.list_prompts:
        print("Official prompts (from wsagi/GR00T-N1.7-G1-SONIC-LAFAN):")
        for k, v in OFFICIAL_PROMPTS.items():
            print(f"  {k:8s}  \"{v}\"")
        print("\nPreset sequences:")
        print("  flow3:  ", " → ".join(FLOW3_SEQUENCE))
        print("  fight:  ", " → ".join(FIGHT_SEQUENCE))
        print("  run:    ", " → ".join(RUN_SEQUENCE))
        print("  dance:  ", " → ".join(DANCE_SEQUENCE))
        print("  stable: ", " → ".join(STABLE_SEQUENCE), "(recommended for live sim)")
        print("  circle: ", " → ".join(f"{k}" for k in CIRCLE_KEYS), "(demo loop)")
        print("  all:    ", " → ".join(ALL_SEQUENCE), "(8 prompts, stability-ranked)")
        print("\nCustom prompts work only if the model memorized that exact phrase (8 windows).")
        return

    prompt_seq = build_prompt_sequence(args)
    prompt_idx = 0
    current_prompt = prompt_seq[0] if prompt_seq else args.prompt
    pending_prompt = None
    benchmark_mode = args.benchmark_all
    if benchmark_mode:
        args.prompt_interval = max(200, int(args.benchmark_duration / 0.018))
    log_file = args.log_file or (DEFAULT_LOG_FILE if benchmark_mode else None)
    prompt_logger = PromptLogger(log_file)
    odo_reader = OdoReader()
    if odo_reader.wait_ready(3.0):
        print("✓ DDS odostate reader ready")
    else:
        print("⚠ DDS odostate not available — using body_q/tilt only for stability")

    print("=" * 50)
    print("GR00T → SONIC Bridge (binary protocol)")
    print("=" * 50)
    if benchmark_mode:
        print(f"Mode: BENCHMARK ALL ({len(prompt_seq)} prompts × {args.benchmark_duration}s)")
        print(f"Log: {log_file}")
        print(f"Report: {args.report_file}")
    elif args.interactive:
        print("Mode: interactive — type a prompt and press Enter")
        print("  Use exact training phrases for best results (--list-prompts)")
        print(f"  Starting prompt: \"{current_prompt}\"")
    elif len(prompt_seq) > 1:
        print(f"Mode: cycle ({len(prompt_seq)} prompts, every {args.prompt_interval} steps)")
        print("Sequence:", " → ".join(prompt_seq))
    else:
        print(f"Prompt: \"{current_prompt}\"")
    if log_file and not benchmark_mode:
        print(f"Log: {log_file}")

    policy = load_policy()
    ctx = zmq.Context()

    # Subscribe to C++ output
    sub = ctx.socket(zmq.SUB)
    sub.connect(f"tcp://{CPP_OUT_HOST}:{CPP_OUT_PORT}")
    sub.setsockopt(zmq.SUBSCRIBE, CPP_OUT_TOPIC.encode())
    print(f"✓ Subscribed to {CPP_OUT_PORT}")

    # Bind input for C++ to connect
    pub = ctx.socket(zmq.PUB)
    pub.bind(f"tcp://*:{CPP_IN_PORT}")
    print(f"✓ Bound to *:{CPP_IN_PORT}")

    # STREAMED_MOTION mode (planner=False) so C++ reads pose/tokens, not planner topic
    print("Sending START (streamed-motion mode)...")
    for _ in range(5):
        send_command(pub, start=True, planner=False)
        time.sleep(0.3)
    print("✓ Command sent")

    prompt_logger.start_prompt(current_prompt)
    update_prompt_display(current_prompt, prompt_logger, prompt_seq, prompt_idx)
    tokens = []
    token_frame = 0
    step = 0
    benchmark_done = False

    try:
        while True:
            # Receive data from C++ pipeline
            try:
                raw = sub.recv(flags=zmq.NOBLOCK)
            except zmq.Again:
                time.sleep(0.001)
                continue

            import msgpack
            # C++ output format: [topic_string][msgpack payload]
            payload = raw.split(CPP_OUT_TOPIC.encode())[1]
            data = msgpack.unpackb(payload)
            
            if "body_q" not in data:
                continue
            
            body_q = np.array(data["body_q"])
            prompt_logger.update(data, odo_reader.get())
            prompt_logger.periodic_log(step, every=500)
            if step % 200 == 0:
                update_prompt_display(current_prompt, prompt_logger, prompt_seq, prompt_idx)

            if len(prompt_seq) > 1 and step > 0 and step % args.prompt_interval == 0:
                prompt_idx += 1
                if benchmark_mode and prompt_idx >= len(prompt_seq):
                    benchmark_done = True
                    break
                prompt_idx %= len(prompt_seq)
                current_prompt = prompt_seq[prompt_idx]
                print(f"  ↳ Switching prompt → \"{current_prompt}\"")
                prompt_logger.start_prompt(current_prompt)
                update_prompt_display(current_prompt, prompt_logger, prompt_seq, prompt_idx)
                tokens = []

            if pending_prompt is not None:
                current_prompt = pending_prompt
                pending_prompt = None
                print(f"  ↳ New prompt → \"{current_prompt}\"")
                prompt_logger.start_prompt(current_prompt)
                update_prompt_display(current_prompt, prompt_logger, prompt_seq, prompt_idx)
                tokens = []

            # Get new tokens (re-infer every 40 steps)
            if step % 40 == 0:
                print(f"[{step}] GR00T inference (\"{current_prompt}\")...")
                tok = predict(policy, body_q, current_prompt)
                tokens = [tok[i] for i in range(40)]
                print(f"  Token: range=[{tok.min():.3f}, {tok.max():.3f}]")
                prompt_logger.note_inference(float(tok.min()), float(tok.max()))

            if tokens:
                send_token(pub, tokens.pop(0), frame_idx=token_frame)
                token_frame += 1

            step += 1
            if step % 100 == 0:
                send_command(pub, start=True, planner=False)

            if args.interactive and step % 200 == 0:
                import select
                if select.select([sys.stdin], [], [], 0)[0]:
                    line = sys.stdin.readline().strip()
                    if line.lower() in {"q", "quit", "exit"}:
                        raise KeyboardInterrupt
                    if line:
                        pending_prompt = OFFICIAL_PROMPTS.get(line, line)

            time.sleep(0.018)

        if benchmark_done:
            print("\n✓ Benchmark complete.")

    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        prompt_logger.finalize("exit")
        if benchmark_mode or prompt_logger.sessions:
            prompt_logger.print_ranking()
            prompt_logger.save_report(args.report_file)
        send_command(pub, start=False, planner=False)
        sub.close(); pub.close(); ctx.term()


if __name__ == "__main__":
    main()

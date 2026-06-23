#!/usr/bin/env python3
"""Download real Unitree G1 STL meshes (raw GitHub, not LFS tarball stubs)."""

from __future__ import annotations

import re
import struct
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DST = REPO_ROOT / "external_dependencies/robocasa-gr1-tabletop-tasks/robocasa/models/assets/robots/unitree_g1"
MESH_DIR = DST / "meshes"
PROBE = ("pelvis.STL", "left_hip_pitch_link.STL", "torso_link_rev_1_0.STL")
BASE = "https://raw.githubusercontent.com/unitreerobotics/unitree_ros/master/robots/g1_description"


def mesh_kind(data: bytes) -> str:
    if data.startswith(b"version https://git-lfs"):
        return "lfs_stub"
    if data.startswith(b"solid"):
        return "ascii_stl"
    if len(data) >= 84:
        nfaces = struct.unpack("<I", data[80:84])[0]
        if 1 <= nfaces <= 200000:
            return "binary_ok"
    return "bad"


def _probe_ok(data: bytes) -> bool:
    kind = mesh_kind(data)
    return kind == "binary_ok" or (kind == "ascii_stl" and len(data) > 1000)


def meshes_ok() -> bool:
    return all(_probe_ok((MESH_DIR / n).read_bytes()) for n in PROBE if (MESH_DIR / n).is_file()) and all(
        (MESH_DIR / n).is_file() for n in PROBE
    )


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Isaac-GR00T-mesh-setup"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def mesh_urls() -> list[str]:
    xml_url = f"{BASE}/g1_29dof_rev_1_0.xml"
    xml = fetch(xml_url).decode("utf-8")
    (DST / "g1_29dof_rev_1_0.xml").write_text(xml)
    names = sorted(set(re.findall(r'file="meshes/([^"]+\.STL)"', xml)))
    return [f"{BASE}/meshes/{name}" for name in names]


def install() -> None:
    MESH_DIR.mkdir(parents=True, exist_ok=True)
    urls = mesh_urls()
    print(f"Downloading {len(urls)} STL files from unitree_ros (raw)...")
    failed: list[str] = []
    for url in urls:
        name = url.rsplit("/", 1)[-1]
        out = MESH_DIR / name
        try:
            data = fetch(url)
        except urllib.error.URLError as exc:
            failed.append(f"{name}: {exc}")
            continue
        kind = mesh_kind(data)
        if kind not in ("binary_ok", "ascii_stl"):
            failed.append(f"{name}: {kind} ({len(data)} bytes)")
            continue
        out.write_bytes(data)
        print(f"  OK {name} ({len(data)} bytes)")
    if failed:
        print("FAILED downloads:", file=sys.stderr)
        for line in failed:
            print(f"  {line}", file=sys.stderr)
        raise SystemExit(1)
    if not meshes_ok():
        print("Probe meshes still invalid after install", file=sys.stderr)
        for n in PROBE:
            p = MESH_DIR / n
            kind = mesh_kind(p.read_bytes()) if p.is_file() else "missing"
            print(f"  {n}: {kind}", file=sys.stderr)
        raise SystemExit(1)
    print(f"Unitree G1 meshes ready: {MESH_DIR} ({len(list(MESH_DIR.glob('*.STL')))} files)")


def main() -> int:
    if meshes_ok():
        print(f"Unitree G1 meshes OK: {MESH_DIR}")
        return 0
    install()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Python launcher for invoking headless Blender 5.3 compilation & verification."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def find_blender_binary(explicit_path: str | Path | None = None) -> str:
    """Locate Blender 5.x executable on Windows/macOS/Linux."""
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    if env_bin := os.environ.get("BLENDER_BIN"):
        candidates.append(Path(env_bin))
    if which := shutil.which("blender"):
        candidates.append(Path(which))

    # Common Windows install paths (prefer newest version first)
    bf_root = Path(r"C:\Program Files\Blender Foundation")
    if bf_root.is_dir():
        for sub in sorted(bf_root.glob("Blender *"), reverse=True):
            candidates.append(sub / "blender.exe")

    candidates.append(Path("/Applications/Blender.app/Contents/MacOS/Blender"))

    for cand in candidates:
        if cand.is_file():
            return str(cand)

    raise FileNotFoundError(
        "Could not locate Blender executable. Install Blender or set BLENDER_BIN."
    )


@dataclass
class BlenderBuildResult:
    blend_path: Path
    render_path: Path | None
    stdout: str
    stderr: str


def build_editable_blend(
    spec_json_path: str | Path,
    out_blend_path: str | Path,
    *,
    render_png_path: str | Path | None = None,
    blender_bin: str | Path | None = None,
    timeout_s: int = 120,
) -> BlenderBuildResult:
    """Invoke headless Blender to compile `AssemblySpec` JSON into a slider-editable `.blend`."""
    exe = find_blender_binary(blender_bin)
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "blender_scripts" / "build_blend.py"

    out_blend = Path(out_blend_path).resolve()
    out_blend.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        exe,
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(script_path),
        "--",
        str(Path(spec_json_path).resolve()),
        str(out_blend),
    ]
    render_p: Path | None = None
    if render_png_path is not None:
        render_p = Path(render_png_path).resolve()
        render_p.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--render", str(render_p)])

    proc = subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Blender build failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    return BlenderBuildResult(
        blend_path=out_blend,
        render_path=render_p,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def verify_blend_editability(
    blend_path: str | Path,
    *,
    report_json_path: str | Path | None = None,
    after_render_path: str | Path | None = None,
    blender_bin: str | Path | None = None,
    timeout_s: int = 120,
) -> dict[str, Any]:
    """Reopen `.blend` headlessly, perturb Geometry Nodes sliders by +25%, and verify clean updates."""
    exe = find_blender_binary(blender_bin)
    repo_root = Path(__file__).resolve().parents[2]
    script_path = repo_root / "blender_scripts" / "verify_editability.py"

    blend_p = Path(blend_path).resolve()
    report_p = (
        Path(report_json_path).resolve()
        if report_json_path
        else blend_p.with_suffix(".editability.json")
    )
    report_p.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        exe,
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        str(blend_p),
        "--python",
        str(script_path),
        "--",
        "--report",
        str(report_p),
    ]
    if after_render_path is not None:
        rp = Path(after_render_path).resolve()
        rp.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--render-after", str(rp)])

    proc = subprocess.run(
        cmd,
        text=True,
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"Blender editability verification failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    return json.loads(report_p.read_text(encoding="utf-8"))

"""Python launcher for invoking headless Blender 5.3 compilation & verification."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# Older versions cannot open the files that this one saves.
MIN_BLENDER = (5, 3)


def blender_version(folder_names: Iterable[str]) -> tuple[int, int] | None:
    """Read the version from the names beside blender.exe: it keeps its data in a folder like `5.3`."""
    found = [re.fullmatch(r"(\d+)\.(\d+)", name) for name in folder_names]
    return max(((int(m[1]), int(m[2])) for m in found if m), default=None)


def _version_at(exe: Path) -> tuple[int, int] | None:
    return blender_version(p.name for p in exe.parent.iterdir())


def _registered_blender() -> list[Path]:
    """The Blender that Windows opens .blend files with, wherever it was installed."""
    if os.name != "nt":
        return []
    import winreg

    try:
        program = winreg.QueryValue(winreg.HKEY_CLASSES_ROOT, ".blend")
        command = winreg.QueryValue(winreg.HKEY_CLASSES_ROOT, rf"{program}\shell\open\command")
    except OSError:
        return []
    exe = re.match(r'"?(.+?\.exe)', command, re.IGNORECASE)
    return [Path(exe[1]).with_name("blender.exe")] if exe else []


def find_blender_binary(explicit_path: str | Path | None = None) -> str:
    """Locate Blender 5.3 or newer on Windows/macOS/Linux."""
    if explicit_path and Path(explicit_path).is_file():
        return str(explicit_path)
    candidates: list[Path] = []
    if env_bin := os.environ.get("BLENDER_BIN"):
        candidates.append(Path(env_bin))
    if which := shutil.which("blender"):
        candidates.append(Path(which))

    installed = list(Path(r"C:\Program Files\Blender Foundation").glob("Blender */blender.exe"))
    candidates += sorted(installed, key=lambda exe: _version_at(exe) or (0, 0), reverse=True)
    candidates += _registered_blender()
    candidates.append(Path(r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe"))

    candidates.append(Path("/Applications/Blender.app/Contents/MacOS/Blender"))

    for cand in candidates:
        if cand.is_file() and (_version_at(cand) or MIN_BLENDER) >= MIN_BLENDER:
            return str(cand)

    raise FileNotFoundError(
        "Could not find Blender 5.3 or newer. Install it or set BLENDER_BIN."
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

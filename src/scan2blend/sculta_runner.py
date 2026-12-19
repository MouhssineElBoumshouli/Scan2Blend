"""Lightweight Python wrapper around the native `sculta` CLI binary."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ScultaRunResult:
    returncode: int
    stdout: str
    stderr: str


def find_sculta_binary(explicit_path: str | Path | None = None) -> str:
    """Locate the native `sculta` executable on Windows/macOS/Linux."""
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    if env_bin := os.environ.get("SCULTA_BIN"):
        candidates.append(Path(env_bin))
    if local_app := os.environ.get("LOCALAPPDATA"):
        candidates.append(Path(local_app) / "sculta" / "bin" / "sculta.exe")
    candidates.append(Path.home() / ".local" / "bin" / "sculta")
    if which := shutil.which("sculta"):
        candidates.append(Path(which))

    for cand in candidates:
        if cand.is_file():
            return str(cand)

    raise FileNotFoundError(
        "Could not locate `sculta` executable. Install it via "
        "https://github.com/wrong-nebula/sculta or set SCULTA_BIN."
    )


def run_sculta_eval(
    script_text: str,
    *,
    out_paths: list[str | Path] | None = None,
    render_path: str | Path | None = None,
    render_view: str = "quad",
    draw_path: str | Path | None = None,
    scene: bool = True,
    strict: bool = True,
    unit: str = "mm",
    cwd: str | Path | None = None,
    sculta_bin: str | Path | None = None,
    timeout_s: int = 60,
) -> ScultaRunResult:
    """Evaluate a Sculta-Pipe script via stdin and export requested artifacts."""
    exe = find_sculta_binary(sculta_bin)
    cmd = [exe, "eval", "--unit", unit]
    if strict:
        cmd.append("--strict")
    else:
        cmd.append("--no-strict")
    if scene:
        cmd.append("--scene")
    for p in out_paths or []:
        out_p = Path(p)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--out", str(out_p)])
    if render_path is not None:
        rp = Path(render_path)
        rp.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--render", str(rp), "--view", render_view])
    if draw_path is not None:
        dp = Path(draw_path)
        dp.parent.mkdir(parents=True, exist_ok=True)
        cmd.extend(["--draw", str(dp)])

    proc = subprocess.run(
        cmd,
        input=script_text,
        text=True,
        capture_output=True,
        cwd=str(cwd) if cwd else None,
        timeout=timeout_s,
        check=False,
    )
    return ScultaRunResult(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )


def run_sculta_inspect(
    mesh_path: str | Path,
    *,
    sculta_bin: str | Path | None = None,
    timeout_s: int = 30,
) -> ScultaRunResult:
    """Run `sculta inspect` on an exported mesh."""
    exe = find_sculta_binary(sculta_bin)
    proc = subprocess.run(
        [exe, "inspect", str(mesh_path)],
        text=True,
        capture_output=True,
        timeout=timeout_s,
        check=False,
    )
    return ScultaRunResult(
        returncode=proc.returncode,
        stdout=proc.stdout,
        stderr=proc.stderr,
    )

"""Where things live, both in the project folder and in the installed app."""

from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path

INSTALLED = getattr(sys, "frozen", False)
ROOT = Path(sys._MEIPASS) if INSTALLED else Path(__file__).resolve().parents[1]
STATIC = ROOT / "app" / "static"
CHECKPOINT = ROOT / "outputs" / "trained_checkpoints" / "voxel_3d" / "best.pt"
SAMPLES = ROOT / "samples"
RESULTS = (
    Path(os.environ["LOCALAPPDATA"]) / "Scan2Blend" / "objects" if INSTALLED else ROOT / "outputs" / "app"
)


def pipeline_command() -> list[str]:
    if INSTALLED:
        return [str(Path(sys.executable).with_name("scan2blend-worker.exe"))]
    return [sys.executable, "-u", str(ROOT / "scripts" / "edit_real_scan.py")]


def stop_sharing_dlls() -> None:
    """Keep Blender from loading our bundled DLLs: child programs inherit this setting."""
    if INSTALLED:
        ctypes.windll.kernel32.SetDllDirectoryW(None)

"""The folder of scanned objects: one subfolder each, holding the scan and what was made from it."""

from __future__ import annotations

import filecmp
import shutil
import subprocess
import threading
from pathlib import Path

import numpy as np

from app.jobs import (
    STEPS,
    clean_title,
    current_step,
    is_untouched_old_sample,
    job_name,
    read_upload,
    title_from_filename,
    viewer_points,
)
from app.paths import CHECKPOINT, RESULTS, ROOT, SAMPLES, pipeline_command

busy = threading.Lock()
running: subprocess.Popen | None = None


def prepare() -> None:
    """Create the folder, add the samples on first use, and clear runs that were cut off."""
    if not RESULTS.exists():
        if SAMPLES.is_dir():
            shutil.copytree(SAMPLES, RESULTS)
        RESULTS.mkdir(parents=True, exist_ok=True)
    _update_samples()
    for folder in RESULTS.iterdir():
        if folder.is_dir() and not (folder / "done").exists():
            shutil.rmtree(folder, ignore_errors=True)


def _update_samples() -> None:
    """After an app update, refresh the samples the user kept and has not edited."""
    for new in SAMPLES.iterdir() if SAMPLES.is_dir() else []:
        old = RESULTS / new.name
        if not (old / "done").is_file() or not filecmp.cmp(new / "scan.glb", old / "scan.glb", shallow=False):
            continue
        times = (p.stat().st_mtime for p in (old / "done", blend_file(new.name), new / "done"))
        if is_untouched_old_sample(*times):
            shutil.copytree(new, old, dirs_exist_ok=True)


def exists(name: str) -> bool:
    return name in {p.name for p in RESULTS.iterdir() if p.is_dir()}


def _scan_file(folder: Path) -> Path:
    return next(folder.glob("scan.*"))


def _title(folder: Path) -> str:
    file = folder / "title.txt"
    return file.read_text(encoding="utf-8") if file.is_file() else title_from_filename(folder.name)


def _describe(folder: Path) -> dict:
    picture = folder / "picture.png"
    return {
        "name": folder.name,
        "title": _title(folder),
        "model": f"/files/{folder.name}/{folder.name}_parts.glb",
        "blend": f"/files/{folder.name}/{blend_file(folder.name).name}",
        # Doubles as a version number, so a new picture is not hidden by the cache.
        "pictured": int(picture.stat().st_mtime) if picture.is_file() else 0,
    }


def _labels(folder: Path) -> dict[str, np.ndarray]:
    with np.load(folder / f"{folder.name}_cnn_labels.npz") as labels:
        return dict(labels)


def finished() -> list[dict]:
    """Newest first."""
    done = sorted(RESULTS.glob("*/done"), key=lambda marker: marker.stat().st_mtime, reverse=True)
    return [{**_describe(m.parent), "parts": int(_labels(m.parent)["fg_part"].max())} for m in done]


def status(name: str) -> dict:
    folder = RESULTS / name
    log_file = folder / "log.txt"
    log = log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else ""
    return {
        **_describe(folder),
        "steps": STEPS,
        "step": min(current_step(log), len(STEPS) - 1),
        "done": (folder / "done").exists(),
        "failed": (folder / "failed").exists(),
        "scan": f"/files/{name}/{_scan_file(folder).name}",
    }


def points(name: str) -> dict:
    return viewer_points(_labels(RESULTS / name))


def rename(name: str, title: str) -> str:
    folder = RESULTS / name
    title = clean_title(title) or _title(folder)
    (folder / "title.txt").write_text(title, encoding="utf-8")
    return title


def save_picture(name: str, png: bytes) -> None:
    (RESULTS / name / "picture.png").write_bytes(png)


def delete(name: str) -> None:
    shutil.rmtree(RESULTS / name)


def blend_file(name: str) -> Path:
    return RESULTS / name / f"{name}_real_editable.blend"


def _run_pipeline(name: str) -> None:
    """Runs in its own thread. The outcome is written before `busy` is released."""
    global running
    folder = RESULTS / name
    outcome = "failed"
    try:
        with open(folder / "log.txt", "w", encoding="utf-8") as log:
            running = subprocess.Popen(
                [
                    *pipeline_command(),
                    "--scan", str(_scan_file(folder)), "--checkpoint", str(CHECKPOINT),
                    "--out", str(folder), "--name", name, "--no-previews", "--export-glb",
                ],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            code = running.wait()
        if code == 0 and (folder / f"{name}_parts.glb").is_file():
            outcome = "done"
    finally:
        (folder / outcome).touch()
        running = None
        busy.release()


def start(filename: str, data: bytes) -> str:
    """Save the scan and start working on it. The caller must hold `busy`."""
    suffix, scan = read_upload(filename, data)
    name = job_name(filename, {p.name for p in RESULTS.iterdir()})
    folder = RESULTS / name
    folder.mkdir()
    (folder / f"scan{suffix}").write_bytes(scan)
    (folder / "title.txt").write_text(title_from_filename(filename), encoding="utf-8")
    threading.Thread(target=_run_pipeline, args=(name,), daemon=True).start()
    return name


def stop_running() -> None:
    if running is not None:
        # /T also stops the Blender that the pipeline started.
        subprocess.run(
            ["taskkill", "/PID", str(running.pid), "/T", "/F"],
            capture_output=True, check=False, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )

"""The Update button: look for a newer release on GitHub, download it, and run its installer."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import subprocess
import threading
import urllib.request
from http.client import HTTPException
from pathlib import Path

from app.paths import INSTALLED, RESULTS
from app.results import busy

VERSION = "1.2.0"
PROJECT = "MouhssineElBoumshouli/Scan2Blend"
LATEST = f"https://api.github.com/repos/{PROJECT}/releases/latest"
SETUP = "Scan2Blend-Setup.exe"

available: dict | None = None
progress = {"state": "idle", "percent": 0}
FAILURES = (OSError, ValueError, HTTPException)


def parse_version(text: str) -> tuple[int, ...]:
    match = re.fullmatch(r"v?(\d+)\.(\d+)\.(\d+)", text.strip())
    return tuple(int(n) for n in match.groups()) if match else ()


def pick_update(release: dict, current: str) -> dict | None:
    """The installer in this release, if it is newer than what runs now and can be checked after download."""
    if parse_version(release.get("tag_name", "")) <= parse_version(current):
        return None
    for asset in release.get("assets", []):
        digest = re.fullmatch(r"sha256:([0-9a-f]{64})", asset.get("digest") or "")
        url = asset.get("browser_download_url", "")
        if asset.get("name") == SETUP and digest and url.startswith(f"https://github.com/{PROJECT}/releases/download/"):
            return {"version": release["tag_name"].lstrip("v"), "url": url, "sha256": digest[1], "size": asset["size"]}
    return None


def _open(url: str, timeout: int):
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Scan2Blend"}), timeout=timeout)


def check() -> dict | None:
    """No internet, or GitHub not answering, simply means no update is offered."""
    global available
    if not INSTALLED:
        return None
    try:
        with _open(LATEST, timeout=6) as answer:
            available = pick_update(json.load(answer), VERSION)
    except FAILURES:
        available = None
    return available and {"version": available["version"], "mb": round(available["size"] / 1_000_000)}


def _download(update: dict, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    digest, done = hashlib.sha256(), 0
    with _open(update["url"], timeout=30) as source, open(target, "wb") as file:
        while chunk := source.read(1 << 20):
            file.write(chunk)
            digest.update(chunk)
            done += len(chunk)
            progress["percent"] = min(99, done * 100 // update["size"])
    if digest.hexdigest() != update["sha256"]:
        target.unlink()
        raise ValueError("The download does not match the published file.")


def _run_installer(setup: Path) -> None:
    subprocess.Popen(
        [str(setup), "/SILENT", "/CURRENTUSER", "/SUPPRESSMSGBOXES", "/NORESTART", "/REOPEN=1"],
        # Otherwise the reopened app believes it is a helper of this one.
        env={**os.environ, "PYINSTALLER_RESET_ENVIRONMENT": "1"},
    )


def _install(update: dict) -> None:
    try:
        setup = RESULTS.parent / "update" / SETUP
        _download(update, setup)
        progress["state"] = "installing"
        _run_installer(setup)
    except FAILURES:
        progress["state"] = "failed"
        busy.release()
        return
    # The installer cannot replace files in use. The delay lets the page show "Installing".
    threading.Timer(2, os._exit, [0]).start()


def start() -> bool:
    """False if there is nothing to install, or a scan or update is running."""
    # Holding `busy` also keeps a scan from starting and being cut off when the app closes.
    if available is None or not busy.acquire(blocking=False):
        return False
    progress.update(state="downloading", percent=0)
    threading.Thread(target=_install, args=(available,), daemon=True).start()
    return True


def clean_up() -> None:
    """Remove the installer that the last update left behind."""
    # Right after an update it is still closing; the next start removes it.
    with contextlib.suppress(OSError):
        (RESULTS.parent / "update" / SETUP).unlink()

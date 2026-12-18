"""Local web server behind the Scan2Blend app. Start it with Scan2Blend.bat."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from app.jobs import MAX_SCAN_BYTES, STEPS, BadScan, current_step, job_name, read_upload, viewer_points  # noqa: E402
from scan2blend.blender_compiler import find_blender_binary  # noqa: E402

PORT = 8765
STATIC = ROOT / "app" / "static"
RESULTS = ROOT / "outputs" / "app"
CHECKPOINT = ROOT / "outputs" / "trained_checkpoints" / "voxel_3d" / "best.pt"
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".glb": "model/gltf-binary",
}

busy = threading.Lock()


def setup_problem() -> str | None:
    if not CHECKPOINT.is_file():
        return f"The trained model is missing. Put best.pt in {CHECKPOINT.parent}"
    try:
        find_blender_binary()
    except FileNotFoundError:
        return "Blender was not found. Install Blender 5.3 and start this app again."
    return None


def scan_file(folder: Path) -> Path:
    return next(folder.glob("scan.*"))


def status(name: str) -> dict:
    folder = RESULTS / name
    done, failed = (folder / "done").exists(), (folder / "failed").exists()
    log_file = folder / "log.txt"
    log = log_file.read_text(encoding="utf-8", errors="replace") if log_file.is_file() else ""
    return {
        "name": name,
        "steps": STEPS,
        "step": min(current_step(log), len(STEPS) - 1),
        "done": done,
        # Left over from a run that was cut off when the app was closed.
        "failed": failed or not (done or busy.locked()),
        "scan": f"/files/{name}/{scan_file(folder).name}",
        "model": f"/files/{name}/{name}_parts.glb",
    }


def finished_results() -> list[str]:
    done = sorted(RESULTS.glob("*/done"), key=lambda marker: marker.stat().st_mtime)
    return [marker.parent.name for marker in done]


def run_pipeline(name: str) -> None:
    """Runs in its own thread. The marker is written before `busy` is released."""
    folder = RESULTS / name
    outcome = "failed"
    try:
        with open(folder / "log.txt", "w", encoding="utf-8") as log:
            code = subprocess.run(
                [
                    sys.executable, "-u", str(ROOT / "scripts" / "edit_real_scan.py"),
                    "--scan", str(scan_file(folder)), "--checkpoint", str(CHECKPOINT),
                    "--out", str(folder), "--name", name, "--no-previews", "--export-glb",
                ],
                stdout=log, stderr=subprocess.STDOUT, cwd=ROOT, check=False,
            ).returncode
        if code == 0 and (folder / f"{name}_parts.glb").is_file():
            outcome = "done"
    finally:
        (folder / outcome).touch()
        busy.release()


def start_job(filename: str, data: bytes) -> str:
    """Save the scan and start working on it. The caller must hold `busy`."""
    suffix, scan = read_upload(filename, data)
    name = job_name(filename, {p.name for p in RESULTS.iterdir()})
    (RESULTS / name).mkdir()
    (RESULTS / name / f"scan{suffix}").write_bytes(scan)
    threading.Thread(target=run_pipeline, args=(name,), daemon=True).start()
    return name


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def _send(self, body: bytes, content_type: str, code: int = HTTPStatus.OK) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, data: object, code: int = HTTPStatus.OK) -> None:
        self._send(json.dumps(data).encode(), "application/json", code)

    def _error(self, message: str, code: int = HTTPStatus.BAD_REQUEST) -> None:
        self._json({"error": message}, code)

    def _file(self, base: Path, relative: str) -> None:
        path = (base / relative).resolve()
        if not path.is_relative_to(base.resolve()) or not path.is_file():
            return self._error("Not found", HTTPStatus.NOT_FOUND)
        self._send(path.read_bytes(), TYPES.get(path.suffix, "application/octet-stream"))

    def _is_local(self) -> bool:
        # Stops a website open in the same browser from reaching this server by DNS tricks.
        return (self.headers.get("Host") or "").split(":")[0] in {"127.0.0.1", "localhost"}

    def _known(self, name: str) -> bool:
        return name in {p.name for p in RESULTS.iterdir() if p.is_dir()}

    def do_GET(self) -> None:  # noqa: N802
        if not self._is_local():
            return self._error("Forbidden", HTTPStatus.FORBIDDEN)
        path = unquote(urlparse(self.path).path)
        if path == "/api/home":
            return self._json({"results": finished_results(), "problem": setup_problem()})
        if path.startswith("/files/"):
            return self._file(RESULTS, path.removeprefix("/files/"))
        if not path.startswith("/api/"):
            return self._file(STATIC, path.lstrip("/") or "index.html")
        action, _, name = path.removeprefix("/api/").partition("/")
        if self._known(name) and action == "status":
            return self._json(status(name))
        if self._known(name) and action == "points":
            with np.load(RESULTS / name / f"{name}_cnn_labels.npz") as labels:
                return self._json(viewer_points(labels))
        self._error("Not found", HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        # Other websites cannot set this header, so only our own page can start work.
        if not self._is_local() or self.headers.get("X-Scan2Blend") != "1":
            return self._error("Forbidden", HTTPStatus.FORBIDDEN)
        path = unquote(urlparse(self.path).path)
        if path == "/api/scan":
            return self._upload()
        name = path.removeprefix("/api/open/")
        if path.startswith("/api/open/") and self._known(name):
            subprocess.Popen([find_blender_binary(), str(RESULTS / name / f"{name}_real_editable.blend")])
            return self._json({"ok": True})
        self._error("Not found", HTTPStatus.NOT_FOUND)

    def _upload(self) -> None:
        size = int(self.headers.get("Content-Length") or 0)
        if not 0 < size <= MAX_SCAN_BYTES:
            return self._error("This scan is empty or too big (over 300 MB).")
        data = self.rfile.read(size)
        if problem := setup_problem():
            return self._error(problem)
        if not busy.acquire(blocking=False):
            return self._error("Another scan is still running. Wait for it to finish.", HTTPStatus.CONFLICT)
        try:
            name = start_job(unquote(self.headers.get("X-Filename") or ""), data)
        except BadScan as bad:
            busy.release()
            return self._error(str(bad))
        except Exception:
            busy.release()
            raise
        self._json({"name": name})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, "reuse" would let a second copy silently share the port.
    allow_reuse_address = False


def open_browser(url: str) -> None:
    if not os.environ.get("SCAN2BLEND_NO_BROWSER"):
        webbrowser.open(url)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    url = f"http://127.0.0.1:{PORT}"
    try:
        server = Server(("127.0.0.1", PORT), Handler)
    except OSError:
        print("Scan2Blend is already running. Opening it.")
        return open_browser(url)
    print(f"Scan2Blend is running at {url}\nKeep this window open. Close it to stop the app.")
    open_browser(url)
    server.serve_forever()


if __name__ == "__main__":
    main()

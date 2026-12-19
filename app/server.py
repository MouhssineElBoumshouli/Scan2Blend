"""Local web server behind the Scan2Blend app. `app/desktop.py` opens the window on top of it."""

from __future__ import annotations

import json
import subprocess
import sys
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlparse

from app import results, updates
from app.jobs import MAX_SCAN_BYTES, BadScan
from app.paths import CHECKPOINT, RESULTS, ROOT, STATIC, stop_sharing_dlls

sys.path.insert(0, str(ROOT / "src"))

from scan2blend.blender_compiler import find_blender_binary  # noqa: E402

MAX_PICTURE_BYTES = 4 * 1024 * 1024
BLENDER_DOWNLOAD = "https://www.blender.org/download/"
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".woff2": "font/woff2",
    ".glb": "model/gltf-binary",
}


def setup_problem() -> dict | None:
    if not CHECKPOINT.is_file():
        return {"text": f"The trained model is missing. Put best.pt in {CHECKPOINT.parent}", "needsBlender": False}
    try:
        find_blender_binary()
    except FileNotFoundError:
        text = "Scan2Blend needs Blender 5.3 or newer, which is free. Install it, then start Scan2Blend again."
        return {"text": text, "needsBlender": True}
    return None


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

    def _not_found(self) -> None:
        self._error("Not found", HTTPStatus.NOT_FOUND)

    def _file(self, base: Path, relative: str) -> None:
        path = (base / relative).resolve()
        if not path.is_relative_to(base.resolve()) or not path.is_file():
            return self._not_found()
        self._send(path.read_bytes(), TYPES.get(path.suffix, "application/octet-stream"))

    def _is_local(self) -> bool:
        # Stops a website open in the same browser from reaching this server by DNS tricks.
        return (self.headers.get("Host") or "").split(":")[0] in {"127.0.0.1", "localhost"}

    def _body(self, limit: int) -> bytes | None:
        size = int(self.headers.get("Content-Length") or 0)
        return self.rfile.read(size) if 0 <= size <= limit else None

    def do_GET(self) -> None:  # noqa: N802
        if not self._is_local():
            return self._error("Forbidden", HTTPStatus.FORBIDDEN)
        path = unquote(urlparse(self.path).path)
        if path == "/api/home":
            return self._json({"results": results.finished(), "problem": setup_problem()})
        if path == "/api/update":
            return self._json(updates.check())
        if path == "/api/update-progress":
            return self._json(updates.progress)
        if path.startswith("/files/"):
            return self._file(RESULTS, path.removeprefix("/files/"))
        if not path.startswith("/api/"):
            return self._file(STATIC, path.lstrip("/") or "index.html")
        action, _, name = path.removeprefix("/api/").partition("/")
        answer = {"status": results.status, "points": results.points}.get(action)
        if answer is None or not results.exists(name):
            return self._not_found()
        self._json(answer(name))

    def do_POST(self) -> None:  # noqa: N802
        # Other websites cannot set this header, so only our own page can change anything.
        if not self._is_local() or self.headers.get("X-Scan2Blend") != "1":
            return self._error("Forbidden", HTTPStatus.FORBIDDEN)
        action, _, name = unquote(urlparse(self.path).path).removeprefix("/api/").partition("/")
        if action == "scan":
            return self._upload()
        if action == "get-blender":
            webbrowser.open(BLENDER_DOWNLOAD)
            return self._json({})
        if action == "update":
            return self._update()
        if not results.exists(name):
            return self._not_found()
        if action == "open":
            # Blender's default, Vulkan, crashes on some NVIDIA drivers; OpenGL runs everywhere.
            subprocess.Popen([find_blender_binary(), "--gpu-backend", "opengl", str(results.blend_file(name))])
        elif action == "delete":
            results.delete(name)
        elif action == "rename":
            return self._json({"title": results.rename(name, (self._body(4096) or b"").decode("utf-8", "replace"))})
        elif action == "picture":
            picture = self._body(MAX_PICTURE_BYTES)
            if not picture or not picture.startswith(b"\x89PNG"):
                return self._error("Not a picture")
            results.save_picture(name, picture)
        else:
            return self._not_found()
        self._json({})

    def _update(self) -> None:
        if not updates.start():
            return self._error("Scan2Blend is busy. Update when it is finished.", HTTPStatus.CONFLICT)
        self._json({})

    def _upload(self) -> None:
        data = self._body(MAX_SCAN_BYTES)
        if not data:
            return self._error("This scan is empty or too big (over 300 MB).")
        if problem := setup_problem():
            return self._error(problem["text"])
        if not results.busy.acquire(blocking=False):
            return self._error("Scan2Blend is busy with a scan or an update. Wait for it to finish.", HTTPStatus.CONFLICT)
        try:
            name = results.start(unquote(self.headers.get("X-Filename") or ""), data)
        except BadScan as bad:
            results.busy.release()
            return self._error(str(bad))
        except Exception:
            results.busy.release()
            raise
        self._json({"name": name})


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows, "reuse" would let a second copy silently share the port.
    allow_reuse_address = False


def create(port: int) -> Server:
    """Raises OSError if the port is taken, which normally means the app is already open."""
    server = Server(("127.0.0.1", port), Handler)
    stop_sharing_dlls()
    results.prepare()
    updates.clean_up()
    return server

"""Starts Scan2Blend: the local server, with a window on top.

    python app/desktop.py             own window (needs pywebview), else the browser
    python app/desktop.py --browser   always the browser
    python app/desktop.py --serve     server only
"""

from __future__ import annotations

import ctypes
import sys
import threading
import webbrowser
from pathlib import Path

if not getattr(sys, "frozen", False):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import results, server  # noqa: E402
from app.paths import RESULTS  # noqa: E402

PORT = 8765


def tell(message: str) -> None:
    if sys.stdout is not None:
        print(message)
    else:
        ctypes.windll.user32.MessageBoxW(None, message, "Scan2Blend", 0x40)


def open_window(url: str) -> bool:
    """Show the app in its own window until it is closed. False if this computer cannot."""
    try:
        import webview

        # Needed for Export; it asks where to save.
        webview.settings["ALLOW_DOWNLOADS"] = True
        webview.create_window("Scan2Blend", url, width=1360, height=860, min_size=(960, 640), background_color="#fbf1e8")
        webview.start(private_mode=False, storage_path=str(RESULTS.parent / "window"), gui="edgechromium")
    except Exception as error:
        print(f"No own window ({error}); using the browser instead.", file=sys.stderr or sys.stdout)
        return False
    return True


def main() -> None:
    try:
        running = server.create(PORT)
    except OSError:
        return tell("Scan2Blend is already open.")
    url = f"http://127.0.0.1:{PORT}"
    threading.Thread(target=running.serve_forever, daemon=True).start()
    try:
        if "--serve" in sys.argv or "--browser" in sys.argv or not open_window(url):
            if "--serve" not in sys.argv:
                webbrowser.open(url)
            tell(f"Scan2Blend is running at {url}\nClose this window to stop it.")
            # The installed app has no console: there, closing the message is what stops it.
            if sys.stdout is not None:
                threading.Event().wait()
    finally:
        results.stop_running()


if __name__ == "__main__":
    main()

"""Rules of the Update button: no internet."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.updates import PROJECT, SETUP, pick_update  # noqa: E402


def _release(tag: str, **changes: object) -> dict:
    asset = {
        "name": SETUP,
        "size": 5,
        "digest": "sha256:" + "a" * 64,
        "browser_download_url": f"https://github.com/{PROJECT}/releases/download/{tag}/{SETUP}",
    }
    return {"tag_name": tag, "assets": [{**asset, **changes}]}


class UpdateTests(unittest.TestCase):
    def test_only_a_newer_version_is_offered(self) -> None:
        self.assertEqual(pick_update(_release("v1.10.0"), "1.9.0")["version"], "1.10.0")
        for tag in ("v1.9.0", "v1.8.5", "nightly", ""):
            with self.subTest(tag=tag):
                self.assertIsNone(pick_update(_release(tag), "1.9.0"))

    def test_a_file_that_cannot_be_trusted_is_refused(self) -> None:
        for change in ({"digest": None}, {"browser_download_url": "https://example.com/x.exe"}, {"name": "other.exe"}):
            with self.subTest(change=change):
                self.assertIsNone(pick_update(_release("v2.0.0", **change), "1.0.0"))


if __name__ == "__main__":
    unittest.main()

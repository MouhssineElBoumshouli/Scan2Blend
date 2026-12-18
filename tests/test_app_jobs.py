"""Rules of the app: no server, no files, no GPU."""

from __future__ import annotations

import io
import sys
import unittest
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from app.jobs import (  # noqa: E402
    STEPS,
    BadScan,
    current_step,
    is_untouched_old_sample,
    job_name,
    read_upload,
    title_from_filename,
    viewer_points,
)
from scan2blend.blender_compiler import blender_version  # noqa: E402


def _zip(*names: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name in names:
            archive.writestr(name, b"glTF-data")
    return buffer.getvalue()


class AppJobTests(unittest.TestCase):
    def test_name_is_folder_safe_and_unique(self) -> None:
        self.assertEqual(job_name("..\\..\\My Mug!.glb", set()), "my-mug")
        self.assertEqual(job_name("mug.glb", {"mug", "mug-2"}), "mug-3")
        self.assertEqual(job_name("كوب.glb", set()), "scan")

    def test_title_is_readable(self) -> None:
        self.assertEqual(title_from_filename("nutella-jar.zip"), "Nutella jar")
        self.assertEqual(title_from_filename("كوب.glb"), "كوب")
        self.assertEqual(title_from_filename("--.glb"), "Scan")

    def test_zip_from_phone_is_unpacked(self) -> None:
        self.assertEqual(read_upload("obj 1.zip", _zip("18_12_2026.glb")), (".glb", b"glTF-data"))

    def test_bad_uploads_are_explained(self) -> None:
        cases = [
            ("a.txt", b"x"),
            ("a.obj", b"v 0 0 0"),
            ("a.glb", b"nope"),
            ("a.zip", b"nope"),
            ("a.zip", _zip()),
            ("a.zip", _zip("a.glb", "b.glb")),
        ]
        for name, data in cases:
            with self.subTest(name=name), self.assertRaises(BadScan):
                read_upload(name, data)

    def test_update_replaces_only_samples_nobody_edited(self) -> None:
        self.assertTrue(is_untouched_old_sample(made=100, saved=100.5, shipped=900))
        self.assertFalse(is_untouched_old_sample(made=100, saved=400, shipped=900), "edited in Blender")
        self.assertFalse(is_untouched_old_sample(made=900, saved=900, shipped=900), "already up to date")

    def test_blender_version_is_read_from_its_folder(self) -> None:
        self.assertEqual(blender_version(["license", "5.3", "blender.exe"]), (5, 3))
        self.assertGreater(blender_version(["5.10"]), blender_version(["5.3"]))
        self.assertLess(blender_version(["4.5", "python3.11.dll"]), (5, 3))
        self.assertIsNone(blender_version(["blender.exe"]))

    def test_steps_follow_the_log(self) -> None:
        log = ""
        self.assertEqual(current_step(log), 0)
        lines = ["[edit_real_scan] Object: 1", "[edit_real_scan] CNN labeled 9", "Done! isolate=1s"]
        for step, line in enumerate(lines, start=1):
            log += line + "\n"
            self.assertEqual(current_step(log), step)
        self.assertEqual(current_step(log), len(STEPS))

    def test_points_are_thinned_and_turned_y_up(self) -> None:
        n = 20_000
        ones = np.ones(n, dtype=np.uint8)
        points = np.tile([1.0, 2.0, 3.0], (n, 1))
        result = viewer_points({"fg_pts": points, "fg_region": ones, "fg_prim": ones})
        self.assertEqual(len(result["points"]), 3 * len(result["regions"]))
        self.assertLess(len(result["regions"]), n)
        self.assertEqual(result["points"][:3], [1.0, 3.0, -2.0])


if __name__ == "__main__":
    unittest.main()

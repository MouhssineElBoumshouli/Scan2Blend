"""Object isolation on synthetic point clouds: no files, no GPU, no Blender."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scan2blend.isolate import isolate_object  # noqa: E402

RNG = np.random.default_rng(1)


def _floor(half: float, n: int) -> np.ndarray:
    return np.column_stack([RNG.uniform(-half, half, (n, 2)), RNG.normal(0, 0.0005, n)])


def _cylinder(radius: float, height: float, n: int, xy=(0.0, 0.0)) -> np.ndarray:
    a = RNG.uniform(0, 2 * np.pi, n)
    return np.column_stack(
        [xy[0] + radius * np.cos(a), xy[1] + radius * np.sin(a), RNG.uniform(0, height, n)]
    )


def _bed(n: int) -> np.ndarray:
    """A block that runs off the scan's +y edge, like a bed next to the object."""
    side = np.column_stack([RNG.uniform(-0.7, 0.7, n), np.full(n, 0.35), RNG.uniform(0, 0.4, n)])
    top = np.column_stack([RNG.uniform(-0.7, 0.7, n), RNG.uniform(0.35, 0.7, n), np.full(n, 0.4)])
    return np.vstack([side, top])


class IsolateTests(unittest.TestCase):
    def test_small_bottle_wins_over_big_bed(self) -> None:
        pts = np.vstack([_floor(0.7, 200_000), _bed(60_000), _cylinder(0.04, 0.27, 10_000, (0.0, -0.1))])
        obj = isolate_object(pts)
        np.testing.assert_allclose(np.ptp(obj.points, axis=0)[:2], [0.08, 0.08], atol=0.005)
        self.assertGreater(obj.points[:, 2].max(), 0.26)

    def test_base_is_cut_by_millimetres_not_centimetres(self) -> None:
        pts = np.vstack([_floor(0.7, 200_000), _cylinder(0.04, 0.27, 10_000)])
        self.assertLess(isolate_object(pts).points[:, 2].min(), 0.006)

    def test_object_filling_the_scan_is_still_found(self) -> None:
        pts = np.vstack([_floor(0.15, 60_000), _cylinder(0.04, 0.1, 30_000)])
        self.assertLess(np.ptp(isolate_object(pts).points, axis=0)[0], 0.09)

    def test_scan_without_floor_is_kept_whole(self) -> None:
        pts = _cylinder(0.04, 0.2, 20_000)
        obj = isolate_object(pts)
        self.assertEqual(len(obj.points), len(pts))
        self.assertTrue(np.all(obj.points @ obj.plane[:3] + obj.plane[3] > obj.cut_height))


if __name__ == "__main__":
    unittest.main()

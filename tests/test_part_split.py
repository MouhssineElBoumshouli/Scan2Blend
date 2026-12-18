"""Part splitting on synthetic shapes: no files, no GPU, no Blender."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scan2blend.part_split import split_parts  # noqa: E402

RNG = np.random.default_rng(1)


def _tube(radius: float, z0: float, z1: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    a = RNG.uniform(0, 2 * np.pi, n)
    normal = np.column_stack([np.cos(a), np.sin(a), np.zeros(n)])
    return normal * radius + np.column_stack([np.zeros((n, 2)), RNG.uniform(z0, z1, n)]), normal


def _ring(r0: float, r1: float, z: float, n: int, up: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    a, r = RNG.uniform(0, 2 * np.pi, n), np.sqrt(RNG.uniform(r0**2, r1**2, n))
    return (
        np.column_stack([r * np.cos(a), r * np.sin(a), np.full(n, z)]),
        np.tile([0.0, 0.0, up], (n, 1)),
    )


def _join(*pieces: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    return np.vstack([p for p, _ in pieces]), np.vstack([n for _, n in pieces])


def _bottle() -> tuple[np.ndarray, np.ndarray]:
    """Wide body, flat shoulder, narrow cap: the cap meets the shoulder at a crease at z=2."""
    return _join(_tube(1.0, 0, 2, 7000), _ring(0.5, 1.0, 2.0, 1300), _tube(0.5, 2, 3, 1800), _ring(0, 0.5, 3.0, 450))


class PartSplitTests(unittest.TestCase):
    def test_cap_comes_off_at_the_crease_even_if_cnn_border_is_sloppy(self) -> None:
        pts, normals = _bottle()
        parts = split_parts(pts, normals, (pts[:, 2] > 2.15).astype(int))
        cap = (pts[:, 2] > 2.001) & (np.linalg.norm(pts[:, :2], axis=1) < 0.51)
        self.assertEqual(parts.max(), 2)
        self.assertGreater(np.mean((parts == 2) == cap), 0.97)

    def test_slices_of_a_smooth_body_are_not_parts(self) -> None:
        pts, normals = _tube(1.0, 0, 3, 8000)
        self.assertEqual(split_parts(pts, normals, np.floor(pts[:, 2]).astype(int)).max(), 1)

    def test_crease_the_cnn_ignored_is_not_split(self) -> None:
        pts, normals = _bottle()
        self.assertEqual(split_parts(pts, normals, np.zeros(len(pts), dtype=int)).max(), 1)

    def test_inside_floor_of_a_mug_is_not_a_part(self) -> None:
        inner, inner_n = _tube(0.9, 0.2, 2, 5000)
        pts, normals = _join(
            _tube(1.0, 0, 2, 5000),
            (inner, -inner_n),
            _ring(0.9, 1.0, 2.0, 600),
            _ring(0, 0.9, 0.2, 1500),
            _ring(0, 1, 0, 1500, -1.0),
        )
        floor = (np.abs(pts[:, 2] - 0.2) < 1e-6).astype(int)
        self.assertEqual(split_parts(pts, normals, floor).max(), 1)


if __name__ == "__main__":
    unittest.main()

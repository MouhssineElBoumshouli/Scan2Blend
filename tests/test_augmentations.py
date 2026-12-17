import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scan2blend.augmentations import (
    AugmentationConfig,
    apply_d4_symmetry,
    augment_training_sample,
)
from scan2blend.feature_extract import project_scan_multiview, voxelize_scan_input


class AugmentationTests(unittest.TestCase):
    def test_rotations_and_reflections_are_involutive_group_actions(self):
        rng = np.random.default_rng(7)
        sample = {
            "mv_input": rng.normal(size=(6, 6, 16, 16)).astype(np.float16),
            "mv_target_prim": rng.integers(0, 5, (6, 16, 16), dtype=np.uint8),
            "vox_input": rng.normal(size=(4, 12, 12, 12)).astype(np.float16),
            "vox_target_occ": rng.integers(0, 2, (12, 12, 12), dtype=np.uint8),
        }
        rotated = sample
        for _ in range(4):
            rotated = apply_d4_symmetry(rotated, rot_k=1)
        reflected = apply_d4_symmetry(apply_d4_symmetry(sample, flip_x=True), flip_x=True)
        for key in sample:
            np.testing.assert_array_equal(rotated[key], sample[key])
            np.testing.assert_array_equal(reflected[key], sample[key])

    @staticmethod
    def _cloud():
        # An asymmetric L-shaped surface patch, safely inside canonical bounds.
        pts = np.array(
            [[-0.31 + i * 0.04, -0.17, -0.09] for i in range(9)]
            + [[-0.31, -0.13 + i * 0.04, 0.13] for i in range(8)],
            dtype=np.float32,
        )
        normals = np.tile(np.array([0.3, -0.4, 0.8660254], np.float32), (len(pts), 1))
        return pts, normals

    def _assert_physical_transform(self, matrix, transform):
        pts, normals = self._cloud()
        sample = {
            "mv_input": project_scan_multiview(pts, normals, img_size=64),
            "vox_input": voxelize_scan_input(pts, normals, grid_size=32),
        }
        expected = {
            "mv_input": project_scan_multiview(transform(pts), transform(normals), img_size=64),
            "vox_input": voxelize_scan_input(transform(pts), transform(normals), grid_size=32),
        }
        actual = apply_d4_symmetry(sample, **matrix)

        # Occupancy and voxel normals are exact under index permutations.
        np.testing.assert_array_equal(actual["vox_input"][0], expected["vox_input"][0])
        occupied = expected["vox_input"][0] > 0.5
        np.testing.assert_allclose(actual["vox_input"][1:4, occupied], expected["vox_input"][1:4, occupied], atol=1e-3)
        # Pixel centers on a discretization boundary may shift by one pixel.
        for view in range(6):
            for channel in (0, 1, 2, 3, 4):
                a = actual["mv_input"][view, channel].astype(float)
                b = expected["mv_input"][view, channel].astype(float)
                self.assertGreaterEqual(np.corrcoef(a.ravel(), b.ravel())[0, 1], 0.90)
            self.assertLessEqual(np.count_nonzero(actual["mv_input"][view, 4] != expected["mv_input"][view, 4]), 64)

    def test_rotation_matches_physical_point_cloud_transform(self):
        def rotate(p):
            return np.stack((-p[:, 1], p[:, 0], p[:, 2]), axis=1)

        self._assert_physical_transform({"rot_k": 1}, rotate)

    def test_x_mirror_matches_physical_point_cloud_transform(self):
        def mirror(p):
            result = p.copy()
            result[:, 0] *= -1
            return result

        self._assert_physical_transform({"flip_x": True}, mirror)

    def test_online_noise_preserves_targets_normals_and_input_dtypes(self):
        mv = np.zeros((6, 6, 24, 24), dtype=np.float16)
        mv[:, 0] = 0.5
        mv[:, 3] = 1.0
        mv[:, 4] = 1.0
        vox = np.zeros((4, 16, 16, 16), dtype=np.float16)
        vox[0, 3:13, 3:13, 3:13] = 1
        vox[3, 3:13, 3:13, 3:13] = 1
        occ = np.zeros((16, 16, 16), dtype=np.uint8)
        occ[2:14, 2:14, 2:14] = 1
        sample = {
            "mv_input": mv,
            "vox_input": vox,
            "mv_target_prim": np.ones((6, 24, 24), dtype=np.uint8),
            "vox_target_occ": occ,
            "vox_target_prim": occ * 3,
        }
        cfg = AugmentationConfig(
            depth_noise_std=0.02,
            normal_noise_std=0.2,
            cutout_2d_prob=1.0,
            cutout_2d_max_holes=2,
            cutout_3d_prob=1.0,
            cutout_3d_max_boxes=2,
            drop_bottom_view_prob=1.0,
            drop_random_side_view_prob=1.0,
        )
        out = augment_training_sample(sample, rng=np.random.default_rng(11), cfg=cfg)
        for key in ("mv_target_prim", "vox_target_occ", "vox_target_prim"):
            self.assertEqual(out[key].dtype, sample[key].dtype)
        self.assertEqual(int(out["vox_target_occ"].sum()), int(occ.sum()))
        np.testing.assert_array_equal(out["vox_target_prim"] > 0, out["vox_target_occ"] > 0)
        self.assertEqual(out["mv_input"].dtype, np.float16)
        self.assertEqual(out["vox_input"].dtype, np.float16)

        mv_out = out["mv_input"].astype(np.float32)
        mv_valid = mv_out[:, 4] > 0.5
        mv_norm = np.linalg.norm(mv_out[:, 1:4], axis=1)
        np.testing.assert_allclose(mv_norm[mv_valid], 1.0, atol=2e-3)
        vox_out = out["vox_input"].astype(np.float32)
        vox_occ = vox_out[0] > 0.5
        vox_norm = np.linalg.norm(vox_out[1:4], axis=0)
        np.testing.assert_allclose(vox_norm[vox_occ], 1.0, atol=2e-3)


if __name__ == "__main__":
    unittest.main()

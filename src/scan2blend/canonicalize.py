"""Scan Preprocessing & Pose/Scale Canonicalization (Open3D + NumPy).

Used identically for BOTH synthetic training scans (Phase 2) and real smartphone
scans from Polycam / KIRI Engine / LiDAR (Phase 4).

Pipeline:
1. Optional RANSAC tabletop plane detection & removal (aligns table normal -> +Z).
2. Statistical outlier filtering to drop stray floating scan specks.
3. Metric bounding-box centering & isotropic normalization into [-0.45, +0.45]^3
   while returning the exact invertible `CanonicalTransform` so CNN predictions
   convert right back to real-world millimeters.
4. Deterministic XY PCA yaw alignment (resolved via 3rd-moment skewness).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import open3d as o3d


@dataclass
class CanonicalTransform:
    """Invertible rigid + uniform-scale transform mapping world mm -> canonical [-0.45, 0.45]^3."""

    rotation_3x3: list[list[float]]  # world -> upright & yaw-aligned
    center_mm: list[float]  # object center in rotated mm frame
    scale_mm: float  # isotropic extent in mm (mapped to 0.90 canonical units)
    canonical_extent: float = 0.90

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def apply_points(self, pts_mm: np.ndarray) -> np.ndarray:
        """Map world-mm points (N, 3) into canonical [-0.45, +0.45]^3."""
        R = np.asarray(self.rotation_3x3, dtype=np.float64)
        c = np.asarray(self.center_mm, dtype=np.float64)
        rotated = pts_mm @ R.T
        return (rotated - c) * (self.canonical_extent / max(self.scale_mm, 1e-6))

    def apply_normals(self, normals: np.ndarray) -> np.ndarray:
        """Rotate world surface normals (N, 3) into canonical frame."""
        R = np.asarray(self.rotation_3x3, dtype=np.float64)
        rot_n = normals @ R.T
        norms = np.linalg.norm(rot_n, axis=1, keepdims=True)
        return rot_n / np.maximum(norms, 1e-8)

    def inverse_points(self, pts_canon: np.ndarray) -> np.ndarray:
        """Map canonical points (N, 3) back to world millimeters."""
        R = np.asarray(self.rotation_3x3, dtype=np.float64)
        c = np.asarray(self.center_mm, dtype=np.float64)
        unscaled = pts_canon * (self.scale_mm / self.canonical_extent) + c
        return unscaled @ R


def _rotation_aligning_vectors(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Rodrigues rotation matrix mapping unit vector `src` onto unit vector `dst`."""
    a = src / max(np.linalg.norm(src), 1e-12)
    b = dst / max(np.linalg.norm(dst), 1e-12)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    s = float(np.linalg.norm(v))
    if s < 1e-8:
        if c > 0.0:
            return np.eye(3, dtype=np.float64)
        # 180-degree flip around an orthogonal axis
        ortho = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        axis = np.cross(a, ortho)
        axis /= np.linalg.norm(axis)
        return 2.0 * np.outer(axis, axis) - np.eye(3, dtype=np.float64)
    vx = np.array(
        [[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + vx + (vx @ vx) * ((1.0 - c) / (s * s))


def canonicalize_point_cloud(
    points_mm: np.ndarray,
    *,
    remove_table: bool = True,
    align_xy_pca: bool = True,
    table_dist_mm: float = 2.0,
    estimate_scan_normals: bool = True,
) -> tuple[np.ndarray, np.ndarray, CanonicalTransform, np.ndarray]:
    """Clean, level, and normalize a raw 3D scan point cloud.

    Returns:
        canon_pts: (M, 3) float32 canonicalized points in [-0.45, 0.45]^3
        canon_normals: (M, 3) float32 outward-oriented scan normals estimated from the scan
        transform: invertible CanonicalTransform (world mm <-> canonical)
        kept_indices: (M,) int64 indices into the input `points_mm`
    """
    pts = np.asarray(points_mm, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 32:
        raise ValueError(f"Expected (N>=32, 3) point cloud, got shape {pts.shape}")

    kept = np.arange(len(pts), dtype=np.int64)
    R_upright = np.eye(3, dtype=np.float64)

    # 1. RANSAC tabletop plane detection & removal restricted to lower 35% of scan
    #    (prevents RANSAC from locking onto a large flat top face of a box!)
    if remove_table and len(pts) >= 120:
        z_cut = float(np.percentile(pts[:, 2], 35.0))
        low_mask = pts[:, 2] <= z_cut + table_dist_mm * 2.0
        low_pts = pts[low_mask]
        if len(low_pts) >= 60:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(low_pts)
            plane_model, inliers = pcd.segment_plane(
                distance_threshold=table_dist_mm,
                ransac_n=3,
                num_iterations=400,
            )
            if len(inliers) >= max(40, int(0.10 * len(low_pts))):
                a, b, c, d = plane_model
                normal = np.array([a, b, c], dtype=np.float64)
                n_len = max(float(np.linalg.norm(normal)), 1e-12)
                normal /= n_len
                d /= n_len
                # Orient normal upward (+Z)
                if normal[2] < 0.0:
                    normal = -normal
                    d = -d
                all_signed = pts @ normal + d
                # Confirm it is a bottom tabletop: >85% of all points lie on or above it
                if normal[2] > 0.80 and float(np.mean(all_signed > -table_dist_mm * 1.5)) > 0.85:
                    R_upright = _rotation_aligning_vectors(normal, np.array([0.0, 0.0, 1.0]))
                    above_mask = all_signed > table_dist_mm * 1.2
                    if int(np.sum(above_mask)) >= 64:
                        pts = pts[above_mask]
                        kept = kept[above_mask]

    # 2. Statistical outlier removal
    if len(pts) >= 80:
        pcd_clean = o3d.geometry.PointCloud()
        pcd_clean.points = o3d.utility.Vector3dVector(pts)
        _, ind = pcd_clean.remove_statistical_outlier(nb_neighbors=16, std_ratio=2.4)
        if len(ind) >= 48:
            ind_arr = np.asarray(ind, dtype=np.int64)
            pts = pts[ind_arr]
            kept = kept[ind_arr]

    # 3. Rotate upright + optional deterministic XY PCA yaw alignment
    pts_up = pts @ R_upright.T
    R_yaw = np.eye(3, dtype=np.float64)
    if align_xy_pca and len(pts_up) >= 32:
        xy = pts_up[:, :2]
        xy_centered = xy - xy.mean(axis=0, keepdims=True)
        cov = (xy_centered.T @ xy_centered) / max(len(xy_centered), 1)
        eigvals, eigvecs = np.linalg.eigh(cov)
        # Principal axis with largest variance
        major = eigvecs[:, 1]
        # Deterministic sign resolution via 3rd moment (avoids random 180 deg flips)
        proj = xy_centered @ major
        if float(np.mean(proj**3)) < 0.0:
            major = -major
        yaw = float(np.arctan2(major[1], major[0]))
        cy, sy = np.cos(-yaw), np.sin(-yaw)
        R_yaw = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)

    R_total = R_yaw @ R_upright
    pts_rot = pts @ R_total.T

    # 4. Bounding-box center & uniform metric scale
    pmin = pts_rot.min(axis=0)
    pmax = pts_rot.max(axis=0)
    center_mm = 0.5 * (pmin + pmax)
    extents = pmax - pmin
    scale_mm = float(max(extents.max(), 1e-3))

    xform = CanonicalTransform(
        rotation_3x3=R_total.tolist(),
        center_mm=center_mm.tolist(),
        scale_mm=scale_mm,
        canonical_extent=0.90,
    )
    canon_pts = xform.apply_points(pts).astype(np.float32)

    # 5. Estimate outward normals directly from the canonicalized scan (never peeking at GT!)
    if estimate_scan_normals:
        pcd_c = o3d.geometry.PointCloud()
        pcd_c.points = o3d.utility.Vector3dVector(canon_pts.astype(np.float64))
        pcd_c.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.06, max_nn=24)
        )
        # Orient normals outward away from centroid (reliable for upper-hemisphere tabletop scans)
        raw_n = np.asarray(pcd_c.normals, dtype=np.float64)
        outward_dir = canon_pts.astype(np.float64) - np.array([[0.0, 0.0, -0.15]])
        flip = np.sum(raw_n * outward_dir, axis=1) < 0.0
        raw_n[flip] *= -1.0
        canon_normals = raw_n.astype(np.float32)
    else:
        canon_normals = np.zeros_like(canon_pts, dtype=np.float32)

    return canon_pts, canon_normals, xform, kept

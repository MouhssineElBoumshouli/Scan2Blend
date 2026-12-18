"""Find the scanned object in a room-scale scan: points in, object points + floor plane out.

Two passes, because a small object in a big room needs both:
  1. Coarse: find the floor/table over the whole scan and pick the object cluster.
  2. Fine: re-fit the floor right around that object, so the cut sits millimetres
     (not centimetres) above it and the object keeps its base.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import open3d as o3d

COARSE_POINTS = 40_000
MIN_PLANE_INLIER_RATIO = 0.28
MIN_PLANE_UPRIGHTNESS = 0.75
MIN_CLUSTER_POINTS = 100
MAX_BELOW_FLOOR = 0.03
MAX_FLOOR_COVERED = 0.25


@dataclass(frozen=True)
class IsolatedObject:
    points: np.ndarray  # (M, 3) float32
    plane: np.ndarray  # (4,) float32, unit normal pointing up
    cut_height: float  # keep only what is further than this above `plane`
    match_radius: float  # a mesh vertex this close to `points` belongs to the object


def _cloud(pts: np.ndarray) -> o3d.geometry.PointCloud:
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts.astype(np.float64)))


def _subsample(pts: np.ndarray, count: int) -> np.ndarray:
    if len(pts) <= count:
        return pts
    return pts[np.random.default_rng(0).choice(len(pts), count, replace=False)]


def _fit_floor(pts: np.ndarray, threshold: float) -> tuple[np.ndarray, float] | None:
    """Return (upward plane, inlier ratio), or None if the dominant plane is not horizontal."""
    o3d.utility.random.seed(0)
    model, inliers = _cloud(pts).segment_plane(threshold, ransac_n=3, num_iterations=1000)
    plane = np.asarray(model, dtype=np.float64)
    plane /= max(float(np.linalg.norm(plane[:3])), 1e-12)
    if plane[2] < 0.0:
        plane = -plane
    if plane[2] < MIN_PLANE_UPRIGHTNESS:
        return None
    return plane, len(inliers) / len(pts)


def _height(pts: np.ndarray, plane: np.ndarray) -> np.ndarray:
    return pts @ plane[:3] + plane[3]


def _is_real_floor(pts: np.ndarray, plane: np.ndarray, threshold: float) -> bool:
    """Tell a floor from a flat object, such as a tray scanned with the room already removed.

    A floor has nothing under it and mostly open air above it. A tray has both its
    underside and its top.
    """
    height = _height(pts, plane)
    if np.mean(height < -1.5 * threshold) > MAX_BELOW_FLOOR:
        return False
    cell = 0.02 * float(np.linalg.norm(np.ptp(pts, axis=0)))
    cells = np.floor(pts[:, :2] / cell).astype(np.int64)
    floor = {tuple(c) for c in cells[np.abs(height) <= threshold]}
    other = {tuple(c) for c in cells[height > 1.5 * threshold]}
    return len(floor & other) / max(len(floor), 1) <= MAX_FLOOR_COVERED


def _clusters(pts: np.ndarray, eps: float, min_points: int) -> list[np.ndarray]:
    labels = np.asarray(_cloud(pts).cluster_dbscan(eps=eps, min_points=min_points))
    return [pts[labels == label] for label in range(labels.max() + 1)]


def pick_object_cluster(clusters: list[np.ndarray], scan_pts: np.ndarray) -> np.ndarray:
    """Pick the most central cluster, preferring ones that do not run off the scan's edge.

    Furniture and walls are cut off by the scan boundary; the thing someone walked
    around is whole. Size is no guide: a bottle is about 1% of a scanned bedroom.
    """
    lo, hi = scan_pts[:, :2].min(axis=0), scan_pts[:, :2].max(axis=0)
    margin = 0.02 * float(np.linalg.norm(hi - lo))
    whole = [
        c for c in clusters
        if np.all(c[:, :2].min(axis=0) > lo + margin) and np.all(c[:, :2].max(axis=0) < hi - margin)
    ]
    center = (lo + hi) / 2
    return min(
        whole or clusters,
        key=lambda c: float(np.linalg.norm((c[:, :2].min(axis=0) + c[:, :2].max(axis=0)) / 2 - center)),
    )


def whole_scan(pts: np.ndarray) -> IsolatedObject:
    """Treat everything as the object (no floor found, or removal switched off)."""
    diag = float(np.linalg.norm(np.ptp(pts, axis=0)))
    plane_below_everything = np.array([0.0, 0.0, 1.0, diag - float(pts[:, 2].min())], dtype=np.float32)
    kept = _subsample(pts, COARSE_POINTS).astype(np.float32)
    return IsolatedObject(kept, plane_below_everything, 0.0, max(diag * 0.04, 0.01))


def _refine(pts: np.ndarray, coarse: np.ndarray, plane: np.ndarray, coarse_cut: float) -> IsolatedObject:
    lo, hi = coarse.min(axis=0), coarse.max(axis=0)
    size = float(np.linalg.norm(hi - lo))
    near = np.all((pts[:, :2] > lo[:2] - 0.5 * size) & (pts[:, :2] < hi[:2] + 0.5 * size), axis=1)
    local = pts[near]

    floor = local[np.abs(_height(local, plane)) < coarse_cut]
    cut = coarse_cut
    fitted = _fit_floor(floor, max(size * 0.01, coarse_cut * 0.1)) if len(floor) >= 300 else None
    if fitted is not None:
        plane = fitted[0]
        residual = np.abs(_height(floor, plane))
        cut = float(np.clip(4.0 * np.median(residual), size * 0.01, coarse_cut))

    above = _subsample(local[_height(local, plane) > cut], 2 * COARSE_POINTS)
    parts = _clusters(above, eps=size * 0.03, min_points=10)
    if parts:
        # The refined object is the cluster that overlaps the coarse one.
        tree = o3d.geometry.KDTreeFlann(_cloud(_subsample(coarse, 2000)))
        def overlap(part: np.ndarray) -> int:
            sample = _subsample(part, 500)
            hits = sum(tree.search_radius_vector_3d(p.astype(np.float64), size * 0.03)[0] > 0 for p in sample)
            return hits * len(part) // len(sample)
        above = max(parts, key=overlap)
    return IsolatedObject(
        _subsample(above, COARSE_POINTS).astype(np.float32), plane.astype(np.float32), cut, size * 0.03
    )


def isolate_object(pts: np.ndarray) -> IsolatedObject:
    """Separate the scanned object from the floor/table and everything else in the room."""
    if len(pts) < 300:
        return whole_scan(pts)
    coarse_pts = _subsample(pts, COARSE_POINTS)
    diag = float(np.linalg.norm(np.ptp(coarse_pts, axis=0)))
    threshold = diag * 0.012
    fitted = _fit_floor(coarse_pts, threshold)
    if fitted is None or fitted[1] < MIN_PLANE_INLIER_RATIO:
        return whole_scan(pts)
    plane, _ = fitted
    if not _is_real_floor(coarse_pts, plane, threshold):
        return whole_scan(pts)
    cut = threshold * 1.05
    above = coarse_pts[_height(coarse_pts, plane) > cut]
    clusters = [
        c for c in _clusters(above, eps=diag * 0.022, min_points=15) if len(c) >= MIN_CLUSTER_POINTS
    ] if len(above) else []
    if not clusters:
        return whole_scan(pts)
    return _refine(pts, pick_object_cluster(clusters, coarse_pts), plane, cut)

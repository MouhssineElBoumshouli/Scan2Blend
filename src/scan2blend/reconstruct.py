"""Post-CNN Geometric Fitter: Converts CNN Voxel/Multi-View Predictions -> AssemblySpec JSON.

Bridges neural predictions into genuinely editable parametric Blender 5.3 models:
1. Extracts predicted solid voxels (`occ_prob > 0.5`) and converts them back to
   real-world millimeters via `CanonicalTransform.inverse_points`.
2. Clusters voxels into individual part instances using the CNN's 16-D
   discriminative embeddings + 3D spatial connected components.
3. Fits analytic parametric primitives (`box`, `cylinder`, `cone`, `sphere`,
   optional hollow `shell_t`, and subtractive `cutout_bore` cutters) or clean
   `freeform` meshes for organic sub-parts.
4. Emits a validated `AssemblySpec` JSON ready for `build_blend.py` and `sculta`.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.ndimage import label as cc_label
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist

from .assembly_generator import PALETTE
from .canonicalize import CanonicalTransform
from .scan_simulator import CLASS_TO_PRIMITIVE, PRIMITIVE_TO_CLASS
from .schema import AssemblySpec, CutterSpec, MaterialSpec, PartSpec, Transform3D


def _voxel_indices_to_canon(indices: np.ndarray, grid_size: int) -> np.ndarray:
    """Convert integer voxel indices `(N, 3)` to canonical voxel centers in `[-0.5, 0.5]^3`."""
    return (indices.astype(np.float64) + 0.5) / float(grid_size) - 0.5


def _cluster_embeddings_meanshift_lite(
    embeddings: np.ndarray,
    *,
    bandwidth: float = 1.2,
    max_clusters: int = 8,
    min_cluster_size: int = 25,
) -> np.ndarray:
    """Fast greedy prototype clustering in 16-D discriminative embedding space.

    Matches `discriminative_instance_loss` (intra-part variance <= 0.5, inter-part
    separation >= 3.6) without requiring scikit-learn.
    """
    n = len(embeddings)
    if n == 0:
        return np.zeros(0, dtype=np.int32)

    # Subsample seeds deterministically for speed
    step = max(1, n // 400)
    seed_pts = embeddings[::step]
    centers: list[np.ndarray] = []

    for pt in seed_pts:
        if not centers:
            centers.append(pt.copy())
            continue
        dists = np.linalg.norm(np.stack(centers, axis=0) - pt[None, :], axis=1)
        nearest = int(np.argmin(dists))
        if dists[nearest] > bandwidth and len(centers) < max_clusters:
            centers.append(pt.copy())

    # 3 iterations of k-means-style centroid refinement
    c_arr = np.stack(centers, axis=0)
    for _ in range(3):
        dmat = cdist(embeddings, c_arr)
        labels = np.argmin(dmat, axis=1)
        new_centers = []
        for k in range(len(c_arr)):
            mask = labels == k
            if np.sum(mask) >= min_cluster_size:
                new_centers.append(embeddings[mask].mean(axis=0))
        if not new_centers:
            return np.zeros(n, dtype=np.int32)
        c_arr = np.stack(new_centers, axis=0)

    dmat = cdist(embeddings, c_arr)
    return np.argmin(dmat, axis=1).astype(np.int32)


def _detect_hollow_open_top(
    pts_local: np.ndarray,
    outer_x: float,
    outer_y: float,
    outer_z: float,
    raw_local_pts: np.ndarray | None = None,
) -> float:
    """Detect whether a box or cylinder has an open-top hollow interior -> estimate `shell_t`.

    Prefers checking the raw observed scan points near the top cap (a real glass,
    mug, or tray has a ring of rim points and an empty center at the top, whereas
    a solid block has points covering the top center).
    """
    if outer_z < 24.0 or min(outer_x, outer_y) < 30.0:
        return 0.0

    is_hollow = False
    if raw_local_pts is not None and len(raw_local_pts) >= 80:
        # Check points near the top 15% of the part
        top_band = raw_local_pts[raw_local_pts[:, 2] >= outer_z * 0.32]
        if len(top_band) >= 20:
            r_norm = np.sqrt(
                (top_band[:, 0] / max(outer_x * 0.5, 1e-3)) ** 2
                + (top_band[:, 1] / max(outer_y * 0.5, 1e-3)) ** 2
            )
            center_ratio = float(np.mean(r_norm < 0.52))
            rim_ratio = float(np.mean(r_norm >= 0.72))
            if center_ratio < 0.14 and rim_ratio > 0.45:
                is_hollow = True

    if not is_hollow:
        in_xy = (np.abs(pts_local[:, 0]) < outer_x * 0.22) & (np.abs(pts_local[:, 1]) < outer_y * 0.22)
        in_top_z = (pts_local[:, 2] > -outer_z * 0.15) & (pts_local[:, 2] < outer_z * 0.45)
        if float(np.mean(in_xy & in_top_z)) < 0.03:
            is_hollow = True

    if is_hollow:
        min_wall = max(2.5, min(outer_x, outer_y) * 0.035)
        max_wall = min(outer_x, outer_y) * 0.08
        return round(0.5 * (min_wall + max_wall), 2)
    return 0.0


def _fit_box(
    pts_mm: np.ndarray,
    part_id: str,
    mat: MaterialSpec,
    raw_pts_mm: np.ndarray | None = None,
) -> PartSpec:
    center = pts_mm.mean(axis=0)
    centered = pts_mm - center
    # XY PCA orientation
    xy = centered[:, :2]
    cov = (xy.T @ xy) / max(len(xy), 1)
    _, eigvecs = np.linalg.eigh(cov)
    major = eigvecs[:, 1]
    yaw_rad = float(math.atan2(major[1], major[0]))
    cy, sy = math.cos(-yaw_rad), math.sin(-yaw_rad)
    R_inv = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    local = centered @ R_inv.T

    lo = np.percentile(local, 2, axis=0)
    hi = np.percentile(local, 98, axis=0)
    size = np.maximum(hi - lo, 6.0)
    local_mid = 0.5 * (lo + hi)
    world_center = center + local_mid @ R_inv

    raw_local = None
    if raw_pts_mm is not None and len(raw_pts_mm) > 0:
        rl = (raw_pts_mm - world_center) @ R_inv.T
        in_box = (
            (np.abs(rl[:, 0]) <= size[0] * 0.6)
            & (np.abs(rl[:, 1]) <= size[1] * 0.6)
            & (np.abs(rl[:, 2]) <= size[2] * 0.6)
        )
        raw_local = rl[in_box]

    shell_t = _detect_hollow_open_top(
        local - local_mid, float(size[0]), float(size[1]), float(size[2]), raw_local
    )
    return PartSpec(
        id=part_id,
        primitive="box",
        semantic_role="reconstructed_box",
        transform=Transform3D(
            center_mm=tuple(round(float(v), 2) for v in world_center),
            rotation_deg=(0.0, 0.0, round(math.degrees(yaw_rad), 2)),
        ),
        params={
            "sx": round(float(size[0]), 2),
            "sy": round(float(size[1]), 2),
            "sz": round(float(size[2]), 2),
            "bevel_w": 0.0,
            "shell_t": shell_t,
        },
        material=mat,
    )


def _axis_to_frame_and_euler(axis: np.ndarray) -> tuple[np.ndarray, tuple[float, float, float]]:
    """Convert a 3D cylinder axis unit vector into a local->world frame `R` and extrinsic XYZ Euler degrees.

    `R` satisfies `R @ [0, 0, 1] == u` (canonicalized upper-hemisphere axis) and matches
    both Blender's `Euler((rx, ry, rz), "XYZ")` and `Rotation.from_euler("xyz", ...)`.
    """
    u = np.asarray(axis, dtype=np.float64)
    norm = float(np.linalg.norm(u))
    if norm < 1e-9:
        u = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    else:
        u = u / norm

    # Canonicalize sign (cylinder is symmetric under u -> -u): prefer +Z, then +X, then +Y
    if u[2] < -1e-6 or (
        abs(u[2]) <= 1e-6 and (u[0] < -1e-6 or (abs(u[0]) <= 1e-6 and u[1] < 0.0))
    ):
        u = -u

    # Snap tiny numerical jitter near exact +Z to clean vertical (0, 0, 0)
    if u[2] >= 0.9995:
        return np.eye(3, dtype=np.float64), (0.0, 0.0, 0.0)

    ry_rad = math.acos(float(np.clip(u[2], -1.0, 1.0)))
    xy_norm = math.hypot(float(u[0]), float(u[1]))
    rz_rad = math.atan2(float(u[1]), float(u[0])) if xy_norm > 1e-7 else 0.0

    cy, sy = math.cos(ry_rad), math.sin(ry_rad)
    cz, sz = math.cos(rz_rad), math.sin(rz_rad)
    # Extrinsic XYZ with rx=0: R = Rz(rz) @ Ry(ry)
    R = np.array(
        [
            [cy * cz, -sz, sy * cz],
            [cy * sz, cz, sy * sz],
            [-sy, 0.0, cy],
        ],
        dtype=np.float64,
    )
    rot_deg = (0.0, round(math.degrees(ry_rad), 2), round(math.degrees(rz_rad), 2))
    return R, rot_deg


def _cylinder_axis_score(centered: np.ndarray, axis: np.ndarray, n_bins: int = 16) -> float:
    """Score how tightly a cylinder along `axis` fits `centered` (lower is better).

    Combines angular silhouette circularity with enclosing cylinder volume tightness,
    which has a unique minimum at the true axis across elongated, flat, and isotropic
    (`H ~= sqrt(3) * R`) cylinders.
    """
    R, _ = _axis_to_frame_and_euler(axis)
    local = centered @ R
    xy = local[:, :2]
    xy = xy - 0.5 * (xy.min(axis=0) + xy.max(axis=0))
    r = np.linalg.norm(xy, axis=1)
    r_outer = float(np.percentile(r, 98))
    if r_outer < 1e-6:
        return 1e6

    angles = np.arctan2(xy[:, 1], xy[:, 0])
    bin_ids = np.floor((angles + math.pi) / (2.0 * math.pi) * n_bins).astype(np.int32) % n_bins
    r_bins: list[float] = []
    for k in range(n_bins):
        sel = bin_ids == k
        if np.any(sel):
            r_bins.append(float(np.percentile(r[sel], 99)))
    if len(r_bins) < 4:
        return 1e6

    arr = np.asarray(r_bins, dtype=np.float64)
    cv = float(np.std(arr) / max(float(np.mean(arr)), 1e-6))
    empty_penalty = 0.25 * (n_bins - len(r_bins)) / float(n_bins)

    h = local[:, 2]
    h_span = max(float(np.percentile(h, 99) - np.percentile(h, 1)), 1e-6)
    rms_r = max(math.sqrt(float(np.mean(np.sum(centered**2, axis=1)))), 1e-6)
    vol_ratio = (r_outer * r_outer * h_span) / (rms_r**3)
    return cv + empty_penalty + 0.35 * math.log(max(vol_ratio, 1e-9))


def _estimate_cylinder_axis(centered: np.ndarray) -> np.ndarray:
    """Estimate a cylinder's 3D symmetry axis without restricting it to world X/Y/Z."""
    if len(centered) < 6:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)

    cov = (centered.T @ centered) / float(len(centered))
    evals, evecs = np.linalg.eigh(cov)  # ascending: evals[0] <= evals[1] <= evals[2]

    candidates: list[np.ndarray] = [
        evecs[:, 0],
        evecs[:, 1],
        evecs[:, 2],
        np.array([0.0, 0.0, 1.0], dtype=np.float64),
    ]

    # When inertia is near-isotropic (e.g. H ~= sqrt(3)*R), PCA eigenvectors can rotate
    # away from the true axis; probe a compact hemisphere grid and refine locally.
    has_clear_elongated = evals[2] > 1.35 * max(evals[1], 1e-9) and evals[1] < 1.25 * max(evals[0], 1e-9)
    has_clear_flat = evals[1] > 1.35 * max(evals[0], 1e-9) and evals[2] < 1.25 * max(evals[1], 1e-9)
    near_isotropic = not (has_clear_elongated or has_clear_flat)

    if near_isotropic:
        for az_deg in range(0, 180, 15):
            az = math.radians(az_deg)
            candidates.append(np.array([math.cos(az), math.sin(az), 0.0], dtype=np.float64))
        for polar_deg in (30, 60):
            sp, cp = math.sin(math.radians(polar_deg)), math.cos(math.radians(polar_deg))
            for az_deg in range(0, 360, 45):
                az = math.radians(az_deg)
                candidates.append(np.array([sp * math.cos(az), sp * math.sin(az), cp], dtype=np.float64))

    best_axis = candidates[0]
    best_score = _cylinder_axis_score(centered, best_axis)
    for cand in candidates[1:]:
        score = _cylinder_axis_score(centered, cand)
        if score < best_score:
            best_score = score
            best_axis = cand

    if near_isotropic:
        # Multi-scale local angular refinement around the winning coarse direction
        _, (_, ry_deg, rz_deg) = _axis_to_frame_and_euler(best_axis)
        for step_deg in (8.0, 3.0, 1.0):
            for d_ry in (-step_deg, 0.0, step_deg):
                for d_rz in (-step_deg, 0.0, step_deg):
                    if d_ry == 0.0 and d_rz == 0.0:
                        continue
                    ry_try = math.radians(max(0.0, min(90.0, ry_deg + d_ry)))
                    rz_try = math.radians(rz_deg + d_rz)
                    cand = np.array(
                        [math.sin(ry_try) * math.cos(rz_try), math.sin(ry_try) * math.sin(rz_try), math.cos(ry_try)],
                        dtype=np.float64,
                    )
                    score = _cylinder_axis_score(centered, cand)
                    if score < best_score:
                        best_score = score
                        best_axis = cand
            _, (_, ry_deg, rz_deg) = _axis_to_frame_and_euler(best_axis)

    return best_axis


def _fit_cylinder(
    pts_mm: np.ndarray,
    part_id: str,
    mat: MaterialSpec,
    raw_pts_mm: np.ndarray | None = None,
) -> PartSpec:
    center = pts_mm.mean(axis=0)
    centered = pts_mm - center

    # Estimate cylinder axis in full 3D and fit in its local frame
    axis = _estimate_cylinder_axis(centered)
    R, rot_deg = _axis_to_frame_and_euler(axis)
    local = centered @ R
    r_coords = local[:, :2]
    h_coords = local[:, 2]

    # Refine circle center & radius with bounded nonlinear least squares on outer shell points
    radii_init = np.linalg.norm(r_coords, axis=1)
    outer_mask = radii_init >= np.percentile(radii_init, 65)
    outer_xy = r_coords[outer_mask] if np.sum(outer_mask) >= 12 else r_coords
    r0 = max(float(np.percentile(radii_init, 95)), 4.0)

    def _res(params: np.ndarray) -> np.ndarray:
        cx, cy, rad = params
        return np.sqrt((outer_xy[:, 0] - cx) ** 2 + (outer_xy[:, 1] - cy) ** 2) - rad

    fit = least_squares(
        _res,
        x0=np.array([0.0, 0.0, r0]),
        bounds=([-r0 * 0.3, -r0 * 0.3, 3.0], [r0 * 0.3, r0 * 0.3, r0 * 1.5]),
        max_nfev=40,
    )
    radius = max(4.0, float(fit.x[2]))
    h_lo, h_hi = float(np.percentile(h_coords, 2)), float(np.percentile(h_coords, 98))
    height = max(6.0, h_hi - h_lo)
    h_mid = 0.5 * (h_lo + h_hi)

    local_offset = np.array([float(fit.x[0]), float(fit.x[1]), h_mid], dtype=np.float64)
    world_center = center + local_offset @ R.T

    shell_t = 0.0
    if abs(float(R[2, 2])) >= 0.94:
        raw_local = None
        if raw_pts_mm is not None and len(raw_pts_mm) > 0:
            rl = (raw_pts_mm - world_center) @ R
            in_cyl = (np.linalg.norm(rl[:, :2], axis=1) <= radius * 1.25) & (np.abs(rl[:, 2]) <= height * 0.6)
            raw_local = rl[in_cyl]
        shell_t = _detect_hollow_open_top(
            local - local_offset, radius * 2.0, radius * 2.0, height, raw_local
        )

    return PartSpec(
        id=part_id,
        primitive="cylinder",
        semantic_role="reconstructed_cylinder",
        transform=Transform3D(
            center_mm=tuple(round(float(v), 2) for v in world_center),
            rotation_deg=rot_deg,
        ),
        params={
            "radius": round(radius, 2),
            "height": round(height, 2),
            "bevel_w": 0.0,
            "shell_t": shell_t,
        },
        material=mat,
    )


def _fit_cone(pts_mm: np.ndarray, part_id: str, mat: MaterialSpec) -> PartSpec:
    center = pts_mm.mean(axis=0)
    centered = pts_mm - center
    z_lo, z_hi = float(np.percentile(centered[:, 2], 2)), float(np.percentile(centered[:, 2], 98))
    height = max(8.0, z_hi - z_lo)
    z_mid = 0.5 * (z_lo + z_hi)

    # Fit radius linearly along Z in 5 horizontal slices
    edges = np.linspace(z_lo, z_hi, 6)
    zs, rs = [], []
    for i in range(5):
        sl = centered[(centered[:, 2] >= edges[i]) & (centered[:, 2] <= edges[i + 1])]
        if len(sl) >= 6:
            zs.append(0.5 * (edges[i] + edges[i + 1]))
            rs.append(float(np.percentile(np.linalg.norm(sl[:, :2], axis=1), 92)))
    if len(zs) >= 2:
        slope, intercept = np.polyfit(zs, rs, 1)
        r_bottom = max(2.0, float(slope * z_lo + intercept))
        r_top = max(1.0, float(slope * z_hi + intercept))
    else:
        r_med = max(4.0, float(np.percentile(np.linalg.norm(centered[:, :2], axis=1), 92)))
        r_bottom, r_top = r_med, r_med * 0.45

    world_center = np.array([center[0], center[1], center[2] + z_mid])
    return PartSpec(
        id=part_id,
        primitive="cone",
        semantic_role="reconstructed_cone",
        transform=Transform3D(center_mm=tuple(round(float(v), 2) for v in world_center)),
        params={
            "r_bottom": round(r_bottom, 2),
            "r_top": round(r_top, 2),
            "height": round(height, 2),
        },
        material=mat,
    )


def _fit_sphere(pts_mm: np.ndarray, part_id: str, mat: MaterialSpec) -> PartSpec:
    lo = np.percentile(pts_mm, 2, axis=0)
    hi = np.percentile(pts_mm, 98, axis=0)
    world_center = 0.5 * (lo + hi)
    half_ext = np.maximum(0.5 * (hi - lo), 4.0)
    base_r = float(np.mean(half_ext))
    return PartSpec(
        id=part_id,
        primitive="sphere",
        semantic_role="reconstructed_sphere",
        transform=Transform3D(center_mm=tuple(round(float(v), 2) for v in world_center)),
        params={
            "radius": round(base_r, 2),
            "scale_x": round(float(half_ext[0] / base_r), 3),
            "scale_y": round(float(half_ext[1] / base_r), 3),
            "scale_z": round(float(half_ext[2] / base_r), 3),
        },
        material=mat,
    )


def _fit_freeform(
    pts_mm: np.ndarray,
    part_id: str,
    mat: MaterialSpec,
    freeform_dir: Path,
) -> PartSpec:
    """Export an organic/curved sub-part cluster as a clean local OBJ for Blender Subsurf + Lattice."""
    center = pts_mm.mean(axis=0)
    local_pts = pts_mm - center

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(local_pts.astype(np.float64))
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=12.0, max_nn=20))
    pcd.orient_normals_consistent_tangent_plane(10)

    try:
        mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=6)
        dens = np.asarray(densities)
        mesh.remove_vertices_by_mask(dens < np.quantile(dens, 0.08))
        mesh = mesh.filter_smooth_taubin(number_of_iterations=6)
    except Exception:
        mesh, _ = pcd.compute_convex_hull()

    freeform_dir.mkdir(parents=True, exist_ok=True)
    obj_path = freeform_dir / f"{part_id}.obj"
    o3d.io.write_triangle_mesh(str(obj_path), mesh)

    return PartSpec(
        id=part_id,
        primitive="freeform",
        semantic_role="reconstructed_organic",
        transform=Transform3D(center_mm=tuple(round(float(v), 2) for v in center)),
        params={},
        mesh_path=f"parts/{part_id}.obj",
        material=mat,
    )


def _fit_cutter(
    pts_mm: np.ndarray,
    cutter_id: str,
    target_part: PartSpec,
) -> CutterSpec:
    center = pts_mm.mean(axis=0)
    centered = pts_mm - center
    ext = np.percentile(centered, 98, axis=0) - np.percentile(centered, 2, axis=0)
    # Classify circular bore vs rectangular slot by XY/XZ aspect ratio
    sorted_ext = np.sort(ext)
    is_cyl = (sorted_ext[1] / max(sorted_ext[0], 1e-3)) < 1.35

    if is_cyl:
        axis_idx = int(np.argmax(ext))
        if axis_idx == 0:
            rot_deg = (0.0, 90.0, 0.0)
            rad = 0.25 * float(ext[1] + ext[2])
            h = float(ext[0]) + 16.0
        elif axis_idx == 1:
            rot_deg = (90.0, 0.0, 0.0)
            rad = 0.25 * float(ext[0] + ext[2])
            h = float(ext[1]) + 16.0
        else:
            rot_deg = (0.0, 0.0, 0.0)
            rad = 0.25 * float(ext[0] + ext[1])
            h = float(ext[2]) + 16.0
        return CutterSpec(
            id=cutter_id,
            target_part_id=target_part.id,
            cutter_type="cylinder",
            transform=Transform3D(
                center_mm=tuple(round(float(v), 2) for v in center),
                rotation_deg=rot_deg,
            ),
            params={"radius": round(max(3.0, rad), 2), "height": round(max(12.0, h), 2)},
        )

    return CutterSpec(
        id=cutter_id,
        target_part_id=target_part.id,
        cutter_type="box",
        transform=Transform3D(center_mm=tuple(round(float(v), 2) for v in center)),
        params={
            "sx": round(max(6.0, float(ext[0])), 2),
            "sy": round(max(6.0, float(ext[1]) + 12.0), 2),
            "sz": round(max(6.0, float(ext[2])), 2),
        },
    )


def _bbox_containment(pts_a: np.ndarray, pts_b: np.ndarray) -> float:
    """Return max(intersection / vol_a, intersection / vol_b) for 3D AABBs."""
    a_lo, a_hi = np.percentile(pts_a, 5, axis=0), np.percentile(pts_a, 95, axis=0)
    b_lo, b_hi = np.percentile(pts_b, 5, axis=0), np.percentile(pts_b, 95, axis=0)
    inter = np.maximum(0.0, np.minimum(a_hi, b_hi) - np.maximum(a_lo, b_lo))
    v_inter = float(np.prod(inter))
    if v_inter <= 0.0:
        return 0.0
    va = max(float(np.prod(np.maximum(a_hi - a_lo, 1e-3))), 1e-6)
    vb = max(float(np.prod(np.maximum(b_hi - b_lo, 1e-3))), 1e-6)
    return max(v_inter / va, v_inter / vb)


def _majority_primitive(prims_c: np.ndarray) -> str:
    valid_p = prims_c[(prims_c >= 1) & (prims_c <= 5)]
    if len(valid_p) == 0:
        return "box"
    vals, counts = np.unique(valid_p, return_counts=True)
    return CLASS_TO_PRIMITIVE[int(vals[int(np.argmax(counts))])]


def reconstruct_assembly_from_voxel_predictions(
    occ_prob: np.ndarray,  # (G, G, G) float in [0, 1]
    prim_preds: np.ndarray,  # (G, G, G) int in 0..6
    part_emb: np.ndarray,  # (D, G, G, G) float
    canon_transform: CanonicalTransform,
    out_dir: str | Path,
    *,
    name: str = "reconstructed_object",
    occ_threshold: float = 0.5,
    min_part_voxels: int = 35,
    reference_scan_path: str | None = None,
    raw_pts_mm: np.ndarray | None = None,
) -> AssemblySpec:
    """Convert 3D Volumetric CNN outputs into a validated, editable `AssemblySpec`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    grid_size = occ_prob.shape[0]

    occ_mask = (occ_prob >= occ_threshold) & (prim_preds > 0)
    if int(occ_mask.sum()) < min_part_voxels:
        # Fallback: take top occupied voxels so reconstruction never outputs empty scene
        flat_thresh = float(np.percentile(occ_prob, 97.5))
        occ_mask = occ_prob >= flat_thresh

    cut_cls = PRIMITIVE_TO_CLASS["cutout_bore"]
    solid_mask = occ_mask & (prim_preds != cut_cls)
    cut_mask = occ_mask & (prim_preds == cut_cls)

    solid_idx = np.argwhere(solid_mask)
    if len(solid_idx) == 0:
        raise RuntimeError("No occupied solid voxels predicted for reconstruction.")

    solid_canon = _voxel_indices_to_canon(solid_idx, grid_size)
    solid_mm = canon_transform.inverse_points(solid_canon)
    solid_prim = prim_preds[solid_mask]
    solid_emb = part_emb[:, solid_mask].T  # (N, D)

    # Adaptive minimum cluster size suppresses tiny rim-noise fragments on dense objects
    adaptive_min = max(min_part_voxels, int(0.04 * len(solid_idx)))

    # Cluster solid voxels into distinct parts using 16-D embeddings
    # (bandwidth=2.25 matches trained discriminative loss margin 2*delta_d=3.6)
    cluster_ids = _cluster_embeddings_meanshift_lite(
        solid_emb,
        bandwidth=2.25,
        max_clusters=7,
        min_cluster_size=adaptive_min,
    )

    # Build initial cluster groups (filtering tiny fragments)
    groups: list[np.ndarray] = []
    for cid in np.unique(cluster_ids):
        idx_c = np.nonzero(cluster_ids == cid)[0]
        if len(idx_c) >= adaptive_min:
            groups.append(idx_c)
    if not groups:
        groups = [np.arange(len(solid_idx))]

    # Merge overlapping or coaxial clusters that share the same predicted primitive type
    # (prevents one real object from splitting into stacked/concentric duplicate cylinders/boxes)
    merged = True
    while merged and len(groups) > 1:
        merged = False
        for i in range(len(groups)):
            pi = _majority_primitive(solid_prim[groups[i]])
            pts_i = solid_mm[groups[i]]
            for j in range(i + 1, len(groups)):
                pj = _majority_primitive(solid_prim[groups[j]])
                pts_j = solid_mm[groups[j]]
                same_type = pi == pj
                should_merge = False
                if same_type:
                    if _bbox_containment(pts_i, pts_j) >= 0.35:
                        should_merge = True
                    elif pi == "cylinder":
                        # Check coaxial cylinders with similar radius touching/overlapping in Z
                        ci_xy = pts_i[:, :2].mean(axis=0)
                        cj_xy = pts_j[:, :2].mean(axis=0)
                        ri = float(np.percentile(np.linalg.norm(pts_i[:, :2] - ci_xy, axis=1), 90))
                        rj = float(np.percentile(np.linalg.norm(pts_j[:, :2] - cj_xy, axis=1), 90))
                        r_max = max(ri, rj, 1.0)
                        xy_shift = float(np.linalg.norm(ci_xy - cj_xy))
                        z_overlap = min(pts_i[:, 2].max(), pts_j[:, 2].max()) - max(pts_i[:, 2].min(), pts_j[:, 2].min())
                        if xy_shift < 0.25 * r_max and abs(ri - rj) / r_max < 0.30 and z_overlap > -15.0:
                            should_merge = True
                if should_merge:
                    groups[i] = np.concatenate([groups[i], groups[j]])
                    groups.pop(j)
                    merged = True
                    break
            if merged:
                break

    # Drop noisy freeform surface-peel scraps plastered onto a much larger geometric part
    largest_n = max(len(g) for g in groups)
    cleaned_groups: list[np.ndarray] = []
    for i, g in enumerate(groups):
        prim_i = _majority_primitive(solid_prim[g])
        if prim_i == "freeform" and len(g) < 0.35 * largest_n and len(groups) > 1:
            overlaps_major = any(
                k != i and len(groups[k]) >= 0.35 * largest_n and _bbox_containment(solid_mm[g], solid_mm[groups[k]]) >= 0.25
                for k in range(len(groups))
            )
            if overlaps_major:
                continue
        cleaned_groups.append(g)
    groups = cleaned_groups or groups

    parts: list[PartSpec] = []
    part_centers: list[np.ndarray] = []

    for idx_c, sel in enumerate(groups, start=1):
        pts_c = solid_mm[sel]
        prim_name = _majority_primitive(solid_prim[sel])

        mat_name, rgb, met, rough = PALETTE[(idx_c - 1) % len(PALETTE)]
        mat = MaterialSpec(name=f"{mat_name}_{idx_c}", color_rgb=rgb, metallic=met, roughness=rough)
        part_id = f"part_{idx_c:02d}_{prim_name}"

        if prim_name == "box":
            part = _fit_box(pts_c, part_id, mat, raw_pts_mm=raw_pts_mm)
        elif prim_name == "cylinder":
            part = _fit_cylinder(pts_c, part_id, mat, raw_pts_mm=raw_pts_mm)
        elif prim_name == "cone":
            part = _fit_cone(pts_c, part_id, mat)
        elif prim_name == "sphere":
            part = _fit_sphere(pts_c, part_id, mat)
        else:
            part = _fit_freeform(pts_c, part_id, mat, out / "parts")

        parts.append(part)
        part_centers.append(np.asarray(part.transform.center_mm, dtype=np.float64))

    # Fit predicted subtractive cutouts (`cutout_bore`) via 3D connected components
    cutters: list[CutterSpec] = []
    min_cut_voxels = max(25, int(0.02 * len(solid_idx)))
    if int(cut_mask.sum()) >= min_cut_voxels:
        labeled, n_cc = cc_label(cut_mask)
        cut_num = 0
        for cc_id in range(1, n_cc + 1):
            cc_idx = np.argwhere(labeled == cc_id)
            if len(cc_idx) < min_cut_voxels:
                continue
            pts_cut = canon_transform.inverse_points(_voxel_indices_to_canon(cc_idx, grid_size))
            cut_center = pts_cut.mean(axis=0)
            # Attach cutter to nearest solid (non-hollow) box/cylinder part
            cand = [
                (i, p)
                for i, p in enumerate(parts)
                if p.primitive in ("box", "cylinder") and p.params.get("shell_t", 0.0) == 0.0
            ]
            if not cand:
                continue
            nearest_idx = min(cand, key=lambda ip: float(np.linalg.norm(part_centers[ip[0]] - cut_center)))[0]
            cut_num += 1
            cutters.append(_fit_cutter(pts_cut, f"cut_{cut_num:02d}_bore", parts[nearest_idx]))

    return AssemblySpec(
        name=name,
        units="mm",
        parts=parts,
        cutters=cutters,
        reference_scan_path=reference_scan_path,
        metadata={
            "source": "cnn_voxel_reconstruction",
            "part_count": len(parts),
            "cutter_count": len(cutters),
        },
    )

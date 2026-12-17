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


def _detect_hollow_open_top(pts_local: np.ndarray, outer_x: float, outer_y: float, outer_z: float) -> float:
    """Detect whether a box or cylinder cluster has an empty open-top core -> estimate `shell_t`."""
    if outer_z < 24.0 or min(outer_x, outer_y) < 30.0:
        return 0.0
    # Check interior core region (inner 45% XY, upper 65% Z)
    in_xy = (np.abs(pts_local[:, 0]) < outer_x * 0.22) & (np.abs(pts_local[:, 1]) < outer_y * 0.22)
    in_top_z = (pts_local[:, 2] > -outer_z * 0.15) & (pts_local[:, 2] < outer_z * 0.45)
    core_ratio = float(np.mean(in_xy & in_top_z))
    if core_ratio < 0.012:
        # Hollow! Estimate wall thickness from outer shell quantiles
        rx = np.abs(pts_local[:, 0])
        inner_wall = float(np.percentile(rx[rx > outer_x * 0.2], 12)) if np.any(rx > outer_x * 0.2) else outer_x * 0.4
        wall_t = max(2.5, min(outer_x * 0.5 - inner_wall, min(outer_x, outer_y) * 0.20))
        return round(wall_t, 2)
    return 0.0


def _fit_box(pts_mm: np.ndarray, part_id: str, mat: MaterialSpec) -> PartSpec:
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

    shell_t = _detect_hollow_open_top(local - local_mid, float(size[0]), float(size[1]), float(size[2]))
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


def _fit_cylinder(pts_mm: np.ndarray, part_id: str, mat: MaterialSpec) -> PartSpec:
    center = pts_mm.mean(axis=0)
    centered = pts_mm - center
    # Decide whether cylinder axis is vertical (Z) or horizontal (X/Y)
    ext = np.percentile(centered, 98, axis=0) - np.percentile(centered, 2, axis=0)
    axis_idx = int(np.argmax(ext)) if ext.max() > 1.35 * np.median(ext) else 2

    if axis_idx == 0:
        rot_deg = (0.0, 90.0, 0.0)
        h_coords = centered[:, 0]
        r_coords = centered[:, [1, 2]]
    elif axis_idx == 1:
        rot_deg = (90.0, 0.0, 0.0)
        h_coords = centered[:, 1]
        r_coords = centered[:, [0, 2]]
    else:
        rot_deg = (0.0, 0.0, 0.0)
        h_coords = centered[:, 2]
        r_coords = centered[:, [0, 1]]

    # Refine circle center & radius with bounded nonlinear least squares on outer shell points
    radii_init = np.linalg.norm(r_coords, axis=1)
    outer_mask = radii_init >= np.percentile(radii_init, 65)
    outer_xy = r_coords[outer_mask] if np.sum(outer_mask) >= 12 else r_coords
    r0 = float(np.percentile(radii_init, 95))

    def _res(params: np.ndarray) -> np.ndarray:
        cx, cy, rad = params
        return np.sqrt((outer_xy[:, 0] - cx) ** 2 + (outer_xy[:, 1] - cy) ** 2) - rad

    fit = least_squares(
        _res,
        x0=np.array([0.0, 0.0, max(r0, 4.0)]),
        bounds=([-r0 * 0.3, -r0 * 0.3, 3.0], [r0 * 0.3, r0 * 0.3, r0 * 1.5]),
        max_nfev=40,
    )
    radius = max(4.0, float(fit.x[2]))
    height = max(6.0, float(np.percentile(h_coords, 98) - np.percentile(h_coords, 2)))
    h_mid = 0.5 * float(np.percentile(h_coords, 98) + np.percentile(h_coords, 2))

    offset = np.zeros(3)
    if axis_idx == 0:
        offset = np.array([h_mid, fit.x[0], fit.x[1]])
    elif axis_idx == 1:
        offset = np.array([fit.x[0], h_mid, fit.x[1]])
    else:
        offset = np.array([fit.x[0], fit.x[1], h_mid])
    world_center = center + offset

    shell_t = 0.0
    if axis_idx == 2:
        shell_t = _detect_hollow_open_top(centered - offset, radius * 2.0, radius * 2.0, height)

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

    # Cluster solid voxels into distinct parts using 16-D embeddings
    cluster_ids = _cluster_embeddings_meanshift_lite(
        solid_emb,
        bandwidth=1.35,
        max_clusters=7,
        min_cluster_size=min_part_voxels,
    )

    parts: list[PartSpec] = []
    part_centers: list[np.ndarray] = []

    uniq_clusters = [c for c in np.unique(cluster_ids) if np.sum(cluster_ids == c) >= min_part_voxels]
    if not uniq_clusters:
        uniq_clusters = [int(cluster_ids[0])]

    for idx_c, cid in enumerate(uniq_clusters, start=1):
        sel = cluster_ids == cid
        pts_c = solid_mm[sel]
        prims_c = solid_prim[sel]
        # Majority predicted primitive class (excluding bg=0 and cutout=6)
        valid_p = prims_c[(prims_c >= 1) & (prims_c <= 5)]
        if len(valid_p) == 0:
            prim_name = "box"
        else:
            vals, counts = np.unique(valid_p, return_counts=True)
            prim_name = CLASS_TO_PRIMITIVE[int(vals[int(np.argmax(counts))])]

        mat_name, rgb, met, rough = PALETTE[(idx_c - 1) % len(PALETTE)]
        mat = MaterialSpec(name=f"{mat_name}_{idx_c}", color_rgb=rgb, metallic=met, roughness=rough)
        part_id = f"part_{idx_c:02d}_{prim_name}"

        if prim_name == "box":
            part = _fit_box(pts_c, part_id, mat)
        elif prim_name == "cylinder":
            part = _fit_cylinder(pts_c, part_id, mat)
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
    if int(cut_mask.sum()) >= 18:
        labeled, n_cc = cc_label(cut_mask)
        cut_num = 0
        for cc_id in range(1, n_cc + 1):
            cc_idx = np.argwhere(labeled == cc_id)
            if len(cc_idx) < 18:
                continue
            pts_cut = canon_transform.inverse_points(_voxel_indices_to_canon(cc_idx, grid_size))
            cut_center = pts_cut.mean(axis=0)
            # Attach cutter to nearest solid box/cylinder part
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

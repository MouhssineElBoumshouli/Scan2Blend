"""2.5D Multi-View Geometric Maps & 3D Volumetric Grid Feature Extractor.

Converts any canonicalized scan point cloud (from synthetic simulator OR real
phone scan) into the exact input tensors for both CNN architectures:
  - 2.5D Multi-View CNN: `mv_input` shape (6, 6, 128, 128) float16
    channels = [Depth, Normal_X, Normal_Y, Normal_Z, Validity, Curvature]
  - 3D Volumetric CNN:   `vox_input` shape (4, 64, 64, 64) float16
    channels = [Occupancy, Normal_X, Normal_Y, Normal_Z]

Also computes exact pixel-aligned and voxel-aligned ground-truth targets
(`mv_target_prim`, `mv_target_part`, `vox_target_occ`, `vox_target_prim`,
`vox_target_part`) from canonicalized clean Sculta meshes using Open3D Embree.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.ndimage import maximum_filter, uniform_filter

from .canonicalize import CanonicalTransform
from .scan_simulator import PRIMITIVE_TO_CLASS, is_point_on_cutter_surface
from .schema import AssemblySpec

# 6 canonical orthographic views: (name, cam_pos, look_dir, right_axis, up_axis)
# Domain of canonicalized object is [-0.5, +0.5]^3; cameras sit at distance 1.0
ORTHO_VIEWS: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = [
    ("pos_x", np.array([1.0, 0.0, 0.0]), np.array([-1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    ("neg_x", np.array([-1.0, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    ("pos_y", np.array([0.0, 1.0, 0.0]), np.array([0.0, -1.0, 0.0]), np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    ("neg_y", np.array([0.0, -1.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    ("pos_z", np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])),
    ("neg_z", np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0])),
]


@dataclass
class CNNInputs:
    mv_input: np.ndarray  # (6, 6, H, W) float16
    vox_input: np.ndarray  # (4, G, G, G) float16


@dataclass
class CNNTargets:
    mv_target_prim: np.ndarray  # (6, H, W) uint8 (0..6)
    mv_target_part: np.ndarray  # (6, H, W) uint8 (0..K)
    vox_target_occ: np.ndarray  # (G, G, G) uint8 (0/1)
    vox_target_prim: np.ndarray  # (G, G, G) uint8 (0..6)
    vox_target_part: np.ndarray  # (G, G, G) uint8 (0..K)


def _compute_normal_curvature(nx: np.ndarray, ny: np.ndarray, nz: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fast edge/curvature channel from 2D spatial gradients of surface normals."""
    gx_nx, gy_nx = np.gradient(nx)
    gx_ny, gy_ny = np.gradient(ny)
    gx_nz, gy_nz = np.gradient(nz)
    grad_mag = np.sqrt(
        gx_nx**2 + gy_nx**2 + gx_ny**2 + gy_ny**2 + gx_nz**2 + gy_nz**2
    )
    # Suppress border jump between valid object and empty background
    eroded = maximum_filter(1.0 - valid, size=3) == 0.0
    curv = np.clip(grad_mag * 0.65, 0.0, 1.0) * eroded.astype(np.float32)
    return curv.astype(np.float32)


def project_scan_multiview(
    canon_pts: np.ndarray,
    canon_normals: np.ndarray,
    *,
    img_size: int = 128,
) -> np.ndarray:
    """Render 6 orthographic geometric maps `(6, 6, H, W)` from a canonical point cloud.

    Channels: [Depth (0..1), Normal_X, Normal_Y, Normal_Z, Validity (0/1), Curvature (0..1)].
    Works identically on synthetic scans and real phone scans at inference time.
    """
    pts = np.asarray(canon_pts, dtype=np.float32)
    nrm = np.asarray(canon_normals, dtype=np.float32)
    out = np.zeros((len(ORTHO_VIEWS), 6, img_size, img_size), dtype=np.float32)

    for v_idx, (_, cam_pos, look_dir, right_ax, up_ax) in enumerate(ORTHO_VIEWS):
        rel = pts - cam_pos[None, :]
        depth = rel @ look_dir  # ~0.5 (near face) to ~1.5 (far face)
        u = pts @ right_ax  # in [-0.5, 0.5]
        v = pts @ up_ax  # in [-0.5, 0.5]

        col = np.floor((u + 0.5) * img_size).astype(np.int32)
        row = np.floor((0.5 - v) * img_size).astype(np.int32)  # top-down image rows
        in_bounds = (col >= 0) & (col < img_size) & (row >= 0) & (row < img_size) & (depth > 0.0)
        if not np.any(in_bounds):
            continue

        c_b = col[in_bounds]
        r_b = row[in_bounds]
        d_b = depth[in_bounds]
        n_b = nrm[in_bounds]

        # Sort back-to-front so front-most points win when writing into Z-buffer
        order = np.argsort(-d_b)
        r_s = r_b[order]
        c_s = c_b[order]
        d_s = d_b[order]
        n_s = n_b[order]

        depth_buf = np.zeros((img_size, img_size), dtype=np.float32)
        nx_buf = np.zeros((img_size, img_size), dtype=np.float32)
        ny_buf = np.zeros((img_size, img_size), dtype=np.float32)
        nz_buf = np.zeros((img_size, img_size), dtype=np.float32)
        valid_buf = np.zeros((img_size, img_size), dtype=np.float32)

        # Normalize depth into [0, 1] where 1 = closest to camera (d=0.5), 0 = farthest (d=1.5)
        d_norm = np.clip(1.5 - d_s, 0.0, 1.0)
        depth_buf[r_s, c_s] = d_norm
        nx_buf[r_s, c_s] = n_s[:, 0]
        ny_buf[r_s, c_s] = n_s[:, 1]
        nz_buf[r_s, c_s] = n_s[:, 2]
        valid_buf[r_s, c_s] = 1.0

        # Light 3x3 pinhole fill ONLY where a missing pixel has >=3 valid 3x3 neighbors
        neigh_sum = uniform_filter(valid_buf, size=3, mode="constant") * 9.0
        fill_mask = (valid_buf < 0.5) & (neigh_sum >= 3.0)
        if np.any(fill_mask):
            denom = np.maximum(uniform_filter(valid_buf, size=3, mode="constant"), 1e-6)
            depth_buf[fill_mask] = (uniform_filter(depth_buf, size=3, mode="constant") / denom)[fill_mask]
            nx_buf[fill_mask] = (uniform_filter(nx_buf, size=3, mode="constant") / denom)[fill_mask]
            ny_buf[fill_mask] = (uniform_filter(ny_buf, size=3, mode="constant") / denom)[fill_mask]
            nz_buf[fill_mask] = (uniform_filter(nz_buf, size=3, mode="constant") / denom)[fill_mask]
            valid_buf[fill_mask] = 1.0
            # Re-normalize filled normals
            flen = np.sqrt(nx_buf[fill_mask] ** 2 + ny_buf[fill_mask] ** 2 + nz_buf[fill_mask] ** 2)
            flen = np.maximum(flen, 1e-6)
            nx_buf[fill_mask] /= flen
            ny_buf[fill_mask] /= flen
            nz_buf[fill_mask] /= flen

        curv_buf = _compute_normal_curvature(nx_buf, ny_buf, nz_buf, valid_buf)
        out[v_idx, 0] = depth_buf
        out[v_idx, 1] = nx_buf
        out[v_idx, 2] = ny_buf
        out[v_idx, 3] = nz_buf
        out[v_idx, 4] = valid_buf
        out[v_idx, 5] = curv_buf

    return out.astype(np.float16)


def voxelize_scan_input(
    canon_pts: np.ndarray,
    canon_normals: np.ndarray,
    *,
    grid_size: int = 64,
) -> np.ndarray:
    """Voxelize canonical scan points + normals into `(4, G, G, G)` float16."""
    pts = np.asarray(canon_pts, dtype=np.float32)
    nrm = np.asarray(canon_normals, dtype=np.float32)

    idx = np.floor((pts + 0.5) * grid_size).astype(np.int32)
    in_b = np.all((idx >= 0) & (idx < grid_size), axis=1)
    idx = idx[in_b]
    nrm = nrm[in_b]

    counts = np.zeros((grid_size, grid_size, grid_size), dtype=np.float32)
    nx = np.zeros_like(counts)
    ny = np.zeros_like(counts)
    nz = np.zeros_like(counts)

    if len(idx) > 0:
        ix, iy, iz = idx[:, 0], idx[:, 1], idx[:, 2]
        np.add.at(counts, (ix, iy, iz), 1.0)
        np.add.at(nx, (ix, iy, iz), nrm[:, 0])
        np.add.at(ny, (ix, iy, iz), nrm[:, 1])
        np.add.at(nz, (ix, iy, iz), nrm[:, 2])

    occ = (counts > 0.0).astype(np.float32)
    denom = np.maximum(counts, 1.0)
    nx /= denom
    ny /= denom
    nz /= denom
    norm_len = np.sqrt(nx**2 + ny**2 + nz**2)
    valid_n = norm_len > 1e-6
    nx[valid_n] /= norm_len[valid_n]
    ny[valid_n] /= norm_len[valid_n]
    nz[valid_n] /= norm_len[valid_n]

    return np.stack([occ, nx, ny, nz], axis=0).astype(np.float16)


def extract_cnn_inputs(
    canon_pts: np.ndarray,
    canon_normals: np.ndarray,
    *,
    img_size: int = 128,
    grid_size: int = 64,
) -> CNNInputs:
    """Build BOTH 2.5D multi-view and 3D volumetric CNN inputs from a canonical scan."""
    return CNNInputs(
        mv_input=project_scan_multiview(canon_pts, canon_normals, img_size=img_size),
        vox_input=voxelize_scan_input(canon_pts, canon_normals, grid_size=grid_size),
    )


def _assign_voxel_part_ids(
    part_contained: np.ndarray,
    part_surface_distances: np.ndarray | None = None,
    nearest_surface_ids: np.ndarray | None = None,
) -> np.ndarray:
    """Assign each occupied voxel to a 0-based part index using per-part containment.

    Args:
        part_contained: Boolean array of shape `(num_parts, M)` where `(p, i)` is True
            iff occupied voxel `i` lies strictly inside part `p`.
        part_surface_distances: Optional float array of shape `(num_parts, M)` giving
            unsigned distance to part `p`'s boundary for overlap resolution (larger
            distance = deeper inside that part).
        nearest_surface_ids: Optional int array of shape `(M,)` with nearest-surface
            part indices reserved for surface-padding voxels outside all part interiors.
    """
    num_parts, n_occ = part_contained.shape
    if n_occ == 0:
        return np.zeros(0, dtype=np.int32)

    contain_count = part_contained.sum(axis=0)
    g_occ = np.zeros(n_occ, dtype=np.int32)

    # 1. Voxels strictly inside one part -> unambiguously owned by that part
    single_mask = contain_count == 1
    if np.any(single_mask):
        g_occ[single_mask] = np.argmax(part_contained[:, single_mask], axis=0).astype(np.int32)

    # 2. Overlap voxels inside >= 2 parts -> deepest interior among containing parts
    multi_mask = contain_count > 1
    if np.any(multi_mask):
        if part_surface_distances is not None:
            masked_depth = np.where(
                part_contained[:, multi_mask],
                part_surface_distances[:, multi_mask],
                -np.inf,
            )
            g_occ[multi_mask] = np.argmax(masked_depth, axis=0).astype(np.int32)
        else:
            g_occ[multi_mask] = np.argmax(part_contained[:, multi_mask], axis=0).astype(np.int32)

    # 3. Surface-padding voxels outside all part interiors -> nearest part surface
    pad_mask = contain_count == 0
    if np.any(pad_mask):
        if nearest_surface_ids is not None:
            g_occ[pad_mask] = np.clip(nearest_surface_ids[pad_mask], 0, num_parts - 1).astype(np.int32)
        elif part_surface_distances is not None:
            g_occ[pad_mask] = np.argmin(part_surface_distances[:, pad_mask], axis=0).astype(np.int32)

    return g_occ


def extract_ground_truth_targets(
    spec: AssemblySpec,
    world_part_paths: dict[str, Path],
    canon_transform: CanonicalTransform,
    world_perturbation_R: np.ndarray,
    *,
    img_size: int = 128,
    grid_size: int = 64,
) -> CNNTargets:
    """Compute pixel-aligned 2D masks and amodal 3D voxel labels in canonical frame.

    Applies the exact same transform `(world_perturbation_R -> canon_transform)`
    to the clean Sculta part meshes so GT aligns sub-millimeter with the noisy scan.
    """
    R_pert = np.asarray(world_perturbation_R, dtype=np.float64)
    part_prim_ids = [PRIMITIVE_TO_CLASS[p.primitive] for p in spec.parts]

    scene = o3d.t.geometry.RaycastingScene()
    part_scenes: list[o3d.t.geometry.RaycastingScene] = []
    for part in spec.parts:
        mesh = o3d.io.read_triangle_mesh(str(world_part_paths[part.id]))
        verts_world = np.asarray(mesh.vertices, dtype=np.float64)
        # Apply scan's world tilt/yaw perturbation, then canonicalize identically to scan
        verts_pert = verts_world @ R_pert.T
        verts_canon = canon_transform.apply_points(verts_pert)
        mesh.vertices = o3d.utility.Vector3dVector(verts_canon)
        t_mesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
        scene.add_triangles(t_mesh)
        p_scene = o3d.t.geometry.RaycastingScene()
        p_scene.add_triangles(t_mesh)
        part_scenes.append(p_scene)

    def _canon_to_orig_world(pts_canon: np.ndarray) -> np.ndarray:
        pts_pert = canon_transform.inverse_points(pts_canon)
        return pts_pert @ R_pert  # inverse of @ R_pert.T

    # 1. Exact 6-view orthographic ground-truth masks via Open3D Embree raycasting
    mv_prim = np.zeros((len(ORTHO_VIEWS), img_size, img_size), dtype=np.uint8)
    mv_part = np.zeros((len(ORTHO_VIEWS), img_size, img_size), dtype=np.uint8)

    lin = (np.arange(img_size, dtype=np.float32) + 0.5) / img_size - 0.5  # [-0.5, 0.5]
    uu, vv = np.meshgrid(lin, -lin)  # row 0 = +0.5 (top)

    for v_idx, (_, cam_pos, look_dir, right_ax, up_ax) in enumerate(ORTHO_VIEWS):
        origins = (
            cam_pos[None, None, :]
            + uu[:, :, None] * right_ax[None, None, :]
            + vv[:, :, None] * up_ax[None, None, :]
        ).astype(np.float32)
        dirs = np.broadcast_to(look_dir.astype(np.float32), origins.shape)
        rays = o3d.core.Tensor(
            np.concatenate([origins, dirs], axis=-1),
            dtype=o3d.core.Dtype.Float32,
        )
        ans = scene.cast_rays(rays)
        t_hit = ans["t_hit"].numpy()
        g_id = ans["geometry_ids"].numpy()
        valid = np.isfinite(t_hit) & (g_id < len(spec.parts))
        if not np.any(valid):
            continue

        g_v = g_id[valid].astype(np.int32)
        hit_canon = origins[valid] + dirs[valid] * t_hit[valid, None]
        hit_orig_mm = _canon_to_orig_world(hit_canon.astype(np.float64))

        prim_v = np.array([part_prim_ids[g] for g in g_v], dtype=np.uint8)
        if spec.cutters:
            for p_idx, part in enumerate(spec.parts):
                sel = g_v == p_idx
                if np.any(sel):
                    on_cut = is_point_on_cutter_surface(hit_orig_mm[sel], spec.cutters, part.id, tol_mm=1.0)
                    if np.any(on_cut):
                        idx_sel = np.nonzero(sel)[0]
                        prim_v[idx_sel[on_cut]] = PRIMITIVE_TO_CLASS["cutout_bore"]

        mv_part[v_idx][valid] = (g_v + 1).astype(np.uint8)
        mv_prim[v_idx][valid] = prim_v

    # 2. Exact 64^3 Amodal 3D Solid Occupancy + Per-Voxel Primitive & Part Labels
    vox_lin = (np.arange(grid_size, dtype=np.float32) + 0.5) / grid_size - 0.5
    gx, gy, gz = np.meshgrid(vox_lin, vox_lin, vox_lin, indexing="ij")
    query_pts = np.stack([gx, gy, gz], axis=-1).reshape(-1, 3)
    query_tensor = o3d.core.Tensor(query_pts, dtype=o3d.core.Dtype.Float32)

    num_parts = len(spec.parts)
    part_occ = np.zeros((num_parts, len(query_pts)), dtype=bool)
    for p_idx, p_scene in enumerate(part_scenes):
        part_occ[p_idx] = p_scene.compute_occupancy(query_tensor).numpy() > 0.5

    inside_any = np.any(part_occ, axis=0) if num_parts > 0 else np.zeros(len(query_pts), dtype=bool)
    # Also mark surface-touching voxels within 0.65 voxel width (handles thin hollow shells cleanly!)
    dist_flat = scene.compute_distance(query_tensor).numpy()
    voxel_width = 1.0 / grid_size
    occ_flat = (inside_any | (dist_flat <= voxel_width * 0.65)).astype(np.uint8)

    vox_occ = occ_flat.reshape(grid_size, grid_size, grid_size)
    vox_prim = np.zeros((grid_size, grid_size, grid_size), dtype=np.uint8)
    vox_part = np.zeros((grid_size, grid_size, grid_size), dtype=np.uint8)

    occ_indices = np.nonzero(occ_flat > 0)[0]
    if len(occ_indices) > 0 and num_parts > 0:
        occ_pts_canon = query_pts[occ_indices]
        occ_part_contained = part_occ[:, occ_indices]
        contain_count = occ_part_contained.sum(axis=0)

        # Resolve overlapping interiors explicitly using per-part interior depth
        part_surface_distances: np.ndarray | None = None
        multi_indices = np.nonzero(contain_count > 1)[0]
        if len(multi_indices) > 0:
            part_surface_distances = np.full((num_parts, len(occ_indices)), -np.inf, dtype=np.float32)
            for p_idx, p_scene in enumerate(part_scenes):
                in_p = occ_part_contained[p_idx, multi_indices]
                if np.any(in_p):
                    sub_idx = multi_indices[in_p]
                    pts_t = o3d.core.Tensor(occ_pts_canon[sub_idx], dtype=o3d.core.Dtype.Float32)
                    part_surface_distances[p_idx, sub_idx] = p_scene.compute_distance(pts_t).numpy()

        # Reserve nearest-surface assignment for surface-padding voxels outside all parts
        nearest_surface_ids: np.ndarray | None = None
        pad_indices = np.nonzero(contain_count == 0)[0]
        if len(pad_indices) > 0:
            nearest_surface_ids = np.zeros(len(occ_indices), dtype=np.int32)
            closest = scene.compute_closest_points(
                o3d.core.Tensor(occ_pts_canon[pad_indices], dtype=o3d.core.Dtype.Float32)
            )
            nearest_surface_ids[pad_indices] = closest["geometry_ids"].numpy().astype(np.int32)

        g_occ = _assign_voxel_part_ids(
            occ_part_contained,
            part_surface_distances,
            nearest_surface_ids,
        )
        prim_occ = np.array([part_prim_ids[g] for g in g_occ], dtype=np.uint8)

        if spec.cutters:
            occ_orig_mm = _canon_to_orig_world(occ_pts_canon.astype(np.float64))
            tol_mm = max(1.2, (canon_transform.scale_mm / grid_size) * 0.85)
            for p_idx, part in enumerate(spec.parts):
                sel = g_occ == p_idx
                if np.any(sel):
                    on_cut = is_point_on_cutter_surface(occ_orig_mm[sel], spec.cutters, part.id, tol_mm=tol_mm)
                    if np.any(on_cut):
                        idx_sel = np.nonzero(sel)[0]
                        prim_occ[idx_sel[on_cut]] = PRIMITIVE_TO_CLASS["cutout_bore"]

        vox_part.ravel()[occ_indices] = (g_occ + 1).astype(np.uint8)
        vox_prim.ravel()[occ_indices] = prim_occ

    return CNNTargets(
        mv_target_prim=mv_prim,
        mv_target_part=mv_part,
        vox_target_occ=vox_occ,
        vox_target_prim=vox_prim,
        vox_target_part=vox_part,
    )

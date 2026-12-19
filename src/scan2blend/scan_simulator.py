"""Virtual Bad Scanner Simulator using Open3D C++ Embree Raycasting.

Simulates realistic smartphone / LiDAR / photogrammetry tabletop scans from
watertight Sculta assemblies, with configurable `clean` vs `corrupted` modes
for Sim-to-Real CNN ablations.

Key simulated tabletop scan pathologies (`mode="corrupted"`):
- Upper-hemisphere camera viewpoints only (14-72 deg elevation -> missing bottom!)
- Distance-dependent Gaussian depth noise
- Low-frequency photogrammetry surface waviness
- Random spherical occlusion cutouts (missing patches / blind spots)
- Partial desk surface clutter near z = 0 (exercises RANSAC table removal)
- Random global tilt (+-7 deg) and Z-yaw perturbation (exercises pose recovery)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation

from .schema import AssemblySpec, CutterSpec

PRIMITIVE_TO_CLASS: dict[str, int] = {
    "background": 0,
    "box": 1,
    "cylinder": 2,
    "cone": 3,
    "sphere": 4,
    "freeform": 5,
    "cutout_bore": 6,
}
CLASS_TO_PRIMITIVE: dict[int, str] = {v: k for k, v in PRIMITIVE_TO_CLASS.items()}


@dataclass
class SimulatedScan:
    """Raw simulated scan in world-millimeter coordinates + metadata."""

    points_mm: np.ndarray  # (N, 3) float32 (may include tabletop clutter & tilt)
    gt_part_ids: np.ndarray  # (N,) uint8 (0=table/bg, 1..K=part index)
    gt_prim_classes: np.ndarray  # (N,) uint8 (0..6)
    world_perturbation_R: np.ndarray  # (3, 3) float64 applied to raw scan
    mode: str


def _euler_xyz_matrix(rot_deg: tuple[float, float, float]) -> np.ndarray:
    rx, ry, rz = rot_deg
    return Rotation.from_euler("xyz", [rx, ry, rz], degrees=True).as_matrix()


def is_point_on_cutter_surface(
    points_mm: np.ndarray,
    cutters: list[CutterSpec],
    part_id: str,
    tol_mm: float = 0.85,
) -> np.ndarray:
    """Analytic signed-distance check identifying points carved by Boolean cutters."""
    mask = np.zeros(len(points_mm), dtype=bool)
    if len(points_mm) == 0:
        return mask

    for c in cutters:
        if c.target_part_id != part_id:
            continue
        center = np.asarray(c.transform.center_mm, dtype=np.float64)
        R = _euler_xyz_matrix(c.transform.rotation_deg)
        # Transform world points into cutter local frame
        local = (points_mm - center) @ R
        if c.cutter_type == "cylinder":
            r = float(c.params["radius"])
            half_h = float(c.params["height"]) * 0.5
            radial = np.sqrt(local[:, 0] ** 2 + local[:, 1] ** 2)
            # Side wall of bore cylinder within cutter height
            on_wall = (np.abs(radial - r) <= tol_mm) & (np.abs(local[:, 2]) <= half_h + tol_mm)
            mask |= on_wall
        elif c.cutter_type == "box":
            hx = float(c.params["sx"]) * 0.5
            hy = float(c.params["sy"]) * 0.5
            hz = float(c.params["sz"]) * 0.5
            dx = np.abs(local[:, 0]) - hx
            dy = np.abs(local[:, 1]) - hy
            dz = np.abs(local[:, 2]) - hz
            # Exact box SDF: near 0 on boundary faces of the slot
            outside = np.linalg.norm(np.maximum(np.stack([dx, dy, dz], axis=1), 0.0), axis=1)
            inside = np.minimum(np.maximum(np.maximum(dx, dy), dz), 0.0)
            sdf = outside + inside
            mask |= np.abs(sdf) <= tol_mm
    return mask


def load_part_meshes_to_scene(
    spec: AssemblySpec,
    world_part_paths: dict[str, Path],
) -> tuple[o3d.t.geometry.RaycastingScene, list[o3d.geometry.TriangleMesh], np.ndarray, np.ndarray]:
    """Load world-space per-part OBJ meshes into an Embree RaycastingScene.

    Returns:
        scene: Open3D tensor RaycastingScene where geom_id == part_index (0..K-1)
        legacy_meshes: list of legacy Open3D TriangleMeshes in part order
        bbox_min: (3,) float64 mm
        bbox_max: (3,) float64 mm
    """
    scene = o3d.t.geometry.RaycastingScene()
    legacy_meshes: list[o3d.geometry.TriangleMesh] = []
    mins = []
    maxs = []

    for part in spec.parts:
        mesh_path = world_part_paths[part.id]
        mesh = o3d.io.read_triangle_mesh(str(mesh_path))
        if len(mesh.triangles) == 0:
            raise RuntimeError(f"Empty mesh loaded for part '{part.id}': {mesh_path}")
        mesh.compute_vertex_normals()
        legacy_meshes.append(mesh)

        tmesh = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
        scene.add_triangles(tmesh)
        verts = np.asarray(mesh.vertices, dtype=np.float64)
        mins.append(verts.min(axis=0))
        maxs.append(verts.max(axis=0))

    bbox_min = np.min(np.stack(mins, axis=0), axis=0)
    bbox_max = np.max(np.stack(maxs, axis=0), axis=0)
    return scene, legacy_meshes, bbox_min, bbox_max


def _generate_camera_rays(
    eye: np.ndarray,
    target: np.ndarray,
    width: int,
    height: int,
    fov_deg: float = 48.0,
) -> o3d.core.Tensor:
    return o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        fov_deg=fov_deg,
        center=target.tolist(),
        eye=eye.tolist(),
        up=[0.0, 0.0, 1.0],
        width_px=width,
        height_px=height,
    )


def simulate_tabletop_scan(
    spec: AssemblySpec,
    world_part_paths: dict[str, Path],
    *,
    seed: int,
    mode: str = "corrupted",
    max_points: int = 12000,
) -> SimulatedScan:
    """Raycast a Sculta assembly from virtual camera arcs and apply scan corruptions."""
    rng = np.random.default_rng(seed)
    scene, _, bbox_min, bbox_max = load_part_meshes_to_scene(spec, world_part_paths)

    center = 0.5 * (bbox_min + bbox_max)
    diag = float(np.linalg.norm(bbox_max - bbox_min))
    cam_dist = max(diag * 1.45, 80.0)

    # Camera placement: upper hemisphere only for realistic tabletop capture
    if mode == "clean":
        elevs_deg = [30.0, 30.0, 30.0, 30.0, 68.0, -35.0, -35.0, -35.0]
        azims_deg = [0.0, 90.0, 180.0, 270.0, 45.0, 45.0, 165.0, 285.0]
        res = 88
    else:
        n_ring1 = 6
        n_ring2 = 4
        az1 = np.linspace(0.0, 360.0, n_ring1, endpoint=False) + rng.uniform(-12, 12, n_ring1)
        el1 = rng.uniform(14.0, 34.0, n_ring1)
        az2 = np.linspace(25.0, 385.0, n_ring2, endpoint=False) + rng.uniform(-15, 15, n_ring2)
        el2 = rng.uniform(48.0, 72.0, n_ring2)
        elevs_deg = np.concatenate([el1, el2]).tolist()
        azims_deg = np.concatenate([az1, az2]).tolist()
        res = 84

    all_pts = []
    all_parts = []
    all_prims = []

    part_prim_ids = [PRIMITIVE_TO_CLASS[p.primitive] for p in spec.parts]

    for az_d, el_d in zip(azims_deg, elevs_deg):
        az = math.radians(az_d)
        el = math.radians(el_d)
        d_scale = float(rng.uniform(0.92, 1.12)) if mode == "corrupted" else 1.0
        r = cam_dist * d_scale
        eye = center + np.array(
            [r * math.cos(el) * math.cos(az), r * math.cos(el) * math.sin(az), r * math.sin(el)],
            dtype=np.float64,
        )
        rays = _generate_camera_rays(eye, center, res, res)
        ans = scene.cast_rays(rays)

        t_hit = ans["t_hit"].numpy()
        geom_id = ans["geometry_ids"].numpy()
        valid = np.isfinite(t_hit) & (geom_id < len(spec.parts))
        if not np.any(valid):
            continue

        rays_np = rays.numpy()
        origins = rays_np[valid, :3]
        dirs = rays_np[valid, 3:6]
        t_v = t_hit[valid]
        g_v = geom_id[valid].astype(np.int32)

        # Inject distance-dependent Gaussian depth noise along ray direction
        if mode == "corrupted":
            sigma = float(rng.uniform(0.35, 1.15))
            t_v = t_v + rng.normal(0.0, sigma, size=t_v.shape)

        hit_pts = origins + dirs * t_v[:, None]

        # Compute exact per-point primitive class (including cutout_bore detection!)
        prim_v = np.array([part_prim_ids[g] for g in g_v], dtype=np.uint8)
        for p_idx, part in enumerate(spec.parts):
            sel = g_v == p_idx
            if np.any(sel) and spec.cutters:
                on_cut = is_point_on_cutter_surface(hit_pts[sel], spec.cutters, part.id)
                if np.any(on_cut):
                    idx_sel = np.nonzero(sel)[0]
                    prim_v[idx_sel[on_cut]] = PRIMITIVE_TO_CLASS["cutout_bore"]

        all_pts.append(hit_pts)
        all_parts.append((g_v + 1).astype(np.uint8))
        all_prims.append(prim_v)

    if not all_pts:
        raise RuntimeError(f"Zero ray hits simulated for assembly '{spec.name}'")

    pts = np.concatenate(all_pts, axis=0)
    parts = np.concatenate(all_parts, axis=0)
    prims = np.concatenate(all_prims, axis=0)

    if mode == "corrupted":
        # 1. Low-frequency photogrammetry surface waviness
        freq = float(rng.uniform(0.025, 0.055))
        amp = float(rng.uniform(0.35, 1.10))
        phase = rng.uniform(0.0, 2.0 * math.pi, size=3)
        warp = np.stack(
            [
                np.sin(pts[:, 1] * freq + phase[0]),
                np.sin(pts[:, 2] * freq + phase[1]),
                np.sin(pts[:, 0] * freq + phase[2]),
            ],
            axis=1,
        ) * amp
        pts = pts + warp

        # 2. Random spherical occlusion dropouts (1-3 missing blind-spot patches)
        n_holes = int(rng.integers(1, 4))
        keep = np.ones(len(pts), dtype=bool)
        for _ in range(n_holes):
            if np.sum(keep) < 600:
                break
            anchor = pts[int(rng.integers(0, len(pts)))]
            hole_r = float(rng.uniform(0.08, 0.16) * diag)
            d2 = np.sum((pts - anchor) ** 2, axis=1)
            candidate_keep = keep & (d2 > hole_r**2)
            if np.sum(candidate_keep) >= 500:
                keep = candidate_keep
        pts, parts, prims = pts[keep], parts[keep], prims[keep]

        # 3. Subsample object points before adding tabletop ring clutter
        if len(pts) > max_points:
            sel = rng.choice(len(pts), size=max_points, replace=False)
            pts, parts, prims = pts[sel], parts[sel], prims[sel]

        # 4. Partial desk/tabletop clutter ring around z = bbox_min[2]
        n_table = int(rng.integers(450, 850))
        r_inner = max(float(np.linalg.norm((bbox_max - bbox_min)[:2])) * 0.42, 35.0)
        r_outer = r_inner + float(rng.uniform(35.0, 65.0))
        theta = rng.uniform(0.0, 2.0 * math.pi, size=n_table)
        rad = np.sqrt(rng.uniform(r_inner**2, r_outer**2, size=n_table))
        tx = center[0] + rad * np.cos(theta)
        ty = center[1] + rad * np.sin(theta)
        tz = np.full(n_table, bbox_min[2], dtype=np.float64) + rng.normal(0.0, 0.45, size=n_table)
        table_pts = np.stack([tx, ty, tz], axis=1)

        pts = np.concatenate([pts, table_pts], axis=0)
        parts = np.concatenate([parts, np.zeros(n_table, dtype=np.uint8)], axis=0)
        prims = np.concatenate([prims, np.zeros(n_table, dtype=np.uint8)], axis=0)

        # 5. Random global tabletop tilt (+-7 deg) and Z-yaw (0..360 deg)
        tilt_x = float(rng.uniform(-7.0, 7.0))
        tilt_y = float(rng.uniform(-7.0, 7.0))
        yaw_z = float(rng.uniform(0.0, 360.0))
        R_pert = Rotation.from_euler("xyz", [tilt_x, tilt_y, yaw_z], degrees=True).as_matrix()
        pts = pts @ R_pert.T
    else:
        if len(pts) > max_points:
            sel = rng.choice(len(pts), size=max_points, replace=False)
            pts, parts, prims = pts[sel], parts[sel], prims[sel]
        R_pert = np.eye(3, dtype=np.float64)

    return SimulatedScan(
        points_mm=pts.astype(np.float32),
        gt_part_ids=parts,
        gt_prim_classes=prims,
        world_perturbation_R=R_pert,
        mode=mode,
    )

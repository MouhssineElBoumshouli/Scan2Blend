"""Real-Mesh Preserving CNN -> Editable Blender 5.3 Pipeline.

Instead of throwing away the user's real scanned geometry & 4K photo texture,
this pipeline:
  1. Isolates the real foreground object from the table/background (RANSAC + DBSCAN)
     in the exact world coordinate system Blender imports from `.glb`/`.obj`/`.ply`.
  2. Runs our trained 3D Volumetric CNN (`best.pt`) on the isolated scan to predict
     per-point primitive classes (`box`, `cylinder`, `cone`, `sphere`, `freeform`,
     `cutout_bore`) and universal part instance IDs (`1..K`).
  3. Invokes `blender_scripts/build_real_mesh_blend.py` in Blender 5.3 to delete
     ONLY the table/background faces from the original textured scan, attach CNN
     Vertex Groups & part splits, cap the missing bottom cleanly, and rig live
     non-destructive modifiers (`Edit_Lattice_Cage`, `Edit_Taper`, `Edit_Stretch`,
     `Edit_Twist`, `Edit_Smooth`) + a hidden `Sculpt_Quad_Copy`.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scan2blend.blender_compiler import find_blender_binary  # noqa: E402
from scan2blend.canonicalize import canonicalize_point_cloud  # noqa: E402
from scan2blend.feature_extract import voxelize_scan_input  # noqa: E402
from scan2blend.models import VoxelAmodalUNet3D  # noqa: E402
from scan2blend.reconstruct import (  # noqa: E402
    _bbox_containment,
    _cluster_embeddings_meanshift_lite,
    _majority_primitive,
)
from scan2blend.scan_simulator import CLASS_TO_PRIMITIVE, PRIMITIVE_TO_CLASS  # noqa: E402


def _load_mesh_points_blender_world(
    scan_path: Path,
    num_samples: int = 40000,
) -> tuple[np.ndarray, float]:
    """Load surface points in the EXACT world space Blender 5.3 imports (`Z-up`).

    Note: `bpy.ops.import_scene.gltf` automatically converts glTF Y-up -> Blender Z-up
    via `(x, y, z) -> (x, -z, y)` and keeps native meters!
    Returns `(pts_blender_world, unit_to_mm_scale)`.
    """
    ext = scan_path.suffix.lower()
    if ext in {".glb", ".gltf"}:
        loaded = trimesh.load(str(scan_path))
        mesh = loaded.to_geometry() if isinstance(loaded, trimesh.Scene) else loaded
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            raise ValueError(f"glTF file has no triangle faces: {scan_path}")
        pts_raw, _ = trimesh.sample.sample_surface(mesh, num_samples)
        # Match Blender's glTF importer Y-up -> Z-up transform exactly!
        pts = np.stack([pts_raw[:, 0], -pts_raw[:, 2], pts_raw[:, 1]], axis=1).astype(np.float32)
    elif ext in {".obj", ".ply", ".stl"}:
        mesh = o3d.io.read_triangle_mesh(str(scan_path))
        if mesh.has_triangles():
            pts = np.asarray(
                mesh.sample_points_uniformly(number_of_points=num_samples).points,
                dtype=np.float32,
            )
        elif ext == ".ply":
            cloud = o3d.io.read_point_cloud(str(scan_path))
            pts = np.asarray(cloud.points, dtype=np.float32)
        else:
            raise ValueError(f"Unsupported empty mesh: {scan_path}")
    else:
        raise ValueError(f"Unsupported scan format: {ext}")

    diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    unit_to_mm = 1000.0 if (0.0 < diag < 10.0) else 1.0
    return pts, unit_to_mm


def _isolate_foreground_and_table_plane(
    pts_world: np.ndarray,
    *,
    remove_table: bool = True,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Isolate foreground object from flat desk + background clusters in Blender world units.

    Returns:
        fg_pts: (M, 3) float32 foreground object points in Blender world units
        table_plane: (4,) float32 `[a, b, c, d]` with unit normal `c > 0`
        table_cut_height: float32 height margin above table plane
        fg_match_radius: float32 vertex-matching radius for Blender bmesh filtering
    """
    ext = pts_world.max(axis=0) - pts_world.min(axis=0)
    diag = float(np.linalg.norm(ext))
    default_plane = np.array([0.0, 0.0, 1.0, -(float(pts_world[:, 2].min()) - diag)], dtype=np.float32)

    if not remove_table or len(pts_world) < 300:
        obj_diag = float(np.linalg.norm(ext))
        return pts_world, default_plane, 0.0, max(obj_diag * 0.04, 0.01)

    plane_thresh = max(diag * 0.012, 0.003)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_world.astype(np.float64))
    plane_model, inliers = pcd.segment_plane(
        distance_threshold=plane_thresh,
        ransac_n=3,
        num_iterations=500,
    )

    inlier_ratio = len(inliers) / max(len(pts_world), 1)
    if inlier_ratio < 0.28:
        return pts_world, default_plane, 0.0, max(diag * 0.04, 0.01)

    a, b, c, d = plane_model
    n = np.array([a, b, c], dtype=np.float64)
    n_len = max(float(np.linalg.norm(n)), 1e-12)
    n /= n_len
    d /= n_len
    if n[2] < 0.0:
        n, d = -n, -d

    if n[2] < 0.75:
        return pts_world, default_plane, 0.0, max(diag * 0.04, 0.01)

    # Keep slightly closer to the table (1.05x plane_thresh) so the very bottom of the glass is preserved!
    cut_h = float(plane_thresh * 1.05)
    above_mask = (pts_world @ n + d) > cut_h
    pts_above = pts_world[above_mask]
    if len(pts_above) < 120:
        return pts_world, default_plane, 0.0, max(diag * 0.04, 0.01)

    pcd_a = o3d.geometry.PointCloud()
    pcd_a.points = o3d.utility.Vector3dVector(pts_above.astype(np.float64))
    eps = max(diag * 0.022, 0.012)
    labels = np.asarray(pcd_a.cluster_dbscan(eps=eps, min_points=25))

    scan_xy_center = np.median(pts_world[:, :2], axis=0)
    best_lbl = None
    best_dist = 1e12
    for lbl in np.unique(labels):
        if lbl < 0:
            continue
        c_pts = pts_above[labels == lbl]
        if len(c_pts) < max(120, int(0.05 * len(pts_above))):
            continue
        dist_center = float(np.linalg.norm(c_pts[:, :2].mean(axis=0) - scan_xy_center))
        if dist_center < best_dist:
            best_dist = dist_center
            best_lbl = lbl

    fg_pts = pts_above[labels == best_lbl] if best_lbl is not None else pts_above
    fg_ext = fg_pts.max(axis=0) - fg_pts.min(axis=0)
    fg_diag = float(np.linalg.norm(fg_ext))
    match_radius = float(max(fg_diag * 0.095, 0.035))

    table_plane = np.array([n[0], n[1], n[2], d], dtype=np.float32)
    print(
        f"[edit_real_scan] Isolated real object: {len(pts_world)} raw pts -> "
        f"{len(pts_above)} above table -> {len(fg_pts)} object pts (match_r={match_radius:.4f})"
    )
    return fg_pts.astype(np.float32), table_plane, cut_h, match_radius


def _predict_per_point_cnn_labels(
    fg_pts_world: np.ndarray,
    unit_to_mm: float,
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    """Run our trained 3D Volumetric CNN and project primitive + part labels onto every real scan point."""
    pts_mm = fg_pts_world * unit_to_mm
    canon_pts, canon_normals, xform, _ = canonicalize_point_cloud(
        pts_mm,
        remove_table=False,
        align_xy_pca=True,
    )
    vox = voxelize_scan_input(canon_pts, canon_normals, grid_size=64)

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = VoxelAmodalUNet3D(base_ch=int(ckpt.get("base_ch") or 24)).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    x = torch.as_tensor(vox, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        out = model(x)
        occ_prob = torch.sigmoid(out["occ_logits"])[0, 0].cpu().numpy()
        prim_logits = out["prim_logits"][0].cpu().numpy()  # (7, 64, 64, 64)
        part_emb = out["part_emb"][0].cpu().numpy()  # (16, 64, 64, 64)

    # Map every real foreground point (in exact same canonical frame!) to its 64^3 voxel
    all_canon = xform.apply_points(pts_mm)
    g = 64
    vidx = np.clip(np.floor((all_canon + 0.5) * g).astype(np.int32), 0, g - 1)
    ix, iy, iz = vidx[:, 0], vidx[:, 1], vidx[:, 2]

    # Pick best foreground primitive class (1..6) for each real scan point
    fg_logits = prim_logits[1:, ix, iy, iz]  # (6, M)
    fg_prim = (np.argmax(fg_logits, axis=0) + 1).astype(np.uint8)
    fg_emb = part_emb[:, ix, iy, iz].T  # (M, 16)

    # Cluster real scan points into distinct semantic parts using the CNN's 16-D embeddings
    adaptive_min = max(40, int(0.06 * len(fg_pts_world)))
    raw_clusters = _cluster_embeddings_meanshift_lite(
        fg_emb,
        bandwidth=2.3,
        max_clusters=6,
        min_cluster_size=adaptive_min,
    )

    groups: list[np.ndarray] = []
    for cid in np.unique(raw_clusters):
        sel = np.nonzero(raw_clusters == cid)[0]
        if len(sel) >= adaptive_min:
            groups.append(sel)
    if not groups:
        groups = [np.arange(len(fg_pts_world))]

    # Merge overlapping clusters (or coaxial cylinders) so 1 unified cup/glass stays 1 intact part
    merged = True
    while merged and len(groups) > 1:
        merged = False
        for i in range(len(groups)):
            pi = _majority_primitive(fg_prim[groups[i]])
            pts_i = pts_mm[groups[i]]
            for j in range(i + 1, len(groups)):
                pj = _majority_primitive(fg_prim[groups[j]])
                pts_j = pts_mm[groups[j]]
                should_merge = False
                containment = _bbox_containment(pts_i, pts_j)
                if containment >= 0.45:
                    should_merge = True
                elif pi == pj:
                    if containment >= 0.30:
                        should_merge = True
                    elif pi == "cylinder":
                        ci_xy = pts_i[:, :2].mean(axis=0)
                        cj_xy = pts_j[:, :2].mean(axis=0)
                        ri = float(np.percentile(np.linalg.norm(pts_i[:, :2] - ci_xy, axis=1), 90))
                        rj = float(np.percentile(np.linalg.norm(pts_j[:, :2] - cj_xy, axis=1), 90))
                        r_max = max(ri, rj, 1.0)
                        if float(np.linalg.norm(ci_xy - cj_xy)) < 0.30 * r_max:
                            should_merge = True
                if should_merge:
                    groups[i] = np.concatenate([groups[i], groups[j]])
                    groups.pop(j)
                    merged = True
                    break
            if merged:
                break

    # Assign final 1..K part IDs (nearest cluster centroid for any tiny unassigned specks)
    fg_part = np.zeros(len(fg_pts_world), dtype=np.uint8)
    group_centers = []
    for k_id, sel in enumerate(groups, start=1):
        fg_part[sel] = k_id
        group_centers.append(pts_mm[sel].mean(axis=0))

    unassigned = fg_part == 0
    if np.any(unassigned):
        gc = np.stack(group_centers, axis=0)
        dists = np.linalg.norm(pts_mm[unassigned][:, None, :] - gc[None, :, :], axis=2)
        fg_part[unassigned] = (np.argmin(dists, axis=1) + 1).astype(np.uint8)

    vals, cnts = np.unique(fg_prim, return_counts=True)
    summary = {CLASS_TO_PRIMITIVE.get(int(v), str(v)): int(c) for v, c in zip(vals, cnts)}
    print(
        f"[edit_real_scan] CNN labeled {len(fg_pts_world)} real points into "
        f"{len(groups)} part(s) | prims={summary} | amodal_voxels={int((occ_prob >= 0.5).sum())}"
    )
    return fg_prim, fg_part, summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Keep your real scanned 3D object + 4K texture and make it editable in Blender 5.3"
    )
    parser.add_argument("--scan", required=True, type=Path, help="Original Polycam/KIRI .glb/.obj/.ply")
    parser.add_argument("--checkpoint", required=True, type=Path, help="Trained 3D CNN best.pt")
    parser.add_argument("--out", required=True, type=Path, help="Output folder")
    parser.add_argument("--name", default=None, help="Output base name")
    parser.add_argument("--no-remove-table", action="store_true")
    parser.add_argument("--no-deform-preview", action="store_true")
    args = parser.parse_args()

    name = args.name or args.scan.stem
    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    t0 = time.perf_counter()
    pts_world, unit_to_mm = _load_mesh_points_blender_world(args.scan)
    fg_pts, table_plane, cut_h, match_r = _isolate_foreground_and_table_plane(
        pts_world, remove_table=not args.no_remove_table
    )
    t_iso = time.perf_counter() - t0

    t1 = time.perf_counter()
    fg_prim, fg_part, _ = _predict_per_point_cnn_labels(
        fg_pts, unit_to_mm, args.checkpoint, device
    )
    t_cnn = time.perf_counter() - t1

    labels_npz = out_dir / f"{name}_cnn_labels.npz"
    np.savez_compressed(
        labels_npz,
        fg_pts=fg_pts.astype(np.float32),
        fg_prim=fg_prim.astype(np.uint8),
        fg_part=fg_part.astype(np.uint8),
        fg_match_radius=np.float32(match_r),
        table_plane=table_plane.astype(np.float32),
        table_cut_height=np.float32(cut_h),
    )

    blend_out = out_dir / f"{name}_real_editable.blend"
    render_before = out_dir / f"{name}_real_before.png"
    render_deformed = None if args.no_deform_preview else out_dir / f"{name}_real_deformed.png"

    blender_exe = find_blender_binary()
    blender_script = ROOT / "blender_scripts" / "build_real_mesh_blend.py"
    cmd = [
        blender_exe,
        "--background",
        "--factory-startup",
        "--python-exit-code",
        "1",
        "--python",
        str(blender_script),
        "--",
        "--scan",
        str(args.scan.resolve()),
        "--labels",
        str(labels_npz),
        "--out",
        str(blend_out),
        "--render",
        str(render_before),
    ]
    if render_deformed is not None:
        cmd.extend(["--render-deformed", str(render_deformed)])

    t2 = time.perf_counter()
    proc = subprocess.run(cmd, text=True, capture_output=True, timeout=180, check=False)
    t_blend = time.perf_counter() - t2
    if proc.returncode != 0:
        raise RuntimeError(
            f"Blender real-mesh build failed (exit {proc.returncode}):\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )

    print(proc.stdout.strip())
    print(f"\nDone! isolate={t_iso:.2f}s | cnn={t_cnn:.2f}s | blender={t_blend:.2f}s")
    print(f"Editable real-mesh .blend: {blend_out}")
    print(f"Real object preview:       {render_before}")
    if render_deformed:
        print(f"Live deform proof preview: {render_deformed}")


if __name__ == "__main__":
    main()

"""End-to-end real-scan reconstruction CLI: Phone Scan -> Trained 3D CNN -> Editable Blender 5.3.

Supports Polycam / KIRI Engine / LiDAR exports (`.glb`, `.gltf`, `.ply`, `.obj`, `.stl`).
Automatically handles:
  1. glTF Y-up -> Z-up axis conversion (for `.glb` / `.gltf` phone scans)
  2. Tabletop plane removal + central foreground object isolation (DBSCAN)
  3. Metric scale conversion (meters -> millimeters)
  4. 3D CNN inference (`VoxelAmodalUNet3D`) + primitive fitting -> `AssemblySpec` JSON
  5. Sculta `.step` + quad preview export AND native Blender 5.3 slider-editable `.blend`
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
import trimesh

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scan2blend.blender_compiler import build_editable_blend, verify_blend_editability  # noqa: E402
from scan2blend.canonicalize import canonicalize_point_cloud  # noqa: E402
from scan2blend.feature_extract import voxelize_scan_input  # noqa: E402
from scan2blend.models import VoxelAmodalUNet3D  # noqa: E402
from scan2blend.reconstruct import reconstruct_assembly_from_voxel_predictions  # noqa: E402
from scan2blend.scan_simulator import CLASS_TO_PRIMITIVE  # noqa: E402
from scan2blend.sculta_compiler import build_sculta_artifacts  # noqa: E402


def _isolate_foreground_from_table(pts_mm: np.ndarray) -> np.ndarray:
    """Remove a large flat tabletop plane and isolate the central scanned object via DBSCAN."""
    if len(pts_mm) < 300:
        return pts_mm

    ext = pts_mm.max(axis=0) - pts_mm.min(axis=0)
    diag = float(np.linalg.norm(ext))
    plane_thresh = max(3.0, diag * 0.012)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts_mm.astype(np.float64))
    plane_model, inliers = pcd.segment_plane(
        distance_threshold=plane_thresh,
        ransac_n=3,
        num_iterations=500,
    )

    inlier_ratio = len(inliers) / max(len(pts_mm), 1)
    # Only strip a dominant flat tabletop (>30% of scan points)
    if inlier_ratio < 0.30:
        return pts_mm

    a, b, c, d = plane_model
    n = np.array([a, b, c], dtype=np.float64)
    n_len = max(float(np.linalg.norm(n)), 1e-12)
    n /= n_len
    d /= n_len
    if n[2] < 0.0:
        n, d = -n, -d

    # Ensure plane is roughly horizontal (tabletop)
    if n[2] < 0.75:
        return pts_mm

    above_mask = (pts_mm @ n + d) > (plane_thresh * 1.35)
    pts_above = pts_mm[above_mask]
    if len(pts_above) < 120:
        return pts_mm

    # Cluster points above the table and keep the central foreground object
    pcd_a = o3d.geometry.PointCloud()
    pcd_a.points = o3d.utility.Vector3dVector(pts_above.astype(np.float64))
    eps = max(12.0, diag * 0.022)
    labels = np.asarray(pcd_a.cluster_dbscan(eps=eps, min_points=25))

    scan_xy_center = np.median(pts_mm[:, :2], axis=0)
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

    if best_lbl is None:
        return pts_above

    isolated = pts_above[labels == best_lbl]
    print(
        f"[reconstruct_scan] Isolated foreground object: "
        f"{len(pts_mm)} raw pts -> {len(pts_above)} above table -> {len(isolated)} object pts"
    )
    return isolated.astype(np.float32)


def load_points(
    path: Path,
    *,
    num_surface_samples: int = 30000,
    isolate_table: bool = True,
    target_size_mm: float | None = None,
) -> np.ndarray:
    """Load scan points in Z-up millimeters, converting glTF Y-up and isolating from tabletop."""
    ext = path.suffix.lower()
    if ext in {".glb", ".gltf"}:
        loaded = trimesh.load(str(path))
        mesh = loaded.to_geometry() if isinstance(loaded, trimesh.Scene) else loaded
        if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
            raise ValueError(f"glTF file has no triangle faces: {path}")
        pts_raw, _ = trimesh.sample.sample_surface(mesh, num_surface_samples)
        # Standard glTF 2.0 is Y-up; convert to Z-up: (x, y, z) -> (x, -z, y)
        pts = np.stack([pts_raw[:, 0], -pts_raw[:, 2], pts_raw[:, 1]], axis=1).astype(np.float32)
        print(f"[reconstruct_scan] Loaded glTF (Y-up -> Z-up), sampled {len(pts)} pts")
    elif ext in {".ply", ".obj", ".stl"}:
        mesh = o3d.io.read_triangle_mesh(str(path))
        if mesh.has_triangles():
            pts = np.asarray(
                mesh.sample_points_uniformly(number_of_points=num_surface_samples).points,
                dtype=np.float32,
            )
        elif ext == ".ply":
            cloud = o3d.io.read_point_cloud(str(path))
            pts = np.asarray(cloud.points, dtype=np.float32)
        else:
            raise ValueError(f"Mesh has no faces: {path}")
    elif ext == ".pcd":
        cloud = o3d.io.read_point_cloud(str(path))
        pts = np.asarray(cloud.points, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported scan format: {ext}")

    if len(pts) < 20:
        raise ValueError("Scan contains too few points")

    # Auto-convert meter-scale scans (common in Polycam/KIRI) into millimeters
    diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    if 0.0 < diag < 10.0:
        print(f"[reconstruct_scan] Detected meter-scale scan (diag={diag:.3f} m) -> converting to mm")
        pts = pts * 1000.0

    if isolate_table:
        pts = _isolate_foreground_from_table(pts)

    # Optional explicit physical height/extent override (useful when uncalibrated photogrammetry
    # exports in arbitrary scale rather than true metric LiDAR)
    if target_size_mm is not None and target_size_mm > 0:
        cur_max = float((pts.max(axis=0) - pts.min(axis=0)).max())
        if cur_max > 1e-3:
            pts = pts * (target_size_mm / cur_max)
            print(f"[reconstruct_scan] Scaled object max dimension to {target_size_mm:.1f} mm")

    return pts


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconstruct editable Blender model from a 3D scan")
    parser.add_argument("--scan", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--name", default=None)
    parser.add_argument("--no-remove-table", action="store_true")
    parser.add_argument("--target-size-mm", type=float, default=None, help="Optional real-world max size in mm")
    parser.add_argument("--skip-blender", action="store_true")
    parser.add_argument("--skip-sculta", action="store_true")
    parser.add_argument("--verify", action="store_true", help="Run +25% live Blender slider editability check")
    args = parser.parse_args()

    name = args.name or args.scan.stem
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    times: dict[str, float] = {}

    t = time.perf_counter()
    pts_mm = load_points(
        args.scan,
        isolate_table=not args.no_remove_table,
        target_size_mm=args.target_size_mm,
    )
    # Save isolated foreground scan (in meters!) so Blender's ghost overlay aligns cleanly
    iso_ply = args.out / f"{name}_isolated_scan.ply"
    iso_pcd = o3d.geometry.PointCloud()
    iso_pcd.points = o3d.utility.Vector3dVector((pts_mm * 0.001).astype(np.float64))
    o3d.io.write_point_cloud(str(iso_ply), iso_pcd)

    canon_pts, canon_normals, xform, _ = canonicalize_point_cloud(
        pts_mm,
        remove_table=False,  # tabletop already cleanly stripped above
        align_xy_pca=True,
    )
    vox = voxelize_scan_input(canon_pts, canon_normals, grid_size=64)
    times["load/clean/voxelize"] = time.perf_counter() - t

    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = VoxelAmodalUNet3D(base_ch=int(checkpoint.get("base_ch") or 24)).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()

    x = torch.as_tensor(vox, dtype=torch.float32, device=device).unsqueeze(0)
    t = time.perf_counter()
    with torch.no_grad():
        output = model(x)
        occ_prob = torch.sigmoid(output["occ_logits"])[0, 0].cpu().numpy()
        prim_preds = torch.argmax(output["prim_logits"], dim=1)[0].cpu().numpy()
        part_emb = output["part_emb"][0].cpu().numpy()
    times["cnn_inference"] = time.perf_counter() - t

    occ_mask = occ_prob >= 0.5
    vals, cnts = np.unique(prim_preds[occ_mask], return_counts=True)
    class_summary = {CLASS_TO_PRIMITIVE.get(int(v), str(v)): int(c) for v, c in zip(vals, cnts)}
    print(f"[reconstruct_scan] CNN predicted {int(occ_mask.sum())} solid voxels -> {class_summary}")

    t = time.perf_counter()
    spec = reconstruct_assembly_from_voxel_predictions(
        occ_prob,
        prim_preds,
        part_emb,
        xform,
        args.out,
        name=name,
        reference_scan_path=iso_ply.name,
        raw_pts_mm=pts_mm,
    )
    json_path = args.out / f"{name}.json"
    spec.save_json(json_path)
    times["primitive_fitting"] = time.perf_counter() - t

    outputs = [json_path, iso_ply]
    if not args.skip_sculta:
        t = time.perf_counter()
        has_freeform = any(p.primitive == "freeform" for p in spec.parts)
        try:
            result = build_sculta_artifacts(
                spec,
                args.out,
                export_step=not has_freeform,
                export_preview=True,
                export_freeform_meshes=False,
                strict=False,
            )
            outputs.extend(
                [p for p in (getattr(result, "step_path", None), getattr(result, "preview_png_path", None)) if p]
            )
        except Exception as exc:
            print(f"[reconstruct_scan] Sculta optional export skipped: {exc}")
        times["sculta_cad"] = time.perf_counter() - t

    if not args.skip_blender:
        blend = args.out / f"{name}_editable.blend"
        png = args.out / f"{name}_blender.png"
        t = time.perf_counter()
        build_editable_blend(json_path, blend, render_png_path=png)
        times["blender_build"] = time.perf_counter() - t
        outputs.extend([blend, png])

        if args.verify:
            t = time.perf_counter()
            report = verify_blend_editability(
                blend,
                report_json_path=args.out / f"{name}_editability.json",
                after_render_path=args.out / f"{name}_blender_after_plus25pct.png",
            )
            times["blender_verify"] = time.perf_counter() - t
            print(f"[reconstruct_scan] Editability +25% test passed: {report['all_parts_editable_and_valid']}")

    print(f"\nReconstruction complete: {name} | device={device}")
    print(f"Reconstructed parts: {[(p.id, p.primitive, p.params) for p in spec.parts]}")
    for label, seconds in times.items():
        print(f"  {label}: {seconds:.2f}s")
    print("Outputs:")
    for path in outputs:
        print(f"  {path}")


if __name__ == "__main__":
    main()

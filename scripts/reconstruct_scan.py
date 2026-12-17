from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import open3d as o3d
import torch

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT / "src"))

from scan2blend.canonicalize import canonicalize_point_cloud
from scan2blend.feature_extract import voxelize_scan_input
from scan2blend.models import VoxelAmodalUNet3D
from scan2blend.reconstruct import reconstruct_assembly_from_voxel_predictions
from scan2blend.sculta_compiler import build_sculta_artifacts
from scan2blend.blender_compiler import build_editable_blend


def load_points(path: Path) -> np.ndarray:
    ext = path.suffix.lower()
    if ext in {".ply", ".obj", ".glb", ".stl"}:
        mesh = o3d.io.read_triangle_mesh(str(path))
        if mesh.has_triangles():
            points = np.asarray(mesh.sample_points_uniformly(number_of_points=12000).points)
        elif ext == ".ply":
            cloud = o3d.io.read_point_cloud(str(path))
            points = np.asarray(cloud.points)
        else:
            raise ValueError(f"Mesh has no faces: {path}")
    elif ext == ".pcd":
        cloud = o3d.io.read_point_cloud(str(path))
        points = np.asarray(cloud.points)
    else:
        raise ValueError(f"Unsupported scan format: {ext}")
    if len(points) < 20:
        raise ValueError("Scan contains too few points")
    pts = points.astype(np.float32)
    # Auto-convert scans exported in meters (e.g. Polycam/KIRI) into millimeters
    diag = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    if 0.0 < diag < 3.0:
        print(f"[reconstruct_scan] Detected meter-scale scan (diag={diag:.3f} m) -> converting to mm")
        pts = pts * 1000.0
    return pts


def main() -> None:
    parser = argparse.ArgumentParser(description="Reconstruct editable geometry from a 3D scan")
    parser.add_argument("--scan", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--name", default=None)
    parser.add_argument("--no-remove-table", action="store_true")
    parser.add_argument("--skip-blender", action="store_true")
    parser.add_argument("--skip-sculta", action="store_true")
    args = parser.parse_args()
    name = args.name or args.scan.stem
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    times: dict[str, float] = {}
    t = time.perf_counter()
    pts = load_points(args.scan)
    canon_pts, canon_normals, xform, _ = canonicalize_point_cloud(
        pts, remove_table=not args.no_remove_table, align_xy_pca=True
    )
    vox = voxelize_scan_input(canon_pts, canon_normals, grid_size=64)
    times["load/canonicalize/voxelize"] = time.perf_counter() - t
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
    times["inference"] = time.perf_counter() - t
    t = time.perf_counter()
    spec = reconstruct_assembly_from_voxel_predictions(
        occ_prob, prim_preds, part_emb, xform, args.out, name=name,
        reference_scan_path=str(args.scan.resolve()),
    )
    json_path = args.out / f"{name}.json"
    spec.save_json(json_path)
    times["reconstruction"] = time.perf_counter() - t
    outputs = [json_path]
    if not args.skip_sculta:
        t = time.perf_counter()
        result = build_sculta_artifacts(spec, args.out, export_step=True, export_preview=True,
                                        export_freeform_meshes=False, strict=False)
        times["sculta"] = time.perf_counter() - t
        outputs.extend(
            [p for p in (getattr(result, "step_path", None), getattr(result, "preview_png_path", None)) if p]
        )
    if not args.skip_blender:
        blend = args.out / f"{name}_editable.blend"
        png = args.out / f"{name}_blender.png"
        t = time.perf_counter()
        build_editable_blend(json_path, blend, render_png_path=png)
        times["blender"] = time.perf_counter() - t
        outputs.extend([blend, png])
    print(f"Reconstruction: {name} | device={device}")
    for label, seconds in times.items():
        print(f"  {label}: {seconds:.2f}s")
    print("Outputs:")
    for path in outputs:
        print(f"  {path}")


if __name__ == "__main__":
    main()

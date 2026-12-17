"""Batch Synthetic Dataset Factory for 2.5D Multi-View & 3D Volumetric CNNs.

Generates paired `(corrupted or clean scan tensors) <-> (pixel & voxel GT labels
+ AssemblySpec JSON)` with strict object-level train/val/test splits to prevent
data leakage across augmented scans.
"""

from __future__ import annotations

import json
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import open3d as o3d

from .assembly_generator import generate_random_assembly
from .canonicalize import canonicalize_point_cloud
from .feature_extract import extract_cnn_inputs, extract_ground_truth_targets
from .scan_simulator import simulate_tabletop_scan
from .sculta_compiler import export_world_part_meshes


def _assign_split(index: int, total: int) -> str:
    val_start = int(total * 0.80)
    test_start = int(total * 0.90)
    if index < val_start:
        return "train"
    if index < test_start:
        return "val"
    return "test"


def generate_object_scans(
    object_index: int,
    seed: int,
    split: str,
    out_dir: str,
    *,
    scans_per_object: int = 1,
    mode: str = "corrupted",
    img_size: int = 128,
    grid_size: int = 64,
    save_ply: bool = False,
) -> list[dict[str, Any]]:
    """Build one unique 3D object and simulate `scans_per_object` augmented scans of it.

    All scans of the same underlying object stay strictly in the same `split`
    (train/val/test) to prevent train-test leakage.
    """
    out_root = Path(out_dir)
    split_dir = out_root / split
    split_dir.mkdir(parents=True, exist_ok=True)

    obj_name = f"obj_{seed:05d}"
    spec = generate_random_assembly(seed, name=obj_name, min_parts=3, max_parts=5)
    spec_path = split_dir / f"{obj_name}.json"
    spec.save_json(spec_path)

    records: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix=f"sculta_{obj_name}_") as tmp:
        world_part_paths = export_world_part_meshes(spec, Path(tmp) / "parts", strict=True)

        for scan_idx in range(scans_per_object):
            t0 = time.perf_counter()
            scan_seed = seed * 97 + scan_idx * 31 + 7
            sample_name = obj_name if scans_per_object == 1 else f"{obj_name}_s{scan_idx:02d}"

            scan = simulate_tabletop_scan(spec, world_part_paths, seed=scan_seed, mode=mode)
            canon_pts, canon_normals, xform, _ = canonicalize_point_cloud(
                scan.points_mm,
                remove_table=(mode == "corrupted"),
                align_xy_pca=True,
            )
            inputs = extract_cnn_inputs(
                canon_pts,
                canon_normals,
                img_size=img_size,
                grid_size=grid_size,
            )
            targets = extract_ground_truth_targets(
                spec,
                world_part_paths,
                xform,
                scan.world_perturbation_R,
                img_size=img_size,
                grid_size=grid_size,
            )

            npz_path = split_dir / f"{sample_name}.npz"
            np.savez_compressed(
                npz_path,
                mv_input=inputs.mv_input,
                mv_target_prim=targets.mv_target_prim,
                mv_target_part=targets.mv_target_part,
                vox_input=inputs.vox_input,
                vox_target_occ=targets.vox_target_occ,
                vox_target_prim=targets.vox_target_prim,
                vox_target_part=targets.vox_target_part,
                canon_rotation=np.asarray(xform.rotation_3x3, dtype=np.float32),
                canon_center_mm=np.asarray(xform.center_mm, dtype=np.float32),
                canon_scale_mm=np.float32(xform.scale_mm),
                world_pert_R=scan.world_perturbation_R.astype(np.float32),
            )

            ply_rel: str | None = None
            if save_ply and scan_idx == 0:
                ply_path = split_dir / f"{sample_name}_scan.ply"
                pcd = o3d.geometry.PointCloud()
                pcd.points = o3d.utility.Vector3dVector(canon_pts.astype(np.float64))
                pcd.normals = o3d.utility.Vector3dVector(canon_normals.astype(np.float64))
                o3d.io.write_point_cloud(str(ply_path), pcd)
                ply_rel = str(ply_path.relative_to(out_root)).replace("\\", "/")

            dt = round(time.perf_counter() - t0, 3)
            records.append(
                {
                    "object_index": object_index,
                    "scan_index": scan_idx,
                    "seed": seed,
                    "scan_seed": scan_seed,
                    "object_name": obj_name,
                    "name": sample_name,
                    "split": split,
                    "mode": mode,
                    "npz": str(npz_path.relative_to(out_root)).replace("\\", "/"),
                    "spec_json": str(spec_path.relative_to(out_root)).replace("\\", "/"),
                    "scan_ply": ply_rel,
                    "num_parts": len(spec.parts),
                    "num_cutters": len(spec.cutters),
                    "primitives": [p.primitive for p in spec.parts],
                    "scan_points": int(len(canon_pts)),
                    "occupied_voxels": int(targets.vox_target_occ.sum()),
                    "npz_kb": round(npz_path.stat().st_size / 1024.0, 1),
                    "elapsed_s": dt,
                }
            )
    return records


def generate_one_sample(
    sample_index: int,
    seed: int,
    split: str,
    out_dir: str,
    *,
    mode: str = "corrupted",
    img_size: int = 128,
    grid_size: int = 64,
    save_ply: bool = False,
) -> dict[str, Any]:
    """Backwards-compatible helper generating 1 scan of 1 object."""
    return generate_object_scans(
        sample_index,
        seed,
        split,
        out_dir,
        scans_per_object=1,
        mode=mode,
        img_size=img_size,
        grid_size=grid_size,
        save_ply=save_ply,
    )[0]


def build_dataset(
    out_dir: str | Path,
    *,
    num_objects: int = 100,
    scans_per_object: int = 1,
    start_seed: int = 1000,
    mode: str = "corrupted",
    img_size: int = 128,
    grid_size: int = 64,
    workers: int = 4,
    save_ply_first_n: int = 5,
) -> dict[str, Any]:
    """Generate a full sharded train/val/test dataset and write `manifest.jsonl`.

    For val/test objects we always generate 1 canonical evaluation scan; for
    train objects we generate `scans_per_object` distinct augmented scans.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    records: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    jobs = []
    for i in range(num_objects):
        split = _assign_split(i, num_objects)
        k_scans = scans_per_object if split == "train" else 1
        jobs.append((i, start_seed + i, split, k_scans, i < save_ply_first_n))

    if workers <= 1:
        for idx, seed, split, k_scans, save_ply in jobs:
            try:
                recs = generate_object_scans(
                    idx,
                    seed,
                    split,
                    str(out),
                    scans_per_object=k_scans,
                    mode=mode,
                    img_size=img_size,
                    grid_size=grid_size,
                    save_ply=save_ply,
                )
                records.extend(recs)
            except Exception as exc:
                errors.append({"seed": seed, "error": str(exc)})
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(
                    generate_object_scans,
                    idx,
                    seed,
                    split,
                    str(out),
                    scans_per_object=k_scans,
                    mode=mode,
                    img_size=img_size,
                    grid_size=grid_size,
                    save_ply=save_ply,
                ): seed
                for idx, seed, split, k_scans, save_ply in jobs
            }
            for fut in as_completed(futs):
                seed = futs[fut]
                try:
                    records.extend(fut.result())
                except Exception as exc:
                    errors.append({"seed": seed, "error": str(exc)})

    records.sort(key=lambda r: (r["object_index"], r["scan_index"]))
    manifest_path = out / "manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")

    total_s = round(time.perf_counter() - t_start, 2)
    total_mb = round(sum(r["npz_kb"] for r in records) / 1024.0, 2)
    summary = {
        "out_dir": str(out),
        "mode": mode,
        "requested_objects": num_objects,
        "train_scans_per_object": scans_per_object,
        "succeeded_samples": len(records),
        "failed_objects": len(errors),
        "splits": {
            s: sum(1 for r in records if r["split"] == s)
            for s in ("train", "val", "test")
        },
        "total_npz_mb": total_mb,
        "avg_npz_kb": round(sum(r["npz_kb"] for r in records) / max(len(records), 1), 1),
        "wall_time_s": total_s,
        "sec_per_sample": round(total_s / max(len(records), 1), 3),
        "errors": errors[:10],
    }
    (out / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary

"""Phase 1 End-to-End Vertical Slice Demo & Verification.

Generates 3 diverse random multi-part 3D assemblies (universal category-free
combinations of boxes, cylinders, cones, spheres, hollow shells, bevels,
subtractive Boolean cutouts, and curved organic accents), compiles each with:
  1. Native `sculta` -> watertight `.glb`, `.step`, per-part `.obj`, quad `.png`
  2. Native Blender 5.3 -> slider-editable `.blend` + preview render
  3. Automated headless Blender 5.3 editability test (+25% slider perturbation)
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scan2blend.assembly_generator import generate_random_assembly  # noqa: E402
from scan2blend.blender_compiler import (  # noqa: E402
    build_editable_blend,
    verify_blend_editability,
)
from scan2blend.sculta_compiler import build_sculta_artifacts  # noqa: E402


def main() -> None:
    out_root = ROOT / "outputs" / "phase1_demo"
    out_root.mkdir(parents=True, exist_ok=True)

    seeds = [101, 202, 303]
    summary = []

    for seed in seeds:
        t0 = time.perf_counter()
        spec = generate_random_assembly(seed, min_parts=3, max_parts=5)
        sample_dir = out_root / spec.name
        sample_dir.mkdir(parents=True, exist_ok=True)

        # 1. Build with Sculta (GLB, STEP, quad preview, and freeform local OBJs)
        sculta_art = build_sculta_artifacts(
            spec,
            sample_dir,
            export_step=True,
            export_preview=True,
            export_freeform_meshes=True,
            strict=True,
        )

        # Attach relative paths for freeform part meshes + ghost reference scan
        updated_parts = []
        for part in spec.parts:
            if part.id in sculta_art.part_mesh_paths:
                rel = sculta_art.part_mesh_paths[part.id].relative_to(sample_dir)
                updated_parts.append(part.model_copy(update={"mesh_path": str(rel).replace("\\", "/")}))
            else:
                updated_parts.append(part)

        spec_for_blend = spec.model_copy(
            update={
                "parts": updated_parts,
                "reference_scan_path": sculta_art.glb_path.name,
            }
        )
        json_path = spec_for_blend.save_json(sample_dir / f"{spec.name}.json")
        t_sculta = time.perf_counter() - t0

        # 2. Build editable .blend in Blender 5.3
        t1 = time.perf_counter()
        blend_res = build_editable_blend(
            json_path,
            sample_dir / f"{spec.name}_editable.blend",
            render_png_path=sample_dir / f"{spec.name}_blender_before.png",
        )
        t_blend = time.perf_counter() - t1

        # 3. Automatically reopen .blend, drag sliders +25%, verify clean updates!
        t2 = time.perf_counter()
        verify_report = verify_blend_editability(
            blend_res.blend_path,
            report_json_path=sample_dir / f"{spec.name}_editability.json",
            after_render_path=sample_dir / f"{spec.name}_blender_after_plus25pct.png",
        )
        t_verify = time.perf_counter() - t2

        row = {
            "name": spec.name,
            "parts": len(spec.parts),
            "primitives": [p.primitive for p in spec.parts],
            "cutters": len(spec.cutters),
            "sculta_s": round(t_sculta, 3),
            "blender_build_s": round(t_blend, 3),
            "verify_s": round(t_verify, 3),
            "all_parts_editable_and_valid": verify_report["all_parts_editable_and_valid"],
            "blend_path": str(blend_res.blend_path),
            "sculta_quad_png": str(sculta_art.preview_png_path),
            "blender_before_png": str(blend_res.render_path),
            "blender_after_png": str(sample_dir / f"{spec.name}_blender_after_plus25pct.png"),
        }
        summary.append(row)
        print(
            f"[OK] {spec.name}: parts={row['primitives']}, cutters={row['cutters']} | "
            f"sculta={row['sculta_s']}s, blend={row['blender_build_s']}s | "
            f"editable={row['all_parts_editable_and_valid']}"
        )

    summary_path = out_root / "phase1_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nPhase 1 complete! Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()

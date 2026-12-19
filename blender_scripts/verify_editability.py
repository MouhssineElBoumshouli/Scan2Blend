"""Automated Blender 5.3 Editability Verification Test.

Reopens a compiled `.blend` file headlessly, measures every part's baseline
evaluated geometry, programmatically drags its Geometry Nodes parameter sliders
by +25% (and cutter sliders by +20%), re-evaluates the dependency graph, and
asserts that every part updates cleanly without degenerate/empty meshes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=str, required=True)
    parser.add_argument("--render-after", type=str, default=None)
    return parser.parse_args(argv)


def _measure_evaluated(obj: bpy.types.Object) -> dict[str, Any]:
    depsgraph = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(depsgraph)
    mesh = ev.to_mesh()
    try:
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.transform(ev.matrix_world)
        verts = len(bm.verts)
        faces = len(bm.faces)
        non_manifold_edges = sum(1 for e in bm.edges if not e.is_manifold)
        volume_m3 = abs(bm.calc_volume()) if faces > 0 else 0.0
        bm.free()
        return {
            "verts": verts,
            "faces": faces,
            "non_manifold_edges": non_manifold_edges,
            "volume_mm3": round(volume_m3 * 1e9, 2),
        }
    finally:
        ev.to_mesh_clear()


def _scale_numeric_gn_sliders(mod: bpy.types.NodesModifier, factor: float) -> dict[str, list[float]]:
    changed: dict[str, list[float]] = {}
    ng = mod.node_group
    if ng is None:
        return changed
    use_v53 = hasattr(mod, "properties") and hasattr(mod.properties, "inputs")
    for item in ng.interface.items_tree:
        if item.item_type == "SOCKET" and item.in_out == "INPUT":
            if item.socket_type == "NodeSocketFloat" and "(mm)" in item.name:
                if use_v53:
                    sock = getattr(mod.properties.inputs, item.identifier)
                    old_val = float(sock.value)
                    new_val = round(old_val * factor, 3)
                    sock.value = new_val
                else:
                    old_val = float(mod[item.identifier])
                    new_val = round(old_val * factor, 3)
                    mod[item.identifier] = new_val
                changed[item.name] = [old_val, new_val]
    return changed


def main() -> None:
    args = _parse_args()
    parts = [o for o in bpy.data.objects if "scan2blend_primitive" in o]
    cutters = [o for o in bpy.data.objects if "scan2blend_cutter" in o]

    baseline: dict[str, Any] = {}
    for obj in parts:
        baseline[obj.name] = {
            "primitive": obj["scan2blend_primitive"],
            **_measure_evaluated(obj),
        }

    # Perturb sliders: +25% on parametric parts, +20% on cutters
    slider_changes: dict[str, Any] = {}
    for obj in parts:
        gn = obj.modifiers.get("Parametric_Dimensions")
        if gn is not None and gn.type == "NODES":
            slider_changes[obj.name] = _scale_numeric_gn_sliders(gn, 1.25)
            obj.update_tag()
        elif obj["scan2blend_primitive"] == "freeform":
            # Deform the Lattice control points (Edit-mode cage deformation)
            lat_mod = obj.modifiers.get("Organic_Lattice_Cage")
            if lat_mod is not None and lat_mod.object is not None:
                lat_data = lat_mod.object.data
                for pt in lat_data.points:
                    pt.co_deform.z *= 1.25
                slider_changes[obj.name] = {"Lattice Cage Points Z": [1.0, 1.25]}
                lat_data.update_tag()
                lat_mod.object.update_tag()
                obj.update_tag()

    for c_obj in cutters:
        gn = c_obj.modifiers.get("Cutter_Dimensions")
        if gn is not None and gn.type == "NODES":
            slider_changes[c_obj.name] = _scale_numeric_gn_sliders(gn, 1.20)
            c_obj.update_tag()

    bpy.context.view_layer.update()

    after: dict[str, Any] = {}
    all_passed = True
    part_results: list[dict[str, Any]] = []
    for obj in parts:
        m_after = _measure_evaluated(obj)
        after[obj.name] = m_after
        m_before = baseline[obj.name]
        vol_changed = abs(m_after["volume_mm3"] - m_before["volume_mm3"]) > 1.0
        valid_mesh = m_after["verts"] > 0 and m_after["faces"] > 0
        passed = vol_changed and valid_mesh
        all_passed = all_passed and passed
        part_results.append(
            {
                "part_id": obj.name,
                "primitive": m_before["primitive"],
                "before_volume_mm3": m_before["volume_mm3"],
                "after_volume_mm3": m_after["volume_mm3"],
                "after_verts": m_after["verts"],
                "after_faces": m_after["faces"],
                "after_non_manifold_edges": m_after["non_manifold_edges"],
                "sliders_changed": slider_changes.get(obj.name, {}),
                "passed": passed,
            }
        )

    report = {
        "blend_file": bpy.data.filepath,
        "part_count": len(parts),
        "cutter_count": len(cutters),
        "all_parts_editable_and_valid": all_passed,
        "parts": part_results,
    }
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[verify_editability] all_passed={all_passed} -> {report_path}")

    if args.render_after:
        rp = Path(args.render_after)
        rp.parent.mkdir(parents=True, exist_ok=True)
        scene = bpy.context.scene
        scene.render.engine = "BLENDER_EEVEE"
        scene.render.resolution_x = 800
        scene.render.resolution_y = 600
        scene.render.filepath = str(rp)
        bpy.ops.render.render(write_still=True)
        print(f"[verify_editability] Rendered after-edit preview -> {rp}")

    if not all_passed:
        sys.exit(2)


if __name__ == "__main__":
    main()

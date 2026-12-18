"""Native Blender 5.3 Real-Mesh Preserving Compiler (Keeps 4K Textures & Exact Geometry).

Usage:
    blender --background --factory-startup --python-exit-code 1 \
        --python blender_scripts/build_real_mesh_blend.py -- \
        --scan path/to/18_12_2026.glb \
        --labels path/to/cnn_labels.npz \
        --out path/to/output_real_editable.blend \
        [--render path/to/before.png] \
        [--render-deformed path/to/after_deform.png]

Unlike primitive replacement (which replaces scans with generic cubes/cylinders),
this compiler operates directly on the user's real scanned mesh:
  1. Imports the original scan natively (preserving all UVs and 4K PBR textures).
  2. Deletes ONLY table and background vertices via `bmesh` + `KDTree`, keeping
     100% of the real object's exact curves, taper, and 4K texture.
  3. Cuts the object straight at floor level, closes the base (never the open top of
     a cup), and centers it on the Blender floor at (0, 0, 0). See real_mesh_cleanup.py.
  4. Writes CNN-predicted primitive classes (`CNN_Cylinder`, `CNN_Box`, etc.) and
     part IDs (`CNN_Part_01`, ...) as Blender Vertex Groups. With 2+ parts, each part
     becomes its own visible object and the whole object is kept, hidden.
  5. Attaches live non-destructive modifiers right onto the real textured mesh:
     `Edit_Lattice_Cage`, `Edit_Taper`, `Edit_Stretch`, `Edit_Twist`, `Edit_Smooth`
     plus a hidden clean-quad `Sculpt_Quad_Copy` ready for Sculpt Mode.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Quaternion, Vector
from mathutils.kdtree import KDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))

from real_mesh_cleanup import cut_out_object  # noqa: E402
from real_mesh_parts import export_glb, pull_apart, render_part_colors, split_into_parts  # noqa: E402

PRIM_GROUP_NAMES: dict[int, str] = {
    1: "CNN_Box",
    2: "CNN_Cylinder",
    3: "CNN_Cone",
    4: "CNN_Sphere",
    5: "CNN_Freeform",
    6: "CNN_Cutout",
}


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    p = argparse.ArgumentParser(description="Build real-mesh editable Blender 5.3 scene")
    p.add_argument("--scan", required=True, type=str)
    p.add_argument("--labels", required=True, type=str)
    p.add_argument("--out", required=True, type=str)
    p.add_argument("--render", default=None, type=str)
    p.add_argument("--render-parts", default=None, type=str)
    p.add_argument("--export-glb", default=None, type=str)
    p.add_argument("--render-deformed", default=None, type=str)
    return p.parse_args(argv)


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.unit_settings.length_unit = "MILLIMETERS"


def _make_collection(name: str, parent: bpy.types.Collection | None = None) -> bpy.types.Collection:
    col = bpy.data.collections.new(name)
    if parent is None:
        bpy.context.scene.collection.children.link(col)
    else:
        parent.children.link(col)
    return col


def _link_only(obj: bpy.types.Object, col: bpy.types.Collection) -> None:
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def _import_scan_mesh(scan_path: Path) -> bpy.types.Object:
    """Import original scan natively (preserving 4K textures & UVs) and bake world transform."""
    before = set(bpy.data.objects)
    ext = scan_path.suffix.lower()
    if ext in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(scan_path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(scan_path))
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=str(scan_path))
    else:
        raise ValueError(f"Unsupported scan format: {ext}")

    imported_meshes = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
    if not imported_meshes:
        raise RuntimeError(f"No mesh objects imported from {scan_path}")

    # Bake every imported mesh's world matrix into its vertices so coordinates match fg_pts
    bpy.context.view_layer.update()
    for obj in imported_meshes:
        mw = obj.matrix_world.copy()
        obj.parent = None
        obj.matrix_world = mw
        obj.data.transform(mw)
        obj.matrix_world.identity()

    # Remove empty parent empties imported from glTF hierarchy
    for obj in list(bpy.data.objects):
        if obj not in before and obj.type != "MESH":
            bpy.data.objects.remove(obj, do_unlink=True)

    if len(imported_meshes) == 1:
        main_obj = imported_meshes[0]
    else:
        bpy.ops.object.select_all(action="DESELECT")
        for o in imported_meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = imported_meshes[0]
        bpy.ops.object.join()
        main_obj = bpy.context.view_layer.objects.active

    main_obj.name = "Real_Scanned_Object"
    return main_obj


def _assign_cnn_vertex_groups(
    obj: bpy.types.Object,
    kd: KDTree,
    shift: Vector,
    fg_prim: np.ndarray,
    fg_part: np.ndarray,
) -> dict[int, list[int]]:
    """Assign CNN-predicted primitive classes & part IDs as Blender Vertex Groups."""
    prim_verts: dict[int, list[int]] = {}
    part_verts: dict[int, list[int]] = {}

    for v in obj.data.vertices:
        orig_co = v.co + shift
        _, idx, _ = kd.find(orig_co)
        p_cls = int(fg_prim[idx])
        p_id = int(fg_part[idx])
        prim_verts.setdefault(p_cls, []).append(v.index)
        part_verts.setdefault(p_id, []).append(v.index)

    for p_cls, v_indices in sorted(prim_verts.items()):
        if len(v_indices) >= 20 and p_cls in PRIM_GROUP_NAMES:
            vg = obj.vertex_groups.new(name=PRIM_GROUP_NAMES[p_cls])
            vg.add(v_indices, 1.0, "REPLACE")

    valid_parts: dict[int, list[int]] = {}
    for p_id, v_indices in sorted(part_verts.items()):
        if p_id > 0 and len(v_indices) >= 30:
            vg = obj.vertex_groups.new(name=f"CNN_Part_{p_id:02d}")
            vg.add(v_indices, 1.0, "REPLACE")
            valid_parts[p_id] = v_indices

    return valid_parts


def _attach_live_edit_modifiers(
    obj: bpy.types.Object,
    deformers_col: bpy.types.Collection,
) -> None:
    """Attach live non-destructive Lattice, Taper, Stretch, Twist, and Smooth modifiers."""
    bpy.context.view_layer.update()
    bbox = [Vector(c) for c in obj.bound_box]
    xs = [v.x for v in bbox]
    ys = [v.y for v in bbox]
    zs = [v.z for v in bbox]
    dim = Vector((max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)))
    center = Vector(((min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, (min(zs) + max(zs)) * 0.5))

    # 1. Live 3x3x3 Lattice Deformer Cage (grab cage points to reshape freely!)
    lat_data = bpy.data.lattices.new(f"{obj.name}_Lattice")
    lat_data.points_u = 3
    lat_data.points_v = 3
    lat_data.points_w = 3
    lat_obj = bpy.data.objects.new(f"{obj.name}_Lattice", lat_data)
    deformers_col.objects.link(lat_obj)
    # The cage follows its object: left behind, it would bend the object as it moves away.
    lat_obj.parent = obj
    lat_obj.location = center
    lat_obj.scale = Vector((max(dim.x * 1.05, 0.01), max(dim.y * 1.05, 0.01), max(dim.z * 1.05, 0.01)))
    lat_obj.display_type = "WIRE"
    lat_obj.hide_render = True

    lat_mod = obj.modifiers.new(name="Edit_Lattice_Cage", type="LATTICE")
    lat_mod.object = lat_obj

    # 2. Live Taper slider (make top wider or narrower!)
    taper = obj.modifiers.new(name="Edit_Taper", type="SIMPLE_DEFORM")
    taper.deform_method = "TAPER"
    taper.deform_axis = "Z"
    taper.factor = 0.0

    # 3. Live Stretch / Squash slider
    stretch = obj.modifiers.new(name="Edit_Stretch", type="SIMPLE_DEFORM")
    stretch.deform_method = "STRETCH"
    stretch.deform_axis = "Z"
    stretch.factor = 0.0

    # 4. Live Twist slider
    twist = obj.modifiers.new(name="Edit_Twist", type="SIMPLE_DEFORM")
    twist.deform_method = "TWIST"
    twist.deform_axis = "Z"
    twist.angle = 0.0

    # 5. Live Smooth slider (smooth out scan bumps!)
    smooth = obj.modifiers.new(name="Edit_Smooth", type="SMOOTH")
    smooth.factor = 0.0
    smooth.iterations = 2


def _create_sculpt_quad_copy(
    src_obj: bpy.types.Object,
    sculpt_col: bpy.types.Collection,
) -> bpy.types.Object:
    """Create a hidden Voxel-Remeshed uniform-quad copy ready for Blender Sculpt Mode."""
    dup_mesh = src_obj.data.copy()
    dup_mesh.name = f"{src_obj.name}_SculptQuad_mesh"
    dup_obj = bpy.data.objects.new(f"{src_obj.name}_SculptQuad", dup_mesh)
    sculpt_col.objects.link(dup_obj)

    bbox = [Vector(c) for c in src_obj.bound_box]
    max_dim = max(
        max(v.x for v in bbox) - min(v.x for v in bbox),
        max(v.y for v in bbox) - min(v.y for v in bbox),
        max(v.z for v in bbox) - min(v.z for v in bbox),
        0.02,
    )
    remesh = dup_obj.modifiers.new(name="Uniform_Quad_Remesh", type="REMESH")
    remesh.mode = "VOXEL"
    remesh.voxel_size = max_dim / 96.0
    remesh.use_smooth_shade = True

    dup_obj.hide_viewport = True
    dup_obj.hide_render = True
    return dup_obj


def _open_ready_to_edit(target: bpy.types.Object, center: Vector, radius: float, rotation: Quaternion) -> None:
    """Make the file open zoomed in, with one visible object selected and its sliders showing."""
    for obj in bpy.context.view_layer.objects:
        obj.select_set(obj == target)
        if obj.type != "MESH":
            # Cages, lamps and camera still work; the eye icon in the list brings them back.
            obj.hide_set(True)
    bpy.context.view_layer.objects.active = target
    for screen in bpy.data.screens:
        for area in screen.areas:
            space = area.spaces.active
            if area.type == "VIEW_3D":
                # Material preview shows the photo texture.
                space.shading.type = "MATERIAL"
                space.region_3d.view_perspective = "PERSP"
                space.region_3d.view_location = center
                space.region_3d.view_rotation = rotation
                space.region_3d.view_distance = radius * 4.0
            elif area.type == "PROPERTIES":
                space.context = "MODIFIER"


def _setup_studio_and_viewport(objs: list[bpy.types.Object], studio_col: bpy.types.Collection) -> None:
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    min_v = Vector((1e9, 1e9, 1e9))
    max_v = Vector((-1e9, -1e9, -1e9))
    for obj in objs:
        ev = obj.evaluated_get(depsgraph)
        for corner in ev.bound_box:
            w = ev.matrix_world @ Vector(corner)
            min_v.x = min(min_v.x, w.x)
            min_v.y = min(min_v.y, w.y)
            min_v.z = min(min_v.z, w.z)
            max_v.x = max(max_v.x, w.x)
            max_v.y = max(max_v.y, w.y)
            max_v.z = max(max_v.z, w.z)

    center = (min_v + max_v) * 0.5
    radius = max((max_v - min_v).length * 0.5, 0.05)

    cam_data = bpy.data.cameras.new("Studio_Camera")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("Studio_Camera", cam_data)
    studio_col.objects.link(cam_obj)
    # 4.6 radii fits the whole bounding sphere in the 4:3 frame, with room for the stretch preview.
    cam_pos = center + Vector((2.1, -2.3, 1.45)).normalized() * radius * 4.6
    cam_obj.location = cam_pos
    cam_obj.rotation_euler = (center - cam_pos).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam_obj

    # Balanced EEVEE lighting so 4K photo textures look natural & crisp
    scale_e = (radius / 0.1) ** 2
    lights = [
        ("Key_Light", Vector((radius * 2.5, -radius * 2.0, radius * 3.0)), 2.2 * scale_e),
        ("Fill_Light", Vector((-radius * 2.5, -radius * 1.5, radius * 1.6)), 1.0 * scale_e),
        ("Rim_Light", Vector((0.0, radius * 2.8, radius * 2.2)), 1.2 * scale_e),
    ]
    for lname, offset, energy in lights:
        ldata = bpy.data.lights.new(lname, type="AREA")
        ldata.energy = energy
        ldata.size = radius * 1.6
        lobj = bpy.data.objects.new(lname, ldata)
        studio_col.objects.link(lobj)
        lobj.location = center + offset
        lobj.rotation_euler = (center - lobj.location).to_track_quat("-Z", "Y").to_euler()

    world = bpy.data.worlds.new("Studio_World")
    bpy.context.scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.14, 0.16, 0.19, 1.0)
        bg.inputs["Strength"].default_value = 0.45

    _open_ready_to_edit(objs[-1], center, radius, (center - cam_pos).to_track_quat("-Z", "Y"))


def main() -> None:
    args = _parse_args()
    scan_path = Path(args.scan).resolve()
    labels_path = Path(args.labels).resolve()
    out_blend = Path(args.out).resolve()

    with np.load(labels_path) as data:
        fg_pts = data["fg_pts"].astype(np.float32)
        fg_prim = data["fg_prim"].astype(np.uint8)
        fg_part = data["fg_part"].astype(np.uint8)
        fg_match_radius = float(data["fg_match_radius"])
        table_plane = data["table_plane"].astype(np.float32)
        table_cut_height = float(data["table_cut_height"])

    _clear_scene()

    root_col = _make_collection("Scan2Blend_Real_Editable")
    obj_col = _make_collection("Editable_Object", root_col)
    deformers_col = _make_collection("Deformers", root_col)
    sculpt_col = _make_collection("Sculpt_Quad_Copy", root_col)
    studio_col = _make_collection("Studio", root_col)

    main_obj = _import_scan_mesh(scan_path)
    _link_only(main_obj, obj_col)

    kd, shift = cut_out_object(
        main_obj, fg_pts, fg_match_radius, table_plane, table_cut_height
    )
    _assign_cnn_vertex_groups(main_obj, kd, shift, fg_prim, fg_part)

    parts_col = _make_collection("CNN_Parts", root_col)
    parts = split_into_parts(main_obj, kd, shift, fg_part, parts_col)
    editable_objs: list[bpy.types.Object] = parts or [main_obj]
    for obj in [main_obj, *parts]:
        _attach_live_edit_modifiers(obj, deformers_col)
    _create_sculpt_quad_copy(main_obj, sculpt_col)
    if parts:
        for obj in (main_obj, main_obj.modifiers["Edit_Lattice_Cage"].object):
            obj.hide_viewport = obj.hide_render = True

    _setup_studio_and_viewport(editable_objs, studio_col)

    # Pack all 4K textures directly inside the .blend file so it is self-contained!
    try:
        bpy.ops.file.pack_all()
    except Exception:
        pass

    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    print(f"[build_real_mesh_blend] Saved self-contained real-mesh .blend -> {out_blend}")

    if args.export_glb:
        export_glb(editable_objs, str(Path(args.export_glb).resolve()))

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 800
    scene.render.resolution_y = 600

    if args.render:
        rp = Path(args.render).resolve()
        rp.parent.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(rp)
        bpy.ops.render.render(write_still=True)
        print(f"[build_real_mesh_blend] Rendered real object preview -> {rp}")

    if args.render_parts and parts:
        render_part_colors(str(Path(args.render_parts).resolve()))

    if args.render_deformed:
        # Prove live non-destructive deformation in-memory (without overwriting the clean .blend!)
        if parts:
            pull_apart(parts)
        for eo in [] if parts else editable_objs:
            taper = eo.modifiers.get("Edit_Taper")
            stretch = eo.modifiers.get("Edit_Stretch")
            if taper is not None:
                taper.factor = 0.35
            if stretch is not None:
                stretch.factor = 0.10
        bpy.context.view_layer.update()
        dp = Path(args.render_deformed).resolve()
        dp.parent.mkdir(parents=True, exist_ok=True)
        scene.render.filepath = str(dp)
        bpy.ops.render.render(write_still=True)
        print(f"[build_real_mesh_blend] Rendered live-deformed proof -> {dp}")


if __name__ == "__main__":
    main()

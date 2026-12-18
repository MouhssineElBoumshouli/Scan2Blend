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
  3. Drops floating stray mesh islands, gently fills an open bottom boundary loop
     if present (never capping the open top of a hollow cup/glass!), and centers
     the object cleanly on the Blender floor at (0, 0, 0).
  4. Writes CNN-predicted primitive classes (`CNN_Cylinder`, `CNN_Box`, etc.) and
     part IDs (`CNN_Part_01`, ...) as Blender Vertex Groups, and splits distinct
     multi-part objects into separate textured Blender objects when K >= 2.
  5. Attaches live non-destructive modifiers right onto the real textured mesh:
     `Edit_Lattice_Cage`, `Edit_Taper`, `Edit_Stretch`, `Edit_Twist`, `Edit_Smooth`
     plus a hidden clean-quad `Sculpt_Quad_Copy` ready for Sculpt Mode.
"""

from __future__ import annotations

import argparse
import sys
from collections import deque
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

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


def _filter_connected_islands(bm: bmesh.types.BMesh, min_fraction: float = 0.03) -> None:
    """Drop tiny floating disconnected islands left after deleting the table."""
    bm.verts.ensure_lookup_table()
    visited = set()
    components: list[list[bmesh.types.BMVert]] = []

    for v in bm.verts:
        if v.index in visited:
            continue
        comp: list[bmesh.types.BMVert] = []
        q: deque[bmesh.types.BMVert] = deque([v])
        visited.add(v.index)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for e in cur.link_edges:
                other = e.other_vert(cur)
                if other.index not in visited:
                    visited.add(other.index)
                    q.append(other)
        components.append(comp)

    if len(components) <= 1:
        return

    total_v = sum(len(c) for c in components)
    largest_len = max(len(c) for c in components)
    min_keep = max(int(total_v * min_fraction), int(largest_len * 0.08))
    to_delete = [v for c in components if len(c) < min_keep for v in c]
    if to_delete:
        bmesh.ops.delete(bm, geom=to_delete, context="VERTS")


def _clean_table_and_recenter(
    obj: bpy.types.Object,
    fg_pts: np.ndarray,
    fg_match_radius: float,
    table_plane: np.ndarray,
    table_cut_height: float,
) -> tuple[KDTree, Vector]:
    """Delete table/background verts via bmesh while keeping 100% of UVs & 4K textures."""
    kd = KDTree(len(fg_pts))
    for i, pt in enumerate(fg_pts):
        kd.insert((float(pt[0]), float(pt[1]), float(pt[2])), i)
    kd.balance()

    a, b, c, d = [float(x) for x in table_plane]

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()

    verts_to_delete = []
    for v in bm.verts:
        _, _, dist = kd.find(v.co)
        plane_h = a * v.co.x + b * v.co.y + c * v.co.z + d
        if dist > fg_match_radius or plane_h <= table_cut_height:
            verts_to_delete.append(v)

    before_v = len(bm.verts)
    if verts_to_delete and len(verts_to_delete) < before_v - 30:
        bmesh.ops.delete(bm, geom=verts_to_delete, context="VERTS")

    # Note: Polycam/glTF meshes split vertices along UV atlas seams into many valid charts!
    # Only drop microscopic dust specks (<8 verts), NEVER valid UV chart islands.
    bm.verts.ensure_lookup_table()
    visited = set()
    dust_verts = []
    for v in bm.verts:
        if v.index in visited:
            continue
        comp = []
        q = deque([v])
        visited.add(v.index)
        while q:
            cur = q.popleft()
            comp.append(cur)
            for e in cur.link_edges:
                ot = e.other_vert(cur)
                if ot.index not in visited:
                    visited.add(ot.index)
                    q.append(ot)
        if len(comp) < 8:
            dust_verts.extend(comp)
    if dust_verts:
        bmesh.ops.delete(bm, geom=dust_verts, context="VERTS")
    bm.verts.ensure_lookup_table()
    if len(bm.verts) < 20:
        bm.free()
        raise RuntimeError("Table filtering removed almost all vertices; check scan alignment.")

    # Compute clean recenter shift: mesh local origin at true 3D center, while
    # obj.location.z = height/2 places the bottom cleanly on the Z=0 floor!
    # Centered local origin makes Edit_Taper, Edit_Stretch, and Edit_Twist deform symmetrically.
    xs = [v.co.x for v in bm.verts]
    ys = [v.co.y for v in bm.verts]
    zs = [v.co.z for v in bm.verts]
    obj_height = max(max(zs) - min(zs), 1e-4)
    shift = Vector((0.5 * (min(xs) + max(xs)), 0.5 * (min(ys) + max(ys)), 0.5 * (min(zs) + max(zs))))

    for v in bm.verts:
        v.co -= shift

    # Gently fill open bottom boundary edges ONLY (never touch the open top rim of a cup/glass!)
    bottom_z_thresh = -0.5 * obj_height + obj_height * 0.10
    bottom_edges = [
        e
        for e in bm.edges
        if e.is_boundary
        and e.verts[0].co.z < bottom_z_thresh
        and e.verts[1].co.z < bottom_z_thresh
    ]
    if len(bottom_edges) >= 3:
        try:
            bmesh.ops.holes_fill(bm, edges=bottom_edges, sides=0)
        except Exception:
            pass

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.normal_update()
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    obj.location = Vector((0.0, 0.0, 0.5 * obj_height))

    for poly in obj.data.polygons:
        poly.use_smooth = True
    # Polycam glTF sets use_backface_culling=True which hides flipped photogrammetry faces!
    for mat in obj.data.materials:
        if mat is not None:
            mat.use_backface_culling = False

    print(
        f"[build_real_mesh_blend] Preserved real mesh: {before_v} raw verts -> "
        f"{len(obj.data.vertices)} object verts, {len(obj.data.polygons)} faces, "
        f"{len(obj.data.materials)} material(s)"
    )
    return kd, shift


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


def _split_into_real_parts(
    base_obj: bpy.types.Object,
    valid_parts: dict[int, list[int]],
    parts_col: bpy.types.Collection,
) -> list[bpy.types.Object]:
    """Split a multi-part real textured mesh into separate named textured Blender objects."""
    part_objs: list[bpy.types.Object] = []
    for part_id, keep_indices in sorted(valid_parts.items()):
        keep_set = set(keep_indices)
        dup_mesh = base_obj.data.copy()
        dup_mesh.name = f"RealPart_{part_id:02d}_mesh"
        dup_obj = bpy.data.objects.new(f"RealPart_{part_id:02d}", dup_mesh)
        parts_col.objects.link(dup_obj)

        bm = bmesh.new()
        bm.from_mesh(dup_obj.data)
        bm.verts.ensure_lookup_table()
        del_v = [v for v in bm.verts if v.index not in keep_set]
        if del_v:
            bmesh.ops.delete(bm, geom=del_v, context="VERTS")
        bm.normal_update()
        bm.to_mesh(dup_obj.data)
        bm.free()
        dup_obj.data.update()
        part_objs.append(dup_obj)
    return part_objs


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
    lat_obj.location = obj.matrix_world @ center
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
    cam_pos = center + Vector((radius * 2.1, -radius * 2.3, radius * 1.45))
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

    # Set any existing 3D viewport shading to MATERIAL preview so 4K texture displays immediately
    for screen in bpy.data.screens:
        for area in screen.areas:
            if area.type == "VIEW_3D":
                for space in area.spaces:
                    if space.type == "VIEW_3D":
                        space.shading.type = "MATERIAL"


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

    kd, shift = _clean_table_and_recenter(
        main_obj, fg_pts, fg_match_radius, table_plane, table_cut_height
    )
    valid_parts = _assign_cnn_vertex_groups(main_obj, kd, shift, fg_prim, fg_part)

    # Always keep the intact real textured mesh visible & editable; if >=2 distinct
    # parts are detected, ALSO provide face-based split parts in an optional hidden collection
    _attach_live_edit_modifiers(main_obj, deformers_col)
    _create_sculpt_quad_copy(main_obj, sculpt_col)
    editable_objs: list[bpy.types.Object] = [main_obj]

    if len(valid_parts) >= 2:
        parts_col = _make_collection("CNN_Split_Parts", root_col)
        part_objs = _split_into_real_parts(main_obj, valid_parts, parts_col)
        for po in part_objs:
            po.location = main_obj.location.copy()
            po.hide_viewport = True
            po.hide_render = True

    _setup_studio_and_viewport(editable_objs, studio_col)

    # Pack all 4K textures directly inside the .blend file so it is self-contained!
    try:
        bpy.ops.file.pack_all()
    except Exception:
        pass

    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    print(f"[build_real_mesh_blend] Saved self-contained real-mesh .blend -> {out_blend}")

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

    if args.render_deformed:
        # Prove live non-destructive deformation in-memory (without overwriting the clean .blend!)
        for eo in editable_objs:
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

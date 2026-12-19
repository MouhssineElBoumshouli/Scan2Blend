"""Native Blender 5.3 Parametric Compiler (`AssemblySpec` JSON -> Editable `.blend`).

Usage:
    blender --background --factory-startup --python-exit-code 1 \
        --python blender_scripts/build_blend.py -- path/to/model.json path/to/out.blend \
        [--render path/to/preview.png]

Creates a genuinely modifiable `.blend` scene with:
- Organized Collections: `Parts`, `Cutters`, `Deformers`, `Reference_Scan`
- Live Geometry Nodes sliders (in millimeters!) on every geometric part AND cutter
- Non-destructive `SOLIDIFY`, `BOOLEAN` (EXACT), `BEVEL`, `SUBSURF`, and `LATTICE` modifiers
- Faint wireframe ghost overlay of the raw scan (when `reference_scan_path` is provided)
- Clean studio lighting & isometric camera ready for inspection or rendering
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import bpy
from mathutils import Euler, Vector

MM_TO_M = 0.001


def _parse_args() -> argparse.Namespace:
    argv = sys.argv
    if "--" in argv:
        argv = argv[argv.index("--") + 1 :]
    else:
        argv = []
    parser = argparse.ArgumentParser(description="Compile AssemblySpec JSON to editable .blend")
    parser.add_argument("spec_json", type=str, help="Path to AssemblySpec JSON")
    parser.add_argument("out_blend", type=str, help="Path to output .blend file")
    parser.add_argument("--render", type=str, default=None, help="Optional preview PNG output")
    return parser.parse_args(argv)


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


def _create_material(mat_spec: dict[str, Any]) -> bpy.types.Material:
    name = mat_spec.get("name", "mat_default")
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name=name)
    if mat.node_tree is None:
        mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        r, g, b = mat_spec.get("color_rgb", [0.65, 0.72, 0.80])
        bsdf.inputs["Base Color"].default_value = (float(r), float(g), float(b), 1.0)
        bsdf.inputs["Metallic"].default_value = float(mat_spec.get("metallic", 0.1))
        bsdf.inputs["Roughness"].default_value = float(mat_spec.get("roughness", 0.4))
    return mat


def _add_float_input(
    ng: bpy.types.NodeTree,
    name: str,
    default: float,
    min_val: float,
    max_val: float,
) -> bpy.types.NodeTreeInterfaceSocket:
    sock = ng.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketFloat")
    sock.default_value = float(default)
    sock.min_value = float(min_val)
    sock.max_value = float(max_val)
    return sock


def _add_int_input(
    ng: bpy.types.NodeTree,
    name: str,
    default: int,
    min_val: int,
    max_val: int,
) -> bpy.types.NodeTreeInterfaceSocket:
    sock = ng.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketInt")
    sock.default_value = int(default)
    sock.min_value = int(min_val)
    sock.max_value = int(max_val)
    return sock


def _add_bool_input(
    ng: bpy.types.NodeTree,
    name: str,
    default: bool,
) -> bpy.types.NodeTreeInterfaceSocket:
    sock = ng.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketBool")
    sock.default_value = bool(default)
    return sock


def _add_material_input(
    ng: bpy.types.NodeTree,
    name: str = "Material",
) -> bpy.types.NodeTreeInterfaceSocket:
    return ng.interface.new_socket(name=name, in_out="INPUT", socket_type="NodeSocketMaterial")


def _mm_to_m_node(ng: bpy.types.NodeTree, in_socket: Any, loc: tuple[float, float]) -> Any:
    mul = ng.nodes.new("ShaderNodeMath")
    mul.operation = "MULTIPLY"
    mul.location = loc
    mul.inputs[1].default_value = MM_TO_M
    ng.links.new(in_socket, mul.inputs[0])
    return mul.outputs["Value"]


def _get_or_create_box_gn() -> bpy.types.NodeTree:
    name = "GN_Parametric_Box"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]

    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    _add_float_input(ng, "Size X (mm)", 80.0, 2.0, 1000.0)
    _add_float_input(ng, "Size Y (mm)", 60.0, 2.0, 1000.0)
    _add_float_input(ng, "Size Z (mm)", 40.0, 2.0, 1000.0)
    _add_bool_input(ng, "Open Top (for Shell)", False)
    _add_material_input(ng, "Material")

    gin = ng.nodes.new("NodeGroupInput")
    gin.location = (-700, 0)
    gout = ng.nodes.new("NodeGroupOutput")
    gout.location = (650, 0)

    sx_m = _mm_to_m_node(ng, gin.outputs["Size X (mm)"], (-460, 180))
    sy_m = _mm_to_m_node(ng, gin.outputs["Size Y (mm)"], (-460, 40))
    sz_m = _mm_to_m_node(ng, gin.outputs["Size Z (mm)"], (-460, -100))

    comb = ng.nodes.new("ShaderNodeCombineXYZ")
    comb.location = (-240, 80)
    ng.links.new(sx_m, comb.inputs["X"])
    ng.links.new(sy_m, comb.inputs["Y"])
    ng.links.new(sz_m, comb.inputs["Z"])

    cube = ng.nodes.new("GeometryNodeMeshCube")
    cube.location = (-40, 80)
    ng.links.new(comb.outputs["Vector"], cube.inputs["Size"])

    # Optional open-top deletion for hollow boxes (driven by Open Top boolean)
    normal = ng.nodes.new("GeometryNodeInputNormal")
    normal.location = (-240, -220)
    sep = ng.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-60, -220)
    ng.links.new(normal.outputs["Normal"], sep.inputs["Vector"])

    gt = ng.nodes.new("ShaderNodeMath")
    gt.operation = "GREATER_THAN"
    gt.location = (110, -220)
    gt.inputs[1].default_value = 0.9
    ng.links.new(sep.outputs["Z"], gt.inputs[0])

    band = ng.nodes.new("FunctionNodeBooleanMath")
    band.operation = "AND"
    band.location = (270, -200)
    ng.links.new(gt.outputs["Value"], band.inputs[0])
    ng.links.new(gin.outputs["Open Top (for Shell)"], band.inputs[1])

    delete = ng.nodes.new("GeometryNodeDeleteGeometry")
    delete.domain = "FACE"
    delete.location = (260, 80)
    ng.links.new(cube.outputs["Mesh"], delete.inputs["Geometry"])
    ng.links.new(band.outputs["Boolean"], delete.inputs["Selection"])

    set_mat = ng.nodes.new("GeometryNodeSetMaterial")
    set_mat.location = (450, 80)
    ng.links.new(delete.outputs["Geometry"], set_mat.inputs["Geometry"])
    ng.links.new(gin.outputs["Material"], set_mat.inputs["Material"])
    ng.links.new(set_mat.outputs["Geometry"], gout.inputs["Geometry"])
    return ng


def _get_or_create_cylinder_gn() -> bpy.types.NodeTree:
    name = "GN_Parametric_Cylinder"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]

    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    _add_float_input(ng, "Radius (mm)", 25.0, 1.0, 500.0)
    _add_float_input(ng, "Height (mm)", 50.0, 2.0, 1000.0)
    _add_int_input(ng, "Segments", 48, 8, 128)
    _add_bool_input(ng, "Open Top (for Shell)", False)
    _add_material_input(ng, "Material")

    gin = ng.nodes.new("NodeGroupInput")
    gin.location = (-680, 0)
    gout = ng.nodes.new("NodeGroupOutput")
    gout.location = (650, 0)

    r_m = _mm_to_m_node(ng, gin.outputs["Radius (mm)"], (-440, 140))
    h_m = _mm_to_m_node(ng, gin.outputs["Height (mm)"], (-440, -20))

    cyl = ng.nodes.new("GeometryNodeMeshCylinder")
    cyl.location = (-180, 80)
    ng.links.new(gin.outputs["Segments"], cyl.inputs["Vertices"])
    ng.links.new(r_m, cyl.inputs["Radius"])
    ng.links.new(h_m, cyl.inputs["Depth"])

    band = ng.nodes.new("FunctionNodeBooleanMath")
    band.operation = "AND"
    band.location = (60, -140)
    ng.links.new(cyl.outputs["Top"], band.inputs[0])
    ng.links.new(gin.outputs["Open Top (for Shell)"], band.inputs[1])

    delete = ng.nodes.new("GeometryNodeDeleteGeometry")
    delete.domain = "FACE"
    delete.location = (220, 80)
    ng.links.new(cyl.outputs["Mesh"], delete.inputs["Geometry"])
    ng.links.new(band.outputs["Boolean"], delete.inputs["Selection"])

    set_mat = ng.nodes.new("GeometryNodeSetMaterial")
    set_mat.location = (430, 80)
    ng.links.new(delete.outputs["Geometry"], set_mat.inputs["Geometry"])
    ng.links.new(gin.outputs["Material"], set_mat.inputs["Material"])
    ng.links.new(set_mat.outputs["Geometry"], gout.inputs["Geometry"])
    return ng


def _get_or_create_cone_gn() -> bpy.types.NodeTree:
    name = "GN_Parametric_Cone"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]

    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    _add_float_input(ng, "Bottom Radius (mm)", 25.0, 0.0, 500.0)
    _add_float_input(ng, "Top Radius (mm)", 10.0, 0.0, 500.0)
    _add_float_input(ng, "Height (mm)", 40.0, 2.0, 1000.0)
    _add_int_input(ng, "Segments", 48, 8, 128)
    _add_material_input(ng, "Material")

    gin = ng.nodes.new("NodeGroupInput")
    gin.location = (-680, 0)
    gout = ng.nodes.new("NodeGroupOutput")
    gout.location = (460, 0)

    rb_m = _mm_to_m_node(ng, gin.outputs["Bottom Radius (mm)"], (-420, 160))
    rt_m = _mm_to_m_node(ng, gin.outputs["Top Radius (mm)"], (-420, 20))
    h_m = _mm_to_m_node(ng, gin.outputs["Height (mm)"], (-420, -120))

    cone = ng.nodes.new("GeometryNodeMeshCone")
    cone.location = (-120, 60)
    ng.links.new(gin.outputs["Segments"], cone.inputs["Vertices"])
    ng.links.new(rt_m, cone.inputs["Radius Top"])
    ng.links.new(rb_m, cone.inputs["Radius Bottom"])
    ng.links.new(h_m, cone.inputs["Depth"])

    set_mat = ng.nodes.new("GeometryNodeSetMaterial")
    set_mat.location = (180, 60)
    ng.links.new(cone.outputs["Mesh"], set_mat.inputs["Geometry"])
    ng.links.new(gin.outputs["Material"], set_mat.inputs["Material"])
    ng.links.new(set_mat.outputs["Geometry"], gout.inputs["Geometry"])
    return ng


def _get_or_create_sphere_gn() -> bpy.types.NodeTree:
    name = "GN_Parametric_Sphere"
    if name in bpy.data.node_groups:
        return bpy.data.node_groups[name]

    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket(name="Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
    _add_float_input(ng, "Radius (mm)", 20.0, 1.0, 500.0)
    _add_float_input(ng, "Scale X", 1.0, 0.1, 5.0)
    _add_float_input(ng, "Scale Y", 1.0, 0.1, 5.0)
    _add_float_input(ng, "Scale Z", 1.0, 0.1, 5.0)
    _add_int_input(ng, "Segments", 36, 8, 128)
    _add_material_input(ng, "Material")

    gin = ng.nodes.new("NodeGroupInput")
    gin.location = (-700, 0)
    gout = ng.nodes.new("NodeGroupOutput")
    gout.location = (560, 0)

    r_m = _mm_to_m_node(ng, gin.outputs["Radius (mm)"], (-440, 180))

    sph = ng.nodes.new("GeometryNodeMeshUVSphere")
    sph.location = (-200, 140)
    ng.links.new(gin.outputs["Segments"], sph.inputs["Segments"])
    sph.inputs["Rings"].default_value = 24
    ng.links.new(r_m, sph.inputs["Radius"])

    comb = ng.nodes.new("ShaderNodeCombineXYZ")
    comb.location = (-200, -100)
    ng.links.new(gin.outputs["Scale X"], comb.inputs["X"])
    ng.links.new(gin.outputs["Scale Y"], comb.inputs["Y"])
    ng.links.new(gin.outputs["Scale Z"], comb.inputs["Z"])

    xform = ng.nodes.new("GeometryNodeTransform")
    xform.location = (40, 80)
    ng.links.new(sph.outputs["Mesh"], xform.inputs["Geometry"])
    ng.links.new(comb.outputs["Vector"], xform.inputs["Scale"])

    smooth = ng.nodes.new("GeometryNodeSetShadeSmooth")
    smooth.location = (220, 80)
    ng.links.new(xform.outputs["Geometry"], smooth.inputs["Mesh"])

    set_mat = ng.nodes.new("GeometryNodeSetMaterial")
    set_mat.location = (380, 80)
    ng.links.new(smooth.outputs["Mesh"], set_mat.inputs["Geometry"])
    ng.links.new(gin.outputs["Material"], set_mat.inputs["Material"])
    ng.links.new(set_mat.outputs["Geometry"], gout.inputs["Geometry"])
    return ng


def _set_gn_inputs(mod: bpy.types.NodesModifier, values_by_name: dict[str, Any]) -> None:
    """Assign Geometry Nodes modifier socket values cleanly by human-readable socket name.

    Supports Blender 5.3+ (`mod.properties.inputs.<id>.value`) with fallback to
    Blender 4.x (`mod[id]`).
    """
    ng = mod.node_group
    use_v53 = hasattr(mod, "properties") and hasattr(mod.properties, "inputs")
    for item in ng.interface.items_tree:
        if item.item_type == "SOCKET" and item.in_out == "INPUT":
            if item.name in values_by_name:
                val = values_by_name[item.name]
                if use_v53:
                    getattr(mod.properties.inputs, item.identifier).value = val
                else:
                    mod[item.identifier] = val


def _apply_world_transform(obj: bpy.types.Object, transform: dict[str, Any]) -> None:
    cx, cy, cz = transform.get("center_mm", [0.0, 0.0, 0.0])
    rx, ry, rz = transform.get("rotation_deg", [0.0, 0.0, 0.0])
    obj.location = Vector((cx * MM_TO_M, cy * MM_TO_M, cz * MM_TO_M))
    obj.rotation_mode = "XYZ"
    obj.rotation_euler = Euler(
        (math.radians(rx), math.radians(ry), math.radians(rz)), "XYZ"
    )


def _create_lattice_deformer(
    target_obj: bpy.types.Object,
    deformers_col: bpy.types.Collection,
) -> bpy.types.Object:
    """Wrap an organic/freeform mesh with a live 3x3x3 Blender Lattice cage deformer."""
    bpy.context.view_layer.update()
    bbox_local = [Vector(corner) for corner in target_obj.bound_box]
    xs = [v.x for v in bbox_local]
    ys = [v.y for v in bbox_local]
    zs = [v.z for v in bbox_local]
    dim = Vector((max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)))
    center_local = Vector(((min(xs) + max(xs)) * 0.5, (min(ys) + max(ys)) * 0.5, (min(zs) + max(zs)) * 0.5))

    lat_data = bpy.data.lattices.new(f"{target_obj.name}_Lattice")
    lat_data.points_u = 3
    lat_data.points_v = 3
    lat_data.points_w = 3
    lat_obj = bpy.data.objects.new(f"{target_obj.name}_Lattice", lat_data)
    deformers_col.objects.link(lat_obj)

    lat_obj.location = target_obj.matrix_world @ center_local
    lat_obj.rotation_euler = target_obj.rotation_euler.copy()
    lat_obj.scale = Vector((max(dim.x * 1.05, 0.005), max(dim.y * 1.05, 0.005), max(dim.z * 1.05, 0.005)))
    lat_obj.hide_render = True

    lat_mod = target_obj.modifiers.new(name="Organic_Lattice_Cage", type="LATTICE")
    lat_mod.object = lat_obj
    return lat_obj


def _build_part(
    part: dict[str, Any],
    spec_dir: Path,
    parts_col: bpy.types.Collection,
    deformers_col: bpy.types.Collection,
) -> bpy.types.Object:
    pid = part["id"]
    prim = part["primitive"]
    params = part.get("params", {})
    mat = _create_material(part.get("material", {}))

    if prim == "freeform":
        mesh_rel = part.get("mesh_path")
        mesh_file = (spec_dir / mesh_rel).resolve() if mesh_rel else None
        if mesh_file is None or not mesh_file.is_file():
            raise FileNotFoundError(
                f"Freeform part '{pid}' requires an existing mesh_path (got: {mesh_rel})"
            )
        before = set(bpy.data.objects)
        bpy.ops.wm.obj_import(filepath=str(mesh_file), forward_axis="Y", up_axis="Z")
        imported = [o for o in bpy.data.objects if o not in before and o.type == "MESH"]
        if not imported:
            raise RuntimeError(f"Failed to import freeform mesh: {mesh_file}")
        obj = imported[0]
        obj.name = pid
        # Sculta OBJ exports in model units (mm); convert vertices to Blender meters
        for v in obj.data.vertices:
            v.co *= MM_TO_M
        obj.data.update()
        _link_only(obj, parts_col)
        _apply_world_transform(obj, part.get("transform", {}))
        obj.data.materials.clear()
        obj.data.materials.append(mat)
        for poly in obj.data.polygons:
            poly.use_smooth = True

        sub = obj.modifiers.new(name="Smooth_Subsurf", type="SUBSURF")
        sub.levels = 1
        sub.render_levels = 2
        _create_lattice_deformer(obj, deformers_col)
        obj["scan2blend_primitive"] = "freeform"
        obj["scan2blend_role"] = part.get("semantic_role", "organic")
        return obj

    # Geometric parametric primitive backed by live Geometry Nodes sliders
    mesh = bpy.data.meshes.new(f"{pid}_mesh")
    obj = bpy.data.objects.new(pid, mesh)
    parts_col.objects.link(obj)
    _apply_world_transform(obj, part.get("transform", {}))
    obj.data.materials.append(mat)

    gn_mod = obj.modifiers.new(name="Parametric_Dimensions", type="NODES")

    if prim == "box":
        gn_mod.node_group = _get_or_create_box_gn()
        shell_t = float(params.get("shell_t", 0.0))
        bevel_w = float(params.get("bevel_w", 0.0))
        _set_gn_inputs(
            gn_mod,
            {
                "Size X (mm)": float(params["sx"]),
                "Size Y (mm)": float(params["sy"]),
                "Size Z (mm)": float(params["sz"]),
                "Open Top (for Shell)": shell_t > 0.05,
                "Material": mat,
            },
        )
        if shell_t > 0.05:
            sol = obj.modifiers.new(name="Wall_Thickness", type="SOLIDIFY")
            sol.thickness = shell_t * MM_TO_M
            sol.offset = -1.0
            sol.use_even_offset = True
        if bevel_w > 0.05:
            bev = obj.modifiers.new(name="Edge_Bevel", type="BEVEL")
            bev.width = bevel_w * MM_TO_M
            bev.segments = 3
            bev.limit_method = "ANGLE"
            bev.angle_limit = math.radians(30.0)

    elif prim == "cylinder":
        gn_mod.node_group = _get_or_create_cylinder_gn()
        shell_t = float(params.get("shell_t", 0.0))
        bevel_w = float(params.get("bevel_w", 0.0))
        _set_gn_inputs(
            gn_mod,
            {
                "Radius (mm)": float(params["radius"]),
                "Height (mm)": float(params["height"]),
                "Segments": 48,
                "Open Top (for Shell)": shell_t > 0.05,
                "Material": mat,
            },
        )
        if shell_t > 0.05:
            sol = obj.modifiers.new(name="Wall_Thickness", type="SOLIDIFY")
            sol.thickness = shell_t * MM_TO_M
            sol.offset = -1.0
            sol.use_even_offset = True
        if bevel_w > 0.05:
            bev = obj.modifiers.new(name="Rim_Bevel", type="BEVEL")
            bev.width = bevel_w * MM_TO_M
            bev.segments = 2
            bev.limit_method = "ANGLE"
            bev.angle_limit = math.radians(35.0)

    elif prim == "cone":
        gn_mod.node_group = _get_or_create_cone_gn()
        _set_gn_inputs(
            gn_mod,
            {
                "Bottom Radius (mm)": float(params["r_bottom"]),
                "Top Radius (mm)": float(params["r_top"]),
                "Height (mm)": float(params["height"]),
                "Segments": 48,
                "Material": mat,
            },
        )

    elif prim == "sphere":
        gn_mod.node_group = _get_or_create_sphere_gn()
        _set_gn_inputs(
            gn_mod,
            {
                "Radius (mm)": float(params["radius"]),
                "Scale X": float(params.get("scale_x", 1.0)),
                "Scale Y": float(params.get("scale_y", 1.0)),
                "Scale Z": float(params.get("scale_z", 1.0)),
                "Segments": 36,
                "Material": mat,
            },
        )
    else:
        raise ValueError(f"Unsupported primitive type: {prim}")

    obj["scan2blend_primitive"] = prim
    obj["scan2blend_role"] = part.get("semantic_role", "part")
    return obj


def _build_cutter(
    cutter: dict[str, Any],
    target_obj: bpy.types.Object,
    cutters_col: bpy.types.Collection,
) -> bpy.types.Object:
    cid = cutter["id"]
    ctype = cutter["cutter_type"]
    params = cutter.get("params", {})

    mesh = bpy.data.meshes.new(f"{cid}_mesh")
    c_obj = bpy.data.objects.new(cid, mesh)
    cutters_col.objects.link(c_obj)
    _apply_world_transform(c_obj, cutter.get("transform", {}))
    c_obj.display_type = "WIRE"
    c_obj.hide_render = True

    gn_mod = c_obj.modifiers.new(name="Cutter_Dimensions", type="NODES")
    if ctype == "cylinder":
        gn_mod.node_group = _get_or_create_cylinder_gn()
        _set_gn_inputs(
            gn_mod,
            {
                "Radius (mm)": float(params["radius"]),
                "Height (mm)": float(params["height"]),
                "Segments": 40,
                "Open Top (for Shell)": False,
            },
        )
    elif ctype == "box":
        gn_mod.node_group = _get_or_create_box_gn()
        _set_gn_inputs(
            gn_mod,
            {
                "Size X (mm)": float(params["sx"]),
                "Size Y (mm)": float(params["sy"]),
                "Size Z (mm)": float(params["sz"]),
                "Open Top (for Shell)": False,
            },
        )
    else:
        raise ValueError(f"Unsupported cutter type: {ctype}")

    c_obj["scan2blend_cutter"] = ctype
    c_obj["scan2blend_target"] = target_obj.name

    # Insert Boolean Difference BEFORE Bevel so bevels apply cleanly if desired,
    # or right after Solidify for crisp cutout holes.
    bool_mod = target_obj.modifiers.new(name=f"Cut_{cid}", type="BOOLEAN")
    bool_mod.operation = "DIFFERENCE"
    bool_mod.solver = "EXACT"
    bool_mod.object = c_obj

    # Keep Edge_Bevel / Rim_Bevel after Boolean when present by moving Boolean up if needed
    mod_names = [m.name for m in target_obj.modifiers]
    for bev_name in ("Edge_Bevel", "Rim_Bevel"):
        if bev_name in mod_names:
            bev_idx = mod_names.index(bev_name)
            cur_idx = len(target_obj.modifiers) - 1
            if cur_idx > bev_idx:
                target_obj.modifiers.move(cur_idx, bev_idx)
            break

    return c_obj


def _import_reference_scan(scan_path: Path, ref_col: bpy.types.Collection) -> None:
    if not scan_path.is_file():
        return
    before = set(bpy.data.objects)
    ext = scan_path.suffix.lower()
    if ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(scan_path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(scan_path))
    elif ext == ".ply":
        bpy.ops.wm.ply_import(filepath=str(scan_path))
    else:
        return

    ghost_mat = bpy.data.materials.new(name="Ghost_Scan_Overlay")
    if ghost_mat.node_tree is None:
        ghost_mat.use_nodes = True
    bsdf = ghost_mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        bsdf.inputs["Base Color"].default_value = (0.15, 0.95, 0.45, 1.0)
        bsdf.inputs["Alpha"].default_value = 0.25

    for obj in list(bpy.data.objects):
        if obj not in before:
            _link_only(obj, ref_col)
            obj.name = f"RefScan_{obj.name}"
            obj.display_type = "WIRE"
            obj.hide_viewport = True
            obj.hide_render = True
            if obj.type == "MESH":
                obj.data.materials.clear()
                obj.data.materials.append(ghost_mat)


def _setup_studio_camera_and_lights(parts_objs: list[bpy.types.Object], studio_col: bpy.types.Collection) -> None:
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()

    min_v = Vector((1e9, 1e9, 1e9))
    max_v = Vector((-1e9, -1e9, -1e9))
    for obj in parts_objs:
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

    # Studio Camera
    cam_data = bpy.data.cameras.new("Studio_Camera")
    cam_data.lens = 50.0
    cam_obj = bpy.data.objects.new("Studio_Camera", cam_data)
    studio_col.objects.link(cam_obj)
    cam_pos = center + Vector((radius * 2.3, -radius * 2.5, radius * 1.7))
    cam_obj.location = cam_pos
    direction = center - cam_pos
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.camera = cam_obj

    # Key, Fill, Rim lights (balanced for Blender 5.3 EEVEE physical area falloff at mm/cm scale)
    scale_e = (radius / 0.1) ** 2
    light_specs = [
        ("Key_Light", Vector((radius * 2.5, -radius * 2.0, radius * 3.0)), 2.5 * scale_e),
        ("Fill_Light", Vector((-radius * 2.5, -radius * 1.5, radius * 1.5)), 0.9 * scale_e),
        ("Rim_Light", Vector((0.0, radius * 2.8, radius * 2.2)), 1.4 * scale_e),
    ]
    for lname, lpos, energy in light_specs:
        ldata = bpy.data.lights.new(lname, type="AREA")
        ldata.energy = energy
        ldata.size = radius * 1.4
        lobj = bpy.data.objects.new(lname, ldata)
        studio_col.objects.link(lobj)
        lobj.location = center + lpos
        lobj.rotation_euler = (center - lobj.location).to_track_quat("-Z", "Y").to_euler()

    # Soft studio world background
    world = bpy.data.worlds.new("Studio_World")
    bpy.context.scene.world = world
    if world.node_tree is None:
        world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs["Color"].default_value = (0.12, 0.14, 0.17, 1.0)
        bg.inputs["Strength"].default_value = 0.35


def main() -> None:
    args = _parse_args()
    spec_path = Path(args.spec_json).resolve()
    out_blend = Path(args.out_blend).resolve()
    spec = json.loads(spec_path.read_text(encoding="utf-8"))

    _clear_scene()

    root_col = _make_collection(spec.get("name", "Reconstructed_Assembly"))
    parts_col = _make_collection("Parts", root_col)
    cutters_col = _make_collection("Cutters", root_col)
    deformers_col = _make_collection("Deformers", root_col)
    ref_col = _make_collection("Reference_Scan", root_col)
    studio_col = _make_collection("Studio", root_col)

    part_objects: dict[str, bpy.types.Object] = {}
    for part in spec.get("parts", []):
        obj = _build_part(part, spec_path.parent, parts_col, deformers_col)
        part_objects[part["id"]] = obj

    for cutter in spec.get("cutters", []):
        target_id = cutter["target_part_id"]
        if target_id not in part_objects:
            raise ValueError(f"Cutter '{cutter['id']}' targets missing part '{target_id}'")
        _build_cutter(cutter, part_objects[target_id], cutters_col)

    ref_rel = spec.get("reference_scan_path")
    if ref_rel:
        ref_path = Path(ref_rel)
        if not ref_path.is_absolute():
            ref_path = (spec_path.parent / ref_path).resolve()
        _import_reference_scan(ref_path, ref_col)

    _setup_studio_camera_and_lights(list(part_objects.values()), studio_col)

    out_blend.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_blend))
    print(f"[build_blend] Saved editable .blend -> {out_blend}")

    if args.render:
        render_path = Path(args.render).resolve()
        render_path.parent.mkdir(parents=True, exist_ok=True)
        scene = bpy.context.scene
        scene.render.engine = "BLENDER_EEVEE"
        scene.render.resolution_x = 800
        scene.render.resolution_y = 600
        scene.render.filepath = str(render_path)
        bpy.ops.render.render(write_still=True)
        print(f"[build_blend] Rendered preview -> {render_path}")


if __name__ == "__main__":
    main()

"""Make each part the CNN found its own textured Blender object."""

from __future__ import annotations

from collections import Counter

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree

from real_mesh_cleanup import close_opening, position_key

PART_COLORS = [
    (0.95, 0.45, 0.10, 1.0),
    (0.10, 0.50, 0.95, 1.0),
    (0.20, 0.75, 0.30, 1.0),
    (0.80, 0.20, 0.70, 1.0),
    (0.95, 0.80, 0.15, 1.0),
    (0.20, 0.80, 0.80, 1.0),
]


def _part_of_each_face(obj: bpy.types.Object, kd: KDTree, shift: Vector, fg_part: np.ndarray) -> np.ndarray:
    """Vote with corners and centre, so one big triangle is judged by its whole area."""
    vert_part = [int(fg_part[kd.find(v.co + shift)[1]]) for v in obj.data.vertices]
    result = np.empty(len(obj.data.polygons), dtype=np.int64)
    for poly in obj.data.polygons:
        votes = Counter(vert_part[i] for i in poly.vertices)
        votes[int(fg_part[kd.find(poly.center + shift)[1]])] += 1
        result[poly.index] = votes.most_common(1)[0][0]
    return result


def _edge_key(edge: bmesh.types.BMEdge) -> frozenset:
    return frozenset(position_key(v.co) for v in edge.verts)


def _separate_openings(edges: list[bmesh.types.BMEdge]) -> list[list[bmesh.types.BMEdge]]:
    """Group edges that share a position: a mug handle leaves two openings, not one."""
    at: dict[tuple, list[bmesh.types.BMEdge]] = {}
    for edge in edges:
        for key in _edge_key(edge):
            at.setdefault(key, []).append(edge)
    left, openings = set(edges), []
    while left:
        stack, opening = [left.pop()], []
        while stack:
            edge = stack.pop()
            opening.append(edge)
            for key in _edge_key(edge):
                for other in at[key]:
                    if other in left:
                        left.remove(other)
                        stack.append(other)
        openings.append(opening)
    return openings


def _close_where_parts_met(bm: bmesh.types.BMesh, removed: set[frozenset]) -> None:
    rim = [e for e in bm.edges if e.is_boundary and _edge_key(e) in removed]
    middle = np.mean([v.co for v in bm.verts], axis=0)
    for opening in _separate_openings(rim):
        points = np.array([v.co for e in opening for v in e.verts])
        center = points.mean(axis=0)
        normal = np.linalg.svd(points - center, full_matrices=False)[2][2]
        if normal @ (center - middle) < 0:
            normal = -normal
        close_opening(bm, opening, Vector(normal.tolist()))


def _move_origin_to_center(obj: bpy.types.Object) -> None:
    # Taper, stretch and twist pivot on the origin, so each part needs its own.
    coords = np.array([v.co for v in obj.data.vertices])
    center = Vector(((coords.min(axis=0) + coords.max(axis=0)) / 2).tolist())
    obj.data.transform(Matrix.Translation(-center))
    obj.location = obj.location + center


def split_into_parts(
    whole: bpy.types.Object,
    kd: KDTree,
    shift: Vector,
    fg_part: np.ndarray,
    collection: bpy.types.Collection,
) -> list[bpy.types.Object]:
    """Return one object per part, body first, or nothing if there is only one part."""
    face_part = _part_of_each_face(whole, kd, shift, fg_part)
    numbers = np.unique(face_part)
    if len(numbers) < 2:
        return []
    objects = []
    for number in numbers:
        part = whole.copy()
        part.data = whole.data.copy()
        part.name = part.data.name = "Part_1_Body" if number == 1 else f"Part_{number}"
        part.color = PART_COLORS[(number - 1) % len(PART_COLORS)]
        collection.objects.link(part)
        bm = bmesh.new()
        bm.from_mesh(part.data)
        bm.faces.ensure_lookup_table()
        others = [bm.faces[i] for i in np.flatnonzero(face_part != number)]
        removed = {_edge_key(e) for face in others for e in face.edges}
        bmesh.ops.delete(bm, geom=others, context="FACES")
        _close_where_parts_met(bm, removed)
        bm.to_mesh(part.data)
        bm.free()
        _move_origin_to_center(part)
        objects.append(part)
    return objects


def pull_apart(parts: list[bpy.types.Object]) -> None:
    """Slide every part away from the body, to show they are separate objects."""
    body = parts[0]
    for part in parts[1:]:
        away = part.location - body.location
        part.location += away.normalized() * max(body.dimensions) * 0.2


def export_glb(objects: list[bpy.types.Object], path: str) -> None:
    for obj in bpy.context.view_layer.objects:
        obj.select_set(obj in objects)
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True)


def render_part_colors(path: str) -> None:
    scene = bpy.context.scene
    engine = scene.render.engine
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.display.shading.light = "STUDIO"
    scene.display.shading.color_type = "OBJECT"
    scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
    scene.render.engine = engine

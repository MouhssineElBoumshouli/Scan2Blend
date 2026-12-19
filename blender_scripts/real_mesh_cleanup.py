"""Cut the scanned object out of its room and close its base, keeping UVs and texture."""

from __future__ import annotations

import bmesh
import bpy
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree

DUST_VERTS = 8
MAX_GAP_FRACTION = 0.25


def position_key(co: Vector) -> tuple[float, ...]:
    return tuple(round(c, 6) for c in co)


def _connected_components(bm: bmesh.types.BMesh) -> list[list[bmesh.types.BMVert]]:
    """Group verts that hang together, treating verts at the same spot as joined.

    glTF splits vertices along texture seams. Without this, a flat patch of lid made of
    a few big triangles looks like a loose speck.
    """
    twins: dict[tuple[float, ...], list[bmesh.types.BMVert]] = {}
    for vert in bm.verts:
        twins.setdefault(position_key(vert.co), []).append(vert)
    seen: set[bmesh.types.BMVert] = set()
    components = []
    for start in bm.verts:
        if start in seen:
            continue
        seen.add(start)
        component, stack = [], [start]
        while stack:
            vert = stack.pop()
            component.append(vert)
            linked = [edge.other_vert(vert) for edge in vert.link_edges]
            for other in linked + twins[position_key(vert.co)]:
                if other not in seen:
                    seen.add(other)
                    stack.append(other)
        components.append(component)
    return components


def _drop_dust(bm: bmesh.types.BMesh) -> None:
    dust = [v for c in _connected_components(bm) if len(c) < DUST_VERTS for v in c]
    if dust:
        bmesh.ops.delete(bm, geom=dust, context="VERTS")


def _cut_at_floor(bm: bmesh.types.BMesh, plane: np.ndarray, cut_height: float) -> list[bmesh.types.BMEdge]:
    """Slice straight through the mesh just above the floor; return the open rim."""
    normal = Vector(plane[:3].tolist())
    point = normal * (cut_height - float(plane[3]))
    result = bmesh.ops.bisect_plane(
        bm,
        geom=bm.verts[:] + bm.edges[:] + bm.faces[:],
        dist=1e-7,
        plane_co=point,
        plane_no=normal,
        clear_inner=True,
    )
    return [g for g in result["geom_cut"] if isinstance(g, bmesh.types.BMEdge) and g.is_valid]


def _welded_rim_copy(bm: bmesh.types.BMesh, rim: list[bmesh.types.BMEdge]) -> list[bmesh.types.BMEdge]:
    """Copy the rim with matching points joined.

    The original is split at every texture seam, so it is not a closed loop.
    """
    welded: dict[tuple[float, ...], bmesh.types.BMVert] = {}
    edges: list[bmesh.types.BMEdge] = []
    for edge in rim:
        ends = []
        for vert in edge.verts:
            key = position_key(vert.co)
            if key not in welded:
                welded[key] = bm.verts.new(vert.co)
            ends.append(welded[key])
        if ends[0] is not ends[1] and bm.edges.get(ends) is None:
            edges.append(bm.edges.new(ends))
    return edges


def _bridge_gaps(bm: bmesh.types.BMesh, edges: list[bmesh.types.BMEdge]) -> None:
    """Join the loose ends left where the scan itself has a small hole at the rim."""
    verts = {v for e in edges for v in e.verts}
    size = max((a.co - b.co).length for a in list(verts)[:1] for b in verts)
    loose = [v for v in verts if len(v.link_edges) == 1]
    while len(loose) >= 2:
        end = loose.pop()
        nearest = min(loose, key=lambda v: (v.co - end.co).length)
        if (nearest.co - end.co).length < MAX_GAP_FRACTION * size and bm.edges.get((end, nearest)) is None:
            edges.append(bm.edges.new((end, nearest)))
            loose.remove(nearest)


def close_opening(bm: bmesh.types.BMesh, rim: list[bmesh.types.BMEdge], outward: Vector) -> int:
    """Fill an opening with flat faces in the rim's own colour. Returns the faces added."""
    if len(rim) < 3:
        return 0
    uv = bm.loops.layers.uv.active
    rim_uv = rim[0].link_loops[0][uv].uv.copy() if uv and rim[0].link_loops else None
    material = rim[0].link_faces[0].material_index if rim[0].link_faces else 0

    edges = _welded_rim_copy(bm, rim)
    _bridge_gaps(bm, edges)
    filled = bmesh.ops.triangle_fill(bm, edges=edges, use_beauty=True, use_dissolve=False, normal=outward)
    faces = [g for g in filled["geom"] if isinstance(g, bmesh.types.BMFace)]
    for face in faces:
        face.material_index = material
        if rim_uv is not None:
            for loop in face.loops:
                loop[uv].uv = rim_uv
    return len(faces)


def cut_out_object(
    obj: bpy.types.Object,
    fg_pts: np.ndarray,
    match_radius: float,
    plane: np.ndarray,
    cut_height: float,
) -> tuple[KDTree, Vector]:
    """Keep only the object, close its base and stand it on the floor at the origin.

    Returns a lookup over `fg_pts` and the shift from scan to local coordinates.
    """
    kd = KDTree(len(fg_pts))
    for i, pt in enumerate(fg_pts):
        kd.insert(pt.tolist(), i)
    kd.balance()

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    before = len(bm.verts)
    bmesh.ops.delete(bm, geom=[v for v in bm.verts if kd.find(v.co)[2] > match_radius], context="VERTS")
    rim = _cut_at_floor(bm, plane, cut_height)
    _drop_dust(bm)
    if len(bm.verts) < 20:
        bm.free()
        raise RuntimeError("Table filtering removed almost all vertices; check scan alignment.")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    base_faces = close_opening(bm, [e for e in rim if e.is_valid], -Vector(plane[:3].tolist()))

    # Centre the mesh on its own origin so taper, stretch and twist act symmetrically.
    coords = np.array([v.co for v in bm.verts])
    lo, hi = coords.min(axis=0), coords.max(axis=0)
    shift = Vector(((lo + hi) / 2).tolist())
    bmesh.ops.translate(bm, verts=bm.verts, vec=-shift)
    bm.to_mesh(obj.data)
    bm.free()
    obj.location = Vector((0.0, 0.0, float(hi[2] - lo[2]) / 2))

    for poly in obj.data.polygons:
        poly.use_smooth = True
    for mat in obj.data.materials:
        if mat is not None:
            # Polycam turns culling on, which hides any scan triangle that faces inward.
            mat.use_backface_culling = False

    print(
        f"[real_mesh_cleanup] {before} scan verts -> {len(obj.data.vertices)} object verts, "
        f"{len(obj.data.polygons)} faces ({base_faces} added to close the base)"
    )
    return kd, shift

"""Turn the CNN's raw regions into clean object parts.

The CNN proposes regions but over-splits: a plain bottle body comes out in slices.
Real parts (lid, cap, handle) meet the body at an inward crease; false slices cross
smooth surface. So every CNN region, and every group of regions, is a suggestion:
find the cheapest cut near its border (creases are cheap to cut), and accept it only
if the cut really runs along a crease and still matches what the CNN suggested.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, maximum_flow
from scipy.spatial import ConvexHull, cKDTree

WORK_POINTS = 12_000
NEIGHBOURS = 12
NORMAL_NEIGHBOURS = 16
CREASE_SCALE = 0.12
CNN_WEIGHT = 0.3
FLOW_UNITS = 1000
MIN_PART_FRACTION = 0.04
MIN_BLOB_FRACTION = 0.01
MAX_GROUP = 3
MAX_PARTS = 6
OUTSIDE_DEPTH = 0.02
MIN_CUT_CREASE = 0.2
MIN_CNN_AGREEMENT = 0.5


@dataclass(frozen=True)
class SurfaceGraph:
    a: np.ndarray
    b: np.ndarray
    crease: np.ndarray  # 0 on flat or bulging surface, towards 1 in a sharp inward fold
    count: int

    def matrix(self, weights: np.ndarray) -> csr_matrix:
        half = coo_matrix((weights, (self.a, self.b)), shape=(self.count, self.count))
        return (half + half.T).tocsr()


@dataclass(frozen=True)
class Cut:
    inside: np.ndarray  # bool per point, the smaller side
    crease: float  # mean crease along the cut
    agreement: float  # overlap (IoU) with the CNN's suggestion


def build_surface_graph(points: np.ndarray, normals: np.ndarray) -> SurfaceGraph:
    points = points.astype(np.float64)
    _, near = cKDTree(points).query(points, k=NORMAL_NEIGHBOURS + 1)
    same_side = np.einsum("ijk,ik->ij", normals[near], normals) > 0.0
    smooth = (normals[near] * same_side[..., None]).sum(axis=1)
    smooth /= np.maximum(np.linalg.norm(smooth, axis=1, keepdims=True), 1e-12)

    a = np.repeat(np.arange(len(points)), NEIGHBOURS)
    b = near[:, 1 : NEIGHBOURS + 1].ravel()
    pairs = np.unique(np.sort(np.column_stack([a, b]), axis=1), axis=0)
    a, b = pairs[:, 0], pairs[:, 1]
    # Opposite normals are the two faces of a thin wall, not neighbours along the surface.
    along = np.einsum("ij,ij->i", smooth[a], smooth[b]) > -0.3
    a, b = a[along], b[along]
    step = points[b] - points[a]
    step /= np.maximum(np.linalg.norm(step, axis=1, keepdims=True), 1e-12)
    crease = np.clip(-np.einsum("ij,ij->i", smooth[b] - smooth[a], step), 0.0, None)
    return SurfaceGraph(a, b, crease, len(points))


def _cheapest_cut(graph: SurfaceGraph, suggested: np.ndarray) -> np.ndarray:
    """Min-cut: stay close to the suggestion, but move the border onto creases."""
    n, source, sink = graph.count, graph.count, graph.count + 1
    link = np.maximum((np.exp(-((graph.crease / CREASE_SCALE) ** 2)) * FLOW_UNITS).astype(np.int32), 1)
    pull = np.full(n, int(CNN_WEIGHT * FLOW_UNITS), dtype=np.int32)
    ids = np.arange(n)
    rows = np.concatenate([graph.a, graph.b, np.full(suggested.sum(), source), ids[~suggested]])
    cols = np.concatenate([graph.b, graph.a, ids[suggested], np.full((~suggested).sum(), sink)])
    capacity = np.concatenate([link, link, pull[suggested], pull[~suggested]])
    network = csr_matrix((capacity, (rows, cols)), shape=(n + 2, n + 2), dtype=np.int32)
    residual = network - maximum_flow(network, source, sink).flow
    residual.data[residual.data < 0] = 0
    residual.eliminate_zeros()
    inside = np.zeros(n + 2, dtype=bool)
    inside[breadth_first_order(residual, source, return_predecessors=False)] = True
    return inside[:n]


def _largest_piece(graph: SurfaceGraph, inside: np.ndarray) -> np.ndarray:
    within = inside[graph.a] & inside[graph.b]
    pieces = connected_components(graph.matrix(within.astype(float)), directed=False)[1]
    sizes = np.bincount(pieces[inside])
    return inside & (pieces == sizes.argmax())


def evaluate_suggestion(graph: SurfaceGraph, suggested: np.ndarray) -> Cut | None:
    inside = _cheapest_cut(graph, suggested)
    if not inside.any() or inside.all():
        return None
    inside = _largest_piece(graph, inside)
    border = inside[graph.a] != inside[graph.b]
    if not border.any():
        return None
    # Judge agreement on the smaller side: a big body always overlaps itself well.
    if inside.sum() * 2 > len(inside):
        inside, suggested = ~inside, ~suggested
    agreement = (inside & suggested).sum() / (inside | suggested).sum()
    return Cut(inside, float(graph.crease[border].mean()), float(agreement))


def _blobs(graph: SurfaceGraph, cnn_regions: np.ndarray) -> np.ndarray:
    """Number the connected blobs of each CNN region; crumbs get -1."""
    same = cnn_regions[graph.a] == cnn_regions[graph.b]
    blobs = connected_components(graph.matrix(same.astype(float)), directed=False)[1]
    big = np.flatnonzero(np.bincount(blobs) >= MIN_BLOB_FRACTION * graph.count)
    number = np.full(blobs.max() + 1, -1)
    number[big] = np.arange(len(big))
    return number[blobs]


def _touching_groups(graph: SurfaceGraph, blobs: np.ndarray) -> list[frozenset[int]]:
    """Every set of up to MAX_GROUP blobs that hangs together on the surface."""
    ends = np.column_stack([blobs[graph.a], blobs[graph.b]])
    ends = np.unique(ends[(ends[:, 0] != ends[:, 1]) & (ends.min(axis=1) >= 0)], axis=0)
    groups = {frozenset([i]) for i in range(blobs.max() + 1)}
    latest = groups
    for _ in range(MAX_GROUP - 1):
        latest = {
            group | {int(j)} for group in latest for pair in ends for i, j in (pair, pair[::-1])
            if i in group and j not in group
        }
        groups = groups | latest
    return sorted(groups, key=sorted)


def candidate_cuts(graph: SurfaceGraph, cnn_regions: np.ndarray) -> list[Cut]:
    blobs = _blobs(graph, cnn_regions)
    cuts = (
        evaluate_suggestion(graph, np.isin(blobs, list(group)))
        for group in _touching_groups(graph, blobs)
    )
    return [cut for cut in cuts if cut is not None]


def _touches_outside(points: np.ndarray) -> np.ndarray:
    """Mark points on the object's outer envelope. The inside floor of a mug has none."""
    hull = ConvexHull(points)
    depth = -(points @ hull.equations[:, :3].T + hull.equations[:, 3]).max(axis=1)
    return depth < OUTSIDE_DEPTH * float(np.linalg.norm(np.ptp(points, axis=0)))


def _split_once(
    points: np.ndarray, normals: np.ndarray, cnn_regions: np.ndarray, outside: np.ndarray, min_points: float
) -> np.ndarray | None:
    cuts = candidate_cuts(build_surface_graph(points, normals), cnn_regions)
    parts = [
        c for c in cuts
        if c.inside.sum() >= min_points
        and c.crease >= MIN_CUT_CREASE
        and c.agreement >= MIN_CNN_AGREEMENT
        and (c.inside & outside).any()
    ]
    return max(parts, key=lambda c: c.crease * c.agreement).inside if parts else None


def split_parts(points: np.ndarray, normals: np.ndarray, cnn_regions: np.ndarray) -> np.ndarray:
    """Return a part number per point: 1 is the main body, then 2, 3, ... as they come off."""
    work = np.arange(len(points))
    if len(work) > WORK_POINTS:
        work = np.random.default_rng(0).choice(len(points), WORK_POINTS, replace=False)
    parts = np.ones(len(work), dtype=np.uint8)
    outside = _touches_outside(points[work])
    # One part at a time: with the lid gone, the jar's shoulder no longer borders a
    # crease, so it is not mistaken for a part of its own.
    for number in range(2, MAX_PARTS + 1):
        body = np.flatnonzero(parts == 1)
        inside = _split_once(
            points[work[body]],
            normals[work[body]],
            cnn_regions[work[body]],
            outside[body],
            MIN_PART_FRACTION * len(work),
        )
        if inside is None:
            break
        parts[body[inside]] = number
    return parts[cKDTree(points[work]).query(points)[1]]

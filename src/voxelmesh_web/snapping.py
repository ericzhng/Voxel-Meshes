r"""Module: voxelmesh_web.snapping

Description: Grid-line positions from a picked hole, face, edge or point of a model.

Coordinates are in the grid frame; positions come back per axis index, in the unit of the points.

Example:
    >>> import numpy as np
    >>> from voxelmesh_web.snapping import point_positions
    >>> point_positions(np.array([1.0, 2.0]))
    {0: [1.0], 1: [2.0]}

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-22
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import numpy as np
from numpy.typing import NDArray

_SHARP = np.cos(np.radians(30.0))  # a turn or a fold larger than this ends an edge or a face
_ALIGNED = 1.0 - 1e-6
_LEAN = 0.2  # largest part of a cylinder's triangle normal along its axis
_NEAR = 0.999  # smallest cosine between a cylinder's axis and a mesh axis
_ROUND = 5e-3  # largest rms distance from the fitted circle, relative to the radius

Positions = dict[int, list[float]]


def _unit_normals(points: NDArray[np.float64], triangles: NDArray[np.int64]) -> NDArray[np.float64]:
    c = points[triangles]
    n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    size = np.linalg.norm(n, axis=1, keepdims=True)
    return np.asarray(n / np.where(size > 0, size, 1.0), dtype=np.float64)


def _adjacency(
    triangles: NDArray[np.int64],
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Edges ``(E, 2)`` shared by two triangles and the pair of triangles ``(E, 2)``."""
    edges = np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    owner = np.repeat(np.arange(len(triangles)), 3)
    unique, inverse, count = np.unique(edges, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inverse.reshape(-1), kind="stable")
    first = np.concatenate([[0], np.cumsum(count)[:-1]])
    two = count == 2
    pairs = np.stack([owner[order][first[two]], owner[order][first[two] + 1]], axis=1)
    return unique[two], pairs


def feature_edges(
    points: NDArray[np.float64], triangles: NDArray[np.int64], tags: NDArray[np.int64]
) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """Edges of a surface that are worth picking: between two faces, or along a sharp fold.

    Args:
        points: Vertices ``(V, 3)``.
        triangles: Vertex indices ``(F, 3)``.
        tags: Face id per triangle ``(F,)``.

    Returns:
        The edges ``(E, 2)`` and a key ``(E, 2)``, the two face ids an edge lies between.
    """
    edges, pairs = _adjacency(triangles)
    normals = _unit_normals(points, triangles)
    between = np.sort(tags[pairs], axis=1)
    fold = np.einsum("ij,ij->i", normals[pairs[:, 0]], normals[pairs[:, 1]]) < _SHARP
    keep = (between[:, 0] != between[:, 1]) | fold
    return edges[keep], between[keep]


def chains(
    points: NDArray[np.float64], edges: NDArray[np.int64], keys: NDArray[np.int64]
) -> NDArray[np.int64]:
    """Group edges that continue one another smoothly: same key, no corner, no branch.

    Args:
        points: Vertices ``(V, d)``.
        edges: Vertex indices ``(E, 2)``.
        keys: Id ``(E,)`` or ``(E, k)``; edges with different ids are never joined.

    Returns:
        A chain number per edge ``(E,)``.
    """
    keys = keys.reshape(len(edges), -1)
    parent = np.arange(len(edges))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = int(parent[i])
        return i

    at: dict[int, list[int]] = {}
    for e, (a, b) in enumerate(edges.tolist()):
        at.setdefault(a, []).append(e)
        at.setdefault(b, []).append(e)
    for vertex, found in at.items():
        if len(found) != 2 or np.any(keys[found[0]] != keys[found[1]]):
            continue
        out = []
        for e in found:
            other = edges[e][0] if edges[e][1] == vertex else edges[e][1]
            d = points[other] - points[vertex]
            out.append(d / np.linalg.norm(d))
        if -float(out[0] @ out[1]) >= _SHARP:
            parent[root(found[0])] = root(found[1])
    return np.array([root(i) for i in range(len(edges))], dtype=np.int64)


def fit_circle(points: NDArray[np.float64]) -> tuple[NDArray[np.float64], float] | None:
    """Centre ``(2,)`` and radius of the circle through points ``(n, 2)``; None if not round."""
    points = np.unique(points, axis=0)
    if len(points) < 5:
        return None
    mean = points.mean(axis=0)
    p = points - mean
    scale = float(np.abs(p).max())
    if scale == 0.0:
        return None
    p = p / scale
    matrix = np.column_stack([2.0 * p, np.ones(len(p))])
    solution, _, rank, _ = np.linalg.lstsq(matrix, (p * p).sum(axis=1), rcond=1e-8)
    if rank < 3:
        return None
    centre = solution[:2]
    radius = float(np.sqrt(max(solution[2] + centre @ centre, 0.0)))
    miss = np.linalg.norm(p - centre, axis=1) - radius
    if radius == 0.0 or float(np.sqrt(np.mean(miss**2))) > _ROUND * radius:
        return None
    return mean + centre * scale, radius * scale


def _circle_positions(
    circle: tuple[NDArray[np.float64], float], axes: tuple[int, int], parts: str
) -> Positions:
    centre, radius = circle
    out: Positions = {}
    for k, axis in enumerate(axes):
        middle = float(centre[k])
        edges = [middle - radius, middle + radius]
        values = {"centre": [middle], "edges": edges, "both": [edges[0], middle, edges[1]]}
        out[axis] = values[parts]
    return out


def face_positions(
    points: NDArray[np.float64],
    triangles: NDArray[np.int64],
    tags: NDArray[np.int64],
    cell: int,
    parts: str = "both",
) -> Positions:
    """Lines for the face under a click: the plane of a flat face, or a round hole or boss.

    Args:
        points: Vertices ``(V, 3)`` in grid coordinates.
        triangles: Vertex indices ``(F, 3)``.
        tags: Face id per triangle ``(F,)``.
        cell: The triangle that was clicked.
        parts: For a cylinder, ``"centre"``, ``"edges"`` or ``"both"``.

    Returns:
        Positions per axis index.

    Raises:
        ValueError: If the face is neither flat and square to an axis nor a cylinder along one.
    """
    normals = _unit_normals(points, triangles)
    _, pairs = _adjacency(triangles)
    smooth = (tags[pairs[:, 0]] == tags[pairs[:, 1]]) & (
        np.einsum("ij,ij->i", normals[pairs[:, 0]], normals[pairs[:, 1]]) >= np.cos(np.radians(40))
    )
    neighbours: dict[int, list[int]] = {}
    for a, b in pairs[smooth].tolist():
        neighbours.setdefault(a, []).append(b)
        neighbours.setdefault(b, []).append(a)
    patch, stack = {cell}, [cell]
    while stack:
        for other in neighbours.get(stack.pop(), []):
            if other not in patch:
                patch.add(other)
                stack.append(other)
    members = sorted(patch)
    found = normals[members]
    vertices = points[np.unique(triangles[members])]
    if np.all(found @ found[0] > _ALIGNED):
        axis = int(np.argmax(np.abs(found[0])))
        if abs(found[0][axis]) < _ALIGNED:
            raise ValueError("this face is flat but not square to a mesh axis")
        return {axis: [float(vertices[:, axis].mean())]}
    _, vectors = np.linalg.eigh(found.T @ found)
    direction = vectors[:, 0]  # the normals of a cylinder are square to its axis
    axis = int(np.argmax(np.abs(direction)))
    # The triangles of a tessellated cylinder lean a few degrees off its axis.
    if np.abs(found @ direction).max() > _LEAN:
        raise ValueError("this face is not flat or cylindrical; pick an edge or a point")
    if abs(direction[axis]) < _NEAR:
        raise ValueError("the axis of this cylinder is not along a mesh axis")
    i, j = (k for k in range(3) if k != axis)
    circle = fit_circle(vertices[:, [i, j]])
    if circle is None:
        raise ValueError("this curved face is not round; pick an edge or a point")
    return _circle_positions(circle, (i, j), parts)


def edge_positions(
    points: NDArray[np.float64],
    edges: NDArray[np.int64],
    groups: NDArray[np.int64],
    index: int,
    parts: str = "both",
) -> Positions:
    """Lines for the edge under a click: a straight edge, or a circle.

    Args:
        points: Vertices ``(V, d)`` in grid coordinates, ``d`` 2 or 3.
        edges: Vertex indices ``(E, 2)``.
        groups: Chain number per edge, from :func:`chains`.
        index: The edge that was clicked.
        parts: For a circle, ``"centre"``, ``"edges"`` or ``"both"``.

    Returns:
        Positions per axis index.

    Raises:
        ValueError: If the edge gives no line.
    """
    members = np.flatnonzero(groups == groups[index])
    chain = points[np.unique(edges[members])]
    dim = points.shape[1]
    tol = 1e-6 * float(np.linalg.norm(np.ptp(points, axis=0)))

    def straight(p: NDArray[np.float64]) -> bool:
        singular = np.linalg.svd(p - p.mean(axis=0), compute_uv=False)
        return bool(singular[1] <= tol * np.sqrt(len(p)))

    def constant(p: NDArray[np.float64]) -> Positions:
        out = {a: [float(p[:, a].mean())] for a in range(dim) if np.ptp(p[:, a]) <= tol}
        if not out:
            raise ValueError("this edge is not square to any mesh axis; pick a point on it")
        return out

    if straight(chain):
        return constant(chain)
    flat = [a for a in range(dim) if np.ptp(chain[:, a]) <= tol]
    if dim == 2 or flat:
        i, j = (0, 1) if dim == 2 else tuple(a for a in range(3) if a != flat[0])[:2]
        circle = fit_circle(chain[:, [i, j]])
        if circle is not None:
            return _circle_positions(circle, (i, j), parts)
    # A straight run inside a longer chain, such as the side of a rounded rectangle.
    a, b = points[edges[index]]
    along = (b - a) / np.linalg.norm(b - a)
    off = chain - a
    run = chain[np.linalg.norm(off - np.outer(off @ along, along), axis=1) <= tol]
    if len(run) > 2:
        return constant(run)
    raise ValueError("this edge is neither straight nor a circle square to a mesh axis")


def point_positions(point: NDArray[np.float64]) -> Positions:
    """Lines through a point, one on every axis."""
    return {a: [float(v)] for a, v in enumerate(point)}


__all__ = [
    "Positions",
    "chains",
    "edge_positions",
    "face_positions",
    "feature_edges",
    "fit_circle",
    "point_positions",
]

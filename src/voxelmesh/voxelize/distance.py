r"""Module: voxelmesh.voxelize.distance

Description: Where the true surface lies around the cell centres, for finite differences.

A finite-difference solver on cell centres needs, next to a curved or oblique surface, how far
the surface is from a centre along each grid axis (Shortley-Weller and immersed-boundary
stencils). :func:`surface_distances` gives that, the normal and CAD face there, which centres
are inside, and optionally the signed distance in a band around the surface.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from voxelmesh import compiled
from voxelmesh.voxelize.materials import claim_order
from voxelmesh.voxelize.rays import expand_ranges, ray_hits


@dataclass(frozen=True)
class SurfaceDistances:
    """Outcome of :func:`surface_distances`, in grid coordinates.

    The sides of a cell are numbered ``-e1, +e1, -e2, +e2, -e3, +e3``.

    Attributes:
        material: Material of the body around each cell centre, 0 where the centre is outside
            all of them; grid shape.
        cell: Cells ``(M, dim)`` with a surface between their centre and a neighbouring centre.
        distance: Distance (m) from the centre to the surface towards each side
            ``(M, 2 * dim)``; ``inf`` where it is not reached before the neighbouring centre.
        normal: Outward unit normal of the body surface crossed ``(M, 2 * dim, dim)``; zeros
            where there is none.
        face: CAD face or edge id crossed ``(M, 2 * dim)``; -1 where there is none.
        signed: Signed distance (m) to the nearest surface at every cell centre, negative inside,
            exact up to ``limit`` and ``+-limit`` beyond; grid shape, or ``None``.
        limit: Width of the band (m), 0 without one.
    """

    material: NDArray[np.int32]
    cell: NDArray[np.int64]
    distance: NDArray[np.float64]
    normal: NDArray[np.float64]
    face: NDArray[np.int64]
    signed: NDArray[np.float32] | None
    limit: float


def _segment_hits(
    vertices: NDArray[np.float64], segments: NDArray[np.int64], y: NDArray[np.float64]
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]:
    """Ray index, ``x`` and segment of every crossing of the rays ``(x, y[j])`` in 2D."""
    a, b = vertices[segments[:, 0]], vertices[segments[:, 1]]
    # Half open in y, so that a ray through a shared end is crossed once.
    first = np.searchsorted(y, np.minimum(a[:, 1], b[:, 1]), side="left")
    count = np.searchsorted(y, np.maximum(a[:, 1], b[:, 1]), side="left") - first
    rays: list[NDArray[np.int64]] = [np.empty(0, np.int64)]
    xs: list[NDArray[np.float64]] = [np.empty(0, np.float64)]
    hits: list[NDArray[np.int64]] = [np.empty(0, np.int64)]
    for s, offset in expand_ranges(count):
        j = first[s] + offset
        t = (y[j] - a[s, 1]) / (b[s, 1] - a[s, 1])
        rays.append(j)
        xs.append(a[s, 0] + t * (b[s, 0] - a[s, 0]))
        hits.append(s)
    return np.concatenate(rays), np.concatenate(xs), np.concatenate(hits)


def _normals(vertices: NDArray[np.float64], pieces: NDArray[np.int64]) -> NDArray[np.float64]:
    """Outward unit normals of triangles, or of segments with the body on their left."""
    c = vertices[pieces]
    if vertices.shape[1] == 3:
        n = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
    else:
        d = c[:, 1] - c[:, 0]
        n = np.stack([d[:, 1], -d[:, 0]], axis=1)
    length = np.linalg.norm(n, axis=1, keepdims=True)
    return np.asarray(n / np.maximum(length, 1e-300), dtype=np.float64)


def _segment_distance(
    p: NDArray[np.float64], a: NDArray[np.float64], b: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Squared distance of each point to its segment ``(n,)``."""
    d = b - a
    t = np.einsum("ij,ij->i", p - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-300)
    gap = p - a - np.clip(t, 0.0, 1.0)[:, None] * d
    return np.asarray(np.einsum("ij,ij->i", gap, gap), dtype=np.float64)


def _piece_distance(
    p: NDArray[np.float64], corners: NDArray[np.float64], normals: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Squared distance of each point to its triangle or segment."""
    if p.shape[1] == 2:
        return _segment_distance(p, corners[:, 0], corners[:, 1])
    inside = np.ones(len(p), dtype=bool)
    edges = np.full(len(p), np.inf)
    for i in range(3):
        a, b = corners[:, i], corners[:, (i + 1) % 3]
        inside &= np.einsum("ij,ij->i", np.cross(b - a, p - a), normals) >= 0
        edges = np.minimum(edges, _segment_distance(p, a, b))
    height = np.einsum("ij,ij->i", p - corners[:, 0], normals)
    return np.asarray(np.where(inside, height**2, edges), dtype=np.float64)


def _unsigned_band(
    vertices: NDArray[np.float64],
    pieces: NDArray[np.int64],
    centres: list[NDArray[np.float64]],
    limit: float,
) -> NDArray[np.float64]:
    """Distance of every cell centre to the nearest piece, ``limit`` where farther."""
    shape = tuple(len(c) for c in centres)
    dim = len(shape)
    corners = vertices[pieces]
    normals = _normals(vertices, pieces)
    low = np.stack(
        [np.searchsorted(centres[a], corners[:, :, a].min(axis=1) - limit) for a in range(dim)]
    )
    high = np.stack(
        [
            np.searchsorted(centres[a], corners[:, :, a].max(axis=1) + limit, side="right")
            for a in range(dim)
        ]
    )
    fast = compiled.kernels()
    if fast is not None and dim == 3:
        squared = fast.band_squared(corners, normals, low, high, centres, limit)
        return np.asarray(np.sqrt(squared), dtype=np.float64)
    size = np.maximum(high - low, 0)
    best = np.full(int(np.prod(shape)), limit * limit)
    # Smaller blocks than for rays: each pair here takes several hundred bytes on the way.
    for owner, offset in expand_ranges(np.prod(size, axis=0), 500_000):
        index = np.empty((dim, len(owner)), np.int64)
        rest = offset
        for a in range(dim - 1, -1, -1):
            index[a] = low[a, owner] + rest % size[a, owner]
            rest = rest // size[a, owner]
        p = np.stack([centres[a][index[a]] for a in range(dim)], axis=1)
        n = normals[owner]
        # The distance to the piece's plane or line rules most pairs out.
        near = np.abs(np.einsum("ij,ij->i", p - corners[owner, 0], n)) < limit
        flat = np.ravel_multi_index(tuple(index[:, near]), shape)
        d2 = _piece_distance(p[near], corners[owner[near]], n[near])
        np.minimum.at(best, flat, d2)
    return np.asarray(np.sqrt(best).reshape(shape), dtype=np.float64)


def surface_distances(
    vertices: NDArray[np.float64],
    bodies: Sequence[NDArray[np.int64]],
    tags: Sequence[NDArray[np.int64]],
    materials: Sequence[int],
    nodes: Sequence[NDArray[np.float64]],
    band: int = 0,
) -> SurfaceDistances:
    """Locate the surfaces of one or several closed bodies around the cell centres.

    Args:
        vertices: ``(V, dim)`` in grid coordinates (m).
        bodies: Closed triangle list ``(F, 3)`` of each body with outward winding, or in 2D
            closed segment list ``(S, 2)`` with the body on the left.
        tags: CAD id per triangle or segment of each body.
        materials: Material number, at least 1, of each body. A centre inside several bodies
            takes the smallest one's, as in meshing.
        nodes: Grid node coordinates per axis ``(n_i + 1,)``.
        band: Cells of signed distance to compute on each side of the surface; 0 for none.

    Returns:
        The distances. A centre exactly on a surface counts as before it along ``e1``.

    Raises:
        ValueError: If a material number is missing or a body is not closed.
    """
    dim = len(nodes)
    if not len(bodies) == len(tags) == len(materials) or min(materials, default=1) < 1:
        raise ValueError("need one tag array and one material number >= 1 per body")
    shape = tuple(len(n) - 1 for n in nodes)
    centres = [0.5 * (n[:-1] + n[1:]) for n in nodes]
    size = []
    for pieces in bodies:
        c = vertices[pieces]
        if len(pieces) == 0:
            size.append(0.0)
        elif dim == 3:
            c = c - c[0, 0]
            size.append(abs(float(np.einsum("ij,ij->", c[:, 0], np.cross(c[:, 1], c[:, 2])))))
        else:
            size.append(abs(float(np.sum(c[:, 0, 0] * c[:, 1, 1] - c[:, 0, 1] * c[:, 1, 0]))))
    material = np.zeros(int(np.prod(shape)), np.int32)
    found: list[list[NDArray[np.generic]]] = []
    for body in claim_order(size):
        pieces = bodies[body]
        if not len(pieces):
            continue
        normals = _normals(vertices, pieces)
        for axis in range(dim):
            others = [(axis + 1 + i) % dim for i in range(dim - 1)]
            turned = vertices[:, [axis, *others]]
            if dim == 3:
                rays, x, piece = ray_hits(turned, pieces, centres[others[0]], centres[others[1]])
            else:
                rays, x, piece = _segment_hits(turned, pieces, centres[others[0]])
            across = [shape[a] for a in others]
            n = shape[axis]
            index = np.zeros((len(x), dim), np.int64)
            for a, column in zip(others, np.unravel_index(rays, across), strict=True):
                index[:, a] = column
            xc = centres[axis]
            if axis == 0:
                # Parity of the crossings before each centre: which centres are inside.
                count = np.zeros((int(np.prod(across)), n + 1), np.int64)
                np.add.at(count, (rays, np.searchsorted(xc, x, side="right")), 1)
                if np.any(count.sum(axis=1) % 2):
                    raise ValueError("odd number of ray crossings: a body is not closed")
                inside = (np.cumsum(count[:, :n], axis=1) % 2).astype(bool)
                grid = material.reshape(shape)  # a view
                line = np.moveaxis(inside.reshape(*across, n), -1, 0)
                grid[line & (grid == 0)] = materials[body]
            # One more centre at each end, a cell beyond the grid.
            ends = np.diff(nodes[axis])
            extended = np.concatenate([[xc[0] - ends[0]], xc, [xc[-1] + ends[-1]]])
            gap = np.searchsorted(extended, x, side="right") - 1
            for side, cell_along, distance in (
                (2 * axis + 1, gap - 1, x - extended[np.clip(gap, 0, n)]),
                (2 * axis, gap, extended[np.clip(gap + 1, 0, n + 1)] - x),
            ):
                keep = (cell_along >= 0) & (cell_along < n) & (gap >= 0) & (gap <= n)
                cells = index[keep].copy()
                cells[:, axis] = cell_along[keep]
                found.append(
                    [
                        np.ravel_multi_index(tuple(cells.T), shape) * (2 * dim) + side,
                        distance[keep],
                        normals[piece[keep]],
                        tags[body][piece[keep]],
                    ]
                )
    if found:
        key, distance, normal, face = (np.concatenate(c) for c in zip(*found, strict=True))
    else:
        key, distance = np.empty(0, np.int64), np.empty(0)
        normal, face = np.empty((0, dim)), np.empty(0, np.int64)
    order = np.lexsort((distance, key))
    key, first = np.unique(key[order], return_index=True)
    nearest = order[first]  # of each cell and side
    cells, row = np.unique(key // (2 * dim), return_inverse=True)
    sides = key % (2 * dim)
    table = np.full((len(cells), 2 * dim), np.inf)
    table[row, sides] = distance[nearest]
    table_normal = np.zeros((len(cells), 2 * dim, dim))
    table_normal[row, sides] = normal[nearest]
    table_face = np.full((len(cells), 2 * dim), -1, np.int64)
    table_face[row, sides] = face[nearest]
    signed, limit = None, 0.0
    if band > 0:
        limit = band * float(max(np.max(np.diff(n)) for n in nodes))
        everything = np.concatenate([p for p in bodies if len(p)])
        away = _unsigned_band(vertices, everything, centres, limit)
        away[material.reshape(shape) > 0] *= -1
        signed = away.astype(np.float32)
    return SurfaceDistances(
        material.reshape(shape),
        np.stack(np.unravel_index(cells, shape), axis=1).astype(np.int64),
        table,
        table_normal,
        table_face,
        signed,
        limit,
    )

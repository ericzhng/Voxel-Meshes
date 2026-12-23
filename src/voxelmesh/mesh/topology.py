r"""Module: voxelmesh.mesh.topology

Description: Boundary faces, connectivity and nearest CAD tags.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage
from scipy.spatial import KDTree

from voxelmesh import compiled
from voxelmesh.grid import RectilinearGrid

_MAX_SAMPLES = 4_000_000


@dataclass(frozen=True)
class BoundaryFaces:
    """Faces (edges in 2D) between a kept cell and void or the outside.

    Attributes:
        axis: Normal axis ``(F,)``.
        outward: +1 or -1, direction of the outward normal along ``axis``.
        index: Face index ``(F, dim)``: node index along ``axis``, cell index elsewhere.
        cell: Index of the kept cell ``(F, dim)``.
    """

    axis: NDArray[np.int64]
    outward: NDArray[np.int64]
    index: NDArray[np.int64]
    cell: NDArray[np.int64]

    def __len__(self) -> int:
        """Number of faces."""
        return len(self.axis)

    def normals(self) -> NDArray[np.float64]:
        """Outward unit normals ``(F, dim)`` in local coordinates."""
        out = np.zeros(self.index.shape)
        out[np.arange(len(self)), self.axis] = self.outward
        return out

    def centroids(self, grid: RectilinearGrid) -> NDArray[np.float64]:
        """Face centres ``(F, dim)`` in local coordinates."""
        out = np.empty(self.index.shape)
        for a in range(grid.dimension):
            i = self.index[:, a]
            centre = grid.centers(a)[np.minimum(i, grid.shape[a] - 1)]
            node = grid.nodes[a][i]
            out[:, a] = np.where(self.axis == a, node, centre)
        return out

    def areas(self, grid: RectilinearGrid) -> NDArray[np.float64]:
        """Face areas (edge lengths in 2D) ``(F,)``."""
        out = np.ones(len(self))
        for a in range(grid.dimension):
            size = grid.sizes(a)[self.cell[:, a]]
            out *= np.where(self.axis == a, 1.0, size)
        return out

    def node_indices(self) -> NDArray[np.int64]:
        """Grid node indices ``(F, 2 | 4, dim)``, ordered so the normal points outwards."""
        dim = self.index.shape[1]
        out = np.repeat(self.index[:, None, :], 2 ** (dim - 1), axis=1)
        for a in range(dim):
            rows = self.axis == a
            if not rows.any():
                continue
            positive = self.outward[rows] > 0
            if dim == 2:
                # Counter-clockwise around the cell: the solid lies on the left.
                t = 1 - a
                forward = positive if a == 0 else ~positive
                out[rows, 0, t] += np.where(forward, 0, 1)
                out[rows, 1, t] += np.where(forward, 1, 0)
                continue
            u, v = (a + 1) % 3, (a + 2) % 3
            loop = np.array([(0, 0), (1, 0), (1, 1), (0, 1)])
            step = np.where(positive[:, None, None], loop[None], loop[::-1][None])
            out[rows, :, u] += step[:, :, 0]
            out[rows, :, v] += step[:, :, 1]
        return out


def boundary_faces(mask: NDArray[np.bool_]) -> BoundaryFaces:
    """Extract the boundary of the kept cells, ordered by axis then index."""
    dim = mask.ndim
    padded = np.pad(mask, 1)
    axes, outwards, indices = [], [], []
    for a in range(dim):
        inner = [slice(1, -1)] * dim
        inner[a] = slice(0, -1)
        low = padded[tuple(inner)]
        inner[a] = slice(1, None)
        high = padded[tuple(inner)]
        fast = compiled.kernels()
        changes = low != high
        index = np.argwhere(changes) if fast is None else fast.argwhere(changes)
        outward = np.where(low[tuple(index.T)], 1, -1)
        axes.append(np.full(len(index), a))
        outwards.append(outward)
        indices.append(index)
    axis = np.concatenate(axes)
    outward = np.concatenate(outwards)
    index = np.concatenate(indices)
    cell = index.copy()
    rows = np.flatnonzero(outward > 0)
    cell[rows, axis[rows]] -= 1
    return BoundaryFaces(axis, outward, index, cell)


def interface_faces(material: NDArray[np.int32]) -> BoundaryFaces:
    """Faces between two kept cells of different materials, ordered by axis then index.

    Args:
        material: Material number per cell, 0 in void cells.

    Returns:
        The faces, with their normal towards increasing index (``outward`` is +1) and ``cell``
        the cell on the low side.
    """
    dim = material.ndim
    axes, indices = [], []
    for a in range(dim):
        low: list[slice] = [slice(None)] * dim
        high: list[slice] = [slice(None)] * dim
        low[a], high[a] = slice(0, -1), slice(1, None)
        first, second = material[tuple(low)], material[tuple(high)]
        index = np.argwhere((first != second) & (first > 0) & (second > 0))
        index[:, a] += 1
        axes.append(np.full(len(index), a))
        indices.append(index)
    axis = np.concatenate(axes)
    index = np.concatenate(indices)
    cell = index.copy()
    cell[np.arange(len(axis)), axis] -= 1
    return BoundaryFaces(axis, np.ones(len(axis), np.int64), index, cell)


@dataclass(frozen=True)
class BoundaryEdges:
    """Edges of the boundary faces of a 3D mesh.

    Attributes:
        axis: Direction of each edge ``(E,)``.
        index: Node index of its lower end ``(E, 3)``.
    """

    axis: NDArray[np.int64]
    index: NDArray[np.int64]

    def __len__(self) -> int:
        """Number of edges."""
        return len(self.axis)

    def node_indices(self) -> NDArray[np.int64]:
        """Grid node indices of both ends ``(E, 2, 3)``."""
        ends = np.repeat(self.index[:, None, :], 2, axis=1)
        ends[np.arange(len(self)), 1, self.axis] += 1
        return ends

    def centroids(self, grid: RectilinearGrid) -> NDArray[np.float64]:
        """Edge midpoints ``(E, 3)`` in local coordinates."""
        ends = self.node_indices()
        out = np.empty(self.index.shape)
        for a in range(3):
            out[:, a] = 0.5 * (grid.nodes[a][ends[:, 0, a]] + grid.nodes[a][ends[:, 1, a]])
        return out


def face_edges(
    faces: BoundaryFaces, shape: tuple[int, ...]
) -> tuple[BoundaryEdges, NDArray[np.int64]]:
    """Unique edges of 3D boundary faces.

    Args:
        faces: Boundary faces.
        shape: Cell counts of the grid.

    Returns:
        The edges, and the four edge ids of every face ``(F, 4)``.
    """
    loop = faces.node_indices()
    other = np.roll(loop, -1, axis=1)
    low = np.minimum(loop, other).reshape(-1, 3)
    axis = np.argmax(loop != other, axis=2).reshape(-1)
    nodes = tuple(n + 1 for n in shape)
    keys = np.ravel_multi_index((low[:, 0], low[:, 1], low[:, 2]), nodes) * 3 + axis
    unique, inverse = np.unique(keys, return_inverse=True)
    index = np.stack(np.unravel_index(unique // 3, nodes), axis=1)
    return BoundaryEdges(unique % 3, index), inverse.reshape(len(faces), 4)


def count_components(mask: NDArray[np.bool_]) -> tuple[NDArray[np.int32], int]:
    """Label face-connected components; returns the labels and their number."""
    labels = np.zeros(mask.shape, dtype=np.int32)
    count = ndimage.label(mask, output=labels)
    return labels, cast(int, count)


def drop_small_components(mask: NDArray[np.bool_], min_cells: int) -> NDArray[np.bool_]:
    """Remove face-connected components with fewer than ``min_cells`` cells."""
    if min_cells <= 1:
        return mask
    labels, count = count_components(mask)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    keep = sizes >= min_cells
    keep[0] = False
    return np.asarray(keep[labels], dtype=bool)


def nearest_tags(
    points: NDArray[np.float64],
    normals: NDArray[np.float64],
    pieces: NDArray[np.float64],
    piece_tags: NDArray[np.int64],
    spacing: float,
) -> NDArray[np.int64]:
    """Tag of the geometry nearest to each boundary face.

    Args:
        points: Face centres ``(F, dim)``.
        normals: Outward face normals ``(F, dim)``.
        pieces: Boundary triangles ``(T, 3, 3)`` or segments ``(T, 2, 2)`` in local coordinates.
        piece_tags: Tag per piece ``(T,)``.
        spacing: Sampling distance, about half a cell size.

    Returns:
        Tags ``(F,)``. Among near candidates, those facing the same way are preferred.
    """
    if len(points) == 0 or len(np.unique(piece_tags)) == 1:
        return np.full(len(points), piece_tags[0], dtype=np.int64)
    corners = pieces.shape[1]
    edges = np.linalg.norm(pieces - np.roll(pieces, 1, axis=1), axis=2).max(axis=1)
    while True:
        divisions = np.maximum(np.ceil(edges / spacing).astype(np.int64), 1)
        total = np.sum((divisions + 1) * (divisions + 2) // 2 if corners == 3 else divisions + 1)
        if total <= _MAX_SAMPLES or divisions.max() == 1:
            break
        spacing *= 2.0
    samples, owners = [], []
    for n in np.unique(divisions):
        rows = np.flatnonzero(divisions == n)
        if corners == 3:
            i, j = np.nonzero(np.add.outer(np.arange(n + 1), np.arange(n + 1)) <= n)
            weights = np.stack([n - i - j, i, j], axis=1) / n
        else:
            weights = np.stack([n - np.arange(n + 1), np.arange(n + 1)], axis=1) / n
        samples.append(np.einsum("wc,tcd->twd", weights, pieces[rows]).reshape(-1, points.shape[1]))
        owners.append(np.repeat(rows, len(weights)))
    cloud, owner = np.concatenate(samples), np.concatenate(owners)
    if corners == 3:
        normal = np.cross(pieces[:, 1] - pieces[:, 0], pieces[:, 2] - pieces[:, 0])
    else:
        d = pieces[:, 1] - pieces[:, 0]
        normal = np.stack([d[:, 1], -d[:, 0]], axis=1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
    k = min(12, len(cloud))
    distance, found = KDTree(cloud).query(points, k=k)
    distance, found = distance.reshape(len(points), k), found.reshape(len(points), k)
    candidates = owner[found]
    alignment = np.einsum("fkd,fd->fk", normal[candidates], normals)
    score = distance + spacing * (1.0 - np.clip(alignment, 0.0, 1.0))
    best = candidates[np.arange(len(points)), np.argmin(score, axis=1)]
    return np.asarray(piece_tags[best], dtype=np.int64)

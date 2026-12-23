r"""Module: voxelmesh.voxelize.winding

Description: Generalized winding number for surfaces with holes.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import numpy as np
from numpy.typing import NDArray

from voxelmesh.voxelize.fraction import sample_positions

_LEAF = 64
_FAR = 2.0
_PAIRS = 4_000_000


def _clusters(centres: NDArray[np.float64]) -> list[NDArray[np.int64]]:
    """Split triangles by recursive median cuts of their centres."""
    out, stack = [], [np.arange(len(centres))]
    while stack:
        rows = stack.pop()
        if len(rows) <= _LEAF:
            out.append(rows)
            continue
        axis = int(np.argmax(np.ptp(centres[rows], axis=0)))
        order = rows[np.argsort(centres[rows, axis], kind="stable")]
        stack += [order[: len(order) // 2], order[len(order) // 2 :]]
    return out


def _solid_angles(points: NDArray[np.float64], corners: NDArray[np.float64]) -> NDArray[np.float64]:
    """Summed signed solid angle of triangles seen from each point (Van Oosterom-Strackee)."""
    total = np.empty(len(points))
    step = max(1, _PAIRS // len(corners))
    for first in range(0, len(points), step):
        r = corners[None, :, :, :] - points[first : first + step, None, None, :]
        a, b, c = r[:, :, 0], r[:, :, 1], r[:, :, 2]
        la, lb, lc = (np.linalg.norm(v, axis=2) for v in (a, b, c))
        numerator = np.einsum("pti,pti->pt", a, np.cross(b, c))
        denominator = (
            la * lb * lc
            + np.einsum("pti,pti->pt", a, b) * lc
            + np.einsum("pti,pti->pt", b, c) * la
            + np.einsum("pti,pti->pt", c, a) * lb
        )
        total[first : first + step] = 2.0 * np.arctan2(numerator, denominator).sum(axis=1)
    return total


def winding_number(
    points: NDArray[np.float64], corners: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Winding number of an oriented triangle soup at many points.

    Clusters of triangles farther than twice their radius are replaced by one dipole.

    Args:
        points: ``(P, 3)``.
        corners: Triangle corners ``(F, 3, 3)``, counter-clockwise seen from outside.

    Returns:
        Values ``(P,)``, about 1 inside and 0 outside.
    """
    areas = 0.5 * np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    centres = corners.mean(axis=1)
    total = np.zeros(len(points))
    for rows in _clusters(centres):
        size = np.linalg.norm(areas[rows], axis=1)
        centre = (size[:, None] * centres[rows]).sum(axis=0) / max(size.sum(), 1e-300)
        radius = float(np.max(np.linalg.norm(corners[rows] - centre, axis=2)))
        offset = centre - points
        distance = np.linalg.norm(offset, axis=1)
        far = distance > _FAR * radius
        total[far] += offset[far] @ areas[rows].sum(axis=0) / distance[far] ** 3
        near = np.flatnonzero(~far)
        if len(near):
            total[near] += _solid_angles(points[near], corners[rows])
    return total / (4.0 * np.pi)


def fraction_winding(
    vertices: NDArray[np.float64],
    triangles: NDArray[np.int64],
    x_nodes: NDArray[np.float64],
    y_nodes: NDArray[np.float64],
    z_nodes: NDArray[np.float64],
    k: int = 4,
) -> NDArray[np.float32]:
    """Inside fraction by point sampling of the winding number.

    Robust to small holes, but slower than :func:`~voxelmesh.voxelize.fraction_3d`. Cells that
    the bounding box of a triangle touches get ``k**3`` samples, the others only their centre.

    Args:
        vertices: ``(V, 3)`` in grid coordinates (m).
        triangles: Consistently oriented ``(F, 3)``.
        x_nodes: ``(n1 + 1,)``.
        y_nodes: ``(n2 + 1,)``.
        z_nodes: ``(n3 + 1,)``.
        k: Samples per cell per axis.

    Returns:
        Fractions ``(n1, n2, n3)``.
    """
    nodes = (x_nodes, y_nodes, z_nodes)
    shape = tuple(len(x) - 1 for x in nodes)
    corners = vertices[triangles]
    centres = [0.5 * (x[1:] + x[:-1]) for x in nodes]
    grid = np.stack(np.meshgrid(*centres, indexing="ij"), axis=-1).reshape(-1, 3)
    phi = (np.abs(winding_number(grid, corners)) > 0.5).astype(np.float32).reshape(shape)

    near = np.zeros(shape, bool)
    low, high = corners.min(axis=1), corners.max(axis=1)
    first = [
        np.clip(np.searchsorted(x, low[:, a], "right") - 1, 0, None) for a, x in enumerate(nodes)
    ]
    last = [np.searchsorted(x, high[:, a], "left") for a, x in enumerate(nodes)]
    for t in range(len(triangles)):
        near[tuple(slice(first[a][t], max(last[a][t], first[a][t] + 1)) for a in range(3))] = True
    cells = np.argwhere(near)
    samples = [sample_positions(x, k).reshape(-1, k) for x in nodes]
    offsets = np.indices((k, k, k)).reshape(3, -1)
    batch = max(1, 200_000 // k**3)
    for start in range(0, len(cells), batch):
        chunk = cells[start : start + batch]
        points = np.stack(
            [samples[a][chunk[:, a]][:, offsets[a]] for a in range(3)], axis=-1
        ).reshape(-1, 3)
        inside = np.abs(winding_number(points, corners)) > 0.5
        phi[tuple(chunk.T)] = inside.reshape(len(chunk), -1).mean(axis=1)
    return phi

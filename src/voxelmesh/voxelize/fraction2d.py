r"""Module: voxelmesh.voxelize.fraction2d

Description: Exact inside-area fraction of 2D cells.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import numpy as np
from numpy.typing import NDArray

from voxelmesh.voxelize.rays import expand_ranges


def _integral(v: NDArray[np.float64], height: NDArray[np.float64]) -> NDArray[np.float64]:
    """Antiderivative of ``clip(t, 0, height)`` evaluated at ``v``."""
    inner = np.clip(v, 0.0, height)
    return np.asarray(0.5 * inner**2 + height * np.maximum(v - height, 0.0), dtype=np.float64)


def fraction_2d(
    vertices: NDArray[np.float64],
    segments: NDArray[np.int64],
    x_nodes: NDArray[np.float64],
    y_nodes: NDArray[np.float64],
) -> NDArray[np.float32]:
    """Exact area fraction of each cell covered by a polygonal region.

    Green's theorem turns the covered area of a cell into a sum over boundary segments of the
    integral of the height clipped to the cell.

    Args:
        vertices: ``(V, 2)`` in grid coordinates (m).
        segments: ``(S, 2)`` closed loops with the region on the left.
        x_nodes: Grid node coordinates ``(n1 + 1,)``.
        y_nodes: ``(n2 + 1,)``.

    Returns:
        Fractions ``(n1, n2)`` in ``[0, 1]``.
    """
    nx, ny = len(x_nodes) - 1, len(y_nodes) - 1
    p, q = vertices[segments[:, 0]], vertices[segments[:, 1]]
    keep = p[:, 0] != q[:, 0]  # vertical segments contribute nothing
    p, q = p[keep], q[keep]
    left, right = np.minimum(p[:, 0], q[:, 0]), np.maximum(p[:, 0], q[:, 0])
    first = np.clip(np.searchsorted(x_nodes, left, side="right") - 1, 0, nx - 1)
    last = np.clip(np.searchsorted(x_nodes, right, side="left") - 1, first, nx - 1)
    height = np.diff(y_nodes)
    partial = np.zeros(nx * ny)
    full = np.zeros(nx * (ny + 1))
    for owner, offset in expand_ranges(last - first + 1):
        i = first[owner] + offset
        a = np.clip(left[owner], x_nodes[i], x_nodes[i + 1])
        b = np.clip(right[owner], x_nodes[i], x_nodes[i + 1])
        slope = (q[owner, 1] - p[owner, 1]) / (q[owner, 0] - p[owner, 0])
        ya = p[owner, 1] + slope * (a - p[owner, 0])
        yb = p[owner, 1] + slope * (b - p[owner, 0])
        # Traversed towards +x the region is above the segment, hence the sign.
        width = -np.sign(q[owner, 0] - p[owner, 0]) * (b - a)
        low = np.clip(np.searchsorted(y_nodes, np.minimum(ya, yb), side="right") - 1, 0, ny - 1)
        high = np.clip(np.searchsorted(y_nodes, np.maximum(ya, yb), side="left") - 1, low, ny - 1)
        base = i * (ny + 1)
        full += np.bincount(base, weights=width, minlength=len(full))
        full -= np.bincount(base + low, weights=width, minlength=len(full))
        for pair, row in expand_ranges(high - low + 1):
            j = low[pair] + row
            va, vb = ya[pair] - y_nodes[j], yb[pair] - y_nodes[j]
            h = height[j]
            flat = np.abs(vb - va) <= 1e-9 * h
            rise = np.where(flat, 1.0, vb - va)
            mean = np.where(
                flat,
                np.clip(0.5 * (va + vb), 0.0, h),
                (_integral(vb, h) - _integral(va, h)) / rise,
            )
            partial += np.bincount(i[pair] * ny + j, weights=width[pair] * mean, minlength=nx * ny)
    covered = np.cumsum(full.reshape(nx, ny + 1), axis=1)[:, :ny] + partial.reshape(nx, ny) / height
    return np.clip(covered / np.diff(x_nodes)[:, None], 0.0, 1.0).astype(np.float32)

r"""Module: voxelmesh.voxelize.fraction

Description: Ray-interval inside fraction of every grid cell.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import numpy as np
from numpy.typing import NDArray

from voxelmesh import compiled
from voxelmesh.voxelize.rays import ray_crossings

_SLAB_CELLS = 2_000_000


def sample_positions(nodes: NDArray[np.float64], k: int) -> NDArray[np.float64]:
    """Midpoints of ``k`` equal sub-intervals of every cell, ``(n * k,)``."""
    offsets = (np.arange(k) + 0.5) / k
    return np.asarray((nodes[:-1, None] + offsets * np.diff(nodes)[:, None]).ravel(), np.float64)


def accumulate_intervals(
    nodes: NDArray[np.float64],
    columns: NDArray[np.int64],
    start: NDArray[np.float64],
    stop: NDArray[np.float64],
    n_columns: int,
) -> NDArray[np.float64]:
    """Sum the covered fraction of each cell over many intervals.

    Args:
        nodes: Cell boundaries along the interval direction ``(n + 1,)``.
        columns: Column of each interval ``(M,)``.
        start: Interval starts ``(M,)``.
        stop: Interval ends ``(M,)``.
        n_columns: Number of columns.

    Returns:
        Array ``(n_columns, n)`` of summed covered fractions.
    """
    n = len(nodes) - 1
    start = np.clip(start, nodes[0], nodes[-1])
    stop = np.clip(stop, nodes[0], nodes[-1])
    first = np.clip(np.searchsorted(nodes, start, side="right") - 1, 0, n - 1)
    last = np.clip(np.searchsorted(nodes, stop, side="left") - 1, first, n - 1)
    size = np.diff(nodes)
    base = columns * (n + 1)
    one = first == last
    cells = np.concatenate(
        [base[one] + first[one], base[~one] + first[~one], base[~one] + last[~one]]
    )
    parts = np.concatenate(
        [
            (stop[one] - start[one]) / size[first[one]],
            (nodes[first[~one] + 1] - start[~one]) / size[first[~one]],
            (stop[~one] - nodes[last[~one]]) / size[last[~one]],
        ]
    )
    length = n_columns * (n + 1)
    partial = np.bincount(cells, weights=parts, minlength=length).astype(np.float64)
    # Whole cells between the two ends go through a difference array.
    steps = np.bincount(base[~one] + first[~one] + 1, minlength=length) - np.bincount(
        base[~one] + last[~one], minlength=length
    )
    total = partial.reshape(n_columns, n + 1) + np.cumsum(steps.reshape(n_columns, n + 1), axis=1)
    return np.asarray(total[:, :n], dtype=np.float64)


def fraction_3d(
    vertices: NDArray[np.float64],
    triangles: NDArray[np.int64],
    x_nodes: NDArray[np.float64],
    y_nodes: NDArray[np.float64],
    z_nodes: NDArray[np.float64],
    k: int = 4,
) -> NDArray[np.float32]:
    """Inside fraction of each cell of a rectilinear grid.

    Every cell column is crossed by ``k x k`` rays along the first axis. Lengths are exact along
    that axis and a midpoint rule across it, so the error is ``O(1 / k**2)``.

    Args:
        vertices: Closed surface vertices ``(V, 3)`` in grid coordinates (m).
        triangles: ``(F, 3)``.
        x_nodes: Grid node coordinates ``(n1 + 1,)``.
        y_nodes: ``(n2 + 1,)``.
        z_nodes: ``(n3 + 1,)``.
        k: Rays per cell per cross axis.

    Returns:
        Fractions ``(n1, n2, n3)`` in ``[0, 1]``.

    Raises:
        ValueError: If a ray crosses the surface an odd number of times (not watertight).
    """
    nx, ny, nz = len(x_nodes) - 1, len(y_nodes) - 1, len(z_nodes) - 1
    phi = np.empty((nx, ny, nz), dtype=np.float32)
    y_samples = sample_positions(y_nodes, k)
    z_samples = sample_positions(z_nodes, k)
    z_min = vertices[triangles, 2].min(axis=1)
    z_max = vertices[triangles, 2].max(axis=1)
    step = max(1, _SLAB_CELLS // max(1, (nx + 1) * ny))
    fast = compiled.kernels()
    for low in range(0, nz, step):
        high = min(low + step, nz)
        z = z_samples[low * k : high * k]
        near = (z_max >= z[0]) & (z_min <= z[-1])
        rays, x = ray_crossings(vertices, triangles[near], y_samples, z)
        counts = np.bincount(rays, minlength=len(y_samples) * len(z))
        if np.any(counts % 2):
            raise ValueError("odd number of ray crossings: the surface is not watertight")
        if fast is not None:
            flat = fast.column_fractions(x_nodes, rays, x, counts, k, ny, high - low)
        else:
            order = np.lexsort((x, rays))
            rays, x = rays[order], x[order]
            ray = rays[0::2]
            column = (ray // len(z) // k) * (high - low) + (ray % len(z)) // k
            total = accumulate_intervals(x_nodes, column, x[0::2], x[1::2], ny * (high - low))
            flat = np.clip(total / (k * k), 0.0, 1.0)
        phi[:, :, low:high] = flat.reshape(ny, high - low, nx).transpose(2, 0, 1)
    return phi

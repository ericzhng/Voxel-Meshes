r"""Module: voxelmesh.voxelize.rays

Description: Vectorized crossings of axis-parallel rays with triangles.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Iterator

import numpy as np
from numpy.typing import NDArray

from voxelmesh import compiled

_CHUNK = 2_000_000


def expand_ranges(
    lengths: NDArray[np.int64], chunk: int = _CHUNK
) -> Iterator[tuple[NDArray[np.int64], NDArray[np.int64]]]:
    """Enumerate ``(owner, offset)`` for variable-length ranges in bounded chunks.

    Args:
        lengths: Range length per owner ``(M,)``.
        chunk: Approximate number of pairs per yielded block.

    Yields:
        Owner indices and offsets ``0 .. lengths[owner] - 1``.
    """
    ends = np.cumsum(lengths)
    total = int(ends[-1]) if len(ends) else 0
    for first in range(0, total, chunk):
        flat = np.arange(first, min(first + chunk, total))
        owner = np.searchsorted(ends, flat, side="right")
        yield owner, flat - (ends[owner] - lengths[owner])


def ray_crossings(
    vertices: NDArray[np.float64],
    triangles: NDArray[np.int64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64]]:
    """:func:`ray_hits` without the triangles that were hit."""
    ids, x, _ = ray_hits(vertices, triangles, y, z)
    return ids, x


def ray_hits(
    vertices: NDArray[np.float64],
    triangles: NDArray[np.int64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]:
    """Intersect the rays ``(x, y[j], z[k])`` with a triangle mesh.

    A ray through a shared edge or vertex is assigned to exactly one side by a symbolic
    perturbation of the ray towards ``(y + eps, z + eps**2)``, so a closed surface always gives an
    even number of crossings without random jitter.

    Args:
        vertices: ``(V, 3)``.
        triangles: ``(F, 3)``.
        y: Increasing ray positions ``(J,)``.
        z: Increasing ray positions ``(K,)``.

    Returns:
        Ray ids ``j * K + k``, crossing coordinates ``x`` and the triangle crossed, all
        ``(H,)``, unordered.
    """
    corners = vertices[triangles]
    cy, cz = corners[:, :, 1], corners[:, :, 2]
    area = (cy[:, 1] - cy[:, 0]) * (cz[:, 2] - cz[:, 0]) - (cz[:, 1] - cz[:, 0]) * (
        cy[:, 2] - cy[:, 0]
    )
    j0 = np.searchsorted(y, cy.min(axis=1), side="left")
    nj = np.searchsorted(y, cy.max(axis=1), side="right") - j0
    k0 = np.searchsorted(z, cz.min(axis=1), side="left")
    nk = np.searchsorted(z, cz.max(axis=1), side="right") - k0
    # Triangles seen edge-on (zero projected area) are never crossed.
    count = np.where(area != 0.0, nj * nk, 0).astype(np.int64)
    active = np.flatnonzero(count)
    fast = compiled.kernels()
    if fast is not None:
        found: tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]] = fast.ray_hits(
            vertices, triangles, y, z, active, j0, nj, k0, nk
        )
        return found
    ids: list[NDArray[np.int64]] = [np.empty(0, np.int64)]
    xs: list[NDArray[np.float64]] = [np.empty(0, np.float64)]
    hits: list[NDArray[np.int64]] = [np.empty(0, np.int64)]
    for owner, offset in expand_ranges(count[active]):
        t = active[owner]
        j = j0[t] + offset // nk[t]
        k = k0[t] + offset % nk[t]
        py, pz = y[j], z[k]
        signs = np.empty((len(t), 3), dtype=np.int8)
        weights = np.empty((len(t), 3))
        for edge in range(3):
            a, b = triangles[t, edge], triangles[t, (edge + 1) % 3]
            swapped = a > b
            # Canonical vertex order makes both neighbours compute bit-identical values.
            lo, hi = np.where(swapped, b, a), np.where(swapped, a, b)
            dy = vertices[hi, 1] - vertices[lo, 1]
            dz = vertices[hi, 2] - vertices[lo, 2]
            value = dy * (pz - vertices[lo, 2]) - dz * (py - vertices[lo, 1])
            sign = np.sign(value)
            sign = np.where(sign == 0, np.sign(-dz), sign)
            sign = np.where(sign == 0, np.sign(dy), sign)
            flip = np.where(swapped, -1, 1)
            signs[:, edge] = sign * flip
            weights[:, (edge + 2) % 3] = value * flip
        hit = (signs[:, 0] == signs[:, 1]) & (signs[:, 1] == signs[:, 2]) & (signs[:, 0] != 0)
        t, j, k, weights = t[hit], j[hit], k[hit], weights[hit]
        cx = corners[t, :, 0]
        x = np.einsum("ij,ij->i", weights, cx) / weights.sum(axis=1)
        ids.append(j * len(z) + k)
        xs.append(np.clip(x, cx.min(axis=1), cx.max(axis=1)))
        hits.append(t)
    return np.concatenate(ids), np.concatenate(xs), np.concatenate(hits)

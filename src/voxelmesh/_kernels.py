r"""Module: voxelmesh._kernels

Description: Numba versions of the hot kernels. Use them through :mod:`voxelmesh.compiled`.

Each function answers exactly as its NumPy reference does, with the same order of results and the
same tie rules (``docs/KERNELS.md``); ``fastmath`` stays off for that reason. The parallel parts
run one call at a time, because not every Numba threading layer allows concurrent callers.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import threading

import numpy as np
from numba import njit, prange
from numpy.typing import NDArray

_LOCK = threading.Lock()


@njit(cache=True)
def _crossing(vertices, triangles, t, py, pz, weights):
    """Whether the ray ``(py, pz)`` crosses triangle ``t``; fills the edge ``weights``."""
    first = 0
    for edge in range(3):
        a, b = triangles[t, edge], triangles[t, (edge + 1) % 3]
        swapped = a > b
        # Canonical vertex order makes both neighbours compute bit-identical values.
        lo, hi = (b, a) if swapped else (a, b)
        dy = vertices[hi, 1] - vertices[lo, 1]
        dz = vertices[hi, 2] - vertices[lo, 2]
        value = dy * (pz - vertices[lo, 2]) - dz * (py - vertices[lo, 1])
        sign = int(value > 0) - int(value < 0)
        if sign == 0:
            sign = int(dz < 0) - int(dz > 0)
        if sign == 0:
            sign = int(dy > 0) - int(dy < 0)
        flip = -1 if swapped else 1
        sign *= flip
        weights[(edge + 2) % 3] = value * flip
        if edge == 0:
            first = sign
            if sign == 0:
                return False
        elif sign != first:
            return False
    return True


@njit(cache=True, parallel=True)
def _count_hits(vertices, triangles, y, z, active, j0, nj, k0, nk):
    counts = np.zeros(len(active), np.int64)
    for i in prange(len(active)):
        t = active[i]
        weights = np.empty(3)
        n = 0
        for j in range(j0[t], j0[t] + nj[t]):
            for k in range(k0[t], k0[t] + nk[t]):
                if _crossing(vertices, triangles, t, y[j], z[k], weights):
                    n += 1
        counts[i] = n
    return counts


@njit(cache=True, parallel=True)
def _fill_hits(vertices, triangles, y, z, active, j0, nj, k0, nk, start, ids, xs, hits):
    for i in prange(len(active)):
        t = active[i]
        weights = np.empty(3)
        at = start[i]
        xa = vertices[triangles[t, 0], 0]
        xb = vertices[triangles[t, 1], 0]
        xc = vertices[triangles[t, 2], 0]
        low, high = min(xa, xb, xc), max(xa, xb, xc)
        for j in range(j0[t], j0[t] + nj[t]):
            for k in range(k0[t], k0[t] + nk[t]):
                if _crossing(vertices, triangles, t, y[j], z[k], weights):
                    total = weights[0] + weights[1] + weights[2]
                    x = (weights[0] * xa + weights[1] * xb + weights[2] * xc) / total
                    ids[at] = j * len(z) + k
                    xs[at] = min(max(x, low), high)
                    hits[at] = t
                    at += 1


def ray_hits(
    vertices: NDArray[np.float64],
    triangles: NDArray[np.int64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
    active: NDArray[np.int64],
    j0: NDArray[np.int64],
    nj: NDArray[np.int64],
    k0: NDArray[np.int64],
    nk: NDArray[np.int64],
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.int64]]:
    """Crossings of :func:`voxelmesh.voxelize.rays.ray_hits` for the candidate rays given."""
    vertices = np.ascontiguousarray(vertices, np.float64)
    triangles = np.ascontiguousarray(triangles, np.int64)
    y, z = np.ascontiguousarray(y, np.float64), np.ascontiguousarray(z, np.float64)
    with _LOCK:
        counts = _count_hits(vertices, triangles, y, z, active, j0, nj, k0, nk)
        start = np.cumsum(counts) - counts
        total = int(counts.sum())
        ids = np.empty(total, np.int64)
        xs = np.empty(total, np.float64)
        hits = np.empty(total, np.int64)
        _fill_hits(vertices, triangles, y, z, active, j0, nj, k0, nk, start, ids, xs, hits)
    return ids, xs, hits


@njit(cache=True)
def _by_ray(rays, x, start):
    """The ``x`` of every ray next to each other, ray after ray."""
    at = start[:-1].copy()
    out = np.empty(len(x))
    for i in range(len(x)):
        r = rays[i]
        out[at[r]] = x[i]
        at[r] += 1
    return out


@njit(cache=True, parallel=True)
def _columns(nodes, x, start, k, ny, nz, out):
    """Mean covered fraction of the cells of each column of ``k x k`` rays."""
    n = len(nodes) - 1
    for column in prange(ny * nz):
        j, m = column // nz, column % nz
        partial = np.zeros(n)
        steps = np.zeros(n + 1)
        for a in range(k):
            for b in range(k):
                ray = (j * k + a) * (nz * k) + m * k + b
                crossings = x[start[ray] : start[ray + 1]]
                crossings.sort()
                for pair in range(0, len(crossings), 2):
                    s = min(max(crossings[pair], nodes[0]), nodes[n])
                    e = min(max(crossings[pair + 1], nodes[0]), nodes[n])
                    first = min(max(np.searchsorted(nodes, s, side="right") - 1, 0), n - 1)
                    last = min(max(np.searchsorted(nodes, e, side="left") - 1, first), n - 1)
                    if first == last:
                        partial[first] += (e - s) / (nodes[first + 1] - nodes[first])
                    else:
                        partial[first] += (nodes[first + 1] - s) / (nodes[first + 1] - nodes[first])
                        partial[last] += (e - nodes[last]) / (nodes[last + 1] - nodes[last])
                        steps[first + 1] += 1.0
                        steps[last] -= 1.0
        whole = 0.0
        for i in range(n):
            whole += steps[i]
            out[column, i] = min(max((partial[i] + whole) / (k * k), 0.0), 1.0)


def column_fractions(
    nodes: NDArray[np.float64],
    rays: NDArray[np.int64],
    x: NDArray[np.float64],
    counts: NDArray[np.int64],
    k: int,
    ny: int,
    nz: int,
) -> NDArray[np.float32]:
    """Fractions ``(ny * nz, nx)`` of cell columns from the crossings of their rays.

    Args:
        nodes: Cell boundaries along the rays ``(nx + 1,)``.
        rays: Ray of each crossing, ``jy * (nz * k) + jz`` in ray numbers.
        x: Crossing coordinate.
        counts: Crossings per ray ``(ny * k * nz * k,)``, all even.
        k: Rays per cell and cross axis.
        ny: Cells across the first cross axis.
        nz: Cells across the second.
    """
    start = np.zeros(len(counts) + 1, np.int64)
    np.cumsum(counts, out=start[1:])
    out = np.empty((ny * nz, len(nodes) - 1), np.float32)
    with _LOCK:
        ordered = _by_ray(rays, x, start)
        _columns(np.ascontiguousarray(nodes, np.float64), ordered, start, k, ny, nz, out)
    return out


@njit(cache=True, parallel=True)
def _find_blocks(mask, offsets, n0, n1, n2, table):
    counts = np.zeros(n0, np.int64)
    for i in prange(n0):
        found = 0
        for j in range(n1):
            for k in range(n2):
                code = 0
                for b in range(len(offsets)):
                    if mask[i + offsets[b, 0], j + offsets[b, 1], k + offsets[b, 2]]:
                        code |= 1 << b
                if table[code]:
                    found += 1
        counts[i] = found
    start = np.cumsum(counts) - counts
    out = np.empty((counts.sum(), 3), np.int64)
    for i in prange(n0):
        at = start[i]
        for j in range(n1):
            for k in range(n2):
                code = 0
                for b in range(len(offsets)):
                    if mask[i + offsets[b, 0], j + offsets[b, 1], k + offsets[b, 2]]:
                        code |= 1 << b
                if table[code]:
                    out[at, 0], out[at, 1], out[at, 2] = i, j, k
                    at += 1
    return out


def find_blocks(
    mask: NDArray[np.bool_],
    offsets: NDArray[np.int64],
    shape: list[int],
    table: NDArray[np.bool_],
) -> NDArray[np.int64]:
    """Lowest cells, in C order, of the blocks whose occupancy code is marked in ``table``.

    Args:
        mask: Cells, 2D or 3D.
        offsets: Cells of a block relative to its lowest ``(m, dim)``; bit ``b`` of the code is
            cell ``b``.
        shape: Number of block positions per axis.
        table: Which codes to report ``(2**m,)``.

    Returns:
        ``(M, dim)``.
    """
    dim = mask.ndim
    if dim == 2:
        mask = mask[:, :, None]
        offsets = np.column_stack([offsets, np.zeros(len(offsets), np.int64)])
        shape = [*shape, 1]
    n0, n1, n2 = shape
    with _LOCK:
        out: NDArray[np.int64] = _find_blocks(
            np.ascontiguousarray(mask), offsets, n0, n1, n2, table
        )
    return out[:, :dim]


@njit(cache=True, parallel=True)
def _argwhere(mask):
    n0, n1, n2 = mask.shape
    counts = np.zeros(n0, np.int64)
    for i in prange(n0):
        found = 0
        for j in range(n1):
            for k in range(n2):
                if mask[i, j, k]:
                    found += 1
        counts[i] = found
    start = np.cumsum(counts) - counts
    out = np.empty((counts.sum(), 3), np.int64)
    for i in prange(n0):
        at = start[i]
        for j in range(n1):
            for k in range(n2):
                if mask[i, j, k]:
                    out[at, 0], out[at, 1], out[at, 2] = i, j, k
                    at += 1
    return out


def argwhere(mask: NDArray[np.bool_]) -> NDArray[np.int64]:
    """``np.argwhere`` of a 2D or 3D mask."""
    dim = mask.ndim
    if dim == 2:
        mask = mask[:, :, None]
    with _LOCK:
        out: NDArray[np.int64] = _argwhere(np.ascontiguousarray(mask))
    return out[:, :dim]


@njit(cache=True, parallel=True)
def _thin_along(mask, thin, outer, n, stride, least):
    """Mark in ``thin`` the runs shorter than ``least`` along the axis of length ``n``."""
    width = 4096
    chunks = (stride + width - 1) // width
    for piece in prange(outer * chunks):
        base = (piece // chunks) * n * stride
        first = (piece % chunks) * width
        count = min(width, stride - first)
        run = np.zeros(count, np.int64)
        for i in range(n + 1):
            for s in range(count):
                if i < n and mask[base + i * stride + first + s]:
                    run[s] += 1
                    continue
                if 0 < run[s] < least:
                    for m in range(i - run[s], i):
                        thin[base + m * stride + first + s] = True
                run[s] = 0


def thin_cells(mask: NDArray[np.bool_], least: int) -> NDArray[np.bool_]:
    """:func:`voxelmesh.mesh.thin.thin_cells`."""
    flat = np.ascontiguousarray(mask).ravel()
    thin = np.zeros_like(flat)
    with _LOCK:
        for axis, n in enumerate(mask.shape):
            outer = int(np.prod(mask.shape[:axis]))
            stride = int(np.prod(mask.shape[axis + 1 :]))
            _thin_along(flat, thin, outer, n, stride, least)
    return thin.reshape(mask.shape)


@njit(cache=True)
def _segment_squared(px, py, pz, a, b):
    """Squared distance of a point to the segment from ``a`` to ``b``."""
    dx, dy, dz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    t = (px - a[0]) * dx + (py - a[1]) * dy + (pz - a[2]) * dz
    t = min(max(t / max(dx * dx + dy * dy + dz * dz, 1e-300), 0.0), 1.0)
    gx, gy, gz = px - a[0] - t * dx, py - a[1] - t * dy, pz - a[2] - t * dz
    return gx * gx + gy * gy + gz * gz


@njit(cache=True)
def _triangle_squared(px, py, pz, corners, n, height):
    """Squared distance of a point at ``height`` above the plane of a triangle to it."""
    inside = True
    for i in range(3):
        a, b = corners[i], corners[(i + 1) % 3]
        ex, ey, ez = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = px - a[0], py - a[1], pz - a[2]
        side = (ey * vz - ez * vy) * n[0] + (ez * vx - ex * vz) * n[1] + (ex * vy - ey * vx) * n[2]
        if side < 0:
            inside = False
            break
    if inside:
        return height * height
    best = np.inf
    for i in range(3):
        best = min(best, _segment_squared(px, py, pz, corners[i], corners[(i + 1) % 3]))
    return best


@njit(cache=True, parallel=True)
def _band(corners, normals, low, high, x, y, z, limit, best):
    for i in prange(len(x)):
        for t in range(len(corners)):
            if not low[0, t] <= i < high[0, t]:
                continue
            c, n = corners[t], normals[t]
            px = x[i]
            for j in range(low[1, t], high[1, t]):
                py = y[j]
                for k in range(low[2, t], high[2, t]):
                    pz = z[k]
                    height = (px - c[0, 0]) * n[0] + (py - c[0, 1]) * n[1] + (pz - c[0, 2]) * n[2]
                    # The distance to the triangle's plane rules most cells out.
                    if abs(height) < limit:
                        d2 = _triangle_squared(px, py, pz, c, n, height)
                        if d2 < best[i, j, k]:
                            best[i, j, k] = d2


def band_squared(
    corners: NDArray[np.float64],
    normals: NDArray[np.float64],
    low: NDArray[np.int64],
    high: NDArray[np.int64],
    centres: list[NDArray[np.float64]],
    limit: float,
) -> NDArray[np.float64]:
    """Squared distance of every cell centre to the nearest triangle, ``limit**2`` beyond.

    Args:
        corners: ``(F, 3, 3)``.
        normals: Unit normals ``(F, 3)``.
        low: First centre within reach of each triangle per axis ``(3, F)``.
        high: One past the last ``(3, F)``.
        centres: Cell centres per axis.
        limit: Width of the band (m).
    """
    x, y, z = (np.ascontiguousarray(c, np.float64) for c in centres)
    best = np.full((len(x), len(y), len(z)), limit * limit)
    with _LOCK:
        _band(
            np.ascontiguousarray(corners),
            np.ascontiguousarray(normals),
            low,
            high,
            x,
            y,
            z,
            limit,
            best,
        )
    return best

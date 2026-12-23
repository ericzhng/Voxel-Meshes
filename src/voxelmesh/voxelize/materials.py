r"""Module: voxelmesh.voxelize.materials

Description: Inside fraction and material of every cell for a model of several solids.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from voxelmesh.voxelize.fraction import accumulate_intervals, sample_positions
from voxelmesh.voxelize.fraction2d import fraction_2d
from voxelmesh.voxelize.rays import expand_ranges, ray_crossings

_SLAB_CELLS = 2_000_000
# Shares within this of each other count as equal, so the solid that ranks first keeps the cell.
_TIE = 1e-6


@dataclass(frozen=True)
class SolidFractions:
    """Outcome of :func:`fraction_solids`.

    Attributes:
        fraction: Inside fraction of the union of the solids ``(n1, n2, n3)``.
        material: Material with the largest share of each cell ``(n1, n2, n3)``; 0 where no
            solid reaches.
        volume: Volume (m^3) sampled inside each solid ``(S,)``.
        covered: Part of ``volume`` that another solid claimed where they overlap ``(S,)``.
    """

    fraction: NDArray[np.float32]
    material: NDArray[np.int32]
    volume: NDArray[np.float64]
    covered: NDArray[np.float64]


def _claim_order(sizes: Sequence[float]) -> NDArray[np.int64]:
    """Indices by rising size; sizes equal to nine digits stay in their order."""
    return np.argsort(np.array([float(f"{s:.9g}") for s in sizes]), kind="stable")


def _intervals(
    vertices: NDArray[np.float64],
    triangles: NDArray[np.int64],
    y: NDArray[np.float64],
    z: NDArray[np.float64],
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]:
    """Ray id, start and stop of every stretch of a ray inside one closed solid."""
    rays, x = ray_crossings(vertices, triangles, y, z)
    order = np.lexsort((x, rays))
    rays, x = rays[order], x[order]
    if np.any(np.bincount(rays) % 2):
        raise ValueError("odd number of ray crossings: a solid is not watertight")
    return rays[0::2], x[0::2], x[1::2]


def _claim(
    rays: NDArray[np.int64],
    start: NDArray[np.float64],
    stop: NDArray[np.float64],
    rank: NDArray[np.int64],
    none: int,
) -> tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64], NDArray[np.int64]]:
    """Split overlapping intervals and give each piece to the lowest rank that covers it.

    Args:
        rays: Ray id per interval ``(M,)``.
        start: Interval starts ``(M,)``.
        stop: Interval ends ``(M,)``.
        rank: Priority per interval ``(M,)``, lower wins, below ``none``.
        none: A rank larger than all others.

    Returns:
        Ray id, start, stop and winning rank of disjoint pieces.
    """
    m = len(rays)
    ray = np.concatenate([rays, rays])
    x = np.concatenate([start, stop])
    order = np.lexsort((x, ray))
    where = np.empty(2 * m, np.int64)
    where[order] = np.arange(2 * m)
    ray, x = ray[order], x[order]
    # Piece i runs from event i to event i + 1.
    winner = np.full(max(2 * m - 1, 0), none, np.int64)
    first, last = where[:m], where[m:]
    for owner, offset in expand_ranges(np.maximum(last - first, 0)):
        np.minimum.at(winner, first[owner] + offset, rank[owner])
    keep = np.flatnonzero((winner < none) & (x[1:] > x[:-1]))
    return ray[keep], x[keep], x[keep + 1], winner[keep]


def fraction_solids(
    vertices: NDArray[np.float64],
    solids: Sequence[NDArray[np.int64]],
    materials: Sequence[int],
    x_nodes: NDArray[np.float64],
    y_nodes: NDArray[np.float64],
    z_nodes: NDArray[np.float64],
    k: int = 4,
) -> SolidFractions:
    """Inside fraction and material of each cell for several closed solids.

    Rays run along the first axis as in :func:`voxelmesh.voxelize.fraction.fraction_3d`. Where
    solids overlap, the one with the smaller enclosed volume claims the space, so that a body
    drawn inside another stays (of two equal ones, the first listed); the union is never counted
    twice. A cell takes the material
    that fills most of it.

    Args:
        vertices: Vertices ``(V, 3)`` in grid coordinates (m).
        solids: Closed triangle list ``(F_s, 3)`` of each solid.
        materials: Material number, at least 1, of each solid.
        x_nodes: Grid node coordinates ``(n1 + 1,)``.
        y_nodes: ``(n2 + 1,)``.
        z_nodes: ``(n3 + 1,)``.
        k: Rays per cell per cross axis.

    Returns:
        Fractions, materials and the volume of each solid.

    Raises:
        ValueError: If a solid is not watertight, or a material number is below 1.
    """
    if len(materials) != len(solids) or min(materials, default=1) < 1:
        raise ValueError("need one material number >= 1 per solid")
    count = len(solids)
    nx, ny, nz = len(x_nodes) - 1, len(y_nodes) - 1, len(z_nodes) - 1
    phi = np.zeros((nx, ny, nz), dtype=np.float32)
    best = np.zeros((nx, ny, nz), dtype=np.float32)
    material = np.zeros((nx, ny, nz), dtype=np.int32)
    total, claimed = np.zeros(count), np.zeros(count)
    y_samples = sample_positions(y_nodes, k)
    z_samples = sample_positions(z_nodes, k)
    z_min = [vertices[t, 2].min(axis=1) for t in solids]
    z_max = [vertices[t, 2].max(axis=1) for t in solids]
    # Order of the claim: smallest enclosed volume first.
    size = []
    for triangles in solids:
        c = vertices[triangles] - vertices[triangles[0, 0]]
        size.append(abs(float(np.einsum("ij,ij->", c[:, 0], np.cross(c[:, 1], c[:, 2])))))
    ranked = _claim_order(size)
    rank_of = np.empty(count, np.int64)
    rank_of[ranked] = np.arange(count)
    material_of_rank = np.array(materials, np.int64)[ranked]
    step = max(1, _SLAB_CELLS // max(1, (nx + 1) * ny))
    for low in range(0, nz, step):
        high = min(low + step, nz)
        z = z_samples[low * k : high * k]
        parts: list[tuple[NDArray[np.int64], NDArray[np.float64], NDArray[np.float64]]] = []
        ranks = []
        for s, triangles in enumerate(solids):
            near = (z_max[s] >= z[0]) & (z_min[s] <= z[-1])
            if not near.any():
                continue
            found = _intervals(vertices, triangles[near], y_samples, z)
            parts.append(found)
            ranks.append(np.full(len(found[0]), rank_of[s], np.int64))
        if not parts:
            continue
        rays, start, stop = (np.concatenate(column) for column in zip(*parts, strict=True))
        rank = np.concatenate(ranks)
        # Each ray stands for 1 / k of a cell across y and z.
        dy = np.repeat(np.diff(y_nodes), k) / k
        dz = np.repeat(np.diff(z_nodes[low : high + 1]), k) / k
        area = np.outer(dy, dz).ravel()
        length = np.clip(stop, x_nodes[0], x_nodes[-1]) - np.clip(start, x_nodes[0], x_nodes[-1])
        total += np.bincount(rank, length * area[rays], count)[rank_of]
        rays, start, stop, rank = _claim(rays, start, stop, rank, count)
        length = np.clip(stop, x_nodes[0], x_nodes[-1]) - np.clip(start, x_nodes[0], x_nodes[-1])
        claimed += np.bincount(rank, length * area[rays], count)[rank_of]
        column = (rays // len(z) // k) * (high - low) + (rays % len(z)) // k
        owner = material_of_rank[rank]
        sums = np.zeros((ny * (high - low), nx))
        # Materials in the order of their first claim, so that it settles equal shares.
        for value in dict.fromkeys(material_of_rank.tolist()):
            mine = owner == value
            if not mine.any():
                continue
            used, local = np.unique(column[mine], return_inverse=True)
            share = accumulate_intervals(x_nodes, local, start[mine], stop[mine], len(used))
            share /= k * k
            sums[used] += share
            yi, zi = used // (high - low), used % (high - low) + low
            current = best[:, yi, zi].T
            wins = share > current + _TIE
            row, col = np.nonzero(wins)
            best[col, yi[row], zi[row]] = share[wins]
            material[col, yi[row], zi[row]] = value
        block = sums.reshape(ny, high - low, nx).transpose(2, 0, 1)
        phi[:, :, low:high] = np.clip(block, 0.0, 1.0)
    return SolidFractions(phi, material, total, np.maximum(total - claimed, 0.0))


def fraction_regions(
    vertices: NDArray[np.float64],
    solids: Sequence[NDArray[np.int64]],
    materials: Sequence[int],
    x_nodes: NDArray[np.float64],
    y_nodes: NDArray[np.float64],
) -> SolidFractions:
    """Inside fraction and material of each cell for several 2D regions.

    Areas are exact, as in :func:`voxelmesh.voxelize.fraction2d.fraction_2d`. Where regions
    overlap, the smaller one claims the space. The claim is made cell by cell from the areas,
    so it is exact unless the boundaries of two overlapping regions cross the same cell.

    Args:
        vertices: ``(V, 2)`` in grid coordinates (m).
        solids: Closed segment list ``(S_s, 2)`` of each region, inside on the left; may be
            empty.
        materials: Material number, at least 1, of each region.
        x_nodes: Grid node coordinates ``(n1 + 1,)``.
        y_nodes: ``(n2 + 1,)``.

    Returns:
        Fractions and materials ``(n1, n2)``; ``volume`` and ``covered`` are areas (m^2).

    Raises:
        ValueError: If a material number is missing or below 1.
    """
    if len(materials) != len(solids) or min(materials, default=1) < 1:
        raise ValueError("need one material number >= 1 per solid")
    shape = (len(x_nodes) - 1, len(y_nodes) - 1)
    size = []
    for segments in solids:
        p, q = vertices[segments[:, 0]], vertices[segments[:, 1]]
        size.append(abs(float(np.sum(p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]))))
    claimed = np.zeros(shape, dtype=np.float32)
    total, covered = np.zeros(len(solids)), np.zeros(len(solids))
    shares: dict[int, list[tuple[tuple[slice, slice], NDArray[np.float32]]]] = {}
    for s in _claim_order(size):
        if not len(solids[s]):
            continue
        points = vertices[solids[s]].reshape(-1, 2)
        window = []
        for axis, nodes in enumerate((x_nodes, y_nodes)):
            first = int(np.searchsorted(nodes, np.min(points[:, axis]), side="right")) - 1
            last = int(np.searchsorted(nodes, np.max(points[:, axis]), side="left"))
            first = min(max(first, 0), len(nodes) - 2)
            window.append(slice(first, min(max(last, first + 1), len(nodes) - 1)))
        i, j = window
        xs, ys = x_nodes[i.start : i.stop + 1], y_nodes[j.start : j.stop + 1]
        phi = fraction_2d(vertices, solids[s], xs, ys)
        share = np.clip(np.minimum(phi, 1.0 - claimed[i, j]), 0.0, 1.0)
        claimed[i, j] += share
        area = np.outer(np.diff(xs), np.diff(ys))
        total[s] = float(np.sum(phi * area))
        covered[s] = max(total[s] - float(np.sum(share * area)), 0.0)
        shares.setdefault(materials[s], []).append(((i, j), share))
    best = np.zeros(shape, dtype=np.float32)
    material = np.zeros(shape, dtype=np.int32)
    for value, pieces in shares.items():  # in the order of their first claim
        summed = np.zeros(shape, dtype=np.float32)
        for window_, share in pieces:
            summed[window_] += share
        wins = summed > best + _TIE
        best[wins] = summed[wins]
        material[wins] = value
    return SolidFractions(np.clip(claimed, 0.0, 1.0), material, total, covered)


def fill_materials(material: NDArray[np.int32], mask: NDArray[np.bool_]) -> NDArray[np.int32]:
    """Give every kept cell a material and every other cell none.

    Cells added to remove edge contacts may lie outside all solids; each takes the lowest
    material among its face neighbours, spreading inwards until all are filled.

    Args:
        material: Material per cell, 0 where unknown.
        mask: Kept cells, same shape.

    Returns:
        A new array that is positive exactly on ``mask``, except for kept cells with no chain of
        kept neighbours to a known material, which get material 1.
    """
    out = np.where(mask, material, 0).astype(np.int32)
    missing = np.argwhere(mask & (out == 0))
    none = np.iinfo(np.int32).max
    while len(missing):
        found = np.full(len(missing), none, np.int32)
        for axis in range(mask.ndim):
            for shift in (-1, 1):
                index = missing.copy()
                index[:, axis] = np.clip(index[:, axis] + shift, 0, mask.shape[axis] - 1)
                value = out[tuple(index.T)]
                found = np.where(value > 0, np.minimum(found, value), found)
        done = found < none
        if not done.any():
            out[tuple(missing.T)] = 1
            break
        out[tuple(missing[done].T)] = found[done]
        missing = missing[~done]
    return out

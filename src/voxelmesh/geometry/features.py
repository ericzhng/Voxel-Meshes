r"""Module: voxelmesh.geometry.features

Description: Coordinates of features perpendicular to a grid axis.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import numpy as np
from numpy.typing import NDArray

from voxelmesh.geometry.model import TriSurface
from voxelmesh.geometry.region import PolyRegion

_PARALLEL = 1e-6
_MIN_AREA = 1e-4


def _cluster(values: NDArray[np.float64], weights: NDArray[np.float64], gap: float) -> list[float]:
    """Weighted means of values closer than ``gap``."""
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    groups = np.concatenate([[0], np.cumsum(np.diff(values) > gap)])
    total = np.bincount(groups, weights=weights)
    return [float(v) for v in np.bincount(groups, weights=values * weights) / total]


def _straight_edges(
    local: NDArray[np.float64], pairs: NDArray[np.int64], keys: NDArray[np.int64], tol: float
) -> list[set[float]]:
    """Coordinates of straight edge chains, one set per axis."""
    out: list[set[float]] = [set() for _ in range(local.shape[1])]
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = group.reshape(-1)
    for index in range(int(np.max(group, initial=-1)) + 1):
        points = local[pairs[group == index].ravel()]
        centred = points - points.mean(axis=0)
        singular = np.linalg.svd(centred, compute_uv=False)
        if len(singular) > 1 and singular[1] > tol * np.sqrt(len(points)):
            continue  # curved
        for axis in range(local.shape[1]):
            if np.ptp(points[:, axis]) <= tol:
                out[axis].add(float(points[:, axis].mean()))
    return out


def snap_coordinates(
    geometry: TriSurface | PolyRegion, local: NDArray[np.float64]
) -> list[list[float]]:
    """Local coordinates of flat faces and straight edges perpendicular to each axis.

    Args:
        geometry: Surface or region.
        local: Its vertices in grid coordinates ``(V, dim)``.

    Returns:
        One sorted list of coordinates (m) per axis.
    """
    dim = local.shape[1]
    tol = 1e-6 * float(np.linalg.norm(np.ptp(local, axis=0)))
    if isinstance(geometry, TriSurface):
        f, face_tag = geometry.all_triangles()
        c = local[f]
        area = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0])
        size = np.linalg.norm(area, axis=1)
        # Feature edges separate two CAD faces.
        edges = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
        tags = np.tile(face_tag, 3)
        unique, inverse = np.unique(edges, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        low = np.full(len(unique), np.iinfo(np.int64).max)
        high = np.full(len(unique), np.iinfo(np.int64).min)
        np.minimum.at(low, inverse, tags)
        np.maximum.at(high, inverse, tags)
        feature = low != high
        found = _straight_edges(
            local, unique[feature], np.stack([low[feature], high[feature]], axis=1), tol
        )
    else:
        f = np.empty((0, 3), np.int64)
        area, size = np.empty((0, dim)), np.empty(0)
        segments, edge_tag = geometry.all_segments()
        found = _straight_edges(local, segments, edge_tag[:, None], tol)
    out = []
    for axis in range(dim):
        values = sorted(found[axis])
        weights = [1.0] * len(values)
        if len(size):
            flat = (np.abs(area[:, axis]) >= (1 - _PARALLEL) * size) & (size > 0)
            if flat.any():
                coordinate = local[f][flat, :, axis].mean(axis=1)
                planes = _cluster(coordinate, size[flat], tol)
                for plane in planes:
                    covered = size[flat][np.abs(coordinate - plane) <= tol].sum()
                    if covered >= _MIN_AREA * size.sum():
                        values.append(plane)
                        weights.append(1.0)
        out.append(_cluster(np.array(values), np.array(weights), 10 * tol) if values else [])
    return out

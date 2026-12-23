r"""Module: voxelmesh.geometry.section

Description: 2D regions from planar surfaces and plane slices.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from voxelmesh.geometry.model import TriSurface
from voxelmesh.geometry.region import PolyRegion, RegionSolid


def _facing(normal: NDArray[np.float64], towards: Sequence[float]) -> float:
    """Sign that turns ``normal`` to the same side as ``towards``."""
    return -1.0 if float(np.dot(normal, towards)) < -1e-9 else 1.0


def region_from_planar_surface(
    surface: TriSurface, towards: Sequence[float] = (0.0, 0.0, 1.0)
) -> PolyRegion:
    """Extract the boundary loops of a flat triangulated surface.

    Args:
        surface: Consistently oriented planar triangles.
        towards: The region normal is chosen on this side.

    Returns:
        The region; each segment carries the tag of its triangle.

    Raises:
        ValueError: If the surface is not planar or not consistently oriented.
    """
    areas = surface.area_vectors()
    total = areas.sum(axis=0)
    length = float(np.linalg.norm(total))
    if length == 0.0 or length < (1 - 1e-6) * float(np.linalg.norm(areas, axis=1).sum()):
        raise ValueError("surface is not planar with a consistent orientation")
    normal = total / length
    offset = (surface.vertices - surface.vertices.mean(axis=0)) @ normal
    low, high = surface.bounds()
    if np.ptp(offset) > 1e-6 * float(np.linalg.norm(high - low)):
        raise ValueError("surface is not planar")
    f = surface.triangles
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    tags = np.tile(surface.face_tag, 3)
    n = len(surface.vertices)
    keys = edges[:, 0] * n + edges[:, 1]
    boundary = ~np.isin(keys, edges[:, 1] * n + edges[:, 0])
    segments, tags = edges[boundary], tags[boundary]
    sign = _facing(normal, towards)
    if sign < 0:
        segments = segments[:, ::-1]
    used, inverse = np.unique(segments, return_inverse=True)
    return PolyRegion(
        surface.vertices[used], inverse.reshape(-1, 2), tags, sign * normal, surface.tag_names
    )


def join_regions(whole: PolyRegion, parts: Sequence[tuple[str, PolyRegion | None]]) -> PolyRegion:
    """A region that also lists its solids.

    Args:
        whole: Boundary of all the solids together.
        parts: Name and own region of each solid; ``None`` for one that is not in the plane.

    Returns:
        ``whole`` with ``solids``; their vertices are appended to its own.
    """
    vertices = [whole.vertices]
    offset = len(whole.vertices)
    solids = []
    for name, part in parts:
        if part is None:
            empty = np.empty((0, 2), np.int64)
            solids.append(RegionSolid(name, empty, np.empty(0, np.int64), 0.0))
            continue
        vertices.append(part.vertices)
        solids.append(RegionSolid(name, part.segments + offset, part.edge_tag, part.exact_area))
        offset += len(part.vertices)
    return replace(whole, vertices=np.concatenate(vertices), solids=tuple(solids))


def slice_solids(
    surface: TriSurface, point: Sequence[float], normal: Sequence[float]
) -> PolyRegion:
    """Cut a model with a plane, keeping apart the cuts of its solids.

    Args:
        surface: Closed, outward-oriented surface, with or without solids.
        point: A point of the cutting plane (m).
        normal: Plane normal, which becomes the region normal.

    Returns:
        The cross-section of the whole model, with the section of each solid if it has several.

    Raises:
        ValueError: If the plane misses the body.
    """
    whole = slice_surface(surface, point, normal)
    if not surface.solids:
        return whole
    parts: list[tuple[str, PolyRegion | None]] = []
    for index, solid in enumerate(surface.solids):
        try:
            part = slice_surface(surface.solid_surface(index), point, normal)
        except ValueError:  # the plane misses it, or only touches it
            part = None
        parts.append((solid.name, part))
    return join_regions(whole, parts)


def slice_surface(
    surface: TriSurface, point: Sequence[float], normal: Sequence[float]
) -> PolyRegion:
    """Cut a closed surface with a plane.

    Args:
        surface: Closed, outward-oriented surface.
        point: A point of the cutting plane (m).
        normal: Plane normal, which becomes the region normal.

    Returns:
        The cross-section; segments carry the tag of the cut triangle.

    Raises:
        ValueError: If the plane misses the body.
    """
    unit = np.asarray(normal, dtype=np.float64)
    unit = unit / np.linalg.norm(unit)
    d = (surface.vertices - np.asarray(point, dtype=np.float64)) @ unit
    above = d >= 0
    f = surface.triangles
    cut = np.flatnonzero(above[f].any(axis=1) & ~above[f].all(axis=1))
    if not len(cut):
        along = surface.vertices @ unit
        raise ValueError(
            "the slice plane does not cut the body: along the normal the body spans "
            f"{np.min(along) * 1e3:.4g} to {np.max(along) * 1e3:.4g} mm "
            f"and the plane is at {float(np.dot(point, unit)) * 1e3:.4g} mm"
        )
    pairs = np.stack([f[cut][:, [0, 1]], f[cut][:, [1, 2]], f[cut][:, [2, 0]]], axis=1)
    crossing = above[pairs[..., 0]] != above[pairs[..., 1]]
    ends = np.sort(pairs[crossing].reshape(len(cut), 2, 2), axis=2)
    keys = ends[..., 0] * len(surface.vertices) + ends[..., 1]
    _, first, inverse = np.unique(keys.ravel(), return_index=True, return_inverse=True)
    a, b = ends.reshape(-1, 2)[first].T
    t = (d[a] / (d[a] - d[b]))[:, None]
    points = surface.vertices[a] + t * (surface.vertices[b] - surface.vertices[a])
    segments = inverse.reshape(len(cut), 2)
    # The solid must lie to the left: run along normal x (outward triangle normal).
    direction = np.cross(unit, surface.area_vectors()[cut])
    along = np.einsum("ij,ij->i", points[segments[:, 1]] - points[segments[:, 0]], direction)
    segments = np.where((along < 0)[:, None], segments[:, ::-1], segments)
    keep = segments[:, 0] != segments[:, 1]
    return PolyRegion(points, segments[keep], surface.face_tag[cut][keep], unit, surface.tag_names)

r"""Module: voxelmesh.voxelize.thickness

Description: Find walls that are only a few cells thick, before meshing.

A finite difference stencil needs a neighbour on both sides of a cell along every axis. Rays are
cast along each grid axis through the true geometry, and the lengths they run inside it are
compared with the cell size there.

Example:
    >>> from voxelmesh import api
    >>> from voxelmesh.geometry import shapes
    >>> job = api.job_from_dict({"input": {"path": "plate.stl"}, "grid": {"h": 0.001}})
    >>> plate = shapes.box((0, 0, 0), (0.04, 0.03, 0.002))
    >>> frame = api.make_frame(job.frame, plate)
    >>> api.thin_walls(plate, frame, api.make_grid(job, plate, frame)).axis
    2

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from voxelmesh.frame import Frame
from voxelmesh.geometry.model import TriSurface
from voxelmesh.geometry.region import PolyRegion
from voxelmesh.grid import RectilinearGrid
from voxelmesh.voxelize.rays import ray_crossings

_RAYS = 64  # at most this many rays along each transverse axis
_SHARE = 0.1  # walls are reported when this part of the rays along an axis meets a thin one

Floats = NDArray[np.float64]
Ints = NDArray[np.int64]


@dataclass(frozen=True)
class ThinWalls:
    """Walls thinner than the cells asked for, along the grid axis where they matter most.

    Attributes:
        axis: Grid axis.
        share: Part of the stretches inside the geometry along that axis that are thin.
        thickness: Median length of the thin stretches (m).
        size: Median cell size along the axis where they are (m).
    """

    axis: int
    share: float
    thickness: float
    size: float


def _sample(nodes: Floats) -> Floats:
    """Cell centres of an axis, evenly thinned to at most ``_RAYS``."""
    centres = 0.5 * (nodes[1:] + nodes[:-1])
    if len(centres) <= _RAYS:
        return np.asarray(centres, dtype=np.float64)
    keep = np.linspace(0, len(centres) - 1, _RAYS).round().astype(np.int64)
    return np.asarray(centres[keep], dtype=np.float64)


def _segment_crossings(
    vertices: Floats, segments: Ints, axis: int, rays: Floats
) -> tuple[Ints, Floats]:
    """Where rays along ``axis`` at the positions ``rays`` of the other axis cross segments (2D)."""
    along, across = vertices[segments, axis], vertices[segments, 1 - axis]
    ids: list[Ints] = [np.empty(0, np.int64)]
    at: list[Floats] = [np.empty(0, np.float64)]
    for number, position in enumerate(rays):
        # Half open: a ray through a shared end counts it once.
        hit = (across[:, 0] < position) != (across[:, 1] < position)
        t = (position - across[hit, 0]) / (across[hit, 1] - across[hit, 0])
        at.append(along[hit, 0] + t * (along[hit, 1] - along[hit, 0]))
        ids.append(np.full(len(t), number, np.int64))
    return np.concatenate(ids), np.concatenate(at)


def _stretches(ids: Ints, at: Floats) -> tuple[Floats, Floats]:
    """Lengths and middles of the stretches inside, from the crossings of all rays.

    Rays with an odd number of crossings (a leaky surface) are left out.
    """
    order = np.lexsort((at, ids))
    ids, at = ids[order], at[order]
    ray, first, count = np.unique(ids, return_index=True, return_counts=True)
    closed = np.isin(ids, ray[count % 2 == 0])
    rank = np.arange(len(ids)) - np.repeat(first, count)
    enter = np.flatnonzero(closed & (rank % 2 == 0))
    return at[enter + 1] - at[enter], 0.5 * (at[enter + 1] + at[enter])


def _crossings_by_axis(
    geometry: TriSurface | PolyRegion, frame: Frame, grid: RectilinearGrid, axis: int
) -> list[tuple[Ints, Floats]]:
    """Ray crossings along one grid axis, for each body of the geometry."""
    local = frame.to_local(geometry.vertices)
    if isinstance(geometry, TriSurface):
        others = (axis + 1) % 3, (axis + 2) % 3
        turned = local[:, [axis, *others]]
        y, z = (_sample(grid.nodes[a]) for a in others)
        bodies = [s.triangles for s in geometry.solids] or [geometry.triangles]
        return [ray_crossings(turned, triangles, y, z) for triangles in bodies]
    rays = _sample(grid.nodes[1 - axis])
    outlines = [s.segments for s in geometry.solids] or [geometry.segments]
    return [_segment_crossings(local[:, :2], segments, axis, rays) for segments in outlines]


def thin_walls(
    geometry: TriSurface | PolyRegion,
    frame: Frame,
    grid: RectilinearGrid,
    cells: int = 3,
) -> ThinWalls | None:
    """Check the geometry for walls under ``cells`` cells thick along a grid axis.

    Rays sample the geometry, so a small thin feature can be missed. The edge of any round body
    is thin to a ray that grazes it; only a tenth of the rays or more counts as a thin wall.

    Args:
        geometry: Surface or region, global coordinates (m).
        frame: Mesh frame.
        grid: The grid to be meshed on.
        cells: Fewest cells across a wall that is thick enough.

    Returns:
        The thinnest direction, or ``None`` if no axis has thin walls worth reporting.
    """
    worst: ThinWalls | None = None
    for axis in range(frame.dimension):
        found = [_stretches(*hit) for hit in _crossings_by_axis(geometry, frame, grid, axis)]
        lengths = np.concatenate([length for length, _ in found])
        middles = np.concatenate([middle for _, middle in found])
        nodes = grid.nodes[axis]
        sizes = np.diff(nodes)
        size = sizes[np.clip(np.searchsorted(nodes, middles) - 1, 0, len(sizes) - 1)]
        real = lengths > 1e-6 * size  # not a ray that only touches
        if not real.any():
            continue
        thin = real & (lengths < cells * size * (1.0 - 1e-6))
        share = int(thin.sum()) / int(real.sum())
        if share >= _SHARE and (worst is None or share > worst.share):
            worst = ThinWalls(
                axis, share, float(np.median(lengths[thin])), float(np.median(size[thin]))
            )
    return worst

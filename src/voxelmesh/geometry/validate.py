r"""Module: voxelmesh.geometry.validate

Description: Watertightness and orientation checks.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import logging
from dataclasses import dataclass

import numpy as np

from voxelmesh.geometry.model import TriSurface

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SurfaceReport:
    """Result of :func:`check_surface`.

    Attributes:
        open_edges: Edges used by an odd number of triangles (holes).
        misoriented_edges: Edges traversed an unequal number of times in the two directions.
        volume: Signed volume (m^3).
    """

    open_edges: int
    misoriented_edges: int
    volume: float

    @property
    def watertight(self) -> bool:
        """True when every edge is shared by an even number of triangles."""
        return self.open_edges == 0

    @property
    def oriented(self) -> bool:
        """True when neighbouring triangles have consistent orientation."""
        return self.misoriented_edges == 0


def check_surface(surface: TriSurface) -> SurfaceReport:
    """Count topological defects of a surface."""
    f = surface.triangles
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    direction = np.where(edges[:, 0] < edges[:, 1], 1, -1)
    _, inverse = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    uses = np.bincount(inverse)
    balance = np.bincount(inverse, weights=direction)
    open_edges = int(np.count_nonzero(uses % 2))
    misoriented = int(np.count_nonzero((balance != 0) & (uses % 2 == 0)))
    return SurfaceReport(open_edges, misoriented, surface.volume())


def is_planar(surface: TriSurface, rtol: float = 1e-5) -> bool:
    """Whether all vertices lie on one plane.

    Args:
        surface: Input surface.
        rtol: Largest distance from the best-fit plane, relative to the model extent.

    Returns:
        True for a flat surface, which describes a 2D region rather than a solid.
    """
    points = surface.vertices[np.unique(surface.triangles)]
    spread = np.linalg.svd(points - points.mean(axis=0), compute_uv=False)
    return bool(spread[0] > 0 and spread[-1] <= rtol * spread[0])


def require_closed(surface: TriSurface) -> TriSurface:
    """Return the surface oriented outwards, or raise if it does not bound a solid.

    Args:
        surface: Input surface.

    Returns:
        The surface, with all triangles flipped if it was inside out.

    Raises:
        ValueError: If it has holes, inconsistent orientation or no volume.
    """
    report = check_surface(surface)
    if not report.watertight:
        raise ValueError(f"surface is not watertight: {report.open_edges} open edge(s)")
    if not report.oriented:
        raise ValueError(f"inconsistent orientation at {report.misoriented_edges} edge(s)")
    low, high = surface.bounds()
    if abs(report.volume) <= 1e-12 * float(np.prod(high - low)):
        raise ValueError("surface encloses no volume")
    if report.volume < 0:
        _log.warning("surface is inside out; flipping all triangles")
        return TriSurface(
            surface.vertices,
            surface.triangles[:, ::-1].copy(),
            surface.face_tag,
            surface.tag_names,
            surface.exact_volume,
        )
    return surface

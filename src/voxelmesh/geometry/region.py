r"""Module: voxelmesh.geometry.region

Description: Planar regions bounded by oriented segments.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class RegionSolid:
    """One body or face of a 2D model that has several.

    Attributes:
        name: Name from the file, else ``solid_<number>``.
        segments: Vertex indices ``(S, 2)`` into the region that holds it, closing it with the
            inside on the left; empty if the body does not reach the region's plane.
        edge_tag: CAD edge or face id per segment ``(S,)``.
        exact_area: Area (m^2) from the source geometry, when known.
    """

    name: str
    segments: NDArray[np.int64]
    edge_tag: NDArray[np.int64]
    exact_area: float | None = None


@dataclass(frozen=True)
class PolyRegion:
    """Planar 2D geometry in 3D space.

    Attributes:
        vertices: Global coordinates ``(V, 3)`` (m), all in one plane.
        segments: Vertex indices ``(S, 2)``; the solid lies to the left seen from ``normal``, so
            outer loops run counter-clockwise and holes clockwise.
        edge_tag: CAD edge id per segment ``(S,)``.
        normal: Unit plane normal ``(3,)``.
        tag_names: Optional name per tag.
        exact_area: Area (m^2) from the source geometry, when known.
        solids: The separate bodies or faces of a model with several, else empty. ``segments``
            is then the boundary of them together.
    """

    vertices: NDArray[np.float64]
    segments: NDArray[np.int64]
    edge_tag: NDArray[np.int64]
    normal: NDArray[np.float64]
    tag_names: dict[int, str] = field(default_factory=dict)
    exact_area: float | None = None
    solids: tuple[RegionSolid, ...] = ()

    def __post_init__(self) -> None:
        """Check that the segments form closed loops."""
        v, s = self.vertices, self.segments
        if v.ndim != 2 or v.shape[1] != 3 or s.ndim != 2 or s.shape[1] != 2 or len(s) < 3:
            raise ValueError("need vertices (V, 3) and at least three segments (S, 2)")
        if not np.all(np.isfinite(v)) or np.min(s) < 0 or np.max(s) >= len(v):
            raise ValueError("non-finite coordinates or segment index out of range")
        out_degree = np.bincount(s[:, 0], minlength=len(v))
        if not np.array_equal(out_degree, np.bincount(s[:, 1], minlength=len(v))):
            raise ValueError("region boundary is not closed")
        if not self.area() > 0:
            raise ValueError("region has no positive area")

    def area(self, segments: NDArray[np.int64] | None = None) -> float:
        """Signed area (m^2) enclosed by the segments, or by those of one of the solids."""
        segments = self.segments if segments is None else segments
        p = self.vertices - self.vertices.mean(axis=0)
        cross = np.cross(p[segments[:, 0]], p[segments[:, 1]])
        return float(0.5 * np.sum(cross @ self.normal))

    def all_segments(self) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """Segments and tags of the boundary and of the edges between solids."""
        if not self.solids:
            return self.segments, self.edge_tag
        return (
            np.concatenate([s.segments for s in self.solids]),
            np.concatenate([s.edge_tag for s in self.solids]),
        )

    def scaled(self, factors: NDArray[np.float64]) -> "PolyRegion":
        """Return the region stretched along the global axes about the origin.

        The plane stays a plane; its normal turns with the stretch.

        Args:
            factors: Positive scale factors ``(3,)`` along global x, y and z.

        Returns:
            A new region; the exact area is dropped because the CAD value no longer applies.
        """
        factors = np.asarray(factors, dtype=np.float64)
        normal = self.normal / factors
        return replace(
            self,
            vertices=self.vertices * factors,
            normal=normal / np.linalg.norm(normal),
            exact_area=None,
            solids=tuple(replace(s, exact_area=None) for s in self.solids),
        )

    def tag_points(self, tag: int) -> NDArray[np.float64]:
        """Global coordinates of the vertices on segments with one tag."""
        segments, tags = self.all_segments()
        return np.asarray(self.vertices[segments[tags == tag]].reshape(-1, 3))

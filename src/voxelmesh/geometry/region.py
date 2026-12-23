r"""Module: voxelmesh.geometry.region

Description: Planar regions bounded by oriented segments.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray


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
    """

    vertices: NDArray[np.float64]
    segments: NDArray[np.int64]
    edge_tag: NDArray[np.int64]
    normal: NDArray[np.float64]
    tag_names: dict[int, str] = field(default_factory=dict)
    exact_area: float | None = None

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

    def area(self) -> float:
        """Signed area (m^2) enclosed by the segments."""
        p = self.vertices - self.vertices.mean(axis=0)
        cross = np.cross(p[self.segments[:, 0]], p[self.segments[:, 1]])
        return float(0.5 * np.sum(cross @ self.normal))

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
        return PolyRegion(
            self.vertices * factors,
            self.segments,
            self.edge_tag,
            normal / np.linalg.norm(normal),
            self.tag_names,
        )

    def tag_points(self, tag: int) -> NDArray[np.float64]:
        """Global coordinates of the vertices on segments with one tag."""
        return np.asarray(self.vertices[self.segments[self.edge_tag == tag]].reshape(-1, 3))

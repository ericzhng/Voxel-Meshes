r"""Module: voxelmesh.frame

Description: Orthonormal reference frame that sets the voxel axis directions.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

_PRESETS = {
    "xy": ((0, 0, 1), (1, 0, 0)),
    "yz": ((1, 0, 0), (0, 1, 0)),
    "zx": ((0, 1, 0), (0, 0, 1)),
}


def _unit(vector: ArrayLike, name: str) -> NDArray[np.float64]:
    v = np.asarray(vector, dtype=np.float64)
    if v.shape != (3,) or not np.all(np.isfinite(v)):
        raise ValueError(f"{name} must be a finite 3-vector")
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        raise ValueError(f"{name} must not be zero")
    return np.asarray(v / norm, dtype=np.float64)


@dataclass(frozen=True)
class Frame:
    """Right-handed frame ``(e1, e2, e3)`` of a 2D or 3D voxel grid.

    Attributes:
        axes: Rows ``e1, e2, e3`` in global coordinates, shape ``(3, 3)``. In 2D, ``e3`` is the
            normal of the mesh plane.
        dimension: 2 or 3.
        origin: Global position (m) of the local origin. In 2D it places the mesh plane.
    """

    axes: NDArray[np.float64]
    dimension: int
    origin: NDArray[np.float64]

    @classmethod
    def from_surface(cls, normal: ArrayLike, direction: ArrayLike) -> "Frame":
        """Build a 3D frame from a reference surface.

        Args:
            normal: Surface normal, becomes ``e3``.
            direction: In-surface vector, projected to become ``e1``.

        Returns:
            The frame with ``e2 = e3 x e1``.

        Raises:
            ValueError: If a vector is zero or ``direction`` is parallel to ``normal``.
        """
        e3 = _unit(normal, "normal")
        d = _unit(direction, "direction")
        in_plane = d - np.dot(d, e3) * e3
        if np.linalg.norm(in_plane) < 1e-8:
            raise ValueError("direction must not be parallel to the normal")
        e1 = _unit(in_plane, "direction")
        return cls(np.array([e1, np.cross(e3, e1), e3]), 3, np.zeros(3))

    @classmethod
    def from_line(
        cls,
        direction: ArrayLike,
        normal: ArrayLike = (0.0, 0.0, 1.0),
        origin: ArrayLike = (0.0, 0.0, 0.0),
    ) -> "Frame":
        """Build a 2D frame from a reference line in the face plane.

        Args:
            direction: Line direction, becomes ``e1``.
            normal: Plane normal.
            origin: A global point (m) of the mesh plane.

        Returns:
            The frame with ``e2 = normal x e1``.
        """
        axes = cls.from_surface(normal, direction).axes
        offset = float(np.dot(np.asarray(origin, dtype=np.float64), axes[2])) * axes[2]
        return cls(axes, 2, offset)

    @classmethod
    def preset(cls, name: str) -> "Frame":
        """Return the 3D preset ``"xy"``, ``"yz"`` or ``"zx"``."""
        try:
            normal, direction = _PRESETS[name.lower()]
        except KeyError:
            raise ValueError(f"unknown frame preset {name!r}") from None
        return cls.from_surface(normal, direction)

    def to_local(self, points: ArrayLike) -> NDArray[np.float64]:
        """Project global points ``(N, 3)`` to local coordinates ``(N, dimension)``."""
        p = np.asarray(points, dtype=np.float64)
        return np.asarray((p - self.origin) @ self.axes[: self.dimension].T, dtype=np.float64)

    def to_global(self, local: ArrayLike) -> NDArray[np.float64]:
        """Map local points ``(N, dimension)`` to global coordinates ``(N, 3)``."""
        q = np.asarray(local, dtype=np.float64)
        return np.asarray(self.origin + q @ self.axes[: self.dimension], dtype=np.float64)

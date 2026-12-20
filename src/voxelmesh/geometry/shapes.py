r"""Module: voxelmesh.geometry.shapes

Description: Closed analytic test and demo shapes.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from voxelmesh.geometry.model import TriSurface


def box(low: Sequence[float] = (0, 0, 0), high: Sequence[float] = (1, 1, 1)) -> TriSurface:
    """Axis-aligned box; face tags 1..6 are x-, x+, y-, y+, z-, z+."""
    corners = np.array(
        [[(low, high)[(i >> a) & 1][a] for a in range(3)] for i in range(8)], dtype=np.float64
    )
    quads = [
        [0, 4, 6, 2],
        [1, 3, 7, 5],
        [0, 1, 5, 4],
        [2, 6, 7, 3],
        [0, 2, 3, 1],
        [4, 5, 7, 6],
    ]
    triangles = np.array([t for q in quads for t in (q[:3], [q[0], q[2], q[3]])], dtype=np.int64)
    return TriSurface.create(corners, triangles, np.repeat(np.arange(1, 7), 2))


def revolution(profile: NDArray[np.float64], segments: int, closed: bool = False) -> TriSurface:
    """Surface of revolution about the z axis.

    Args:
        profile: ``(M, 2)`` points ``(r, z)`` with ``r >= 0``, ordered so the solid lies on the
            left (counter-clockwise in the ``r, z`` half plane).
        segments: Angular subdivisions.
        closed: Connect the last profile point back to the first.

    Returns:
        The triangulated surface.
    """
    theta = np.linspace(0.0, 2 * np.pi, segments, endpoint=False)
    r, z = profile[:, 0:1], profile[:, 1:2]
    vertices = np.stack(
        [r * np.cos(theta), r * np.sin(theta), np.broadcast_to(z, (len(profile), segments))], -1
    ).reshape(-1, 3)
    index = np.arange(len(profile) * segments).reshape(len(profile), segments)
    if closed:
        index = np.vstack([index, index[:1]])
    a, b = index[:-1], index[1:]
    a1, b1 = np.roll(a, -1, axis=1), np.roll(b, -1, axis=1)
    triangles = np.concatenate(
        [np.stack([a, a1, b1], -1).reshape(-1, 3), np.stack([a, b1, b], -1).reshape(-1, 3)]
    )
    return TriSurface.create(vertices, triangles)


def sphere(radius: float = 1.0, segments: int = 64) -> TriSurface:
    """UV sphere centred at the origin."""
    phi = np.linspace(-np.pi / 2, np.pi / 2, segments // 2 + 1)
    profile = radius * np.stack([np.cos(phi), np.sin(phi)], axis=1)
    profile[[0, -1], 0] = 0.0
    return revolution(profile, segments)


def cylinder(radius: float = 1.0, height: float = 1.0, segments: int = 64) -> TriSurface:
    """Cylinder along z from 0 to ``height``."""
    profile = np.array([[0, 0], [radius, 0], [radius, height], [0, height]], dtype=np.float64)
    return revolution(profile, segments)


def torus(major: float = 1.0, minor: float = 0.3, segments: int = 64) -> TriSurface:
    """Torus about the z axis."""
    t = np.linspace(0, 2 * np.pi, segments // 2, endpoint=False)
    profile = np.stack([major + minor * np.cos(t), minor * np.sin(t)], axis=1)
    return revolution(profile, segments, closed=True)

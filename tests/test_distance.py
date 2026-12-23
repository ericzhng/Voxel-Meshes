r"""Module: test_distance

Description: Distances from cell centres to the true surface.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from typing import Any

import numpy as np
import pytest

from voxelmesh.geometry import shapes
from voxelmesh.voxelize.distance import SurfaceDistances, surface_distances


def _box(low: tuple[float, ...], high: tuple[float, ...], nodes: Any, **more: Any) -> Any:
    box = shapes.box(low, high)
    return surface_distances(
        box.vertices, [box.triangles], [box.face_tag], [1], [nodes] * 3, **more
    )


def _rows(out: SurfaceDistances) -> dict[tuple[int, ...], int]:
    return {tuple(c): i for i, c in enumerate(out.cell.tolist())}


def test_box_distances_normals_and_faces() -> None:
    # Centres at 0.5, 1.5, 2.5, 3.5; the box spans 0.7 to 2.8.
    out = _box((0.7,) * 3, (2.8,) * 3, np.arange(5.0))
    assert np.count_nonzero(out.material) == 8  # centres 1.5 and 2.5 along each axis
    rows = _rows(out)
    row = rows[1, 1, 1]
    np.testing.assert_allclose(out.distance[row, 0::2], 0.8)
    assert np.all(np.isinf(out.distance[row, 1::2]))  # the next centre is inside too
    np.testing.assert_allclose(out.normal[row, 0], [-1, 0, 0])
    np.testing.assert_allclose(out.normal[row, 2], [0, -1, 0])
    assert out.face[row, 0] != out.face[row, 2]
    assert out.face[row, 1] == -1
    # The centre outside sees the same face from the other side.
    outer = rows[0, 1, 1]
    np.testing.assert_allclose(out.distance[outer, 1], 0.2)
    np.testing.assert_allclose(out.normal[outer, 1], [-1, 0, 0])
    assert out.signed is None


def test_surface_beyond_the_grid_is_seen_from_the_end_cells() -> None:
    out = _box((-0.2,) * 3, (2.2,) * 3, np.arange(3.0))
    row = _rows(out)[0, 0, 0]
    np.testing.assert_allclose(out.distance[row, 0::2], 0.7)


@pytest.mark.parametrize("dimension", [2, 3])
def test_distances_to_a_ball_are_exact_to_the_facets(dimension: int) -> None:
    nodes = np.linspace(-1.25, 1.25, 26)
    if dimension == 3:
        ball = shapes.sphere(1.0, 256)
        vertices, pieces = ball.vertices, ball.triangles
    else:
        angles = np.linspace(0, 2 * np.pi, 2000, endpoint=False)
        vertices = np.stack([np.cos(angles), np.sin(angles)], axis=1)
        index = np.arange(2000)
        pieces = np.stack([index, np.roll(index, -1)], axis=1)
    tags = np.full(len(pieces), 7)
    out = surface_distances(vertices, [pieces], [tags], [1], [nodes] * dimension, band=3)
    centres = 0.5 * (nodes[:-1] + nodes[1:])
    mesh = np.stack(np.meshgrid(*[centres] * dimension, indexing="ij"), axis=-1)
    radius = np.linalg.norm(mesh, axis=-1)
    clear = np.abs(radius - 1) > 1e-3  # away from the facets
    np.testing.assert_array_equal((out.material > 0)[clear], (radius < 1)[clear])
    # Every crossing lies on the circle or sphere, and its normal points away from the centre.
    start = centres[out.cell]
    for side in range(2 * dimension):
        axis, sign = side // 2, 1.0 if side % 2 else -1.0
        hit = np.isfinite(out.distance[:, side])
        point = start[hit].copy()
        point[:, axis] += sign * out.distance[hit, side]
        np.testing.assert_allclose(np.linalg.norm(point, axis=1), 1.0, atol=2e-4)
        np.testing.assert_allclose(out.normal[hit, side], point, atol=0.03)
        assert np.all(out.face[hit, side] == 7)
        assert np.all(out.distance[hit, side] <= 0.1 + 1e-12)
    assert out.signed is not None
    assert out.limit == pytest.approx(0.3)
    np.testing.assert_allclose(out.signed, np.clip(radius - 1, -0.3, 0.3), atol=2e-4)


def test_a_missed_crossing_would_leave_a_cell_without_distance() -> None:
    # Every pair of neighbouring centres on different sides has a distance between them.
    torus = shapes.torus(1.0, 0.37, 96)
    nodes = [np.linspace(-1.5, 1.5, 24), np.linspace(-1.5, 1.5, 21), np.linspace(-0.5, 0.5, 9)]
    out = surface_distances(torus.vertices, [torus.triangles], [torus.face_tag], [1], nodes)
    table = np.full((*out.material.shape, 6), np.inf)
    table[tuple(out.cell.T)] = out.distance
    for axis in range(3):
        inside = np.moveaxis(out.material > 0, axis, 0)
        towards_next = np.moveaxis(table[..., 2 * axis + 1], axis, 0)[:-1]
        towards_back = np.moveaxis(table[..., 2 * axis], axis, 0)[1:]
        change = inside[1:] != inside[:-1]
        assert np.all(np.isfinite(towards_next[change]))
        assert np.all(np.isfinite(towards_back[change]))


def test_two_bodies_share_their_interface() -> None:
    left, right = shapes.box((0, 0, 0), (1.3, 2, 2)), shapes.box((1.3, 0, 0), (3, 2, 2))
    vertices = np.concatenate([left.vertices, right.vertices])
    bodies = [left.triangles, right.triangles + len(left.vertices)]
    tags = [np.full(len(left.triangles), 1), np.full(len(right.triangles), 2)]
    nodes = [np.arange(4.0), np.arange(3.0), np.arange(3.0)]
    out = surface_distances(vertices, bodies, tags, [1, 2], nodes, band=1)
    assert out.material[:, 0, 0].tolist() == [1, 2, 2]
    rows = _rows(out)
    np.testing.assert_allclose(out.distance[rows[0, 0, 0], 1], 0.8)
    np.testing.assert_allclose(out.distance[rows[1, 0, 0], 0], 0.2)
    assert out.signed is not None
    assert out.signed[1, 0, 0] == pytest.approx(-0.2)

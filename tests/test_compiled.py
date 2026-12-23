r"""Module: test_compiled

Description: Compiled kernels answer exactly as their NumPy references.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from voxelmesh import compiled
from voxelmesh.geometry import shapes
from voxelmesh.mesh.pinch import count_pinches, resolve_pinches
from voxelmesh.mesh.thin import thin_cells
from voxelmesh.mesh.topology import boundary_faces
from voxelmesh.voxelize import fraction_3d
from voxelmesh.voxelize.distance import surface_distances
from voxelmesh.voxelize.rays import ray_hits

pytest.importorskip("numba")


def _both(monkeypatch: pytest.MonkeyPatch, call: Callable[[], Any]) -> tuple[Any, Any]:
    monkeypatch.setattr(compiled, "ENABLED", True)
    assert compiled.kernels() is not None
    fast = call()
    monkeypatch.setattr(compiled, "ENABLED", False)
    return fast, call()


def _tilted_torus() -> Any:
    torus = shapes.torus(1.0, 0.35, 48)
    c, s = np.cos(0.4), np.sin(0.4)
    turn = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return torus.vertices @ turn.T, torus.triangles


def _ties() -> Any:
    """A box whose faces, edges and diagonals the rays hit exactly."""
    box = shapes.box((0.0, 0.0, 0.0), (1.0, 1.0, 1.0))
    return box.vertices, box.triangles


@pytest.mark.parametrize("surface", [_tilted_torus, _ties])
def test_ray_hits(monkeypatch: pytest.MonkeyPatch, surface: Callable[[], Any]) -> None:
    vertices, triangles = surface()
    y = np.linspace(-1.5, 1.5, 25)
    z = np.linspace(-1.5, 1.5, 13)

    def call() -> Any:
        ids, x, triangle = ray_hits(vertices, triangles, y, z)
        order = np.lexsort((triangle, ids))
        return ids[order], x[order], triangle[order]

    fast, slow = _both(monkeypatch, call)
    assert len(slow[0]) > 0
    np.testing.assert_array_equal(fast[0], slow[0])
    np.testing.assert_allclose(fast[1], slow[1], rtol=0, atol=1e-14)
    np.testing.assert_array_equal(fast[2], slow[2])


@pytest.mark.parametrize(("surface", "k"), [(_tilted_torus, 1), (_tilted_torus, 3), (_ties, 2)])
def test_fraction(monkeypatch: pytest.MonkeyPatch, surface: Callable[[], Any], k: int) -> None:
    vertices, triangles = surface()
    x = np.linspace(-1.5, 1.5, 25)
    y = -1.5 + 3.0 * np.linspace(0.0, 1.0, 18) ** 1.3  # graded
    z = np.linspace(-1.0, 1.25, 10)
    fast, slow = _both(monkeypatch, lambda: fraction_3d(vertices, triangles, x, y, z, k))
    assert fast.dtype == slow.dtype
    np.testing.assert_allclose(fast, slow, rtol=0, atol=1e-6)


def test_open_surface_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    vertices, triangles = _ties()
    nodes = np.linspace(-0.5, 1.5, 9)

    def call() -> None:
        with pytest.raises(ValueError, match="not watertight"):
            fraction_3d(vertices, triangles[1:], nodes, nodes, nodes, 2)

    _both(monkeypatch, call)


@pytest.mark.parametrize("shape", [(17, 13), (9, 8, 11), (1, 6, 5)])
@pytest.mark.parametrize("density", [0.3, 0.7])
def test_mask_kernels(
    monkeypatch: pytest.MonkeyPatch, shape: tuple[int, ...], density: float
) -> None:
    rng = np.random.default_rng(7)
    mask = rng.random(shape) < density
    fraction = rng.random(shape, dtype=np.float32)

    def call() -> list[Any]:
        faces = boundary_faces(mask)
        return [
            count_pinches(mask),
            *resolve_pinches(mask, fraction, "fill"),
            *resolve_pinches(mask, fraction, "remove"),
            thin_cells(mask),
            thin_cells(mask, 5),
            faces.axis,
            faces.outward,
            faces.index,
            faces.cell,
        ]

    for fast, slow in zip(*_both(monkeypatch, call), strict=True):
        np.testing.assert_array_equal(fast, slow)


def test_distance_band(monkeypatch: pytest.MonkeyPatch) -> None:
    vertices, triangles = _tilted_torus()
    nodes = [np.linspace(-1.5, 1.5, 31), np.linspace(-1.5, 1.5, 22), np.linspace(-1.0, 1.0, 19)]
    tags = [np.zeros(len(triangles), np.int64)]

    def call() -> Any:
        out = surface_distances(vertices, [triangles], tags, [1], nodes, band=2)
        return out.signed, out.distance

    fast, slow = _both(monkeypatch, call)
    np.testing.assert_allclose(fast[0], slow[0], rtol=0, atol=1e-6)
    np.testing.assert_allclose(fast[1], slow[1], rtol=0, atol=1e-13)

r"""Tests for fractions, pinch removal, boundary and statistics.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import numpy as np
import pytest
from numpy.typing import NDArray

from voxelmesh.frame import Frame
from voxelmesh.geometry import TriSurface, shapes
from voxelmesh.grid import RectilinearGrid
from voxelmesh.mesh import VoxelMesh
from voxelmesh.mesh.pinch import count_pinches, resolve_pinches
from voxelmesh.mesh.topology import boundary_faces, count_components, drop_small_components
from voxelmesh.stats import mesh_statistics
from voxelmesh.voxelize import fraction_3d


def _phi(surface: TriSurface, nodes: list[NDArray[np.float64]], k: int = 4) -> NDArray[np.float32]:
    return fraction_3d(surface.vertices, surface.triangles, nodes[0], nodes[1], nodes[2], k)


def _volume(phi: NDArray[np.float32], nodes: list[NDArray[np.float64]]) -> float:
    return float(np.einsum("ijk,i,j,k->", phi.astype(float), *(np.diff(x) for x in nodes)))


def test_box_on_grid_planes_is_exact() -> None:
    nodes = [np.linspace(-1, 2, 7)] * 3
    phi = _phi(shapes.box(), nodes)
    expected = np.zeros((6, 6, 6), np.float32)
    expected[2:4, 2:4, 2:4] = 1.0
    np.testing.assert_array_equal(phi, expected)


def test_partial_box_fraction_is_analytic() -> None:
    nodes = [np.array([0.0, 1.0, 2.0])] * 3
    phi = _phi(shapes.box((0, 0, 0), (1.3, 1.5, 0.75)), nodes, k=4)
    np.testing.assert_allclose(phi[0, 0, 0], 0.75, atol=1e-6)
    np.testing.assert_allclose(phi[1, 0, 0], 0.3 * 0.75, atol=1e-6)
    np.testing.assert_allclose(phi[0, 1, 0], 0.5 * 0.75, atol=1e-6)


def test_rays_through_edges_and_vertices() -> None:
    # Sub-ray positions fall exactly on the box diagonals and octahedron vertices.
    v = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], float)
    f = np.array(
        [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]
    )
    nodes = [np.linspace(-1.25, 1.25, 6)] * 3
    phi = _phi(TriSurface.create(v, f), nodes, k=1)
    assert phi[2, 2, 2] == 1.0
    assert phi[0, 0, 0] == 0.0
    assert _volume(phi, nodes) == pytest.approx(4 / 3, rel=0.3)


def _brute_force(
    surface: TriSurface, nodes: list[NDArray[np.float64]], k: int
) -> NDArray[np.float64]:
    """Reference: every sub-ray of every cell against every triangle."""
    c = surface.corners
    out = np.zeros(tuple(len(x) - 1 for x in nodes))
    for index in np.ndindex(out.shape):
        lo = np.array([nodes[a][index[a]] for a in range(3)])
        hi = np.array([nodes[a][index[a] + 1] for a in range(3)])
        total = 0.0
        for m in range(k):
            for n in range(k):
                p = lo[1:] + (np.array([m, n]) + 0.5) / k * (hi - lo)[1:]
                a, b, d = c[:, 0, 1:] - p, c[:, 1, 1:] - p, c[:, 2, 1:] - p
                w = np.stack(
                    [u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0] for u, v in ((b, d), (d, a), (a, b))], 1
                )
                hit = np.all(w > 0, axis=1) | np.all(w < 0, axis=1)
                x = np.sort((w[hit] * c[hit, :, 0]).sum(1) / w[hit].sum(1))
                for x0, x1 in zip(x[0::2], x[1::2], strict=True):
                    total += max(0.0, min(x1, hi[0]) - max(x0, lo[0])) / (hi[0] - lo[0])
        out[index] = total / k**2
    return out


def test_matches_brute_force_on_rotated_torus() -> None:
    rng = np.random.default_rng(3)
    frame = Frame.from_surface(rng.normal(size=3), rng.normal(size=3))
    torus = shapes.torus(1.0, 0.4, 24)
    local = torus.with_vertices(frame.to_local(torus.vertices))
    low, high = local.bounds()
    nodes = [np.linspace(a, b, 8) for a, b in zip(low, high, strict=True)]
    np.testing.assert_allclose(_phi(local, nodes, 3), _brute_force(local, nodes, 3), atol=1e-5)


def test_sphere_volume_converges() -> None:
    sphere = shapes.sphere(1.0, 128)
    errors = []
    for n, k in ((5, 1), (13, 2), (29, 8)):
        nodes = [np.linspace(-1.03, 1.07, n + 1)] * 3
        errors.append(abs(_volume(_phi(sphere, nodes, k), nodes) / sphere.volume() - 1.0))
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 5e-4


def test_frame_invariance() -> None:
    rng = np.random.default_rng(5)
    cylinder = shapes.cylinder(0.5, 1.0, 64)
    for _ in range(4):
        frame = Frame.from_surface(rng.normal(size=3), rng.normal(size=3))
        local = cylinder.with_vertices(frame.to_local(cylinder.vertices))
        low, high = local.bounds()
        nodes = [np.linspace(a, b, 25) for a, b in zip(low, high, strict=True)]
        assert _volume(_phi(local, nodes), nodes) == pytest.approx(cylinder.volume(), rel=3e-3)


def test_open_surface_is_rejected() -> None:
    box = shapes.box()
    with pytest.raises(ValueError, match="watertight"):
        _phi(TriSurface.create(box.vertices, box.triangles[2:]), [np.linspace(0, 1, 5)] * 3)


@pytest.mark.parametrize("shape", [(6, 7), (5, 6, 7)])
def test_checkerboard_pinches_are_filled(shape: tuple[int, ...]) -> None:
    mask = np.indices(shape).sum(axis=0) % 2 == 0
    phi = np.random.default_rng(0).random(shape).astype(np.float32)
    filled, added = resolve_pinches(mask, phi, "fill")
    assert count_pinches(filled) == 0
    assert np.all(filled[mask])
    assert added.sum() == filled.sum() - mask.sum()
    removed, _ = resolve_pinches(mask, phi, "remove")
    assert count_pinches(removed) == 0
    assert not np.any(removed & ~mask)
    reported, _ = resolve_pinches(mask, phi, "report")
    np.testing.assert_array_equal(reported, mask)


def test_fill_takes_best_neighbour_and_handles_corners() -> None:
    mask = np.zeros((2, 2, 2), bool)
    mask[0, 0, 0] = mask[1, 1, 1] = True
    assert count_pinches(mask) == 1
    phi = np.full((2, 2, 2), 0.1, np.float32)
    phi[0, 1, 0] = 0.4
    filled, _ = resolve_pinches(mask, phi)
    assert filled[0, 1, 0]
    assert count_components(filled)[1] == 1
    assert count_pinches(filled) == 0


def test_random_masks_end_without_pinches() -> None:
    rng = np.random.default_rng(11)
    for density in (0.2, 0.5, 0.8):
        mask = rng.random((9, 8, 7)) < density
        phi = rng.random(mask.shape).astype(np.float32)
        for mode in ("fill", "remove"):
            assert count_pinches(resolve_pinches(mask, phi, mode)[0]) == 0


def test_boundary_faces_point_outwards() -> None:
    mask = np.zeros((3, 4, 5), bool)
    mask[1, 1:3, 2] = True
    faces = boundary_faces(mask)
    assert len(faces) == 10
    grid = RectilinearGrid(tuple(np.arange(n + 1.0) for n in mask.shape))
    corners = faces.node_indices().astype(float)
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    np.testing.assert_array_equal(normal, faces.normals())
    assert faces.areas(grid).sum() == pytest.approx(10.0)


def test_boundary_edges_2d_run_counter_clockwise() -> None:
    faces = boundary_faces(np.ones((1, 1), bool))
    ends = faces.node_indices().astype(float)
    direction = ends[:, 1] - ends[:, 0]
    np.testing.assert_array_equal(np.stack([direction[:, 1], -direction[:, 0]], 1), faces.normals())


def test_islands_and_statistics() -> None:
    mask = np.zeros((6, 3, 3), bool)
    mask[:2] = True
    mask[4, 0, 0] = True
    assert drop_small_components(mask, 2).sum() == 18
    grid = RectilinearGrid(tuple(np.arange(n + 1.0) for n in mask.shape))
    mesh = VoxelMesh(grid, Frame.preset("xy"), mask.astype(np.float32), mask, np.zeros_like(mask))
    stats = mesh_statistics(mesh, geometry_volume=19.0)
    assert (stats["cells"], stats["components"], stats["nodes"]) == (19, 2, 56)
    assert stats["volume_error_percent"] == pytest.approx(0.0)
    nodes, connectivity, cells = mesh.unstructured()
    assert (len(nodes), connectivity.shape, cells.shape) == (56, (19, 8), (19, 3))

r"""Module: test_web_merge

Description: Large meshes are drawn with their flat faces joined.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from typing import Any

import numpy as np
import pytest

pytest.importorskip("pyvista")
pytest.importorskip("trame")

from voxelmesh.frame import Frame
from voxelmesh.grid import RectilinearGrid
from voxelmesh.mesh import VoxelMesh
from voxelmesh_web import render
from voxelmesh_web.controller import size_note
from voxelmesh_web.merge import merge_faces


def _mesh(mask: np.ndarray) -> VoxelMesh:
    nodes = tuple(np.linspace(0.0, 1.0, n + 1) ** 1.5 for n in mask.shape)
    frame = Frame.preset("xy") if mask.ndim == 3 else Frame.from_line((1.0, 0.0, 0.0))
    fraction = mask.astype(np.float32)
    return VoxelMesh(RectilinearGrid(nodes), frame, fraction, mask, np.zeros_like(mask))


def _enclosed(data: Any) -> float:
    """Volume inside outward quads (divergence theorem)."""
    quads = data.points[data.regular_faces]
    normal = 0.5 * np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])
    return float(np.sum(normal * quads.mean(axis=1)) / 3.0)


def test_a_large_grid_gets_advice_about_the_file() -> None:
    assert size_note(1_000_000) == ""
    assert "about 6 GB" in size_note(512**3)


def test_rectangles_cover_every_face_once() -> None:
    rng = np.random.default_rng(3)
    mask = rng.random((3, 20, 30)) < 0.8
    plane, u, v = np.nonzero(mask)
    found = merge_faces(plane[:, None], u, v)
    cover = np.zeros((3, 20, 30), int)
    for (u0, u1), (v0, v1), first in zip(found.u, found.v, found.first, strict=True):
        cover[plane[first], u0:u1, v0:v1] += 1
    np.testing.assert_array_equal(cover, mask.astype(int))
    assert np.all((u >= found.u[found.owner, 0]) & (u < found.u[found.owner, 1]))
    assert np.all((v >= found.v[found.owner, 0]) & (v < found.v[found.owner, 1]))
    assert len(found.first) < len(u)


@pytest.mark.parametrize("seed", [1, 2])
def test_joined_surface_encloses_the_mesh(monkeypatch: pytest.MonkeyPatch, seed: int) -> None:
    mask = np.random.default_rng(seed).random((7, 6, 5)) < 0.6
    mesh = _mesh(mask)
    plain = render.voxel_surface(mesh)
    monkeypatch.setattr(render, "MERGE_ABOVE", 0)
    joined = render.voxel_surface(mesh)
    assert "merged" in joined.field_data
    assert joined.n_cells < plain.n_cells
    assert _enclosed(joined) == pytest.approx(mesh.volume(), rel=1e-6)
    assert _enclosed(plain) == pytest.approx(mesh.volume(), rel=1e-6)


def test_a_box_becomes_six_rectangles(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(render, "MERGE_ABOVE", 0)
    data = render.voxel_surface(_mesh(np.ones((8, 9, 10), bool)))
    assert data.n_cells == 6
    assert data.n_points == 8
    np.testing.assert_allclose(data.cell_data["fraction"], 1.0)


def test_a_clip_does_not_bring_back_the_cells(monkeypatch: pytest.MonkeyPatch) -> None:
    mesh = _mesh(np.ones((8, 8, 8), bool))
    monkeypatch.setattr(render, "MERGE_ABOVE", 350)  # the whole has 384 faces, the half 256
    half = mesh.cell_mask.copy()
    half[4:] = False
    assert "merged" in render.voxel_surface(mesh, half).field_data


def test_2d_cells_are_joined_counter_clockwise(monkeypatch: pytest.MonkeyPatch) -> None:
    mask = np.ones((6, 4), bool)
    mask[0, 0] = False
    mesh = _mesh(mask)
    monkeypatch.setattr(render, "MERGE_ABOVE", 0)
    data = render.voxel_surface(mesh)
    quads = data.points[data.regular_faces]
    area = 0.5 * np.cross(quads[:, 2] - quads[:, 0], quads[:, 3] - quads[:, 1])[:, 2]
    assert data.n_cells == 2
    assert np.all(area > 0)
    assert float(area.sum()) == pytest.approx(mesh.volume(), rel=1e-6)


def test_scene_says_when_it_joined_faces(monkeypatch: pytest.MonkeyPatch) -> None:
    scene = render.Scene()
    mesh = _mesh(np.ones((4, 4, 4), bool))
    scene.show_mesh(mesh)
    assert not scene.merged
    monkeypatch.setattr(render, "MERGE_ABOVE", 10)
    scene.show_mesh(mesh)
    assert scene.merged

r"""Tests for equal cells, the suggested size and thin walls.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from voxelmesh import api
from voxelmesh.geometry import shapes
from voxelmesh.grid.suggest import suggest_size
from voxelmesh.mesh.thin import thin_cells

MODELS = Path(__file__).resolve().parents[1] / "examples" / "models"


def _job(**data: Any) -> api.MeshJob:
    data.setdefault("input", {"path": "m.stl"})
    data.setdefault("grid", {"h": 0.01})
    return api.job_from_dict(data)


@pytest.mark.parametrize("h", [0.007, 0.0031])
def test_every_cell_has_the_requested_size(h: float) -> None:
    body = shapes.box((0.001, 0.0, -0.002), (0.038, 0.029, 0.021))
    result = api.run(_job(grid={"h": h, "spacing": "exact"}), geometry=body)
    grid = result.mesh.grid
    low, high = body.bounds()
    for axis, nodes in enumerate(grid.nodes):
        np.testing.assert_allclose(np.diff(nodes), h, rtol=1e-12)
        assert nodes[0] == pytest.approx(low[axis], abs=1e-15)
        assert high[axis] - 1e-12 <= nodes[-1] < high[axis] + h
    inside = float(result.mesh.fraction.sum(dtype=np.float64)) * h**3
    assert inside == pytest.approx(body.volume(), rel=0.05)  # before the keep rule


def test_exact_spacing_of_a_tilted_grid_and_axis_sizes() -> None:
    grid = {"h": 0.004, "spacing": "exact", "axes": {"e2": {"h": 0.0025}}}
    frame = {"normal": [0.2, 0.3, 1.0], "direction": [1.0, 0.1, 0.0]}
    result = api.run(_job(grid=grid, frame=frame), geometry=shapes.sphere(0.02, 32))
    for axis, h in enumerate((0.004, 0.0025, 0.004)):
        np.testing.assert_allclose(result.mesh.grid.sizes(axis), h, rtol=1e-12)


def test_counts_are_multiples() -> None:
    body = shapes.box((0, 0, 0), (0.1, 0.06, 0.03))
    grid = {"h": 0.01, "spacing": "exact", "multiple_of": 8}
    shape = api.run(_job(grid=grid), geometry=body).mesh.grid.shape
    assert shape == (16, 8, 8)


def test_cell_count_is_free_of_round_off() -> None:
    body = shapes.box((0, 0, 0), (0.1, 0.1, 0.1))
    grid = api.run(_job(grid={"h": 0.005, "spacing": "exact"}), geometry=body).mesh.grid
    assert grid.shape == (20, 20, 20)


@pytest.mark.parametrize(
    "extra",
    [
        {"breakpoints": {"e1": [0.01]}},
        {"axes": {"e1": {"segments": [{"type": "uniform", "h": 0.001}]}}},
        {"refinement": [{"near": {"plane": {"axis": "e1", "coordinate": 0}}, "h_min": 0.001}]},
    ],
)
def test_exact_spacing_refuses_fixed_lines(extra: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="exact spacing"):
        _job(grid={"h": 0.01, "spacing": "exact", **extra})


def test_multiple_of_needs_exact_spacing() -> None:
    with pytest.raises(ValueError, match="multiple_of"):
        _job(grid={"h": 0.01, "multiple_of": 8})


@pytest.mark.parametrize(
    ("faces", "h", "expected"),
    [
        ([[0.0, 0.02, 0.05]], 0.007, 0.005),
        ([[0.02], [0.03]], 0.01, 0.01),
        ([[0.0]], 0.01, None),  # no face away from the start
        ([[0.01, 0.01 * np.sqrt(2)]], 0.005, None),  # no common measure
    ],
)
def test_suggested_size(faces: list[list[float]], h: float, expected: float | None) -> None:
    result = suggest_size([0.0] * len(faces), faces, h)
    assert result == (expected if expected is None else pytest.approx(expected))


@pytest.mark.cad
def test_suggestion_puts_the_pyramid_steps_on_grid_lines() -> None:
    job = _job(input={"path": str(MODELS / "stepped_pyramid.step")}, grid={"h": 0.007})
    geometry = api.load_geometry(job)
    assert api.suggest_size(job, geometry) == pytest.approx(0.005)


def test_thin_rows_are_found() -> None:
    mask = np.zeros((6, 6, 6), bool)
    mask[1:5, 1:5, 1:5] = True
    assert not thin_cells(mask).any()
    mask[:] = False
    mask[:, :, 2:4] = True  # a plate two cells thick
    assert thin_cells(mask).sum() == mask.sum()


def test_thin_plate_is_reported() -> None:
    plate = shapes.box((0, 0, 0), (0.1, 0.1, 0.02))
    statistics = api.run(_job(), geometry=plate).statistics
    assert statistics["thin_cells"] == statistics["cells"] == 200
    block = shapes.box((0, 0, 0), (0.05, 0.05, 0.05))
    assert api.run(_job(), geometry=block).statistics["thin_cells"] == 0


def test_side_sets_in_exact_spacing() -> None:
    body = shapes.box((0, 0, 0), (0.035, 0.03, 0.03))  # ends between grid lines along e1
    sets = [{"name": "right", "select": {"side": "e1_max"}}]
    result = api.run(_job(grid={"h": 0.01, "spacing": "exact"}, sets=sets), geometry=body)
    right = next(s for s in result.sets if s.name == "right")
    assert result.mesh.grid.shape == (4, 3, 3)
    assert len(right.ids) == 9
    faces = result.mesh.boundary_faces
    assert set(faces.index[right.ids, 0].tolist()) == {4}

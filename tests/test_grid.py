r"""Tests for units, expressions, frames, config and grids.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import numpy as np
import pytest

from voxelmesh.config import GridSpec, job_from_dict, job_to_dict
from voxelmesh.expr import compile_expression
from voxelmesh.frame import Frame
from voxelmesh.grid import build_grid, spacing
from voxelmesh.grid.breakpoints import merge_breakpoints
from voxelmesh.grid.refinement import Zone
from voxelmesh.pipeline import local_reference
from voxelmesh.units import unit_scale


def test_units() -> None:
    assert unit_scale("MM") == 1e-3
    with pytest.raises(ValueError, match="unknown unit"):
        unit_scale("parsec")


def test_expression_values() -> None:
    f = compile_expression("min(x**2, 1) + max(y, -y) * cos(pi)", ["x", "y"])
    np.testing.assert_allclose(f(np.array([0.5, 3.0]), -2.0), [-1.75, -1.0])


@pytest.mark.parametrize(
    "text",
    ["__import__('os')", "x.real", "x[0]", "[1]", "lambda: 1", "open('f')", "z", "x < 1", "'a'"],
)
def test_expression_whitelist(text: str) -> None:
    with pytest.raises(ValueError, match=r"allowed|argument|invalid"):
        compile_expression(text, ["x"])


def test_frame_orthonormal_and_round_trip() -> None:
    rng = np.random.default_rng(1)
    for _ in range(20):
        frame = Frame.from_surface(rng.normal(size=3), rng.normal(size=3))
        np.testing.assert_allclose(frame.axes @ frame.axes.T, np.eye(3), atol=1e-12)
        assert np.linalg.det(frame.axes) == pytest.approx(1.0)
        p = rng.normal(size=(5, 3))
        np.testing.assert_allclose(frame.to_global(frame.to_local(p)), p, atol=1e-12)
    with pytest.raises(ValueError, match="parallel"):
        Frame.from_surface([0, 0, 1], [0, 0, 2])


def test_frame_2d_plane_origin() -> None:
    frame = Frame.from_line([0, 1, 0], origin=[3.0, 4.0, 5.0])
    np.testing.assert_allclose(frame.to_global([[1.0, 2.0]]), [[-2.0, 1.0, 5.0]])


def test_config_round_trip_and_errors() -> None:
    job = job_from_dict({"input": {"path": "a.stl"}, "grid": {"h": "1e-3"}})
    assert job.grid.h == 1e-3
    assert job_from_dict(job_to_dict(job)) == job
    with pytest.raises(ValueError, match="unknown key"):
        job_from_dict({"input": {"path": "a.stl"}, "grid": {"hh": 1}})
    with pytest.raises(ValueError, match="threshold"):
        job_from_dict({"input": {"path": "a"}, "grid": {"h": 1}, "voxelize": {"threshold": 0}})


def test_breakpoints_merge() -> None:
    points = merge_breakpoints(0.0, 1.0, user=[0.5, 2.0], snapped=[0.51, 0.999, 0.2], min_gap=0.05)
    np.testing.assert_allclose(points, [0.0, 0.2, 0.5, 1.0])


def test_grid_hits_bounds_and_breakpoints() -> None:
    spec = GridSpec(h=0.13, breakpoints={"e1": [0.31], "e2": [0.5]})
    grid = build_grid([0, 0, 0], [1, 1, 0.4], spec)
    for axis in range(3):
        assert grid.sizes(axis).max() <= 0.13 * (1 + 1e-9)
    assert 0.31 in grid.nodes[0]
    assert 0.5 in grid.nodes[1]
    assert (grid.nodes[2][0], grid.nodes[2][-1]) == (0.0, 0.4)


def test_grid_from_n_and_budget() -> None:
    assert build_grid([0, 0], [2.0, 1.0], GridSpec(n=20)).shape == (20, 10)
    with pytest.raises(ValueError, match="budget"):
        build_grid([0, 0], [1, 1], GridSpec(h=0.01), cell_budget=100)


def test_end_spacing_sizes_and_growth() -> None:
    d = np.diff(spacing.end_spacing(10.0, 0.1, 0.4, growth_max=1.2, h_max=1.0))
    assert d[0] == pytest.approx(0.1, rel=1e-6)
    assert d[-1] == pytest.approx(0.4, rel=1e-6)
    ratio = d[1:] / d[:-1]
    assert max(ratio.max(), 1 / ratio.min()) <= 1.2 + 1e-6
    assert d.max() <= 1.0 + 1e-9


def test_size_function_equidistribution() -> None:
    size = compile_expression("1 + 4*(s - 0.5)**2", ["s"])
    x = spacing.equidistribute(1.0, lambda s: 0.01 * size(s))
    mid = 0.5 * (x[1:] + x[:-1])
    ratio = np.diff(x) / size(mid)
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-3)
    assert ratio[0] <= 0.01 * (1 + 1e-9)
    with pytest.raises(ValueError, match="> 0"):
        spacing.equidistribute(1.0, lambda s: s - 0.5)


def test_blending_limits_jumps() -> None:
    spec = GridSpec(h=0.1, breakpoints={"e1": [0.02]})
    d = build_grid([0, 0], [2.0, 1.0], spec).sizes(0)
    ratio = d[1:] / d[:-1]
    assert max(ratio.max(), 1 / ratio.min()) <= 1.2 + 1e-6
    assert d.max() <= 0.1 * (1 + 1e-9)


def test_refinement_zone() -> None:
    zone = Zone(0.5, 0.5, h_min=0.01, d_min=0.05, d_max=0.3)
    grid = build_grid([0, 0], [1.0, 1.0], GridSpec(h=0.1), zones={0: [zone]})
    near = np.abs(grid.centers(0) - 0.5) < 0.04
    assert grid.sizes(0)[near].max() <= 0.011
    assert grid.sizes(0).max() <= 0.1 * (1 + 1e-9)
    assert grid.shape[1] == 10


@pytest.mark.parametrize(("reference", "first", "last"), [(0.37, 0.0, 1.0), (-0.2, -0.2, 1.0)])
def test_reference_is_a_grid_line_and_stretches_the_box(
    reference: float, first: float, last: float
) -> None:
    grid = build_grid([0.0, 0.0], [1.0, 0.5], GridSpec(h=0.1), reference={"e1": reference})
    x = grid.nodes[0]
    assert x[0] == pytest.approx(first)
    assert x[-1] == pytest.approx(last)
    assert np.min(np.abs(x - reference)) < 1e-12
    assert np.all(np.diff(x) <= 0.1 * (1 + 1e-9))
    np.testing.assert_allclose(grid.nodes[1], np.linspace(0.0, 0.5, 6))  # other axes unchanged


def test_reference_is_validated() -> None:
    base = {
        "input": {"path": "x.stl", "dimension": 2},
        "grid": {"h": 0.1, "reference": {"w": 0.0}},
    }
    with pytest.raises(ValueError, match="unknown axis"):
        job_from_dict(base)
    base["grid"]["reference"] = {"x": float("inf")}  # type: ignore[index]
    with pytest.raises(ValueError, match="finite"):
        job_from_dict(base)
    base["grid"]["reference"] = {"x": 0.25}  # type: ignore[index]
    job = job_from_dict(base)
    assert job_from_dict(job_to_dict(job)).grid.reference == {"x": 0.25}


def test_reference_maps_to_the_grid_axis_of_a_frame() -> None:
    job = job_from_dict(
        {"input": {"path": "x.stl", "dimension": 2}, "grid": {"h": 0.1, "reference": {"y": 0.3}}}
    )
    assert local_reference(job, Frame.from_line([1, 0, 0], [0, 0, 1])) == {"e2": 0.3}
    # Plane normal to x: e1 = y, e2 = x cross y = z, so y is e1.
    assert local_reference(job, Frame.from_line([0, 1, 0], [1, 0, 0])) == {"e1": 0.3}
    # A plane normal to y has no line perpendicular to y.
    with pytest.raises(ValueError, match="not along a grid axis"):
        local_reference(job, Frame.from_line([1, 0, 0], [0, 1, 0]))
    job.grid.reference = {"x": 0.3}
    # e1 = x, e2 = y cross x = -z: x stays e1 whatever the sign of the other axis.
    assert local_reference(job, Frame.from_line([1, 0, 0], [0, 1, 0])) == {"e1": 0.3}
    job.grid.reference = {"z": 0.3}
    assert local_reference(job, Frame.from_line([1, 0, 0], [0, 1, 0])) == {"e2": -0.3}

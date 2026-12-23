r"""Tests for the 2D pipeline.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from voxelmesh import api
from voxelmesh.export import read_cgns, write_cgns
from voxelmesh.geometry import TriSurface, shapes
from voxelmesh.geometry.implicit import implicit_loops
from voxelmesh.geometry.region import PolyRegion
from voxelmesh.geometry.section import region_from_planar_surface, slice_surface
from voxelmesh.io.cad import read_cad_face
from voxelmesh.io.stl import write_stl
from voxelmesh.voxelize.fraction2d import fraction_2d

ELLIPSE = "x**2/0.04 + y**2/0.01 - 1"


def _job(f: str, h: float = 0.01, **extra: Any) -> api.MeshJob:
    data: dict[str, Any] = {
        "input": {"dimension": 2, "implicit": {"f": f, "window": [-0.25, 0.25, -0.15, 0.15]}},
        "grid": {"h": h},
    }
    data.update(extra)
    return api.job_from_dict(data)


def test_fraction_2d_matches_brute_force() -> None:
    rng = np.random.default_rng(2)
    angles = np.sort(rng.uniform(0, 2 * np.pi, 17))
    radius = rng.uniform(0.4, 1.0, 17)
    outer = np.stack([radius * np.cos(angles), radius * np.sin(angles)], 1)
    hole = 0.2 * np.array([[1, 0], [0, -1], [-1, 0], [0, 1]], float)
    points = np.concatenate([outer, hole])
    loop = np.arange(17)
    segments = np.concatenate(
        [np.stack([loop, np.roll(loop, -1)], 1), 17 + np.array([[0, 1], [1, 2], [2, 3], [3, 0]])]
    )
    x = np.array([-1.1, -0.7, -0.2, -0.15, 0.0, 0.4, 1.1])
    y = np.array([-1.0, -0.4, 0.0, 0.05, 0.6, 1.0])
    got = fraction_2d(points, segments, x, y)
    m = 200
    for i, j in np.ndindex(got.shape):
        px = x[i] + (np.arange(m) + 0.5) / m * (x[i + 1] - x[i])
        py = y[j] + (np.arange(m) + 0.5) / m * (y[j + 1] - y[j])
        gx, gy = np.meshgrid(px, py, indexing="ij")
        a, b = points[segments[:, 0]], points[segments[:, 1]]
        dy = np.where(a[:, 1] == b[:, 1], 1.0, b[:, 1] - a[:, 1])
        crosses = (a[:, 1] > gy[..., None]) != (b[:, 1] > gy[..., None])
        at = a[:, 0] + (gy[..., None] - a[:, 1]) / dy * (b[:, 0] - a[:, 0])
        inside = np.sum(crosses & (at > gx[..., None]), axis=-1) % 2 == 1
        assert got[i, j] == pytest.approx(inside.mean(), abs=5e-3)


@pytest.mark.parametrize(
    ("f", "area"),
    [
        ("x**2 + y**2 - 0.01", np.pi * 0.01),
        (ELLIPSE, np.pi * 0.2 * 0.1),
        ("(x**2 + y**2 - 0.01) * (x**2 + y**2 - 0.0025)", np.pi * 0.0075),
    ],
)
def test_disc_ellipse_annulus_area(f: str, area: float) -> None:
    result = api.run(_job(f, h=0.005))
    assert isinstance(result.geometry, PolyRegion)
    assert result.geometry.area() == pytest.approx(area, rel=1e-4)
    assert result.statistics["volume"] == pytest.approx(area, rel=1e-2)
    fraction = result.mesh.fraction.astype(float)
    assert np.sum(fraction * result.mesh.cell_volumes()) == pytest.approx(area, rel=1e-4)


def test_contour_points_lie_on_the_curve() -> None:
    points, segments, tags = implicit_loops(ELLIPSE, [-0.25, 0.25, -0.15, 0.15], 100)
    value = points[:, 0] ** 2 / 0.04 + points[:, 1] ** 2 / 0.01 - 1
    np.testing.assert_allclose(value, 0.0, atol=1e-9)
    assert set(tags) == {1}
    assert len(points) == len(segments)


def test_region_clipped_by_the_window() -> None:
    points, segments, tags = implicit_loops("x", [-1, 1, -1, 1], 16)
    assert set(tags) == {1, 2, 4, 5}
    a, b = points[segments[:, 0]], points[segments[:, 1]]
    assert 0.5 * np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="empty"):
        implicit_loops("1 + x**2", [-1, 1, -1, 1])


def test_planar_surface_and_slice() -> None:
    square = TriSurface.create(
        np.array([[0, 0, 2], [2, 0, 2], [2, 1, 2], [0, 1, 2]], float),
        np.array([[0, 2, 1], [0, 3, 2]]),
    )
    region = region_from_planar_surface(square)
    assert region.area() == pytest.approx(2.0)
    np.testing.assert_allclose(region.normal, [0, 0, 1])
    cut = slice_surface(shapes.cylinder(1.0, 2.0, 128), [0, 0, 1.0], [0, 0, 1])
    assert cut.area() == pytest.approx(np.pi, rel=1e-3)
    with pytest.raises(ValueError, match="does not cut"):
        slice_surface(shapes.box(), [0, 0, 5], [0, 0, 1])
    with pytest.raises(ValueError, match="planar"):
        region_from_planar_surface(shapes.box())


def _ringed_prism(n: int = 24) -> TriSurface:
    """A closed unit-radius prism with a ring of vertices at mid height."""
    angle = 2 * np.pi * np.arange(n) / n
    ring = np.stack([np.cos(angle), np.sin(angle)], axis=1)
    vertices = np.vstack(
        [np.column_stack([ring, np.full(n, z)]) for z in (0.0, 1.0, 2.0)] + [[0, 0, 0], [0, 0, 2]]
    )
    triangles = []
    for i in range(n):
        j = (i + 1) % n
        for low in (0, n):
            triangles += [[low + i, low + j, low + j + n], [low + i, low + j + n, low + i + n]]
        triangles += [[3 * n, j, i], [3 * n + 1, 2 * n + i, 2 * n + j]]
    return TriSurface.create(vertices, np.array(triangles))


@pytest.mark.parametrize("normal", [[0, 0, 1], [0, 0, -1]])
def test_slice_through_mesh_vertices_is_closed(normal: list[float]) -> None:
    n = 24
    cut = slice_surface(_ringed_prism(n), [0, 0, 1.0], normal)
    assert cut.area() == pytest.approx(0.5 * n * np.sin(2 * np.pi / n), rel=1e-12)


def test_tight_chord_tolerance_on_a_flat_face() -> None:
    pytest.importorskip("gmsh")
    path = Path(__file__).parents[1] / "examples" / "models" / "annulus_2d.step"
    region = read_cad_face(path, chord_tolerance=1e-7)
    used = region.vertices[np.unique(region.segments)]
    radius = np.hypot(used[:, 0], used[:, 1])
    outer = used[radius > 0.04]
    angle = np.sort(np.arctan2(outer[:, 1], outer[:, 0]))
    assert 0.05 * np.max(np.diff(angle)) ** 2 / 8 < 1.5e-7


def test_slice_job(tmp_path: Path) -> None:
    path = tmp_path / "box.stl"
    write_stl(shapes.box((0, 0, 0), (0.04, 0.02, 0.01)), path)
    job = api.job_from_dict(
        {
            "input": {"path": str(path), "dimension": 2, "slice": {"point": [0, 0, 0.005]}},
            "grid": {"h": 0.005},
        }
    )
    result = api.run(job)
    assert result.mesh.grid.shape == (8, 4)
    assert result.statistics["cells"] == 32
    np.testing.assert_allclose(result.mesh.node_points(np.array([[0, 0]]))[0], [0, 0, 0.005])


def test_rotated_frame_keeps_the_area() -> None:
    result = api.run(_job(ELLIPSE, h=0.005, frame={"direction": [1, 1, 0]}))
    assert result.statistics["volume"] == pytest.approx(np.pi * 0.02, rel=1e-2)
    np.testing.assert_allclose(result.mesh.frame.axes[0], [2**-0.5, 2**-0.5, 0])


@pytest.mark.parametrize("layout", ["structured", "unstructured"])
def test_2d_cgns_and_boundary_conditions(tmp_path: Path, layout: str) -> None:
    job = _job(
        "max(abs(x) - 0.1, abs(y) - 0.05)",
        sets=[
            {"name": "right", "select": {"normal": "+e1"}},
            {"name": "bottom", "kind": "edge", "select": {"side": "e2_min"}},
            {"name": "corner", "kind": "node", "select": {"points": [[0.1, 0.05]]}},
        ],
    )
    result = api.run(job)
    assert result.statistics["patches"] == {
        "right": 10,
        "bottom": 20,
        "corner": 1,
        "unassigned": 30,
    }
    out = tmp_path / "r.cgns"
    write_cgns(out, result.mesh, layout=layout, sets=result.sets)
    data = read_cgns(out)
    assert data.cell_dim == 2
    zone = data.zones["voxels" if layout == "structured" else "elements"]
    location, points, _ = zone.bcs["right"]
    if layout == "structured":
        assert location == "IFaceCenter"
        assert points.shape == (10, 2)
        assert set(points[:, 0]) == {21}
    else:
        assert location == "EdgeCenter"
        assert zone.elements["Elements"][0] == 7
        assert zone.elements["Boundary"][1].shape == (60, 2)


@pytest.mark.web
def test_vtk_reader_loads_2d(tmp_path: Path) -> None:
    pyvista = pytest.importorskip("pyvista")
    result = api.run(_job(ELLIPSE))
    out = tmp_path / "e.cgns"
    write_cgns(out, result.mesh)
    reader = pyvista.get_reader(str(out))
    reader.load_boundary_patch = False
    block = reader.read()["Base"][0]
    assert block.threshold(0.5, scalars="CellMask").n_cells == result.mesh.n_cells


def test_implicit_region_in_millimetres_matches_metres() -> None:
    in_m = api.load_geometry(_job(ELLIPSE))
    in_mm = api.load_geometry(
        api.job_from_dict(
            {
                "input": {
                    "dimension": 2,
                    "implicit": {
                        "f": "x**2/200**2 + y**2/100**2 - 1",
                        "window": [-250, 250, -150, 150],
                        "units": "mm",
                    },
                },
                "grid": {"h": 0.01},
            }
        )
    )
    assert isinstance(in_m, api.PolyRegion)
    assert isinstance(in_mm, api.PolyRegion)
    assert in_mm.area() == pytest.approx(in_m.area(), rel=1e-3)
    with pytest.raises(ValueError, match="unit"):
        api.job_from_dict(
            {
                "input": {
                    "dimension": 2,
                    "implicit": {"f": "x", "window": [-1, 1, -1, 1], "units": "parsec"},
                },
                "grid": {"h": 0.1},
            }
        ).validate()

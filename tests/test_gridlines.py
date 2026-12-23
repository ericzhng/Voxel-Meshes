r"""Module: tests.test_gridlines

Description: The fixed grid lines of the web form: placing, listing and drawing them.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-22
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray

pytest.importorskip("trame")
pytest.importorskip("pyvista")

from voxelmesh.geometry import shapes
from voxelmesh.io.stl import write_stl
from voxelmesh_web import picking, snapping
from voxelmesh_web.controller import Controller
from voxelmesh_web.gridlines import line_warnings, new_positions
from voxelmesh_web.render import Scene
from voxelmesh_web.state import job_from_state, state_from_job

pytestmark = pytest.mark.web


@pytest.mark.parametrize(
    ("mode", "value", "expected"),
    [
        ("distance", "30", [40.0]),
        ("percent", "25", [35.0]),
        ("middle", "", [60.0]),
        ("divide", "4", [35.0, 60.0, 85.0]),
    ],
)
def test_new_positions_are_measured_from_the_start(
    mode: str, value: str, expected: list[float]
) -> None:
    assert new_positions(mode, value, 10.0, 110.0) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("mode", "value", "message"),
    [
        ("distance", "100", "between 0 and 100"),
        ("distance", "", "enter a number"),
        ("percent", "0", "between 0 and 100"),
        ("divide", "2.5", "whole number"),
        ("divide", "nan", "finite"),
    ],
)
def test_new_positions_outside_the_model_are_refused(mode: str, value: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        new_positions(mode, value, 10.0, 110.0)


def test_line_warnings_say_what_the_grid_does() -> None:
    warnings = line_warnings(
        [33.0, 33.5, 150.0, 100.0, 60.0, 72.0], [62.0], 0.0, 100.0, h=10.0, min_gap=1.0
    )
    assert warnings[0] == ""
    assert "merged" in warnings[1]
    assert "Outside" in warnings[2]
    assert "Already" in warnings[3]
    assert "Only 2 mm" in warnings[4]  # from the automatic line at 62 mm
    assert warnings[5] == ""


def _box(tmp_path: Path, **settings: object) -> Controller:
    path = tmp_path / "box.stl"
    write_stl(shapes.box((0.01, 0, 0), (0.05, 0.03, 0.02)), path)  # starts at x = 10 mm
    session = Controller({}, Scene())
    session.state.update(file_path=str(path), n="", h="5", node="grid", **settings)
    session.load()
    return session


def _drawn(session: Controller) -> set[str]:
    actors = session.scene.plotter.renderer.actors
    return {n for n, a in actors.items() if n.startswith("line_") and a.visibility}


def test_add_and_remove_lines(tmp_path: Path) -> None:
    session = _box(tmp_path)
    session.state.update(line_axis="e1", line_mode="divide", line_value="4")
    session.add_line()
    assert session.state["bp_e1"] == "20, 30, 40"  # mesh coordinates, as saved in projects
    row = session.state["line_rows"][0]
    assert row["title"] == "e1 along +x, 0 to 40 mm"
    assert [line["text"] for line in row["lines"]] == ["10 mm", "20 mm", "30 mm"]
    session.add_line()  # the same lines are not added twice
    assert session.state["bp_e1"] == "20, 30, 40"
    assert _drawn(session) == {f"line_user3_0_{k}" for k in range(3)}
    session.remove_line("e1", 1)
    assert session.state["bp_e1"] == "20, 40"
    assert _drawn(session) == {"line_user3_0_0", "line_user3_0_1"}


def test_steps_before_meshing_show_the_model_again(tmp_path: Path) -> None:
    session = _box(tmp_path, bp_e2="15")
    session.apply()
    actors = session.scene.plotter.renderer.actors  # type: ignore[union-attr]
    for node, mesh in (("results", True), ("grid", False), ("frame", False), ("sets", True)):
        session.state["node"] = node
        session.redraw()
        assert session.state["mesh_view"] is mesh, node
        assert bool(actors["mesh"].visibility) is mesh, node
        assert bool(_drawn(session)) is (node == "grid"), node
    assert session.result is not None  # looking back does not throw the mesh away


def test_region_spacing_stays_where_it_was_put(tmp_path: Path) -> None:
    session = _box(tmp_path)  # from x = 10 to 50 mm
    session.add_segment({"axis": "e1", "type": "uniform", "h": "2"}, "10", "20")
    assert session.state["segments"][0]["between"] == ["20", "30"]  # mesh coordinates, mm
    assert session.state["segment_rows"] == [
        {"text": "e1, 10 to 20 mm: uniform, 2 mm", "warning": ""}
    ]
    assert _drawn(session) == {"line_user3_0_0", "line_user3_0_1"}
    session.state.update(line_axis="e1", line_mode="distance", line_value="5")
    session.add_line()
    job = job_from_state(session.state)
    assert job.grid.axes["e1"].segments[0].between == [0.02, 0.03]
    assert job_from_state(state_from_job(job)).grid == job.grid
    choices = [c["title"] for c in session.state["line_rows"][0]["regions"]]
    assert choices == ["0 to 5 mm", "5 to 10 mm", "10 to 20 mm", "20 to 40 mm"]


@pytest.mark.parametrize(
    ("start", "end", "message"),
    [
        ("15", "30", "overlaps the region 10 to 20 mm"),
        ("30", "20", "From below To"),
        ("", "41", "between 0 and 40"),
    ],
)
def test_a_region_that_cannot_be_used_is_not_added(
    tmp_path: Path, start: str, end: str, message: str
) -> None:
    session = _box(tmp_path)
    session.add_segment({"axis": "e1", "type": "uniform", "h": "2"}, "10", "20")
    with pytest.raises(ValueError, match=message):
        session.add_segment({"axis": "e1", "type": "uniform", "h": "1"}, start, end)
    assert len(session.state["segments"]) == 1
    assert len(session.state["segment_rows"]) == 1


def test_lines_are_drawn_in_the_grid_step_only(tmp_path: Path) -> None:
    session = _box(tmp_path, bp_e2="15")
    assert _drawn(session) == {"line_user3_1_0"}
    for node, shown in (("geometry", False), ("frame", False), ("segments", True)):
        session.state["node"] = node
        session.redraw()
        assert bool(_drawn(session)) is shown, node


def test_2d_lines_and_outside_warning() -> None:
    session = Controller({}, Scene())
    session.state.update(source="implicit", dimension=2, h="10", node="grid", bp_e1="50, 900")
    session.state["line_axis"] = "e3"
    session.load()
    assert session.state["line_axis"] == "e1"  # there is no e3 in 2D
    assert [row["axis"] for row in session.state["line_rows"]] == ["e1", "e2"]
    warnings = [line["warning"] for line in session.state["line_rows"][0]["lines"]]
    assert warnings[0] == ""
    assert "Outside" in warnings[1]
    assert _drawn(session) == {"line_user2_0_0"}
    points = session.scene.plotter.renderer.actors["line_user2_0_0"].mapper.dataset.points
    np.testing.assert_allclose(points[:, 0], 0.05)  # a line across the shape at x = 50 mm


_MODELS = Path(__file__).parents[1] / "examples" / "models"
_SIZE = (900, 900)


def _model(name: str, kind: str, **settings: object) -> Controller:
    pytest.importorskip("gmsh")
    session = Controller({}, Scene())
    session.state.update(file_path=str(_MODELS / name), n="", h="5", node="grid", **settings)
    session.state.update(line_pick_kind=kind)
    session.load()
    return session


def _click(
    session: Controller,
    point_mm: tuple[float, float, float],
    towards: tuple[float, ...],
    mode: str = "partition",
) -> None:
    """Click the pixel of a point, looking at it from the direction ``towards``."""
    target = np.array(point_mm) * 1e-3
    out = np.array(towards, dtype=np.float64)
    out /= np.linalg.norm(out)
    camera = picking.client_camera(
        {
            "position": target + 0.5 * out,
            "focalPoint": target,
            "viewUp": (0.0, 1.0, 0.0),
            "parallelProjection": True,
            "parallelScale": 0.08,
            "viewAngle": 30.0,
        }
    )
    pixel: NDArray[np.float64] = picking.project(camera, _SIZE, target[None])[0]
    session.state["pick_mode"] = mode
    session.box_selection([pixel[0], pixel[0], pixel[1], pixel[1]], camera, _SIZE)


def _lines_mm(session: Controller) -> tuple[list[float], ...]:
    return tuple(
        sorted(float(v) for v in str(session.state[f"bp_e{a}"]).split(",") if v.strip())
        for a in (1, 2, 3)
    )


@pytest.mark.parametrize(
    ("parts", "across"), [("both", [12, 20, 28]), ("centre", [20]), ("edges", [12, 28])]
)
def test_picking_the_rim_of_a_hole(parts: str, across: list[float]) -> None:
    session = _model("plate_with_holes.step", "edge", line_pick_parts=parts)
    _click(session, (28, 20, 10), (0, 0, 1))  # holes of radius 8 mm, one centred at (20, 20)
    e1, e2, e3 = _lines_mm(session)
    assert e1 == pytest.approx(across, abs=1e-3)
    assert e2 == pytest.approx(across, abs=1e-3)
    assert e3 == []
    assert session.state["pick_mode"] == ""


def test_picking_the_wall_inside_a_hole() -> None:
    session = _model("plate_with_holes.step", "face")
    _click(session, (28, 20, 9), (-0.4, 0, 1))  # seen through the opening
    e1, e2, e3 = _lines_mm(session)
    assert e1 == pytest.approx([12, 20, 28], abs=1e-3)
    assert e2 == pytest.approx([12, 20, 28], abs=1e-3)
    assert e3 == []


@pytest.mark.parametrize(
    ("kind", "point", "expected"),
    [
        ("face", (50, 15, 40), ([], [], [40])),  # the top of the second step
        ("edge", (50, 10, 40), ([], [10], [40])),  # its front edge
        ("point", (10, 10, 40), ([10], [10], [40])),  # its corner
    ],
)
def test_picking_a_face_an_edge_and_a_point(
    kind: str, point: tuple[float, float, float], expected: tuple[list[float], ...]
) -> None:
    session = _model("stepped_pyramid.step", kind)
    _click(session, point, (0, 0, 1))
    for found, wanted in zip(_lines_mm(session), expected, strict=True):
        assert found == pytest.approx(wanted, abs=1e-3)


@pytest.mark.parametrize("point", [(100, 60, 0), (108, 60, 0)])  # inside a hole, on its rim
def test_picking_a_hole_of_a_2d_shape(point: tuple[float, float, float]) -> None:
    session = _model("plate_with_holes_2d.step", "face", dimension=2)
    _click(session, point, (0, 0, 1))
    e1, e2, _ = _lines_mm(session)
    assert e1 == pytest.approx([92, 100, 108], abs=1e-3)
    assert e2 == pytest.approx([52, 60, 68], abs=1e-3)


def test_a_click_on_nothing_changes_nothing() -> None:
    session = _model("stepped_pyramid.step", "edge")
    _click(session, (170, 170, 0), (0, 0, 1))
    assert _lines_mm(session) == ([], [], [])
    assert session.state["pick_mode"] == "partition"  # still waiting for a click


def test_a_curve_that_is_no_circle_is_refused() -> None:
    t = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    points = np.column_stack([2 * np.cos(t), np.sin(t)])
    edges = np.column_stack([np.arange(64), np.roll(np.arange(64), -1)])
    groups = snapping.chains(points, edges, np.zeros(64, np.int64))
    with pytest.raises(ValueError, match="neither straight nor a circle"):
        snapping.edge_positions(points, edges, groups, 5)


def test_fit_circle_on_an_arc() -> None:
    t = np.linspace(0, 0.5 * np.pi, 12)
    circle = snapping.fit_circle(np.column_stack([3 + 2 * np.cos(t), -1 + 2 * np.sin(t)]))
    assert circle is not None
    np.testing.assert_allclose(circle[0], [3, -1], atol=1e-9)
    assert circle[1] == pytest.approx(2.0)


@pytest.mark.parametrize(("top", "message"), [(1.0, None), (0.8, "not")])
def test_a_cylinder_gives_its_circle_but_a_cone_does_not(top: float, message: str | None) -> None:
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    ring = np.column_stack([np.cos(t), np.sin(t)])
    points = np.vstack(
        [np.column_stack([ring, np.zeros(40)]), np.column_stack([top * ring, np.ones(40)])]
    )
    i, j = np.arange(40), (np.arange(40) + 1) % 40
    triangles = np.vstack([np.column_stack([i, j, j + 40]), np.column_stack([i, j + 40, i + 40])])
    tags = np.zeros(len(triangles), np.int64)
    if message:
        with pytest.raises(ValueError, match=message):
            snapping.face_positions(points, triangles, tags, 0)
        return
    found = snapping.face_positions(points, triangles, tags, 0)
    assert found[0] == pytest.approx([-1, 0, 1], abs=1e-9)
    assert found[1] == pytest.approx([-1, 0, 1], abs=1e-9)
    assert 2 not in found


@pytest.mark.parametrize(
    ("x", "expected"),
    [(5.0, ("0", "10")), (15.0, ("10", "25")), (39.0, ("25", "40"))],
)
def test_pick_a_region_in_the_view(tmp_path: Path, x: float, expected: tuple[str, str]) -> None:
    session = _box(tmp_path, bp_e1="20, 35")  # the box starts at x = 10 mm
    session.state.update(node="segments", seg_axis="e1")
    _click(session, (10 + x, 15, 20), (0, 0, 1), "region")  # on the top face, seen from above
    assert (session.state["seg_from"], session.state["seg_to"]) == expected
    assert session.state["pick_mode"] == ""
    assert session.scene.plotter.renderer.actors["region3"].visibility
    session.state["node"] = "grid"
    session.redraw()
    assert not session.scene.plotter.renderer.actors["region3"].visibility


def test_a_click_beside_the_model_picks_no_region(tmp_path: Path) -> None:
    session = _box(tmp_path)
    session.state.update(node="segments", seg_axis="e1")
    _click(session, (200, 200, 20), (0, 0, 1), "region")
    assert (session.state["seg_from"], session.state["pick_mode"]) == ("", "region")


def test_pick_a_region_of_a_flat_shape() -> None:
    session = Controller({}, Scene())
    session.state.update(source="implicit", dimension=2, h="10", node="segments")
    session.load()
    session.state.update(seg_axis="e1", line_axis="e1", line_mode="middle")
    session.add_line()
    low = session.geometry.vertices[:, 0].min() * 1e3  # type: ignore[union-attr]
    _click(session, (low + 1.0, 0.0, 0.0), (0, 0, 1), "region")
    assert session.state["seg_from"] == "0"
    assert session.scene.plotter.renderer.actors["region2"].visibility


def test_the_region_is_drawn_with_the_live_page_state(tmp_path: Path) -> None:
    # The page's state is not a dict: it has no ``get``, for one.
    from voxelmesh_web.app import create_server

    _, session = create_server("voxelmesh-region")
    path = tmp_path / "box.stl"
    write_stl(shapes.box((0, 0, 0), (0.05, 0.03, 0.02)), path)
    session.state["file_path"], session.state["h"] = str(path), "5"
    session.load()
    session.state["node"], session.state["seg_to"] = "segments", "10"
    session.redraw()
    assert session.scene is not None
    assert session.scene.plotter.renderer.actors["region3"].visibility


def test_the_page_has_no_broken_attributes() -> None:
    # A double quote inside an attribute value ends it early and blanks the whole page.
    from voxelmesh_web.app import create_server

    server, _ = create_server("voxelmesh-gridlines")
    layout = str(server.state["trame__template_main"])
    assert "Pick in the view" in layout
    assert "Between lines" in layout
    assert "Show or hide the tree" in layout
    # The list of fixed lines belongs to the Grid form, above the Refinement one.
    assert layout.index("row in line_rows") < layout.index("Refine near")
    assert "dimension >= 3 ? [{title:" in layout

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

pytest.importorskip("trame")
pytest.importorskip("pyvista")

from voxelmesh.geometry import shapes
from voxelmesh.io.stl import write_stl
from voxelmesh_web.controller import Controller
from voxelmesh_web.gridlines import line_warnings, new_positions
from voxelmesh_web.render import Scene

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

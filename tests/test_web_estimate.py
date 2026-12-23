"""What the page says before meshing."""

from pathlib import Path

import pytest

from voxelmesh import api
from voxelmesh.geometry import shapes

pytest.importorskip("trame")
pytest.importorskip("pyvista")

from test_web import write_stl
from voxelmesh_web.controller import Controller
from voxelmesh_web.estimate import estimate_rows, size_text, thin_note, time_text

pytestmark = pytest.mark.web


def test_sizes_and_times_are_rounded() -> None:
    assert [size_text(v) for v in (10, 2_500, 14e6, 1.59e9, 5.9e9)] == [
        "under 1 KB",
        "2.5 KB",
        "14 MB",
        "1.6 GB",
        "5.9 GB",
    ]
    assert time_text(1.0) == "a few seconds"
    assert time_text(27.1) == "about 25 seconds"
    assert time_text(600.0) == "about 10 minutes"


def test_estimates_of_the_largest_grid_match_the_measurements() -> None:
    rows = {row["name"]: row["value"] for row in estimate_rows(512**3, 1, False)}
    assert rows == {
        "Cells in the grid box": "134,217,728",
        "Memory to mesh": "about 1.7 GB",
        "Time to mesh": "about 10 seconds",
        "CGNS file": "about 6.0 GB",
        "Compact file (.h5)": "about 27 MB",
    }
    two = {row["name"]: row["value"] for row in estimate_rows(512**3, 2, True)}
    assert two["Memory to mesh"] == "about 2.8 GB"
    assert two["Time to mesh"] == "about 30 seconds"
    assert two["CGNS file"].endswith("before compression")
    over = estimate_rows(api.CELL_BUDGET + 1, 1, False)[0]["value"]
    assert "above the budget" in over


def test_thin_note_suggests_a_third_of_the_wall() -> None:
    assert thin_note(None) == ""
    note = thin_note(api.ThinWalls(axis=2, share=1.0, thickness=0.002, size=0.001))
    assert "along e3: about 2 mm thick where cells are 1 mm" in note
    assert "at most 0.66 mm" in note


def test_meshing_step_shows_cost_and_thin_walls(tmp_path: Path) -> None:
    path = tmp_path / "plate.stl"
    write_stl(shapes.box((0, 0, 0), (0.04, 0.03, 0.002)), path)
    session = Controller({})
    session.state.update(file_path=str(path), n="", h="1")
    session.load()
    assert session.state["estimate_rows"] == []  # worked out only where it is shown
    session.state["node"] = "apply"
    session.estimate_mesh()
    assert session.state["estimate_rows"][0]["value"] == "2,400"
    assert "Thin walls along e3" in session.state["thin_note"]
    session.state["h"] = "0.5"
    session.preview_grid()
    assert session.state["thin_note"] == ""
    session.new_project()
    assert session.state["estimate_rows"] == []

r"""Tests for equal cells and thin walls in the web controller.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from pathlib import Path

import pytest

pytest.importorskip("pyvista")
pytestmark = pytest.mark.web

from voxelmesh.geometry import shapes  # noqa: E402
from voxelmesh.io.stl import write_stl  # noqa: E402
from voxelmesh_web.controller import Controller  # noqa: E402
from voxelmesh_web.render import Scene  # noqa: E402
from voxelmesh_web.state import job_from_state, state_from_job  # noqa: E402


def _session(tmp_path: Path, size: tuple[float, float, float]) -> Controller:
    path = tmp_path / "box.stl"
    write_stl(shapes.box((0, 0, 0), size), path)
    session = Controller({}, Scene())
    session.state.update(file_path=str(path), n="", h="7")
    session.load()
    return session


def test_exact_spacing_offers_the_size_that_fits_the_faces(tmp_path: Path) -> None:
    session = _session(tmp_path, (0.05, 0.02, 0.01))
    session.state["spacing"] = "exact"
    session.preview_grid()
    assert session.state["suggested_h"] == "5"
    assert session.state["line_rows"][0]["auto"] == ""  # nothing is snapped in exact spacing
    session.use_suggested_size()
    session.preview_grid()
    assert (session.state["h"], session.state["suggested_h"]) == ("5", "")
    session.apply()
    assert session.result is not None
    assert session.result.mesh.grid.shape == (10, 4, 2)


def test_spacing_settings_round_trip(tmp_path: Path) -> None:
    session = _session(tmp_path, (0.05, 0.02, 0.01))
    session.state.update(spacing="exact", multiple_of="8")
    job = job_from_state(session.state)
    assert (job.grid.spacing, job.grid.multiple_of) == ("exact", 8)
    restored = state_from_job(job)
    assert (restored["spacing"], restored["multiple_of"]) == ("exact", "8")
    session.state["spacing"] = "fitted"  # the multiple is ignored, not an error
    assert job_from_state(session.state).grid.multiple_of is None


def test_thin_walls_can_be_shown(tmp_path: Path) -> None:
    session = _session(tmp_path, (0.07, 0.07, 0.014))  # two cells thick
    session.apply()
    scene = session.scene
    assert scene is not None
    assert "thin" not in scene.plotter.renderer.actors
    session.state["show_thin"] = True
    session.redraw()
    assert scene.plotter.renderer.actors["thin"].visibility
    assert any(row["name"] == "thin cells" for row in session.state["stats"])

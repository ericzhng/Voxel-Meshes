r"""Module: test_web_materials

Description: The materials step of the web UI.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import zipfile
from pathlib import Path

import numpy as np
import pytest

from voxelmesh.geometry import shapes

pytest.importorskip("pyvista")
pytest.importorskip("trame")

from voxelmesh_web.controller import Controller
from voxelmesh_web.render import Scene
from voxelmesh_web.state import job_from_state, state_from_job

pytestmark = pytest.mark.web


def _model(path: Path, count: int = 2, pitch: float = 10) -> Path:
    """A 3MF file of ``count`` cubes of 10 mm in a row, ``pitch`` mm apart."""
    objects, items = "", ""
    for number in range(1, count + 1):
        start = pitch * (number - 1)
        box = shapes.box((start, 0, 0), (start + 10, 10, 10))
        vertices = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in box.vertices)
        triangles = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in box.triangles)
        objects += (
            f'<object id="{number}" name="part{number}"><mesh><vertices>{vertices}</vertices>'
            f"<triangles>{triangles}</triangles></mesh></object>"
        )
        items += f'<item objectid="{number}"/>'
    model = (
        '<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
        f"<resources>{objects}</resources><build>{items}</build></model>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("3D/3dmodel.model", model)
    return path


def _open(tmp_path: Path, scene: Scene | None = None, count: int = 2) -> Controller:
    session = Controller({}, scene)
    session.upload("cubes.3mf", _model(tmp_path / "cubes.3mf", count).read_bytes())
    session.state["h"] = "5"
    return session


def _names(session: Controller) -> list[str]:
    return [row["material"] for row in session.state["solid_rows"]]


def test_bodies_are_listed_and_meshed_as_materials(tmp_path: Path) -> None:
    session = _open(tmp_path)
    assert _names(session) == ["part1", "part2"]
    session.apply()
    assert session.result is not None
    assert session.result.mesh.material_names == ("part1", "part2")
    rows = {r["name"]: r["value"] for r in session.state["stats"]}
    assert rows["material part1"] == "8 cells, 1000 mm^3, +0 %"
    assert rows["interface faces"] == "4"


def test_overlapping_bodies_are_warned_of(tmp_path: Path) -> None:
    session = _open(tmp_path)
    session.apply()
    assert session.state["overlap_note"] == ""  # touching is not overlapping
    session.upload("half.3mf", _model(tmp_path / "half.3mf", pitch=5).read_bytes())
    session.apply()
    assert session.state["overlap_note"].endswith("Partly given away: part2.")
    assert "overlapped solids" not in {r["name"] for r in session.state["stats"]}
    session.new_project()
    assert session.state["overlap_note"] == ""


def test_naming_bodies_alike_makes_one_material(tmp_path: Path) -> None:
    session = _open(tmp_path, count=3)
    session._append_set("s", "node", {"interface": ["part1", "part2"]})
    session.set_material(0, "steel")
    assert session.state["sets"][0]["select"] == {"interface": ["steel", "part2"]}
    session.set_material(2, "steel")
    assert _names(session) == ["steel", "part2", "steel"]
    assert [m["name"] for m in session.state["material_legend"]] == ["steel", "part2"]
    assert session.state["materials"] == [
        {"name": "steel", "solids": [1, 3]},
        {"name": "part2", "solids": [2]},
    ]
    session.set_material(2, "  ")  # back to its own
    assert _names(session) == ["steel", "part2", "part3"]


def test_a_bad_name_changes_nothing(tmp_path: Path) -> None:
    session = _open(tmp_path)
    with pytest.raises(ValueError, match="material name"):
        session.set_material(0, "a/b")
    assert _names(session) == ["part1", "part2"]
    assert session.state["materials"] == []


def test_materials_are_part_of_the_project(tmp_path: Path) -> None:
    session = _open(tmp_path)
    session.set_material(1, "copper")
    job = job_from_state(session.state)
    assert state_from_job(job)["materials"] == session.state["materials"]
    # A model with other bodies drops them.
    session.upload("one.3mf", _model(tmp_path / "one.3mf", 1).read_bytes())
    assert session.state["materials"] == []
    assert session.state["solid_rows"] == []


def test_the_view_colours_bodies_and_cells(tmp_path: Path) -> None:
    scene = Scene()
    session = _open(tmp_path, scene)
    session.state["node"] = "materials"
    session.redraw()
    held = scene._inputs["solids"]
    assert len(np.unique(held.cell_data["rgb"], axis=0)) == 2
    session.apply()
    session.redraw()
    held = scene._inputs["mesh_material"]
    assert len(np.unique(held.cell_data["rgb"], axis=0)) == 2
    session.state["color_by"] = "fraction"
    session.redraw()
    assert scene._actors["mesh"].visibility
    assert not scene._actors["mesh_material"].visibility


def test_flat_faces_can_all_be_taken(tmp_path: Path) -> None:
    gmsh = pytest.importorskip("gmsh")
    path = tmp_path / "flat.step"
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        a = gmsh.model.occ.addRectangle(0, 0, 0, 40, 50)
        b = gmsh.model.occ.addRectangle(40, 0, 0, 60, 50)
        gmsh.model.occ.fragment([(2, a)], [(2, b)])
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    scene = Scene()
    session = Controller({}, scene)
    session.upload("flat.step", path.read_bytes())
    assert [item["value"] for item in session.state["cad_faces"]][-1] == "all"
    assert session.state["solid_rows"] == []  # one face is chosen at first
    session.state["cad_face"] = "all"
    session.state["h"] = "10"
    session.load()
    assert len(session.state["solid_rows"]) == 2
    assert job_from_state(session.state).input.cad_face is None
    assert state_from_job(job_from_state(session.state))["cad_face"] == "all"
    session.state["node"] = "materials"
    session.redraw()
    assert scene._actors["solid_lines"].visibility
    session.apply()
    rows = {r["name"]: r["value"] for r in session.state["stats"]}
    assert rows[f"material {session.state['solid_rows'][0]['material']}"].startswith(
        "20 cells, 2000 mm^2"
    )

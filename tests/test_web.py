r"""Headless tests of the web UI: state mapping, actions and picking.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("trame")
pytest.importorskip("pyvista")

from vtkmodules.vtkRenderingCore import vtkCamera

from voxelmesh import api
from voxelmesh.geometry import shapes
from voxelmesh.geometry.region import PolyRegion
from voxelmesh.io.stl import write_stl
from voxelmesh_web import picking, project
from voxelmesh_web.app import create_server
from voxelmesh_web.controller import Controller, statistics_rows
from voxelmesh_web.render import Scene, set_data, voxel_surface
from voxelmesh_web.state import (
    _reference_of,
    default_state,
    job_from_state,
    mesh_dimension,
    reference_frame,
    state_from_job,
    to_metres,
    to_mm,
)

pytestmark = pytest.mark.web


def _session(tmp_path: Path) -> Controller:
    path = tmp_path / "box.stl"
    write_stl(shapes.box((0, 0, 0), (0.04, 0.03, 0.02)), path)
    session = Controller({})
    session.state.update(file_path=str(path), n="", h="10")
    return session


def _camera(position: tuple[float, float, float], up: tuple[float, float, float]) -> vtkCamera:
    camera = vtkCamera()
    camera.SetPosition(*position)
    camera.SetFocalPoint(0.02, 0.015, 0.01)
    camera.SetViewUp(*up)
    camera.SetParallelProjection(True)
    camera.SetParallelScale(0.03)
    return camera


def test_state_to_job_and_back() -> None:
    state = default_state()
    state.update(
        file_path="a.step",
        h="2",
        bp_e3="2, 10",
        segments=[{"axis": "e3", "type": "size_function", "h": "1 + s", "h_ref": "1"}],
        refinement=[{"near": {"cad_faces": [1]}, "h_min": 0.1, "d_min": 0.0, "d_max": 10.0}],
        sets=[{"name": "top", "kind": "face", "select": {"normal": "+e3"}}],
    )
    job = job_from_state(state)
    assert job.grid.breakpoints == {"e3": [0.002, 0.01]}
    assert job.grid.axes["e3"].segments[0].h == "1 + s"
    assert job.grid.n is None
    assert job_from_state(state_from_job(job)) == job
    implicit = default_state()
    implicit.update(source="implicit", dimension=2)
    job2 = job_from_state(implicit)
    assert job2.input.implicit is not None
    assert job_from_state(state_from_job(job2)) == job2
    state["ref_plane"] = ""
    with pytest.raises(ValueError, match="plane"):
        job_from_state(state)


def test_mesh_dimension_follows_model_and_source() -> None:
    assert mesh_dimension("file", 0, False) == 3
    assert mesh_dimension("file", 3, False) == 3
    assert mesh_dimension("file", 3, True) == 2
    assert mesh_dimension("file", 2, False) == 2
    assert mesh_dimension("implicit", 3, False) == 2


def test_load_preview_apply_sets_save(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.load()
    assert session.state["watertight"] == "not checked"
    session.check_watertight()
    assert session.state["watertight"] == "watertight"
    assert "24 cells" in session.state["estimate"]
    assert "<svg" in session.state["plot_svg"]
    session.apply()
    assert {"name": "cells", "value": "24"} in session.state["stats"]
    session.state.update(set_name="top", set_type="normal", rule_direction="+e3")
    session.add_rule_set()
    assert session.state["sets"][0]["count"] == 12
    session.state.update(set_name="both", set_type="union", rule_sets=["top"])
    session.add_rule_set()
    session.rename_set(0, "lid")
    assert session.state["sets"][1]["select"] == {"union": ["lid"]}
    session.state.update(set_name="bad", set_type="side", rule_side="e9_min")
    session.guard(session.add_rule_set)
    assert "side" in session.state["error"]
    assert len(session.state["sets"]) == 2
    session.state["save_path"] = str(tmp_path / "out" / "m.cgns")
    session.save()
    zone = api.read_cgns(tmp_path / "out" / "m.cgns").zones["voxels"]
    assert {"lid", "both", "unassigned_IFace"} <= set(zone.bcs)
    for name in ("out.cgns", "out.h5"):
        session.download_writer()(tmp_path / name)
        assert (tmp_path / name).read_bytes()[1:4] == b"HDF"
    assert "lid" in session.project_text()
    other = Controller({})
    other.open_project(tmp_path / "out" / "m.yaml")
    other.apply()
    assert other.result is not None
    assert other.result.mesh.n_cells == 24
    session.remove("sets", 1)
    assert [s["name"] for s in session.state["sets"]] == ["lid"]


def test_picking_sets_and_geometry(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.apply()
    size = (400, 400)
    above = _camera((0.02, 0.015, 1.0), (0, 1, 0))
    session.state.update(pick_mode="set", set_name="roof")
    # Rubber band over the whole window: only the 12 faces seen from above.
    session.box_selection([0, 400, 0, 400], above, size)
    assert session.state["picked_count"] == 12
    session.add_picked_set()
    assert session.state["sets"][0]["count"] == 12
    session.box_selection([200, 200, 200, 200], above, size)
    assert session.state["picked_count"] == 1
    session.clear_picked()
    session.state.update(set_kind="node", pick_mode="set")
    session.box_selection([0, 400, 0, 400], above, size)
    assert session.state["picked_count"] == 20

    front = _camera((1.0, 0.015, 0.01), (0, 0, 1))
    session.state["pick_mode"] = "partition"
    session.box_selection([200, 200, 200, 200], front, size)
    # The face seen is an end of the model, which is a grid line already.
    assert session.state["bp_e1"] == ""
    assert session.state["message"] == "There are already lines there"


def test_project_and_view_ray_agree() -> None:
    camera = _camera((0.5, 0.4, 0.3), (0, 0, 1))
    camera.SetParallelProjection(False)
    point = np.array([[0.01, 0.02, 0.005]])
    pixel = picking.project(camera, (640, 480), point)[0]
    start, stop = picking.view_ray(camera, (640, 480), pixel)
    offset = np.cross(stop - start, point[0] - start) / np.linalg.norm(stop - start)
    np.testing.assert_allclose(offset, 0.0, atol=1e-9)


def test_2d_session() -> None:
    session = Controller({})
    session.state.update(source="implicit", dimension=2, n="", h="20")
    session.apply()
    assert session.result is not None
    assert session.result.mesh.dimension == 2
    camera = vtkCamera()
    camera.SetPosition(0, 0, 1)
    camera.SetFocalPoint(0, 0, 0)
    camera.SetParallelProjection(True)
    camera.SetParallelScale(0.3)
    session.state["pick_mode"] = "set"
    session.box_selection([0, 400, 0, 400], camera, (400, 400))
    assert session.state["picked_count"] == session.result.statistics["boundary_faces"]


def test_server_builds() -> None:
    _, session = create_server("voxelmesh-test")
    assert session.state["node"] == "geometry"


def test_voxel_surface_holds_only_outer_faces(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.apply()
    assert session.result is not None
    mesh = session.result.mesh  # 4 x 3 x 2 cells
    data = voxel_surface(mesh)
    assert data.n_cells == 2 * (4 * 3 + 3 * 2 + 4 * 2)
    np.testing.assert_allclose(data.bounds, [0, 0.04, 0, 0.03, 0, 0.02], atol=1e-12)
    lower = mesh.cell_mask.copy()
    lower[2:] = False  # what a clip plane at the middle of e1 keeps
    assert voxel_surface(mesh, lower).bounds[1] == pytest.approx(0.02)


def test_browser_camera_picks_like_the_server_camera(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.apply()
    camera = picking.client_camera(
        {
            "position": [0.02, 0.015, 1.0],
            "focalPoint": [0.02, 0.015, 0.01],
            "viewUp": [0, 1, 0],
            "parallelProjection": True,
            "parallelScale": 0.03,
            "viewAngle": 30,
        }
    )
    session.state["pick_mode"] = "set"
    session.box_selection([0, 400, 0, 400], camera, (400, 400))
    assert session.state["picked_count"] == 12


def test_standard_views_and_model_name(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.scene = Scene()
    session.load()
    assert session.state["model_name"] == "box.stl"
    session.view("right")
    np.testing.assert_allclose(session.scene.camera.direction, [-1, 0, 0], atol=1e-9)
    session.view("top")
    np.testing.assert_allclose(session.scene.camera.direction, [0, 0, -1], atol=1e-9)


def test_set_highlight_is_cut_with_the_mesh(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.apply()
    session.state.update(set_name="top", set_type="normal", rule_direction="+e3")
    session.add_rule_set()
    assert session.result is not None
    mesh, top = session.result.mesh, session.result.sets[0]
    assert set_data(mesh, top).n_cells == 12
    half = set_data(mesh, top, (0, 0.02))
    assert half.n_cells == 6
    assert half.bounds[1] == pytest.approx(0.02)


def test_mesh_representations(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.scene = Scene()
    session.apply()
    for mode, name in (
        ("edges", "mesh"),
        ("surface", "mesh_surface"),
        ("wire", "mesh_wire"),
        ("points", "mesh_points"),
        ("volume", "mesh_volume"),
        ("feature", "mesh_feature"),
    ):
        session.state["mesh_mode"] = mode
        session.redraw()
        actors: Any = session.scene.plotter.renderer.actors
        shown = [k for k, v in actors.items() if k.startswith("mesh") and v.visibility]
        assert shown == [name]
    assert actors["mesh_volume"].prop.opacity < 1.0


def test_scene_reuses_its_actors(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.scene = Scene()
    session.apply()
    actors: Any = session.scene.plotter.renderer.actors
    first = actors["mesh"]
    session.state.update(clip_enabled=True, clip_axis=0, clip_position=0.5)
    session.redraw()
    assert actors["mesh"] is first
    assert first.mapper.dataset.bounds[1] == pytest.approx(0.02)


def test_project_reopens_with_settings_view_and_model(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.projects = tmp_path / "projects"
    session.load()
    session.apply()
    session.state.update(set_type="normal", rule_direction="+e3", set_name="lid", clip_enabled=True)
    session.add_rule_set()
    assert session.result is not None
    cells = session.result.mesh.n_cells
    session.check_unsaved()
    assert session.state["unsaved"]
    camera = {
        "position": [1.0, 2.0, 3.0],
        "focalPoint": [0.0, 0.0, 0.0],
        "viewUp": [0.0, 0.0, 1.0],
        "parallelProjection": False,
        "parallelScale": 0.5,
        "viewAngle": 30.0,
        "centerOfRotation": [0.0, 0.0, 0.0],
    }
    assert session.save_project("Lid box", camera)
    assert not session.state["unsaved"]
    copy = tmp_path / "projects" / "Lid box" / "model" / "box.stl"
    assert Path(session.state["file_path"]) == copy
    (tmp_path / "box.stl").unlink()  # the project must not depend on the original

    session.new_project()
    assert session.geometry is None
    for key, empty in (("h", ""), ("sets", []), ("project_name", "")):
        assert session.state[key] == empty

    other = Controller({})
    other.projects = session.projects
    other.refresh_projects()
    listed = [(p["name"], p["model"]) for p in other.state["project_list"]]
    assert listed == [("Lid box", "box.stl")]
    content = other.load_saved("Lid box")
    assert content.meshed
    assert content.camera is not None
    assert content.camera["position"] == [1.0, 2.0, 3.0]
    assert other.state["clip_enabled"]
    assert other.state["h"] == "10"
    assert not other.state["unsaved"]
    other.apply()
    assert other.result is not None
    assert other.result.mesh.n_cells == cells
    assert [s["name"] for s in other.state["sets"]] == ["lid"]
    other.check_unsaved()
    assert not other.state["unsaved"]


def test_project_names_are_checked_and_not_replaced_silently(tmp_path: Path) -> None:
    session = Controller({})
    session.projects = tmp_path
    for name in ("", "..", "a/b", "a\\b", "con", "x" * 65, "end."):
        with pytest.raises(ValueError, match="project name"):
            session.save_project(name)
    assert session.save_project("one")
    session.new_project()
    assert not session.save_project("One")
    assert session.save_project("one", overwrite=True)
    assert session.save_project("ONE", overwrite=True)
    assert session.state["project_name"] == "one"
    session.refresh_projects()
    assert [p["name"] for p in session.state["project_list"]] == ["one"]


def test_project_rejects_a_model_outside_its_folder(tmp_path: Path) -> None:
    session = Controller({})
    session.projects = tmp_path
    session.save_project("bad")
    path = tmp_path / "bad" / project.PROJECT_FILE
    text = path.read_text(encoding="utf-8").replace("model: null", "model: ../../secret.stl")
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="model name"):
        session.load_saved("bad")


def test_geometry_reloads_when_input_settings_change(tmp_path: Path) -> None:
    session = _session(tmp_path)
    assert session.needs_load()
    session.load()
    assert not session.needs_load()
    session.state["chord_tolerance"] = "1"
    assert session.needs_load()
    session.load()
    assert not session.needs_load()
    session.state["file_path"] = ""
    assert not session.needs_load()  # nothing to load without a file


def _open_box(path: Path) -> None:
    box = shapes.box((0, 0, 0), (0.04, 0.03, 0.02))
    write_stl(type(box)(box.vertices, box.triangles[:-2], box.face_tag[:-2]), path)


def test_meshing_a_solid_says_it_is_watertight(tmp_path: Path) -> None:
    session = _box_session(tmp_path)
    assert session.state["watertight"] == "not checked"
    session.apply()
    assert session.state["watertight"] == "watertight"  # meshing refuses a surface with holes


def test_a_new_body_the_plane_cut_misses_stays_open(tmp_path: Path) -> None:
    low, high, hole = tmp_path / "low.stl", tmp_path / "high.stl", tmp_path / "hole.stl"
    write_stl(shapes.box((0, 0, 0), (0.04, 0.03, 0.02)), low)
    write_stl(shapes.box((0, 0, 0.05), (0.04, 0.03, 0.07)), high)
    _open_box(hole)
    session = Controller({})
    session.state.update(slice_enabled=True, slice_point="0, 0, 10")
    session.upload("low.stl", low.read_bytes())
    with pytest.raises(ValueError, match="does not cut the body"):
        session.upload("high.stl", high.read_bytes())
    assert Path(session.state["file_path"]).name == "high.stl"  # so the plane can be moved onto it
    with pytest.raises(ValueError, match="not watertight"):
        session.upload("hole.stl", hole.read_bytes())  # no plane would help this one
    assert Path(session.state["file_path"]).name == "high.stl"


def test_a_new_file_of_the_same_name_is_the_one_shown(tmp_path: Path) -> None:
    short, tall = tmp_path / "short.stl", tmp_path / "tall.stl"
    write_stl(shapes.box((0, 0, 0), (0.04, 0.03, 0.02)), short)
    write_stl(shapes.box((0, 0, 0), (0.04, 0.03, 0.04)), tall)
    session = Controller({})
    session.state.update(slice_enabled=True, slice_point="0, 0, 10")
    session.upload("part.stl", short.read_bytes())
    assert "spans 0 to 20 mm" in session.state["slice_info"]
    session.upload("part.stl", tall.read_bytes())
    assert "spans 0 to 40 mm" in session.state["slice_info"]
    with pytest.raises(ValueError, match="truncated"):
        session.upload("part.stl", b"no model")
    assert Path(session.state["file_path"]).read_bytes() == tall.read_bytes()


def test_upload_detects_dimension_and_checks_watertight(tmp_path: Path) -> None:
    session = Controller({})
    box, hole, flat = tmp_path / "box.stl", tmp_path / "hole.stl", tmp_path / "flat.stl"
    write_stl(shapes.box((0, 0, 0), (0.04, 0.03, 0.02)), box)
    _open_box(hole)
    square = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    write_stl(api.TriSurface.create(square, np.array([[0, 1, 2], [0, 2, 3]])), flat)

    session.upload("box.stl", box.read_bytes())
    assert (session.state["model_dim"], session.state["dimension"]) == (3, 3)
    session.check_watertight()
    assert session.state["watertight"] == "watertight"

    session.upload("hole.stl", hole.read_bytes())  # still shown, so the user can see it
    assert session.state["model_info"]
    assert session.state["watertight"] == "not checked"
    with pytest.raises(ValueError, match="not watertight"):
        session.check_watertight()
    assert session.state["watertight"] == "not watertight"
    with pytest.raises(ValueError, match="not watertight"):
        api.run(session.prepare(), geometry=session.geometry)

    session.upload("flat.stl", flat.read_bytes())
    assert (session.state["model_dim"], session.state["dimension"]) == (2, 2)


@pytest.mark.parametrize(
    ("shape", "params", "area"),
    [
        ("circle", {"fp_r": "100"}, np.pi * 0.1**2),
        ("ellipse", {"fp_a": "200", "fp_b": "100"}, np.pi * 0.2 * 0.1),
        ("rectangle", {"fp_w": "400", "fp_h": "200"}, 0.4 * 0.2),
        (
            "rounded",
            {"fp_w": "400", "fp_h": "200", "fp_c": "50"},
            0.4 * 0.2 - (4 - np.pi) * 0.05**2,
        ),
        ("ring", {"fp_r": "100", "fp_ri": "50"}, np.pi * (0.1**2 - 0.05**2)),
        ("slot", {"fp_l": "400", "fp_w": "100"}, 0.3 * 0.1 + np.pi * 0.05**2),
    ],
)
def test_formula_shapes_have_the_expected_area(
    shape: str, params: dict[str, str], area: float
) -> None:
    state = default_state()
    state.update(source="implicit", dimension=2, formula_shape=shape, fc_x="10", **params)
    geometry = api.load_geometry(job_from_state(state))
    assert isinstance(geometry, api.PolyRegion)
    assert geometry.area() == pytest.approx(area, rel=2e-3)


def test_formula_inputs_are_validated() -> None:
    state = default_state()
    state.update(source="implicit", dimension=2, formula_shape="ring", fp_ri="200")
    with pytest.raises(ValueError, match="inner radius"):
        job_from_state(state)
    state.update(formula_shape="circle", fp_r="-1")
    with pytest.raises(ValueError, match="greater than zero"):
        job_from_state(state)
    state.update(formula_shape="custom", fw_x0="1", fw_x1="0")
    with pytest.raises(ValueError, match="drawing area"):
        job_from_state(state)


def test_reference_grid_spacing_and_lines() -> None:
    from voxelmesh_web.render import format_length, nice_step, reference_grid

    assert nice_step(0.1) == pytest.approx(0.01)  # 100 mm -> 10 mm
    assert nice_step(0.37) == pytest.approx(0.05)
    assert nice_step(2.0) == pytest.approx(0.2)
    assert format_length(0.01, 1e-3, "mm") == "10 mm"
    assert format_length(0.030000000000000002, 1e-3) == "30"
    low, high = np.array([0.0, 0.0, 0.0]), np.array([0.1, 0.06, 0.02])
    walls = reference_grid(low, high, 0.01)
    assert walls.shape[1:] == (2, 3)
    assert np.all(walls >= -1e-12)
    assert np.all(walls <= 0.1 + 1e-12)
    flat = reference_grid(low[:2], high[:2], 0.01)
    assert flat.shape == (11 + 7, 2, 2)


def test_grid_is_drawn_and_can_be_hidden(tmp_path: Path) -> None:
    path = tmp_path / "box.stl"
    write_stl(shapes.box((0, 0, 0), (0.04, 0.03, 0.02)), path)
    session = Controller({}, Scene())
    session.state.update(file_path=str(path), n="", h="10")
    session.load()
    assert session.state["show_grid"] is False  # off until asked for
    assert session.state["grid_step"] == ""
    session.state["show_grid"] = True
    session.redraw()
    assert session.state["grid_step"] == "Grid 5 mm"  # a 40 mm box
    session.state["show_grid"] = False
    session.redraw()
    assert session.state["grid_step"] == ""


def test_guides_have_tick_labels_and_bbox(tmp_path: Path) -> None:
    path = tmp_path / "box.stl"
    write_stl(shapes.box((0, 0, 0), (0.04, 0.03, 0.02)), path)  # written in mm, read as mm
    session = Controller({}, Scene())
    session.state.update(file_path=str(path), n="", h="10", show_grid=True)
    session.load()
    assert session.state["grid_step"] == "Grid 5 mm"
    labels = {(t["a"], t["t"]) for t in session.state["grid_ticks"]}
    assert {(0, "0"), (0, "40"), (2, "20")} <= labels
    assert session.state["grid_center"] == pytest.approx([0.02, 0.015, 0.01])
    assert session.state["bbox_size"] == ""
    session.state["show_bbox"] = True
    session.redraw()
    assert session.state["bbox_size"] == "Box 40 x 30 x 20 mm"
    session.state["show_grid"] = False
    session.redraw()
    assert session.state["grid_ticks"] == []


def test_custom_formula_is_in_millimetres() -> None:
    state = default_state()
    state.update(
        source="implicit",
        dimension=2,
        formula_shape="custom",
        implicit_f="x**2 + y**2 - 100**2",  # a disc of radius 100 mm
        fw_x0="-150",
        fw_x1="150",
        fw_y0="-150",
        fw_y1="150",
    )
    job = job_from_state(state)
    geometry = api.load_geometry(job)
    assert isinstance(geometry, api.PolyRegion)
    assert geometry.area() == pytest.approx(np.pi * 0.1**2, rel=2e-3)
    assert job.input.implicit is not None
    assert job.input.implicit.units == "mm"
    assert job_from_state(state_from_job(job)).input.implicit == job.input.implicit
    metres = api.job_from_dict(
        {
            "input": {
                "dimension": 2,
                "implicit": {"f": "x**2 + y**2 - 0.1**2", "window": [-0.15, 0.15, -0.15, 0.15]},
            },
            "grid": {"h": 0.01},
        }
    )
    back = state_from_job(metres)
    assert back["fw_x1"] == "150.0"
    region = api.load_geometry(job_from_state(back))
    assert isinstance(region, PolyRegion)
    assert region.area() == pytest.approx(np.pi * 0.1**2, rel=2e-3)


def test_project_saved_with_metre_formula_opens_in_millimetres() -> None:
    legacy = {"formula_shape": "ellipse", "fp_a": "0.2", "fp_b": "0.1", "fc_x": "0.01"}
    settings = project._check_settings(legacy)
    assert float(settings["fp_a"]) == pytest.approx(200.0)
    assert float(settings["fc_x"]) == pytest.approx(10.0)
    assert float(settings["fp_ri"]) == 50.0  # missing keys keep their millimetre defaults
    assert project._check_settings({"formula_units": "mm", "fp_a": "0.2"})["fp_a"] == "0.2"


def test_length_fields_are_millimetres_in_the_form_and_metres_in_the_job() -> None:
    assert to_metres("10.1") == 0.0101
    assert to_mm(0.0101) == "10.1"
    assert to_mm(1e-05) == "0.01"
    state = default_state()
    state.update(
        file_path="a.step",
        chord_tolerance="0.5",
        h="10.1",
        bp_e1="20, 30.5",
        segments=[
            {"axis": "e1", "type": "uniform", "n": "4", "h": "5"},
            {"axis": "e2", "type": "end_spacing", "n": "8", "start": "1", "end": "2"},
            {"axis": "e1", "type": "size_function", "h": "1 + s", "h_ref": "3"},
        ],
        refinement=[
            {
                "near": {"plane": {"axis": "e1", "coordinate": 25}},
                "h_min": 1,
                "d_min": 2,
                "d_max": 8,
            },
            {"near": {"box": [[0, 0, 0], [10, 20, 30]]}, "h_min": 2, "d_min": 0, "d_max": 4},
        ],
        slice_enabled=True,
        slice_point="0, 0, 12.5",
        dimension=2,
        model_dim=3,
    )
    job = job_from_state(state)
    assert job.input.chord_tolerance == 0.0005
    assert job.grid.h == 0.0101
    assert job.grid.breakpoints == {"e1": [0.02, 0.0305]}
    assert job.input.slice is not None
    assert job.input.slice.point == [0.0, 0.0, 0.0125]
    uniform = job.grid.axes["e1"].segments[0]
    assert uniform.h == 0.005
    graded = job.grid.axes["e2"].segments[0]
    assert (graded.start, graded.end) == (0.001, 0.002)
    formula = job.grid.axes["e1"].segments[1]
    assert (formula.h, formula.h_ref) == ("1 + s", 0.003)
    plane, box = job.grid.refinement
    assert plane.near["plane"]["coordinate"] == 0.025
    assert (plane.h_min, plane.d_min, plane.d_max) == (0.001, 0.002, 0.008)
    assert box.near["box"] == [[0, 0, 0], [0.01, 0.02, 0.03]]
    back = state_from_job(job)
    assert (back["h"], back["bp_e1"], back["slice_point"]) == ("10.1", "20, 30.5", "0, 0, 12.5")
    assert back["segments"][0]["h"] == "5"
    assert back["refinement"][0]["near"]["plane"]["coordinate"] == 25.0
    assert job_from_state(back).grid == job.grid


def test_project_saved_with_metre_lengths_opens_in_millimetres() -> None:
    legacy = {
        "formula_units": "mm",
        "h": "0.0101",
        "bp_e1": "0.02, 0.0305",
        "chord_tolerance": "",
        "segments": [{"axis": "e1", "type": "uniform", "n": "4", "h": "0.005"}],
        "refinement": [
            {
                "near": {"plane": {"axis": "e1", "coordinate": 0.025}},
                "h_min": 0.001,
                "d_min": 0.0,
                "d_max": 0.008,
            }
        ],
    }
    settings = project._check_settings(legacy)
    assert settings["h"] == "10.1"
    assert settings["bp_e1"] == "20, 30.5"
    assert settings["segments"][0]["h"] == "5"
    assert settings["refinement"][0]["near"]["plane"]["coordinate"] == 25.0
    assert settings["refinement"][0]["d_max"] == 8.0
    again = project._check_settings({**legacy, "length_units": "mm"})
    assert again["h"] == "0.0101"


def test_set_rules_are_millimetres_in_the_form_and_metres_in_the_job() -> None:
    state = default_state()
    state.update(
        file_path="a.step",
        sets=[
            {
                "name": "a",
                "kind": "face",
                "select": {"normal": "+e3", "box": [[0, 0, 0], [10, 20, 5.5]]},
            },
            {"name": "b", "kind": "node", "select": {"sphere": {"center": [1, 2, 3], "radius": 4}}},
            {
                "name": "c",
                "kind": "face",
                "select": {"half_space": {"point": [0, 0, 7], "normal": [0, 0, 1]}},
            },
            {"name": "d", "kind": "node", "select": {"points": [[10, 20, 30]]}},
            {"name": "e", "kind": "face", "select": {"union": ["a", {"box": [[0, 0], [1, 1]]}]}},
            {"name": "f", "kind": "face", "select": {"side": "e1_min", "cad_faces": [1]}},
        ],
    )
    job = job_from_state(state)
    a, b, c, d, e, f = (s.select for s in job.sets)
    assert a == {"normal": "+e3", "box": [[0, 0, 0], [0.01, 0.02, 0.0055]]}
    assert b == {"sphere": {"center": [0.001, 0.002, 0.003], "radius": 0.004}}
    assert c == {"half_space": {"point": [0, 0, 0.007], "normal": [0, 0, 1]}}
    assert d == {"points": [[0.01, 0.02, 0.03]]}
    assert e == {"union": ["a", {"box": [[0, 0], [0.001, 0.001]]}]}
    assert f == {"side": "e1_min", "cad_faces": [1]}
    back = state_from_job(job)["sets"]
    assert [s["select"] for s in back] == [s["select"] for s in state["sets"]]


def test_statistics_are_shown_in_millimetres() -> None:
    stats = {
        "cells": 24,
        "volume": 2.4e-5,
        "geometry_volume": 2.4e-5,
        "volume_error_percent": 0.5,
        "cell_size_min": [0.01, 0.02, 0.005],
        "cell_size_max": [0.01, 0.02, 0.005],
    }
    rows = {r["name"]: r["value"] for r in statistics_rows(stats, 3)}
    assert rows["cells"] == "24"
    assert rows["volume (mm^3)"] == "24000"
    assert rows["geometry volume (mm^3)"] == "24000"
    assert rows["volume error percent"] == "0.5"
    assert rows["cell size min (mm)"] == "10 x 20 x 5"
    flat = {r["name"] for r in statistics_rows({"volume": 0.03, "geometry_volume": 0.03}, 2)}
    assert flat == {"area (mm^2)", "geometry area (mm^2)"}


def test_project_saved_with_metre_set_rules_opens_in_millimetres() -> None:
    legacy = {
        "length_units": "mm",
        "sets": [
            {"name": "a", "kind": "face", "select": {"box": [[0, 0, 0], [0.01, 0.02, 0.005]]}}
        ],
    }
    settings = project._check_settings(legacy)
    assert settings["sets"][0]["select"]["box"] == [[0, 0, 0], [10.0, 20.0, 5.0]]
    again = project._check_settings({**legacy, "set_units": "mm"})
    assert again["sets"][0]["select"]["box"] == [[0, 0, 0], [0.01, 0.02, 0.005]]


def test_mathml_typesets_formula() -> None:
    from xml.etree import ElementTree

    from voxelmesh_web.mathml import to_mathml

    markup = to_mathml("x**2/200**2 + y**2/100**2 - 1")
    root = ElementTree.fromstring(markup)
    assert root.tag == "math"
    assert markup.count("<mfrac>") == 2
    assert markup.count("<msup>") == 4
    sqrt = to_mathml("sqrt((x - 5)**2 + abs(y)) - 2*pi")
    ElementTree.fromstring(sqrt)
    assert "<msqrt>" in sqrt
    assert "\u03c0" in sqrt
    assert "(" in to_mathml("-(x + 1)")


@pytest.mark.parametrize("text", ["", "x +", "__import__('os')", "x if y else 1", "f(x)[0]"])
def test_mathml_rejects_non_formulas(text: str) -> None:
    from voxelmesh_web.mathml import to_mathml

    assert to_mathml(text) == ""


def test_projection_toggle_keeps_the_framing() -> None:
    scene = Scene()
    camera = {
        "position": [0.0, 0.0, 10.0],
        "focalPoint": [0.0, 0.0, 0.0],
        "viewUp": [0.0, 1.0, 0.0],
        "parallelProjection": False,
        "parallelScale": 1.0,
        "viewAngle": 30.0,
    }
    assert scene.toggle_projection(camera) is True
    expected = 10.0 * np.tan(np.radians(15.0))
    assert scene.camera.parallel_scale == pytest.approx(expected, rel=1e-9)
    back = {**camera, "parallelProjection": True, "parallelScale": expected}
    assert scene.toggle_projection(back) is False
    assert scene.camera.position == pytest.approx((0.0, 0.0, 10.0), abs=1e-9)


def test_model_scale_reaches_the_job_and_the_loaded_model(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.state.update(scale_x="2", scale_y="1", scale_z="0.5")
    job = job_from_state(session.state)
    assert job.input.scale == [2.0, 1.0, 0.5]
    assert state_from_job(job)["scale_z"] == "0.5"
    session.load()
    assert session.state["model_extent"] == "80 x 30 x 10 mm"


@pytest.mark.parametrize("bad", ["", "abc", "0", "-1"])
def test_model_scale_rejects_bad_text(tmp_path: Path, bad: str) -> None:
    session = _session(tmp_path)
    session.state["scale_y"] = bad
    with pytest.raises(ValueError, match="scale Y"):
        job_from_state(session.state)


def test_geometry_display_modes_of_a_2d_model_file(tmp_path: Path) -> None:
    pytest.importorskip("gmsh")
    import gmsh

    path = tmp_path / "ellipse.step"
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.model.add("e")
        gmsh.model.occ.addDisk(0, 0, 0, 50, 30)
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    session = Controller({}, Scene())
    session.state.update(source="file", file_path=str(path), dimension=2)
    session.load()
    assert isinstance(session.geometry, PolyRegion)
    assert session.scene is not None
    for mode, cells in (
        ("points", 100),
        ("wire", 100),
        ("surface", 100),
        ("edges", 100),
        ("feature", 10),
    ):
        session.state["geom_mode"] = mode
        session.redraw()
        actors: Any = session.scene.plotter.renderer.actors
        shown = [k for k, v in actors.items() if k.startswith("geom_") and v.visibility]
        assert shown == [f"geom_{mode}"]
        assert actors[shown[0]].mapper.dataset.n_cells >= cells


def test_view_frames_turn_smoothly_to_the_standard_view(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.scene = Scene()
    session.load()
    session.view("iso")
    start = session.scene.camera_state()
    poses = session.view_frames("top", steps=10)
    assert len(poses) == 10
    end = session.scene.camera_state()
    np.testing.assert_allclose(poses[-1].position, end.position)
    np.testing.assert_allclose(
        end.position - end.focal, [0, 0, np.linalg.norm(end.position - end.focal)], atol=1e-9
    )
    # A steady turn: the eye stays on one sphere only if the distance is constant, so check the
    # angle to the start grows monotonically instead.
    first = start.position - start.focal
    angles = [
        np.arccos(
            np.clip(
                (p.position - p.focal)
                @ first
                / np.linalg.norm(p.position - p.focal)
                / np.linalg.norm(first),
                -1,
                1,
            )
        )
        for p in poses
    ]
    assert np.all(np.diff(angles) >= -1e-12)
    for p in poses:
        assert abs(np.linalg.norm(p.up) - 1) < 1e-9
        assert abs(p.up @ (p.position - p.focal)) < 1e-9 * np.linalg.norm(p.position - p.focal)


def test_view_frames_half_turn_and_no_change(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.scene = Scene()
    session.load()
    session.view("front")
    assert len(session.view_frames("back", steps=6)) == 6
    session.view("back")
    assert len(session.view_frames("back", steps=6)) == 1


def test_fit_frames_keep_the_direction_and_zoom_out(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.scene = Scene()
    session.load()
    session.view("right")
    start = session.scene.camera_state()
    # Move the camera closer, as zooming does.
    session.scene.apply_camera(
        start._replace(position=start.focal + 0.2 * (start.position - start.focal))
    )
    zoomed = session.scene.camera_state()
    poses = session.fit_frames(steps=8)
    assert len(poses) == 8
    end = session.scene.camera_state()
    dir0 = (zoomed.position - zoomed.focal) / np.linalg.norm(zoomed.position - zoomed.focal)
    dir1 = (end.position - end.focal) / np.linalg.norm(end.position - end.focal)
    np.testing.assert_allclose(dir0, dir1, atol=1e-9)
    assert np.linalg.norm(end.position - end.focal) > np.linalg.norm(zoomed.position - zoomed.focal)
    assert len(session.fit_frames(steps=8)) == 1  # already fitted


def test_overlay_draws_only_the_cad_edges_over_the_mesh(tmp_path: Path) -> None:
    session = _session(tmp_path)
    session.scene = Scene()
    session.apply()
    session.state["show_overlay"] = True
    session.redraw()
    actors: Any = session.scene.plotter.renderer.actors
    outline = actors["outline"].mapper.dataset
    # A box has 12 CAD edges, each one line; not the 12 triangles per face of the tessellation.
    assert outline.n_cells == 12
    session.state["show_overlay"] = False
    session.redraw()
    assert not actors["outline"].visibility


def test_overlay_of_a_smooth_body_falls_back_to_a_faint_wireframe(tmp_path: Path) -> None:
    path = tmp_path / "ball.stl"
    write_stl(shapes.sphere(0.02), path)
    session = Controller({}, Scene())
    session.state.update(file_path=str(path), n="", h="5")
    session.load()
    session.apply()
    session.state["show_overlay"] = True
    session.redraw()
    assert session.scene is not None
    actors: Any = session.scene.plotter.renderer.actors
    assert actors["outline_net"].visibility
    assert actors["outline_net"].mapper.dataset.n_cells > 100
    assert "outline" not in actors or not actors["outline"].visibility


def _box_session(tmp_path: Path) -> Controller:
    path = tmp_path / "box.stl"
    write_stl(shapes.box((0, 0, 0), (0.04, 0.03, 0.02)), path)  # sits on the origin, in mm
    session = Controller({}, Scene())
    session.state.update(file_path=str(path), n="", h="10")
    session.load()
    return session


def test_plane_cut_starts_in_the_middle_of_the_model(tmp_path: Path) -> None:
    session = _box_session(tmp_path)
    session.state.update(slice_enabled=True, dimension=2)
    session.centre_slice()  # what enabling the cut does
    session.load()
    assert isinstance(session.geometry, PolyRegion)
    assert session.state["slice_point"] == "0, 0, 10"
    assert session.state["slice_pos"] == 50
    assert session.state["slice_axis"] == "z"
    # The section of a 40 x 30 box across z is its 40 x 30 rectangle.
    low, high = session.geometry.vertices.min(axis=0), session.geometry.vertices.max(axis=0)
    np.testing.assert_allclose(high - low, [0.04, 0.03, 0], atol=1e-9)


def test_plane_cut_axis_and_slider_move_the_plane(tmp_path: Path) -> None:
    session = _box_session(tmp_path)
    session.state.update(slice_enabled=True, dimension=2)
    session.centre_slice()
    session.state["slice_axis"] = "x"
    session.set_slice_axis()
    assert session.state["slice_normal"] == "1, 0, 0"
    assert session.state["slice_point"] == "20, 0, 0"  # the middle of 0 to 40 mm
    assert session.state["ref_plane"] == "yz"  # the reference must be perpendicular to the plane
    session.state["slice_pos"] = 25
    session.set_slice_position()
    assert session.state["slice_point"] == "10, 0, 0"
    session.load()
    assert isinstance(session.geometry, PolyRegion)
    assert session.state["slice_pos"] == 25.0


def test_plane_cut_outside_the_model_says_where_the_model_is(tmp_path: Path) -> None:
    session = _box_session(tmp_path)
    session.state.update(slice_enabled=True, dimension=2, slice_point="0, 0, 0")  # on the bottom
    with pytest.raises(ValueError, match=r"spans 0 to 20 mm and the plane is at 0 mm"):
        session.load()
    assert session.state["slice_pos"] == 0.0
    assert "20 mm" in session.state["slice_info"]
    # The slider showing the plane that is already set must not move it.
    session.set_slice_position()
    assert session.state["slice_point"] == "0, 0, 0"


def test_plane_cut_previews_the_plane_against_the_body(tmp_path: Path) -> None:
    session = _box_session(tmp_path)
    session.state.update(slice_enabled=True, dimension=2)
    session.centre_slice()
    session.load()
    assert session.scene is not None
    actors: Any = session.scene.plotter.renderer.actors
    # The section is what is shown as the model, not the body's triangles.
    assert actors["geom"].visibility
    assert actors["geom"].mapper.dataset.n_cells > 0
    assert not any(k.startswith("geom_") and v.visibility for k, v in actors.items())
    assert actors["slice_body"].visibility
    plane = actors["slice_plane"].mapper.dataset
    # A 40 x 30 x 20 mm box cut at z = 10 mm: the plane lies at that height, beyond the box.
    np.testing.assert_allclose(plane.points[:, 2], 0.01, atol=1e-12)
    assert np.ptp(plane.points[:, 0]) >= 0.04 or np.ptp(plane.points[:, 1]) >= 0.04
    # Moving the slider moves the plane at once.
    session.state["slice_pos"] = 75
    session.set_slice_position()
    actors = session.scene.plotter.renderer.actors
    np.testing.assert_allclose(actors["slice_plane"].mapper.dataset.points[:, 2], 0.015, atol=1e-12)
    # The camera is a 3D one (not face on) and the standard views are available.
    assert not session.scene.parallel
    session.view("top")
    np.testing.assert_allclose(session.scene.camera.direction, [0, 0, -1], atol=1e-9)
    session.view("front")
    np.testing.assert_allclose(session.scene.camera.direction, [0, 1, 0], atol=1e-9)
    # The toggle hides the plane and the ghost, and leaves the section and the 3D camera.
    session.state["slice_preview"] = False
    session.redraw()
    actors = session.scene.plotter.renderer.actors
    assert not actors["slice_plane"].visibility
    assert not actors["slice_body"].visibility
    assert actors["geom"].visibility
    assert not session.scene.parallel
    session.state["slice_preview"] = True
    session.redraw()
    assert session.scene.plotter.renderer.actors["slice_plane"].visibility
    # Once a mesh exists the preview goes away.
    session.state.update(h="10")
    session.apply()
    session.redraw()
    actors = session.scene.plotter.renderer.actors
    assert not actors["slice_plane"].visibility


def _step_faces(path: Path, rectangles: list[tuple[float, float, float, float]]) -> None:
    gmsh = pytest.importorskip("gmsh")
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")  # write millimetres
        gmsh.model.add("faces")
        for x, y, w, h in rectangles:
            gmsh.model.occ.addRectangle(x, y, 0, w, h)
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()


def test_face_choice_is_offered_for_every_cad_file(tmp_path: Path) -> None:
    two, one = tmp_path / "two.step", tmp_path / "one.step"
    _step_faces(two, [(0, 0, 10, 10), (50, 0, 20, 20)])
    _step_faces(one, [(0, 0, 10, 10)])
    session = Controller({}, Scene())
    session.state.update(source="file", file_path=str(two), dimension=2, model_dim=2)
    session.load()
    assert [f["value"] for f in session.state["cad_faces"]] == ["1", "2", "all"]
    assert session.state["cad_face"] == "1"  # the first face is chosen, not an error
    low, high = session.geometry.vertices.min(axis=0), session.geometry.vertices.max(axis=0)
    np.testing.assert_allclose([low[0], high[0]], [0, 0.01], atol=1e-9)
    session.state["cad_face"] = "2"
    session.load()
    low, high = session.geometry.vertices.min(axis=0), session.geometry.vertices.max(axis=0)
    np.testing.assert_allclose([low[0], high[0]], [0.05, 0.07], atol=1e-9)
    session.state.update(file_path=str(one), cad_face="2")
    session.load()
    # A single face is listed too, so the field is always there for a CAD file.
    assert [f["value"] for f in session.state["cad_faces"]] == ["1"]
    assert session.state["cad_face"] == "1"
    session.state["file_path"] = "model.stl"
    session._update_cad_faces()
    assert session.state["cad_faces"] == []


def test_rotated_ellipse_keeps_its_area() -> None:
    state = default_state()
    state.update(source="implicit", dimension=2, formula_shape="ellipse", fp_rot="30")
    geometry = api.load_geometry(job_from_state(state))
    assert isinstance(geometry, api.PolyRegion)
    assert geometry.area() == pytest.approx(np.pi * 0.2 * 0.1, rel=2e-3)
    np.testing.assert_allclose(
        np.ptp(geometry.vertices, axis=0)[:2], [0.36055, 0.26458], rtol=2e-3
    )  # extent of an ellipse a=200, b=100 turned by 30 degrees


def test_formula_job_is_built_from_a_trame_state() -> None:
    # trame's State has no ``in``: the job must be built with plain item access only.
    server, _ = create_server("voxelmesh-test")
    server.state.update({"source": "implicit", "dimension": 2, "ref_spin": "45"})
    job = job_from_state(server.state)
    assert job.input.implicit is not None
    np.testing.assert_allclose(job.frame.direction, [np.sqrt(0.5), np.sqrt(0.5), 0.0], atol=1e-12)


_S30, _C30 = np.sin(np.radians(30)), np.cos(np.radians(30))


@pytest.mark.parametrize(
    ("plane", "about", "tilt", "spin", "normal", "direction"),
    [
        ("xy", "x", "0", "0", (0, 0, 1), (1, 0, 0)),
        ("xy", "x", "0", "90", (0, 0, 1), (0, 1, 0)),
        ("xy", "x", "0", "-45", (0, 0, 1), (np.sqrt(0.5), -np.sqrt(0.5), 0)),
        ("yz", "y", "0", "0", (1, 0, 0), (0, 1, 0)),
        ("yz", "y", "0", "90", (1, 0, 0), (0, 0, 1)),
        ("zx", "z", "0", "0", (0, 1, 0), (0, 0, 1)),
        ("zx", "z", "0", "90", (0, 1, 0), (1, 0, 0)),
        # Tilting the xy plane about x lifts its +y side; about y it lifts its +x side.
        ("xy", "x", "30", "0", (0, -_S30, _C30), (1, 0, 0)),
        ("xy", "y", "30", "0", (_S30, 0, _C30), (_C30, 0, -_S30)),
        ("xy", "x", "30", "90", (0, -_S30, _C30), (0, _C30, _S30)),
        ("yz", "z", "90", "0", (0, 1, 0), (-1, 0, 0)),
    ],
)
def test_reference_tilts_out_of_its_plane_then_spins(
    plane: str,
    about: str,
    tilt: str,
    spin: str,
    normal: tuple[float, ...],
    direction: tuple[float, ...],
) -> None:
    state = {
        "ref_plane": plane,
        "ref_tilt_axis": about,
        "ref_line": plane[0],
        "ref_tilt": tilt,
        "ref_spin": spin,
    }
    n, d = reference_frame(state)
    np.testing.assert_allclose(n, normal, atol=1e-12)
    np.testing.assert_allclose(d, direction, atol=1e-12)
    assert n @ np.array(d) == pytest.approx(0.0, abs=1e-12)


def test_reference_of_a_2d_job_ignores_the_tilt() -> None:
    state = default_state()
    state.update(source="implicit", dimension=2, ref_tilt="40", ref_spin="25")
    job = job_from_state(state)
    np.testing.assert_allclose(job.frame.normal, [0, 0, 1], atol=1e-12)


def test_reference_tilt_axis_must_lie_in_the_plane() -> None:
    state = {
        "ref_plane": "xy",
        "ref_tilt_axis": "z",
        "ref_line": "x",
        "ref_tilt": "10",
        "ref_spin": "0",
    }
    with pytest.raises(ValueError, match="axis in the xy plane"):
        reference_frame(state)


@pytest.mark.parametrize(
    ("plane", "about", "tilt", "spin"),
    [
        ("xy", "x", "30", "20"),
        ("xy", "y", "-25", "0"),
        ("yz", "z", "-40", "10"),
        ("zx", "x", "10", "170"),
        ("zx", "z", "0", "-60"),
    ],
)
def test_reference_survives_a_project_round_trip(
    plane: str, about: str, tilt: str, spin: str
) -> None:
    state = {
        "ref_plane": plane,
        "ref_tilt_axis": about,
        "ref_line": plane[0],
        "ref_tilt": tilt,
        "ref_spin": spin,
    }
    normal, direction = reference_frame(state)
    back = _reference_of({"normal": normal, "direction": direction})
    again = reference_frame(back)
    np.testing.assert_allclose(again[0], normal, atol=1e-9)
    np.testing.assert_allclose(again[1], direction, atol=1e-9)


@pytest.mark.parametrize("shape", ["ellipse", "rectangle", "rounded", "slot"])
def test_reference_angle_does_not_turn_a_preset_shape(shape: str) -> None:
    state = default_state()
    state.update(source="implicit", dimension=2, formula_shape=shape, fp_rot="20")
    before = api.load_geometry(job_from_state(state))
    state.update(ref_spin="45")
    after = api.load_geometry(job_from_state(state))
    assert isinstance(before, api.PolyRegion)
    assert isinstance(after, api.PolyRegion)
    assert after.area() == pytest.approx(before.area(), rel=2e-3)
    np.testing.assert_allclose(
        np.ptp(after.vertices, axis=0), np.ptp(before.vertices, axis=0), atol=1e-3
    )
    np.testing.assert_allclose(after.vertices.mean(axis=0), before.vertices.mean(axis=0), atol=1e-4)


def test_reference_angle_turns_the_grid_not_the_ellipse() -> None:
    session = Controller({})
    session.state.update(source="implicit", dimension=2, formula_shape="ellipse", h="10")
    session.scene = Scene()
    session.load()
    first = session.geometry
    session.state["ref_spin"] = "30"
    session.load()
    assert isinstance(first, api.PolyRegion)
    assert isinstance(session.geometry, api.PolyRegion)
    np.testing.assert_allclose(
        np.ptp(session.geometry.vertices, axis=0), np.ptp(first.vertices, axis=0), atol=1e-3
    )
    session.apply()
    assert session.result is not None
    e1 = session.result.mesh.frame.axes[0]
    np.testing.assert_allclose(e1, [np.cos(np.radians(30)), np.sin(np.radians(30)), 0], atol=1e-12)


def test_reference_line_is_drawn_along_e1() -> None:
    session = Controller({})
    session.state.update(source="implicit", dimension=2, h="10", ref_spin="30", node="frame")
    session.scene = Scene()
    session.load()
    points = session.scene.plotter.renderer.actors["reference2"].mapper.dataset.points
    along = points[1] - points[0]
    np.testing.assert_allclose(
        along / np.linalg.norm(along),
        [np.cos(np.radians(30)), np.sin(np.radians(30)), 0],
        atol=1e-6,
    )
    session.state["ref_spin"] = "0"
    session.load()
    points = session.scene.plotter.renderer.actors["reference2"].mapper.dataset.points
    np.testing.assert_allclose(points[:, 1], points[0, 1])  # a line along x, at the start of y


def test_tilted_reference_plane_cuts_through_the_model(tmp_path: Path) -> None:
    session = _box_session(tmp_path)  # a 40 x 30 x 20 mm box
    session.state.update(ref_plane="xy", ref_tilt_axis="y", ref_tilt="30", node="frame")
    session.load()
    session.apply()
    assert session.result is not None
    normal = session.result.mesh.frame.axes[2]
    np.testing.assert_allclose(normal, [_S30, 0, _C30], atol=1e-12)  # the grid follows the plane
    actors = session.scene.plotter.renderer.actors
    corners = actors["reference3"].mapper.dataset.points
    assert (corners - corners.mean(axis=0)) @ normal == pytest.approx(0.0, abs=1e-9)  # a plane
    centre = np.array([0.02, 0.015, 0.01])
    assert (corners.mean(axis=0) - centre) @ normal == pytest.approx(0.0, abs=2e-3)  # through it


@pytest.mark.parametrize(
    ("plane", "line", "tilt", "spin", "direction"),
    [
        ("xy", "y", "0", "0", (0, 1, 0)),
        ("xy", "y", "0", "30", (-_S30, _C30, 0)),  # counter-clockwise from the y axis
        ("xy", "x", "0", "30", (_C30, _S30, 0)),
        ("xy", "y", "30", "0", (0, _C30, _S30)),  # the y axis tilted with the plane about x
        ("zx", "x", "0", "0", (1, 0, 0)),
    ],
)
def test_meshing_direction_starts_along_a_plane_axis(
    plane: str, line: str, tilt: str, spin: str, direction: tuple[float, ...]
) -> None:
    state = {
        "ref_plane": plane,
        "ref_tilt_axis": "x",
        "ref_line": line,
        "ref_tilt": tilt,
        "ref_spin": spin,
    }
    np.testing.assert_allclose(reference_frame(state)[1], direction, atol=1e-12)


def test_meshing_direction_must_start_in_the_plane() -> None:
    state = {
        "ref_plane": "xy",
        "ref_tilt_axis": "x",
        "ref_line": "z",
        "ref_tilt": "0",
        "ref_spin": "0",
    }
    with pytest.raises(ValueError, match="axis in the xy plane"):
        reference_frame(state)


def test_the_2d_reference_line_is_dotted() -> None:
    session = Controller({})
    session.state.update(
        source="implicit", dimension=2, h="10", ref_line="y", ref_spin="10", node="frame"
    )
    session.scene = Scene()
    session.load()
    points = session.scene.plotter.renderer.actors["reference2"].mapper.dataset.points
    assert len(points) > 20  # many short pieces with gaps, not one segment
    along = points[-1] - points[0]
    np.testing.assert_allclose(
        along / np.linalg.norm(along),
        [-np.sin(np.radians(10)), np.cos(np.radians(10)), 0],
        atol=1e-6,
    )


def test_reference_axes_show_from_the_reference_step_on(tmp_path: Path) -> None:
    session = _box_session(tmp_path)
    session.state.update(ref_plane="xy", ref_tilt_axis="y", ref_tilt="30", ref_line="x")

    def drawn(name: str) -> bool:
        actors = session.scene.plotter.renderer.actors
        return name in actors and bool(actors[name].visibility)

    session.state["node"] = "geometry"
    session.redraw()
    assert not drawn("reference_tilt")
    assert not drawn("reference_start")
    session.state["node"] = "frame"
    session.redraw()
    actors = session.scene.plotter.renderer.actors
    tilt = actors["reference_tilt"].mapper.dataset.points
    start = actors["reference_start"].mapper.dataset.points
    along = lambda p: (p[1] - p[0]) / np.linalg.norm(p[1] - p[0])  # noqa: E731
    np.testing.assert_allclose(along(tilt), [0, 1, 0], atol=1e-9)  # the global y axis
    np.testing.assert_allclose(along(start), [_C30, 0, -_S30], atol=1e-9)  # x tilted about y
    np.testing.assert_allclose(tilt.mean(axis=0), start.mean(axis=0), atol=1e-9)  # one centre
    session.state["node"] = "grid"
    session.redraw()
    assert not drawn("reference_tilt")  # drawn in the Reference plane step only
    assert not drawn("reference3")
    session.state.update(node="frame", show_reference=False)
    session.redraw()
    assert not drawn("reference_tilt")  # unless it is switched off
    assert not drawn("reference3")
    assert not drawn("reference_e1")
    session.state["show_reference"] = True
    session.redraw()
    assert drawn("reference3")
    assert drawn("reference_e1")


def test_2d_reference_shows_only_the_start_axis() -> None:
    session = Controller({})
    session.state.update(source="implicit", dimension=2, h="10", ref_line="y", node="frame")
    session.scene = Scene()
    session.load()
    actors = session.scene.plotter.renderer.actors
    assert "reference_tilt" not in actors  # nothing to tilt in 2D
    start = actors["reference_start"].mapper.dataset.points
    np.testing.assert_allclose(start[1] - start[0], [0, np.ptp(start[:, 1]), 0], atol=1e-9)


def test_coordinate_guides_stay_put_while_the_reference_moves(tmp_path: Path) -> None:
    session = _box_session(tmp_path)
    session.state.update(show_bbox=True, show_grid=True, node="frame")
    session.redraw()
    actors = session.scene.plotter.renderer.actors
    box = np.array(actors["bbox"].mapper.dataset.points)
    axes = list(session.state["frame_axes"])
    ticks = [t["p"] for t in session.state["grid_ticks"]]
    np.testing.assert_allclose(axes, np.eye(3).ravel(), atol=1e-12)
    planes: list[Any] = []
    for change in (
        {"ref_tilt_axis": "y", "ref_tilt": "30", "ref_line": "y", "ref_spin": "20"},
        {"ref_plane": "yz", "ref_tilt_axis": "z", "ref_line": "z", "ref_tilt": "15"},
        {"ref_plane": "zx", "ref_tilt_axis": "x", "ref_line": "x", "ref_tilt": "0"},
    ):
        session.state.update(change)
        session.redraw()
        actors = session.scene.plotter.renderer.actors
        np.testing.assert_allclose(actors["bbox"].mapper.dataset.points, box, atol=1e-12)
        np.testing.assert_allclose(session.state["frame_axes"], axes, atol=1e-12)
        ticks_now = [t["p"] for t in session.state["grid_ticks"]]
        np.testing.assert_allclose(ticks_now, ticks, atol=1e-12)
        planes.append(np.array(actors["reference3"].mapper.dataset.points))
    # ... while the reference plane itself moved each time
    assert not np.allclose(planes[0], planes[1])
    assert not np.allclose(planes[1], planes[2])


def test_start_axis_items_are_numbered() -> None:
    from voxelmesh_web.state import REFERENCE_LINE_ITEMS

    assert [i["title"] for i in REFERENCE_LINE_ITEMS["xy"]] == ["1 (x axis)", "2 (y axis)"]
    assert [i["value"] for i in REFERENCE_LINE_ITEMS["zx"]] == ["z", "x"]


def test_meshing_direction_moves_only_its_line_not_the_plane(tmp_path: Path) -> None:
    session = _box_session(tmp_path)
    session.state.update(ref_plane="xy", ref_tilt_axis="y", ref_tilt="30", node="frame")

    def drawn() -> tuple[Any, Any]:
        actors = session.scene.plotter.renderer.actors
        plane = np.array(actors["reference3"].mapper.dataset.points)
        line = np.array(actors["reference_e1"].mapper.dataset.points)
        return plane, line

    session.state.update(ref_line="x", ref_spin="0")
    session.redraw()
    plane, line = drawn()
    for change in ({"ref_spin": "35"}, {"ref_line": "y"}, {"ref_line": "x", "ref_spin": "-70"}):
        session.state.update(change)
        session.redraw()
        again, moved = drawn()
        np.testing.assert_allclose(again, plane, atol=1e-12)  # the plane is untouched
        assert not np.allclose(moved, line)  # the dotted line is what turned
    # The plane is centred on the model and still cuts through it.
    np.testing.assert_allclose(plane.mean(axis=0), [0.02, 0.015, 0.01], atol=1e-9)


def test_default_button_resets_the_reference(tmp_path: Path) -> None:
    session = _box_session(tmp_path)
    defaults = default_state()
    session.state.update(
        ref_plane="zx",
        ref_tilt_axis="x",
        ref_tilt="25",
        ref_line="x",
        ref_spin="40",
        show_reference=False,
    )
    session.reset_reference()
    for key in ("ref_plane", "ref_tilt_axis", "ref_tilt", "ref_line", "ref_spin"):
        assert session.state[key] == defaults[key]
    assert session.state["show_reference"] is True
    assert job_from_state(session.state).frame.normal == [0.0, 0.0, 1.0]


def test_the_reference_is_not_drawn_in_the_geometry_step(tmp_path: Path) -> None:
    session = _box_session(tmp_path)
    assert session.state["node"] == "geometry"
    session.redraw()
    actors = session.scene.plotter.renderer.actors
    for name in ("reference3", "reference_e1", "reference_tilt", "reference_start"):
        assert name not in actors or not actors[name].visibility


def test_reference_colours_in_the_key_match_the_drawing(tmp_path: Path) -> None:
    from voxelmesh_web.render import REFERENCE_COLORS

    assert len(set(REFERENCE_COLORS.values())) == 4  # each item has a colour of its own
    session = _box_session(tmp_path)
    session.state.update(ref_tilt="30", ref_tilt_axis="y", node="frame")
    session.redraw()
    actors = session.scene.plotter.renderer.actors
    for actor, key in (
        ("reference3", "plane"),
        ("reference_tilt", "tilt"),
        ("reference_start", "start"),
        ("reference_e1", "direction"),
    ):
        assert actors[actor].prop.color.hex_rgb.lower() == REFERENCE_COLORS[key].lower(), actor


def test_drawer_width_is_a_state_value_the_view_can_change() -> None:
    from voxelmesh_web.controller import DRAWER_WIDTH, view_state

    server, _ = create_server("voxelmesh-test")
    assert view_state()["drawer_width"] == DRAWER_WIDTH
    assert server.state.drawer_width == DRAWER_WIDTH
    server.state.drawer_width = 420  # what dragging the edge does
    assert server.state.drawer_width == 420

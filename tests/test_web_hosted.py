r"""Module: test_web_hosted

Description: The hosted app opens only the visitor's own files.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyvista")
pytest.importorskip("trame")

from voxelmesh.geometry import shapes
from voxelmesh.io.stl import write_stl
from voxelmesh_web.controller import Controller
from voxelmesh_web.workspace import Workspace


def _box(path: Path) -> Path:
    write_stl(shapes.box((0, 0, 0), (0.04, 0.03, 0.02)), path, "mm")
    return path


@pytest.fixture
def session(tmp_path: Path) -> Any:
    for name in ("uploads", "projects"):
        (tmp_path / name).mkdir()
    workspace = Workspace(tmp_path / "uploads", tmp_path / "projects", hosted=True)
    out = Controller({}, workspace=workspace)
    out.upload("box.stl", _box(tmp_path / "local.stl").read_bytes())
    out.state["h"] = "10"
    out.apply()
    return out


def test_an_uploaded_model_meshes_and_downloads(session: Any) -> None:
    assert session.state["hosted"] is True
    assert session.result.mesh.n_cells == 24
    session.download_writer()(session.upload_dir / "out.h5")
    assert (session.upload_dir / "out.h5").stat().st_size > 0
    assert session.save_project("mine")
    session.new_project()
    session.load_saved("mine")
    assert session.geometry is not None


@pytest.mark.parametrize("escape", ["outside", "dots"])
def test_a_typed_model_path_is_refused(session: Any, tmp_path: Path, escape: str) -> None:
    other = _box(tmp_path / "other.stl")
    if escape == "dots":
        other = tmp_path / "uploads" / ".." / "other.stl"
    session.state["file_path"] = str(other)
    with pytest.raises(ValueError, match="not a file of your workspace"):
        session.load()
    with pytest.raises(ValueError, match="not a file of your workspace"):
        session.save_project("stolen")
    session.state["model_dim"] = 2
    with pytest.raises(ValueError, match="not a file of your workspace"):
        session._update_cad_faces()
    assert not (tmp_path / "projects" / "stolen").exists()


def test_typed_paths_are_refused(session: Any, tmp_path: Path) -> None:
    session.state["save_path"] = str(tmp_path / "written.cgns")
    with pytest.raises(ValueError, match="not available"):
        session.save()
    with pytest.raises(ValueError, match="not available"):
        session.open_project(tmp_path / "local.stl")
    assert not (tmp_path / "written.cgns").exists()


def test_settings_upload_keeps_the_open_model(session: Any, tmp_path: Path) -> None:
    text = session.project_text()
    session.state["h"] = "5"
    session.upload_settings(text.replace("box.stl", "../../elsewhere.stl").encode())
    assert float(session.state["h"]) == 10
    assert Path(session.state["file_path"]).name == "box.stl"
    with pytest.raises(ValueError, match="too large"):
        session.upload_settings(b"#" * (2 << 20))
    session.new_project()
    with pytest.raises(ValueError, match="open the model first"):
        session.upload_settings(text.encode())


def test_a_mesh_from_old_settings_is_not_current(session: Any) -> None:
    job, geometry = session.prepare(), session.geometry
    assert session.is_current(job, geometry)
    session.state["layout"] = "both"  # how it is written does not change the mesh
    assert session.is_current(job, geometry)
    session.state["h"] = "5"
    assert not session.is_current(job, geometry)
    session.state["h"] = "10"
    session.load()
    assert not session.is_current(job, geometry)


def test_local_use_is_unrestricted(tmp_path: Path) -> None:
    session = Controller({}, workspace=Workspace(tmp_path, tmp_path, hosted=False))
    session.state["file_path"] = str(_box(tmp_path / "any.stl"))
    session.state["h"] = "10"
    session.load()
    session.apply()
    assert session.result is not None


def test_hosted_follows_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOXELMESH_HOSTED", "1")
    assert Workspace.create().hosted
    monkeypatch.setenv("VOXELMESH_HOSTED", "0")
    assert not Workspace.create().hosted

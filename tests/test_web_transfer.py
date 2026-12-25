r"""Module: test_web_transfer

Description: Models arrive and meshes leave over HTTP, with the session's token.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("pyvista")
pytest.importorskip("trame")

from aiohttp import FormData, web
from aiohttp.test_utils import TestClient, TestServer

from voxelmesh import api, limits
from voxelmesh.geometry import shapes
from voxelmesh.io.stl import write_stl
from voxelmesh_web.controller import Controller
from voxelmesh_web.transfer import Transfer, safe_name
from voxelmesh_web.workspace import Workspace


class _State(dict[str, Any]):
    """A mapping that can be used as trame's state."""

    def __enter__(self) -> None:
        nullcontext().__enter__()

    def __exit__(self, *_: object) -> None:
        return None


def _run(tmp_path: Path, scenario: Callable[[Any, Transfer], Awaitable[None]]) -> None:
    for name in ("uploads", "projects"):
        (tmp_path / name).mkdir()
    state = _State()
    session = Controller(
        state, workspace=Workspace(tmp_path / "uploads", tmp_path / "projects", hosted=True)
    )
    transfer = Transfer(session, state)

    async def main() -> None:
        app = web.Application()
        app.add_routes(transfer.routes())
        async with TestClient(TestServer(app)) as client:
            await scenario(client, transfer)

    asyncio.run(main())


def _model(tmp_path: Path) -> bytes:
    path = tmp_path / "source.stl"
    write_stl(shapes.box((0, 0, 0), (0.04, 0.03, 0.02)), path, "mm")
    return path.read_bytes()


def _form(name: str, content: bytes) -> FormData:
    form = FormData()
    form.add_field("file", content, filename=name)
    return form


def test_upload_mesh_download(tmp_path: Path) -> None:
    async def scenario(client: Any, transfer: Transfer) -> None:
        query = {"token": transfer.token}
        answer = await client.post(
            "/files/model", params=query, data=_form("../../box.stl", _model(tmp_path))
        )
        assert answer.status == 200
        assert (await answer.json())["name"] == "box.stl"
        session = transfer.session
        assert Path(session.state["file_path"]) == session.upload_dir / "box.stl"
        assert session.geometry is not None
        assert (await client.get("/files/mesh.h5", params=query)).status == 400  # no mesh yet
        session.state["h"] = "10"
        session.apply()
        for name in ("mesh.h5", "mesh.cgns"):
            got = await client.get(f"/files/{name}", params=query)
            assert got.status == 200
            assert name in got.headers["Content-Disposition"]
            (tmp_path / name).write_bytes(await got.read())
        assert int(api.read_fields(tmp_path / "mesh.h5")["cell/mask"].sum()) == 24
        assert api.read_cgns(tmp_path / "mesh.cgns").zones
        assert "distance/cell" not in api.read_fields(tmp_path / "mesh.h5")
        # Chosen after meshing, the distances are still written.
        session.state["distances"] = True
        got = await client.get("/files/mesh.npz", params=query)
        assert got.status == 200
        (tmp_path / "mesh.npz").write_bytes(await got.read())
        assert "distance/cell" in api.read_fields(tmp_path / "mesh.npz")
        # Nothing is left behind; the server tidies up just after the last byte is sent.
        for _ in range(100):
            left = [p.name for p in session.upload_dir.iterdir()]
            if left == ["box.stl"]:
                break
            await asyncio.sleep(0.05)
        assert left == ["box.stl"]

    _run(tmp_path, scenario)


def test_a_file_that_is_no_model_is_said_to_be(tmp_path: Path) -> None:
    async def scenario(client: Any, transfer: Transfer) -> None:
        answer = await client.post(
            "/files/model", params={"token": transfer.token}, data=_form("bad.stl", b"no model")
        )
        assert answer.status == 200  # it arrived
        assert transfer.session.state["error"]
        assert transfer.session.state["message"] == "Could not load bad.stl"

    _run(tmp_path, scenario)


def test_a_failed_upload_keeps_the_open_model(tmp_path: Path) -> None:
    async def scenario(client: Any, transfer: Transfer) -> None:
        query = {"token": transfer.token}
        session = transfer.session
        await client.post("/files/model", params=query, data=_form("bad.stl", b"no model"))
        assert session.state["file_path"] == ""  # nothing was open, and nothing is
        await client.post("/files/model", params=query, data=_form("box.stl", _model(tmp_path)))
        session.state["h"] = "10"
        session.apply()
        keys = ("file_path", "source", "model_dim", "dimension", "model_info", "model_name")
        kept, result = {k: session.state[k] for k in keys}, session.result
        await client.post("/files/model", params=query, data=_form("bad.stl", b"no model"))
        assert session.state["message"] == "Could not load bad.stl"
        assert {k: session.state[k] for k in keys} == kept
        assert session.result is result
        assert not session.needs_load()

    _run(tmp_path, scenario)


def test_a_failed_upload_leaves_the_file_of_the_same_name(tmp_path: Path) -> None:
    async def scenario(client: Any, transfer: Transfer) -> None:
        query = {"token": transfer.token}
        model, stored = _model(tmp_path), transfer.session.upload_dir / "box.stl"
        await client.post("/files/model", params=query, data=_form("box.stl", model))
        await client.post("/files/model", params=query, data=_form("box.stl", b"no model"))
        assert transfer.session.state["message"] == "Could not load box.stl"
        assert Path(transfer.session.state["file_path"]) == stored
        assert stored.read_bytes() == model
        assert [p.name for p in transfer.session.upload_dir.iterdir()] == ["box.stl"]

    _run(tmp_path, scenario)


def test_the_token_is_needed(tmp_path: Path) -> None:
    async def scenario(client: Any, transfer: Transfer) -> None:
        for params in ({}, {"token": "guess"}):
            answer = await client.post(
                "/files/model", params=params, data=_form("box.stl", _model(tmp_path))
            )
            assert answer.status == 403
            assert (await client.get("/files/mesh.h5", params=params)).status == 403
        assert not list(transfer.session.upload_dir.iterdir())

    _run(tmp_path, scenario)


def test_refused_uploads_leave_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(limits, "MAX_FILE_BYTES", 100)

    async def scenario(client: Any, transfer: Transfer) -> None:
        query = {"token": transfer.token}
        for name, content, words in (
            ("big.stl", b"0" * 5000, "above"),
            ("run.exe", b"0", "not a model file"),
        ):
            answer = await client.post("/files/model", params=query, data=_form(name, content))
            assert answer.status == 400
            assert words in await answer.text()
        assert (await client.get("/files/other", params=query)).status == 404
        assert not list(transfer.session.upload_dir.iterdir())

    _run(tmp_path, scenario)


@pytest.mark.parametrize(
    ("given", "kept"),
    [
        ("part.step", "part.step"),
        ("C:\\work\\my part (2).STL", "my part (2).STL"),
        ("a/../..b;rm.obj", "b_rm.obj"),
    ],
)
def test_safe_name(given: str, kept: str) -> None:
    assert safe_name(given) == kept


@pytest.mark.parametrize("name", ["", "..", "notes.txt", ".step"])
def test_unsafe_names(name: str) -> None:
    with pytest.raises(ValueError, match="not a model file"):
        safe_name(name)

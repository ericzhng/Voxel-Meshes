r"""Module: voxelmesh_web.transfer

Description: Model uploads and mesh downloads over HTTP.

Files are streamed in blocks, so their size does not show in the server's memory. Both routes
need the session's token, which only the page receives: without it another web site open in the
same browser could not post a file here.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import asyncio
import logging
import os
import re
import secrets
import tempfile
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from aiohttp import BodyPartReader, web

from voxelmesh import limits
from voxelmesh_web.controller import Controller

_log = logging.getLogger(__name__)

_BLOCK = 1 << 20
_MODEL_SUFFIXES = (".step", ".stp", ".iges", ".igs", ".brep", ".stl", ".obj", ".3mf")
_DOWNLOADS = {"mesh.cgns": ".cgns", "mesh.h5": ".h5", "mesh.npz": ".npz"}


def _new_file(folder: Path, suffix: str) -> Path:
    """An empty file of its own in ``folder``."""
    handle, name = tempfile.mkstemp(dir=folder, suffix=suffix)
    os.close(handle)
    return Path(name)


def safe_name(name: str) -> str:
    """The last part of an uploaded file's name, with only plain characters.

    Raises:
        ValueError: If it is not the name of a model file.
    """
    name = re.sub(r"[^\w\-. ()]", "_", name.replace("\\", "/").rsplit("/", 1)[-1]).strip(" .")
    if not name or Path(name).suffix.lower() not in _MODEL_SUFFIXES:
        raise ValueError(f"not a model file: use {', '.join(_MODEL_SUFFIXES)}")
    return name[-128:]


async def _store(part: BodyPartReader, folder: Path) -> Path:
    """Write an upload to a new file in ``folder``, refusing one above the size limit."""
    loop = asyncio.get_running_loop()
    size = 0
    part_file = _new_file(folder, ".part")
    try:
        with part_file.open("wb") as handle:
            while block := await part.read_chunk(_BLOCK):
                size += len(block)
                if size > limits.MAX_FILE_BYTES:
                    raise ValueError(f"the file is above {limits.MAX_FILE_BYTES / 1e6:.0f} MB")
                await loop.run_in_executor(None, handle.write, block)
    except BaseException:
        part_file.unlink(missing_ok=True)
        raise
    return part_file


class Transfer:
    """The HTTP routes of one session."""

    def __init__(self, session: Controller, state: Any) -> None:
        """Bind to a session; its token is published as ``state["transfer_token"]``."""
        self.session = session
        self.state: MutableMapping[str, Any] = state
        self.token = secrets.token_urlsafe(24)
        state["transfer_token"] = self.token

    def routes(self) -> list[web.RouteDef]:
        """``POST files/model`` and ``GET files/mesh.cgns``, ``.h5`` or ``.npz``."""
        return [web.post("/files/model", self.upload), web.get("/files/{name}", self.download)]

    def _check(self, request: web.Request) -> None:
        if not secrets.compare_digest(request.query.get("token", ""), self.token):
            raise web.HTTPForbidden(text="reload the page and try again")

    async def upload(self, request: web.Request) -> web.Response:
        """Store the posted model and load it."""
        self._check(request)
        try:
            reader = await request.multipart()
            part = await reader.next()
            if not isinstance(part, BodyPartReader) or part.filename is None:
                raise ValueError("no file was sent")
            # Some clients percent-encode the name; browsers send it as it is.
            name = safe_name(unquote(part.filename))
            arrived = await _store(part, self.session.upload_dir)
        except (OSError, ValueError) as exc:
            raise web.HTTPBadRequest(text=str(exc)) from exc
        target = self.session.upload_dir / name
        try:
            with self.state:  # type: ignore[attr-defined]  # trame's state sends the changes
                self.session.guard(lambda: self.session.use_upload(target, arrived))
                if self.state["error"]:  # the status line still says "Uploading"
                    self.state["message"] = f"Could not load {name}"
        finally:
            arrived.unlink(missing_ok=True)  # still there if it could not be moved
        return web.json_response({"name": name})

    async def download(self, request: web.Request) -> web.StreamResponse:
        """Write the mesh in the asked format and stream it."""
        self._check(request)
        name = request.match_info["name"]
        if name not in _DOWNLOADS:
            raise web.HTTPNotFound()
        loop = asyncio.get_running_loop()
        target = _new_file(self.session.upload_dir, _DOWNLOADS[name])
        try:
            try:
                write = self.session.download_writer()
                await loop.run_in_executor(None, write, target)
            except (OSError, ValueError) as exc:
                _log.warning("%s", exc)
                with self.state:  # type: ignore[attr-defined]
                    self.state["error"] = str(exc)
                raise web.HTTPBadRequest(text=str(exc)) from exc
            response = web.StreamResponse(
                headers={
                    "Content-Type": "application/octet-stream",
                    "Content-Disposition": f'attachment; filename="{name}"',
                    "Cache-Control": "no-store",
                }
            )
            response.content_length = target.stat().st_size
            await response.prepare(request)
            with target.open("rb") as stream:
                while block := await loop.run_in_executor(None, stream.read, _BLOCK):
                    await response.write(block)
            await response.write_eof()
            return response
        finally:
            target.unlink(missing_ok=True)


__all__ = ["Transfer", "safe_name"]

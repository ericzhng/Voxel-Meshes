r"""Module: voxelmesh.io.threemf

Description: 3MF reader (zip + XML, standard library only).

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np
from numpy.typing import NDArray

from voxelmesh import limits
from voxelmesh.geometry.model import Solid, TriSurface
from voxelmesh.geometry.validate import check_surface
from voxelmesh.units import unit_scale

_NS = "{http://schemas.microsoft.com/3dmanufacturing/core/2015/02}"
_RELATIONSHIP = "{http://schemas.openxmlformats.org/package/2006/relationships}Relationship"
_UNITS = {
    "micron": "micron",
    "millimeter": "mm",
    "centimeter": "cm",
    "inch": "inch",
    "foot": "foot",
    "meter": "m",
}
_MAX_BYTES = 1 << 30
_MAX_DEPTH = 32

Mesh = tuple[NDArray[np.float64], NDArray[np.int64]]


def _transform(text: str | None) -> NDArray[np.float64]:
    """4x4 row-vector matrix from the 12-number 3MF attribute."""
    matrix = np.eye(4)
    if text:
        values = np.array(text.split(), dtype=np.float64)
        if values.shape != (12,):
            raise ValueError("3MF transform must have 12 numbers")
        matrix[:, :3] = values.reshape(4, 3)
    return matrix


def _model_part(archive: zipfile.ZipFile) -> str:
    try:
        rels = ElementTree.fromstring(archive.read("_rels/.rels"))
        for rel in rels.iter(_RELATIONSHIP):
            if rel.get("Type", "").endswith("3dmodel"):
                return rel.get("Target", "").lstrip("/")
    except KeyError:
        pass
    return "3D/3dmodel.model"


@dataclass
class _Budget:
    """Meshes and triangles placed so far; components can multiply them without bound."""

    parts: int = 0
    triangles: int = 0

    def add(self, triangles: int) -> None:
        self.parts += 1
        self.triangles += triangles
        if self.parts > limits.MAX_3MF_PARTS:
            raise ValueError(f"3MF places more than {limits.MAX_3MF_PARTS} meshes")
        limits.check_triangles(self.triangles)


def _object_meshes(
    objects: dict[str, ElementTree.Element],
    key: str,
    matrix: NDArray[np.float64],
    depth: int,
    budget: _Budget,
) -> list[Mesh]:
    if depth > _MAX_DEPTH:
        raise ValueError("3MF components are nested too deeply or recursive")
    element = objects[key]
    mesh = element.find(f"{_NS}mesh")
    if mesh is None:
        out: list[Mesh] = []
        for part in element.iterfind(f"{_NS}components/{_NS}component"):
            child = _transform(part.get("transform")) @ matrix
            out += _object_meshes(objects, part.attrib["objectid"], child, depth + 1, budget)
        return out
    v = np.array(
        [
            [e.attrib["x"], e.attrib["y"], e.attrib["z"]]
            for e in mesh.iterfind(f"{_NS}vertices/{_NS}vertex")
        ],
        dtype=np.float64,
    ).reshape(-1, 3)
    f = np.array(
        [
            [e.attrib["v1"], e.attrib["v2"], e.attrib["v3"]]
            for e in mesh.iterfind(f"{_NS}triangles/{_NS}triangle")
        ],
        dtype=np.int64,
    ).reshape(-1, 3)
    budget.add(len(f))
    if np.linalg.det(matrix[:3, :3]) < 0:  # mirrored: keep normals outward
        f = f[:, ::-1]
    return [(v @ matrix[:3, :3] + matrix[3, :3], f)]


def _bodies(
    vertices: NDArray[np.float64], items: list[tuple[str, NDArray[np.int64]]]
) -> list[Solid]:
    """Build items as separate solids, if each of them closes on its own."""
    if len(items) < 2:
        return []
    out = []
    for tag, (name, f) in enumerate(items, 1):
        used, own = np.unique(f, return_inverse=True)
        report = check_surface(TriSurface.create(vertices[used], own.reshape(-1, 3)))
        if not (report.watertight and report.oriented and report.volume != 0):
            return []  # e.g. halves of one body: mesh them together
        if report.volume < 0:
            f = f[:, ::-1]
        out.append(Solid(name, f, np.full(len(f), tag, np.int64)))
    return out


def read_3mf(path: Path | str) -> TriSurface:
    """Read every build item of a 3MF package.

    Args:
        path: File to read.

    Returns:
        The surface in metres; the face tag numbers the build items from 1. Several build items
        that each close are also given as separate solids.

    Raises:
        ValueError: If the package is malformed or empty.
    """
    try:
        with zipfile.ZipFile(path) as archive:
            part = _model_part(archive)
            if archive.getinfo(part).file_size > _MAX_BYTES:
                raise ValueError("3MF model part is too large")
            root = ElementTree.fromstring(archive.read(part))
        unit = root.get("unit", "millimeter")
        scale = unit_scale(_UNITS.get(unit, unit))
        objects = {o.attrib["id"]: o for o in root.iterfind(f"{_NS}resources/{_NS}object")}
        vertices, triangles, tags = [], [], []
        items: list[tuple[str, NDArray[np.int64]]] = []
        offset = 0
        budget = _Budget()
        for tag, item in enumerate(root.iterfind(f"{_NS}build/{_NS}item"), 1):
            matrix = _transform(item.get("transform"))
            key = item.attrib["objectid"]
            placed = []
            for v, f in _object_meshes(objects, key, matrix, 0, budget):
                vertices.append(v * scale)
                triangles.append(f + offset)
                tags.append(np.full(len(f), tag))
                placed.append(f + offset)
                offset += len(v)
            if placed:
                items.append((objects[key].get("name") or f"solid_{tag}", np.concatenate(placed)))
    except (zipfile.BadZipFile, ElementTree.ParseError, KeyError) as exc:
        raise ValueError(f"{path}: invalid 3MF ({exc})") from exc
    if not triangles:
        raise ValueError(f"{path}: no build items with triangles")
    points = np.concatenate(vertices)
    return TriSurface.create(
        points,
        np.concatenate(triangles),
        np.concatenate(tags),
        solids=_bodies(points, items),
    )

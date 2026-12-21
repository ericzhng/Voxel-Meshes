r"""Module: voxelmesh.io.cad

Description: STEP, IGES and BREP import through gmsh/OpenCASCADE.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import logging
import math
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from voxelmesh.geometry.model import TriSurface
from voxelmesh.geometry.region import PolyRegion
from voxelmesh.geometry.section import region_from_planar_surface
from voxelmesh.units import unit_scale

_log = logging.getLogger(__name__)

SUFFIXES = (".step", ".stp", ".iges", ".igs", ".brep")
# gmsh keeps global state and is not thread safe.
_LOCK = threading.Lock()


@contextmanager
def _session() -> Iterator[Any]:
    """A private, quiet gmsh model."""
    import gmsh

    with _LOCK:
        started = not gmsh.isInitialized()
        if started:
            # No signal handler, so meshing works in a worker thread.
            gmsh.initialize(readConfigFiles=False, interruptible=False)
        try:
            gmsh.option.setNumber("General.Terminal", 0)
            gmsh.model.add("voxelmesh")
            try:
                yield gmsh
            finally:
                gmsh.model.remove()
        finally:
            if started:
                gmsh.finalize()


def _import(gmsh: Any, path: Path, units: str, chord_tolerance: float | None) -> float:
    """Load a CAD file and set the tessellation size; returns the scale to metres."""
    if path.suffix.lower() not in SUFFIXES:
        raise ValueError(f"not a CAD file: {path}")
    if not path.is_file():
        raise FileNotFoundError(path)
    gmsh.option.setString("Geometry.OCCTargetUnit", "M")
    gmsh.option.setNumber("Geometry.OCCImportLabels", 1)
    try:
        gmsh.model.occ.importShapes(str(path))
    except Exception as exc:  # gmsh raises plain Exception
        raise ValueError(f"{path}: cannot read CAD file ({exc})") from exc
    gmsh.model.occ.synchronize()
    if not gmsh.model.getEntities(2):
        raise ValueError(f"{path}: no surfaces in the CAD file")
    # BREP files carry no unit.
    scale = unit_scale(units) if path.suffix.lower() == ".brep" else 1.0
    box = gmsh.model.getBoundingBox(-1, -1)
    radius = 0.5 * math.dist(box[:3], box[3:])
    tolerance = chord_tolerance / scale if chord_tolerance else 1e-3 * radius
    # Sagitta of a circle of radius R cut into N chords is about R (pi / N)^2 / 2.
    segments = min(max(math.ceil(math.pi * math.sqrt(radius / (2 * tolerance))), 16), 512)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", segments)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 2 * math.pi * radius / (4 * segments))
    gmsh.option.setNumber("Mesh.MeshSizeMax", radius / 10)
    return scale


def _mesh(gmsh: Any) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
    """Surface-mesh the model; returns node coordinates and a tag-to-row table."""
    gmsh.model.mesh.generate(2)
    tags, coords, _ = gmsh.model.mesh.getNodes()
    table = np.zeros(int(tags.max()) + 1, np.int64)
    table[tags.astype(np.int64)] = np.arange(len(tags))
    return np.asarray(coords, np.float64).reshape(-1, 3), table


def _elements(gmsh: Any, dim: int, tag: int, table: NDArray[np.int64]) -> NDArray[np.int64]:
    kinds, _, nodes = gmsh.model.mesh.getElements(dim, tag)
    wanted = 2 if dim == 2 else 1
    out = [n for kind, n in zip(kinds, nodes, strict=True) if kind == wanted]
    flat = np.concatenate(out) if out else np.empty(0, np.int64)
    return table[flat.astype(np.int64)].reshape(-1, dim + 1)


def _names(gmsh: Any, dim: int) -> dict[int, str]:
    names = {}
    for _, tag in gmsh.model.getEntities(dim):
        name = gmsh.model.getEntityName(dim, tag).rsplit("/", 1)[-1]
        if name:
            names[int(tag)] = name
    return names


def read_cad(
    path: Path | str, units: str = "mm", chord_tolerance: float | None = None
) -> TriSurface:
    """Tessellate the solids of a CAD file.

    Args:
        path: STEP, IGES or BREP file.
        units: Length unit of BREP files; STEP and IGES carry their own.
        chord_tolerance: Maximum chord error (m); default ``1e-3`` of the model radius.

    Returns:
        The surface in metres, tagged with CAD face ids, with the exact CAD volume. Faces shared
        by two solids are dropped.

    Raises:
        ValueError: If the file cannot be read or has no surfaces.
    """
    path = Path(path)
    with _session() as gmsh:
        scale = _import(gmsh, path, units, chord_tolerance)
        if not gmsh.model.getEntities(3):
            # Loose faces (common with IGES): sew them into solids.
            gmsh.model.occ.healShapes(sewFaces=True, makeSolids=True)
            gmsh.model.occ.synchronize()
        solids = gmsh.model.getEntities(3)
        uses: dict[int, int] = {}
        for solid in solids:
            for _, tag in gmsh.model.getBoundary([solid], oriented=False, combined=False):
                uses[abs(tag)] = uses.get(abs(tag), 0) + 1
        volume = sum(gmsh.model.occ.getMass(3, tag) for _, tag in solids) * scale**3
        points, table = _mesh(gmsh)
        triangles, tags = [], []
        for _, tag in gmsh.model.getEntities(2):
            if uses.get(tag, 1) > 1:  # interface between two solids
                continue
            # gmsh already winds the triangles of a solid's faces outwards.
            f = _elements(gmsh, 2, tag, table)
            triangles.append(f)
            tags.append(np.full(len(f), tag, np.int64))
        names = _names(gmsh, 2)
    if not solids:
        _log.warning("%s holds no solid; relying on the face orientations", path)
    return TriSurface.create(
        points * scale,
        np.concatenate(triangles),
        np.concatenate(tags),
        names,
        abs(volume) if solids else None,
    )


def cad_has_solids(path: Path | str, units: str = "mm") -> bool:
    """Whether a CAD file holds, or can be sewn into, at least one solid.

    Args:
        path: STEP, IGES or BREP file.
        units: Length unit of BREP files.

    Returns:
        False for loose faces that do not close, such as a flat sketch.

    Raises:
        ValueError: If the file cannot be read or has no surfaces.
    """
    with _session() as gmsh:
        _import(gmsh, Path(path), units, None)
        if not gmsh.model.getEntities(3):
            gmsh.model.occ.healShapes(sewFaces=True, makeSolids=True)
            gmsh.model.occ.synchronize()
        return bool(gmsh.model.getEntities(3))


def read_cad_face(
    path: Path | str,
    face: int | None = None,
    units: str = "mm",
    chord_tolerance: float | None = None,
    towards: tuple[float, ...] = (0.0, 0.0, 1.0),
) -> PolyRegion:
    """Discretize one planar CAD face as a 2D region.

    Args:
        path: STEP, IGES or BREP file.
        face: CAD face id; may be omitted when the file has a single face.
        units: Length unit of BREP files.
        chord_tolerance: Maximum chord error (m).
        towards: The region normal is chosen on this side.

    Returns:
        The region, with segments tagged by CAD edge id and the exact face area.

    Raises:
        ValueError: If the face does not exist or is not planar.
    """
    path = Path(path)
    with _session() as gmsh:
        scale = _import(gmsh, path, units, chord_tolerance)
        faces = [int(tag) for _, tag in gmsh.model.getEntities(2)]
        if face is None:
            if len(faces) != 1:
                raise ValueError(f"{path} has faces {faces}: choose one with input.cad_face")
            face = faces[0]
        if face not in faces:
            raise ValueError(f"no CAD face {face}; the file has {faces}")
        area = gmsh.model.occ.getMass(2, face) * scale**2
        curves = [
            abs(int(tag))
            for _, tag in gmsh.model.getBoundary([(2, face)], oriented=False, combined=False)
        ]
        points, table = _mesh(gmsh)
        points = points * scale
        triangles = _elements(gmsh, 2, face, table)
        lines = [_elements(gmsh, 1, tag, table) for tag in curves]
        names = _names(gmsh, 1)
    region = region_from_planar_surface(TriSurface.create(points, triangles), towards)
    middles = np.concatenate([points[line].mean(axis=1) for line in lines])
    owners = np.concatenate([np.full(len(x), t) for t, x in zip(curves, lines, strict=True)])
    _, nearest = cKDTree(middles).query(region.vertices[region.segments].mean(axis=1))
    return PolyRegion(
        region.vertices,
        region.segments,
        owners[nearest].astype(np.int64),
        region.normal,
        names,
        area,
    )


def cad_face_ids(path: Path | str) -> list[int]:
    """Face ids of a CAD file."""
    with _session() as gmsh:
        _import(gmsh, Path(path), "mm", None)
        return [int(tag) for _, tag in gmsh.model.getEntities(2)]

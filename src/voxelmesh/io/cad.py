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
from scipy.spatial import KDTree

from voxelmesh.geometry.model import Solid, TriSurface
from voxelmesh.geometry.region import PolyRegion
from voxelmesh.geometry.section import join_regions, region_from_planar_surface
from voxelmesh.units import unit_scale

_log = logging.getLogger(__name__)

SUFFIXES = (".step", ".stp", ".iges", ".igs", ".brep")
# gmsh keeps global state and is not thread safe.
_LOCK = threading.Lock()


@contextmanager
def gmsh_session() -> Iterator[Any]:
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


def _import(
    gmsh: Any, path: Path, units: str, chord_tolerance: float | None, finest: int = 512
) -> float:
    """Load a CAD file and set the tessellation size; returns the scale to metres.

    ``finest`` caps the segments per circle that a tight ``chord_tolerance`` can ask for.
    """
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
    segments = min(max(math.ceil(math.pi * math.sqrt(radius / (2 * tolerance))), 16), finest)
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


def _outward(
    points: NDArray[np.float64], faces: list[NDArray[np.int64]]
) -> list[NDArray[np.int64]]:
    """Wind the faces of one solid so that all their normals point out of it.

    A face between two solids is meshed once, so it points into one of them; the orientation
    signs that gmsh reports do not say which.

    Args:
        points: Node coordinates ``(N, 3)``.
        faces: Triangles ``(F_i, 3)`` of each face, consistently wound within the face.

    Returns:
        The faces, some of them reversed.
    """
    counts = [len(f) for f in faces]
    owner = np.repeat(np.arange(len(faces)), counts)
    f = np.concatenate(faces)
    edges = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    ascending = edges[:, 0] < edges[:, 1]
    _, inverse = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    order = np.argsort(inverse.reshape(-1), kind="stable")
    inverse, face, ascending = (
        inverse.reshape(-1)[order],
        np.tile(owner, 3)[order],
        ascending[order],
    )
    pair = (inverse[1:] == inverse[:-1]) & (face[1:] != face[:-1])
    # Neighbours must run along a shared edge in opposite directions.
    same = ascending[1:][pair] == ascending[:-1][pair]
    links: list[dict[int, bool]] = [{} for _ in faces]
    for a, b, differ in zip(face[:-1][pair], face[1:][pair], same, strict=True):
        links[a][int(b)] = links[b][int(a)] = bool(differ)
    flip: list[bool | None] = [None] * len(faces)
    shells: list[list[int]] = []
    for seed in range(len(faces)):
        if flip[seed] is not None:
            continue
        flip[seed] = False
        shell = [seed]
        for a in shell:  # grows while it is walked
            for b, differ in links[a].items():
                if flip[b] is None:
                    flip[b] = bool(flip[a]) != differ
                    shell.append(b)
        shells.append(shell)
    out = [face_[:, ::-1] if turned else face_ for face_, turned in zip(faces, flip, strict=True)]
    volumes = []
    for shell in shells:
        c = points[np.concatenate([out[i] for i in shell])]
        c = c - c[0, 0]
        volumes.append(float(np.einsum("ij,ij->", c[:, 0], np.cross(c[:, 1], c[:, 2]))))
    # The largest shell is the outer one; the others are cavities and point inwards.
    largest = int(np.argmax(np.abs(volumes)))
    for index, (shell, volume) in enumerate(zip(shells, volumes, strict=True)):
        if (volume < 0) == (index == largest):
            for i in shell:
                out[i] = out[i][:, ::-1]
    return out


def _join_cavities(
    bounds: list[list[int]], volumes: list[float], boxes: list[tuple[float, ...]]
) -> tuple[list[int], list[list[int]], list[float]]:
    """Give each cavity that was read as a solid of its own back to its body.

    Some OpenCASCADE versions read a hollow solid of a STEP file as the full body and a second,
    inside-out solid for the cavity, with a negative volume.

    Args:
        bounds: Face tags of each solid as read.
        volumes: Signed volume of each.
        boxes: ``(x0, y0, z0, x1, y1, z1)`` of each.

    Returns:
        The indices of the solids that are bodies, their face tags and their volumes.
    """
    faces = [list(tags) for tags in bounds]
    total = list(volumes)
    bodies = list(range(len(volumes)))
    for i, volume in enumerate(volumes):
        if volume >= 0:
            continue
        low, high = np.array(boxes[i][:3]), np.array(boxes[i][3:])
        slack = 1e-6 * float(np.linalg.norm(high - low))
        around = [
            j
            for j, other in enumerate(volumes)
            # What fills the cavity is as large as it, so it is not the body around it.
            if other > -volume * (1 + 1e-6)
            and np.all(np.array(boxes[j][:3]) <= low + slack)
            and np.all(np.array(boxes[j][3:]) >= high - slack)
        ]
        if around:
            body = min(around, key=lambda j: volumes[j])
            faces[body] += faces[i]
            total[body] += volume
            bodies.remove(i)
    return bodies, [faces[i] for i in bodies], [total[i] for i in bodies]


def read_cad(
    path: Path | str, units: str = "mm", chord_tolerance: float | None = None
) -> TriSurface:
    """Tessellate the solids of a CAD file.

    Args:
        path: STEP, IGES or BREP file.
        units: Length unit of BREP files; STEP and IGES carry their own.
        chord_tolerance: Maximum chord error (m); default ``1e-3`` of the model radius.

    Returns:
        The surface in metres, tagged with CAD face ids, with the exact CAD volume. With several
        solids each is also given separately, as a closed surface. A face that the file shares
        between two solids is not part of the whole surface; many STEP files hold one copy of
        such a face per solid instead, and both copies then stay.

    Raises:
        ValueError: If the file cannot be read or has no surfaces.
    """
    path = Path(path)
    with gmsh_session() as gmsh:
        scale = _import(gmsh, path, units, chord_tolerance)
        if not gmsh.model.getEntities(3):
            # Loose faces (common with IGES): sew them into solids.
            gmsh.model.occ.healShapes(sewFaces=True, makeSolids=True)
            gmsh.model.occ.synchronize()
        solids = gmsh.model.getEntities(3)
        bounds = [
            [
                abs(int(tag))
                for _, tag in gmsh.model.getBoundary([solid], oriented=False, combined=False)
            ]
            for solid in solids
        ]
        uses: dict[int, int] = {}
        for faces in bounds:
            for tag in faces:
                uses[tag] = uses.get(tag, 0) + 1
        volumes = [gmsh.model.occ.getMass(3, tag) * scale**3 for _, tag in solids]
        boxes = [tuple(gmsh.model.getBoundingBox(3, tag)) for _, tag in solids]
        kept, body_faces, body_volumes = _join_cavities(bounds, volumes, boxes)
        points, table = _mesh(gmsh)
        meshed = {int(tag): _elements(gmsh, 2, tag, table) for _, tag in gmsh.model.getEntities(2)}
        triangles, tags = [], []
        for tag, f in meshed.items():
            if uses.get(tag, 1) > 1:  # interface between two solids
                continue
            # gmsh already winds the triangles of a solid's faces outwards.
            triangles.append(f)
            tags.append(np.full(len(f), tag, np.int64))
        names = _names(gmsh, 2)
        bodies: list[Solid] = []
        if len(kept) > 1:
            # Solids that were never named get the writing program's label from OpenCASCADE.
            solid_names = {
                tag: name
                for tag, name in _names(gmsh, 3).items()
                if not name.startswith("Open CASCADE")
            }
            for i, faces, volume in zip(kept, body_faces, body_volumes, strict=True):
                tag = solids[i][1]
                faces = [face for face in faces if len(meshed[face])]
                wound = _outward(points, [meshed[face] for face in faces])
                bodies.append(
                    Solid(
                        solid_names.get(int(tag), f"solid_{len(bodies) + 1}"),
                        np.concatenate(wound),
                        np.repeat(np.array(faces, np.int64), [len(f) for f in wound]),
                        abs(volume),
                    )
                )
    if not solids:
        _log.warning("%s holds no solid; relying on the face orientations", path)
    return TriSurface.create(
        points * scale,
        np.concatenate(triangles),
        np.concatenate(tags),
        names,
        abs(sum(volumes)) if solids else None,
        solids=bodies,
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
    with gmsh_session() as gmsh:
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
        face: CAD face id. If omitted and the file has several faces, all of them are taken,
            which must lie in one plane, and each is listed in ``solids``.
        units: Length unit of BREP files.
        chord_tolerance: Maximum chord error (m).
        towards: The region normal is chosen on this side.

    Returns:
        The region, with segments tagged by CAD edge id and the exact area.

    Raises:
        ValueError: If the face does not exist, or the faces do not lie in one plane.
    """
    path = Path(path)
    with gmsh_session() as gmsh:
        # Only its curves shape a flat region, so they may be cut much finer than a solid.
        scale = _import(gmsh, path, units, chord_tolerance, finest=4096)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        faces = [int(tag) for _, tag in gmsh.model.getEntities(2)]
        if face is not None and face not in faces:
            raise ValueError(f"no CAD face {face}; the file has {faces}")
        chosen = faces if face is None else [face]
        areas = [gmsh.model.occ.getMass(2, tag) * scale**2 for tag in chosen]
        curves = [
            [
                abs(int(tag))
                for _, tag in gmsh.model.getBoundary([(2, f)], oriented=False, combined=False)
            ]
            for f in chosen
        ]
        points, table = _mesh(gmsh)
        points = points * scale
        triangles = [_elements(gmsh, 2, tag, table) for tag in chosen]
        lines = {
            tag: _elements(gmsh, 1, tag, table)
            for tag in dict.fromkeys(t for c in curves for t in c)
        }
        names = _names(gmsh, 1)
        face_names = {
            tag: name
            for tag, name in _names(gmsh, 2).items()
            if not name.startswith("Open CASCADE")
        }

    def tagged(region: PolyRegion, among: list[int], area: float) -> PolyRegion:
        """The region with each segment tagged by the CAD edge it lies on."""
        middles = np.concatenate([points[lines[t]].mean(axis=1) for t in among])
        owners = np.concatenate([np.full(len(lines[t]), t) for t in among])
        _, nearest = KDTree(middles).query(region.vertices[region.segments].mean(axis=1))
        return PolyRegion(
            region.vertices,
            region.segments,
            owners[nearest].astype(np.int64),
            region.normal,
            names,
            area,
        )

    # Every face is wound to the same side, whatever its CAD orientation.
    for i, part in enumerate(triangles):
        c = points[part]
        total = np.cross(c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]).sum(axis=0)
        if float(total @ np.asarray(towards, dtype=np.float64)) < -1e-9 * np.linalg.norm(total):
            triangles[i] = part[:, ::-1]
    surface = TriSurface.create(points, np.concatenate(triangles))
    try:
        outline = region_from_planar_surface(surface, towards)
    except ValueError as exc:
        if len(chosen) == 1:
            raise
        raise ValueError(
            f"{path} has faces {faces} that do not lie in one plane: choose one with input.cad_face"
        ) from exc
    whole = tagged(outline, list(lines), sum(areas))
    if len(chosen) == 1:
        return whole
    parts = [
        (
            face_names.get(tag, f"face_{tag}"),
            tagged(
                region_from_planar_surface(TriSurface.create(points, part), towards), among, area
            ),
        )
        for tag, part, among, area in zip(chosen, triangles, curves, areas, strict=True)
    ]
    return join_regions(whole, parts)


def cad_face_ids(path: Path | str) -> list[int]:
    """Face ids of a CAD file."""
    with gmsh_session() as gmsh:
        _import(gmsh, Path(path), "mm", None)
        return [int(tag) for _, tag in gmsh.model.getEntities(2)]

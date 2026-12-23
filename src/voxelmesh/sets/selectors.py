r"""Module: voxelmesh.sets.selectors

Description: Evaluate set rules on a mesh.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import logging
from collections.abc import Callable, Sequence
from functools import cached_property
from typing import Any

import numpy as np
from numpy.typing import NDArray

from voxelmesh.config import AXIS_NAMES, SetRule
from voxelmesh.mesh.topology import (
    BoundaryEdges,
    face_edges,
    nearest_tags,
)
from voxelmesh.mesh.voxel_mesh import VoxelMesh
from voxelmesh.sets.named_set import NamedSet

_log = logging.getLogger(__name__)

UNASSIGNED = "unassigned"
_MAX_NAME = 26
Ids = NDArray[np.int64]


class _Context:
    """Lazily computed entities of one mesh, in the frame of the job."""

    def __init__(
        self,
        mesh: VoxelMesh,
        pieces: NDArray[np.float64],
        piece_tags: Ids,
        tag_names: dict[int, str],
    ) -> None:
        self.mesh = mesh
        self.pieces = pieces
        self.piece_tags = piece_tags
        self.tag_names = tag_names
        self.faces = mesh.boundary_faces
        self.resolved: dict[str, NamedSet] = {}

    @cached_property
    def edges(self) -> tuple[BoundaryEdges, Ids]:
        return face_edges(self.faces, self.mesh.grid.shape)

    @cached_property
    def face_tags(self) -> Ids:
        grid = self.mesh.grid
        spacing = 0.5 * min(float(np.min(grid.sizes(a))) for a in range(grid.dimension))
        return nearest_tags(
            self.faces.centroids(grid),
            self.faces.normals(),
            self.pieces,
            self.piece_tags,
            spacing,
        )

    def universe(self, kind: str) -> Ids:
        """All ids of one kind."""
        if kind == "node":
            return np.flatnonzero(self.mesh.node_mask().ravel())
        if kind == "edge":
            return np.arange(len(self.edges[0]))
        return np.arange(len(self.faces))

    def points(self, kind: str, ids: Ids) -> NDArray[np.float64]:
        """Representative points in global coordinates ``(n, 3)``."""
        grid = self.mesh.grid
        if kind == "node":
            shape = tuple(n + 1 for n in grid.shape)
            ijk = np.stack(np.unravel_index(ids, shape), axis=1)
            return self.mesh.node_points(ijk)
        local = (self.edges[0] if kind == "edge" else self.faces).centroids(grid)
        return self.mesh.frame.to_global(local[ids])

    def nodes_of(self, kind: str, ids: Ids) -> Ids:
        """Linear node indices touched by faces or edges."""
        entities = self.edges[0] if kind == "edge" else self.faces
        ijk = entities.node_indices()[ids].reshape(-1, self.mesh.dimension)
        shape = tuple(n + 1 for n in self.mesh.grid.shape)
        return np.unique(np.ravel_multi_index(tuple(ijk.T), shape))


def _direction(ctx: _Context, value: Any) -> NDArray[np.float64]:
    """Local unit vector from ``"+e1"`` style strings or a global 3-vector."""
    frame = ctx.mesh.frame
    if isinstance(value, str):
        sign = -1.0 if value.startswith("-") else 1.0
        axis = AXIS_NAMES[: frame.dimension].index(value.lstrip("+-"))
        return np.asarray(sign * np.eye(frame.dimension)[axis], dtype=np.float64)
    local = frame.axes[: frame.dimension] @ np.asarray(value, dtype=np.float64)
    norm = float(np.linalg.norm(local))
    if norm < 1e-12:
        raise ValueError(f"normal {value} has no component in the grid")
    return np.asarray(local / norm, dtype=np.float64)


def _vector(value: Any) -> NDArray[np.float64]:
    out = np.zeros(3)
    v = np.asarray(value, dtype=np.float64)
    out[: len(v)] = v
    return out


def _side(ctx: _Context, kind: str, value: str) -> Ids:
    axis_name, _, end = value.partition("_")
    if axis_name not in AXIS_NAMES[: ctx.mesh.dimension] or end not in ("min", "max"):
        raise ValueError(f"side must look like e1_min or e2_max, got {value!r}")
    axis = AXIS_NAMES.index(axis_name)
    faces = ctx.faces
    # The outermost kept layer towards that side. It is the side of the grid wherever the mesh
    # reaches it; in exact spacing the grid reaches past the model.
    facing = np.flatnonzero((faces.axis == axis) & (faces.outward == (-1 if end == "min" else 1)))
    rows = facing[:0]
    if facing.size:
        positions = faces.index[facing, axis]
        target = np.min(positions) if end == "min" else np.max(positions)
        rows = facing[positions == target]
    if kind == "face":
        return rows
    if kind == "node":
        return ctx.nodes_of("face", rows)
    return np.unique(ctx.edges[1][rows])


def _material_number(ctx: _Context, value: Any) -> int:
    """Number of a material given by name or number."""
    names = ctx.mesh.material_names
    if ctx.mesh.material is None:
        raise ValueError("material selectors need a model with several solids")
    if isinstance(value, str) and value in names:
        return names.index(value) + 1
    if isinstance(value, int) and 1 <= value <= len(names):
        return value
    raise ValueError(f"no material {value!r}; the mesh has {list(names)}")


def _material(ctx: _Context, kind: str, value: Any) -> Ids:
    """Nodes of the cells of a material, or boundary faces and edges of those cells."""
    number = _material_number(ctx, value)
    assert ctx.mesh.material is not None
    if kind == "node":
        return np.flatnonzero(ctx.mesh.node_mask(ctx.mesh.material == number).ravel())
    rows = np.flatnonzero(ctx.mesh.material[tuple(ctx.faces.cell.T)] == number)
    return rows if kind == "face" else np.unique(ctx.edges[1][rows])


def _interface(ctx: _Context, kind: str, value: Any) -> Ids:
    """Nodes where one material meets another, or meets a given second one."""
    wanted = list(value) if isinstance(value, list | tuple) else [value]
    if len(wanted) not in (1, 2):
        raise ValueError("interface takes one material or a pair")
    if kind != "node":
        raise ValueError("interface selects nodes: use kind: node")
    numbers = [_material_number(ctx, item) for item in wanted]
    material = ctx.mesh.material
    assert material is not None
    first = ctx.mesh.node_mask(material == numbers[0])
    if len(numbers) == 2:
        second = material == numbers[1]
    else:
        second = (material > 0) & (material != numbers[0])
    return np.flatnonzero((first & ctx.mesh.node_mask(second)).ravel())


def _cad_faces(ctx: _Context, kind: str, wanted: Sequence[Any]) -> Ids:
    by_name = {name: tag for tag, name in ctx.tag_names.items()}
    known = set(ctx.piece_tags.tolist())
    tags = []
    for item in wanted:
        tag = by_name.get(item, -1) if isinstance(item, str) else int(item)
        if tag not in known:
            raise ValueError(f"no CAD face or group {item!r}")
        tags.append(tag)
    rows = np.flatnonzero(np.isin(ctx.face_tags, tags))
    if kind == "face":
        return rows
    if kind == "node":
        return ctx.nodes_of("face", rows)
    return np.unique(ctx.edges[1][rows])


def _reference(ctx: _Context, kind: str, item: Any) -> Ids:
    """Ids of a referenced set name or inline rule, converted to ``kind``."""
    if isinstance(item, dict):
        return _evaluate(ctx, kind, item)
    try:
        other = ctx.resolved[item]
    except KeyError:
        raise ValueError(f"unknown set {item!r} (sets may only use earlier ones)") from None
    if other.kind == kind:
        return other.ids
    if kind == "node":
        return ctx.nodes_of(other.kind, other.ids)
    if kind == "edge" and other.kind == "face":
        return np.unique(ctx.edges[1][other.ids])
    raise ValueError(f"cannot use {other.kind} set {item!r} as {kind}s")


def _nearest(ctx: _Context, kind: str, points: Any) -> Ids:
    universe = ctx.universe(kind)
    if not len(universe):
        return universe
    candidates = ctx.points(kind, universe)
    found = [
        universe[int(np.argmin(np.sum((candidates - _vector(p)) ** 2, axis=1)))] for p in points
    ]
    return np.unique(np.array(found, dtype=np.int64))


def _region(ctx: _Context, kind: str, key: str, value: Any, select: dict[str, Any]) -> Ids:
    universe = ctx.universe(kind)
    if key == "normal":
        if kind != "face":
            raise ValueError("the normal selector applies to face sets")
        angle = float(select.get("angle_deg", 10.0))
        cosine = ctx.faces.normals() @ _direction(ctx, value)
        return np.asarray(universe[cosine >= np.cos(np.radians(angle)) - 1e-9], dtype=np.int64)
    points = ctx.points(kind, universe)
    scale = float(np.abs(points).max()) if len(points) else 0.0
    slack = 1e-9 * scale
    if key == "box":
        low, high = _vector(value[0]), _vector(value[1])
        if len(value[0]) == 2:
            low[2], high[2] = -np.inf, np.inf
        inside = np.all((points >= low - slack) & (points <= high + slack), axis=1)
    elif key == "sphere":
        distance = np.linalg.norm(points - _vector(value["center"]), axis=1)
        inside = distance <= float(value["radius"]) + slack
    else:
        normal = _vector(value["normal"])
        inside = (points - _vector(value["point"])) @ normal >= -slack * np.linalg.norm(normal)
    return universe[inside]


def _one(ctx: _Context, kind: str, key: str, value: Any, select: dict[str, Any]) -> Ids:
    if key in ("normal", "box", "sphere", "half_space"):
        return _region(ctx, kind, key, value, select)
    if key == "side":
        return _side(ctx, kind, value)
    if key == "cad_faces":
        return _cad_faces(ctx, kind, value)
    if key == "material":
        return _material(ctx, kind, value)
    if key == "interface":
        return _interface(ctx, kind, value)
    if key == "points":
        return _nearest(ctx, kind, value)
    if key == "ids":
        ids = np.unique(np.asarray(value, dtype=np.int64))
        return ids[np.isin(ids, ctx.universe(kind))]
    if key == "from":
        return _reference(ctx, kind, value)
    if key == "between":
        if kind != "edge" or len(value) != 2:
            raise ValueError("between needs an edge set and two face sets")
        first, second = (_reference(ctx, "edge", v) for v in value)
        return np.intersect1d(first, second)
    combine: dict[str, Callable[[Ids, Ids], Ids]] = {
        "union": np.union1d,
        "intersection": np.intersect1d,
        "difference": np.setdiff1d,
    }
    if key in combine:
        parts = [_reference(ctx, kind, v) for v in value]
        if not parts:
            raise ValueError(f"{key} needs at least one set")
        out: Ids = parts[0]
        for part in parts[1:]:
            out = combine[key](out, part)
        return np.asarray(out, dtype=np.int64)
    raise ValueError(f"unknown selector {key!r}")


def _evaluate(ctx: _Context, kind: str, select: dict[str, Any]) -> Ids:
    """Intersection of all selectors of one rule."""
    keys = [k for k in select if k != "angle_deg"]
    if not keys:
        raise ValueError("empty selector")
    out: Ids | None = None
    for key in keys:
        try:
            ids = _one(ctx, kind, key, select[key], select)
        except (KeyError, TypeError, IndexError) as exc:
            raise ValueError(f"malformed selector {key!r}: {select[key]!r}") from exc
        out = ids if out is None else np.intersect1d(out, ids)
    assert out is not None
    return np.asarray(out, dtype=np.int64)


def _patch_name(text: str, taken: set[str]) -> str:
    base = text.replace("/", "_").encode()[:_MAX_NAME].decode(errors="ignore") or "face"
    name, number = base, 1
    while name in taken or name == UNASSIGNED:
        number += 1
        name = f"{base[: _MAX_NAME - 6]}_{number}"
    return name


def resolve_sets(
    rules: Sequence[SetRule],
    mesh: VoxelMesh,
    pieces: NDArray[np.float64],
    piece_tags: NDArray[np.int64],
    tag_names: dict[int, str] | None = None,
    auto_patches: bool = False,
) -> list[NamedSet]:
    """Evaluate all rules on a mesh.

    Args:
        rules: Set rules, evaluated in order; later rules may reference earlier sets.
        mesh: The voxel mesh.
        pieces: Geometry boundary triangles ``(T, 3, 3)`` or segments ``(T, 2, 2)`` in local
            coordinates.
        piece_tags: CAD face or edge id per piece ``(T,)``.
        tag_names: Optional name per id.
        auto_patches: Add one face set per CAD face.

    Returns:
        The sets, followed by ``unassigned`` holding the boundary faces in no face set.

    Raises:
        ValueError: For malformed rules.
    """
    names = tag_names or {}
    ctx = _Context(mesh, pieces, piece_tags, names)
    for rule in rules:
        if rule.name == UNASSIGNED:
            raise ValueError(f"set name {UNASSIGNED!r} is reserved")
        kind = "face" if rule.kind == "edge" and mesh.dimension == 2 else rule.kind
        ids = _evaluate(ctx, kind, rule.select)
        if not len(ids):
            _log.warning("set %r is empty", rule.name)
        ctx.resolved[rule.name] = NamedSet(rule.name, kind, ids)
    sets = list(ctx.resolved.values())
    if auto_patches:
        for tag in np.unique(piece_tags).tolist():
            rows = np.flatnonzero(ctx.face_tags == tag)
            if len(rows):
                name = _patch_name(names.get(tag, f"face_{tag}"), {s.name for s in sets})
                sets.append(NamedSet(name, "face", rows))
    covered = [s.ids for s in sets if s.kind == "face"]
    rest = ctx.universe("face")
    if covered:
        rest = np.setdiff1d(rest, np.concatenate(covered))
    if len(rest):
        sets.append(NamedSet(UNASSIGNED, "face", rest))
    return sets

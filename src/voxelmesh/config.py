r"""Module: voxelmesh.config

Description: Job configuration dataclasses with YAML load, validate and dump.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import dataclasses
import math
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from voxelmesh import limits
from voxelmesh.units import unit_scale

AXIS_NAMES = ("e1", "e2", "e3")


@dataclass
class ImplicitSpec:
    """2D region ``f(x, y) <= 0`` inside ``window = [xmin, xmax, ymin, ymax]``.

    Attributes:
        f: Expression in ``x`` and ``y``, measured in ``units``.
        window: Area in which ``f`` is evaluated, in ``units``.
        resolution: Samples along the longer window side.
        units: Length unit of ``f`` and ``window``, such as ``"m"`` or ``"mm"``.
    """

    f: str
    window: list[float]
    resolution: int = 512
    units: str = "m"


@dataclass
class SliceSpec:
    """Plane that cuts a 3D body to give a 2D region (global, m)."""

    point: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    normal: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])


@dataclass
class InputSpec:
    """Geometry source.

    Attributes:
        path: CAD or tessellated file.
        units: Units of files that carry none (STL, OBJ).
        dimension: 2 or 3.
        cad_face: Planar CAD face id used as the 2D region.
        implicit: Implicit 2D region, used instead of a file.
        slice: Cut a 3D body with a plane to obtain the 2D region.
        chord_tolerance: Maximum chord error (m) of CAD tessellation; default is relative to size.
        scale: Positive factors along global x, y and z applied to a file model, about the
            origin and after unit conversion. Ignored for implicit regions.
    """

    path: str | None = None
    units: str = "mm"
    dimension: int = 3
    cad_face: int | None = None
    implicit: ImplicitSpec | None = None
    slice: SliceSpec | None = None
    chord_tolerance: float | None = None
    scale: list[float] = field(default_factory=lambda: [1.0, 1.0, 1.0])


@dataclass
class FrameSpec:
    """Reference surface (3D) or reference line (2D) that orients the voxel axes.

    Attributes:
        type: ``"surface"`` or ``"line"``; informational, the dimension decides.
        normal: Surface normal (3D). Ignored in 2D, where the face plane provides it.
        direction: In-surface vector (3D) or line direction (2D), becomes ``e1``.
    """

    type: str | None = None
    normal: list[float] = field(default_factory=lambda: [0.0, 0.0, 1.0])
    direction: list[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])


@dataclass
class SegmentSpec:
    """Node distribution of one segment between two breakpoints, or of a region.

    Without ``between``, the segments of an axis apply in order to the pieces between its
    breakpoints. With it, the distribution belongs to that region whatever other breakpoints
    there are. The two kinds cannot be mixed on one axis.

    Attributes:
        type: ``uniform``, ``end_spacing`` or ``size_function``.
        h: Cell size (m) for ``uniform``, or the relative size expression ``h(s)``.
        n: Cell count.
        start: First cell size (m) for ``end_spacing``.
        end: Last cell size (m) for ``end_spacing``.
        growth_max: Largest ratio of neighbouring cells.
        h_max: Largest cell (m) for ``end_spacing``.
        h_ref: Size (m) where ``h(s) = 1`` for ``size_function``.
        between: Region ``[from, to]`` in local coordinates (m). Both ends become breakpoints,
            and ``s``, ``start``, ``end`` and ``n`` refer to the whole region.
    """

    type: str = "uniform"
    h: float | str | None = None
    n: int | None = None
    start: float | None = None
    end: float | None = None
    growth_max: float = 1.2
    h_max: float | None = None
    h_ref: float | None = None
    between: list[float] | None = None


@dataclass
class AxisSpec:
    """Per-axis overrides of the global cell size."""

    h: float | None = None
    n: int | None = None
    segments: list[SegmentSpec] = field(default_factory=list)


@dataclass
class RefinementSpec:
    """Refinement zone: ``h_min`` within ``d_min`` of ``near``, global size beyond ``d_max``.

    Attributes:
        near: One of ``{"box": [[lo...], [hi...]]}`` (local m), ``{"plane": {"axis": "e1",
            "coordinate": x}}`` or ``{"cad_faces": [ids]}``.
        h_min: Cell size (m) inside the zone.
        d_min: Distance (m) up to which ``h_min`` applies.
        d_max: Distance (m) from which the global size applies.
    """

    near: dict[str, Any]
    h_min: float
    d_min: float = 0.0
    d_max: float = 0.0


@dataclass
class GridSpec:
    """Grid spacing controls.

    Attributes:
        h: Global target cell size (m).
        n: Cells along the longest axis, used when ``h`` is not given.
        auto_snap: Add axis-perpendicular CAD faces and edges as breakpoints.
        breakpoints: Local coordinates (m) per axis name that nodes must coincide with.
        min_gap: Breakpoints closer than this (m) are merged; default ``0.1 h``.
        axes: Per-axis overrides keyed by ``e1``/``e2``/``e3``.
        refinement: Refinement zones.
        strict: Warn whenever a segment is re-spaced to limit growth at a breakpoint.
        growth_max: Largest size jump across a breakpoint before blending.
        spacing: ``"fitted"`` hits the model bounds and every breakpoint exactly, with cells no
            larger than asked. ``"exact"`` gives every cell exactly that size; the grid starts
            at the low bound and reaches past the high one to whole cells. It takes no
            breakpoints, segments or refinement, and ignores ``auto_snap``.
        multiple_of: In exact spacing, round each axis up to a multiple of this many cells.
    """

    h: float | None = None
    n: int | None = None
    auto_snap: bool = False
    breakpoints: dict[str, list[float]] = field(default_factory=dict)
    min_gap: float | None = None
    axes: dict[str, AxisSpec] = field(default_factory=dict)
    refinement: list[RefinementSpec] = field(default_factory=list)
    strict: bool = False
    growth_max: float = 1.2
    spacing: str = "fitted"
    multiple_of: int | None = None


@dataclass
class VoxelizeSpec:
    """Classification and cleanup settings.

    Attributes:
        threshold: A cell is kept when its inside fraction is at least this.
        samples_per_axis: Rays per cell and cross axis (samples per axis for ``winding``).
        pinch: ``fill``, ``remove`` or ``report``.
        min_component_cells: Drop smaller face-connected components.
        leaky: 3D surfaces with holes: ``error`` or the slower ``winding`` number fallback.
    """

    threshold: float = 0.5
    samples_per_axis: int = 4
    pinch: str = "fill"
    min_component_cells: int = 0
    leaky: str = "error"


@dataclass
class MaterialSpec:
    """One material made of one or more solids of the model.

    Attributes:
        name: Material name.
        solids: Solid numbers, counted from 1, or solid names. A name stands for every solid
            that has it.
    """

    name: str
    solids: list[int | str]


@dataclass
class SetRule:
    """Rule defining a named face, edge or node set."""

    name: str
    select: dict[str, Any]
    kind: str = "face"


@dataclass
class OutputSpec:
    """Export settings.

    Attributes:
        cgns: Output file. Ending in ``.h5``, ``.hdf5`` or ``.npz`` it is a compact array file
            (``docs/FORMAT.md``); otherwise CGNS, which the next four settings describe.
        distances: Put the distances to the true surface into a compact file.
        distance_band: Cells of signed distance on each side of the surface; with more than 0,
            the distances are included.
        layout: ``"structured"``, ``"unstructured"`` or ``"both"``.
        ghost_layers: Layers of void cells added around the box.
        auto_patches: Add one face set per CAD face.
        compression: ``"none"``, or ``"gzip"`` for much smaller files that VTK and ParaView
            open more slowly.
    """

    cgns: str | None = None
    layout: str = "structured"
    ghost_layers: int = 0
    auto_patches: bool = False
    compression: str = "none"
    distances: bool = False
    distance_band: int = 0


@dataclass
class MeshJob:
    """Complete description of a meshing run."""

    input: InputSpec = field(default_factory=InputSpec)
    frame: FrameSpec = field(default_factory=FrameSpec)
    grid: GridSpec = field(default_factory=GridSpec)
    voxelize: VoxelizeSpec = field(default_factory=VoxelizeSpec)
    sets: list[SetRule] = field(default_factory=list)
    output: OutputSpec = field(default_factory=OutputSpec)
    materials: list[MaterialSpec] = field(default_factory=list)

    def validate(self) -> None:
        """Check value ranges and cross-field consistency.

        Raises:
            ValueError: With the offending key in the message.
        """
        dim = self.input.dimension
        if dim not in (2, 3):
            raise ValueError("input.dimension must be 2 or 3")
        if (self.input.path is None) == (self.input.implicit is None):
            raise ValueError("give exactly one of input.path and input.implicit")
        if self.input.implicit is not None:
            if dim != 2:
                raise ValueError("input.implicit needs input.dimension: 2")
            unit_scale(self.input.implicit.units)  # raises for an unknown unit
            if not 1 <= self.input.implicit.resolution <= limits.MAX_IMPLICIT_RESOLUTION:
                raise ValueError(
                    f"input.implicit.resolution must be 1 to {limits.MAX_IMPLICIT_RESOLUTION}"
                )
            w = self.input.implicit.window
            if len(w) != 4 or not (w[0] < w[1] and w[2] < w[3]):
                raise ValueError("input.implicit.window must be [xmin, xmax, ymin, ymax]")
        factors = self.input.scale
        if len(factors) != 3 or not all(math.isfinite(f) and f > 0 for f in factors):
            raise ValueError("input.scale must be three positive numbers")
        g = self.grid
        if g.h is None and g.n is None:
            for name in AXIS_NAMES[:dim]:
                axis = g.axes.get(name)
                if axis is None or (axis.h is None and axis.n is None):
                    raise ValueError("give grid.h or grid.n")
        for key, value in (("grid.h", g.h), ("grid.n", g.n), ("grid.min_gap", g.min_gap)):
            if value is not None and not value > 0:
                raise ValueError(f"{key} must be positive")
        for name in (*g.axes, *g.breakpoints):
            if name not in AXIS_NAMES[:dim]:
                raise ValueError(f"unknown grid axis {name!r}")
        if g.spacing not in ("fitted", "exact"):
            raise ValueError("grid.spacing must be fitted or exact")
        if g.multiple_of is not None:
            if g.spacing != "exact":
                raise ValueError("grid.multiple_of needs grid.spacing: exact")
            if g.multiple_of < 1:
                raise ValueError("grid.multiple_of must be >= 1")
        if g.spacing == "exact" and (
            any(g.breakpoints.values()) or g.refinement or any(a.segments for a in g.axes.values())
        ):
            raise ValueError(
                "exact spacing takes no fixed grid lines, segments or refinement; "
                "remove them or use fitted spacing"
            )
        v = self.voxelize
        if not 0.0 < v.threshold <= 1.0:
            raise ValueError("voxelize.threshold must be in (0, 1]")
        if not 1 <= v.samples_per_axis <= limits.MAX_SAMPLES_PER_AXIS:
            raise ValueError(
                f"voxelize.samples_per_axis must be 1 to {limits.MAX_SAMPLES_PER_AXIS}"
            )
        if v.pinch not in ("fill", "remove", "report"):
            raise ValueError("voxelize.pinch must be fill, remove or report")
        if v.leaky not in ("error", "winding"):
            raise ValueError("voxelize.leaky must be error or winding")
        materials = [material.name for material in self.materials]
        if len(set(materials)) != len(materials):
            raise ValueError("material names must be unique")
        for material in self.materials:
            if not material.name or "/" in material.name or len(material.name.encode()) > 32:
                raise ValueError(f"material name {material.name!r} must be 1-32 bytes without '/'")
            if not material.solids:
                raise ValueError(f"material {material.name!r} has no solids")
        names = [rule.name for rule in self.sets]
        if len(set(names)) != len(names):
            raise ValueError("set names must be unique")
        for rule in self.sets:
            if rule.kind not in ("face", "edge", "node"):
                raise ValueError(f"set {rule.name!r}: kind must be face, edge or node")
            # CGNS names are at most 32 bytes; "_IFace" is appended to split patches.
            if not rule.name or "/" in rule.name or len(rule.name.encode()) > 26:
                raise ValueError(f"set name {rule.name!r} must be 1-26 bytes without '/'")
        if self.output.layout not in ("structured", "unstructured", "both"):
            raise ValueError("output.layout must be structured, unstructured or both")
        if not 0 <= self.output.ghost_layers <= limits.MAX_GHOST_LAYERS:
            raise ValueError(f"output.ghost_layers must be 0 to {limits.MAX_GHOST_LAYERS}")
        if not 0 <= self.output.distance_band <= limits.MAX_DISTANCE_BAND:
            raise ValueError(f"output.distance_band must be 0 to {limits.MAX_DISTANCE_BAND}")
        if self.output.compression not in ("none", "gzip"):
            raise ValueError("output.compression must be none or gzip")


def _convert(value: Any, kind: Any, key: str) -> Any:
    origin = typing.get_origin(kind)
    args = typing.get_args(kind)
    if kind is Any:
        return value
    if origin in (types.UnionType, typing.Union):
        if value is None and type(None) in args:
            return None
        options = [a for a in args if a is not type(None)]
        # Keep an exact match, so a string stays a string in ``float | str``.
        for option in options:
            if isinstance(option, type) and type(value) is option:
                return value
        for option in options:
            try:
                return _convert(value, option, key)
            except (TypeError, ValueError):
                if len(options) == 1:
                    raise
    elif dataclasses.is_dataclass(kind):
        if isinstance(value, dict):
            hints = typing.get_type_hints(kind)
            unknown = set(value) - set(hints)
            if unknown:
                raise ValueError(f"unknown key(s) in {key or 'job'}: {sorted(unknown)}")
            kwargs = {k: _convert(v, hints[k], f"{key}.{k}".lstrip(".")) for k, v in value.items()}
            assert isinstance(kind, type)
            return kind(**kwargs)
    elif origin is list:
        if isinstance(value, list | tuple):
            return [_convert(v, args[0], f"{key}[{i}]") for i, v in enumerate(value)]
    elif origin is dict:
        if isinstance(value, dict):
            return {str(k): _convert(v, args[1], f"{key}.{k}") for k, v in value.items()}
    elif kind is float:
        # YAML reads "1e-3" (no dot) as a string.
        if isinstance(value, int | float | str) and not isinstance(value, bool):
            return float(value)
    elif isinstance(value, kind):
        return value
    raise ValueError(f"{key}: expected {kind}, got {value!r}")


def job_from_dict(data: dict[str, Any]) -> MeshJob:
    """Build and validate a :class:`MeshJob` from plain data.

    Args:
        data: Mapping with the layout of the YAML job file.

    Returns:
        The validated job.

    Raises:
        ValueError: On unknown keys, wrong types, missing keys or invalid values.
    """
    try:
        job = _convert(data, MeshJob, "")
    except TypeError as exc:
        raise ValueError(f"incomplete job: {exc}") from exc
    assert isinstance(job, MeshJob)
    job.validate()
    return job


def job_to_dict(job: MeshJob) -> dict[str, Any]:
    """Return the job as plain data that :func:`job_from_dict` accepts."""
    return dataclasses.asdict(job)


def load_job(path: Path | str) -> MeshJob:
    """Load a YAML job file. Relative paths inside it resolve against the working directory."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}: not a job mapping")
    return job_from_dict(data)


def save_job(job: MeshJob, path: Path | str) -> None:
    """Write the job as YAML."""
    text = yaml.safe_dump(job_to_dict(job), sort_keys=False)
    Path(path).write_text(text, encoding="utf-8", newline="\n")

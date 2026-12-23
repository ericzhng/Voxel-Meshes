r"""Module: voxelmesh.pipeline

Description: Run a meshing job: geometry, frame, grid, voxels, statistics.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from voxelmesh import limits
from voxelmesh.config import AXIS_NAMES, FrameSpec, MeshJob, RefinementSpec
from voxelmesh.export import write_cgns
from voxelmesh.frame import Frame
from voxelmesh.geometry.features import snap_coordinates
from voxelmesh.geometry.implicit import TAG_NAMES, implicit_loops
from voxelmesh.geometry.model import TriSurface
from voxelmesh.geometry.region import PolyRegion
from voxelmesh.geometry.section import region_from_planar_surface, slice_surface
from voxelmesh.geometry.validate import check_surface, require_closed
from voxelmesh.grid import RectilinearGrid, build_grid
from voxelmesh.grid.refinement import Zone
from voxelmesh.grid.suggest import suggest_size as _suggest_size
from voxelmesh.io import load_surface
from voxelmesh.io.cad import SUFFIXES as CAD_SUFFIXES
from voxelmesh.io.cad import read_cad_face
from voxelmesh.mesh.pinch import resolve_pinches
from voxelmesh.mesh.topology import drop_small_components
from voxelmesh.mesh.voxel_mesh import VoxelMesh
from voxelmesh.sets import NamedSet, resolve_sets
from voxelmesh.stats import mesh_statistics
from voxelmesh.units import unit_scale
from voxelmesh.voxelize import fraction_3d
from voxelmesh.voxelize.fraction2d import fraction_2d
from voxelmesh.voxelize.winding import fraction_winding

_log = logging.getLogger(__name__)

CELL_BUDGET = limits.MAX_CELLS
# Round-off allowance so a cell that is exactly at the threshold is kept.
_KEEP_TOLERANCE = 1e-6

Progress = Callable[[float, str], None]
Geometry = TriSurface | PolyRegion


@dataclass(frozen=True)
class MeshResult:
    """Outcome of :func:`run`.

    Attributes:
        job: The job that was run.
        geometry: Input geometry in global coordinates.
        mesh: The voxel mesh.
        statistics: See :func:`voxelmesh.stats.mesh_statistics`; ``patches`` maps set names to
            their sizes.
        sets: Resolved named sets.
    """

    job: MeshJob
    geometry: Geometry
    mesh: VoxelMesh
    statistics: dict[str, Any]
    sets: list[NamedSet]


def _implicit_region(job: MeshJob) -> PolyRegion:
    """Region of ``input.implicit``; ``x, y`` are the local coordinates of the 2D frame."""
    spec = job.input.implicit
    assert spec is not None
    resolution = spec.resolution
    scale = unit_scale(spec.units)
    if job.grid.h:
        # Sample at least four times finer than the voxels.
        longest = scale * max(spec.window[1] - spec.window[0], spec.window[3] - spec.window[2])
        resolution = max(resolution, min(int(4 * longest / job.grid.h), 4000))
    points, segments, tags = implicit_loops(spec.f, spec.window, resolution)
    points = points * scale
    frame = Frame.from_line(job.frame.direction, job.frame.normal)
    return PolyRegion(frame.to_global(points), segments, tags, frame.axes[2], dict(TAG_NAMES))


def load_geometry(job: MeshJob, check: bool = True) -> Geometry:
    """Load the geometry of a job in global coordinates (m).

    Args:
        job: Validated job; its input, and for implicit regions also frame and grid size, are used.
        check: Require a 3D surface to be closed and consistently oriented. If false, it is
            returned as read and :func:`run` does the check.

    Returns:
        A closed surface in 3D, or a planar region in 2D.

    Raises:
        ValueError: If the geometry is invalid for the requested dimension.
    """
    spec = job.input
    if spec.implicit is not None:
        return _implicit_region(job)
    assert spec.path is not None
    limits.check_file_size(spec.path)
    factors = np.asarray(spec.scale, dtype=np.float64)
    is_cad = Path(spec.path).suffix.lower() in CAD_SUFFIXES
    if spec.dimension == 2 and spec.slice is None and is_cad:
        region = read_cad_face(
            spec.path, spec.cad_face, spec.units, spec.chord_tolerance, tuple(job.frame.normal)
        )
        return region.scaled(factors) if np.any(factors != 1.0) else region
    surface = load_surface(spec.path, spec.units, spec.chord_tolerance)
    if np.any(factors != 1.0):
        surface = surface.scaled(factors)
    if spec.dimension == 3:
        if not check:
            return surface
        if job.voxelize.leaky == "winding":
            report = check_surface(surface)
            if not report.watertight:
                if not report.oriented:
                    raise ValueError("the winding fallback needs a consistently oriented surface")
                _log.warning("%d open edge(s): using the winding number", report.open_edges)
                return surface
        return require_closed(surface)
    if spec.slice is not None:
        return slice_surface(require_closed(surface), spec.slice.point, spec.slice.normal)
    return region_from_planar_surface(surface, job.frame.normal)


def make_frame(spec: FrameSpec, geometry: Geometry) -> Frame:
    """Build the frame of a job; in 2D the geometry supplies the mesh plane."""
    if isinstance(geometry, TriSurface):
        return Frame.from_surface(spec.normal, spec.direction)
    return Frame.from_line(spec.direction, geometry.normal, geometry.vertices[0])


def _face_boxes(
    geometry: Geometry, ids: list[int], frame: Frame
) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
    boxes = []
    for tag in ids:
        points = frame.to_local(geometry.tag_points(tag))
        if not len(points):
            raise ValueError(f"refinement: no CAD face with id {tag}")
        boxes.append((points.min(axis=0), points.max(axis=0)))
    return boxes


def refinement_zones(
    specs: list[RefinementSpec], geometry: Geometry, frame: Frame, dimension: int
) -> dict[int, list[Zone]]:
    """Project refinement zones onto the grid axes."""
    zones: dict[int, list[Zone]] = {a: [] for a in range(dimension)}
    for spec in specs:
        if not (spec.h_min > 0 and 0 <= spec.d_min <= max(spec.d_min, spec.d_max)):
            raise ValueError("refinement needs h_min > 0 and 0 <= d_min")
        near = spec.near
        boxes: list[tuple[Any, Any]] = []
        axes = range(dimension)
        if set(near) == {"box"}:
            boxes = [(near["box"][0], near["box"][1])]
        elif set(near) == {"cad_faces"}:
            boxes = list(_face_boxes(geometry, list(near["cad_faces"]), frame))
        elif set(near) == {"plane"}:
            axis = AXIS_NAMES[:dimension].index(near["plane"]["axis"])
            position = [float(near["plane"]["coordinate"])] * dimension
            boxes, axes = [(position, position)], range(axis, axis + 1)
        else:
            raise ValueError(f"refinement.near must be box, plane or cad_faces, got {near}")
        for low, high in boxes:
            for a in axes:
                zones[a].append(
                    Zone(float(low[a]), float(high[a]), spec.h_min, spec.d_min, spec.d_max)
                )
    return zones


def make_grid(
    job: MeshJob,
    geometry: Geometry,
    frame: Frame,
    cell_budget: int | None = CELL_BUDGET,
) -> RectilinearGrid:
    """Build the grid of a job from the geometry extent in the frame."""
    local = frame.to_local(geometry.vertices)
    zones = refinement_zones(job.grid.refinement, geometry, frame, frame.dimension)
    snap = job.grid.auto_snap and job.grid.spacing == "fitted"
    return build_grid(
        list(local.min(axis=0)),
        list(local.max(axis=0)),
        job.grid,
        snapped=snap_coordinates(geometry, local) if snap else None,
        zones=zones,
        cell_budget=cell_budget,
    )


def suggest_size(job: MeshJob, geometry: Geometry) -> float | None:
    """Largest cell size up to the job's that puts every flat face on a grid line.

    Args:
        job: Validated job; its frame and global size (or cell count) are used.
        geometry: Its geometry.

    Returns:
        The size (m), or ``None`` if the faces share no usable measure or no size is given.
    """
    frame = make_frame(job.frame, geometry)
    local = frame.to_local(geometry.vertices)
    low, extent = local.min(axis=0), float(np.max(np.ptp(local, axis=0)))
    h = job.grid.h or (extent / job.grid.n if job.grid.n else None)
    if h is None:
        return None
    faces = snap_coordinates(geometry, local)
    return _suggest_size([float(v) for v in low], faces, h, extent)


def classify(
    job: MeshJob, grid: RectilinearGrid, frame: Frame, fraction: NDArray[np.float32]
) -> VoxelMesh:
    """Apply the keep rule, pinch cleanup and island removal."""
    settings = job.voxelize
    keep = fraction >= settings.threshold - _KEEP_TOLERANCE
    keep, added = resolve_pinches(keep, fraction, settings.pinch)
    keep = drop_small_components(keep, settings.min_component_cells)
    # Filling or removing goes on until no contact is left, and dropping whole components
    # cannot make a new one.
    pinches = None if settings.pinch == "report" else 0
    return VoxelMesh(grid, frame, fraction, keep, added & keep, pinches)


def _fractions(
    job: MeshJob, grid: RectilinearGrid, geometry: Geometry, local: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.int64], float, NDArray[np.float32]]:
    """Boundary pieces, their tags, the reference volume or area, and the cell fractions."""
    if isinstance(geometry, TriSurface):
        x, y, z = grid.nodes
        k = job.voxelize.samples_per_axis
        leaky = job.voxelize.leaky == "winding" and not check_surface(geometry).watertight
        kernel = fraction_winding if leaky else fraction_3d
        fraction = kernel(local, geometry.triangles, x, y, z, k=k)
        reference = geometry.exact_volume or geometry.volume()
        return local[geometry.triangles], geometry.face_tag, reference, fraction
    x, y = grid.nodes
    fraction = fraction_2d(local, geometry.segments, x, y)
    reference = geometry.exact_area or geometry.area()
    return local[geometry.segments], geometry.edge_tag, reference, fraction


def run(
    job: MeshJob,
    geometry: Geometry | None = None,
    cell_budget: int | None = CELL_BUDGET,
    progress: Progress | None = None,
) -> MeshResult:
    """Mesh a job.

    Args:
        job: Validated job.
        geometry: Already loaded geometry, to skip reading the file again.
        cell_budget: Maximum number of cells in the grid box.
        progress: Called with a fraction in ``[0, 1]`` and a stage name.

    Returns:
        The result. Nothing is written; see :func:`export`.

    Raises:
        ValueError: For invalid geometry or settings.
    """

    def report(value: float, stage: str) -> None:
        _log.info("%s", stage)
        if progress is not None:
            progress(value, stage)

    job.validate()
    report(0.0, "loading geometry")
    geometry = geometry if geometry is not None else load_geometry(job)
    if isinstance(geometry, TriSurface) and job.voxelize.leaky != "winding":
        geometry = require_closed(geometry)
    if isinstance(geometry, TriSurface) != (job.input.dimension == 3):
        raise ValueError("geometry does not match input.dimension")
    frame = make_frame(job.frame, geometry)
    report(0.15, "building grid")
    grid = make_grid(job, geometry, frame, cell_budget)
    report(0.25, f"computing inside fractions of {grid.n_cells} cells")
    local = frame.to_local(geometry.vertices)
    pieces, tags, reference, fraction = _fractions(job, grid, geometry, local)
    report(0.8, "classifying cells")
    mesh = classify(job, grid, frame, fraction)
    report(0.85, "resolving named sets")
    sets = resolve_sets(
        job.sets,
        mesh,
        pieces,
        tags,
        geometry.tag_names,
        job.output.auto_patches,
    )
    report(0.9, "collecting statistics")
    statistics = mesh_statistics(mesh, reference)
    statistics["patches"] = {s.name: len(s.ids) for s in sets}
    report(1.0, "done")
    return MeshResult(job, geometry, mesh, statistics, sets)


def update_sets(result: MeshResult, job: MeshJob) -> MeshResult:
    """Re-evaluate the named sets of a finished run without remeshing.

    Args:
        result: A finished run.
        job: Job whose ``sets`` and ``output`` replace those of the result.

    Returns:
        A new result with the same mesh.
    """
    job.validate()
    geometry = result.geometry
    local = result.mesh.frame.to_local(geometry.vertices)
    if isinstance(geometry, TriSurface):
        pieces, tags = local[geometry.triangles], geometry.face_tag
    else:
        pieces, tags = local[geometry.segments], geometry.edge_tag
    sets = resolve_sets(
        job.sets, result.mesh, pieces, tags, geometry.tag_names, job.output.auto_patches
    )
    statistics = {**result.statistics, "patches": {s.name: len(s.ids) for s in sets}}
    return replace(result, job=job, sets=sets, statistics=statistics)


def export(result: MeshResult, path: str | None = None) -> str:
    """Write the CGNS file of a result.

    Args:
        result: A finished run.
        path: Output file; defaults to ``job.output.cgns``.

    Returns:
        The path written.

    Raises:
        ValueError: If no output path is known.
    """
    output = result.job.output
    target = path or output.cgns
    if not target:
        raise ValueError("no output file: set output.cgns or pass a path")
    write_cgns(
        target,
        result.mesh,
        output.layout,
        output.ghost_layers,
        result.sets,
        output.compression,
    )
    return target

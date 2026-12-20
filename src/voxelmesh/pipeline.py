r"""Module: voxelmesh.pipeline

Description: Run a meshing job: geometry, frame, grid, voxels, statistics.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from voxelmesh.config import AXIS_NAMES, FrameSpec, InputSpec, MeshJob, RefinementSpec
from voxelmesh.export import write_cgns
from voxelmesh.frame import Frame
from voxelmesh.geometry.model import TriSurface
from voxelmesh.geometry.validate import require_closed
from voxelmesh.grid import RectilinearGrid, build_grid
from voxelmesh.grid.refinement import Zone
from voxelmesh.io import load_surface
from voxelmesh.mesh.pinch import resolve_pinches
from voxelmesh.mesh.topology import drop_small_components
from voxelmesh.mesh.voxel_mesh import VoxelMesh
from voxelmesh.sets import NamedSet, resolve_sets
from voxelmesh.stats import mesh_statistics
from voxelmesh.voxelize import fraction_3d

_log = logging.getLogger(__name__)

CELL_BUDGET = 20_000_000
# Round-off allowance so a cell that is exactly at the threshold is kept.
_KEEP_TOLERANCE = 1e-6

Progress = Callable[[float, str], None]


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
    geometry: TriSurface
    mesh: VoxelMesh
    statistics: dict[str, Any]
    sets: list[NamedSet]


def load_geometry(spec: InputSpec) -> TriSurface:
    """Load the 3D geometry of a job in global coordinates (m)."""
    if spec.dimension != 3 or spec.path is None:
        raise ValueError("only 3D file input is supported")
    return require_closed(load_surface(spec.path, spec.units))


def make_frame(spec: FrameSpec) -> Frame:
    """Build the 3D frame of a job."""
    return Frame.from_surface(spec.normal, spec.direction)


def _face_boxes(
    geometry: TriSurface, ids: list[int], frame: Frame
) -> list[tuple[NDArray[np.float64], NDArray[np.float64]]]:
    boxes = []
    for tag in ids:
        rows = geometry.face_tag == tag
        if not rows.any():
            raise ValueError(f"refinement: no CAD face with id {tag}")
        points = frame.to_local(geometry.corners[rows].reshape(-1, 3))
        boxes.append((points.min(axis=0), points.max(axis=0)))
    return boxes


def refinement_zones(
    specs: list[RefinementSpec], geometry: TriSurface, frame: Frame, dimension: int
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
    geometry: TriSurface,
    frame: Frame,
    cell_budget: int | None = CELL_BUDGET,
) -> RectilinearGrid:
    """Build the grid of a job from the geometry extent in the frame."""
    local = frame.to_local(geometry.vertices)
    zones = refinement_zones(job.grid.refinement, geometry, frame, frame.dimension)
    return build_grid(
        list(local.min(axis=0)),
        list(local.max(axis=0)),
        job.grid,
        zones=zones,
        cell_budget=cell_budget,
    )


def classify(
    job: MeshJob, grid: RectilinearGrid, frame: Frame, fraction: NDArray[np.float32]
) -> VoxelMesh:
    """Apply the keep rule, pinch cleanup and island removal."""
    settings = job.voxelize
    keep = fraction >= settings.threshold - _KEEP_TOLERANCE
    keep, added = resolve_pinches(keep, fraction, settings.pinch)
    keep = drop_small_components(keep, settings.min_component_cells)
    return VoxelMesh(grid, frame, fraction, keep, added & keep)


def run(
    job: MeshJob,
    geometry: TriSurface | None = None,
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
    geometry = geometry if geometry is not None else load_geometry(job.input)
    frame = make_frame(job.frame)
    report(0.15, "building grid")
    grid = make_grid(job, geometry, frame, cell_budget)
    report(0.25, f"computing inside fractions of {grid.n_cells} cells")
    local = frame.to_local(geometry.vertices)
    x, y, z = grid.nodes
    fraction = fraction_3d(local, geometry.triangles, x, y, z, k=job.voxelize.samples_per_axis)
    report(0.8, "classifying cells")
    mesh = classify(job, grid, frame, fraction)
    report(0.85, "resolving named sets")
    sets = resolve_sets(
        job.sets,
        mesh,
        local[geometry.triangles],
        geometry.face_tag,
        geometry.tag_names,
        job.output.auto_patches,
    )
    report(0.9, "collecting statistics")
    reference = geometry.exact_volume or geometry.volume()
    statistics = mesh_statistics(mesh, reference)
    statistics["patches"] = {s.name: len(s.ids) for s in sets}
    report(1.0, "done")
    return MeshResult(job, geometry, mesh, statistics, sets)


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
    write_cgns(target, result.mesh, output.layout, output.ghost_layers, result.sets)
    return target

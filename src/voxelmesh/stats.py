r"""Module: voxelmesh.stats

Description: Mesh statistics.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from voxelmesh.mesh.pinch import count_pinches
from voxelmesh.mesh.thin import thin_cells
from voxelmesh.mesh.topology import count_components, interface_faces
from voxelmesh.mesh.voxel_mesh import VoxelMesh


def _max_aspect(mask: NDArray[np.bool_], sizes: list[NDArray[np.float64]]) -> float:
    """Largest ratio of edge lengths over the kept cells, one slab of the first axis at a time."""
    rest = sizes[1:]
    largest, smallest = rest[0], rest[0]
    for s in rest[1:]:
        largest = np.maximum.outer(largest, s)
        smallest = np.minimum.outer(smallest, s)
    aspect = 0.0
    for i, first in enumerate(sizes[0]):
        ratio = np.maximum(largest, first) / np.minimum(smallest, first)
        aspect = max(aspect, float(np.max(ratio, where=mask[i], initial=0.0)))
    return aspect


def mesh_statistics(
    mesh: VoxelMesh,
    geometry_volume: float | None = None,
    material_volumes: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Summarize a mesh.

    Args:
        mesh: The voxel mesh.
        geometry_volume: Reference volume (m^3), or area (m^2) in 2D.
        material_volumes: Reference volume of each material, for a mesh with materials.

    Returns:
        Plain data: counts, grid shape, volumes, cell sizes, aspect ratio, grading, components
        and remaining pinches; with materials, ``materials`` lists each one's cells and volume.
    """
    grid = mesh.grid
    sizes = [grid.sizes(a) for a in range(grid.dimension)]
    used = [
        np.flatnonzero(mesh.cell_mask.any(axis=tuple(b for b in range(grid.dimension) if b != a)))
        for a in range(grid.dimension)
    ]
    aspect = _max_aspect(mesh.cell_mask, sizes)
    grading = [
        float(max(np.max(s[1:] / s[:-1]), np.max(s[:-1] / s[1:]))) if len(s) > 1 else 1.0
        for s in sizes
    ]
    volume = mesh.volume()
    stats: dict[str, Any] = {
        "grid_shape": list(grid.shape),
        "box_cells": grid.n_cells,
        "cells": mesh.n_cells,
        "active_range": [[int(u[0]), int(u[-1]) + 1] if len(u) else [0, 0] for u in used],
        "nodes": int(np.count_nonzero(mesh.node_mask())),
        "boundary_faces": len(mesh.boundary_faces),
        "pinch_filled": int(np.count_nonzero(mesh.pinch_filled)),
        "pinches_remaining": count_pinches(mesh.cell_mask)
        if mesh.pinches is None
        else mesh.pinches,
        "components": count_components(mesh.cell_mask)[1],
        "thin_cells": int(np.count_nonzero(thin_cells(mesh.cell_mask))),
        "volume": volume,
        "cell_size_min": [float(np.min(s)) for s in sizes],
        "cell_size_max": [float(np.max(s)) for s in sizes],
        "max_aspect_ratio": aspect,
        "max_grading": grading,
    }
    if geometry_volume:
        stats["geometry_volume"] = geometry_volume
        stats["volume_error_percent"] = 100.0 * (volume - geometry_volume) / geometry_volume
    if mesh.material is not None:
        counts, volumes = mesh.material_totals()
        table = []
        for index, name in enumerate(mesh.material_names):
            row: dict[str, Any] = {
                "id": index + 1,
                "name": name,
                "cells": int(counts[index]),
                "volume": float(volumes[index]),
            }
            reference = material_volumes[index] if material_volumes else 0.0
            if reference > 0:
                row["geometry_volume"] = reference
                row["volume_error_percent"] = 100.0 * (row["volume"] - reference) / reference
            table.append(row)
        stats["materials"] = table
        stats["interface_faces"] = len(interface_faces(mesh.material))
    return stats

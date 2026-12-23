r"""Module: voxelmesh.mesh.voxel_mesh

Description: Voxel mesh: masks over the full grid box.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from dataclasses import dataclass
from functools import cached_property
from itertools import product

import numpy as np
from numpy.typing import NDArray

from voxelmesh.frame import Frame
from voxelmesh.grid import RectilinearGrid
from voxelmesh.mesh.topology import BoundaryFaces, boundary_faces

# CGNS QUAD_4 / HEXA_8 corner order: counter-clockwise bottom face, then the top face.
_QUAD = ((0, 0), (1, 0), (1, 1), (0, 1))
CORNERS = {2: _QUAD, 3: tuple((*q, k) for k, q in product((0, 1), _QUAD))}


@dataclass(frozen=True)
class VoxelMesh:
    """Voxels of a rectilinear grid selected by masks.

    Attributes:
        grid: Full grid box in local coordinates.
        frame: Orientation of the grid.
        fraction: Inside fraction per cell, shape ``grid.shape``.
        cell_mask: True for kept cells.
        pinch_filled: True for cells added to remove edge or corner contacts.
        pinches: Edge or corner contacts that are left, if already known; else ``None``.

    The masks must not be changed after the mesh is made: ``boundary_faces`` is kept.
    """

    grid: RectilinearGrid
    frame: Frame
    fraction: NDArray[np.float32]
    cell_mask: NDArray[np.bool_]
    pinch_filled: NDArray[np.bool_]
    pinches: int | None = None

    @property
    def dimension(self) -> int:
        """2 or 3."""
        return self.grid.dimension

    @property
    def n_cells(self) -> int:
        """Number of kept cells."""
        return int(np.count_nonzero(self.cell_mask))

    def node_mask(self) -> NDArray[np.bool_]:
        """Nodes used by at least one kept cell, shape ``grid.shape + 1``."""
        mask = np.zeros(tuple(n + 1 for n in self.grid.shape), dtype=bool)
        for corner in CORNERS[self.dimension]:
            index = tuple(slice(o, o + n) for o, n in zip(corner, self.grid.shape, strict=True))
            mask[index] |= self.cell_mask
        return mask

    def cell_volumes(self) -> NDArray[np.float64]:
        """Volume (area in 2D) of every cell of the box."""
        volume = self.grid.sizes(0)
        for axis in range(1, self.dimension):
            volume = np.multiply.outer(volume, self.grid.sizes(axis))
        return np.asarray(volume, dtype=np.float64)

    @cached_property
    def boundary_faces(self) -> BoundaryFaces:
        """Faces between a kept cell and a void cell or the outside; computed once."""
        return boundary_faces(self.cell_mask)

    def volume(self) -> float:
        """Total volume (area in 2D) of the kept cells."""
        # One slab of the first axis at a time, without an array of all cell volumes.
        first, *rest = (self.grid.sizes(a) for a in range(self.dimension))
        total = 0.0
        for size, slab in zip(first, self.cell_mask, strict=True):
            for other in reversed(rest):
                slab = slab @ other
            total += float(size * slab)
        return total

    def node_points(self, ijk: NDArray[np.int64]) -> NDArray[np.float64]:
        """Global coordinates ``(N, 3)`` of the nodes with indices ``(N, dimension)``."""
        local = np.stack([self.grid.nodes[a][ijk[:, a]] for a in range(self.dimension)], axis=1)
        return self.frame.to_global(local)

    def unstructured(self) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
        """Compact element view of the kept cells.

        Returns:
            Global node coordinates ``(N, 3)``, connectivity ``(C, 4)`` or ``(C, 8)`` in CGNS
            order, and the grid index ``(C, dimension)`` of each cell.
        """
        used = self.node_mask()
        ids = np.full(used.shape, -1, dtype=np.int64)
        ids[used] = np.arange(np.count_nonzero(used))
        cells = np.argwhere(self.cell_mask)
        connectivity = np.stack(
            [ids[tuple((cells + corner).T)] for corner in CORNERS[self.dimension]], axis=1
        )
        return self.node_points(np.argwhere(used)), connectivity, cells

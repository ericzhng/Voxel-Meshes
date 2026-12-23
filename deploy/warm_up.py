r"""Module: deploy.warm_up

Description: Compile the Numba kernels while the container image is built.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import numpy as np

from voxelmesh import compiled
from voxelmesh.geometry import shapes
from voxelmesh.mesh.pinch import resolve_pinches
from voxelmesh.mesh.thin import thin_cells
from voxelmesh.mesh.topology import boundary_faces
from voxelmesh.voxelize import fraction_3d
from voxelmesh.voxelize.distance import surface_distances


def main() -> None:
    """Call every compiled kernel once on a tiny mesh.

    Raises:
        RuntimeError: If the compiled kernels cannot be loaded.
    """
    if compiled.kernels() is None:
        raise RuntimeError("the compiled kernels are not available")
    torus = shapes.torus(1.0, 0.35, 24)
    nodes = np.linspace(-1.5, 1.5, 13)
    fraction = fraction_3d(torus.vertices, torus.triangles, nodes, nodes, nodes, 2)
    mask, _ = resolve_pinches(fraction >= 0.5, fraction)
    thin_cells(mask)
    boundary_faces(mask)
    tags = [np.zeros(len(torus.triangles), np.int64)]
    surface_distances(torus.vertices, [torus.triangles], tags, [1], [nodes] * 3, band=1)


if __name__ == "__main__":
    main()

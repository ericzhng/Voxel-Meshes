r"""Module: voxelmesh.mesh.thin

Description: Cells where the part is too thin for a central difference.

A central difference along an axis needs a kept neighbour on both sides. A cell in a row of
fewer than three kept cells along some axis lies where no cell of that row has both.

Example:
    >>> import numpy as np
    >>> from voxelmesh.mesh.thin import thin_cells
    >>> int(thin_cells(np.ones((5, 2), bool)).sum())
    10

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import numpy as np
from numpy.typing import NDArray

from voxelmesh import compiled

LEAST = 3


def thin_cells(mask: NDArray[np.bool_], least: int = LEAST) -> NDArray[np.bool_]:
    """Kept cells in a run of fewer than ``least`` kept cells along any axis.

    Args:
        mask: Kept cells, 2D or 3D.
        least: Cells a run needs.

    Returns:
        Mask of the thin cells, same shape.
    """
    fast = compiled.kernels()
    if fast is not None:
        found: NDArray[np.bool_] = fast.thin_cells(mask, least)
        return found
    thin = np.zeros_like(mask)
    for axis in range(mask.ndim):
        rows = np.moveaxis(mask, axis, 0)
        covered = np.zeros_like(rows)
        if len(rows) >= least:
            # Starts of windows of ``least`` kept cells; each covers ``least`` cells.
            full = rows[: len(rows) - least + 1].copy()
            for k in range(1, least):
                full &= rows[k : len(rows) - least + 1 + k]
            for k in range(least):
                covered[k : k + len(full)] |= full
        thin |= mask & ~np.moveaxis(covered, 0, axis)
    return thin

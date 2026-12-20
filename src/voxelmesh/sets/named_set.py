r"""Module: voxelmesh.sets.named_set

Description: A resolved named set.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class NamedSet:
    """Entities picked by a rule.

    Attributes:
        name: Patch name, used in the CGNS file.
        kind: ``"face"`` (edges in 2D), ``"edge"`` (3D) or ``"node"``.
        ids: For faces, rows of :func:`~voxelmesh.mesh.topology.boundary_faces`; for edges, rows
            of :func:`~voxelmesh.mesh.topology.face_edges`; for nodes, C-order linear indices into
            the node grid. All are 0-based.
    """

    name: str
    kind: str
    ids: NDArray[np.int64]

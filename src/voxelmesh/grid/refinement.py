r"""Module: voxelmesh.grid.refinement

Description: Distance-based refinement zones projected onto the axes.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class Zone:
    """A refinement zone projected onto one axis.

    Attributes:
        low: Lower end of the refining entity (local m).
        high: Upper end (local m).
        h_min: Cell size within ``d_min`` of the entity (m).
        d_min: Inner distance (m).
        d_max: Distance (m) from which the background size applies.
    """

    low: float
    high: float
    h_min: float
    d_min: float
    d_max: float


def target_size(x: NDArray[np.float64], h: float, zones: Sequence[Zone]) -> NDArray[np.float64]:
    """Target cell size (m) at local coordinates ``x``: linear blend from ``h_min`` to ``h``."""
    size = np.full(x.shape, h, dtype=np.float64)
    for zone in zones:
        distance = np.maximum(np.maximum(zone.low - x, x - zone.high), 0.0)
        ramp = max(zone.d_max - zone.d_min, 1e-300)
        weight = np.clip((distance - zone.d_min) / ramp, 0.0, 1.0)
        size = np.minimum(size, zone.h_min + weight * (h - zone.h_min))
    return size

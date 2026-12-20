r"""Module: voxelmesh.grid.breakpoints

Description: Forced node coordinates on one axis.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import logging
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

_log = logging.getLogger(__name__)


def merge_breakpoints(
    low: float,
    high: float,
    user: Sequence[float] = (),
    snapped: Sequence[float] = (),
    min_gap: float = 0.0,
) -> NDArray[np.float64]:
    """Combine the bounds, user partitions and snapped features of one axis.

    Priority is bounds, then user values, then snapped values: a lower-priority point closer than
    ``min_gap`` to an accepted one is dropped with a warning.

    Args:
        low: Lower bound of the geometry (m).
        high: Upper bound (m).
        user: User partition coordinates (m).
        snapped: Coordinates of axis-perpendicular features (m).
        min_gap: Smallest allowed segment length (m).

    Returns:
        Strictly increasing coordinates starting at ``low`` and ending at ``high``.

    Raises:
        ValueError: If the bounds are not finite and increasing.
    """
    if not (np.isfinite(low) and np.isfinite(high) and high > low):
        raise ValueError(f"invalid axis bounds [{low}, {high}]")
    exact = 1e-9 * (high - low)
    gap = max(min_gap, exact)
    accepted = [float(low), float(high)]
    for source, values in (("user", user), ("snapped", snapped)):
        for value in sorted(float(v) for v in values):
            if not low - gap < value < high + gap:
                if source == "user":
                    _log.warning("breakpoint %g is outside [%g, %g]; ignored", value, low, high)
                continue
            nearest = min(accepted, key=lambda a: abs(a - value))
            if abs(nearest - value) >= gap:
                accepted.append(value)
            elif abs(nearest - value) > exact:
                _log.warning("%s breakpoint %g merged into %g", source, value, nearest)
    return np.array(sorted(accepted), dtype=np.float64)

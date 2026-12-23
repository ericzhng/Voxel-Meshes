r"""Module: voxelmesh.grid.spacing

Description: Node distributions within one segment.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import math
from collections.abc import Callable
from typing import cast

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

Field = Callable[[NDArray[np.float64]], NDArray[np.float64]]
_MAX_CELLS = 1_000_000


def _cell_count(value: float) -> int:
    """Ceiling that ignores round-off (``1.0 / 0.1`` gives 10, not 11)."""
    n = max(1, math.ceil(value * (1.0 - 1e-9)))
    if n > _MAX_CELLS:
        raise ValueError(f"segment needs {n} cells; the limit is {_MAX_CELLS}")
    return n


def uniform(length: float, h: float | None = None, n: int | None = None) -> NDArray[np.float64]:
    """Equally spaced nodes on ``[0, length]`` with ``n`` cells, or cells no larger than ``h``."""
    if n is None:
        if h is None or not h > 0:
            raise ValueError("uniform spacing needs a positive h or n")
        n = _cell_count(length / h)
    return np.linspace(0.0, length, n + 1)


def _tanh_nodes(n: int, ds0: float, ds1: float) -> NDArray[np.float64]:
    """Vinokur two-sided stretching on [0, 1] with end slopes ``n ds0`` and ``n ds1``."""
    s0, s1 = 1.0 / (n * ds0), 1.0 / (n * ds1)
    a, b = math.sqrt(s0 / s1), math.sqrt(s0 * s1)
    t = np.linspace(0.0, 1.0, n + 1)
    if b > 1.0 + 1e-6:
        delta = cast(float, brentq(lambda d: math.sinh(d) / d - b, 1e-6, 700.0))
        u = 0.5 * (1.0 + np.tanh(delta * (t - 0.5)) / math.tanh(delta / 2))
    elif b < 1.0 - 1e-6:
        delta = cast(float, brentq(lambda d: math.sin(d) / d - b, 1e-6, math.pi - 1e-9))
        u = 0.5 * (1.0 + np.tan(delta * (t - 0.5)) / math.tan(delta / 2))
    else:
        u = t
    s = np.asarray(u / (a + (1.0 - a) * u), dtype=np.float64)
    s[0], s[-1] = 0.0, 1.0
    return s


def _matched_nodes(n: int, ds0: float, ds1: float) -> NDArray[np.float64]:
    """Tanh nodes whose first and last cells equal ``ds0``/``ds1`` when that is attainable."""
    target0, target1 = ds0, ds1
    nodes = _tanh_nodes(n, target0, target1)
    for _ in range(60):
        first, last = float(nodes[1] - nodes[0]), float(nodes[-1] - nodes[-2])
        if not (first > 0 and last > 0):
            break
        if max(abs(first / ds0 - 1.0), abs(last / ds1 - 1.0)) < 1e-8:
            break
        target0 *= math.sqrt(ds0 / first)
        target1 *= math.sqrt(ds1 / last)
        try:
            nodes = _tanh_nodes(n, target0, target1)
        except ValueError:  # no root for extreme slopes
            break
    return nodes


def end_spacing(
    length: float,
    start: float,
    end: float,
    growth_max: float = 1.2,
    h_max: float | None = None,
    n: int | None = None,
) -> NDArray[np.float64]:
    """Two-sided tanh stretching with prescribed first and last cell sizes.

    Args:
        length: Segment length (m).
        start: First cell size (m).
        end: Last cell size (m).
        growth_max: Largest ratio of neighbouring cells, used to choose ``n``.
        h_max: Largest cell size (m), used to choose ``n``.
        n: Fixed cell count; skips the search.

    Returns:
        Nodes on ``[0, length]``.

    Raises:
        ValueError: For non-positive sizes or if no cell count satisfies the limits.
    """
    if not (start > 0 and end > 0 and growth_max > 1.0):
        raise ValueError("end_spacing needs start > 0, end > 0 and growth_max > 1")
    ds0, ds1 = start / length, end / length
    limit = math.inf if h_max is None else h_max / length

    def nodes_for(count: int) -> NDArray[np.float64]:
        if count == 1:
            return np.array([0.0, 1.0])
        return _matched_nodes(count, ds0, ds1)

    def acceptable(count: int) -> bool:
        d = np.diff(nodes_for(count))
        if not np.all(d > 0):
            return False
        ratio = d[1:] / d[:-1]
        growth = max(np.max(ratio), 1 / np.min(ratio)) if ratio.size else 1.0
        return bool(
            np.max(d) <= limit * (1 + 1e-9)
            and d[0] <= ds0 * 1.05
            and d[-1] <= ds1 * 1.05
            and growth <= growth_max * (1 + 1e-6)
        )

    if n is None:
        low = 0 if limit == math.inf else _cell_count(1.0 / limit) - 1
        high = low + 1
        while not acceptable(high):
            low, high = high, high * 2
            if high > 100_000:
                raise ValueError(
                    f"cannot fit cells from {start:g} to {end:g} into a segment of {length:g}"
                )
        while high - low > 1:
            mid = (low + high) // 2
            low, high = (low, mid) if acceptable(mid) else (mid, high)
        n = high
    return nodes_for(n) * length


def equidistribute(
    length: float,
    size: Field,
    n: int | None = None,
    samples: int = 4001,
) -> NDArray[np.float64]:
    """Place nodes so each cell size follows a size field.

    Args:
        length: Segment length (m).
        size: Target size (m) at positions ``(samples,)`` given as fractions of the segment.
        n: Cell count; if omitted, the smallest count with cells no larger than the target.
        samples: Quadrature points.

    Returns:
        Nodes on ``[0, length]``.

    Raises:
        ValueError: If the size field is not finite and positive.
    """
    s = np.linspace(0.0, 1.0, samples)
    h = np.asarray(size(s), dtype=np.float64)
    if not (np.all(np.isfinite(h)) and np.all(h > 0)):
        raise ValueError("size function must be finite and > 0 on the segment")
    density = length / h
    total = np.concatenate([[0.0], np.cumsum(0.5 * (density[1:] + density[:-1]) * np.diff(s))])
    if n is None:
        n = _cell_count(float(total[-1]))
    nodes = np.interp(np.linspace(0.0, total[-1], n + 1), total, s) * length
    nodes[0], nodes[-1] = 0.0, length
    return np.asarray(nodes, dtype=np.float64)

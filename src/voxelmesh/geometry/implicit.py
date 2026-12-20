r"""Module: voxelmesh.geometry.implicit

Description: Regions ``f(x, y) <= 0`` as polygons.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from voxelmesh.expr import compile_expression

CURVE_TAG = 1
TAG_NAMES = {1: "curve", 2: "window_xmin", 3: "window_xmax", 4: "window_ymin", 5: "window_ymax"}


def implicit_loops(
    text: str, window: Sequence[float], resolution: int = 512
) -> tuple[NDArray[np.float64], NDArray[np.int64], NDArray[np.int64]]:
    """Trace the boundary of ``{f <= 0}`` inside a window by marching squares.

    Args:
        text: Expression in ``x`` and ``y`` (m).
        window: ``[xmin, xmax, ymin, ymax]`` (m).
        resolution: Samples along the longer window side.

    Returns:
        Points ``(P, 2)`` refined by bisection, segments ``(S, 2)`` with the region on the left,
        and a tag per segment (the curve, or a window side from :data:`TAG_NAMES`).

    Raises:
        ValueError: If the region is empty or ``f`` is not finite somewhere in the window.
    """
    f = compile_expression(text, ["x", "y"])
    x0, x1, y0, y1 = (float(v) for v in window)
    step = max(x1 - x0, y1 - y0) / max(resolution, 2)
    nx = max(2, int(np.ceil((x1 - x0) / step)) + 1)
    ny = max(2, int(np.ceil((y1 - y0) / step)) + 1)
    # A zero-width outside ring closes the region along the window sides.
    x = np.pad(np.linspace(x0, x1, nx), 1, mode="edge")
    y = np.pad(np.linspace(y0, y1, ny), 1, mode="edge")
    values = f(x[:, None], y[None, :])
    if not np.all(np.isfinite(values)):
        raise ValueError("f(x, y) is not finite everywhere in the window")
    inside = values <= 0
    inside[[0, -1], :] = False
    inside[:, [0, -1]] = False
    if not inside.any():
        raise ValueError("f(x, y) <= 0 is empty in the window")

    points: list[NDArray[np.float64]] = []
    ids = []
    total = 0
    for axis in (0, 1):
        low = [slice(None)] * 2
        high = [slice(None)] * 2
        low[axis], high[axis] = slice(0, -1), slice(1, None)
        changed = inside[tuple(low)] != inside[tuple(high)]
        i, j = np.nonzero(changed)
        a = np.stack([x[i], y[j]], axis=1)
        b = np.stack([x[i + (axis == 0)], y[j + (axis == 1)]], axis=1)
        swap = ~inside[i, j]
        a[swap], b[swap] = b[swap].copy(), a[swap].copy()
        for _ in range(50):
            mid = 0.5 * (a + b)
            is_in = f(mid[:, 0], mid[:, 1]) <= 0
            a = np.where(is_in[:, None], mid, a)
            b = np.where(is_in[:, None], b, mid)
        points.append(0.5 * (a + b))
        table = np.full(changed.shape, -1, np.int64)
        table[i, j] = total + np.arange(len(i))
        total += len(i)
        ids.append(table)

    # Cell edges counter-clockwise: bottom, right, top, left; corners likewise.
    edge = np.stack([ids[0][:, :-1], ids[1][1:, :], ids[0][:, 1:], ids[1][:-1, :]], axis=-1)
    corner = np.stack([inside[:-1, :-1], inside[1:, :-1], inside[1:, 1:], inside[:-1, 1:]], axis=-1)
    leaving = corner & ~np.roll(corner, -1, axis=-1)
    entering = ~corner & np.roll(corner, -1, axis=-1)
    saddle = leaving.sum(axis=-1) == 2
    centre_in = np.zeros(saddle.shape, bool)
    i, j = np.nonzero(saddle)
    centre_in[i, j] = f(0.5 * (x[i] + x[i + 1]), 0.5 * (y[j] + y[j + 1])) <= 0
    segments = []
    for e in range(4):
        i, j = np.nonzero(leaving[..., e])
        single = np.argmax(entering[i, j], axis=-1)
        paired = np.where(centre_in[i, j], (e + 1) % 4, (e - 1) % 4)
        target = np.where(saddle[i, j], paired, single)
        segments.append(np.stack([edge[i, j, e], edge[i, j, target]], axis=1))
    cloud = np.concatenate(points)
    lines = np.concatenate(segments)

    # Merge coincident points (window corners) and drop empty segments.
    key = np.round((cloud - [x0, y0]) / (step * 1e-7)).astype(np.int64)
    _, first, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    cloud = cloud[first]
    lines = inverse.reshape(-1)[lines]
    lines = lines[lines[:, 0] != lines[:, 1]]
    tags = np.full(len(lines), CURVE_TAG, np.int64)
    ends = cloud[lines]
    for tag, axis, value in ((2, 0, x0), (3, 0, x1), (4, 1, y0), (5, 1, y1)):
        tags[np.all(np.abs(ends[:, :, axis] - value) <= step * 1e-6, axis=1)] = tag
    used, compact = np.unique(lines, return_inverse=True)
    return cloud[used], compact.reshape(-1, 2), tags

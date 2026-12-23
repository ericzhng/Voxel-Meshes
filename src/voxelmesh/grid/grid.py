r"""Module: voxelmesh.grid.grid

Description: Rectilinear grid and its assembly from spacing controls.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from voxelmesh.config import AXIS_NAMES, GridSpec, SegmentSpec
from voxelmesh.expr import compile_expression
from voxelmesh.grid import spacing
from voxelmesh.grid.breakpoints import merge_breakpoints
from voxelmesh.grid.refinement import Zone, target_size

_log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RectilinearGrid:
    """Tensor-product grid in local coordinates.

    Attributes:
        nodes: Per-axis node coordinates ``(n_i + 1,)`` (m), strictly increasing.
    """

    nodes: tuple[NDArray[np.float64], ...]

    @property
    def dimension(self) -> int:
        """Number of axes."""
        return len(self.nodes)

    @property
    def shape(self) -> tuple[int, ...]:
        """Cell counts per axis."""
        return tuple(len(x) - 1 for x in self.nodes)

    @property
    def n_cells(self) -> int:
        """Total number of cells in the box."""
        return int(np.prod(self.shape, dtype=np.int64))

    def sizes(self, axis: int) -> NDArray[np.float64]:
        """Cell sizes ``(n_axis,)`` along an axis."""
        return np.diff(self.nodes[axis])

    def centers(self, axis: int) -> NDArray[np.float64]:
        """Cell centre coordinates ``(n_axis,)`` along an axis."""
        x = self.nodes[axis]
        return np.asarray(0.5 * (x[1:] + x[:-1]), dtype=np.float64)

    def padded(self, layers: int) -> "RectilinearGrid":
        """Extend every axis by ``layers`` cells on both sides, repeating the end sizes."""
        if layers == 0:
            return self
        k = np.arange(1, layers + 1)
        out = []
        for x in self.nodes:
            left = x[0] - k[::-1] * (x[1] - x[0])
            right = x[-1] + k * (x[-1] - x[-2])
            out.append(np.concatenate([left, x, right]))
        return RectilinearGrid(tuple(out))


def _segment(
    spec: SegmentSpec | None,
    start: float,
    length: float,
    h: float,
    zones: Sequence[Zone],
) -> NDArray[np.float64]:
    """Nodes of one segment, relative to its start."""
    if spec is None or (spec.type == "uniform" and spec.h is None and spec.n is None):
        if not zones:
            return spacing.uniform(length, h=h)
        return spacing.equidistribute(length, lambda s: target_size(start + s * length, h, zones))
    if spec.type == "uniform":
        if isinstance(spec.h, str):
            raise ValueError("uniform segment: h must be a number")
        return spacing.uniform(length, h=spec.h, n=spec.n)
    if spec.type == "end_spacing":
        if spec.start is None or spec.end is None:
            raise ValueError("end_spacing segment needs start and end")
        return spacing.end_spacing(
            length, spec.start, spec.end, spec.growth_max, spec.h_max or h, spec.n
        )
    if spec.type == "size_function":
        if not isinstance(spec.h, str):
            raise ValueError("size_function segment needs h as an expression of s")
        shape = compile_expression(spec.h, ["s"])
        ref = spec.h_ref or h
        return spacing.equidistribute(length, lambda s: ref * shape(s), spec.n)
    raise ValueError(f"unknown segment type {spec.type!r}")


def _geometric(
    length: float, start: float, end: float, growth: float, largest: float
) -> NDArray[np.float64]:
    """Nodes whose cells grow by about ``growth`` from each end size up to ``largest`` (m)."""
    slope = math.log(growth)
    # A cell is as large as the size field at its middle, so aim low at the two ends.
    first, last = start / (1 + 0.5 * slope), end / (1 + 0.5 * slope)

    def size(s: NDArray[np.float64]) -> NDArray[np.float64]:
        x = s * length
        grown = np.minimum(first + slope * x, last + slope * (length - x))
        return np.asarray(np.minimum(grown, largest), dtype=np.float64)

    return spacing.equidistribute(length, size)


def _blend(
    pieces: list[NDArray[np.float64]],
    specs: Sequence[SegmentSpec | None],
    h: float,
    growth: float,
    strict: bool,
) -> None:
    """Re-space segments so sizes across breakpoints differ by at most ``growth``."""
    for _ in range(len(pieces) + 1):
        changed = False
        for i in range(len(pieces) - 1):
            a = float(pieces[i][-1] - pieces[i][-2])
            b = float(pieces[i + 1][1] - pieces[i + 1][0])
            if max(a, b) <= growth * min(a, b) * (1 + 1e-6):
                continue
            j, side = (i, 1) if a > b else (i + 1, 0)
            spec = specs[j]
            if spec is not None and (spec.type == "size_function" or spec.n is not None):
                continue
            d = np.diff(pieces[j])
            ends = [float(d[0]), float(d[-1])]
            ends[side] = growth * min(a, b)
            length = float(pieces[j][-1])
            # A segment given coarser cells than the global size keeps them away from the jump.
            largest = max(h, float(d.max()))
            try:
                new = spacing.end_spacing(length, ends[0], ends[1], growth, largest)
            except ValueError:  # no tanh stretching fits: grow geometrically instead
                new = _geometric(length, ends[0], ends[1], growth, largest)
            if len(new) != len(pieces[j]) or not np.allclose(new, pieces[j], rtol=1e-9, atol=0):
                pieces[j] = new
                changed = True
                if strict:
                    _log.warning("segment %d re-spaced to limit growth to %g", j, growth)
        if not changed:
            break
    jumps = []
    for left, right in pairwise(pieces):
        a, b = float(left[-1] - left[-2]), float(right[1] - right[0])
        jumps.append(max(a, b) / min(a, b))
    if jumps and max(jumps) > growth * (1 + 1e-3):
        _log.warning("growth limit %g not met at every breakpoint", growth)


def build_grid(
    low: Sequence[float],
    high: Sequence[float],
    spec: GridSpec,
    snapped: Sequence[Sequence[float]] | None = None,
    zones: Mapping[int, Sequence[Zone]] | None = None,
    cell_budget: int | None = None,
) -> RectilinearGrid:
    """Build the grid that exactly spans the geometry bounds.

    Args:
        low: Geometry minimum per axis in local coordinates (m).
        high: Geometry maximum per axis (m).
        spec: Spacing controls.
        snapped: Feature coordinates per axis, used when ``spec.auto_snap`` is set.
        zones: Refinement zones per axis index.
        cell_budget: Maximum total cell count.

    Returns:
        The grid.

    Raises:
        ValueError: If the controls are inconsistent or the budget is exceeded.
    """
    dim = len(low)
    zones = zones or {}
    lengths = [float(b - a) for a, b in zip(low, high, strict=True)]
    h_global = spec.h
    if h_global is None and spec.n is not None:
        h_global = max(lengths) / spec.n
    nodes = []
    for axis in range(dim):
        name = AXIS_NAMES[axis]
        axis_spec = spec.axes.get(name)
        h = h_global
        if axis_spec is not None:
            if axis_spec.h is not None:
                h = axis_spec.h
            elif axis_spec.n is not None:
                h = lengths[axis] / axis_spec.n
        if h is None or not h > 0:
            raise ValueError(f"no positive cell size for axis {name}")
        points = merge_breakpoints(
            low[axis],
            high[axis],
            spec.breakpoints.get(name, ()),
            snapped[axis] if snapped is not None and spec.auto_snap else (),
            spec.min_gap if spec.min_gap is not None else 0.1 * h,
        )
        n_segments = len(points) - 1
        segments: list[SegmentSpec | None] = [None] * n_segments
        if axis_spec is not None and axis_spec.segments:
            if len(axis_spec.segments) > n_segments:
                raise ValueError(
                    f"axis {name} has {n_segments} segment(s), {len(axis_spec.segments)} were given"
                )
            segments[: len(axis_spec.segments)] = axis_spec.segments
        # Refuse absurd axes before allocating them.
        if cell_budget is not None and lengths[axis] / h > cell_budget:
            raise ValueError(f"axis {name} alone exceeds the budget of {cell_budget} cells")
        pieces = [
            _segment(s, float(a), float(b - a), h, zones.get(axis, ()))
            for s, a, b in zip(segments, points[:-1], points[1:], strict=True)
        ]
        _blend(pieces, segments, h, spec.growth_max, spec.strict)
        x = np.concatenate(
            [points[:1], *(p0 + piece[1:] for p0, piece in zip(points[:-1], pieces, strict=True))]
        )
        # Breakpoints are hit exactly, free of round-off.
        x[np.cumsum([len(p) - 1 for p in pieces])] = points[1:]
        nodes.append(x)
    grid = RectilinearGrid(tuple(nodes))
    if cell_budget is not None and grid.n_cells > cell_budget:
        raise ValueError(f"grid has {grid.n_cells} cells, above the budget of {cell_budget}")
    return grid

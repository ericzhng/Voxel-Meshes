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


def _regions(name: str, specs: Sequence[SegmentSpec]) -> list[tuple[float, float, SegmentSpec]]:
    """Regions of one axis as ``(from, to, spec)`` in order; empty if segments go by position."""
    if all(s.between is None for s in specs):
        return []
    regions = []
    for spec in specs:
        if spec.between is None:
            raise ValueError(f"axis {name}: give every segment a region (between), or none")
        if len(spec.between) != 2 or not -math.inf < spec.between[0] < spec.between[1] < math.inf:
            raise ValueError(f"axis {name}: between must be [from, to] with from < to")
        regions.append((float(spec.between[0]), float(spec.between[1]), spec))
    regions.sort(key=lambda r: r[0])
    for (a, b, _), (c, d, _) in pairwise(regions):
        if c < b - 1e-9 * (b - a):
            raise ValueError(f"axis {name}: regions {a:g} to {b:g} and {c:g} to {d:g} m overlap")
    return regions


def _cell_shares(spans: NDArray[np.float64], total: int) -> list[int]:
    """Split ``total`` cells over pieces in proportion to ``spans``, at least one each."""
    if total < len(spans):
        raise ValueError(
            f"a region of {total} cell(s) is cut into {len(spans)} pieces by grid lines"
        )
    wanted = spans * (total / spans.sum())
    counts = np.maximum(np.floor(wanted), 1).astype(np.int64)
    while counts.sum() < total:
        counts[np.argmax(wanted - counts)] += 1
    while counts.sum() > total:
        counts[np.argmax(np.where(counts > 1, counts - wanted, -np.inf))] -= 1
    return [int(c) for c in counts]


def _share(
    nodes: NDArray[np.float64], cuts: NDArray[np.float64], n: int | None
) -> list[NDArray[np.float64]]:
    """Cut a region's node distribution at the grid lines inside it.

    Args:
        nodes: Nodes ``(m,)`` of the whole region, relative to its start (m).
        cuts: Grid lines ``(k + 1,)`` from 0 to the region's length (m).
        n: Fixed cell count of the region.

    Returns:
        Per piece, its nodes relative to its start. Without ``n``, no cell is larger than the
        region's distribution has there.
    """
    index = np.arange(len(nodes), dtype=np.float64)
    at = np.interp(cuts, nodes, index)  # each cut as a fractional cell number
    spans = np.diff(at)
    if n is None:
        counts = [max(1, math.ceil(span - 1e-6)) for span in spans]
    else:
        counts = _cell_shares(spans, n)
    pieces = []
    for k, count in enumerate(counts):
        piece = np.interp(np.linspace(at[k], at[k + 1], count + 1), index, nodes) - cuts[k]
        piece[0], piece[-1] = 0.0, cuts[k + 1] - cuts[k]
        pieces.append(np.asarray(piece, dtype=np.float64))
    return pieces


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
            target = growth * min(a, b)
            region, other = specs[j], specs[i + 1 if a > b else i]
            # A region keeps its spacing: coarsen the unspecified neighbour instead, if the
            # region is no coarser than the global size.
            kept = region is not None and region.between is not None and other is None
            if kept and max(a, b) <= h * (1 + 1e-6):
                j, side = (i + 1, 0) if a > b else (i, 1)
                target = max(a, b)
            spec = specs[j]
            if spec is not None and (spec.type == "size_function" or spec.n is not None):
                continue
            d = np.diff(pieces[j])
            ends = [float(d[0]), float(d[-1])]
            ends[side] = target
            length = float(pieces[j][-1])
            # A segment given coarser cells than the global size keeps them away from the jump.
            largest = max(h, float(np.max(d)))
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


def _exact_nodes(
    start: float, length: float, h: float, spec: GridSpec, budget: int | None
) -> NDArray[np.float64]:
    """Equal cells of size ``h`` from ``start`` that cover ``length``.

    A rest below 1e-4 of a cell is not given a layer of its own: tessellated files store
    coordinates in single precision.
    """
    if budget is not None and length / h > budget:
        raise ValueError(f"an axis alone exceeds the budget of {budget} cells")
    n = max(1, math.ceil(length / h - 1e-4))
    if spec.multiple_of:
        n = spec.multiple_of * math.ceil(n / spec.multiple_of)
    return np.asarray(start + h * np.arange(n + 1), dtype=np.float64)


def build_grid(
    low: Sequence[float],
    high: Sequence[float],
    spec: GridSpec,
    snapped: Sequence[Sequence[float]] | None = None,
    zones: Mapping[int, Sequence[Zone]] | None = None,
    cell_budget: int | None = None,
) -> RectilinearGrid:
    """Build the grid over the geometry bounds.

    With ``spec.spacing == "exact"`` it starts at ``low`` and reaches past ``high`` to whole
    cells of the requested size; otherwise it spans the bounds exactly.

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
        if spec.spacing == "exact":
            nodes.append(_exact_nodes(float(low[axis]), lengths[axis], h, spec, cell_budget))
            continue
        gap = spec.min_gap if spec.min_gap is not None else 0.1 * h
        specs = axis_spec.segments if axis_spec is not None else []
        regions = _regions(name, specs)
        fixed = list(spec.breakpoints.get(name, ()))
        # Region ends are grid lines too; a line the user placed wins over one close to it.
        ends = [
            v
            for a, b, _ in regions
            for v in (a, b)
            if low[axis] < v < high[axis] and all(abs(v - u) >= gap for u in fixed)
        ]
        points = merge_breakpoints(
            low[axis],
            high[axis],
            [*fixed, *ends],
            snapped[axis] if snapped is not None and spec.auto_snap else (),
            gap,
        )
        n_segments = len(points) - 1
        segments: list[SegmentSpec | None] = [None] * n_segments
        middles = 0.5 * (points[:-1] + points[1:])
        covered = []  # (first piece, one past the last, spec) of each region
        for a, b, region in regions:
            inside = np.flatnonzero((middles > a) & (middles < b))
            if not inside.size:
                _log.warning("axis %s: the region %g to %g m is outside the grid", name, a, b)
                continue
            first, stop = int(inside[0]), int(inside[-1]) + 1
            segments[first:stop] = [region] * (stop - first)
            covered.append((first, stop, region))
        if specs and not regions:
            if len(specs) > n_segments:
                raise ValueError(
                    f"axis {name} has {n_segments} segment(s), {len(specs)} were given"
                )
            segments[: len(specs)] = specs
        # Refuse absurd axes before allocating them.
        if cell_budget is not None and lengths[axis] / h > cell_budget:
            raise ValueError(f"axis {name} alone exceeds the budget of {cell_budget} cells")
        pieces = [
            _segment(None if regions else s, float(a), float(b - a), h, zones.get(axis, ()))
            for s, a, b in zip(segments, points[:-1], points[1:], strict=True)
        ]
        for first, stop, region in covered:
            start, length = float(points[first]), float(points[stop] - points[first])
            whole = _segment(region, start, length, h, zones.get(axis, ()))
            pieces[first:stop] = _share(whole, points[first : stop + 1] - start, region.n)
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

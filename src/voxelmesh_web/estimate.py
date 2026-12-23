r"""Module: voxelmesh_web.estimate

Description: What meshing a grid will cost, said before it is done.

The rates come from the 256^3 and 512^3 runs in ``benchmarks/RESULTS.md``. They are rough: the
time depends on the machine and the file sizes on the shape.

Example:
    >>> from voxelmesh_web.estimate import estimate_rows
    >>> estimate_rows(1_000_000, 1, False)[0]
    {'name': 'Cells in the grid box', 'value': '1,000,000'}

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import math

from voxelmesh import api
from voxelmesh_web.state import to_mm

CGNS_BYTES_PER_CELL = 45  # structured layout without compression
_COMPACT_BYTES_PER_CELL = 0.2
_BASE_BYTES = 2e8  # of a process before it holds a grid
_BYTES_PER_CELL = 11
_MATERIAL_BYTES_PER_CELL = 8  # further, with several materials
_SECONDS_PER_CELL = 6e-8
_MATERIAL_SLOWDOWN = 3.5


def size_text(size: float) -> str:
    """A number of bytes to two figures, for example ``1.6 GB``."""
    for unit, factor in (("GB", 1e9), ("MB", 1e6), ("KB", 1e3)):
        if size >= factor:
            value = size / factor
            return f"{value:.0f} {unit}" if value >= 10 else f"{value:.1f} {unit}"
    return "under 1 KB"


def time_text(seconds: float) -> str:
    """A rough duration."""
    if seconds < 5:
        return "a few seconds"
    if seconds < 90:
        return f"about {5 * round(seconds / 5)} seconds"
    return f"about {round(seconds / 60)} minutes"


def estimate_rows(cells: int, materials: int, compressed: bool) -> list[dict[str, str]]:
    """The expected cost of a grid.

    Args:
        cells: Cells of the grid box.
        materials: Number of materials.
        compressed: Whether the CGNS file is written with compression.

    Returns:
        Rows of ``name`` and ``value`` for the page.
    """
    several = materials > 1
    count = f"{cells:,}"
    if cells > api.CELL_BUDGET:
        count += f" (above the budget of {api.CELL_BUDGET:,})"
    memory = _BASE_BYTES + cells * (_BYTES_PER_CELL + several * _MATERIAL_BYTES_PER_CELL)
    seconds = cells * _SECONDS_PER_CELL * (_MATERIAL_SLOWDOWN if several else 1.0)
    cgns = "about " + size_text(cells * CGNS_BYTES_PER_CELL)
    rows = (
        ("Cells in the grid box", count),
        ("Memory to mesh", "about " + size_text(memory)),
        ("Time to mesh", time_text(seconds)),
        ("CGNS file", cgns + " before compression" if compressed else cgns),
        ("Compact file (.h5)", "about " + size_text(1e5 + cells * _COMPACT_BYTES_PER_CELL)),
    )
    return [{"name": name, "value": value} for name, value in rows]


def _round_down(value: float) -> float:
    """To two significant figures, never up."""
    step = 10.0 ** (math.floor(math.log10(value)) - 1)
    return math.floor(value / step * (1 + 1e-9)) * step


def thin_note(walls: api.ThinWalls | None) -> str:
    """The warning for thin walls; empty without them."""
    if walls is None:
        return ""
    largest = to_mm(float(f"{_round_down(walls.thickness / 3):.2g}"))
    return (
        f"Thin walls along e{walls.axis + 1}: about {to_mm(float(f'{walls.thickness:.3g}'))} mm "
        f"thick where cells are {to_mm(float(f'{walls.size:.3g}'))} mm, so fewer than 3 cells "
        f"across. Finite differences need 3 or more: use cells of at most {largest} mm."
    )

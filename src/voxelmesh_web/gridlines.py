r"""Module: voxelmesh_web.gridlines

Description: The fixed grid planes (lines in 2D) of the form: where a new one goes, and the lists.

Example:
    >>> from voxelmesh_web.gridlines import new_positions
    >>> new_positions("divide", "4", 0.0, 100.0)
    [25.0, 50.0, 75.0]

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-22
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Mapping, Sequence
from itertools import pairwise
from typing import Any

_MAX_PARTS = 1000


def _number(text: str, label: str) -> float:
    try:
        value = float(str(text).strip())
    except ValueError:
        raise ValueError(f"{label}: enter a number") from None
    if not -1e12 < value < 1e12:  # also rejects nan
        raise ValueError(f"{label}: enter a finite number")
    return value


def new_positions(mode: str, value: str, low: float, high: float) -> list[float]:
    """Coordinates of the lines one "Add" puts on an axis, in the unit of ``low`` and ``high``.

    Args:
        mode: ``"distance"`` from the model's start, ``"percent"`` of its length, ``"middle"``,
            or ``"divide"`` into equal parts.
        value: The distance, percentage or number of parts as typed; unused for ``"middle"``.
        low: Start of the model on the axis.
        high: End of the model on the axis.

    Returns:
        The coordinates, strictly inside ``(low, high)``.

    Raises:
        ValueError: For an unknown mode, an unparsable value or a position outside the model.
    """
    length = high - low
    if mode == "middle":
        return [low + 0.5 * length]
    if mode == "divide":
        parts = _number(value, "equal parts")
        if parts != int(parts) or not 2 <= parts <= _MAX_PARTS:
            raise ValueError(f"equal parts: enter a whole number from 2 to {_MAX_PARTS}")
        return [low + length * k / int(parts) for k in range(1, int(parts))]
    if mode == "percent":
        percent = _number(value, "percentage")
        if not 0 < percent < 100:
            raise ValueError("percentage: enter a value between 0 and 100")
        return [low + length * percent / 100.0]
    if mode == "distance":
        distance = _number(value, "distance")
        if not 0 < distance < length:
            raise ValueError(f"distance: enter a value between 0 and {length:.6g} mm")
        return [low + distance]
    raise ValueError(f"unknown way to place a line: {mode!r}")


def line_warnings(
    user: Sequence[float],
    automatic: Sequence[float],
    low: float,
    high: float,
    h: float,
    min_gap: float,
) -> list[str]:
    """What to say about each line the user fixed, in the order given; ``""`` if it is fine.

    Follows the merge rule of the grid: the model's ends come first, then the user's lines in
    increasing order, and a line closer than ``min_gap`` to an accepted one is dropped. The
    automatic lines give way to the user's.

    Args:
        user: Coordinates the user fixed.
        automatic: Coordinates of the lines found on the model.
        low: Start of the model on the axis.
        high: End of the model on the axis.
        h: Cell size on the axis.
        min_gap: Smallest length between two lines the grid keeps.

    Returns:
        One message per user line. All arguments share one length unit (mm in the form).
    """
    exact = 1e-6 * (high - low)
    out = [""] * len(user)
    accepted = [low, high]
    for index in sorted(range(len(user)), key=lambda i: user[i]):
        value = user[index]
        if not low - exact <= value <= high + exact:
            out[index] = "Outside the model: not used"
            continue
        nearest = min(accepted, key=lambda a: abs(a - value))
        if abs(nearest - value) <= exact:
            out[index] = "Already a line here"
            continue
        if abs(nearest - value) < min_gap:
            out[index] = f"Too close to the line at {nearest - low:.6g} mm: merged into it"
            continue
        accepted.append(value)
        others = [a for a in (*accepted[:-1], *automatic) if abs(a - value) > exact]
        close = min(others, key=lambda a: abs(a - value))
        if abs(close - value) < h * (1 - 1e-9):
            out[index] = (
                f"Only {abs(close - value):.3g} mm from the line at {close - low:.6g} mm: "
                "forces cells that small"
            )
    return out


__all__ = ["line_warnings", "new_positions"]


def segment_text(segment: Mapping[str, Any]) -> str:
    """How a segment of the form spaces its cells, e.g. ``uniform, 2 mm``.

    Args:
        segment: Entry of the ``segments`` state list; lengths in mm.

    Returns:
        A short description.
    """
    kind = segment.get("type", "uniform")
    if kind == "end_spacing":
        parts = [f"graded {segment.get('start', '?')} to {segment.get('end', '?')} mm"]
    elif kind == "size_function":
        parts = [f"h(s) = {segment.get('h', '?')}"]
    else:
        parts = ["uniform"]
        if "h" in segment:
            parts.append(f"{segment['h']} mm")
    if "n" in segment:
        parts.append(f"{segment['n']} cells")
    return ", ".join(parts)


def region_choices(lines: Sequence[float], size: float) -> list[dict[str, str]]:
    """The stretches between neighbouring grid lines, to choose a region from.

    Args:
        lines: Line positions from the start of the model (mm), in any order.
        size: Length of the model along the axis (mm).

    Returns:
        Items with a ``title`` and a ``value`` ``"from,to"`` (mm).
    """
    ends = [0.0]
    for v in sorted(lines):
        if 1e-6 * size < v - ends[-1] and v < size * (1 - 1e-6):
            ends.append(v)
    ends.append(size)
    return [
        {"title": f"{a:.6g} to {b:.6g} mm", "value": f"{a:.9g},{b:.9g}"} for a, b in pairwise(ends)
    ]

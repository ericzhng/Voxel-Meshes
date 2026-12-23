r"""Module: voxelmesh.grid.suggest

Description: A cell size that puts the flat faces of a model on grid lines.

Example:
    >>> from voxelmesh.grid.suggest import suggest_size
    >>> suggest_size([0.0], [[0.0, 0.02, 0.05]], 0.007)
    0.005

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Sequence

from voxelmesh.grid.spacing import cell_count

# A size below this part of the wanted one would cost far more cells than it saves.
_SMALLEST = 1.0 / 50.0


def _common_measure(values: Sequence[float], tol: float) -> float:
    """Largest length that divides every value, by Euclid's algorithm with round-off ``tol``."""
    measure = 0.0
    for value in values:
        a, b = max(measure, value), min(measure, value)
        while b > tol:
            a, b = b, abs(a - round(a / b) * b)
        measure = a
    return measure


def suggest_size(
    low: Sequence[float], faces: Sequence[Sequence[float]], h: float, extent: float | None = None
) -> float | None:
    """Largest equal cell size up to ``h`` that puts every flat face on a grid line.

    Args:
        low: Start of the grid per axis (m).
        faces: Coordinates of the flat faces per axis (m), as from ``snap_coordinates``.
        h: Largest wanted cell size (m).
        extent: Size of the model (m), for the round-off allowance; else the farthest face.

    Returns:
        The size (m), or ``None`` if no face lies away from the start or the faces share no
        measure above ``h / 50``.
    """
    distances = [v - o for o, values in zip(low, faces, strict=True) for v in values]
    tol = 1e-6 * (extent or max((abs(d) for d in distances), default=0.0))
    offsets = [d for d in distances if d > tol]
    if not offsets or not h > 0:
        return None
    measure = _common_measure(offsets, tol)
    if measure < h * _SMALLEST:
        return None
    size = measure / cell_count(measure / h)
    size = float(f"{size:.7g}")  # round-off of single-precision input files
    if any(abs(d / size - round(d / size)) * size > 10 * tol for d in offsets):
        return None
    return size

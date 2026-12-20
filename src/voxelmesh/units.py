r"""Module: voxelmesh.units

Description: Unit names and their scale to metres.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

_SCALES = {
    "m": 1.0,
    "meter": 1.0,
    "cm": 1e-2,
    "centimeter": 1e-2,
    "mm": 1e-3,
    "millimeter": 1e-3,
    "um": 1e-6,
    "micron": 1e-6,
    "in": 0.0254,
    "inch": 0.0254,
    "ft": 0.3048,
    "foot": 0.3048,
}


def unit_scale(name: str) -> float:
    """Return the factor that converts a length in ``name`` units to metres.

    Args:
        name: Unit name such as ``"mm"`` or ``"inch"`` (case-insensitive).

    Returns:
        Metres per unit.

    Raises:
        ValueError: If the unit is unknown.
    """
    try:
        return _SCALES[name.strip().lower()]
    except KeyError:
        raise ValueError(f"unknown unit {name!r}; known: {sorted(_SCALES)}") from None

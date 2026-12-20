r"""Module: voxelmesh.io.stl

Description: STL reader and binary writer.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from pathlib import Path

import numpy as np

from voxelmesh.geometry.model import TriSurface
from voxelmesh.units import unit_scale

_RECORD = np.dtype([("normal", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])


def read_stl(path: Path | str, units: str = "mm") -> TriSurface:
    """Read an ASCII or binary STL file.

    Args:
        path: File to read.
        units: Length unit of the coordinates.

    Returns:
        The surface in metres with merged vertices.

    Raises:
        ValueError: If the file is not a valid STL.
    """
    data = Path(path).read_bytes()
    count = int.from_bytes(data[80:84], "little") if len(data) >= 84 else -1
    if count >= 0 and len(data) == 84 + count * _RECORD.itemsize:
        corners = np.frombuffer(data, _RECORD, count, 84)["v"].astype(np.float64)
    elif data.lstrip().startswith(b"solid"):
        rows = [
            line.split()[1:4] for line in data.splitlines() if line.lstrip().startswith(b"vertex")
        ]
        try:
            corners = np.array(rows, dtype=np.float64).reshape(-1, 3, 3)
        except ValueError as exc:
            raise ValueError(f"{path}: malformed ASCII STL") from exc
    else:
        raise ValueError(f"{path}: not an STL file or truncated")
    if len(corners) == 0:
        raise ValueError(f"{path}: no triangles")
    vertices = corners.reshape(-1, 3) * unit_scale(units)
    return TriSurface.create(vertices, np.arange(len(vertices)).reshape(-1, 3))


def write_stl(surface: TriSurface, path: Path | str, units: str = "mm") -> None:
    """Write a binary STL in the given length unit."""
    records = np.zeros(len(surface.triangles), _RECORD)
    records["v"] = surface.corners / unit_scale(units)
    header = b"voxelmesh".ljust(80, b" ")
    count = len(records).to_bytes(4, "little")
    Path(path).write_bytes(header + count + records.tobytes())

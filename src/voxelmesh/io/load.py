r"""Module: voxelmesh.io.load

Description: Format dispatch for surface files.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from pathlib import Path

from voxelmesh.geometry.model import TriSurface
from voxelmesh.io.obj import read_obj
from voxelmesh.io.stl import read_stl
from voxelmesh.io.threemf import read_3mf

SUPPORTED = (".stl", ".obj", ".3mf")


def load_surface(path: Path | str, units: str = "mm") -> TriSurface:
    """Read a geometry file as a triangle surface in metres.

    Args:
        path: STL, OBJ or 3MF file.
        units: Length unit of STL and OBJ files. 3MF carries its own.

    Returns:
        The surface.

    Raises:
        ValueError: For unknown formats or malformed files.
        FileNotFoundError: If the file does not exist.
    """
    path = Path(path)
    suffix = path.suffix.lower()
    if not path.is_file():
        raise FileNotFoundError(path)
    if suffix == ".stl":
        return read_stl(path, units)
    if suffix == ".obj":
        return read_obj(path, units)
    if suffix == ".3mf":
        return read_3mf(path)
    raise ValueError(f"unsupported format {suffix!r}; supported: {', '.join(SUPPORTED)}")

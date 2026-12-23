r"""Module: voxelmesh.io.load

Description: Format dispatch for surface files.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from pathlib import Path

from voxelmesh import limits
from voxelmesh.geometry.model import TriSurface
from voxelmesh.geometry.validate import is_planar
from voxelmesh.io.cad import SUFFIXES as CAD_SUFFIXES
from voxelmesh.io.cad import cad_has_solids, read_cad
from voxelmesh.io.obj import read_obj
from voxelmesh.io.stl import read_stl
from voxelmesh.io.threemf import read_3mf

SUPPORTED = (".stl", ".obj", ".3mf", *CAD_SUFFIXES)


def detect_dimension(
    path: Path | str, units: str = "mm", chord_tolerance: float | None = None
) -> int:
    """Tell whether a model file describes a 3D body or a flat 2D shape.

    Args:
        path: STL, OBJ, 3MF, STEP, IGES or BREP file.
        units: Length unit of STL, OBJ and BREP files.
        chord_tolerance: Maximum tessellation error (m) for CAD files.

    Returns:
        2 if the model is flat (a planar face or outline), otherwise 3.

    Raises:
        ValueError: For unknown formats or malformed files.
        FileNotFoundError: If the file does not exist.
    """
    path = Path(path)
    limits.check_file_size(path)
    if path.suffix.lower() in CAD_SUFFIXES and path.is_file() and cad_has_solids(path, units):
        return 3
    return 2 if is_planar(load_surface(path, units, chord_tolerance)) else 3


def load_surface(
    path: Path | str, units: str = "mm", chord_tolerance: float | None = None
) -> TriSurface:
    """Read a geometry file as a triangle surface in metres.

    Args:
        path: STL, OBJ, 3MF, STEP, IGES or BREP file.
        units: Length unit of STL, OBJ and BREP files. The others carry their own.
        chord_tolerance: Maximum tessellation error (m) for CAD files.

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
    limits.check_file_size(path)
    if suffix in CAD_SUFFIXES:
        surface = read_cad(path, units, chord_tolerance)
    elif suffix == ".stl":
        surface = read_stl(path, units)
    elif suffix == ".obj":
        surface = read_obj(path, units)
    elif suffix == ".3mf":
        surface = read_3mf(path)
    else:
        raise ValueError(f"unsupported format {suffix!r}; supported: {', '.join(SUPPORTED)}")
    limits.check_triangles(len(surface.triangles))
    return surface

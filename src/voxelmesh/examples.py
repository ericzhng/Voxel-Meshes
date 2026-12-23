r"""Module: voxelmesh.examples

Description: Small CAD models to try the mesher on, built with gmsh when they are asked for.

3D models are solids, 2D models single planar faces in the XY plane. Lengths are in millimetres.

Example:
    >>> from voxelmesh.examples import EXAMPLES
    >>> EXAMPLES["tube"].dimension
    3

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from voxelmesh.io.cad import gmsh_session

Point = tuple[float, float]


@dataclass(frozen=True)
class Example:
    """One example model.

    Attributes:
        title: Name to show.
        dimension: 2 or 3.
        build: Adds the shapes to gmsh's OpenCASCADE kernel (mm).
        measure: Exact volume (mm^3) or area (mm^2); ``None`` if not a closed form.
    """

    title: str
    dimension: int
    build: Callable[[Any], object]
    measure: float | None


def _face(occ: Any, corners: list[Point], z: float = 0.0) -> int:
    points = [occ.addPoint(x, y, z) for x, y in corners]
    lines = [occ.addLine(a, b) for a, b in zip(points, points[1:] + points[:1], strict=True)]
    return int(occ.addPlaneSurface([occ.addCurveLoop(lines)]))


def _prism(occ: Any, corners: list[Point], height: float) -> None:
    occ.extrude([(2, _face(occ, corners))], 0, 0, height)


def _regular(sides: int, radius: float) -> list[Point]:
    angles = [2 * math.pi * i / sides for i in range(sides)]
    return [(radius * math.cos(a), radius * math.sin(a)) for a in angles]


L_CORNERS: list[Point] = [(0, 0), (100, 0), (100, 40), (40, 40), (40, 100), (0, 100)]


def _stacked_cubes(occ: Any) -> None:
    large = occ.addBox(0, 0, 0, 100, 100, 100)
    small = occ.addBox(25, 25, 100, 50, 50, 50)
    occ.fuse([(3, large)], [(3, small)])


def _stepped_pyramid(occ: Any) -> None:
    steps = [
        (3, occ.addBox(10 * i, 10 * i, 20 * i, 100 - 20 * i, 100 - 20 * i, 20)) for i in range(4)
    ]
    occ.fuse(steps[:1], steps[1:])


def _cube_with_hole(occ: Any) -> None:
    cube = occ.addBox(0, 0, 0, 100, 100, 100)
    hole = occ.addCylinder(50, 50, -10, 0, 0, 120, 25)
    occ.cut([(3, cube)], [(3, hole)])


def _hollow_sphere(occ: Any) -> None:
    outer = occ.addSphere(0, 0, 0, 50)
    inner = occ.addSphere(0, 0, 0, 30)
    occ.cut([(3, outer)], [(3, inner)])


def _tube(occ: Any) -> None:
    outer = occ.addCylinder(0, 0, 0, 0, 0, 100, 40)
    inner = occ.addCylinder(0, 0, 0, 0, 0, 100, 30)
    occ.cut([(3, outer)], [(3, inner)])


def _tee_pipe(occ: Any) -> None:
    main_run = occ.addCylinder(-75, 0, 0, 150, 0, 0, 25)
    branch = occ.addCylinder(0, 0, 0, 0, 0, 75, 20)
    occ.fuse([(3, main_run)], [(3, branch)])


def _plate_with_holes(occ: Any) -> None:
    plate = occ.addBox(0, 0, 0, 120, 80, 10)
    holes = [(3, occ.addCylinder(x, y, 0, 0, 0, 10, 8)) for x in (20, 100) for y in (20, 60)]
    occ.cut([(3, plate)], holes)


def _ellipsoid(occ: Any) -> None:
    ball = occ.addSphere(0, 0, 0, 50)
    occ.dilate([(3, ball)], 0, 0, 0, 1.0, 0.6, 0.4)


def _two_bodies(occ: Any) -> None:
    occ.addBox(0, 0, 0, 50, 50, 50)
    occ.addSphere(100, 25, 25, 25)


def _two_layer_slab(occ: Any) -> None:
    # Fragmenting gives the two solids one shared face, as an assembly does.
    lower = occ.addBox(0, 0, 0, 100, 100, 8)
    upper = occ.addBox(0, 0, 8, 100, 100, 12)
    occ.fragment([(3, lower)], [(3, upper)])


def _fibre_in_matrix(occ: Any) -> None:
    matrix = occ.addBox(0, 0, 0, 100, 100, 50)
    fibre = occ.addCylinder(50, 50, 0, 0, 0, 50, 20)
    occ.fragment([(3, matrix)], [(3, fibre)])


def _annulus(occ: Any) -> None:
    outer = occ.addDisk(0, 0, 0, 50, 50)
    inner = occ.addDisk(0, 0, 0, 25, 25)
    occ.cut([(2, outer)], [(2, inner)])


def _plate_2d(occ: Any) -> None:
    plate = occ.addRectangle(0, 0, 0, 120, 80)
    holes = [(2, occ.addDisk(x, y, 0, 8, 8)) for x in (20, 100) for y in (20, 60)]
    occ.cut([(2, plate)], holes)


EXAMPLES: dict[str, Example] = {
    "cube_100": Example("Cube", 3, lambda occ: occ.addBox(0, 0, 0, 100, 100, 100), 1e6),
    "box_100x60x40": Example("Box", 3, lambda occ: occ.addBox(0, 0, 0, 100, 60, 40), 240_000.0),
    "stacked_cubes": Example("Stacked cubes", 3, _stacked_cubes, 1e6 + 50**3),
    "stepped_pyramid": Example(
        "Stepped pyramid", 3, _stepped_pyramid, 20.0 * (100**2 + 80**2 + 60**2 + 40**2)
    ),
    "sphere_d100": Example(
        "Sphere", 3, lambda occ: occ.addSphere(0, 0, 0, 50), 4 / 3 * math.pi * 50**3
    ),
    "hollow_sphere": Example("Hollow sphere", 3, _hollow_sphere, 4 / 3 * math.pi * (50**3 - 30**3)),
    "ellipsoid": Example("Ellipsoid", 3, _ellipsoid, 4 / 3 * math.pi * 50 * 30 * 20),
    "cylinder": Example(
        "Cylinder", 3, lambda occ: occ.addCylinder(0, 0, 0, 0, 0, 100, 40), math.pi * 40**2 * 100
    ),
    "cone": Example(
        "Cone",
        3,
        lambda occ: occ.addCone(0, 0, 0, 0, 0, 100, 50, 20),
        math.pi * 100 / 3 * (50**2 + 50 * 20 + 20**2),
    ),
    "torus": Example(
        "Torus", 3, lambda occ: occ.addTorus(0, 0, 0, 35, 15), 2 * math.pi**2 * 35 * 15**2
    ),
    "tube": Example("Tube", 3, _tube, math.pi * (40**2 - 30**2) * 100),
    "tee_pipe": Example("Tee pipe", 3, _tee_pipe, None),
    "hex_prism": Example(
        "Hexagonal prism",
        3,
        lambda occ: _prism(occ, _regular(6, 50), 60),
        1.5 * math.sqrt(3) * 50**2 * 60,
    ),
    "wedge": Example(
        "Wedge", 3, lambda occ: _prism(occ, [(0, 0), (100, 0), (0, 60)], 40), 120_000.0
    ),
    "l_bracket": Example("L bracket", 3, lambda occ: _prism(occ, L_CORNERS, 40), 6400.0 * 40),
    "cube_with_hole": Example("Cube with a hole", 3, _cube_with_hole, 1e6 - math.pi * 25**2 * 100),
    "plate_with_holes": Example(
        "Plate with holes", 3, _plate_with_holes, (120 * 80 - 4 * math.pi * 8**2) * 10
    ),
    "two_bodies": Example("Two bodies", 3, _two_bodies, 50**3 + 4 / 3 * math.pi * 25**3),
    "two_layer_slab": Example("Two-layer slab", 3, _two_layer_slab, 100 * 100 * 20),
    "fibre_in_matrix": Example("Fibre in a matrix", 3, _fibre_in_matrix, 100 * 100 * 50),
    "square_2d": Example("Square", 2, lambda occ: occ.addRectangle(0, 0, 0, 100, 100), 1e4),
    "rectangle_2d": Example("Rectangle", 2, lambda occ: occ.addRectangle(0, 0, 0, 100, 60), 6000.0),
    "circle_2d": Example("Circle", 2, lambda occ: occ.addDisk(0, 0, 0, 50, 50), math.pi * 50**2),
    "ellipse_2d": Example(
        "Ellipse", 2, lambda occ: occ.addDisk(0, 0, 0, 50, 30), math.pi * 50 * 30
    ),
    "annulus_2d": Example("Ring", 2, _annulus, math.pi * (50**2 - 25**2)),
    "triangle_2d": Example(
        "Triangle", 2, lambda occ: _face(occ, [(0, 0), (100, 0), (30, 70)]), 3500.0
    ),
    "hexagon_2d": Example(
        "Hexagon", 2, lambda occ: _face(occ, _regular(6, 50)), 1.5 * math.sqrt(3) * 50**2
    ),
    "l_shape_2d": Example("L shape", 2, lambda occ: _face(occ, L_CORNERS), 6400.0),
    "plate_with_holes_2d": Example("Plate with holes", 2, _plate_2d, 120 * 80 - 4 * math.pi * 8**2),
}


def write_example(name: str, folder: Path | str) -> Path:
    """Write an example as a STEP file.

    Args:
        name: Key of :data:`EXAMPLES`.
        folder: Where to write ``<name>.step``.

    Returns:
        The file written.

    Raises:
        ValueError: If there is no example of that name.
    """
    if name not in EXAMPLES:
        raise ValueError(f"no example {name!r}")
    target = Path(folder) / f"{name}.step"
    with gmsh_session() as gmsh:
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        EXAMPLES[name].build(gmsh.model.occ)
        gmsh.model.occ.synchronize()
        gmsh.write(str(target))
    return target

r"""Module: examples.make_models

Description: Create simple STEP test models in ``examples/models`` (millimetres).

3D models are solids, 2D models are single planar faces in the XY plane (load them with
dimension 2).

Example:
    python examples/make_models.py

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-20
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import gmsh

TARGET = Path(__file__).parent / "models"

Point = tuple[float, float]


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


# name -> (dimension, builder, exact volume (mm^3) or area (mm^2), None if not closed form)
MODELS: dict[str, tuple[int, Callable[[Any], object], float | None]] = {
    "cube_100": (3, lambda occ: occ.addBox(0, 0, 0, 100, 100, 100), 1e6),
    "box_100x60x40": (3, lambda occ: occ.addBox(0, 0, 0, 100, 60, 40), 240_000.0),
    "stacked_cubes": (3, _stacked_cubes, 1e6 + 50**3),
    "stepped_pyramid": (3, _stepped_pyramid, 20.0 * (100**2 + 80**2 + 60**2 + 40**2)),
    "sphere_d100": (3, lambda occ: occ.addSphere(0, 0, 0, 50), 4 / 3 * math.pi * 50**3),
    "hollow_sphere": (3, _hollow_sphere, 4 / 3 * math.pi * (50**3 - 30**3)),
    "ellipsoid": (3, _ellipsoid, 4 / 3 * math.pi * 50 * 30 * 20),
    "cylinder": (3, lambda occ: occ.addCylinder(0, 0, 0, 0, 0, 100, 40), math.pi * 40**2 * 100),
    "cone": (
        3,
        lambda occ: occ.addCone(0, 0, 0, 0, 0, 100, 50, 20),
        math.pi * 100 / 3 * (50**2 + 50 * 20 + 20**2),
    ),
    "torus": (3, lambda occ: occ.addTorus(0, 0, 0, 35, 15), 2 * math.pi**2 * 35 * 15**2),
    "tube": (3, _tube, math.pi * (40**2 - 30**2) * 100),
    "tee_pipe": (3, _tee_pipe, None),
    "hex_prism": (
        3,
        lambda occ: _prism(occ, _regular(6, 50), 60),
        1.5 * math.sqrt(3) * 50**2 * 60,
    ),
    "wedge": (3, lambda occ: _prism(occ, [(0, 0), (100, 0), (0, 60)], 40), 120_000.0),
    "l_bracket": (3, lambda occ: _prism(occ, L_CORNERS, 40), 6400.0 * 40),
    "cube_with_hole": (3, _cube_with_hole, 1e6 - math.pi * 25**2 * 100),
    "plate_with_holes": (3, _plate_with_holes, (120 * 80 - 4 * math.pi * 8**2) * 10),
    "two_bodies": (3, _two_bodies, 50**3 + 4 / 3 * math.pi * 25**3),
    "two_layer_slab": (3, _two_layer_slab, 100 * 100 * 20),
    "fibre_in_matrix": (3, _fibre_in_matrix, 100 * 100 * 50),
    "square_2d": (2, lambda occ: occ.addRectangle(0, 0, 0, 100, 100), 1e4),
    "rectangle_2d": (2, lambda occ: occ.addRectangle(0, 0, 0, 100, 60), 6000.0),
    "circle_2d": (2, lambda occ: occ.addDisk(0, 0, 0, 50, 50), math.pi * 50**2),
    "ellipse_2d": (2, lambda occ: occ.addDisk(0, 0, 0, 50, 30), math.pi * 50 * 30),
    "annulus_2d": (2, _annulus, math.pi * (50**2 - 25**2)),
    "triangle_2d": (2, lambda occ: _face(occ, [(0, 0), (100, 0), (30, 70)]), 3500.0),
    "hexagon_2d": (2, lambda occ: _face(occ, _regular(6, 50)), 1.5 * math.sqrt(3) * 50**2),
    "l_shape_2d": (2, lambda occ: _face(occ, L_CORNERS), 6400.0),
    "plate_with_holes_2d": (2, _plate_2d, 120 * 80 - 4 * math.pi * 8**2),
}


def main(target: Path = TARGET) -> None:
    """Write every model of :data:`MODELS` as ``<name>.step``.

    Args:
        target: Output directory; created if missing.
    """
    target.mkdir(parents=True, exist_ok=True)
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        for name, (_, build, _measure) in MODELS.items():
            gmsh.model.add(name)
            build(gmsh.model.occ)
            gmsh.model.occ.synchronize()
            gmsh.write(str(target / f"{name}.step"))
            gmsh.model.remove()
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    main()

r"""Module: examples.make_bracket

Description: Create the STEP model used by ``bracket.yaml``.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from pathlib import Path

import gmsh

TARGET = Path(__file__).parent / "output" / "bracket.step"


def main() -> None:
    """Write a plate with a boss and a through hole (millimetres)."""
    TARGET.parent.mkdir(exist_ok=True)
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        occ = gmsh.model.occ
        plate = occ.addBox(0, 0, 0, 40, 24, 8)
        boss = occ.addCylinder(13, 12, 8, 0, 0, 12, 8)
        body, _ = occ.fuse([(3, plate)], [(3, boss)])
        hole = occ.addCylinder(30, 12, -1, 0, 0, 10, 5)
        occ.cut(body, [(3, hole)])
        occ.synchronize()
        gmsh.write(str(TARGET))
    finally:
        gmsh.finalize()


if __name__ == "__main__":
    main()

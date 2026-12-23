r"""Module: test_materials

Description: Several solids: reading, inside fractions and material numbers.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from voxelmesh.geometry import shapes
from voxelmesh.geometry.validate import check_surface
from voxelmesh.io import load_surface

gmsh = pytest.importorskip("gmsh")


def _write(path: Path, build: Callable[[Any], None]) -> Path:
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        build(gmsh.model.occ)
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def _touching(occ: Any) -> None:
    a = occ.addBox(0, 0, 0, 40, 50, 50)
    b = occ.addBox(40, 0, 0, 60, 50, 50)
    occ.fragment([(3, a)], [(3, b)])


def _fibre(occ: Any) -> None:
    matrix = occ.addBox(0, 0, 0, 100, 100, 50)
    fibre = occ.addCylinder(50, 50, 0, 0, 0, 50, 20)
    occ.fragment([(3, matrix)], [(3, fibre)])


def _buried(occ: Any) -> None:
    outer = occ.addBox(0, 0, 0, 100, 100, 100)
    inner = occ.addBox(20, 20, 20, 40, 40, 40)
    occ.fragment([(3, outer)], [(3, inner)])


@pytest.mark.parametrize(
    ("build", "volumes"),
    [
        (_touching, [100_000.0, 150_000.0]),
        (_fibre, [20_000 * np.pi, 500_000 - 20_000 * np.pi]),
        (_buried, [64_000.0, 936_000.0]),
    ],
)
def test_cad_solids_are_closed_and_outward(
    tmp_path: Path, build: Callable[[Any], None], volumes: list[float]
) -> None:
    surface = load_surface(_write(tmp_path / "a.step", build), chord_tolerance=2e-5)
    assert len(surface.solids) == 2
    found = []
    for index, solid in enumerate(surface.solids):
        part = surface.solid_surface(index)
        report = check_surface(part)
        assert report.watertight
        assert report.oriented
        assert solid.exact_volume is not None
        assert report.volume == pytest.approx(solid.exact_volume, rel=2e-3)
        found.append(solid.exact_volume * 1e9)
    assert sorted(found) == pytest.approx(sorted(volumes), rel=1e-6)
    # Faces between the solids are not part of the boundary.
    assert check_surface(surface).watertight
    assert surface.volume() == pytest.approx(sum(volumes) * 1e-9, rel=2e-3)


def test_one_solid_has_no_list_of_solids(tmp_path: Path) -> None:
    path = _write(tmp_path / "b.step", lambda occ: occ.addBox(0, 0, 0, 1, 2, 3))
    assert load_surface(path).solids == ()


def _write_3mf(path: Path, boxes: list[tuple[str, float, float]]) -> Path:
    """One build item per box of 10 mm in y and z, from ``x0`` to ``x1`` millimetres."""
    objects, items = "", ""
    for number, (name, x0, x1) in enumerate(boxes, 1):
        box = shapes.box((x0, 0, 0), (x1, 10, 10))
        vertices = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in box.vertices)
        triangles = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in box.triangles)
        objects += (
            f'<object id="{number}" name="{name}"><mesh><vertices>{vertices}</vertices>'
            f"<triangles>{triangles}</triangles></mesh></object>"
        )
        items += f'<item objectid="{number}"/>'
    model = (
        '<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
        f"<resources>{objects}</resources><build>{items}</build></model>"
    )
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("3D/3dmodel.model", model)
    return path


def test_3mf_items_are_solids(tmp_path: Path) -> None:
    surface = load_surface(_write_3mf(tmp_path / "m.3mf", [("steel", 0, 4), ("", 4, 10)]))
    assert [s.name for s in surface.solids] == ["steel", "solid_2"]
    for index, width in enumerate((4, 6)):
        assert surface.solid_surface(index).volume() == pytest.approx(width * 100e-9)


def test_3mf_single_item_has_no_solids(tmp_path: Path) -> None:
    assert load_surface(_write_3mf(tmp_path / "m.3mf", [("a", 0, 4)])).solids == ()

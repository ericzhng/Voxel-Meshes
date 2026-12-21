r"""Tests for CAD import and auto-snap.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from voxelmesh import api
from voxelmesh.geometry.features import snap_coordinates
from voxelmesh.geometry.model import TriSurface
from voxelmesh.geometry.validate import check_surface
from voxelmesh.io import load_surface
from voxelmesh.io.cad import cad_face_ids, read_cad_face

gmsh = pytest.importorskip("gmsh")
pytestmark = pytest.mark.cad


def _write(path: Path, build: Callable[[Any], None]) -> Path:
    """Create a CAD file; lengths are millimetres."""
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        # OpenCASCADE keeps the unit of the last import for the whole process.
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        build(gmsh.model.occ)
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    return path


def _stepped(occ: Any) -> None:
    base = occ.addBox(0, 0, 0, 40, 20, 7)
    top = occ.addBox(0, 0, 7, 13, 20, 6)
    occ.fuse([(3, base)], [(3, top)])


@pytest.mark.parametrize("suffix", [".step", ".iges", ".brep"])
def test_box_units_volume_and_tags(tmp_path: Path, suffix: str) -> None:
    path = _write(tmp_path / f"box{suffix}", lambda occ: occ.addBox(0, 0, 0, 40, 20, 10))
    surface = load_surface(path, units="mm")
    assert check_surface(surface).watertight
    assert surface.volume() == pytest.approx(8e-6, rel=1e-9)
    assert surface.exact_volume == pytest.approx(8e-6, rel=1e-9)
    assert len(np.unique(surface.face_tag)) == 6
    np.testing.assert_allclose(surface.bounds()[1], [0.04, 0.02, 0.01], atol=1e-9)


def test_cylinder_volume_matches_cad(tmp_path: Path) -> None:
    path = _write(tmp_path / "c.step", lambda occ: occ.addCylinder(0, 0, 0, 0, 0, 30, 10))
    surface = load_surface(path)
    assert surface.exact_volume == pytest.approx(np.pi * 0.01**2 * 0.03, rel=1e-9)
    assert surface.volume() == pytest.approx(surface.exact_volume, rel=3e-3)


def test_auto_snap_puts_steps_on_cell_faces(tmp_path: Path) -> None:
    path = _write(tmp_path / "s.step", _stepped)
    surface = load_surface(path)
    snapped = snap_coordinates(surface, surface.vertices)
    np.testing.assert_allclose(snapped[0], [0.0, 0.013, 0.04], atol=1e-9)
    np.testing.assert_allclose(snapped[2], [0.0, 0.007, 0.013], atol=1e-9)
    job = api.job_from_dict(
        {
            "input": {"path": str(path)},
            "grid": {"h": 0.003, "auto_snap": True},
            "output": {"auto_patches": True},
        }
    )
    result = api.run(job)
    grid = result.mesh.grid
    assert np.min(np.abs(grid.nodes[0] - 0.013)) < 1e-12
    assert np.min(np.abs(grid.nodes[2] - 0.007)) < 1e-12
    # With every face on a grid plane the voxel volume is exact.
    assert result.statistics["volume_error_percent"] == pytest.approx(0.0, abs=1e-6)
    assert isinstance(result.geometry, TriSurface)
    assert len(result.statistics["patches"]) == len(np.unique(result.geometry.face_tag))
    assert "unassigned" not in result.statistics["patches"]


def test_planar_face_in_2d(tmp_path: Path) -> None:
    def plate(occ: Any) -> None:
        outer = occ.addRectangle(0, 0, 0, 40, 20)
        hole = occ.addDisk(20, 10, 0, 5, 5)
        occ.cut([(2, outer)], [(2, hole)])

    path = _write(tmp_path / "plate.step", plate)
    region = read_cad_face(path)
    area = (40 * 20 - np.pi * 25) * 1e-6
    assert region.exact_area == pytest.approx(area, rel=1e-9)
    assert region.area() == pytest.approx(area, rel=1e-3)
    assert len(np.unique(region.edge_tag)) == 5
    job = api.job_from_dict(
        {
            "input": {"path": str(path), "dimension": 2},
            "grid": {"h": 0.001},
            "output": {"auto_patches": True},
        }
    )
    result = api.run(job)
    assert result.statistics["volume_error_percent"] == pytest.approx(0.0, abs=1.0)
    patches = result.statistics["patches"]
    assert len(patches) == 5
    # Two short sides, two long sides and the staircase of the hole.
    assert sorted(patches.values()) == [20, 20, 40, 40, 40]


def test_face_choice_errors(tmp_path: Path) -> None:
    path = _write(tmp_path / "b.step", lambda occ: occ.addBox(0, 0, 0, 1, 1, 1))
    ids = cad_face_ids(path)
    assert len(ids) == 6
    with pytest.raises(ValueError, match="choose one"):
        read_cad_face(path)
    with pytest.raises(ValueError, match="no CAD face"):
        read_cad_face(path, 99)
    assert read_cad_face(path, ids[0]).area() == pytest.approx(1e-6)
    broken = tmp_path / "bad.step"
    broken.write_text("not a step file", encoding="utf-8")
    with pytest.raises(ValueError, match="CAD"):
        load_surface(broken)

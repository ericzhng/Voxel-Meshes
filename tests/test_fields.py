r"""Module: test_fields

Description: Compact array files for solvers.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest
import yaml

from voxelmesh import api
from voxelmesh.geometry import shapes
from voxelmesh.io.stl import write_stl


def _result(tmp_path: Path, **more: Any) -> Any:
    stl = tmp_path / "ball.stl"
    write_stl(shapes.sphere(0.01, 48), stl, "m")
    sets = [
        {"name": "top", "select": {"side": "e3_max"}},
        {"name": "rim", "kind": "edge", "select": {"side": "e3_max"}},
        {"name": "probe", "kind": "node", "select": {"points": [[0, 0, 0]]}},
    ]
    data = {"input": {"path": str(stl), "units": "m"}, "grid": {"h": 0.002}, "sets": sets}
    return api.run(api.job_from_dict({**data, **more}))


@pytest.mark.parametrize("suffix", [".h5", ".npz"])
def test_compact_file_reads_back(tmp_path: Path, suffix: str) -> None:
    result = _result(tmp_path, output={"distance_band": 2})
    mesh = result.mesh
    target = api.export(result, str(tmp_path / f"out/m{suffix}"))
    data = api.read_fields(target)
    assert data["format"] == "voxelmesh-fields"
    assert data["units"] == "m"
    assert int(data["dimension"]) == 3
    assert api.job_from_dict(yaml.safe_load(data["job"])).grid.h == 0.002
    for a in range(3):
        np.testing.assert_array_equal(data[f"nodes/e{a + 1}"], mesh.grid.nodes[a])
    np.testing.assert_array_equal(data["cell/mask"].astype(bool), mesh.cell_mask)
    np.testing.assert_array_equal(data["cell/fraction"], mesh.fraction)
    faces = mesh.boundary_faces
    np.testing.assert_array_equal(data["boundary/cell"], faces.cell)
    np.testing.assert_array_equal(data["boundary/axis"], faces.axis)
    assert "cell/material" not in data
    top = data["sets/top/ids"]
    assert data["sets/top/kind"] == "face"
    assert np.all(data["boundary/axis"][top] == 2)
    assert data["sets/rim/ids"].shape[1:] == (2, 3)
    assert data["sets/probe/ids"].shape == (1, 3)
    out = api.surface_distances(result, 2)
    np.testing.assert_array_equal(data["distance/cell"], out.cell)
    np.testing.assert_array_equal(data["distance/distance"], out.distance)
    np.testing.assert_array_equal(data["distance/signed"], out.signed)
    assert float(data["distance/limit"]) == pytest.approx(0.004)


def test_compact_file_is_small(tmp_path: Path) -> None:
    result = _result(tmp_path)
    compact = Path(api.export(result, str(tmp_path / "m.h5")))
    full = Path(api.export(result, str(tmp_path / "m.cgns")))
    assert compact.stat().st_size < 0.4 * full.stat().st_size
    with h5py.File(compact) as file:
        assert "distance" not in file
        assert file["cell/fraction"].compression is None or file["cell/fraction"].size >= 4096


def test_materials_and_interfaces_are_listed(tmp_path: Path) -> None:
    gmsh = pytest.importorskip("gmsh")
    path = tmp_path / "two.step"
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        a = gmsh.model.occ.addBox(0, 0, 0, 20, 20, 8)
        b = gmsh.model.occ.addBox(0, 0, 8, 20, 20, 12)
        gmsh.model.occ.fragment([(3, a)], [(3, b)])
        gmsh.model.occ.synchronize()
        gmsh.write(str(path))
    finally:
        gmsh.finalize()
    job = api.job_from_dict({"input": {"path": str(path)}, "grid": {"h": 0.004, "auto_snap": True}})
    data = api.read_fields(api.export(api.run(job), str(tmp_path / "two.h5")))
    assert len(data["material_names"]) == 2
    assert len(data["interface/axis"]) == 25
    assert set(data["interface/axis"].tolist()) == {2}
    assert sorted(data["interface/material"][0].tolist()) == [1, 2]
    np.testing.assert_array_equal(np.unique(data["cell/material"]), [1, 2])


def test_other_files_are_refused(tmp_path: Path) -> None:
    path = tmp_path / "x.npz"
    np.savez(path, a=np.zeros(3))
    with pytest.raises(ValueError, match="not a voxelmesh"):
        api.read_fields(path)
    with pytest.raises(ValueError, match="distance_band"):
        api.job_from_dict(
            {"input": {"path": "a.stl"}, "grid": {"h": 1}, "output": {"distance_band": -1}}
        )

r"""Tests for CGNS export, the pipeline and the CLI.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pytest

from voxelmesh import api
from voxelmesh.cli import main
from voxelmesh.export import read_cgns, write_cgns
from voxelmesh.geometry import shapes
from voxelmesh.io.stl import write_stl


def _job(tmp_path: Path, **overrides: Any) -> api.MeshJob:
    path = tmp_path / "sphere.stl"
    write_stl(shapes.sphere(0.01, 48), path)
    data: dict[str, Any] = {"input": {"path": str(path)}, "grid": {"h": 0.0025}}
    data.update(overrides)
    return api.job_from_dict(data)


def test_structured_round_trip(tmp_path: Path) -> None:
    result = api.run(_job(tmp_path))
    mesh = result.mesh
    assert result.statistics["volume_error_percent"] == pytest.approx(0.0, abs=8.0)
    out = tmp_path / "s.cgns"
    write_cgns(out, mesh)
    data = read_cgns(out)
    assert (data.cell_dim, data.phys_dim) == (3, 3)
    zone = data.zones["voxels"]
    assert zone.kind == "Structured"
    np.testing.assert_array_equal(zone.cell_data["CellMask"], mesh.cell_mask)
    np.testing.assert_allclose(zone.cell_data["VolumeFraction"], mesh.fraction)
    np.testing.assert_array_equal(zone.node_data["NodeMask"], mesh.node_mask())
    np.testing.assert_allclose(zone.coordinates[:, 0, 0, 0], mesh.grid.nodes[0])
    np.testing.assert_allclose(zone.coordinates[0, :, 0, 1], mesh.grid.nodes[1])
    np.testing.assert_allclose(zone.grid["NodesE3"], mesh.grid.nodes[2])
    assert zone.grid["GhostLayers"][0] == 0


def test_ghost_layers_pad_with_void(tmp_path: Path) -> None:
    mesh = api.run(_job(tmp_path)).mesh
    write_cgns(tmp_path / "g.cgns", mesh, ghost_layers=2)
    zone = read_cgns(tmp_path / "g.cgns").zones["voxels"]
    mask = zone.cell_data["CellMask"]
    assert mask.shape == tuple(n + 4 for n in mesh.grid.shape)
    assert mask.sum() == mesh.n_cells
    assert not mask[:2].any()
    assert zone.grid["GhostLayers"][0] == 2


def test_unstructured_indices_are_one_based(tmp_path: Path) -> None:
    mesh = api.run(_job(tmp_path)).mesh
    write_cgns(tmp_path / "u.cgns", mesh, layout="both")
    data = read_cgns(tmp_path / "u.cgns")
    assert set(data.zones) == {"voxels", "elements"}
    zone = data.zones["elements"]
    kind, hexes = zone.elements["Elements"]
    assert (kind, hexes.shape) == (17, (mesh.n_cells, 8))
    assert hexes.min() == 1
    assert hexes.max() == len(zone.coordinates)
    corners = zone.coordinates[hexes - 1]
    edges = corners[:, [1, 3, 4]] - corners[:, [0]]
    assert np.all(np.linalg.det(edges) > 0)


@pytest.mark.parametrize("dimension", [2, 3])
def test_coordinates_of_a_tilted_grid(tmp_path: Path, dimension: int) -> None:
    data: dict[str, Any] = {"frame": {"normal": [0.2, 0.3, 1.0], "direction": [1.0, 0.1, 0.0]}}
    if dimension == 2:
        implicit = {"f": "x**2 + 4*y**2 - 0.0001", "window": [-0.02, 0.02, -0.01, 0.01]}
        data["input"] = {"dimension": 2, "implicit": implicit}
    mesh = api.run(_job(tmp_path, **data)).mesh
    write_cgns(tmp_path / "t.cgns", mesh)
    zone = read_cgns(tmp_path / "t.cgns").zones["voxels"]
    shape = tuple(n + 1 for n in mesh.grid.shape)
    points = mesh.node_points(np.indices(shape).reshape(dimension, -1).T)
    np.testing.assert_allclose(zone.coordinates, points.reshape(*shape, 3), rtol=0, atol=1e-15)


def test_gzip_keeps_every_value(tmp_path: Path) -> None:
    sets = [{"name": "right", "select": {"normal": "+e1"}}]
    result = api.run(_job(tmp_path, grid={"h": 0.0008}, sets=sets))
    mesh = result.mesh
    for compression in ("none", "gzip"):
        write_cgns(tmp_path / f"{compression}.cgns", mesh, "both", 1, result.sets, compression)
    plain, packed = (read_cgns(tmp_path / f"{c}.cgns").zones for c in ("none", "gzip"))
    for name, zone in plain.items():
        np.testing.assert_array_equal(packed[name].coordinates, zone.coordinates)
        for key, values in zone.cell_data.items():
            np.testing.assert_array_equal(packed[name].cell_data[key], values)
        for key, (_, points, _) in zone.bcs.items():
            np.testing.assert_array_equal(packed[name].bcs[key][1], points)
    sizes = [(tmp_path / f"{c}.cgns").stat().st_size for c in ("none", "gzip")]
    assert sizes[1] < 0.5 * sizes[0]
    with h5py.File(tmp_path / "gzip.cgns") as file:
        dataset: Any = file["Base/voxels/CellData/CellMask/ data"]
        assert dataset.compression == "gzip"


def test_compression_is_a_job_setting(tmp_path: Path) -> None:
    job = _job(tmp_path, grid={"h": 0.0008}, output={"compression": "gzip"})
    api.export(api.run(job), str(tmp_path / "z.cgns"))
    with h5py.File(tmp_path / "z.cgns") as file:
        dataset: Any = file["Base/voxels/GridCoordinates/CoordinateX/ data"]
        assert dataset.compression == "gzip"
    with pytest.raises(ValueError, match="compression"):
        _job(tmp_path, output={"compression": "zip"})


@pytest.mark.web
@pytest.mark.parametrize("layout", ["structured", "unstructured"])
def test_vtk_reader_loads_the_file(tmp_path: Path, layout: str) -> None:
    pyvista = pytest.importorskip("pyvista")
    mesh = api.run(_job(tmp_path)).mesh
    out = tmp_path / f"{layout}.cgns"
    write_cgns(out, mesh, layout=layout)
    reader = pyvista.get_reader(str(out))
    reader.load_boundary_patch = False
    block = reader.read()["Base"][0]
    assert block.n_cells == (mesh.grid.n_cells if layout == "structured" else mesh.n_cells)
    kept = block.threshold(0.5, scalars="CellMask", preference="cell")
    assert kept.n_cells == mesh.n_cells
    assert kept.volume == pytest.approx(mesh.volume(), rel=1e-6)


@pytest.mark.web
@pytest.mark.parametrize("dimension", [2, 3])
def test_vtk_reader_lists_the_sets(tmp_path: Path, dimension: int) -> None:
    """VTK skips the index lists of a structured zone, so each set also has a zone of its own."""
    pyvista = pytest.importorskip("pyvista")
    sets: list[dict[str, Any]] = [
        {"name": "right", "select": {"normal": "+e1"}},
        {"name": "pin", "kind": "node", "select": {"side": "e2_min"}},
    ]
    if dimension == 3:
        sets.append({"name": "rim", "kind": "edge", "select": {"side": "e1_min"}})
    data: dict[str, Any] = {"sets": sets, "output": {"ghost_layers": 1}}
    if dimension == 2:
        implicit = {"f": "x**2 + 4*y**2 - 0.01", "window": [-0.2, 0.2, -0.1, 0.1]}
        data["input"] = {"dimension": 2, "implicit": implicit}
    result = api.run(_job(tmp_path, **data))
    out = tmp_path / "sets.cgns"
    api.export(result, str(out))

    reader = pyvista.CGNSReader(str(out))
    reader.enable_all_bases()
    blocks = reader.read()
    faces = result.mesh.boundary_faces
    ids = {item.name: item.ids for item in result.sets}
    assert set(blocks["FaceSets"].keys()) == {"right", "unassigned"}
    for name in ("right", "unassigned"):
        patch = blocks["FaceSets"][name]
        assert patch.n_cells == len(ids[name])
        sized = patch.compute_cell_sizes()
        measure = sized["Length" if dimension == 2 else "Area"]
        assert measure.sum() == pytest.approx(faces.areas(result.mesh.grid)[ids[name]].sum())
    right = blocks["FaceSets"]["right"].cell_centers().points
    centres = faces.centroids(result.mesh.grid)[ids["right"]]
    expected = result.mesh.frame.to_global(centres)
    np.testing.assert_allclose(right, expected, atol=1e-6)
    pin = blocks["NodeSets"]["pin"]
    assert (pin.n_cells, pin.n_points) == (len(ids["pin"]), len(ids["pin"]))
    if dimension == 3:
        assert blocks["EdgeSets"]["rim"].n_cells == len(ids["rim"])
    assert list(read_cgns(out).zones) == ["voxels"]


def _cgnscheck() -> str | None:
    extra = os.pathsep.join(str(Path(sys.prefix) / d) for d in ("Library/bin", "bin"))
    return shutil.which("cgnscheck", path=extra + os.pathsep + os.environ.get("PATH", ""))


@pytest.mark.cgns
@pytest.mark.skipif(_cgnscheck() is None, reason="cgnscheck (conda-forge cgns) is not installed")
def test_cgnscheck_is_clean(tmp_path: Path) -> None:
    out = tmp_path / "c.cgns"
    write_cgns(out, api.run(_job(tmp_path)).mesh, layout="both", ghost_layers=1)
    tool = _cgnscheck()
    assert tool is not None
    done = subprocess.run([tool, str(out)], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "ERROR" not in done.stdout


@pytest.mark.cgns
@pytest.mark.skipif(_cgnscheck() is None, reason="cgnscheck (conda-forge cgns) is not installed")
@pytest.mark.parametrize("layout", ["structured", "both"])
@pytest.mark.parametrize("dimension", [2, 3])
def test_cgnscheck_accepts_named_sets(tmp_path: Path, dimension: int, layout: str) -> None:
    data: dict[str, Any] = {
        "sets": [
            {"name": "right", "select": {"normal": "+e1"}},
            {"name": "rim", "kind": "edge", "select": {"side": "e1_min"}},
            {"name": "pin", "kind": "node", "select": {"side": "e2_min"}},
        ],
        "output": {"layout": layout, "ghost_layers": 1},
    }
    if dimension == 2:
        implicit = {"f": "x**2 + 4*y**2 - 0.01", "window": [-0.2, 0.2, -0.1, 0.1]}
        data["input"] = {"dimension": 2, "implicit": implicit}
    result = api.run(_job(tmp_path, **data))
    out = tmp_path / "sets.cgns"
    api.export(result, str(out))
    tool = _cgnscheck()
    assert tool is not None
    done = subprocess.run([tool, str(out)], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "ERROR" not in done.stdout


def test_file_attributes_follow_adf_mapping(tmp_path: Path) -> None:
    write_cgns(tmp_path / "a.cgns", api.run(_job(tmp_path)).mesh)
    with h5py.File(tmp_path / "a.cgns") as file:
        zone: Any = file["Base/voxels"]
        assert bytes(zone.attrs["label"]) == b"Zone_t"
        assert bytes(zone.attrs["type"]) == b"I4"
        assert " data" in zone


def test_budget_and_progress(tmp_path: Path) -> None:
    job = _job(tmp_path)
    with pytest.raises(ValueError, match="budget"):
        api.run(job, cell_budget=10)
    stages: list[float] = []
    api.run(job, progress=lambda value, _: stages.append(value))
    assert stages == sorted(stages)
    assert stages[-1] == 1.0


def test_refinement_in_job(tmp_path: Path) -> None:
    near = {"plane": {"axis": "e3", "coordinate": 0.0}}
    job = _job(
        tmp_path,
        grid={"h": 0.0025, "refinement": [{"near": near, "h_min": 0.0005, "d_max": 0.004}]},
    )
    grid = api.run(job).mesh.grid
    assert grid.sizes(2).min() <= 0.0006
    assert grid.shape[0] == 8


def test_cli(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    job = _job(tmp_path)
    yaml_path = tmp_path / "job.yaml"
    api.save_job(job, yaml_path)
    out = tmp_path / "out" / "m.cgns"
    assert main(["run", str(yaml_path), "-o", str(out)]) == 0
    assert out.is_file()
    assert "volume_error_percent" in capsys.readouterr().out
    assert main(["run", str(yaml_path)]) == 1
    assert "no output file" in capsys.readouterr().err

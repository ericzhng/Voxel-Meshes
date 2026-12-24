r"""Module: test_materials

Description: Several solids: reading, inside fractions and material numbers.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import os
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from voxelmesh import api
from voxelmesh.geometry import shapes
from voxelmesh.geometry.validate import check_surface
from voxelmesh.io import load_surface
from voxelmesh.io.cad import _join_cavities
from voxelmesh.voxelize import fraction_3d
from voxelmesh.voxelize.materials import fill_materials, fraction_regions, fraction_solids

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


def _boxes(*corners: tuple[tuple[float, ...], tuple[float, ...]]) -> tuple[Any, list[Any]]:
    """Vertices shared by several boxes, and the triangle list of each."""
    vertices, solids, offset = [], [], 0
    for low, high in corners:
        box = shapes.box(low, high)
        vertices.append(box.vertices)
        solids.append(box.triangles + offset)
        offset += len(box.vertices)
    return np.concatenate(vertices), solids


def test_fractions_touching_boxes() -> None:
    vertices, solids = _boxes(((0, 0, 0), (1.5, 2, 2)), ((1.5, 0, 0), (4, 2, 2)))
    nodes = np.arange(5.0), np.arange(3.0), np.arange(3.0)
    out = fraction_solids(vertices, solids, [1, 2], *nodes)
    np.testing.assert_allclose(out.fraction, 1.0, atol=1e-6)
    # The cell from 1 to 2 is half of each; the smaller solid keeps it.
    assert out.material[:, 0, 0].tolist() == [1, 1, 2, 2]
    np.testing.assert_allclose(out.volume, [6.0, 10.0], rtol=1e-12)
    np.testing.assert_allclose(out.covered, 0.0, atol=1e-12)


@pytest.mark.parametrize("swap", [False, True])
def test_smaller_solid_claims_an_overlap(swap: bool) -> None:
    large, small = ((0, 0, 0), (5, 2, 2)), ((4, 0, 0), (8, 2, 2))
    vertices, solids = _boxes(*((small, large) if swap else (large, small)))
    nodes = np.arange(9.0), np.arange(3.0), np.arange(3.0)
    out = fraction_solids(vertices, solids, [1, 2], *nodes)
    np.testing.assert_allclose(out.fraction, 1.0, atol=1e-6)
    small_id, large_id = (1, 2) if swap else (2, 1)
    assert out.material[:, 0, 0].tolist() == [large_id] * 4 + [small_id] * 4
    assert out.covered[large_id - 1] == pytest.approx(4.0)
    assert out.covered[small_id - 1] == pytest.approx(0.0)


def test_nested_solid_stays() -> None:
    vertices, solids = _boxes(((0, 0, 0), (4, 4, 4)), ((1, 1, 1), (3, 3, 3)))
    nodes = (np.arange(5.0),) * 3
    out = fraction_solids(vertices, solids, [1, 2], *nodes)
    np.testing.assert_allclose(out.fraction, 1.0, atol=1e-6)
    assert np.count_nonzero(out.material == 2) == 8
    assert np.count_nonzero(out.material == 1) == 56
    assert out.covered.tolist() == pytest.approx([8.0, 0.0])


def test_one_solid_matches_the_plain_kernel() -> None:
    torus = shapes.torus(1.0, 0.35).scaled(np.array([1.0, 0.8, 1.2]))
    nodes = [np.linspace(-1.5, 1.5, n) for n in (23, 17, 11)]
    plain = fraction_3d(torus.vertices, torus.triangles, *nodes)
    out = fraction_solids(torus.vertices, [torus.triangles], [1], *nodes)
    np.testing.assert_allclose(out.fraction, plain, atol=1e-6)
    np.testing.assert_array_equal(out.material > 0, plain > 1e-6)


def test_parts_of_one_material_add_up() -> None:
    vertices, solids = _boxes(
        ((0, 0, 0), (0.3, 1, 1)), ((0.3, 0, 0), (0.6, 1, 1)), ((0.6, 0, 0), (1, 1, 1))
    )
    nodes = (np.array([0.0, 1.0]),) * 3
    out = fraction_solids(vertices, solids, [2, 2, 1], *nodes)
    assert out.material.item() == 2
    assert out.fraction.item() == pytest.approx(1.0)


def test_fill_materials_reaches_every_kept_cell() -> None:
    material = np.array([[3, 0, 0, 0, 2]], np.int32)
    mask = np.array([[True, True, True, False, False]])
    assert fill_materials(material, mask).tolist() == [[3, 3, 3, 0, 0]]
    assert fill_materials(np.zeros((1, 3), np.int32), np.ones((1, 3), bool)).tolist() == [[1, 1, 1]]


def _job(path: Path, h: float, **more: Any) -> Any:
    return api.job_from_dict(
        {"input": {"path": str(path)}, "grid": {"h": h, "auto_snap": True}, **more}
    )


def _table(result: Any) -> dict[str, tuple[int, float]]:
    """Cells and volume in mm^3 of each material."""
    return {m["name"]: (m["cells"], m["volume"] * 1e9) for m in result.statistics["materials"]}


def _overlapping(occ: Any) -> None:
    occ.addBox(0, 0, 0, 50, 50, 50)
    occ.addBox(40, 0, 0, 50, 50, 50)


@pytest.mark.parametrize(("build", "given"), [(_touching, None), (_overlapping, ["solid_2"])])
def test_overlapped_solids_are_listed(
    tmp_path: Path, build: Callable[[Any], None], given: list[str] | None
) -> None:
    result = api.run(_job(_write(tmp_path / "a.step", build), 0.01))
    assert result.statistics.get("overlapped_solids") == given


@pytest.mark.parametrize(
    ("build", "volumes"),
    [
        (_touching, [100_000.0, 150_000.0]),
        (_buried, [936_000.0, 64_000.0]),
        # Two 50 mm boxes sharing 10 mm: of equal ones the first keeps it.
        (_overlapping, [125_000.0, 100_000.0]),
    ],
)
def test_run_gives_each_material_its_volume(
    tmp_path: Path, build: Callable[[Any], None], volumes: list[float]
) -> None:
    path = _write(tmp_path / "a.step", build)
    result = api.run(_job(path, 0.01))
    total = sum(volumes)
    assert result.statistics["volume"] * 1e9 == pytest.approx(total, rel=1e-6)
    assert result.statistics["geometry_volume"] * 1e9 == pytest.approx(total, rel=1e-6)
    rows = result.statistics["materials"]
    assert sorted(m["volume"] * 1e9 for m in rows) == pytest.approx(sorted(volumes), rel=1e-6)
    for row in rows:
        assert row["volume_error_percent"] == pytest.approx(0.0, abs=1e-4)
    mesh = result.mesh
    assert mesh.material is not None
    np.testing.assert_array_equal(mesh.material > 0, mesh.cell_mask)


def test_materials_group_and_name_solids(tmp_path: Path) -> None:
    path = _write(tmp_path / "a.step", _touching)
    names = [s.name for s in load_surface(path).solids]
    assert names == ["solid_1", "solid_2"]  # not the STEP writer's automatic label
    grouped = api.run(_job(path, 0.01, materials=[{"name": "steel", "solids": [1, 2]}]))
    assert _table(grouped) == {"steel": (250, pytest.approx(250_000.0))}
    second = api.run(_job(path, 0.01, materials=[{"name": "copper", "solids": [2]}]))
    assert second.mesh.material_names == ("copper", names[0])
    for wanted in ([3], ["nothing"]):
        with pytest.raises(ValueError, match="no solid"):
            api.run(_job(path, 0.01, materials=[{"name": "a", "solids": wanted}]))
    twice = [{"name": "a", "solids": [1]}, {"name": "b", "solids": [1]}]
    with pytest.raises(ValueError, match="two materials"):
        api.run(_job(path, 0.01, materials=twice))


def test_materials_need_several_solids(tmp_path: Path) -> None:
    path = _write(tmp_path / "b.step", lambda occ: occ.addBox(0, 0, 0, 10, 10, 10))
    assert api.run(_job(path, 0.005)).mesh.material is None
    with pytest.raises(ValueError, match="several solids"):
        api.run(_job(path, 0.005, materials=[{"name": "a", "solids": [1]}]))


@pytest.mark.parametrize("layout", ["structured", "unstructured"])
def test_cgns_holds_materials(tmp_path: Path, layout: str) -> None:
    path = _write(tmp_path / "a.step", _buried)
    names = ["shell", "core é"]
    materials = [{"name": name, "solids": [i]} for i, name in enumerate(names, 1)]
    result = api.run(_job(path, 0.02, materials=materials, output={"layout": layout}))
    target = api.export(result, str(tmp_path / "m.cgns"))
    zone = next(iter(api.read_cgns(target).zones.values()))
    assert zone.materials == names
    assert set(zone.grid) >= {"Origin", "NodesE1"}
    ids = zone.cell_data["MaterialID"]
    totals = sorted([np.count_nonzero(ids == 1), np.count_nonzero(ids == 2)])
    assert totals == [8, 117]
    pv = pytest.importorskip("pyvista")
    reader = pv.get_reader(target)
    reader.load_boundary_patch = False
    block = reader.read()["Base"][0]
    values = block.cell_data["MaterialID"]
    assert np.count_nonzero(values) == 125
    extra = os.pathsep.join(str(Path(sys.prefix) / d) for d in ("Library/bin", "bin"))
    checker = shutil.which("cgnscheck", path=extra + os.pathsep + os.environ.get("PATH", ""))
    if checker:
        out = subprocess.run([checker, target], capture_output=True, text=True, check=False)
        assert "ERROR" not in out.stdout


def test_sets_by_material_and_interface(tmp_path: Path) -> None:
    path = _write(tmp_path / "a.step", _touching)
    materials = [{"name": "left", "solids": [1]}, {"name": "right", "solids": [2]}]
    rules = [
        {"name": "end", "select": {"material": "left", "side": "e1_min"}},
        {"name": "skin", "select": {"material": 2}},
        {"name": "body", "kind": "node", "select": {"material": "left"}},
        {"name": "joint", "kind": "node", "select": {"interface": ["left", "right"]}},
        {"name": "other", "kind": "node", "select": {"interface": "right"}},
    ]
    result = api.run(_job(path, 0.01, materials=materials, sets=rules))
    sizes = result.statistics["patches"]
    # Cells of 10 mm: left is 4 x 5 x 5, right 6 x 5 x 5.
    assert sizes["end"] == 25
    assert sizes["skin"] == 25 + 4 * 6 * 5
    assert sizes["body"] == 5 * 6 * 6
    assert sizes["joint"] == sizes["other"] == 36
    assert result.statistics["interface_faces"] == 25
    mesh = result.mesh
    assert mesh.material is not None
    faces = api.interface_faces(mesh.material)
    assert set(faces.axis.tolist()) == {0}
    assert set(faces.index[:, 0].tolist()) == {4}
    np.testing.assert_array_equal(mesh.material[tuple(faces.cell.T)], 1)


@pytest.mark.parametrize(
    ("kind", "select", "message"),
    [
        ("face", {"material": "gold"}, "no material"),
        ("face", {"interface": [1, 2]}, "kind: node"),
        ("node", {"interface": [1, 2, 3]}, "one material or a pair"),
    ],
)
def test_bad_material_selectors(
    tmp_path: Path, kind: str, select: dict[str, Any], message: str
) -> None:
    path = _write(tmp_path / "a.step", _touching)
    rule = {"name": "s", "kind": kind, "select": select}
    with pytest.raises(ValueError, match=message):
        api.run(_job(path, 0.01, sets=[rule]))


def _two_faces(occ: Any) -> None:
    a = occ.addRectangle(0, 0, 0, 40, 50)
    b = occ.addRectangle(40, 0, 0, 60, 50)
    occ.fragment([(2, a)], [(2, b)])


def _disk_in_square(occ: Any) -> None:
    square = occ.addRectangle(0, 0, 0, 100, 100)
    disk = occ.addDisk(50, 50, 0, 20, 20)
    occ.fragment([(2, square)], [(2, disk)])


def _overlapping_faces(occ: Any) -> None:
    occ.addRectangle(0, 0, 0, 50, 50)
    occ.addRectangle(40, 0, 0, 40, 50)


def _flat_job(path: Path, h: float, **more: Any) -> Any:
    return api.job_from_dict(
        {
            "input": {"path": str(path), "dimension": 2},
            "grid": {"h": h, "auto_snap": True},
            **more,
        }
    )


@pytest.mark.parametrize(
    ("build", "areas", "rel"),
    [
        (_two_faces, [2_000.0, 3_000.0], 1e-6),
        (_disk_in_square, [400 * np.pi, 10_000 - 400 * np.pi], 1e-2),
        (_overlapping_faces, [2_000.0, 2_000.0], 1e-6),
    ],
)
def test_flat_faces_are_materials(
    tmp_path: Path, build: Callable[[Any], None], areas: list[float], rel: float
) -> None:
    result = api.run(_flat_job(_write(tmp_path / "f.step", build), 0.001))
    rows = result.statistics["materials"]
    assert sorted(m["volume"] * 1e6 for m in rows) == pytest.approx(sorted(areas), rel=rel)
    assert result.statistics["volume"] * 1e6 == pytest.approx(sum(areas), rel=1e-4)
    assert result.statistics["geometry_volume"] * 1e6 == pytest.approx(sum(areas), rel=1e-4)
    mesh = result.mesh
    assert mesh.material is not None
    np.testing.assert_array_equal(mesh.material > 0, mesh.cell_mask)


def test_one_face_of_several_can_still_be_chosen(tmp_path: Path) -> None:
    path = _write(tmp_path / "f.step", _two_faces)
    job = _flat_job(path, 0.01)
    job.input.cad_face = api.cad_face_ids(path)[0]
    result = api.run(job)
    assert result.mesh.material is None
    assert result.statistics["volume"] == pytest.approx(2_000e-6)


@pytest.mark.parametrize("height", [10.0, 40.0])
def test_a_plane_cut_keeps_the_materials(tmp_path: Path, height: float) -> None:
    def build(occ: Any) -> None:
        # The third solid lies above the lower cut only.
        a = occ.addBox(0, 0, 0, 40, 50, 30)
        b = occ.addBox(40, 0, 0, 60, 50, 30)
        c = occ.addBox(0, 0, 30, 100, 50, 30)
        occ.fragment([(3, a)], [(3, b), (3, c)])

    path = _write(tmp_path / "a.step", build)
    cut = {"point": [0, 0, height * 1e-3], "normal": [0, 0, 1]}
    job = api.job_from_dict(
        {"input": {"path": str(path), "dimension": 2, "slice": cut}, "grid": {"h": 0.01}}
    )
    result = api.run(job)
    assert result.mesh.material is not None
    areas = [m["volume"] * 1e6 for m in result.statistics["materials"]]
    expected = [2_000.0, 3_000.0, 0.0] if height < 30 else [0.0, 0.0, 5_000.0]
    assert areas == pytest.approx(expected)


def test_regions_claim_by_size() -> None:
    def square(x0: float, x1: float, at: int) -> tuple[Any, Any]:
        points = np.array([[x0, 0.0], [x1, 0.0], [x1, 1.0], [x0, 1.0]])
        return points, at + np.array([[0, 1], [1, 2], [2, 3], [3, 0]])

    a, large = square(0.0, 3.5, 0)
    b, small = square(1.0, 2.0, 4)
    nodes = np.arange(5.0), np.array([0.0, 1.0])
    out = fraction_regions(np.concatenate([a, b]), [large, small], [1, 2], *nodes)
    assert out.material[:, 0].tolist() == [1, 2, 1, 1]
    np.testing.assert_allclose(out.fraction[:, 0], [1, 1, 1, 0.5], atol=1e-6)
    np.testing.assert_allclose(out.volume, [3.5, 1.0])
    np.testing.assert_allclose(out.covered, [1.0, 0.0], atol=1e-6)


@pytest.mark.parametrize("shift", [0.0, 0.1, 12345.6])
def test_equal_overlapping_solids_go_to_the_first(shift: float) -> None:
    corners = ((shift, 0, 0), (shift + 0.3, 1, 1)), ((shift + 0.2, 0, 0), (shift + 0.5, 1, 1))
    vertices, solids = _boxes(*corners)
    nodes = shift + np.linspace(0, 0.5, 6), np.array([0.0, 1.0]), np.array([0.0, 1.0])
    out = fraction_solids(vertices, solids, [1, 2], *nodes)
    assert out.material[:, 0, 0].tolist() == [1, 1, 1, 2, 2]


def test_a_hollow_body_is_one_solid(tmp_path: Path) -> None:
    def hollow(occ: Any) -> None:
        cube = occ.addBox(0, 0, 0, 100, 100, 100)
        inner = occ.addBox(20, 20, 20, 40, 40, 40)
        occ.cut([(3, cube)], [(3, inner)])

    surface = load_surface(_write(tmp_path / "h.step", hollow))
    assert surface.solids == ()
    assert surface.volume() == pytest.approx(936_000e-9)


def test_cavities_read_as_solids_are_joined() -> None:
    # As newer OpenCASCADE reads a box nested in a box nested in a box.
    boxes = [(0.0,) * 3 + (9.0,) * 3] * 2 + [(1.0,) * 3 + (8.0,) * 3] * 2
    boxes = [*boxes, (2.0,) * 3 + (7.0,) * 3]
    boxes[1] = boxes[2]  # the cavity of the outer box
    boxes[3] = boxes[4]  # the cavity of the middle one
    bounds = [[1], [2], [2], [3], [3]]
    kept, faces, volumes = _join_cavities(bounds, [729.0, -343.0, 343.0, -125.0, 125.0], boxes)
    assert kept == [0, 2, 4]
    assert faces == [[1, 2], [2, 3], [3]]
    assert volumes == [386.0, 218.0, 125.0]

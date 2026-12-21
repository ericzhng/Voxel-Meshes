r"""Tests for surfaces, validation and tessellated readers.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import zipfile
from pathlib import Path

import numpy as np
import pytest

from voxelmesh import api
from voxelmesh.geometry import TriSurface, shapes
from voxelmesh.geometry.validate import check_surface, require_closed
from voxelmesh.io import load_surface
from voxelmesh.io.stl import write_stl


@pytest.mark.parametrize(
    ("surface", "volume", "rtol"),
    [
        (shapes.box((0, 0, 0), (1, 2, 3)), 6.0, 1e-12),
        (shapes.sphere(1.0, 96), 4 * np.pi / 3, 5e-3),
        (shapes.cylinder(1.0, 2.0, 96), 2 * np.pi, 2e-3),
        (shapes.torus(1.0, 0.25, 96), 2 * np.pi**2 * 0.25**2, 5e-3),
    ],
)
def test_shapes_are_closed_with_right_volume(
    surface: TriSurface, volume: float, rtol: float
) -> None:
    report = check_surface(surface)
    assert report.watertight
    assert report.oriented
    assert report.volume == pytest.approx(volume, rel=rtol)


def test_defects_are_reported() -> None:
    box = shapes.box()
    with pytest.raises(ValueError, match="watertight"):
        require_closed(TriSurface.create(box.vertices, box.triangles[1:]))
    flipped = box.triangles.copy()
    flipped[0] = flipped[0, ::-1]
    with pytest.raises(ValueError, match="orientation"):
        require_closed(TriSurface.create(box.vertices, flipped))
    inside_out = TriSurface.create(box.vertices, box.triangles[:, ::-1])
    assert require_closed(inside_out).volume() == pytest.approx(1.0)
    with pytest.raises(ValueError, match="finite"):
        TriSurface.create(box.vertices * np.nan, box.triangles)


def test_stl_round_trip_binary_and_ascii(tmp_path: Path) -> None:
    box = shapes.box((0, 0, 0), (0.01, 0.02, 0.03))
    binary = tmp_path / "b.stl"
    write_stl(box, binary, units="mm")
    loaded = load_surface(binary, units="mm")
    assert len(loaded.vertices) == 8
    assert loaded.volume() == pytest.approx(6e-6, rel=1e-6)
    lines = ["solid s"]
    for tri in box.corners:
        lines += ["facet normal 0 0 0", "outer loop"]
        lines += [f"vertex {x} {y} {z}" for x, y, z in tri]
        lines += ["endloop", "endfacet"]
    ascii_path = tmp_path / "a.stl"
    ascii_path.write_text("\n".join([*lines, "endsolid s"]), encoding="utf-8")
    assert load_surface(ascii_path, units="m").volume() == pytest.approx(6e-6)


def test_obj_groups_quads_and_negative_indices(tmp_path: Path) -> None:
    v = ["0 0 0", "1 0 0", "1 1 0", "0 1 0", "0 0 1", "1 0 1", "1 1 1", "0 1 1"]
    quads = ["1 4 3 2", "5 6 7 8", "1 2 6 5", "2 3 7 6", "3 4 8 7", "-5 -8 -4 -1"]
    text = [f"v {p}" for p in v]
    text += ["g bottom", f"f {quads[0]}", "g rest"] + [f"f {q}" for q in quads[1:]]
    path = tmp_path / "c.obj"
    path.write_text("\n".join(text), encoding="utf-8")
    surface = load_surface(path, units="m")
    assert require_closed(surface).volume() == pytest.approx(1.0)
    assert surface.tag_names == {1: "bottom", 2: "rest"}


def test_3mf_units_and_transforms(tmp_path: Path) -> None:
    box = shapes.box()
    vertices = "".join(f'<vertex x="{x}" y="{y}" z="{z}"/>' for x, y, z in box.vertices)
    triangles = "".join(f'<triangle v1="{a}" v2="{b}" v3="{c}"/>' for a, b, c in box.triangles)
    model = (
        '<model unit="centimeter" '
        'xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02"><resources>'
        f'<object id="1"><mesh><vertices>{vertices}</vertices>'
        f"<triangles>{triangles}</triangles></mesh></object>"
        '<object id="2"><components>'
        '<component objectid="1" transform="-2 0 0 0 1 0 0 0 1 0 0 0"/></components></object>'
        '</resources><build><item objectid="2" transform="1 0 0 0 1 0 0 0 1 10 0 0"/></build>'
        "</model>"
    )
    path = tmp_path / "m.3mf"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("3D/3dmodel.model", model)
    surface = load_surface(path)
    low, high = surface.bounds()
    np.testing.assert_allclose(low, [0.08, 0, 0], atol=1e-12)
    np.testing.assert_allclose(high, [0.10, 0.01, 0.01], atol=1e-12)
    assert surface.volume() == pytest.approx(2e-6)


def test_bad_files(tmp_path: Path) -> None:
    path = tmp_path / "x.stl"
    path.write_bytes(b"garbage")
    with pytest.raises(ValueError, match="STL"):
        load_surface(path)
    with pytest.raises(FileNotFoundError):
        load_surface(tmp_path / "missing.stl")


def test_input_scale_stretches_the_loaded_model(tmp_path: Path) -> None:
    path = tmp_path / "box.stl"
    write_stl(shapes.box((0, 0, 0), (0.01, 0.02, 0.03)), path, "m")
    job = api.job_from_dict(
        {
            "input": {"path": str(path), "units": "m", "scale": [2.0, 1.0, 0.5]},
            "grid": {"h": 0.005},
        }
    )
    surface = api.load_geometry(job)
    low, high = surface.bounds()
    assert high == pytest.approx([0.02, 0.02, 0.015], rel=1e-6)
    assert low == pytest.approx([0, 0, 0], abs=1e-12)
    assert api.job_from_dict(api.job_to_dict(job)).input.scale == [2.0, 1.0, 0.5]


@pytest.mark.parametrize("bad", [[1.0, 1.0], [0.0, 1.0, 1.0], [1.0, -2.0, 1.0]])
def test_input_scale_must_be_three_positive_numbers(bad: list[float]) -> None:
    data = {"input": {"path": "x.stl", "scale": bad}, "grid": {"h": 0.005}}
    with pytest.raises(ValueError, match=r"input\.scale"):
        api.job_from_dict(data)

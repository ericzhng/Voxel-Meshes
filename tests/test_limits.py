r"""Tests for the upper limits on a job.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import zipfile
from pathlib import Path
from typing import Any

import pytest

from voxelmesh import api, limits
from voxelmesh.geometry import shapes
from voxelmesh.io import load_surface
from voxelmesh.io.stl import write_stl


def _job(path: Path | str = "m.stl", **data: Any) -> api.MeshJob:
    return api.job_from_dict({"input": {"path": str(path)}, "grid": {"h": 0.01}, **data})


@pytest.mark.parametrize(
    ("data", "key"),
    [
        ({"voxelize": {"samples_per_axis": 17}}, "samples_per_axis"),
        ({"voxelize": {"samples_per_axis": 0}}, "samples_per_axis"),
        ({"output": {"ghost_layers": 17}}, "ghost_layers"),
        ({"output": {"ghost_layers": -1}}, "ghost_layers"),
    ],
)
def test_job_values_are_bounded(data: dict[str, Any], key: str) -> None:
    with pytest.raises(ValueError, match=key):
        _job(**data)


def test_formula_resolution_is_bounded() -> None:
    implicit = {"f": "x**2 + y**2 - 1", "window": [-2, 2, -2, 2], "resolution": 100_000}
    with pytest.raises(ValueError, match="resolution"):
        api.job_from_dict({"input": {"dimension": 2, "implicit": implicit}, "grid": {"h": 0.1}})


def test_large_files_and_surfaces_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "s.stl"
    write_stl(shapes.sphere(0.01, 24), path)
    monkeypatch.setattr(limits, "MAX_TRIANGLES", 100)
    with pytest.raises(ValueError, match="triangles"):
        load_surface(path)
    monkeypatch.setattr(limits, "MAX_FILE_BYTES", 1000)
    with pytest.raises(ValueError, match="limit"):
        load_surface(path)
    with pytest.raises(ValueError, match="limit"):
        api.load_geometry(_job(path))
    with pytest.raises(ValueError, match="limit"):
        api.detect_dimension(path)


def test_3mf_components_cannot_multiply_without_bound(tmp_path: Path) -> None:
    # Every object holds the previous one twice: 2**20 copies of one triangle.
    mesh = (
        '<mesh><vertices><vertex x="0" y="0" z="0"/><vertex x="1" y="0" z="0"/>'
        '<vertex x="0" y="1" z="0"/></vertices><triangles><triangle v1="0" v2="1" v3="2"/>'
        "</triangles></mesh>"
    )
    objects = [f'<object id="0">{mesh}</object>']
    for i in range(1, 21):
        part = f'<component objectid="{i - 1}"/>'
        objects.append(f'<object id="{i}"><components>{part}{part}</components></object>')
    model = (
        '<model xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">'
        f'<resources>{"".join(objects)}</resources><build><item objectid="20"/></build></model>'
    )
    path = tmp_path / "bomb.3mf"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("3D/3dmodel.model", model)
    with pytest.raises(ValueError, match="meshes"):
        load_surface(path)

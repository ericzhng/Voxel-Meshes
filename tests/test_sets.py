r"""Tests for set selectors, project files and CGNS boundary patches.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from voxelmesh import api
from voxelmesh.export import read_cgns
from voxelmesh.geometry import shapes
from voxelmesh.mesh.topology import boundary_faces, face_edges
from voxelmesh.pipeline import MeshResult

BOX = shapes.box((0, 0, 0), (0.4, 0.3, 0.2))


def _run(sets: list[dict[str, Any]], h: float = 0.1, **output: Any) -> MeshResult:
    job = api.job_from_dict(
        {"input": {"path": "unused.stl"}, "grid": {"h": h}, "sets": sets, "output": output}
    )
    return api.run(job, geometry=BOX)


def _sizes(result: MeshResult) -> dict[str, int]:
    return result.statistics["patches"]


@pytest.mark.parametrize(
    ("select", "count"),
    [
        ({"side": "e1_min"}, 6),
        ({"side": "e3_max"}, 12),
        ({"normal": "+e3"}, 12),
        ({"normal": [0, 0, -1], "angle_deg": 10}, 12),
        ({"box": [[-1, -1, 0.2], [0.15, 1, 0.2]]}, 6),
        ({"sphere": {"center": [0, 0, 0], "radius": 0.08}}, 3),
        ({"half_space": {"point": [0.3, 0, 0], "normal": [1, 0, 0]}}, 16),
        ({"cad_faces": [1]}, 6),
        ({"cad_faces": [5, 6]}, 24),
        ({"normal": "+e3", "half_space": {"point": [0.2, 0, 0], "normal": [1, 0, 0]}}, 6),
        ({"points": [[0.0, 0.05, 0.05]]}, 1),
        ({"ids": [0, 1, 10_000]}, 2),
    ],
)
def test_face_selectors_on_a_box(select: dict[str, Any], count: int) -> None:
    assert _sizes(_run([{"name": "s", "select": select}]))["s"] == count


def test_booleans_edges_nodes_and_coverage() -> None:
    result = _run(
        [
            {"name": "top", "select": {"side": "e3_max"}},
            {"name": "left", "select": {"side": "e1_min"}},
            {"name": "both", "select": {"union": ["top", "left"]}},
            {"name": "rest", "select": {"difference": ["both", "left"]}},
            {"name": "rim", "kind": "edge", "select": {"between": ["top", "left"]}},
            {"name": "top_nodes", "kind": "node", "select": {"from": "top"}},
            {
                "name": "probe",
                "kind": "node",
                "select": {"sphere": {"center": [0.2, 0.1, 0.1], "radius": 0.01}},
            },
        ]
    )
    sizes = _sizes(result)
    assert (sizes["both"], sizes["rest"], sizes["rim"]) == (18, 12, 3)
    assert (sizes["top_nodes"], sizes["probe"]) == (20, 1)
    faces = boundary_faces(result.mesh.cell_mask)
    covered = np.unique(np.concatenate([s.ids for s in result.sets if s.kind == "face"]))
    np.testing.assert_array_equal(covered, np.arange(len(faces)))


def test_rules_are_reevaluated_after_remesh() -> None:
    rules = [{"name": "top", "select": {"normal": "+e3"}}]
    assert _sizes(_run(rules, h=0.1))["top"] == 12
    assert _sizes(_run(rules, h=0.05))["top"] == 48


def test_auto_patches() -> None:
    sizes = _sizes(_run([], auto_patches=True))
    assert [sizes[f"face_{i}"] for i in range(1, 7)] == [6, 6, 8, 8, 12, 12]
    assert "unassigned" not in sizes


def test_boundary_edges_of_a_box() -> None:
    mask = np.ones((2, 1, 1), bool)
    edges, per_face = face_edges(boundary_faces(mask), mask.shape)
    assert len(edges) == 20
    assert per_face.shape == (10, 4)
    assert np.all(np.bincount(per_face.ravel()) == 2)


@pytest.mark.parametrize(
    "select", [{"bogus": 1}, {"side": "e4_min"}, {"cad_faces": [99]}, {}, {"from": "later"}]
)
def test_bad_rules(select: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match=r"."):
        _run([{"name": "s", "select": select}])


def test_cgns_boundary_patches(tmp_path: Path) -> None:
    rules = [
        {"name": "top", "select": {"normal": "+e3"}},
        {"name": "corner", "select": {"sphere": {"center": [0, 0, 0], "radius": 0.08}}},
        {"name": "pin", "kind": "node", "select": {"points": [[0.4, 0.3, 0.2]]}},
        {
            "name": "rim",
            "kind": "edge",
            "select": {"between": [{"side": "e3_max"}, {"side": "e1_min"}]},
        },
    ]
    result = _run(rules, layout="both", ghost_layers=1)
    out = tmp_path / "p.cgns"
    api.export(result, str(out))
    data = read_cgns(out)
    assert set(data.families) == {"top", "corner", "pin", "rim", "unassigned"}
    zone = data.zones["voxels"]
    location, points, family = zone.bcs["top"]
    assert (location, family, points.shape) == ("KFaceCenter", "top", (12, 3))
    # 1-based, shifted by the ghost layer: cells 2..5 x 2..4, top node plane 4.
    np.testing.assert_array_equal(points.min(axis=0), [2, 2, 4])
    np.testing.assert_array_equal(points.max(axis=0), [5, 4, 4])
    assert {"corner_IFace", "corner_JFace", "corner_KFace"} <= set(zone.bcs)
    np.testing.assert_array_equal(zone.bcs["pin"][1], [[6, 5, 4]])
    assert zone.subregions["rim"][1].shape == (6, 3)
    elements = data.zones["elements"]
    _, boundary = elements.elements["Boundary"]
    _, ids, _ = elements.bcs["top"]
    nodes = elements.coordinates[
        boundary[ids[:, 0] - elements.elements["Elements"][1].shape[0] - 1] - 1
    ]
    np.testing.assert_allclose(nodes[..., 2], 0.2)


def test_project_round_trip(tmp_path: Path) -> None:
    result = _run([{"name": "top", "select": {"normal": "+e3"}}])
    path = tmp_path / "project.yaml"
    api.save_project(path, result.job, result.sets, result.statistics)
    assert api.load_project(path) == result.job

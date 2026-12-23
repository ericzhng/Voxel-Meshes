"""Set rules and refinement zones built from the fields of the page."""

from pathlib import Path
from typing import Any

import pytest

from voxelmesh.geometry import shapes

pytest.importorskip("trame")
pytest.importorskip("pyvista")

from test_web import write_stl
from voxelmesh_web.controller import Controller
from voxelmesh_web.forms import allowed_rule, form_state, refinement_zone, set_rule
from voxelmesh_web.render import Scene

pytestmark = pytest.mark.web


def _fields(**changes: Any) -> dict[str, Any]:
    return {**form_state(), "dimension": 3, **changes}


@pytest.mark.parametrize(
    ("changes", "rule"),
    [
        ({"set_type": "normal"}, {"normal": "+e3"}),
        ({"set_type": "normal", "rule_angle": "30"}, {"normal": "+e3", "angle_deg": 30.0}),
        ({"set_type": "side", "rule_side": "e1_min"}, {"side": "e1_min"}),
        (
            {"set_type": "box", "rule_x0": "5"},
            {"box": [[5.0, 0.0, 0.0], [40.0, 30.0, 20.0]]},
        ),
        (
            {"set_type": "sphere", "rule_radius": "4", "rule_cz": "20"},
            {"sphere": {"center": [20.0, 15.0, 20.0], "radius": 4.0}},
        ),
        (
            {"set_type": "half_space", "rule_normal": "-y", "rule_cy": "3"},
            {"half_space": {"point": [20.0, 3.0, 10.0], "normal": [0.0, -1.0, 0.0]}},
        ),
        ({"set_type": "cad_faces", "rule_faces": [3, 4]}, {"cad_faces": [3, 4]}),
        ({"set_type": "material", "rule_material": "steel"}, {"material": "steel"}),
        ({"set_type": "interface", "rule_material": "a"}, {"interface": "a"}),
        (
            {"set_type": "interface", "rule_material": "a", "rule_material_2": "b"},
            {"interface": ["a", "b"]},
        ),
        ({"set_type": "from", "rule_set": "top"}, {"from": "top"}),
        ({"set_type": "between", "rule_first": "a", "rule_second": "b"}, {"between": ["a", "b"]}),
        ({"set_type": "difference", "rule_sets": ["a", "b"]}, {"difference": ["a", "b"]}),
    ],
)
def test_rule_of_each_kind(changes: dict[str, Any], rule: dict[str, Any]) -> None:
    box = [0.0, 0.0, 0.0, 40.0, 30.0, 20.0]
    assert set_rule(_fields(model_box=box, **changes)) == rule


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"set_type": "normal", "rule_angle": "x"}, "angle: enter a number"),
        ({"set_type": "box"}, "X from: enter a number"),  # no model to take the end from
        ({"set_type": "sphere"}, "radius: enter a number"),
        ({"set_type": "cad_faces"}, "choose one or more CAD faces"),
        ({"set_type": "material"}, "choose a material"),
        ({"set_type": "union"}, "choose one or more sets"),
        ({"set_type": "between", "rule_first": "a"}, "choose the second face set"),
    ],
)
def test_missing_field_is_named(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        set_rule(_fields(**changes))


def test_zone_of_each_kind() -> None:
    size = {"zone_h_min": "2", "zone_d_max": "8"}
    ends = {"h_min": 2.0, "d_min": 0.0, "d_max": 8.0}
    plane = refinement_zone(_fields(zone_axis="e2", zone_at="5", **size))
    assert plane == {"near": {"plane": {"axis": "e2", "coordinate": 5.0}}, **ends}
    box = [0.0, 0.0, 0.0, 40.0, 30.0, 20.0]
    zone = refinement_zone(_fields(zone_kind="box", zone_x1="10", grid_box=box, **size))
    assert zone["near"] == {"box": [[0.0, 0.0, 0.0], [10.0, 30.0, 20.0]]}
    flat = _fields(zone_kind="box", grid_box=[0.0, 0.0, 40.0, 30.0], dimension=2, **size)
    assert refinement_zone(flat)["near"] == {"box": [[0.0, 0.0], [40.0, 30.0]]}
    faces = refinement_zone(_fields(zone_kind="cad_faces", zone_faces=[1], **size))
    assert faces["near"] == {"cad_faces": [1]}
    with pytest.raises(ValueError, match="smallest cell size"):
        refinement_zone(_fields(zone_at="0"))


def test_rule_that_does_not_fit_the_set_kind_falls_back() -> None:
    assert allowed_rule("normal", "face") == "normal"
    assert allowed_rule("normal", "node") == "side"
    assert allowed_rule("box", "edge") == "box"


def test_forms_on_a_model(tmp_path: Path) -> None:
    path = tmp_path / "box.stl"
    write_stl(shapes.box((0, 0, 0), (0.04, 0.03, 0.02)), path)
    session = Controller({}, Scene())
    session.state.update(file_path=str(path), n="", h="10")
    session.load()
    assert session.state["model_box"] == pytest.approx([0, 0, 0, 40, 30, 20])
    assert session.state["grid_box"] == pytest.approx([0, 0, 0, 40, 30, 20])
    assert session.state["face_items"] == [{"title": "Face 0", "value": 0}]

    session.state.update(zone_kind="box", zone_x1="10", zone_h_min="5")
    session.add_refinement()
    session.apply()
    assert session.result is not None
    assert session.result.mesh.n_cells > 24  # finer near the low end of e1

    session.state.update(set_name="low", set_type="box", rule_x1="0")
    session.add_rule_set()
    session.state.update(set_name="cad", set_type="cad_faces", rule_faces=[0])
    session.add_rule_set()
    low, every = (next(s for s in session.result.sets if s.name == n) for n in ("low", "cad"))
    assert 0 < len(low.ids) < len(every.ids)

    session.state.update(node="sets")
    session.redraw()
    assert session.scene._actors["chosen_faces"].visibility
    session.state.update(node="results")
    session.redraw()
    assert not session.scene._actors["chosen_faces"].visibility

    session.new_project()
    assert session.state["zone_x1"] == ""
    assert session.state["rule_faces"] == []
    assert session.state["model_box"] == []
    assert session.state["face_items"] == []

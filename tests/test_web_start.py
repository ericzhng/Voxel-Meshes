"""The examples of the start page."""

from pathlib import Path

import pytest

from voxelmesh import api

pytest.importorskip("trame")
pytest.importorskip("pyvista")
pytest.importorskip("gmsh")

from voxelmesh_web.controller import Controller
from voxelmesh_web.views.start import example_items
from voxelmesh_web.workspace import Workspace

pytestmark = [pytest.mark.web, pytest.mark.cad]
_STATIC = Path(__file__).parents[1] / "src" / "voxelmesh_web" / "static"


def test_every_example_is_listed_with_a_picture() -> None:
    assert [item["name"] for item in example_items()] == list(api.EXAMPLES)
    missing = [n for n in api.EXAMPLES if not (_STATIC / "examples" / f"{n}.png").is_file()]
    assert missing == [], "run scripts/make_thumbnails.py"


@pytest.mark.parametrize(("name", "dimension"), [("tube", 3), ("annulus_2d", 2)])
def test_an_example_opens_in_the_hosted_app(tmp_path: Path, name: str, dimension: int) -> None:
    session = Controller({}, workspace=Workspace(tmp_path, tmp_path, hosted=True))
    session.open_example(name)
    assert session.state["dimension"] == dimension
    assert session.state["model_name"] == f"{name}.step"
    session.apply()
    assert session.result is not None
    assert session.result.mesh.n_cells > 0


@pytest.mark.parametrize("name", ["nothing", "../tube"])
def test_only_listed_examples_are_written(tmp_path: Path, name: str) -> None:
    with pytest.raises(ValueError, match="no example"):
        api.write_example(name, tmp_path)
    assert list(tmp_path.iterdir()) == []

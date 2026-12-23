"""The reading examples of the Export step run against the files they describe."""

import subprocess
import sys
from pathlib import Path

import pytest

from voxelmesh.geometry import shapes

pytest.importorskip("trame")
pytest.importorskip("pyvista")

from test_web import write_stl
from voxelmesh_web.controller import Controller
from voxelmesh_web.snippets import READ_EXAMPLES

pytestmark = pytest.mark.web

# What each Python example must have read from a mesh of 4 x 3 x 2 cells.
_CHECKS = {
    "cgns": "assert mesh.n_cells == 24 and fraction.min() == 1.0",
    "h5": "assert mask.sum() == 24 and len(x) == 5 and len(face_cell) == len(outward) == 52",
    "npz": "assert mask.sum() == 24 and len(x) == 5 and len(face_cell) == len(outward) == 52",
}


@pytest.mark.parametrize("suffix", sorted(_CHECKS))
def test_python_example_reads_the_download(tmp_path: Path, suffix: str) -> None:
    path = tmp_path / "box.stl"
    write_stl(shapes.box((0, 0, 0), (0.04, 0.03, 0.02)), path)
    session = Controller({})
    session.state.update(file_path=str(path), n="", h="10")
    session.load()
    session.apply()
    session.download_writer()(tmp_path / f"mesh.{suffix}")
    script = tmp_path / "read.py"
    script.write_text(f"{READ_EXAMPLES[suffix]['Python']}\n{_CHECKS[suffix]}\n", encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr


def test_the_chosen_format_is_in_the_examples() -> None:
    session = Controller({})
    assert session.state["export_format"] in READ_EXAMPLES
    assert session.state["read_language"] in READ_EXAMPLES[session.state["export_format"]]

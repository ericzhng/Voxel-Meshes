r"""Tests for the example STEP models.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-20
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import runpy
from pathlib import Path
from typing import Any

import pytest

from voxelmesh import api
from voxelmesh.geometry.model import TriSurface

pytest.importorskip("gmsh")
pytestmark = pytest.mark.cad

SCRIPT = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "make_models.py"))
MODELS: dict[str, Any] = SCRIPT["MODELS"]


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    target = tmp_path_factory.mktemp("models")
    SCRIPT["main"](target)
    return target


@pytest.mark.parametrize("name", list(MODELS))
def test_model_meshes(model_dir: Path, name: str) -> None:
    dimension, _, measure = MODELS[name]
    job = api.job_from_dict(
        {
            "input": {"path": str(model_dir / f"{name}.step"), "dimension": dimension},
            "grid": {"n": 60, "auto_snap": True},
        }
    )
    result = api.run(job)
    assert result.mesh.n_cells > 0
    assert abs(result.statistics["volume_error_percent"]) < 3.0
    if measure is not None:
        geometry = result.geometry
        exact = geometry.exact_volume if isinstance(geometry, TriSurface) else geometry.exact_area
        assert exact == pytest.approx(measure * 10.0 ** (-3 * dimension), rel=1e-3)

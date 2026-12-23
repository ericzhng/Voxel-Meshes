r"""Module: test_heat

Description: The finite-difference example converges as it should.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import runpy
from pathlib import Path

import pytest

pytest.importorskip("gmsh")

EXAMPLE = runpy.run_path(str(Path(__file__).parents[1] / "examples" / "heat_conduction.py"))


def test_two_layer_slab_is_exact(tmp_path: Path) -> None:
    assert EXAMPLE["slab"](0.002, tmp_path) < 1e-10


def test_a_file_without_the_sets_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="sets/bottom/ids"):
        EXAMPLE["solve_slab"]({"cell/material": None})


def test_distances_give_second_order_on_a_curved_boundary(tmp_path: Path) -> None:
    ring = EXAMPLE["ring"]
    coarse, fine = ring(0.005, tmp_path, True), ring(0.0025, tmp_path, True)
    assert coarse / fine > 3.2
    assert fine < 0.02 * ring(0.0025, tmp_path, False)

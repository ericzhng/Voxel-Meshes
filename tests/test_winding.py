r"""Tests for the winding-number fallback.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from pathlib import Path

import numpy as np
import pytest

from voxelmesh import api
from voxelmesh.geometry import TriSurface, shapes
from voxelmesh.io.stl import write_stl
from voxelmesh.voxelize import fraction_3d
from voxelmesh.voxelize.winding import fraction_winding, winding_number


def test_winding_number_with_far_field() -> None:
    sphere = shapes.sphere(1.0, 64)
    rng = np.random.default_rng(4)
    points = rng.uniform(-3, 3, (300, 3))
    radius = np.linalg.norm(points, axis=1)
    clear = np.abs(radius - 1.0) > 0.05
    w = winding_number(points[clear], sphere.corners)
    np.testing.assert_allclose(w, (radius[clear] < 1.0).astype(float), atol=0.05)


def test_matches_ray_fractions_on_a_closed_surface() -> None:
    sphere = shapes.sphere(1.0, 32)
    nodes = [np.linspace(-1.1, 1.1, 8)] * 3
    args = (sphere.vertices, sphere.triangles, *nodes)
    rays = fraction_3d(*args, k=8)
    sampled = fraction_winding(*args, k=4)
    np.testing.assert_allclose(sampled, rays, atol=0.16)
    assert sampled.mean() == pytest.approx(rays.mean(), rel=0.02)


def test_leaky_job(tmp_path: Path) -> None:
    sphere = shapes.sphere(0.01, 48)
    holed = TriSurface.create(sphere.vertices, sphere.triangles[3:])
    path = tmp_path / "holed.stl"
    write_stl(holed, path)
    data = {"input": {"path": str(path)}, "grid": {"h": 0.002}}
    with pytest.raises(ValueError, match="watertight"):
        api.run(api.job_from_dict(data))
    result = api.run(api.job_from_dict({**data, "voxelize": {"leaky": "winding"}}))
    assert result.statistics["volume"] == pytest.approx(sphere.volume(), rel=0.1)

"""Walls found to be thin from the geometry, before meshing."""

import numpy as np
import pytest

from voxelmesh import api
from voxelmesh.geometry import shapes


def _walls(geometry: api.Geometry, h: float) -> api.ThinWalls | None:
    dimension = 3 if isinstance(geometry, api.TriSurface) else 2
    job = api.job_from_dict(
        {
            "input": {"dimension": dimension, "path": "model.stl" if dimension == 3 else "m.step"},
            "grid": {"h": h},
        }
    )
    frame = api.make_frame(job.frame, geometry)
    return api.thin_walls(geometry, frame, api.make_grid(job, geometry, frame))


def test_thin_plate_is_reported_across() -> None:
    walls = _walls(shapes.box((0, 0, 0), (0.04, 0.03, 0.002)), 0.001)
    assert walls is not None
    assert walls.axis == 2
    assert walls.share == pytest.approx(1.0)
    assert walls.thickness == pytest.approx(0.002, rel=1e-9)
    assert walls.size == pytest.approx(0.001, rel=1e-9)


@pytest.mark.parametrize("thickness", [0.003, 0.004, 0.02])
def test_wall_of_three_cells_or_more_is_fine(thickness: float) -> None:
    assert _walls(shapes.box((0, 0, 0), (0.04, 0.03, thickness)), 0.001) is None


def test_round_body_is_not_thin() -> None:
    # Rays that graze the ball run a short way inside it, but few of them do.
    assert _walls(shapes.sphere(0.02, 48), 0.001) is None


def test_shell_of_a_tube_is_thin() -> None:
    walls = _walls(shapes.torus(0.035, 0.001, 96), 0.001)
    assert walls is not None
    assert walls.share > 0.5


def test_flat_strip_is_reported_in_2d() -> None:
    corners = np.array([[0, 0, 0], [0.04, 0, 0], [0.04, 0.002, 0], [0, 0.002, 0]], np.float64)
    segments = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    strip = api.PolyRegion(corners, segments, np.arange(4), np.array([0.0, 0.0, 1.0]))
    walls = _walls(strip, 0.001)
    assert walls is not None
    assert walls.axis == 1
    assert walls.thickness == pytest.approx(0.002, rel=1e-9)
    assert _walls(strip, 0.0005) is None

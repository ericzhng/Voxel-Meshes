r"""Module: scripts.make_thumbnails

Description: Render the pictures of the example models shown on the start page.

Run after changing :mod:`voxelmesh.examples`; the pictures are committed.

Example:
    python scripts/make_thumbnails.py

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import logging
import tempfile
from pathlib import Path

import numpy as np
import pyvista as pv

from voxelmesh import api

TARGET = Path(__file__).parents[1] / "src" / "voxelmesh_web" / "static" / "examples"
_SIZE = (200, 150)
_COLORS = ("#9fb4cf", "#f4a261")  # first body, further bodies

_log = logging.getLogger(__name__)


def _render(surface: api.TriSurface, dimension: int, target: Path) -> None:
    """Draw a surface: solids from an isometric view, flat faces from above."""
    plotter = pv.Plotter(off_screen=True, window_size=list(_SIZE))
    bodies = [s.triangles for s in surface.solids] or [surface.triangles]
    for number, triangles in enumerate(bodies):
        data = pv.PolyData.from_regular_faces(surface.vertices, triangles).clean()
        color = _COLORS[min(number, 1)]
        plotter.add_mesh(data, color=color, ambient=0.3, diffuse=0.75)
        edges = data.extract_feature_edges(feature_angle=30, manifold_edges=False)
        if edges.n_cells:
            plotter.add_mesh(edges, color="#37474f", line_width=1.5, lighting=False)
    if dimension == 2:
        plotter.view_xy()
    else:
        plotter.view_vector((1.0, -1.3, 0.9), viewup=(0.0, 0.0, 1.0))
    plotter.enable_parallel_projection()
    plotter.reset_camera()
    plotter.camera.zoom(1.0 if dimension == 3 else 1.3)
    plotter.screenshot(str(target), transparent_background=True)
    plotter.close()


def main() -> None:
    """Write ``<name>.png`` for every example."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    TARGET.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as folder:
        for name, example in api.EXAMPLES.items():
            surface = api.load_surface(api.write_example(name, folder))
            assert np.isfinite(surface.vertices).all()
            _render(surface, example.dimension, TARGET / f"{name}.png")
            _log.info("%s", name)


if __name__ == "__main__":
    main()

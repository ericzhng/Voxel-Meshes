r"""Module: voxelmesh_web.plots

Description: Small server-side SVG plots.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from html import escape

import numpy as np

from voxelmesh import api

_COLORS = ("#d32f2f", "#388e3c", "#1976d2")


def spacing_svg(grid: api.RectilinearGrid, width: int = 300, height: int = 34) -> str:
    """Cell size along each axis as stacked step plots; sizes are labelled in millimetres."""
    rows = []
    for axis, nodes in enumerate(grid.nodes):
        sizes = np.diff(nodes)
        x = (nodes - nodes[0]) / (nodes[-1] - nodes[0]) * (width - 10) + 5
        y = (axis + 1) * height - 3 - sizes / np.max(sizes) * (height - 19)
        points = " ".join(
            f"{x[i]:.1f},{y[i]:.1f} {x[i + 1]:.1f},{y[i]:.1f}" for i in range(len(sizes))
        )
        color = _COLORS[axis]
        span = f"{np.min(sizes) / 1e-3:.3g} to {np.max(sizes) / 1e-3:.3g} mm"
        label = f"e{axis + 1}: {len(sizes)} cells, {span}"
        rows.append(
            f'<text x="5" y="{axis * height + 10}" font-size="11" fill="{color}">'
            f"{escape(label)}</text>"
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.5"/>'
        )
    total = height * grid.dimension
    return f'<svg viewBox="0 0 {width} {total}" width="100%">{"".join(rows)}</svg>'

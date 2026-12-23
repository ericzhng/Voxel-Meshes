r"""Module: examples.heat_conduction

Description: Steady heat conduction by finite differences on a mesh read from a compact file.

Two cases with exact solutions show what a solver needs from the file:

* A slab of two materials in series: cell values of temperature, harmonic-mean conductivity
  between materials, temperatures prescribed on the named sets "bottom" and "top".
* A ring (the cross-section of a tube): the boundary is curved, so the same equations are
  solved once on the staircase of kept cells and once with the distances to the true surface
  (Shortley-Weller).

Run with ``python examples/heat_conduction.py``, or give it the compact file of the two-layer
slab, with face sets "bottom" and "top", that you downloaded from the web page
(``docs/GUIDE.md``): ``python examples/heat_conduction.py mesh.h5``.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import logging
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.sparse.linalg import spsolve

from voxelmesh import api

_log = logging.getLogger(__name__)

MODELS = Path(__file__).parent / "models"
# Conductivity (W/m/K) of the lower and upper layer of the slab.
SLAB_K = (1.0, 5.0)
# Outer and inner radius (m) of the ring.
RING_R, RING_R_IN = 0.050, 0.025


def _mesh_file(job: dict[str, Any], folder: Path) -> dict[str, Any]:
    """Mesh a job and read its compact file back: all a solver gets."""
    result = api.run(api.job_from_dict(job))
    return api.read_fields(api.export(result, str(folder / "mesh.h5")))


def slab(h: float, folder: Path) -> float:
    """Mesh the two-layer slab and solve it with :func:`solve_slab`.

    Args:
        h: Cell size (m); 2 mm or 1 mm fit both layers exactly.
        folder: Where to write the mesh file.

    Returns:
        Largest error (K) against the exact solution.
    """
    job = {
        "input": {"path": str(MODELS / "two_layer_slab.step")},
        "grid": {"h": h, "auto_snap": True},
        "sets": [
            {"name": "bottom", "select": {"side": "e3_min"}},
            {"name": "top", "select": {"side": "e3_max"}},
        ],
    }
    return solve_slab(_mesh_file(job, folder))


def solve_slab(data: dict[str, Any]) -> float:
    """Solve the two-layer slab, T = 0 K at the bottom and 1 K at the top, sides insulated.

    Args:
        data: Arrays of its compact file, with face sets ``bottom`` and ``top``.

    Returns:
        Largest error (K) against the exact solution.

    Raises:
        ValueError: If the file has no materials or lacks one of the two sets.
    """
    for needed in ("cell/material", "sets/bottom/ids", "sets/top/ids"):
        if needed not in data:
            raise ValueError(f"the file has no {needed}; see docs/GUIDE.md")
    mask = data["cell/mask"].astype(bool)
    widths = [np.diff(data[f"nodes/e{a + 1}"]) for a in range(3)]
    size = np.meshgrid(*widths, indexing="ij")
    z = data["origin"][2] + 0.5 * (data["nodes/e3"][:-1] + data["nodes/e3"][1:])
    material = data["cell/material"]
    # Material numbers follow the file; tell the layers apart by their lowest cell.
    lower = material[0, 0, 0]
    k = np.where(material == lower, SLAB_K[0], SLAB_K[1])

    index = np.full(mask.shape, -1)
    index[mask] = np.arange(mask.sum())
    rows, cols, values = [], [], []
    diagonal, rhs = np.zeros(mask.sum()), np.zeros(mask.sum())
    for axis in range(3):
        low: list[slice] = [slice(None)] * 3
        high: list[slice] = [slice(None)] * 3
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        lo, hi = tuple(low), tuple(high)
        both = mask[lo] & mask[hi]
        area = (size[(axis + 1) % 3] * size[(axis + 2) % 3])[lo][both]
        # Two half cells in series: the harmonic mean of the conductivities.
        half_lo = size[axis][lo][both] / (2 * k[lo][both])
        half_hi = size[axis][hi][both] / (2 * k[hi][both])
        g = area / (half_lo + half_hi)
        a, b = index[lo][both], index[hi][both]
        rows += [a, b]
        cols += [b, a]
        values += [-g, -g]
        np.add.at(diagonal, a, g)
        np.add.at(diagonal, b, g)
    for name, temperature in (("bottom", 0.0), ("top", 1.0)):
        faces = data[f"sets/{name}/ids"]
        cells = tuple(data["boundary/cell"][faces].T)
        axis = data["boundary/axis"][faces]
        width = np.choose(axis, [size[a][cells] for a in range(3)])
        volume = size[0][cells] * size[1][cells] * size[2][cells]
        g = k[cells] * (volume / width) / (width / 2)
        np.add.at(diagonal, index[cells], g)
        np.add.at(rhs, index[cells], g * temperature)
    n = len(rhs)
    off = sparse.coo_array(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    )
    temperature = spsolve((off + sparse.diags_array(diagonal)).tocsc(), rhs)

    d1, d2 = 0.008, 0.012
    flux = 1.0 / (d1 / SLAB_K[0] + d2 / SLAB_K[1])
    exact = np.where(z < d1, flux * z / SLAB_K[0], flux * (d1 / SLAB_K[0] + (z - d1) / SLAB_K[1]))
    return float(np.max(np.abs(temperature - np.broadcast_to(exact, mask.shape)[mask])))


def _laplace(
    inside: NDArray[np.bool_],
    h: float,
    distance: NDArray[np.float64],
    boundary: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Solve the 2D Laplace equation on a uniform grid with Dirichlet boundaries.

    Args:
        inside: Unknown cells ``(n1, n2)``.
        h: Cell size (m).
        distance: From each unknown's centre to the boundary towards ``-e1, +e1, -e2, +e2``
            ``(n, 4)``; ``inf`` where the neighbour in that direction is another unknown.
        boundary: Temperature on the boundary in those directions ``(n, 4)``.

    Returns:
        Temperature of each unknown ``(n,)``.
    """
    index = np.full((inside.shape[0] + 2, inside.shape[1] + 2), -1)
    index[1:-1, 1:-1][inside] = np.arange(inside.sum())
    i, j = (c + 1 for c in np.nonzero(inside))
    n = len(i)
    wall = np.isfinite(distance)
    arm = np.where(wall, np.maximum(distance, 1e-6 * h), h)
    rows, cols, values = [], [], []
    diagonal, rhs = np.zeros(n), np.zeros(n)
    for side, (di, dj) in enumerate(((-1, 0), (1, 0), (0, -1), (0, 1))):
        # Shortley-Weller: the second difference with unequal arms on both sides.
        weight = 2.0 / (arm[:, side] * (arm[:, side] + arm[:, side ^ 1]))
        diagonal += weight
        rhs += np.where(wall[:, side], weight * boundary[:, side], 0.0)
        open_side = ~wall[:, side]
        rows.append(np.flatnonzero(open_side))
        cols.append(index[i[open_side] + di, j[open_side] + dj])
        values.append(-weight[open_side])
    off = sparse.coo_array(
        (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)
    )
    return np.asarray(spsolve((off + sparse.diags_array(diagonal)).tocsc(), rhs))


def ring(h: float, folder: Path, use_distances: bool) -> float:
    """Solve a ring, T = 1 K on the inner and 0 K on the outer circle.

    Args:
        h: Cell size (m).
        folder: Where to write the mesh file.
        use_distances: Apply the temperatures on the true circles; otherwise on the faces of
            the staircase of kept cells.

    Returns:
        Largest error (K) against the exact solution at the cell centres.
    """
    job = {
        "input": {
            "path": str(MODELS / "annulus_2d.step"),
            "dimension": 2,
            # The circles are polygons to the mesher; keep them closer than the solver's error.
            "chord_tolerance": 5e-8,
        },
        "grid": {"h": h},
        "output": {"distances": True},
    }
    data = _mesh_file(job, folder)
    nodes = [data["nodes/e1"], data["nodes/e2"]]
    centres = np.meshgrid(*[0.5 * (x[:-1] + x[1:]) for x in nodes], indexing="ij")
    # Cell centres in space, to tell the circles apart and for the exact solution.
    points = data["origin"] + np.stack(centres, axis=-1) @ data["axes"]
    radius = np.hypot(points[..., 0], points[..., 1])
    middle = 0.5 * (RING_R + RING_R_IN)

    if use_distances:
        inside = data["distance/material"] > 0
        row = np.full(inside.shape, -1)
        row[tuple(data["distance/cell"].T)] = np.arange(len(data["distance/cell"]))
        near = row[inside]
        distance = np.where(near[:, None] >= 0, data["distance/distance"][near], np.inf)
    else:
        inside = data["cell/mask"].astype(bool)
        padded = np.pad(inside, 1)
        next_inside = np.stack(
            [
                padded[:-2, 1:-1][inside],
                padded[2:, 1:-1][inside],
                padded[1:-1, :-2][inside],
                padded[1:-1, 2:][inside],
            ],
            axis=1,
        )
        distance = np.where(next_inside, np.inf, h / 2)
    boundary = np.where(radius[inside] < middle, 1.0, 0.0)[:, None] * np.ones(4)
    temperature = _laplace(inside, h, distance, boundary)
    exact = np.log(RING_R / radius[inside]) / np.log(RING_R / RING_R_IN)
    return float(np.max(np.abs(temperature - exact)))


def main() -> None:
    """Run both cases and report the errors."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("voxelmesh").setLevel(logging.WARNING)
    if len(sys.argv) > 1:
        error = solve_slab(api.read_fields(sys.argv[1]))
        _log.info("two-layer slab from %s: error %.1e K", sys.argv[1], error)
        return
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        _log.info("two-layer slab, h = 2 mm: error %.1e K", slab(0.002, folder))
        _log.info("ring, largest error (K)")
        _log.info("   h (mm)   staircase   with distances")
        for h in (0.005, 0.0025, 0.00125, 0.000625):
            errors = ring(h, folder, False), ring(h, folder, True)
            _log.info("   %6.3f   %9.2e   %14.2e", h * 1e3, *errors)


if __name__ == "__main__":
    main()

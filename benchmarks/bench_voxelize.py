r"""Module: benchmarks.bench_voxelize

Description: Time the kernels on a sphere for increasing grid sizes.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import argparse
import cProfile
import io
import logging
import platform
import pstats
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from voxelmesh.export import write_cgns
from voxelmesh.frame import Frame
from voxelmesh.geometry import shapes
from voxelmesh.grid import RectilinearGrid
from voxelmesh.mesh import VoxelMesh
from voxelmesh.mesh.pinch import resolve_pinches
from voxelmesh.mesh.topology import boundary_faces
from voxelmesh.stats import mesh_statistics
from voxelmesh.voxelize import fraction_3d

_log = logging.getLogger("benchmark")


def _timed(function: Callable[[], Any]) -> tuple[float, Any]:
    start = time.perf_counter()
    result = function()
    return time.perf_counter() - start, result


def run_case(n: int, segments: int, k: int) -> str:
    """One table row for an ``n**3`` grid around a sphere."""
    sphere = shapes.sphere(1.0, segments)
    nodes = np.linspace(-1.0, 1.0, n + 1)
    t_fraction, phi = _timed(
        lambda: fraction_3d(sphere.vertices, sphere.triangles, nodes, nodes, nodes, k)
    )
    t_pinch, (mask, added) = _timed(lambda: resolve_pinches(phi >= 0.5, phi))
    mesh = VoxelMesh(RectilinearGrid((nodes,) * 3), Frame.preset("xy"), phi, mask, added)
    t_faces, faces = _timed(lambda: boundary_faces(mask))
    t_stats, _ = _timed(lambda: mesh_statistics(mesh, sphere.volume()))
    with tempfile.TemporaryDirectory() as folder:
        t_write, _ = _timed(lambda: write_cgns(Path(folder) / "b.cgns", mesh))
    error = 100 * (float(phi.sum(dtype=np.float64)) * (2 / n) ** 3 / sphere.volume() - 1)
    return (
        f"| {n}^3 | {len(sphere.triangles)} | {len(faces)} | {t_fraction:.2f} | {t_pinch:.2f} "
        f"| {t_faces:.2f} | {t_stats:.2f} | {t_write:.2f} | {error:+.4f} |"
    )


def main() -> None:
    """Run the cases and print a Markdown table, optionally with a profile."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--segments", type=int, default=256)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--profile", action="store_true", help="profile the largest case")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    _log.info(
        "%s, Python %s, numpy %s", platform.processor(), platform.python_version(), np.__version__
    )
    _log.info(
        "| grid | triangles | faces | fraction s | pinch s | boundary s | stats s "
        "| CGNS s | volume error %% |"
    )
    _log.info("|---|---|---|---|---|---|---|---|---|")
    for n in args.sizes:
        _log.info("%s", run_case(n, args.segments, args.k))
    if args.profile:
        profiler = cProfile.Profile()
        profiler.runcall(run_case, max(args.sizes), args.segments, args.k)
        text = io.StringIO()
        pstats.Stats(profiler, stream=text).sort_stats("tottime").print_stats(8)
        _log.info("%s", text.getvalue())


if __name__ == "__main__":
    main()

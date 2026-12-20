r"""Module: voxelmesh.api

Description: Stable facade used by the CLI and the web UI.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from voxelmesh.config import MeshJob, job_from_dict, job_to_dict, load_job, save_job
from voxelmesh.export import read_cgns
from voxelmesh.pipeline import (
    CELL_BUDGET,
    MeshResult,
    export,
    load_geometry,
    make_frame,
    make_grid,
    run,
)

__all__ = [
    "CELL_BUDGET",
    "MeshJob",
    "MeshResult",
    "export",
    "job_from_dict",
    "job_to_dict",
    "load_geometry",
    "load_job",
    "make_frame",
    "make_grid",
    "read_cgns",
    "run",
    "save_job",
]

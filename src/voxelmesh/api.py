r"""Module: voxelmesh.api

Description: Stable facade used by the CLI and the web UI.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from voxelmesh.config import MeshJob, job_from_dict, job_to_dict, load_job, save_job
from voxelmesh.export import read_cgns
from voxelmesh.io.project import load_project, save_project
from voxelmesh.pipeline import (
    CELL_BUDGET,
    Geometry,
    MeshResult,
    export,
    load_geometry,
    make_frame,
    make_grid,
    run,
)
from voxelmesh.sets import NamedSet

__all__ = [
    "CELL_BUDGET",
    "Geometry",
    "MeshJob",
    "MeshResult",
    "NamedSet",
    "export",
    "job_from_dict",
    "job_to_dict",
    "load_geometry",
    "load_job",
    "load_project",
    "make_frame",
    "make_grid",
    "read_cgns",
    "run",
    "save_job",
    "save_project",
]

r"""Module: voxelmesh.io.project

Description: Save and load a project: job plus resolved sets.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml

from voxelmesh.config import MeshJob, job_from_dict, job_to_dict
from voxelmesh.sets.named_set import NamedSet


def save_project(
    path: Path | str,
    job: MeshJob,
    sets: Sequence[NamedSet] = (),
    statistics: dict[str, Any] | None = None,
) -> None:
    """Write the job, the resolved set ids and the statistics as YAML."""
    data = {
        "job": job_to_dict(job),
        "sets": {s.name: {"kind": s.kind, "ids": s.ids.tolist()} for s in sets},
        "statistics": statistics or {},
    }
    text = yaml.safe_dump(data, sort_keys=False, default_flow_style=None)
    Path(path).write_text(text, encoding="utf-8", newline="\n")


def load_project(path: Path | str) -> MeshJob:
    """Read the job of a project file; sets are re-evaluated by running it."""
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "job" not in data:
        raise ValueError(f"{path}: not a project file")
    return job_from_dict(data["job"])

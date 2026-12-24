r"""Module: voxelmesh_web.project

Description: Projects on disk: one folder with the settings, the view and a copy of the model.

Layout::

    <root>/<name>/project.yaml
    <root>/<name>/model/<model file>

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-20
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import contextlib
import os
import re
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

from voxelmesh_web.state import (
    WINDOW_KEYS,
    default_state,
    refinement_to_mm,
    rescale_variables,
    segments_to_mm,
    sets_to_mm,
    to_mm,
)

PROJECT_FILE = "project.yaml"
_MODEL_DIR = "model"
_VERSION = 1
_NAME = re.compile(r"[\w\-. ]{1,64}")
_RESERVED = {"con", "prn", "aux", "nul", *(f"{p}{i}" for p in ("com", "lpt") for i in range(10))}
_CAMERA_VECTORS = ("position", "focalPoint", "viewUp")
_CAMERA_NUMBERS = ("parallelScale", "viewAngle")


@dataclass
class Project:
    """Content of a project.

    Attributes:
        settings: Values of the job-related UI keys (see ``default_state``).
        view: Display options.
        camera: Camera of the view, as reported by the browser.
        meshed: A mesh existed when the project was saved.
        model: Model file, or ``None`` for a formula or an empty project.
    """

    settings: dict[str, Any]
    view: dict[str, Any] = field(default_factory=dict)
    camera: dict[str, Any] | None = None
    meshed: bool = False
    model: Path | None = None


def projects_dir() -> Path:
    """Folder of all projects: ``$VOXELMESH_PROJECTS`` or ``~/VoxelMeshProjects``."""
    custom = os.environ.get("VOXELMESH_PROJECTS")
    return Path(custom) if custom else Path.home() / "VoxelMeshProjects"


def check_name(name: str) -> str:
    """Strip a project name and check that it is usable as a folder name.

    Raises:
        ValueError: For empty, too long or unsafe names.
    """
    name = str(name).strip()
    if (
        not _NAME.fullmatch(name)
        or name.startswith(".")
        or name.endswith(".")
        or name.split(".")[0].lower() in _RESERVED
    ):
        raise ValueError(
            f"project name {name!r}: use up to 64 letters, digits, spaces, '-', '_' or '.'"
        )
    return name


def exists(root: Path, name: str) -> bool:
    """Whether a project of this name has been saved."""
    return (root / check_name(name) / PROJECT_FILE).is_file()


def stored_name(root: Path, name: str) -> str:
    """The name to save under: that of a saved project differing only in letter case, else ``name``.

    Windows and macOS would open the same folder for both; this makes Linux agree.

    Raises:
        ValueError: For an unsafe name.
    """
    name = check_name(name)
    same = [
        path.parent.name
        for path in root.glob(f"*/{PROJECT_FILE}")
        if path.parent.name.lower() == name.lower()
    ]
    return name if name in same or not same else min(same)


def list_projects(root: Path) -> list[dict[str, str]]:
    """Saved projects, the most recently saved first.

    Returns:
        ``name``, ``modified`` (local time) and ``model`` (file name, may be empty) of each.
    """
    if not root.is_dir():
        return []
    files = sorted(root.glob(f"*/{PROJECT_FILE}"), key=lambda p: p.stat().st_mtime, reverse=True)
    result = []
    for path in files:
        models = sorted((path.parent / _MODEL_DIR).glob("*"))
        saved = datetime.fromtimestamp(path.stat().st_mtime)
        result.append(
            {
                "name": path.parent.name,
                "modified": f"{saved:%Y-%m-%d %H:%M}",
                "model": models[0].name if models else "",
            }
        )
    return result


def write_project(root: Path, name: str, project: Project) -> Path:
    """Save a project, replacing one of the same name.

    Args:
        root: Folder of all projects.
        name: Project name.
        project: Content; ``project.model`` is copied into the project folder.

    Returns:
        Path of the model copy, or of the project folder if there is no model.

    Raises:
        ValueError: For an unsafe name.
        OSError: If the model cannot be read or the folder cannot be written.
    """
    folder = root / check_name(name)
    models = folder / _MODEL_DIR
    settings = {**project.settings, "file_path": ""}
    target = None
    if project.model is not None:
        if not project.model.is_file():
            raise ValueError(f"model file not found: {project.model}")
        models.mkdir(parents=True, exist_ok=True)
        target = models / project.model.name
        if not (target.exists() and target.samefile(project.model)):
            shutil.copyfile(project.model, target)
    folder.mkdir(parents=True, exist_ok=True)
    data = {
        "version": _VERSION,
        "model": target.name if target else None,
        "meshed": project.meshed,
        "settings": settings,
        "view": project.view,
        "camera": project.camera,
    }
    text = yaml.safe_dump(data, sort_keys=False, default_flow_style=None)
    temporary = folder / f"{PROJECT_FILE}.tmp"
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(folder / PROJECT_FILE)
    # A model saved earlier under another name is no longer part of the project.
    for old in models.glob("*"):
        if old.is_file() and (target is None or old.name.lower() != target.name.lower()):
            old.unlink()
    return target or folder


def _formula_to_mm(data: Mapping[str, Any]) -> dict[str, Any]:
    """Convert the formula inputs of a project saved when they were in metres."""
    out = dict(data)
    for key in (*WINDOW_KEYS, "fc_x", "fc_y", *(k for k in data if str(k).startswith("fp_"))):
        try:
            out[key] = repr(float(data[key]) * 1000)
        except (KeyError, TypeError, ValueError):
            continue
    if isinstance(data.get("implicit_f"), str):
        with contextlib.suppress(ValueError):
            out["implicit_f"] = rescale_variables(data["implicit_f"], 1e-3)
    return out


def _sets_to_mm(data: Mapping[str, Any]) -> dict[str, Any]:
    """Convert the set rules of a project saved when they were in metres."""
    out = dict(data)
    with contextlib.suppress(ValueError, KeyError, TypeError):
        out["sets"] = sets_to_mm(data["sets"])
    return out


def _lengths_to_mm(data: Mapping[str, Any]) -> dict[str, Any]:
    """Convert the length fields of a project saved when they were in metres."""
    out = dict(data)

    def text(value: Any) -> str:
        return ", ".join(to_mm(float(v)) for v in str(value).replace(",", " ").split())

    for key in ("h", "chord_tolerance", "slice_point", "bp_e1", "bp_e2", "bp_e3"):
        with contextlib.suppress(ValueError):
            if str(data.get(key, "")).strip():
                out[key] = text(data[key])
    for key, convert in (("segments", segments_to_mm), ("refinement", refinement_to_mm)):
        with contextlib.suppress(ValueError, KeyError, TypeError):
            out[key] = convert(data[key])
    return out


def _check_settings(data: Any) -> dict[str, Any]:
    """Known settings with the types the forms use; missing ones keep their defaults."""
    if not isinstance(data, Mapping):
        raise ValueError("settings are missing")
    settings = default_state()
    window = data.get("implicit_window")  # saved before the window had four fields
    if isinstance(window, str) and "fw_x0" not in data:
        data = {**data, "formula_shape": "custom"}
        for key, text in zip(WINDOW_KEYS, window.replace(",", " ").split(), strict=False):
            data[key] = text
    if "formula_units" not in data:
        data = _formula_to_mm(data)
    if "length_units" not in data:
        data = _lengths_to_mm(data)
    if "set_units" not in data:
        data = _sets_to_mm(data)
    for key, default in settings.items():
        value = data.get(key, default)
        if isinstance(default, list):
            valid = isinstance(value, list) and all(isinstance(v, dict) for v in value)
        elif isinstance(default, bool):
            valid = isinstance(value, bool)
        else:
            valid = value is None or isinstance(value, str | int | float)
        if not valid:
            raise ValueError(f"invalid setting {key!r}")
        settings[key] = value
    for item in settings["sets"]:
        if not {"name", "kind", "select"} <= item.keys():
            raise ValueError("invalid setting 'sets'")
    if any("axis" not in item for item in settings["segments"]):
        raise ValueError("invalid setting 'segments'")
    return settings


def normalize_camera(data: Any) -> dict[str, Any] | None:
    """Camera from the browser reduced to the stored keys; ``None`` if incomplete."""
    try:
        camera: dict[str, Any] = {k: [float(v) for v in data[k]] for k in _CAMERA_VECTORS}
        camera.update({k: float(data[k]) for k in _CAMERA_NUMBERS})
        camera["parallelProjection"] = bool(data["parallelProjection"])
    except (KeyError, TypeError, ValueError):
        return None
    return camera if all(len(camera[k]) == 3 for k in _CAMERA_VECTORS) else None


def read_project(root: Path, name: str) -> Project:
    """Load a saved project.

    Raises:
        ValueError: If there is no such project or its file is invalid.
    """
    folder = root / check_name(name)
    path = folder / PROJECT_FILE
    if not path.is_file():
        raise ValueError(f"no project named {name!r}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("version") != _VERSION:
        raise ValueError(f"{path}: not a project of this version")
    settings = _check_settings(data.get("settings"))
    model = None
    file_name = data.get("model")
    if file_name:
        # The file must lie in the project's own model folder.
        if not isinstance(file_name, str) or Path(file_name).name != file_name:
            raise ValueError(f"{path}: invalid model name")
        model = folder / _MODEL_DIR / file_name
        settings["file_path"] = str(model)
    view = data.get("view")
    return Project(
        settings=settings,
        view=view if isinstance(view, dict) else {},
        camera=normalize_camera(data.get("camera")),
        meshed=bool(data.get("meshed")),
        model=model,
    )


__all__ = [
    "PROJECT_FILE",
    "Project",
    "check_name",
    "exists",
    "list_projects",
    "normalize_camera",
    "projects_dir",
    "read_project",
    "stored_name",
    "write_project",
]

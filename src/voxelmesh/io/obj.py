r"""Module: voxelmesh.io.obj

Description: Wavefront OBJ reader.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from itertools import pairwise
from pathlib import Path

import numpy as np

from voxelmesh.geometry.model import TriSurface
from voxelmesh.units import unit_scale


def read_obj(path: Path | str, units: str = "mm") -> TriSurface:
    """Read an OBJ mesh; ``g``/``o`` groups become face tags.

    Args:
        path: File to read.
        units: Length unit of the coordinates.

    Returns:
        The surface in metres. Polygons are fan-triangulated.

    Raises:
        ValueError: If the file holds no faces or is malformed.
    """
    vertices: list[list[str]] = []
    triangles: list[tuple[int, int, int]] = []
    tags: list[int] = []
    groups: dict[str, int] = {}
    group = "default"
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    for number, line in enumerate(text.splitlines(), 1):
        words = line.split()
        if not words:
            continue
        try:
            if words[0] == "v":
                vertices.append(words[1:4])
            elif words[0] in ("g", "o"):
                group = " ".join(words[1:]) or "default"
            elif words[0] == "f":
                ids = [int(w.split("/")[0]) for w in words[1:]]
                ids = [i - 1 if i > 0 else len(vertices) + i for i in ids]
                if len(ids) < 3 or min(ids) < 0:
                    raise ValueError("bad face")
                tag = groups.setdefault(group, len(groups) + 1)
                for a, b in pairwise(ids[1:]):
                    triangles.append((ids[0], a, b))
                    tags.append(tag)
        except ValueError as exc:
            raise ValueError(f"{path}:{number}: {exc}") from exc
    if not triangles:
        raise ValueError(f"{path}: no faces")
    return TriSurface.create(
        np.array(vertices, dtype=np.float64).reshape(-1, 3) * unit_scale(units),
        np.array(triangles, dtype=np.int64),
        np.array(tags, dtype=np.int64),
        {tag: name for name, tag in groups.items()},
    )

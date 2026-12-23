r"""Module: voxelmesh.limits

Description: Upper limits that keep one job from exhausting the machine.

The values are generous for a workstation. A server may lower them before it runs jobs; the
checks read the module attributes each time.

Example:
    >>> from voxelmesh import limits
    >>> limits.MAX_GHOST_LAYERS
    16

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from pathlib import Path

MAX_CELLS = 140_000_000  # cells of the grid box; 512^3 fits
MAX_SAMPLES_PER_AXIS = 16  # rays per cell and cross axis
MAX_IMPLICIT_RESOLUTION = 4000  # samples along the longer window side
MAX_GHOST_LAYERS = 16
MAX_DISTANCE_BAND = 32  # cells of signed distance around the surface
MAX_TRIANGLES = 10_000_000
MAX_FILE_BYTES = 1 << 30
MAX_3MF_PARTS = 10_000  # meshes placed by build items and their components


def check_file_size(path: Path | str) -> None:
    """Refuse a model file above :data:`MAX_FILE_BYTES`; a missing file passes.

    Raises:
        ValueError: If the file is too large.
    """
    path = Path(path)
    if path.is_file() and path.stat().st_size > MAX_FILE_BYTES:
        raise ValueError(
            f"{path.name}: {path.stat().st_size / 1e6:.0f} MB is above the limit of "
            f"{MAX_FILE_BYTES / 1e6:.0f} MB"
        )


def check_triangles(count: int) -> None:
    """Refuse a surface above :data:`MAX_TRIANGLES`.

    Raises:
        ValueError: If there are too many triangles.
    """
    if count > MAX_TRIANGLES:
        raise ValueError(f"{count:,} triangles are above the limit of {MAX_TRIANGLES:,}")

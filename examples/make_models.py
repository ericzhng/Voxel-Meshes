r"""Module: examples.make_models

Description: Write the example models of :mod:`voxelmesh.examples` to ``examples/models``.

3D models are solids, 2D models are single planar faces in the XY plane (load them with
dimension 2).

Example:
    python examples/make_models.py

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-20
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from pathlib import Path

from voxelmesh.examples import EXAMPLES, write_example

TARGET = Path(__file__).parent / "models"

# name -> (dimension, builder, exact volume (mm^3) or area (mm^2), None if not closed form)
MODELS = {name: (e.dimension, e.build, e.measure) for name, e in EXAMPLES.items()}


def main(target: Path = TARGET) -> None:
    """Write every model of :data:`MODELS` as ``<name>.step``.

    Args:
        target: Output directory; created if missing.
    """
    target.mkdir(parents=True, exist_ok=True)
    for name in EXAMPLES:
        write_example(name, target)


if __name__ == "__main__":
    main()

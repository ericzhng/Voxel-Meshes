r"""Smoke tests for the package skeleton.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import voxelmesh


def test_version_is_exposed() -> None:
    assert voxelmesh.__version__ == "0.1.0"

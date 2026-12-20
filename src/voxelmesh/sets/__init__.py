r"""Module: voxelmesh.sets

Description: Named face, edge and node sets.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from voxelmesh.sets.named_set import NamedSet
from voxelmesh.sets.selectors import resolve_sets

__all__ = ["NamedSet", "resolve_sets"]

r"""Module: voxelmesh_web.views

Description: Vuetify model tree and property forms.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-19
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from voxelmesh_web.views.panels import build_drawer
from voxelmesh_web.views.shell import (
    build_project_dialogs,
    build_status_bar,
    build_toolbar,
    build_view_overlays,
    build_view_tools,
)

__all__ = [
    "build_drawer",
    "build_project_dialogs",
    "build_status_bar",
    "build_toolbar",
    "build_view_overlays",
    "build_view_tools",
]

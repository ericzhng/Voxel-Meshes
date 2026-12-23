r"""Module: voxelmesh_web.views.start

Description: The start page: open a file, a formula, a project or an example.

Example:
    >>> from voxelmesh_web.views.start import example_items
    >>> example_items()[0]["title"]
    'Cube'

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from collections.abc import Callable
from typing import Any

from trame.widgets import html
from trame.widgets import vuetify3 as v3

from voxelmesh import api
from voxelmesh_web.views.shell import ACCEPT

_PICTURE = ':src="`voxelmesh_static/examples/${e.name}.png`"'  # written by make_thumbnails.py
_GRID = "display:grid;grid-template-columns:repeat(auto-fill, minmax(128px, 1fr));gap:12px"


def example_items() -> list[dict[str, Any]]:
    """The example models as the page lists them."""
    return [
        {"name": name, "title": example.title, "dimension": example.dimension}
        for name, example in api.EXAMPLES.items()
    ]


def _action(label: str, icon: str, **extra: Any) -> None:
    v3.VBtn(label, prepend_icon=icon, height="40", style="text-transform:none", **extra)


def _examples(title: str, dimension: int, actions: dict[str, Callable[..., Any]]) -> None:
    html.Div(title, classes="text-subtitle-2 text-medium-emphasis mt-4 mb-2")
    with (
        html.Div(style=_GRID),
        v3.VCard(
            v_for=f"e in examples.filter(x => x.dimension === {dimension})",
            key="e.name",
            variant="outlined",
            classes="pa-2 text-center",
            click=(actions["open_example"], "[e.name]"),
            disabled=("busy",),
        ),
    ):
        html.Img(raw_attrs=[_PICTURE], alt="", style="width:100%;height:96px;object-fit:contain")
        html.Div("{{ e.title }}", classes="text-caption")


def build_start_page(actions: dict[str, Callable[..., Any]]) -> None:
    """Create the page shown over the 3D view while no model is open.

    Args:
        actions: Server callbacks by name.
    """
    with (
        html.Div(
            v_if="!model_info && source === 'file'",
            style=(
                "position:absolute;inset:0;z-index:5;overflow-y:auto;"
                "background:rgb(var(--v-theme-surface))"
            ),
        ),
        html.Div(classes="mx-auto pa-6", style="max-width:900px"),
    ):
        html.Div("Start a mesh", classes="text-h5 mb-1")
        html.Div(
            "Open a CAD file (STEP, IGES, BREP) or a surface mesh (STL, OBJ, 3MF).",
            classes="text-body-2 text-medium-emphasis mb-4",
        )
        with html.Div(classes="d-flex flex-wrap", style="gap:12px"):
            # The real, invisible file input lies over the button face.
            with html.Div(style="position:relative;height:40px;cursor:pointer;overflow:hidden"):
                _action(
                    "Open a model file",
                    "mdi-folder-open-outline",
                    color="primary",
                    variant="flat",
                )
                v3.VFileInput(
                    classes="vm-upload",
                    accept=ACCEPT,
                    clearable=False,
                    prepend_icon="",
                    hide_details=True,
                    density="compact",
                    title="Open a model file",
                    style="position:absolute;inset:0;opacity:0;cursor:pointer",
                )
            _action(
                "Use a 2D formula",
                "mdi-function-variant",
                variant="tonal",
                click="source = 'implicit'",
            )
            _action(
                "Open a project",
                "mdi-folder-clock-outline",
                variant="tonal",
                click=actions["project_list"],
            )
        html.Div("Or try an example", classes="text-h6 mt-6")
        _examples("3D solids", 3, actions)
        _examples("2D shapes", 2, actions)

r"""Module: voxelmesh_web.workspace

Description: The folders a session may read and write, and what the hosted app switches off.

The browser can set any value of the page's state, the path of the model included, so the server
checks a path where it is used. In the hosted app (``VOXELMESH_HOSTED=1``) only files in the
session's upload folder and project folder are opened, and nothing is read or written by a path
typed into the page.

Example:
    >>> from voxelmesh_web.workspace import Workspace
    >>> Workspace.create(hosted=False).check("model.step")
    'model.step'

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

from voxelmesh_web import project

HOSTED_VARIABLE = "VOXELMESH_HOSTED"


@dataclass(frozen=True)
class Workspace:
    """Folders of one session.

    Attributes:
        uploads: Where uploaded files and prepared downloads go.
        projects: Folder of the saved projects.
        hosted: Whether the app serves people who must not reach other files.
    """

    uploads: Path
    projects: Path
    hosted: bool = False

    @classmethod
    def create(cls, hosted: bool | None = None) -> "Workspace":
        """A fresh upload folder beside the configured project folder.

        Args:
            hosted: Defaults to whether ``VOXELMESH_HOSTED`` is ``1``.
        """
        if hosted is None:
            hosted = os.environ.get(HOSTED_VARIABLE, "0") == "1"
        uploads = Path(tempfile.mkdtemp(prefix="voxelmesh-"))
        return cls(uploads, project.projects_dir(), hosted)

    def check(self, path: str | Path) -> str:
        """The path as given, unless the hosted app may not open it.

        Raises:
            ValueError: For a file outside the session's folders, links followed.
        """
        if self.hosted:
            real = Path(path).resolve()
            roots = (self.uploads.resolve(), self.projects.resolve())
            if not any(real.is_relative_to(root) for root in roots):
                raise ValueError(f"{Path(path).name}: not a file of your workspace; upload it")
        return str(path)

    def require_local(self, what: str) -> None:
        """Refuse an action on typed paths in the hosted app.

        Raises:
            ValueError: If the app is hosted.
        """
        if self.hosted:
            raise ValueError(f"{what} is not available in the hosted app")

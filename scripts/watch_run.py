r"""Module: scripts.watch_run

Description: Run the web UI and restart it whenever a source file changes.

Example:
    python scripts/watch_run.py --port 8090

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-21
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import time
from pathlib import Path

POLL_SECONDS = 1.0
SETTLE_SECONDS = 0.5
SRC = Path(__file__).resolve().parents[1] / "src"

logger = logging.getLogger("watch_run")


def snapshot() -> dict[Path, int]:
    """Return the modification time (ns) of every ``.py`` file under ``src``.

    Returns:
        Mapping from file path to ``st_mtime_ns``.
    """
    return {p: p.stat().st_mtime_ns for p in SRC.rglob("*.py") if p.is_file()}


def start(extra: list[str], first: bool) -> subprocess.Popen[bytes]:
    """Start the web UI in a child process.

    Args:
        extra: Command-line options passed on to ``voxelmesh_web``.
        first: False on a restart; the browser is then not opened again (``--server``).

    Returns:
        The running child process.
    """
    cmd = [sys.executable, "-m", "voxelmesh_web", *extra]
    if not first and "--server" not in extra:
        cmd.append("--server")
    return subprocess.Popen(cmd)


def main() -> int:
    """Run the app and restart it on source changes until interrupted.

    Returns:
        Process exit code.
    """
    logging.basicConfig(level=logging.INFO, format="[watch] %(message)s")
    extra = sys.argv[1:]
    seen = snapshot()
    child = start(extra, first=True)
    try:
        while True:
            time.sleep(POLL_SECONDS)
            now = snapshot()
            if now != seen:
                time.sleep(SETTLE_SECONDS)  # let a multi-file save finish
                seen = snapshot()
                logger.info("code changed, restarting (reload the browser tab)")
                child.terminate()
                child.wait()
                child = start(extra, first=False)
            elif child.poll() is not None:
                logger.info("app exited with code %s; waiting for a code change", child.returncode)
                while snapshot() == seen:
                    time.sleep(POLL_SECONDS)
                seen = snapshot()
                child = start(extra, first=False)
    except KeyboardInterrupt:
        child.terminate()
        child.wait()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

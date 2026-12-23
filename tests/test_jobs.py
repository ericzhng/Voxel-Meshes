r"""Module: test_jobs

Description: Jobs in a worker process: results, faults, cancel and time limit.

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("trame")

from voxelmesh import api
from voxelmesh.geometry import shapes
from voxelmesh.io.stl import write_stl
from voxelmesh_web.jobs import CancelledError, JobError, ProcessRunner, time_limit


@pytest.fixture
def runner() -> Iterator[ProcessRunner]:
    out = ProcessRunner(limit=120)
    yield out
    out.close()


def test_a_mesh_comes_back_whole(runner: ProcessRunner, tmp_path: Path) -> None:
    stl = tmp_path / "ball.stl"
    write_stl(shapes.sphere(0.01, 48), stl, "m")
    job = api.job_from_dict({"input": {"path": str(stl), "units": "m"}, "grid": {"n": 40}})
    stages: list[float] = []
    result = runner.call(api.run, job, progress=lambda v, s: stages.append(v))
    here = api.run(job)
    np.testing.assert_array_equal(result.mesh.cell_mask, here.mesh.cell_mask)
    np.testing.assert_array_equal(result.mesh.fraction, here.mesh.fraction)
    assert result.statistics == here.statistics
    assert result.mesh.cell_mask.flags.writeable
    assert stages[0] == 0.0
    assert stages[-1] == 1.0


def test_errors_keep_the_worker(runner: ProcessRunner, tmp_path: Path) -> None:
    with pytest.raises(JobError, match="nothing"):
        runner.call(api.load_surface, str(tmp_path / "nothing.stl"))
    first = runner.call(os.getpid)
    with pytest.raises(JobError, match="ZeroDivisionError"):
        runner.call(divmod, 1, 0)
    assert runner.call(os.getpid) == first != os.getpid()


def test_a_dead_worker_is_replaced(runner: ProcessRunner) -> None:
    first = runner.call(os.getpid)
    with pytest.raises(JobError, match="stopped unexpectedly"):
        runner.call(os._exit, 3)
    assert runner.call(os.getpid) != first


def test_cancel(runner: ProcessRunner) -> None:
    runner.start()
    runner.call(max, 1, 2)
    timer = threading.Timer(0.5, runner.cancel)
    timer.start()
    began = time.monotonic()
    with pytest.raises(CancelledError):
        runner.call(time.sleep, 60)
    assert time.monotonic() - began < 30
    assert runner.call(max, 1, 2) == 2


def test_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    short = ProcessRunner(limit=3)
    try:
        with pytest.raises(JobError, match="time limit"):
            short.call(time.sleep, 60)
    finally:
        short.close()
    monkeypatch.setenv("VOXELMESH_TIME_LIMIT", "5")
    assert time_limit() == 5
    monkeypatch.setenv("VOXELMESH_TIME_LIMIT", "soon")
    assert time_limit() == 900

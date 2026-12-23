r"""Module: voxelmesh_web.jobs

Description: Run meshing and CAD import in a process of their own.

A fault in the CAD library, running out of memory or a job that does not end then costs one
worker process, not the page. A worker is started on first use and reused until it fails, is
cancelled or runs over the time limit.

Arrays come back over the pipe as raw buffers beside the pickled object, so a large mesh is not
copied into one pickle first. Only this program's own objects cross it.

Example:
    >>> from voxelmesh_web.jobs import Runner
    >>> Runner().call(max, 2, 3)
    3

Author: Hui Zhang
Contact: buaa.zhanghui@gmail.com
Date: 2026-12-23
Copyright: (c) 2026 Hui Zhang. All rights reserved.
"""

import logging
import multiprocessing
import os
import pickle
import signal
import threading
import time
from collections.abc import Callable
from multiprocessing.connection import Connection
from typing import Any

_log = logging.getLogger(__name__)

TIME_LIMIT_VARIABLE = "VOXELMESH_TIME_LIMIT"
_DEFAULT_TIME_LIMIT = 900.0  # seconds
_POLL = 0.1  # seconds between looks for a cancel request
Progress = Callable[[float, str], None]


class JobError(ValueError):
    """A job that could not finish; the message is meant for the person who started it."""


class CancelledError(JobError):
    """A job stopped on request."""


def time_limit() -> float:
    """Seconds a job may take: ``VOXELMESH_TIME_LIMIT``, or a quarter of an hour."""
    try:
        return float(os.environ.get(TIME_LIMIT_VARIABLE, _DEFAULT_TIME_LIMIT))
    except ValueError:
        return _DEFAULT_TIME_LIMIT


class Runner:
    """Runs a job in this process: for scripts and tests."""

    def call(
        self,
        function: Callable[..., Any],
        *args: Any,
        progress: Progress | None = None,
        **more: Any,
    ) -> Any:
        """``function(*args, **more)``, with ``progress`` passed on if given."""
        if progress is not None:
            more["progress"] = progress
        return function(*args, **more)

    def start(self) -> None:
        """Get ready for the first job."""

    def cancel(self) -> None:
        """Stop the job that is running, where that is possible."""

    def close(self) -> None:
        """Release what the runner holds."""


def _send(pipe: Connection, value: Any) -> None:
    """Send a result: its pickle, then each large array as it lies in memory."""
    buffers: list[pickle.PickleBuffer] = []
    data = pickle.dumps(value, protocol=5, buffer_callback=buffers.append)
    views = [b.raw() for b in buffers]
    pipe.send(("result", len(data), [v.nbytes for v in views]))
    pipe.send_bytes(data)
    for view in views:
        pipe.send_bytes(view)


def _receive(pipe: Connection, size: int, buffer_sizes: list[int]) -> Any:
    """The counterpart of :func:`_send` after its header."""
    data = pipe.recv_bytes()
    buffers = [bytearray(n) for n in buffer_sizes]
    for buffer in buffers:
        pipe.recv_bytes_into(buffer)
    if len(data) != size:
        raise JobError("the answer of the meshing process was cut off")
    return pickle.loads(data, buffers=buffers)  # from our own worker


def _work(pipe: Connection) -> None:
    """The worker process: run the jobs that arrive until the pipe closes."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the server decides when to stop
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("voxelmesh").setLevel(logging.INFO)

    def report(value: float, stage: str) -> None:
        pipe.send(("progress", value, stage))

    while True:
        try:
            function, args, more, wants_progress = pipe.recv()
        except (EOFError, OSError):
            return
        try:
            if wants_progress:
                more["progress"] = report
            _send(pipe, function(*args, **more))
        except (OSError, ValueError) as exc:
            pipe.send(("error", str(exc)))
        except MemoryError:
            pipe.send(("error", "not enough memory for this job: try a coarser grid"))
        except Exception as exc:  # a fault of ours: report it and stay alive
            _log.exception("job failed")
            pipe.send(("error", f"the job failed: {type(exc).__name__}: {exc}"))
        args = more = None  # let the arrays go before waiting


class ProcessRunner(Runner):
    """Runs jobs one at a time in a worker process."""

    def __init__(self, limit: float | None = None) -> None:
        """Prepare a runner; no process is started yet.

        Args:
            limit: Seconds a job may take; default :func:`time_limit`.
        """
        self.limit = time_limit() if limit is None else limit
        self._context = multiprocessing.get_context("spawn")  # safe beside threads
        self._process: Any = None
        self._pipe: Any = None  # a Connection; its class differs by platform
        self._lock = threading.Lock()
        self._cancel = threading.Event()

    def start(self) -> None:
        """Start the worker now, so that the first job does not wait for it."""
        with self._lock:
            self._ensure()

    def _ensure(self) -> Any:
        if self._process is None or not self._process.is_alive():
            self._stop()
            mine, theirs = self._context.Pipe()
            self._process = self._context.Process(target=_work, args=(theirs,), daemon=True)
            self._process.start()
            theirs.close()  # so that a dead worker reads as the end of the pipe
            self._pipe = mine
        assert self._pipe is not None
        return self._pipe

    def _stop(self) -> None:
        if self._process is not None:
            if self._process.is_alive():
                self._process.kill()
            self._process.join(5)
        if self._pipe is not None:
            self._pipe.close()
        self._process, self._pipe = None, None

    def cancel(self) -> None:
        """Stop the running job; harmless when none runs."""
        self._cancel.set()

    def close(self) -> None:
        """Stop the worker."""
        self.cancel()
        with self._lock:
            self._stop()

    def call(
        self,
        function: Callable[..., Any],
        *args: Any,
        progress: Progress | None = None,
        **more: Any,
    ) -> Any:
        """``function(*args, **more)`` in the worker.

        Args:
            function: A function the worker can import by name.
            args: Its arguments, picklable.
            progress: Called here with what the function reports to its ``progress``.
            more: Keyword arguments.

        Raises:
            CancelledError: After :meth:`cancel`.
            JobError: If the job fails, takes too long or its process stops.
        """
        with self._lock:
            self._cancel.clear()
            deadline = time.monotonic() + self.limit
            try:
                pipe = self._ensure()
                pipe.send((function, args, more, progress is not None))
                while True:
                    if self._cancel.is_set():
                        self._stop()
                        raise CancelledError("cancelled")
                    if time.monotonic() > deadline:
                        self._stop()
                        raise JobError(f"stopped after the time limit of {self.limit:.0f} s")
                    if not pipe.poll(_POLL):
                        continue
                    kind, *rest = pipe.recv()
                    if kind == "progress":
                        if progress is not None:
                            progress(*rest)
                    elif kind == "error":
                        raise JobError(rest[0])
                    else:
                        return _receive(pipe, *rest)
            except (EOFError, OSError) as exc:
                self._stop()
                raise JobError(
                    "the meshing process stopped unexpectedly: out of memory, or a fault in "
                    "the CAD library"
                ) from exc


__all__ = ["CancelledError", "JobError", "ProcessRunner", "Runner", "time_limit"]

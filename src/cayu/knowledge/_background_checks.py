"""The rechecks at use that run on after the model was shown the entry.

A registry with ``while_rechecking="proceed"`` shows an entry at once and leaves its checks
running. :class:`BackgroundRechecks` keeps those runs, and the check tasks each run waits
for, referenced until they end, so none is garbage-collected mid-run; counts the runs for
``KnowledgeChecks.health()``; and cancels them when its owner closes: the registry
(``KnowledgeChecks.close``) and the binding that started them (``CayuApp.aclose`` drains
its own). A run may be on any event loop of the process, so the sets are guarded by a
thread lock and a run on another loop is cancelled through that loop.

Only a run is cancelled here, and at most once: the run cancels its own checks, once
each, and then waits for them, so a check's own cleanup after cancellation (releasing a
connection in a ``finally``) is never interrupted by a second cancellation. A drain waits
for the checks as well as the runs, so it doesn't report done while a check still cleans
up.

Invariant: a run and its checks are added while the tracker admits work, under the same
lock that ``seal`` takes, so once ``seal`` returns nothing is added to it again.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
from collections.abc import Iterable
from typing import Any


class BackgroundRechecks:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sealed = False
        self._runs: dict[asyncio.Future[Any], asyncio.AbstractEventLoop] = {}
        # The check tasks of those runs, waited for but never cancelled from here.
        self._checks: dict[asyncio.Future[Any], asyncio.AbstractEventLoop] = {}

    @property
    def pending(self) -> int:
        """Runs started and not ended."""

        with self._lock:
            return len(self._runs)

    @property
    def busy(self) -> bool:
        """Whether a run, or a check of one, hasn't ended yet."""

        with self._lock:
            return bool(self._runs or self._checks)

    @property
    def sealed(self) -> bool:
        with self._lock:
            return self._sealed

    def add(self, run: asyncio.Task[Any], checks: Iterable[asyncio.Task[Any]]) -> bool:
        """Keep ``run`` and its ``checks`` until each ends; ``False``, adding nothing, once
        sealed."""

        loop = run.get_loop()
        checks = list(checks)
        with self._lock:
            if self._sealed:
                return False
            self._runs[run] = loop
            for check in checks:
                self._checks[check] = loop
        run.add_done_callback(self._discard)
        for check in checks:
            check.add_done_callback(self._discard)
        return True

    def _discard(self, task: asyncio.Future[Any]) -> None:
        with self._lock:
            self._runs.pop(task, None)
            self._checks.pop(task, None)

    def seal(self) -> None:
        """Take no more runs; those running go on until cancelled or ended."""

        with self._lock:
            self._sealed = True

    def cancel(self) -> None:
        """Cancel every run not already being cancelled, each on its own loop. A cancelled
        run records nothing."""

        with self._lock:
            runs = list(self._runs.items())
        for run, loop in runs:
            # A closed loop's run is gone with it.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(cancel_once, run)

    async def drain(self, timeout_s: float) -> bool:
        """Seal, cancel every run and wait for the runs and their checks on this loop to
        end, at most ``timeout_s``; whether nothing is left. Work on another loop is
        cancelled there and counts as left until it ends."""

        self.seal()
        self.cancel()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + max(0.0, timeout_s)
        while True:
            with self._lock:
                here = [
                    task
                    for task, owner in (*self._runs.items(), *self._checks.items())
                    if owner is loop
                ]
            left = deadline - loop.time()
            if not here or left <= 0:
                break
            # A run ending can leave its checks still ending: look again until both are.
            await asyncio.wait(here, timeout=left, return_when=asyncio.FIRST_COMPLETED)
        return not self.busy


def cancel_once(task: asyncio.Future[Any]) -> None:
    """Cancel ``task`` unless it is done or a cancellation is already pending in it, so a
    task in its cleanup after one cancellation isn't interrupted by another."""

    if task.done():
        return
    if isinstance(task, asyncio.Task) and task.cancelling():
        return
    task.cancel()

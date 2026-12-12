"""Entry points of the processes `cayu doctor` spawns to publish its bundle.

A spawned child imports the module that defines its target before the target
runs, and the publication and reconciliation deadlines are already counting
then. Every child's target is defined here, so this module imports only what
cleaning up a staging file needs. The publisher's entry, which validates the
archive against the report models, lives in `cayu.cli._doctor_publisher`.
The doctor worker is the exception: its checks need nearly every module its
entry imports, so it reports when that import is done and its deadline starts
then.
"""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from cayu._support_bundle_staging import cleanup_support_bundle_staging

if TYPE_CHECKING:
    from multiprocessing.connection import Connection

_SELF_DEADLINE_EXIT_CODE = 124
_READY_SIGNAL = b"ready"


def _bounded_process_entry(
    lifetime_seconds: float,
    entry: Callable[..., None],
    *args: object,
    ready: Connection | None = None,
) -> None:
    """Give an owned child a deadline that survives loss of its parent.

    The target runs only after the child has imported every module its
    arguments name, so the lifetime starts when the imports are done. With
    `ready`, the child reports that moment to the parent, which starts its own
    deadline of the same length when the report arrives; the child's lifetime
    therefore ends no later than the parent's wait. The connection is closed
    before `entry` runs, so nothing the entry does can report again.
    """

    def expire() -> None:
        os._exit(_SELF_DEADLINE_EXIT_CODE)

    watchdog = threading.Timer(lifetime_seconds, expire)
    watchdog.daemon = True
    watchdog.start()
    if ready is not None:
        try:
            ready.send_bytes(_READY_SIGNAL)
        finally:
            ready.close()
    # Leave the daemon watchdog armed after the entry returns. Project code can
    # start a non-daemon thread that holds the child in interpreter shutdown;
    # the process lifetime, not only the target call, is the bounded resource.
    entry(*args)


def _await_worker_ready(connection: Connection, deadline: float) -> float | None:
    """Return when the worker reported its import done, or None if it did not.

    A child that exits before reporting closes its end, which ends the wait at
    once instead of at the deadline.
    """

    try:
        if not connection.poll(max(0.0, deadline - time.monotonic())):
            return None
        signal_bytes = connection.recv_bytes(maxlength=len(_READY_SIGNAL))
    except (EOFError, OSError):
        return None
    observed = time.monotonic()
    return observed if signal_bytes == _READY_SIGNAL else None


def _doctor_staging_reconciliation_entry(path: str, temporary_name: str) -> None:
    _silence_worker_side_channels()
    try:
        cleanup_support_bundle_staging(path, temporary_name)
    except BaseException:
        raise SystemExit(1) from None


def _silence_worker_side_channels() -> None:
    descriptor = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(descriptor, 1)
        os.dup2(descriptor, 2)
    finally:
        if descriptor not in {1, 2}:
            os.close(descriptor)
    sys.stdout = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115
    sys.stderr = open(os.devnull, "w", encoding="utf-8")  # noqa: SIM115

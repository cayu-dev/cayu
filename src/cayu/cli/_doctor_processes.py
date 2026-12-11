"""Entry points of the processes `cayu doctor` spawns to publish its bundle.

A spawned child imports the module that defines its target before the target
runs, and the publication and reconciliation deadlines are already counting
then. This module imports only what writing and cleaning up an archive needs,
not the project-boot modules `cayu.cli.doctor` imports for its worker.
"""

from __future__ import annotations

import os
import sys
import threading
from collections.abc import Callable

from cayu.support_bundles import cleanup_support_bundle_staging, write_support_bundle_atomic

_SELF_DEADLINE_EXIT_CODE = 124


def _bounded_process_entry(
    lifetime_seconds: float,
    entry: Callable[..., None],
    *args: object,
) -> None:
    """Give an owned child a deadline that survives loss of its parent."""

    def expire() -> None:
        os._exit(_SELF_DEADLINE_EXIT_CODE)

    watchdog = threading.Timer(lifetime_seconds, expire)
    watchdog.daemon = True
    watchdog.start()
    # Leave the daemon watchdog armed after the entry returns. Project code can
    # start a non-daemon thread that holds the child in interpreter shutdown;
    # the process lifetime, not only the target call, is the bounded resource.
    entry(*args)


def _doctor_publisher_entry(path: str, payload: bytes, temporary_name: str) -> None:
    _silence_worker_side_channels()
    try:
        write_support_bundle_atomic(path, payload, _temporary_name=temporary_name)
    except BaseException:
        raise SystemExit(1) from None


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

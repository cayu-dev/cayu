"""Entries the doctor tests hand to a spawned worker or publication child.

A spawned child imports the module that defines its entry before the entry
runs, and the parent's deadline for that child is already counting then.
Defining an entry here keeps the test module, and the runtime it imports, out
of that child.
"""

from __future__ import annotations

import os
import signal
import time


def _interrupt_parent_worker(
    _connection,
    _target: str | None,
    _sessions: tuple[str, ...],
    _request_costs=None,
) -> None:
    os.kill(os.getppid(), signal.SIGINT)
    time.sleep(30)


def _publish_then_lose_acknowledgement(
    path: str,
    payload: bytes,
    temporary_name: str,
) -> None:
    from cayu.support_bundles import write_support_bundle_atomic

    write_support_bundle_atomic(path, payload, _temporary_name=temporary_name)
    raise SystemExit(1)

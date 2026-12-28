"""Entries the doctor tests hand to a spawned worker or publication child.

A spawned child imports the module that defines its entry before the entry
runs, and the parent's deadline for that child is already counting then.
Defining an entry here keeps the test module, and the runtime it imports, out
of that child.
"""

from __future__ import annotations

import os
import signal
import struct
import threading
import time
from pathlib import Path

from cayu.cli._doctor_processes import _doctor_staging_reconciliation_entry


def _interrupt_parent_worker(
    _connection,
    target: str | None,
    _sessions: tuple[str, ...],
    _request_costs=None,
) -> None:
    assert target is not None
    while not Path(target).exists():
        time.sleep(0.01)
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


def _block_during_publication(path: str, payload: bytes, temporary_name: str) -> None:
    from cayu.support_bundles import write_support_bundle_atomic

    Path(path).with_name("publisher-started").write_text("started", encoding="utf-8")

    def block_fsync(_descriptor: int) -> None:
        time.sleep(30)

    os.__dict__["fsync"] = block_fsync
    write_support_bundle_atomic(path, payload, _temporary_name=temporary_name)


def _terminate_parent_during_publication(
    path: str,
    payload: bytes,
    temporary_name: str,
) -> None:
    del payload
    staging = Path(path).absolute().parent / temporary_name
    descriptor = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(descriptor)
    os.kill(os.getppid(), signal.SIGTERM)
    time.sleep(30)


def _slow_staging_reconciliation(path: str, temporary_name: str) -> None:
    from cayu.support_bundles import DEFAULT_SUPPORT_BUNDLE_LIMITS

    # Deterministically exceed the default five-second cleanup budget, as
    # interpreter startup can do on a loaded worker.
    time.sleep(DEFAULT_SUPPORT_BUNDLE_LIMITS.reconciliation_timeout_seconds + 1)
    _doctor_staging_reconciliation_entry(path, temporary_name)


def _leave_staging_then_fail(path: str, payload: bytes, temporary_name: str) -> None:
    del payload
    staging = Path(path).absolute().parent / temporary_name
    descriptor = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(descriptor)
    raise SystemExit(1)


def _block_during_staging_reconciliation(path: str, temporary_name: str) -> None:
    Path(path).with_name("reconciliation-started").write_text("started", encoding="utf-8")
    del temporary_name
    time.sleep(30)


def _block_past_child_deadline_during_publication(
    path: str,
    payload: bytes,
    temporary_name: str,
) -> None:
    del payload
    Path(path).with_name("stacked-publisher-started").write_text("started", encoding="utf-8")
    os.__dict__["_exit"] = lambda _code: None
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    staging = Path(path).absolute().parent / temporary_name
    descriptor = os.open(staging, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    os.close(descriptor)
    time.sleep(30)


def _block_past_child_deadline_during_reconciliation(
    path: str,
    temporary_name: str,
) -> None:
    del temporary_name
    Path(path).with_name("stacked-reconciliation-started").write_text(
        "started",
        encoding="utf-8",
    )
    os.__dict__["_exit"] = lambda _code: None
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    time.sleep(30)


def _write_partial_worker_payload(
    connection,
    _target: str | None,
    _sessions: tuple[str, ...],
    _request_costs=None,
) -> None:
    os.write(connection.fileno(), struct.pack("!i", 256) + b"{")
    time.sleep(30)


def _return_with_non_daemon_thread(marker: str) -> None:
    thread = threading.Thread(target=time.sleep, args=(30,), daemon=False)
    thread.start()
    Path(marker).write_text(str(os.getpid()), encoding="utf-8")


def _send_worker_payload_then_stall_shutdown(
    connection,
    _target: str | None,
    _sessions: tuple[str, ...],
    _request_costs=None,
) -> None:
    from cayu.support_bundles import SupportBundleOutcome, minimal_support_bundle_report

    thread = threading.Thread(target=time.sleep, args=(30,), daemon=False)
    thread.start()
    report = minimal_support_bundle_report(
        outcome=SupportBundleOutcome.BOOT_FAILED,
        reason_code="unsettled_worker_payload",
    )
    connection.send_bytes(report.model_dump_json().encode())
    connection.close()


def _send_worker_payload_then_settle_shutdown(
    connection,
    _target: str | None,
    _sessions: tuple[str, ...],
    _request_costs=None,
) -> None:
    from cayu.support_bundles import SupportBundleOutcome, minimal_support_bundle_report

    thread = threading.Thread(target=time.sleep, args=(1.5,), daemon=False)
    thread.start()
    report = minimal_support_bundle_report(
        outcome=SupportBundleOutcome.BOOT_FAILED,
        reason_code="settled_worker_payload",
    )
    connection.send_bytes(report.model_dump_json().encode())
    connection.close()

"""End a process with everything it started, by adopting what outlives its own parent.

For supervisors that run by path with ``python -I``, once for each tool call or command. So it
imports nothing of ``cayu`` and little else.
"""

from __future__ import annotations

import ctypes
import os
import signal
import time

_PR_SET_CHILD_SUBREAPER = 36
_POLL_SECONDS = 0.01
_EXIT_SOFTWARE = 70


def enable_child_subreaper() -> None:
    libc = ctypes.CDLL(None, use_errno=True)
    prctl = libc.prctl
    prctl.argtypes = [
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
    ]
    prctl.restype = ctypes.c_int
    if prctl(_PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "PR_SET_CHILD_SUBREAPER failed")


def direct_children() -> tuple[int, ...]:
    with open(f"/proc/self/task/{os.getpid()}/children", encoding="ascii") as children:
        return tuple(int(value) for value in children.read().split())


class ChildReapObservationError(OSError):
    """Carry constant-size worker evidence across a retryable waitpid failure."""

    def __init__(self, worker_status: int | None) -> None:
        self.worker_status = worker_status
        super().__init__("Child-process reaping observation failed.")


def reap_exited(
    *,
    worker_pid: int | None,
    worker_status: int | None,
) -> int | None:
    """Reap every exited child while retaining only the worker leader status."""

    while True:
        try:
            child_pid, status = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return worker_status
        except OSError as error:
            raise ChildReapObservationError(worker_status) from error
        if child_pid == 0:
            return worker_status
        if worker_status is None and worker_pid is not None and child_pid == worker_pid:
            worker_status = status


def signal_pid(child_pid: int, selected_signal: signal.Signals) -> None:
    try:  # noqa: SIM105 - contextlib would take longer to import than the rest here
        os.kill(child_pid, selected_signal)
    except ProcessLookupError:
        pass


def signal_group(process_group_id: int, selected_signal: signal.Signals) -> None:
    try:  # noqa: SIM105
        os.killpg(process_group_id, selected_signal)
    except ProcessLookupError:
        pass


def settle_owned_children(
    *,
    worker_process_group_id: int | None,
    worker_status: int | None,
    term_grace_seconds: float,
    kill_grace_seconds: float,
) -> int | None:
    phase_deadline = time.monotonic() + term_grace_seconds
    selected_signal = signal.SIGTERM
    while True:
        try:
            worker_status = reap_exited(
                worker_pid=worker_process_group_id,
                worker_status=worker_status,
            )
            children = direct_children()
        except ChildReapObservationError as error:
            worker_status = error.worker_status
            # Losing observation cannot be converted into cleanup proof. Keep
            # this owner alive with any leader status already reaped so the
            # next observation cannot mistake an unreapable PID for live work.
            time.sleep(_POLL_SECONDS)
            continue
        except (OSError, ValueError):
            # Losing observation cannot be converted into cleanup proof. Keep
            # this owner alive so the parent remains fenced and can retry.
            time.sleep(_POLL_SECONDS)
            continue
        if not children:
            return worker_status
        try:
            # Once waitpid() has reaped the worker leader, Linux may reuse its
            # numeric PID as an unrelated process-group ID.  Adopted survivors
            # are direct children of this subreaper and are signalled below, so
            # retaining group authority after that point is both unnecessary
            # and unsafe.
            if worker_process_group_id is not None and worker_status is None:
                signal_group(worker_process_group_id, selected_signal)
            for child_pid in children:
                signal_pid(child_pid, selected_signal)
        except OSError:
            time.sleep(_POLL_SECONDS)
            continue
        now = time.monotonic()
        if selected_signal is signal.SIGTERM and now >= phase_deadline:
            selected_signal = signal.SIGKILL
            phase_deadline = now + kill_grace_seconds
        # The configured KILL grace bounds the public owner's first proof
        # attempt.  If an uninterruptible child remains, this supervisor must
        # retain ownership instead of exiting and orphaning it.
        time.sleep(_POLL_SECONDS if now < phase_deadline else min(0.05, _POLL_SECONDS * 5))


def propagate_worker_status(status: int) -> int:
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    if os.WIFSIGNALED(status):
        selected_signal = os.WTERMSIG(status)
        if selected_signal not in {signal.SIGKILL, signal.SIGSTOP}:
            signal.signal(selected_signal, signal.SIG_DFL)
        os.kill(os.getpid(), selected_signal)
    return _EXIT_SOFTWARE

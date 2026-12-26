"""Observe whether a killed POSIX process group can still run anything."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def _group_exists(group: int) -> bool:
    """Ask the kernel whether the group has a member, unreaped ones included.

    Call it only once the group's leader has been reaped by its owner: it
    collects the exit status of every child this process has in the group.
    """
    # PID 1 and subreapers adopt orphaned descendants. Reap only children in
    # this recorded group; zombies cannot be stopped with signals.
    while True:
        try:
            pid, _status = os.waitpid(-group, os.WNOHANG)
        except ChildProcessError:
            break
        if pid == 0:
            break
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass  # A member exists that this user may not signal.
    return True


def _group_can_execute(group: int) -> bool:
    """Say whether an existing group may still have a member that runs.

    A container's PID 1 may never reap orphaned zombies. They cannot execute,
    hold files or receive signals, so a group of only zombies is stopped.
    Anything that cannot be observed counts as running. Without Linux's /proc
    that is every existing group. This walks the whole process table.
    """
    if sys.platform != "linux":
        return True
    try:
        entries = {entry.name for entry in Path("/proc").iterdir() if entry.name.isdecimal()}
        # PID 1 always exists. A /proc that hides it hides other users'
        # processes, so a member could be running without being listed.
        if "1" not in entries:
            return True
        found = False
        for entry in entries:
            # Ask the kernel for the group, so that no other process's entry has
            # to be readable. A member's name may hold any bytes: don't decode it.
            try:
                if os.getpgid(int(entry)) != group:
                    continue
                stat = Path(f"/proc/{entry}/stat").read_bytes()
            except (FileNotFoundError, ProcessLookupError):
                continue
            fields = stat.rsplit(b") ", 1)[1].split()
            found = True
            # A leader may exit while its other threads still execute.
            # Only a single-thread zombie proves this process is stopped.
            if fields[0] not in {b"Z", b"X"} or int(fields[17]) > 1:
                return True
        # No member at all: reaped since the caller asked, or not visible here.
        # Asking the kernel again tells the two apart.
        return not found
    except (OSError, ValueError, IndexError):
        return True


def _group_alive(group: int) -> bool:
    return _group_exists(group) and _group_can_execute(group)

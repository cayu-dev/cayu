"""Say what everything waits for when a test with several processes stands still."""

from __future__ import annotations

import asyncio
import gc
import inspect
import json
import sqlite3
import sys
import threading
import traceback
from collections.abc import Coroutine, Iterator
from pathlib import Path


async def within(seconds: float, work: Coroutine, *, hosts: dict, store: Path, capfd):
    """The result of ``work``; when it takes longer, print what it waits for and fail."""

    task = asyncio.create_task(work, name="the round")
    done, _ = await asyncio.wait({task}, timeout=seconds)
    if done:
        return task.result()
    report = "\n".join(_report(hosts, store))
    # Printed at once: cancelling what stands still may never return either.
    with capfd.disabled():
        print(f"\nNothing ended for {seconds} seconds.\n{report}", flush=True)
    task.cancel()
    raise AssertionError(report)


def _report(hosts: dict, store: Path) -> Iterator[str]:
    for name, host in hosts.items():
        writes = getattr(host, "writes", None)
        presence = host.app._session_control.execution_presence
        yield (
            f"PROCESS {name}: lost={host.dead} writes={writes and len(writes)} "
            f"last={writes[-1] if writes else None} store_locked={host.store._lock.locked()}"
        )
        for (session_id, *_), group in presence.groups.items():
            yield f"  owner of {session_id}: stopping={group.stop.is_set()} {group.task!r}"
    yield from _held(store)
    for task in asyncio.all_tasks():
        yield f"TASK {task.get_name()} cancelling={task.cancelling()}: {_waits(task)}"
    names = {thread.ident: thread.name for thread in threading.enumerate()}
    for ident, frame in sys._current_frames().items():
        frames = traceback.extract_stack(frame)[-8:]
        yield f"THREAD {names.get(ident)}: {' > '.join(_at(f.filename, f.lineno, f.name) for f in frames)}"


def _held(store: Path) -> Iterator[str]:
    """What the store says is held, read by a connection that waits for nothing."""

    connection = sqlite3.connect(store, timeout=0, isolation_level=None)
    try:
        for session_id, owner in connection.execute(
            "SELECT session_id, owner_json FROM cayu_session_execution_owners"
        ):
            yield f"LEASE of {session_id}: {owner}"
        for session_id, status, epoch, state in connection.execute(
            "SELECT id, status, run_epoch, state_json FROM cayu_sessions "
            "JOIN cayu_checkpoints ON session_id = id"
        ):
            yield f"SESSION {session_id}: {status}, run {epoch}, checkpoint {sorted(json.loads(state))}"
        connection.execute("BEGIN IMMEDIATE")
        connection.execute("ROLLBACK")
        yield "WRITE LOCK of the database: free"
    except sqlite3.OperationalError as error:
        yield f"WRITE LOCK of the database: {error}"
    finally:
        connection.close()


def _waits(task: asyncio.Task) -> str:
    """The whole chain of awaits, where ``Task.get_stack`` shows only its outermost frame."""

    waiting, chain = task.get_coro(), []
    while waiting is not None:
        kind = next((k for k in ("cr", "ag", "gi") if hasattr(waiting, f"{k}_frame")), None)
        if kind is not None:
            frame = getattr(waiting, f"{kind}_frame")
            if frame is not None:
                code = frame.f_code
                chain.append(_at(code.co_filename, frame.f_lineno, code.co_name))
            waiting = getattr(waiting, "gi_yieldfrom" if kind == "gi" else f"{kind}_await")
            continue
        # A step of an async generator, or a future's iterator, names what it is for only here.
        behind = gc.get_referents(waiting)
        waiting = next((item for item in behind if inspect.isasyncgen(item)), None)
        if waiting is None:
            chain.append(repr(next((item for item in behind if asyncio.isfuture(item)), behind)))
    return " > ".join(chain)


def _at(filename: str, line: int | None, name: str) -> str:
    return f"{Path(filename).name}:{line}:{name}"

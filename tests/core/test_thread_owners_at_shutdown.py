"""A loop that shuts down cancels every task; what a thread still uses must outlive the thread."""

from __future__ import annotations

import asyncio
import io
import tarfile
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace

import pytest

from cayu._filesystem_lock import cooperative_path_lock
from cayu.environments import bindings
from cayu.events import EventType
from cayu.observability.watchers import EventWatcher, run_event_watcher_handler
from cayu.runners._subprocess import _run_binary_stream_io
from cayu.runtime.evidence_spool import EvidenceSpool, IncrementalEvidenceLimits
from cayu.sessions._runtime_publication import (
    _OwnedOffThreadSessionCommitGuard,
    _run_session_commit_guard_owned,
)
from cayu.sessions.event_queries import EventQuery
from cayu.snapshots import bundles, containers
from cayu.workspaces._local_branch import _await_owned_thread


class _Work:
    """A thread's work that goes on for a while after the loop began to shut down."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.order: list[str] = []

    def __call__(self, *_args: object) -> None:
        self.started.set()
        # Long enough for the owner to clean up, if it doesn't wait.
        time.sleep(0.3)
        self.order.append("thread finished")

    def shut_down_during(self, owner: Callable[[], Awaitable[object]]) -> list[str]:
        async def owning() -> None:
            try:
                await owner()
            finally:
                self.order.append("owner cleans up")

        async def main() -> asyncio.Task[None]:
            task = asyncio.create_task(owning())
            while not self.started.is_set():
                await asyncio.sleep(0)
            return task

        asyncio.run(main())
        return self.order


def _copy_back_reads_its_archive(work: _Work, monkeypatch: pytest.MonkeyPatch) -> Awaitable[object]:
    content = io.BytesIO()
    with tarfile.open(fileobj=content, mode="w") as tar:
        tar.addfile(tarfile.TarInfo("a.txt"))
    monkeypatch.setattr(bindings, "_read_sync_tar_member", work)
    return bindings._extract_tar_to_workspace(
        SimpleNamespace(),  # type: ignore[arg-type]
        SimpleNamespace(open_reader=lambda: io.BytesIO(content.getvalue())),  # type: ignore[arg-type]
        staging_capacity=SimpleNamespace(),  # type: ignore[arg-type]
        transient_reserved=True,
        publication=SimpleNamespace(),  # type: ignore[arg-type]
    )


async def _evidence_is_sealed(work: _Work, monkeypatch: pytest.MonkeyPatch) -> None:
    with EvidenceSpool(IncrementalEvidenceLimits()) as spool:
        monkeypatch.setattr(spool, "seal", work)
        await spool.seal_async()


OWNERS: dict[str, Callable[[_Work, pytest.MonkeyPatch], Awaitable[object]]] = {
    "copy-back archive": _copy_back_reads_its_archive,
    "evidence spool": _evidence_is_sealed,
    "subprocess stream": lambda work, _: _run_binary_stream_io(work, operation="read"),
    "event watcher": lambda work, _: run_event_watcher_handler(
        EventWatcher(
            name="w", query=EventQuery(event_type=EventType.SESSION_COMPLETED), handler=work
        ),
        SimpleNamespace(),  # type: ignore[arg-type]
    ),
}


@pytest.mark.parametrize("name", OWNERS)
def test_the_owner_waits_for_its_thread(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    work = _Work()
    order = work.shut_down_during(lambda: OWNERS[name](work, monkeypatch))
    assert order == ["thread finished", "owner cleans up"]


def test_a_branch_gives_up_what_its_thread_still_made() -> None:
    work, abandoned = _Work(), []

    def capture() -> str:
        work()
        return "private copy"

    order = work.shut_down_during(
        lambda: _await_owned_thread(capture, abandon_result=abandoned.append)
    )
    assert order == ["thread finished", "owner cleans up"]
    assert abandoned == ["private copy"]


def test_a_store_commits_what_its_guard_changed() -> None:
    work = _Work()

    async def store() -> None:
        signal = await _run_session_commit_guard_owned(_OwnedOffThreadSessionCommitGuard(work))
        assert isinstance(signal, asyncio.CancelledError)
        work.order.append("committed")
        raise signal

    assert work.shut_down_during(store) == ["thread finished", "committed", "owner cleans up"]


def test_a_bundle_lock_taken_late_is_released(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = _Work()
    lock = cooperative_path_lock(tmp_path, "a.cayu", lock_directory_name="locks")

    class Late:
        def __enter__(self) -> None:
            work()
            lock.__enter__()

        def __exit__(self, *error: object) -> None:
            work.order.append("released")
            lock.__exit__(None, None, None)

    monkeypatch.setattr(bundles, "cooperative_path_lock", lambda *_args, **_kwargs: Late())

    async def owner() -> None:
        async with bundles._async_path_lock(tmp_path, "a.cayu", lock_directory_name="locks"):
            raise AssertionError("The cancelled caller must not get the lock.")

    assert work.shut_down_during(owner) == ["thread finished", "released", "owner cleans up"]


@pytest.mark.parametrize("ending", ("packed", "stream refused", "bundle unreadable"))
def test_a_stream_is_emptied_only_of_what_was_packed(
    ending: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    work = _Work()
    content = b"" if ending == "packed" else b"somebody's file"
    stream = io.BytesIO(content)

    def pack(_source: Path, destination: io.BytesIO) -> str:
        work()
        if ending == "bundle unreadable":
            raise bundles.AgentBundleError("bundle_unreadable")
        containers._prepare_empty_transactional_stream(destination)
        destination.write(b"container")
        return "receipt"

    monkeypatch.setattr(containers, "pack_agent_bundle", pack)
    order = work.shut_down_during(
        lambda: bundles._pack_container_without_abandoning_mutation(tmp_path, stream)
    )
    assert order == ["thread finished", "owner cleans up"]
    assert stream.getvalue() == content


def test_a_timeout_around_a_stream_export_does_not_cancel_the_next_await(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(containers, "pack_agent_bundle", lambda *_args: time.sleep(0.05))

    async def run() -> None:
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.01):
                await bundles._pack_container_without_abandoning_mutation(tmp_path, io.BytesIO())
        await asyncio.sleep(0)

    asyncio.run(run())

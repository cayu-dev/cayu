"""A discard that stops after any of its commits is finished once, by whoever comes next.

The database and the containers are copied after every commit of a discard, and after the
container's removal. Each copy is what a process that dies there leaves behind. Another
process then does one of the things that can come next, while Docker answers, is away once
or stays away.
"""

import asyncio
import contextlib
import inspect
import os
import shutil
import sqlite3
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.late_copy_back_support import MARKER
from tests.core.test_late_copy_back import _files
from tests.environments.test_docker_late_copy_back import _DockerWorker, _Fake

import cayu.environments.bindings as bindings
from cayu import EventType, Message, SessionStatus
from cayu.environments import DockerCodingEnvironmentFactory
from cayu.environments.lifecycle import EnvironmentLifecyclePolicy
from cayu.runners.docker import DockerRunner
from cayu.runtime import _sandbox_discard
from cayu.sessions.records import SessionStatusConflict
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
)
from cayu.sessions.requests import InterruptSessionRequest, ResumeRequest
from cayu.storage.sqlite import SQLiteSessionStore

SESSION = "late-docker"
KEPT = {"kept.txt": "kept"}
#: Each different state is met by a few of the things that can come next. ``meetings`` lets
#: all of them meet it, and ``commits`` also takes the commits that change no such state.
_CREATE = DockerCodingEnvironmentFactory.create
WALK = os.environ.get("CAYU_DISCARD_WALK", "")
_READS = ("load", "query", "list", "get", "count", "find", "inspect", "search", "read")


class _LaterWorker(_DockerWorker):
    """A process that starts ``hours`` later, when every lease of the lost one has expired."""

    def __init__(self, containers, root, hours):
        super().__init__(containers, str(root / "sessions.sqlite"), root, SESSION)
        self.store._ownership_clock = lambda: datetime.now(UTC) + timedelta(hours=hours)


def _copy(root, target):
    """Copy the database, the source and the containers that live."""

    target.mkdir()
    with (
        contextlib.closing(sqlite3.connect(root / "sessions.sqlite")) as source,
        contextlib.closing(sqlite3.connect(target / "sessions.sqlite")) as copied,
    ):
        source.backup(copied)
    for path in [root / "source", *root.glob("guest-*")]:
        shutil.copytree(path, target / path.name)


async def _discards(store):
    return [
        event.payload
        for event in await store.load_events(SESSION)
        if event.payload.get("error_type") == "SandboxDiscarded"
    ]


async def _step(store, containers):
    """How far the stored discard has come, and whether the container lives."""

    checkpoint = await store.load_checkpoint(SESSION) or {}
    marker = checkpoint.get(MARKER)
    intent = checkpoint.get("environment_factory_allocation_intents", {}).get("coding")
    allocated = "environment_factory_allocation_owner" in checkpoint
    return (
        "settled" if marker is None else "decided" if "discarded" in marker else "owed",
        intent["state"] if intent else "allocated" if allocated else "let go",
        "recorded" if await _discards(store) else "not recorded",
        "container" if containers.left() else "no container",
    )


@contextlib.contextmanager
def _after_each_commit(store, database, note):
    """Call ``note`` whenever a call of ``store`` has committed, or a container was removed."""

    inside = False
    with (
        pytest.MonkeyPatch.context() as patch,
        contextlib.closing(sqlite3.connect(database)) as observer,
    ):

        def version():
            return observer.execute("PRAGMA data_version").fetchone()[0]

        last = version()

        async def noted():
            nonlocal inside, last
            if not inside and (now := version()) != last:
                inside, last = True, now
                try:
                    await note()
                finally:
                    inside = False

        def wrap(original):
            async def call(self, *args, **kwargs):
                result = await original(self, *args, **kwargs)
                if self is store:
                    await noted()
                return result

            return call

        for name, member in inspect.getmembers(SQLiteSessionStore, inspect.iscoroutinefunction):
            if not name.startswith(("_", *_READS)):
                patch.setattr(SQLiteSessionStore, name, wrap(member))
        remove = DockerRunner._remove_container

        async def removed(runner):
            await remove(runner)
            await note()

        patch.setattr(DockerRunner, "_remove_container", removed)
        yield


@contextlib.contextmanager
def _docker(away):
    async def unreachable(*_args, **_kwargs):
        raise RuntimeError("Cannot connect to the Docker daemon")

    with pytest.MonkeyPatch.context() as patch:
        if away:
            for asked in ("reap_allocation", "is_allocation_disposed", "create"):
                patch.setattr(DockerCodingEnvironmentFactory, asked, unreachable)
        yield


async def _recover(app):
    return [
        await app.recover_incomplete_session(IncompleteSessionRecoveryRequest(session_id=SESSION))
    ]


async def _sweep(app):
    return await app.reconcile_orphaned_sessions(inactive_for_seconds=0)


async def _discard(app):
    return [await app.discard_session_sandbox(SESSION, reason="another reason")]


async def _discard_after_a_recovery(app):
    return [await app.discard_session_sandbox(SESSION, reason="another reason", recover_first=True)]


async def _close(app):
    return [await app.close_session(SESSION, reason="nobody continues it")]


async def _stop(app):
    request = InterruptSessionRequest(session_id=SESSION)
    return [event async for event in app.interrupt_session(request)]


async def _resume(app):
    request = ResumeRequest(session_id=SESSION, messages=[Message.text("user", "go on")])
    return [event async for event in app.resume(request)]


def _told(results, caplog):
    """What of a call named the container: its result, its events or only the log."""

    messages = [result.message for result in results if hasattr(result, "message")]
    events = [str(event.payload) for event in results if hasattr(event, "payload")]
    for where, said in (("result", messages), ("events", events), ("log", caplog.messages)):
        if any("SandboxDiscarded" in one or "was discarded by request" in one for one in said):
            return where, " ".join(said)
    return "nobody", ""


NEXT = {
    "recovery": _recover,
    "sweep": _sweep,
    "discard": _discard,
    "discard-recover-first": _discard_after_a_recovery,
    "close": _close,
    "stop": _stop,
    "resume": _resume,
}
THEN = ("resume", "close")
FINISHES = {"recovery", "sweep", "discard", "discard-recover-first"}


async def _walk(containers, root):
    """Discard the files of a lost worker's session, and copy what each step leaves."""

    first = _LaterWorker(containers, root, 0)
    await first.interrupt_with_copy_back_owed()
    await first.lose_lease()
    second = _LaterWorker(containers, root, 1)
    [container] = containers.left()
    containers.first = container.removeprefix("guest-")
    copies, seen = [], set()

    async def note():
        step = await _step(second.store, containers)
        if WALK == "commits" or step not in seen:
            seen.add(step)
            copies.append((step, root.parent / f"after-{len(copies)}"))
            _copy(root, copies[-1][1])

    await note()
    with _after_each_commit(second.store, root / "sessions.sqlite", note):
        result = await second.app.discard_session_sandbox(SESSION, reason="the first reason")
    assert result.actions[0] is IncompleteSessionRecoveryAction.DISCARDED_SANDBOX
    first.let_copy_go()
    await first.close()
    await second.close()
    return copies


@pytest.fixture
def containers(tmp_path, monkeypatch):
    monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
    root = tmp_path / "world"
    (root / "source").mkdir(parents=True)
    (root / "source" / "kept.txt").write_text("kept")
    made = _Fake(root, monkeypatch)
    made.created = []
    return made


async def _goes_on(containers, root, step, comes, away, then, caplog):
    """Let ``comes`` meet the state after ``step``, and end or continue the session."""

    worker = _LaterWorker(containers, root, 2)
    app, store = worker.app, worker.store
    decided, told = step[0] != "owed", []

    async def ask(follower):
        """Whoever finishes the discard tells its caller which container it was."""

        caplog.clear()
        before = await _step(store, containers)
        results = await NEXT[follower](app)
        after = await _step(store, containers)
        if before[0] != "settled" and after[0] == "settled" and await _discards(store):
            where, said = _told(results, caplog)
            # A new turn has no result of its own. Its events tell it.
            assert where == ("events" if follower == "resume" else "result"), (follower, said)
            assert containers.first in said, said
            if containers.left():
                assert "may still be" in said
            told.append(f"{follower}: {where}")
        return results

    try:
        with _docker(away != "answers"):
            try:
                results = [] if comes == "resume" and step[0] == "settled" else await ask(comes)
            except (SessionStatusConflict, RuntimeError) as refused:
                nothing_left = "nothing to discard" in str(refused)
                if decided and comes in FINISHES and not nothing_left:
                    raise
                told.append(f"{comes}: refused")
                results = []
            if decided and comes in FINISHES:
                assert (await _step(store, containers))[0] == "settled", results
        with _docker(away == "stays-away"):
            if MARKER in await store.load_checkpoint(SESSION):
                # Nobody finished it yet, or it was only owed and Docker was away.
                await ask("recovery" if decided or away != "stays-away" else "discard")
        assert MARKER not in await store.load_checkpoint(SESSION)
        discards = await _discards(store)
        if decided:
            assert [discard["reason"] for discard in discards] == ["the first reason"]
        assert len(discards) <= 1
        assert (_files(worker) == KEPT) is bool(discards)
        if discards and containers.left():
            assert away != "answers"
            # From now on only the history knows the container.
            [container] = containers.left()
            for word in (container.removeprefix("guest-"), "provider docker", "may still be"):
                assert word in discards[0]["error"], discards[0]["error"]
        status = (await store.load(SESSION)).status
        # Only closing ends it. A resume settles the files first, and then its turn runs.
        interrupted = status is SessionStatus.INTERRUPTED
        goes_on = interrupted or (comes == "resume" and status is SessionStatus.COMPLETED)
        assert goes_on or comes == "close"
        saved = _files(worker)
        if then == "resume" and goes_on:
            if step[0] == "settled":
                # The lost process may still have the claim of its recovery.
                await _recover(app)
            ended = (await worker.resume())[-1]
            assert ended.type is EventType.SESSION_COMPLETED, ended.payload.get("error")
            assert _files(worker) == {**saved, "next.txt": "next turn"}
        else:
            if goes_on:
                await _close(app)
            for _ in range(2):
                [result] = await _recover(app)
                assert result.status is SessionStatus.FAILED
            assert _files(worker) == saved
        end = "removed" if not containers.left() else "named"
        return f"{end} | {', '.join(told) or 'nothing left to tell'}"
    finally:
        await worker.close()


def _meetings():
    if WALK:
        docker = ("answers", "away-once", "stays-away")
        return [(comes, away, then) for comes in NEXT for away in docker for then in THEN]
    return [
        ("sweep", "stays-away", "close"),
        ("discard", "away-once", "resume"),
        ("close", "answers", "close"),
        ("stop", "answers", "resume"),
        ("resume", "answers", "resume"),
    ]


@pytest.mark.parametrize(("comes", "away", "then"), _meetings())
def test_every_step_of_a_discard_is_finished_once(
    containers, monkeypatch, caplog, comes, away, then
):
    async def scenario():
        copies = await _walk(containers, containers.root)
        assert copies[0][0][0] == "owed"
        assert copies[-1][0] == ("settled", "let go", "recorded", "no container")
        wrong = []
        for step, path in copies:
            containers.root = path.with_name(f"{path.name}-{then}")
            _copy(path, containers.root)
            monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
            name = f"{path.name} {', '.join(step)} | {comes} | {away} | {then}"
            try:
                ended = await asyncio.wait_for(
                    _goes_on(containers, containers.root, step, comes, away, then, caplog), 60
                )
                print(f"WALK {name} | {ended}")
            except Exception as error:
                wrong.append(f"{name}: {type(error).__name__}: {error}"[:500])
        assert not wrong, "\n" + "\n".join(wrong)

    asyncio.run(scenario())


@contextlib.contextmanager
def _refusing(store, at, calls_of):
    """Refuse the ``at``-th call of ``store``. Yields the names of the calls until then."""

    calls = []
    only = {"progress reports": "environment.lifecycle.progress", "the factory": "asked by it"}

    def counts(arguments):
        return calls_of not in only or only[calls_of] in str(arguments)

    def wrap(name, original):
        async def call(self, *args, **kwargs):
            if self is store and len(calls) < at and counts(args):
                calls.append(name)
                if len(calls) == at:
                    raise ConnectionError("The store does not answer.")
            return await original(self, *args, **kwargs)

        return call

    with pytest.MonkeyPatch.context() as patch:
        for name, member in inspect.getmembers(SQLiteSessionStore, inspect.iscoroutinefunction):
            if not name.startswith("_") and name != "close":
                patch.setattr(SQLiteSessionStore, name, wrap(name, member))
        yield calls


def _asks_a_store_itself(monkeypatch, store):
    """Let the factory look something up in ``store`` before it reconnects."""

    async def create(self, *args, **kwargs):
        try:
            await store.load("asked by it")
        except ConnectionError as error:
            raise RuntimeError("The sandbox can't be reached.") from error
        return await _CREATE(self, *args, **kwargs)

    monkeypatch.setattr(DockerCodingEnvironmentFactory, "create", create)


@pytest.mark.parametrize("calls_of", ["recovery", "progress reports", "the factory"])
def test_recover_first_gives_nothing_up_when_only_the_store_fails(
    containers, monkeypatch, calls_of
):
    """No failure of the store says anything about the files, whichever call it hits."""

    async def scenario():
        # The environment's own code then writes to the store while it copies.
        policy = EnvironmentLifecyclePolicy(progress_min_interval_seconds=0.0)
        monkeypatch.setattr(_DockerWorker, "lifecycle_policy", policy)
        first = _LaterWorker(containers, containers.root, 0)
        await first.interrupt_with_copy_back_owed()
        await first.lose_lease()
        owed = containers.root
        # Every eleventh call meets some of each phase; ``CAYU_DISCARD_WALK`` takes them all.
        at, wrong, refused = 1, [], 0
        while True:
            containers.root = owed.with_name(f"refused-{at}")
            _copy(owed, containers.root)
            monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
            worker = _LaterWorker(containers, containers.root, 1)
            if calls_of == "the factory":
                _asks_a_store_itself(monkeypatch, worker.store)
            with _refusing(worker.store, at, calls_of) as calls:
                try:
                    [result] = await asyncio.wait_for(_discard_after_a_recovery(worker.app), 60)
                    said = f"{[action.value for action in result.actions]} {result.message}"
                except Exception as error:
                    said = f"{type(error).__name__}: {error}"
                    refused += 1
            step = await _step(worker.store, containers)
            saved = "answer.txt" in _files(worker)
            if (
                await _discards(worker.store)
                or step[0] == "decided"
                or not (saved or containers.left())
            ):
                wrong.append(f"{at} {calls[-1]}: {step} {said}"[:500])
            await worker.close()
            if len(calls) < at:
                assert saved and step[0] == "settled", said
                break
            at += 11 if calls_of == "recovery" and not WALK else 1
        first.let_copy_go()
        await first.close()
        assert not wrong, "\n" + "\n".join(wrong)
        assert refused > (0 if calls_of == "the factory" else 1)

    asyncio.run(scenario())


@pytest.mark.parametrize("after", ["the decision", "letting go"])
def test_a_late_worker_neither_copies_nor_ends_the_discard(containers, monkeypatch, after):
    """The worker that owed the files wakes up between two steps of their discard."""

    async def scenario():
        first = _LaterWorker(containers, containers.root, 0)
        await first.interrupt_with_copy_back_owed()
        await first.lose_lease()
        second = _LaterWorker(containers, containers.root, 1)
        step = "remove_sandbox" if after == "the decision" else "record_discard"
        go_on, seen = getattr(_sandbox_discard, step), []

        async def first_wakes_up(*args, **kwargs):
            before = await second.store.load_checkpoint(SESSION)
            first.let_copy_go()
            assert await first.app.drain_environment_cleanups(timeout_s=30)
            assert await second.store.load_checkpoint(SESSION) == before
            assert _files(second) == KEPT
            seen.append(before)
            return await go_on(*args, **kwargs)

        monkeypatch.setattr(_sandbox_discard, step, first_wakes_up)
        result = await second.app.discard_session_sandbox(SESSION, reason="the first reason")
        assert result.actions[0] is IncompleteSessionRecoveryAction.DISCARDED_SANDBOX
        assert "discarded" in seen[0][MARKER]
        if after == "the decision":
            # Only the marker that names this allocation keeps its removal from other paths.
            owns = _sandbox_discard.removes_allocation
            assert owns(second.lifecycle, seen[0], "coding")
            decision = {**seen[0][MARKER]["discarded"], "allocation_id": "another"}
            other = {**seen[0], MARKER: {**seen[0][MARKER], "discarded": decision}}
            assert not owns(second.lifecycle, other, "coding")
            unmarked = {key: value for key, value in seen[0].items() if key != MARKER}
            assert not owns(second.lifecycle, unmarked, "coding")
        retired = seen[0].get("environment_factory_retired_disposals", {})
        assert ("coding" in retired) is (after == "letting go")
        assert [discard["reason"] for discard in await _discards(second.store)] == [
            "the first reason"
        ]
        assert _files(second) == KEPT
        assert containers.left() == []
        await _close(second.app)
        await first.close()
        await second.close()

    asyncio.run(scenario())


def test_a_worker_that_recorded_nothing_recognises_a_finished_discard(containers):
    """The marker of its files doesn't name its bind, and is gone by the time it wakes up."""

    async def scenario():
        first = _LaterWorker(containers, containers.root, 0)
        await first.interrupt_with_copy_back_owed()
        await first.lose_lease()
        first.lifecycle._active_environment_setups[SESSION].copy_back_claim.recorded = False
        second = _LaterWorker(containers, containers.root, 1)

        def unnamed(_session, checkpoint):
            marker = {key: value for key, value in checkpoint[MARKER].items() if key != "bind_id"}
            return {**checkpoint, MARKER: marker}

        await second.store.transform_checkpoint(SESSION, unnamed)
        result = await second.app.discard_session_sandbox(SESSION, reason="the first reason")
        assert result.actions[0] is IncompleteSessionRecoveryAction.DISCARDED_SANDBOX
        assert MARKER not in await second.store.load_checkpoint(SESSION)
        first.let_copy_go()
        assert await first.app.drain_environment_cleanups(timeout_s=30)
        assert first.lifecycle._active_environment_setups == {}
        assert _files(second) == KEPT
        await first.close()
        await second.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("comes", sorted(FINISHES))
def test_a_container_that_was_let_go_is_still_named_after_a_crash(containers, comes):
    """Docker was away, and the process died before the history had the answer."""

    async def died(*_args, **_kwargs):
        raise RuntimeError("the process died")

    async def scenario():
        first = _LaterWorker(containers, containers.root, 0)
        await first.interrupt_with_copy_back_owed()
        await first.lose_lease()
        second = _LaterWorker(containers, containers.root, 1)
        with _docker(True), pytest.MonkeyPatch.context() as fault:
            fault.setattr(_sandbox_discard, "record_discard", died)
            with pytest.raises(RuntimeError, match="the process died"):
                await second.app.discard_session_sandbox(SESSION, reason="the first reason")
        assert await _step(second.store, containers) == (
            "decided",
            "let go",
            "not recorded",
            "container",
        )
        third = _LaterWorker(containers, containers.root, 2)
        results = await NEXT[comes](third.app)
        [container] = containers.left()
        [discard] = await _discards(third.store)
        assert discard["reason"] == "the first reason"
        for word in (container.removeprefix("guest-"), "provider docker", "may still be"):
            assert word in discard["error"], discard["error"]
            # The command shows the message, and not the events.
            assert word in results[0].message, results[0].message
        first.let_copy_go()
        for worker in (first, second, third):
            await worker.close()
        assert _files(third) == KEPT

    asyncio.run(scenario())

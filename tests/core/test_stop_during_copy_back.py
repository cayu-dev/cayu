"""A stop that lands while a turn's workspace is copied back.

However it lands, the session ends ``interrupted`` and the copy-back is either done or
owed by the checkpoint until recovery does it. A completed turn stays completed, and its
work is copied back as for a completed session.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
from pathlib import Path
from types import SimpleNamespace

import pytest
from tests.core.test_closed_turn_stop_recovery import (
    _another_process,
    _copied_back,
    _copies_after_each_write,
    _count,
    _finish,
    _kill_before_copy_back,
    _source_offline,
    _state,
    _stop,
    _stop_after_turn,
    _SyncingFactory,
    _until,
    _work_in,
    _World,
)
from tests.core.test_environment_lifecycle_failure_evidence_retry import _WriteOutput
from tests.core.test_recorded_stop_recovery import (
    _collect,
    _identity,
    _new_id,
    _recover,
    _resume,
)
from tests.core.test_session_rollover_endings import _policy
from tests.environments.test_docker_lost_model_call_recovery import _app as _docker_app
from tests.environments.test_docker_lost_model_call_recovery import _identity as _docker_identity
from tests.environments.test_docker_lost_model_call_recovery import _LocalContainer
from tests.faults.test_workspace_sync_failure import FailOnceWriteWorkspace

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, SessionStatus
from cayu.environments import Environment, EnvironmentSpec
from cayu.environments.bindings import SyncBinding
from cayu.environments.factory import EnvironmentFactoryResult
from cayu.evals.testing import ScriptedModelProvider
from cayu.observability import EventSink
from cayu.providers import ModelStreamEvent
from cayu.runners import LocalRunner
from cayu.runtime._environment_lifecycle import (
    _MAX_LAZY_ENVIRONMENT_CLEANUP_SETTLEMENTS,
    EnvironmentLifecycle,
)
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._session_finalization import SessionFinalization
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
    active_invocation_execution_profile_is_released,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.records import SessionStatusConflict
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
)
from cayu.sessions.requests import InterruptSessionRequest, ResumeRequest
from cayu.storage import SQLiteSessionStore
from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskStatus
from cayu.workspaces import LocalWorkspace

_MARKER = "pending_completion_finalization"
_REPAIRED = IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION


def _place(root: Path, sync_back: str, runner=None) -> Environment:
    for name in ("source", "target"):
        (root / name).mkdir(exist_ok=True)
    return Environment(
        EnvironmentSpec(name="place", execution_profile_identity=_identity("place")),
        workspace=LocalWorkspace(root / "source", workspace_id="source"),
        runner=runner,
        binding=SyncBinding(
            target_workspace=LocalWorkspace(root / "target", workspace_id="target"),
            max_file_bytes=1024,
            sync_back=sync_back,
        ),
    )


class _Deferred(_SyncingFactory):
    def __init__(self, root: Path, sync_back: str) -> None:
        super().__init__(root)
        self.sync_back = sync_back

    async def create(self, request) -> EnvironmentFactoryResult:
        return EnvironmentFactoryResult(
            environment=_place(self.root, self.sync_back, LocalRunner(self.root)),
            reconnect_metadata={"resource": "one"},
        )

    reconnect = create


def _environment(kind: str, root: Path, sync_back: str):
    return (_place if kind == "static" else _Deferred)(root, sync_back)


class _Hold:
    """Holds the first copy-back: before it copies (``copying``) or right after (``copied``)."""

    def __init__(self, at: str) -> None:
        self.at = at
        self.reached, self.go = asyncio.Event(), asyncio.Event()
        self.outcomes: list[str | None] = []
        self.fails = False

    async def _wait(self) -> None:
        if not self.reached.is_set():
            self.reached.set()
            await self.go.wait()

    @contextlib.contextmanager
    def active(self):
        finalize = SyncBinding.finalize
        finalize_event = EnvironmentLifecycle.finalize_terminal_event
        hold = self

        async def held(self, bound, *, outcome=None, metadata=None):
            hold.outcomes.append(outcome)
            if hold.at == "copying":
                await hold._wait()
            if hold.fails:
                raise OSError("the source is away")
            return await finalize(self, bound, outcome=outcome, metadata=metadata)

        async def held_event(self, **kwargs):
            result = await finalize_event(self, **kwargs)
            if hold.at == "copied":
                await hold._wait()
            return result

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(SyncBinding, "finalize", held)
            patch.setattr(EnvironmentLifecycle, "finalize_terminal_event", held_event)
            yield self


def _run(session_id: str, **claim) -> RunRequest:
    return RunRequest(
        session_id=session_id,
        agent_name="worker",
        environment_name="place",
        messages=[Message.text("user", "go")],
        **claim,
    )


async def _until_interrupting(world: _World, session_id: str) -> None:
    async with asyncio.timeout(30):
        while (await world.sessions.load(session_id)).status is not SessionStatus.INTERRUPTING:
            await asyncio.sleep(0.01)


def _names(events) -> list[str]:
    return [event.type.value for event in events]


async def _assert_stopped(world: _World, root: Path, session_id: str) -> dict:
    """The stop won, the turn stayed completed, and its work is in the source."""

    ending = await _state(world, [], session_id)
    assert ending["status"] is SessionStatus.INTERRUPTED
    assert _count(ending, EventType.INTERACTION_COMPLETED) == 1
    for other in (
        EventType.INTERACTION_INTERRUPTED,
        EventType.SESSION_COMPLETED,
        EventType.SESSION_FAILED,
    ):
        assert _count(ending, other) == 0, other
    assert _count(ending, EventType.SESSION_INTERRUPTED) == 1
    assert _count(ending, EventType.TURN_COMPLETED) == 1
    assert _MARKER not in ending["checkpoint"]
    assert "pending_session_interrupt" not in ending["checkpoint"]
    assert _copied_back(root)
    return ending


async def _assert_goes_on(world: _World, root: Path, environment, session_id: str) -> None:
    """In a new process: nothing is left to recover, and the next turn finds the work."""

    with _another_process():
        app, _ = world.app(environment)
        before = await _state(world, [], session_id)
        assert await app.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        await _recover(app, session_id)
        assert await _state(world, [], session_id) == before
        seen = []
        world.during_turn = lambda: seen.append((root / "target" / "work.txt").read_text())
        assert await _resume(app, session_id) is EventType.SESSION_COMPLETED
        assert seen == ["the turn's work"]
        await app.aclose()


@pytest.mark.parametrize("kind", ["static", "deferred"])
@pytest.mark.parametrize("sync_back", ["always", "on_success"])
@pytest.mark.parametrize("at", ["copying", "copied"])
@pytest.mark.parametrize("by", ["same", "other"])
def test_a_stop_during_a_completed_turns_copy_back_ends_interrupted_with_the_files(
    by, at, sync_back, kind, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id = _new_id()
        await world.tasks.create_task(TaskCreate(task_id=f"job-{session_id}", type="job"))
        app, hook = world.app(_environment(kind, tmp_path, sync_back))
        other, _ = world.app(_environment(kind, tmp_path, sync_back))
        with _Hold(at).active() as hold:
            run = asyncio.create_task(
                _collect(app.run(_run(session_id, task_id=f"job-{session_id}")))
            )
            await _until(hold.reached)
            stop = asyncio.create_task(_stop(app if by == "same" else other, session_id))
            await _until_interrupting(world, session_id)
            if by == "other":
                hold.go.set()
            [stopped] = await asyncio.wait_for(stop, 30)
            streamed = await asyncio.wait_for(run, 30)
            # Its live worker finishes the copy-back without being asked to.
            async with asyncio.timeout(30):
                while _MARKER in await world.sessions.load_checkpoint(session_id):
                    await asyncio.sleep(0.01)
            assert await app.drain_environment_cleanups(timeout_s=10)
        assert stopped.type is EventType.SESSION_INTERRUPTED
        ending = await _assert_stopped(world, tmp_path, session_id)
        assert set(hold.outcomes) == {"completed"}
        # The stop ends the session, not the job it worked on.
        assert ending["task"][0] is TaskStatus.RUNNING
        assert len(hook.stopped) == 1
        if by == "other":
            assert _names(streamed) == _names(await world.sessions.load_events(session_id))
        # A repeated stop reports the same one.
        assert [event.id for event in await _stop(other, session_id)] == [stopped.id]
        await other.aclose()
        await app.aclose()
        await world.tasks.complete_task(f"job-{session_id}", {}, worker_id=None)
        await _assert_goes_on(world, tmp_path, _environment(kind, tmp_path, sync_back), session_id)
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 90))


@pytest.mark.parametrize("sync_back", ["always", "on_success"])
def test_a_stop_before_the_copy_back_began_still_copies_as_for_a_completed_turn(
    sync_back, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id = _new_id()
        app, _ = world.app(_place(tmp_path, sync_back))
        closed = asyncio.Event()
        bind = type(app._session_engine._terminal_event_publication).bind_to_run_operation

        async def before_copying(self, event, **kwargs):
            if event.type is EventType.SESSION_COMPLETED:
                closed.set()
                await asyncio.Event().wait()
            return await bind(self, event, **kwargs)

        with pytest.MonkeyPatch.context() as patch, _Hold("never").active() as hold:
            patch.setattr(
                type(app._session_engine._terminal_event_publication),
                "bind_to_run_operation",
                before_copying,
            )
            run = asyncio.create_task(_collect(app.run(_run(session_id))))
            await _until(closed)
            await asyncio.wait_for(_stop(app, session_id), 30)
            await asyncio.wait_for(run, 30)
        assert hold.outcomes == ["completed"]
        await _assert_stopped(world, tmp_path, session_id)
        [finalized] = [
            event.payload
            for event in await world.sessions.load_events(session_id)
            if event.type is EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED
        ]
        assert (finalized["outcome"], finalized["terminal_outcome"]) == (
            "completed",
            "interrupted",
        )
        await app.aclose()
        await _assert_goes_on(world, tmp_path, _place(tmp_path, sync_back), session_id)
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


def _finished(state: dict) -> list[tuple[str, str | None]]:
    return [
        (payload["outcome"], payload.get("terminal_outcome"))
        for name, payload in state["events"]
        if name == EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED.value
    ]


@pytest.mark.parametrize("kind", ["static", "deferred"])
@pytest.mark.parametrize("lost", [None, "decided", "unpublished", "cleaned", "half", "aborted"])
def test_a_stopped_turn_with_messages_queued_copies_back_as_a_completed_one(
    lost, kind, tmp_path
) -> None:
    """``aborted``: the failed worker lives on, and the cleanup of its run copies back."""

    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id = _new_id()
        aborted = lost == "aborted"
        app, _, _ = await _stop_after_turn(
            world,
            session_id,
            lost="unpublished" if aborted else lost,
            factory=_environment(kind, tmp_path, "on_success"),
            killed=not aborted,
        )
        await app.aclose()
        world.during_turn = lambda: None
        if lost in ("decided", "unpublished"):
            _kill_before_copy_back(tmp_path)
        else:
            assert _copied_back(tmp_path)
        left = await _state(world, [], session_id)
        assert left["status"] is (
            SessionStatus.INTERRUPTED if lost is None else SessionStatus.INTERRUPTING
        )
        newer = tmp_path / "source" / "work.txt"
        if aborted:
            newer.write_text("a person's later edit")
        world.hours += 1
        with _another_process():
            app, _ = world.app(_environment(kind, tmp_path, "on_success"))
            if lost is not None:
                await _recover(app, session_id)
            ending = await _state(world, [], session_id)
            assert ending["status"] is SessionStatus.INTERRUPTED
            assert _count(ending, EventType.SESSION_INTERRUPTED) == 1
            assert _finished(ending) == [("completed", "interrupted")]
            assert _MARKER not in ending["checkpoint"]
            if aborted:
                assert newer.read_text() == "a person's later edit"
            else:
                assert _copied_back(tmp_path)
            assert await _resume(app, session_id) is EventType.SESSION_COMPLETED
            await app.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 120))


@pytest.mark.parametrize("left", ["completed", "interrupted"])
@pytest.mark.parametrize("entry", ["close", "abandon", "orphans"])
def test_without_its_environment_a_stop_that_owes_a_copy_back_is_left_alone(
    entry, left, tmp_path
) -> None:
    async def scenario() -> None:
        world, session_id = await _lost(tmp_path, left=left, kind="static", sync_back="always")
        before = await _state(world, [], session_id)
        with _another_process():
            app, hook = world.app()
            if entry == "orphans":
                await _finish(app, session_id, entry)
            else:
                end = app.close_session if entry == "close" else app.abandon_session
                with pytest.raises((KeyError, SessionStatusConflict)):
                    await end(session_id, reason="Not needed any more")
            after = await _state(world, [hook], session_id)
            for unchanged in ("status", "events", "checkpoint"):
                assert after[unchanged] == before[unchanged]
            await app.aclose()
        with _another_process():
            app, _ = world.app(_place(tmp_path, "always"))
            assert _REPAIRED in (await _recover(app, session_id)).actions
            await app.aclose()
        await _assert_recovered(world, session_id, left)
        assert _copied_back(tmp_path)
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 90))


@pytest.mark.parametrize("stored", ["copying", "failing"])
def test_a_copy_back_that_fails_after_the_stop_stays_owed(stored, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id = _new_id()
        await world.tasks.create_task(TaskCreate(task_id=f"job-{session_id}", type="job"))
        app, _ = world.app(_place(tmp_path, "on_success"))
        other, _ = world.app(_place(tmp_path, "on_success"))
        deciding, decide = asyncio.Event(), asyncio.Event()

        def held(write):
            async def before_the_failure(self, *args, **kwargs):
                failure = kwargs.get("to_status", SessionStatus.FAILED) is SessionStatus.FAILED
                if failure and not deciding.is_set():
                    deciding.set()
                    await decide.wait()
                return await write(self, *args, **kwargs)

            return before_the_failure

        with _Hold("copying").active() as hold, pytest.MonkeyPatch.context() as patch:
            if stored == "failing":
                # Whichever write of the failure is first, the run has decided on it.
                for owner, name in (
                    (type(world.sessions), "transition_status"),
                    (SessionFinalization, "fail_task"),
                ):
                    patch.setattr(owner, name, held(getattr(owner, name)))
            run = asyncio.create_task(
                _collect(app.run(_run(session_id, task_id=f"job-{session_id}")))
            )
            await _until(hold.reached)
            if stored == "failing":
                hold.fails = True
                hold.go.set()
                await _until(deciding)
            stop = asyncio.create_task(_stop(other, session_id))
            await _until_interrupting(world, session_id)
            decide.set()
            hold.fails = True
            hold.go.set()
            [stopped] = await asyncio.wait_for(stop, 30)
            await asyncio.wait_for(run, 30)
            left = await _state(world, [], session_id)
            later = world.copy("later")
        assert left["status"] is SessionStatus.INTERRUPTED
        # Success is not reported: the failure is recorded, and the stop names it.
        assert _count(left, EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED) == 1
        assert "binding_finalize_error" in stopped.payload
        assert _count(left, EventType.SESSION_FAILED) == 0
        assert left["task"][0] is TaskStatus.RUNNING
        assert _MARKER in left["checkpoint"]
        assert not _copied_back(tmp_path)
        await later.tasks.complete_task(f"job-{session_id}", {}, worker_id=None)
        with _another_process():
            fresh, _ = later.app(_place(tmp_path, "on_success"))
            # Closed as failed, no recovery would accept the copy-back any more.
            before = await _state(later, [], session_id)
            with pytest.raises(SessionStatusConflict, match="recover it first"):
                await fresh.close_session(session_id, reason="nobody needs it")
            # Nor does a successor follow it: its files are still to come.
            later.context_policy = _policy()
            rolling, _ = later.app(_place(tmp_path, "on_success"))
            later.context_policy = None
            with pytest.raises(ValueError, match="pending_completion_finalization"):
                await rolling.roll_over_session(
                    session_id, successor_session_id="next", seed="Go on"
                )
            await rolling.aclose()
            assert await _state(later, [], session_id) == before
            assert (tmp_path / "target" / "work.txt").read_text() == "the turn's work"
            assert _REPAIRED in (await _recover(fresh, session_id)).actions
            await fresh.aclose()
        await _assert_stopped(later, tmp_path, session_id)
        await _assert_goes_on(later, tmp_path, _place(tmp_path, "on_success"), session_id)
        await later.close()
        for closing in (other, app):
            await closing.aclose(timeout_s=0.1)
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


async def _lost(
    root: Path, *, left: str, kind: str, sync_back: str, later_turn: bool = False
) -> tuple[_World, str]:
    """What a worker lost around a stopped copy-back leaves to another process.

    ``completed`` and ``interrupted`` name the outcome of the marker of a copy-back that
    was running. After ``copied`` the files were already back; the worker died before it
    could say so. ``half`` lacks only the stop's status.
    """

    world = _World("sqlite", root / "world")
    session_id = _new_id()
    answering = asyncio.Event()
    app, _ = world.app(_environment(kind, root, sync_back))
    if later_turn:
        # The same worker has copied an earlier turn back.
        await _collect(app.run(_run(session_id)))
    if left == "interrupted":
        provider = app._provider_registry.get("scripted").provider

        async def stream(request):
            _work_in(root)()
            answering.set()
            await asyncio.Event().wait()
            yield ModelStreamEvent.completed()

        provider.stream = stream
    else:
        world.during_turn = _work_in(root)
    other, _ = world.app(_environment(kind, root, sync_back))
    published = asyncio.Event()
    settle = type(world.sessions).transition_status_and_checkpoint

    async def lose_status(self, *args, **kwargs):
        if kwargs.get("to_status") is SessionStatus.INTERRUPTED:
            if published.is_set():
                raise RuntimeError("the publisher was lost")
            published.set()
            await asyncio.Event().wait()
        return await settle(self, *args, **kwargs)

    at = "copied" if left == "copied" else "copying"
    with (
        _Hold(at).active() as hold,
        pytest.MonkeyPatch.context() as patch,
    ):
        patch.setattr("cayu.runtime._session_control.ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 5)
        if left == "half":
            patch.setattr(type(world.sessions), "transition_status_and_checkpoint", lose_status)
        again = ResumeRequest(session_id=session_id, messages=[Message.text("user", "go")])
        run = asyncio.create_task(
            _collect(app.resume(again) if later_turn else app.run(_run(session_id)))
        )
        if left == "interrupted":
            await _until(answering)
        else:
            await _until(hold.reached)
        # From another process, except that only its own run's stop cancels a model call.
        stop = asyncio.create_task(_stop(app if left == "interrupted" else other, session_id))
        await _until_interrupting(world, session_id)
        if left == "interrupted":
            await _until(hold.reached)
        if left == "half":
            hold.go.set()
            await _until(published)
        later = world.copy("later")
        seal_path = root / "target" / ".cayu-bind-seal"
        saved_seal = seal_path.read_bytes() if seal_path.is_file() else None
        for task in (stop, run):
            task.cancel()
        hold.go.set()
        await asyncio.gather(stop, run, return_exceptions=True)
        for closing in (other, app):
            await closing.aclose(timeout_s=0.1)
    await world.close()
    checkpoint = await later.sessions.load_checkpoint(session_id)
    assert (await later.sessions.load(session_id)).status is SessionStatus.INTERRUPTING
    if left != "half":
        outcome = "interrupted" if left == "interrupted" else "completed"
        assert checkpoint[_MARKER]["outcome"] == outcome
    if left in ("completed", "interrupted"):
        _kill_before_copy_back(root)
    if saved_seal is not None and left != "half":
        seal_path.write_bytes(saved_seal)
    _work_in(root)()
    return later, session_id


async def _assert_recovered(world: _World, session_id: str, left: str) -> None:
    ending = await _state(world, [], session_id)
    assert ending["status"] is SessionStatus.INTERRUPTED
    assert _MARKER not in ending["checkpoint"]
    closes = [
        name
        for name, _ in ending["events"]
        if name in ("interaction.completed", "interaction.interrupted")
    ]
    assert closes == [
        "interaction.interrupted" if left == "interrupted" else "interaction.completed"
    ]
    for kind in (EventType.SESSION_INTERRUPTED, EventType.TURN_COMPLETED):
        assert _count(ending, kind) == 1
    assert _count(ending, EventType.SESSION_FAILED) == 0
    assert _count(ending, EventType.SESSION_COMPLETED) == 0


@pytest.mark.parametrize("kind", ["static", "deferred"])
@pytest.mark.parametrize("entry", ["recover", "orphans", "resume"])
@pytest.mark.parametrize("left", ["completed", "copied", "interrupted", "half"])
def test_recovery_finishes_a_stop_whose_worker_died_copying_back(
    left, entry, kind, tmp_path
) -> None:
    async def scenario() -> None:
        # A completed turn's work is copied back under either policy, a cut-off turn's not.
        sync_back = "always" if left == "interrupted" else "on_success"
        world, session_id = await _lost(tmp_path, left=left, kind=kind, sync_back=sync_back)
        environment = _environment(kind, tmp_path, sync_back)
        newer = tmp_path / "source" / "work.txt"
        if left in ("copied", "half"):
            # The work was already back, and a person has gone on from there.
            assert _copied_back(tmp_path)
            newer.write_text("a person's later edit")
        with _another_process():
            app, hook = world.app(environment)
            if entry == "resume":
                await _resume(app, session_id)
                if left not in ("copied", "half"):
                    assert _copied_back(tmp_path)
                assert (await world.sessions.load(session_id)).status is SessionStatus.COMPLETED
            else:
                await _finish(app, session_id, entry)
                assert len(hook.stopped) == 1
                await _assert_recovered(world, session_id, left)
                if left in ("copied", "half"):
                    assert newer.read_text() == "a person's later edit"
                else:
                    assert _copied_back(tmp_path)
                await _finish(app, session_id, entry)
                assert len(hook.stopped) == 1
                assert await _resume(app, session_id) is EventType.SESSION_COMPLETED
            await app.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 90))


def _recovery_phase(state: dict) -> str:
    """How far a recovery had come when a write of it left ``state``."""

    if state["status"] is SessionStatus.INTERRUPTED:
        return "stopped"
    if _count(state, EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED):
        return "copied"
    # The lost worker had bound the environment once.
    return "copying" if _count(state, EventType.ENVIRONMENT_BINDING_STARTED) > 1 else "claimed"


@pytest.mark.parametrize("died", ["claimed", "copying", "copied", "stopped"])
@pytest.mark.parametrize("left", ["completed", "interrupted"])
def test_a_recovery_that_dies_after_any_write_leaves_the_rest_to_the_next(
    left, died, tmp_path
) -> None:
    async def scenario() -> None:
        world, session_id = await _lost(tmp_path, left=left, kind="static", sync_back="always")
        source = tmp_path / "source" / "work.txt"
        seal_path = tmp_path / "target" / ".cayu-bind-seal"
        saved_seal = seal_path.read_bytes() if seal_path.is_file() else None
        with _another_process():
            app, hook = world.app(_place(tmp_path, "always"))
            copies = await _copies_after_each_write(world, app, hook, session_id, None)
            await app.aclose()
        phases = [_recovery_phase(state) for *_, state in copies]
        assert list(dict.fromkeys(phases)) == ["claimed", "copying", "copied", "stopped"]
        for index, (name, copy, state) in enumerate(copies):
            if phases[index] != died:
                await copy.close()
                continue
            at = f"{index} {name}"
            copied = died in ("copied", "stopped")
            assert _MARKER in state["checkpoint"] or copied, at
            # The stop is not visible while the copy-back is owed, so no turn can begin.
            assert died != "stopped" or _MARKER not in state["checkpoint"], at
            _work_in(tmp_path)()
            source.unlink(missing_ok=True)
            if copied:
                source.write_text("a person's later edit")
            elif saved_seal is not None:
                seal_path.write_bytes(saved_seal)
            with _another_process():
                app, _ = copy.app(_place(tmp_path, "always"))
                await _finish(app, session_id, "recover")
                await _assert_recovered(copy, session_id, left)
                assert source.read_text() == (
                    "a person's later edit" if copied else "the turn's work"
                ), at
                await app.aclose()
            await copy.close()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 120))


@pytest.mark.parametrize("kind", ["static", "deferred"])
def test_an_earlier_turns_finished_copy_back_does_not_pass_for_the_owed_one(kind, tmp_path) -> None:
    async def scenario() -> None:
        world, session_id = await _lost(
            tmp_path, left="completed", kind=kind, sync_back="on_success", later_turn=True
        )
        with _another_process():
            app, _ = world.app(_environment(kind, tmp_path, "on_success"))
            assert _REPAIRED in (await _recover(app, session_id)).actions
            assert _copied_back(tmp_path)
            await app.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("left", ["completed", "interrupted"])
def test_a_recovery_that_cannot_copy_back_does_not_publish_the_stop(left, tmp_path) -> None:
    async def scenario() -> None:
        world, session_id = await _lost(tmp_path, left=left, kind="static", sync_back="always")
        for attempt in range(2):
            with _another_process(), _source_offline():
                app, hook = world.app(_place(tmp_path, "always"))
                if attempt:
                    with contextlib.suppress(RuntimeError, ValueError):
                        await _resume(app, session_id)
                else:
                    result = await _recover(app, session_id)
                    assert result.actions[-1] is IncompleteSessionRecoveryAction.FAILED
                refused = await _state(world, [], session_id)
                assert refused["status"] is SessionStatus.INTERRUPTING
                assert _MARKER in refused["checkpoint"]
                assert _count(refused, EventType.SESSION_INTERRUPTED) == len(hook.stopped) == 0
                await app.aclose(timeout_s=0.1)
            assert (tmp_path / "target" / "work.txt").read_text() == "the turn's work"
        with _another_process():
            app, hook = world.app(_place(tmp_path, "always"))
            assert _REPAIRED in (await _recover(app, session_id)).actions
            assert len(hook.stopped) == 1
            await app.aclose()
        await _assert_recovered(world, session_id, left)
        assert _copied_back(tmp_path)
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 90))


def test_a_step_limited_session_is_closed_only_after_its_copy_back(tmp_path) -> None:
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    target.mkdir()

    def build(store, workspace) -> CayuApp:
        app = CayuApp(session_store=store, enable_logging=False)
        call = ModelStreamEvent.tool_call(id="write", name="write_output", arguments={})
        done = ModelStreamEvent.completed({"finish_reason": "tool_calls"})
        app.register_provider(ScriptedModelProvider([[call, done]]), default=True)
        app.register_environment(
            Environment(
                EnvironmentSpec(name="sync"),
                workspace=workspace,
                binding=SyncBinding(target_workspace=LocalWorkspace(target, workspace_id="target")),
            ),
            default=True,
        )
        app.register_agent(AgentSpec(name="assistant", model="test"), tools=[_WriteOutput()])
        return app

    async def lose_worker() -> None:
        store = SQLiteSessionStore(tmp_path / "sessions.db")
        failing = FailOnceWriteWorkspace(source, workspace_id="source", fail_path="result.txt")
        app = build(store, failing)
        await _collect(
            app.run(
                RunRequest(
                    session_id="s",
                    agent_name="assistant",
                    max_steps=1,
                    messages=[Message.text("user", "write")],
                )
            )
        )
        # The worker is lost: nothing drains what it still owes.
        await store.close()

    async def close() -> None:
        store = SQLiteSessionStore(tmp_path / "sessions.db")
        app = build(store, LocalWorkspace(source, workspace_id="source"))
        for _ in range(2):
            with pytest.raises(SessionStatusConflict, match="recover it first"):
                await app.close_session("s", reason="Do not continue")
        assert (await store.load("s")).status is SessionStatus.INTERRUPTED
        assert (await store.load_checkpoint("s"))[_MARKER]["outcome"] == "interrupted"
        await _recover(app, "s")
        await app.close_session("s", reason="Do not continue")
        await _recover(app, "s")
        assert (await store.load("s")).status is SessionStatus.FAILED
        [failed] = [e for e in await store.load_events("s") if e.type is EventType.SESSION_FAILED]
        assert failed.payload["closed"] is True
        assert _MARKER not in await store.load_checkpoint("s")
        assert (source / "result.txt").read_bytes() == b"completed work"
        await app.aclose()
        await store.close()

    async def close_in_another_process() -> None:
        with _another_process():
            await close()

    asyncio.run(lose_worker())
    asyncio.run(asyncio.wait_for(close_in_another_process(), 60))


def test_a_second_process_leaves_a_live_copy_back_alone(tmp_path) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id = _new_id()
        app, _ = world.app(_place(tmp_path, "on_success"))
        with _Hold("copying").active() as hold:
            run = asyncio.create_task(_collect(app.run(_run(session_id))))
            await _until(hold.reached)
            with _another_process():
                other, _ = world.app(_place(tmp_path, "on_success"))
                stop = asyncio.create_task(_stop(other, session_id))
                await _until_interrupting(world, session_id)
                before = await _state(world, [], session_id)
                # Without a minimum inactivity, the caller says itself that the worker is gone.
                skipped = await other.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(session_id=session_id, inactive_for_seconds=0)
                )
                assert _REPAIRED not in skipped.actions
                assert await other.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
                assert await _state(world, [], session_id) == before
                assert hold.outcomes == ["completed"]
            hold.go.set()
            await asyncio.wait_for(asyncio.gather(stop, run), 30)
        await _assert_stopped(world, tmp_path, session_id)
        await other.aclose()
        await app.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


def test_a_stop_that_beats_a_recovery_of_the_completed_turn_is_finished_by_the_next(
    tmp_path,
) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id = _new_id()
        app, _ = world.app(_place(tmp_path, "on_success"))
        with _Hold("copying").active() as hold:
            run = asyncio.create_task(_collect(app.run(_run(session_id))))
            await _until(hold.reached)
            later = world.copy("later")
            seal_path = tmp_path / "target" / ".cayu-bind-seal"
            saved_seal = seal_path.read_bytes() if seal_path.is_file() else None
            run.cancel()
            hold.go.set()
            await asyncio.gather(run, return_exceptions=True)
            await app.aclose(timeout_s=0.1)
        await world.close()
        _kill_before_copy_back(tmp_path)
        if saved_seal is not None:
            seal_path.write_bytes(saved_seal)
        _work_in(tmp_path)()
        store = type(later.sessions)
        settle = store.transition_status_and_checkpoint
        stops = []
        with _another_process(), pytest.MonkeyPatch.context() as patch:
            patch.setattr("cayu.runtime._session_control.ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 5)
            app, _ = later.app(_place(tmp_path, "on_success"))
            other, _ = later.app(_place(tmp_path, "on_success"))

            async def stop_first(self, *args, **kwargs):
                if kwargs.get("to_status") is SessionStatus.FAILED and not stops:
                    stops.append(
                        asyncio.get_running_loop().create_task(
                            _stop(other, session_id), context=contextvars.Context()
                        )
                    )
                    await _until_interrupting(later, session_id)
                return await settle(self, *args, **kwargs)

            patch.setattr(store, "transition_status_and_checkpoint", stop_first)
            with pytest.raises(SessionStatusConflict):
                await _recover(app, session_id)
            await asyncio.gather(*stops, return_exceptions=True)
            assert (await later.sessions.load(session_id)).status is SessionStatus.INTERRUPTING
            assert _REPAIRED in (await _recover(app, session_id)).actions
            await other.aclose()
            await app.aclose()
        await _assert_stopped(later, tmp_path, session_id)
        await later.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


def test_two_recoveries_of_a_stopped_copy_back_copy_once(tmp_path) -> None:
    async def scenario() -> None:
        world, session_id = await _lost(
            tmp_path, left="completed", kind="static", sync_back="on_success"
        )
        with _another_process():
            apps = [world.app(_place(tmp_path, "on_success"))[0] for _ in range(2)]
            results = await asyncio.gather(
                *(_recover(app, session_id) for app in apps), return_exceptions=True
            )
            assert [
                _REPAIRED in result.actions
                for result in results
                if not isinstance(result, (RuntimeError, SessionRunFenced))
            ].count(True) == 1, results
            for app in apps:
                await app.aclose()
        ending = await _state(world, [], session_id)
        assert _count(ending, EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED) == 1
        await _assert_recovered(world, session_id, "completed")
        assert _copied_back(tmp_path)
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


_FAILURE_EVENTS = (EventType.TASK_FAILED, EventType.TURN_COMPLETED, EventType.SESSION_FAILED)


async def _failing(world: _World, root: Path, session_id: str, at: str):
    """A run whose copy-back failed, held just before the failure writes ``at``."""

    world.during_turn = _work_in(root)
    await world.tasks.create_task(TaskCreate(task_id=f"job-{session_id}", type="job"))
    app, _ = world.app(_place(root, "on_success"))
    reached, go = asyncio.Event(), asyncio.Event()
    write = (
        SessionFinalization.fail_task if at == "task" else RuntimeEventWriter.persist_exact_replay
    )

    async def held(self, *args, **kwargs):
        if at == "task" or args[0].type.value == at:
            reached.set()
            await go.wait()
        return await write(self, *args, **kwargs)

    @contextlib.contextmanager
    def holding():
        with _source_offline(), pytest.MonkeyPatch.context() as patch:
            if at == "task":
                patch.setattr(SessionFinalization, "fail_task", held)
            else:
                patch.setattr(RuntimeEventWriter, "persist_exact_replay", held)
            yield

    return app, holding, reached, go


@pytest.mark.parametrize("at", ["task", *(kind.value for kind in _FAILURE_EVENTS)])
def test_a_cancelled_caller_does_not_cut_short_a_failure_that_won(at, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        session_id = _new_id()
        app, holding, reached, go = await _failing(world, tmp_path, session_id, at)
        with holding():
            run = asyncio.create_task(
                _collect(app.run(_run(session_id, task_id=f"job-{session_id}")))
            )
            await _until(reached)
            # The failure was stored first, so it refuses a stop.
            with pytest.raises(ValueError, match="cannot be interrupted"):
                await _stop(app, session_id)
            run.cancel()
            await asyncio.sleep(0)
            go.set()
            [ended] = await asyncio.gather(run, return_exceptions=True)
            assert isinstance(ended, asyncio.CancelledError)
            ending = await _state(world, [], session_id)
            later = world.copy("later")
            await app.aclose(timeout_s=0.1)
        await world.close()
        assert (ending["status"], ending["task"][0]) == (SessionStatus.FAILED, TaskStatus.FAILED)
        assert [_count(ending, kind) for kind in _FAILURE_EVENTS] == [1, 1, 1]
        assert _MARKER in ending["checkpoint"]
        await _assert_failure_recovers(later, tmp_path, session_id)

    asyncio.run(asyncio.wait_for(scenario(), 60))


class _FaultySink(EventSink):
    """Blocks on the first ``task.failed``, or raises, until it is mended."""

    def __init__(self, fault: str) -> None:
        self.fault = fault
        self.reached = asyncio.Event()
        self.delivered: list[str] = []

    async def emit(self, event) -> None:
        if event.type is EventType.TASK_FAILED and self.fault != "mended":
            self.reached.set()
            if self.fault == "raises":
                raise OSError("the sink is away")
            await asyncio.Event().wait()
        self.delivered.append(event.type.value)


@pytest.mark.parametrize("fault", ["blocks", "raises"])
def test_a_faulty_sink_does_not_hold_a_failure_that_won(fault, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id = _new_id()
        await world.tasks.create_task(TaskCreate(task_id=f"job-{session_id}", type="job"))
        app, _ = world.app(_place(tmp_path, "on_success"))
        sink = _FaultySink(fault)
        app._event_writer._event_sinks = (sink,)
        lifecycle = app._environment_lifecycle
        with _source_offline():
            run = asyncio.create_task(
                _collect(app.run(_run(session_id, task_id=f"job-{session_id}")))
            )
            await _until(sink.reached)
            run.cancel()
            # The run ends although the sink still blocks.
            await asyncio.wait({run}, timeout=10)
            assert run.done()
            if fault == "blocks":
                assert run.cancelled()
            ending = await _state(world, [], session_id)
        assert (ending["status"], ending["task"][0]) == (SessionStatus.FAILED, TaskStatus.FAILED)
        assert [_count(ending, kind) for kind in _FAILURE_EVENTS] == [1, 1, 1]
        told = [event.value for event in _FAILURE_EVENTS]
        sink.fault = "mended"
        ending_delivered = list(sink.delivered)
        later = world.copy("later")
        # The copy-back is all that still holds the fence.
        async with asyncio.timeout(30):
            while (
                session_id in lifecycle._active_environment_setups
                or lifecycle._deferred_run_fence_release_tasks
            ):
                await lifecycle._settle_retained_environment_cleanups()
                await asyncio.sleep(0.01)
        assert _copied_back(tmp_path)
        session = await world.sessions.load(session_id)
        profile = active_invocation_execution_profile_from_checkpoint(
            await world.sessions.load_checkpoint(session_id)
        )
        assert active_invocation_execution_profile_is_released(
            profile, session_id=session_id, run_epoch=session.run_epoch
        )
        await app.aclose()
        await world.close()
        # Once the lease of the delivery that was cut has run out, nothing is missing.
        with _another_process():
            fresh, _ = later.app(_place(tmp_path, "on_success"))
            fresh._event_writer._event_sinks = (sink,)
            sink.delivered = ending_delivered
            await fresh._event_writer.recover_persisted_side_effects()
            assert [sink.delivered.count(kind) for kind in told] == [1, 1, 1]
            await fresh.aclose(timeout_s=0.1)
        await later.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


async def _assert_failure_recovers(world: _World, root: Path, session_id: str) -> None:
    """Recovery copies the work back and tells of the failure exactly once."""

    with _another_process():
        app, _ = world.app(_place(root, "on_success"))
        for _ in range(2):
            await _recover(app, session_id)
            ending = await _state(world, [], session_id)
            assert _copied_back(root)
            assert ending["status"] is SessionStatus.FAILED
            assert ending["task"][0] is TaskStatus.FAILED
            assert _MARKER not in ending["checkpoint"]
            assert _count(ending, EventType.TASK_FAILED) == 1
            assert _count(ending, EventType.SESSION_FAILED) == 1
        await app.aclose()
    await world.close()


@pytest.mark.parametrize("at", ["task", *(kind.value for kind in _FAILURE_EVENTS)])
def test_a_failure_whose_worker_was_lost_is_told_by_recovery(at, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        session_id = _new_id()
        app, holding, reached, go = await _failing(world, tmp_path, session_id, at)
        with holding():
            run = asyncio.create_task(
                _collect(app.run(_run(session_id, task_id=f"job-{session_id}")))
            )
            await _until(reached)
            later = world.copy("later")
            go.set()
            await run
            await app.aclose(timeout_s=0.1)
        await world.close()
        await _assert_failure_recovers(later, tmp_path, session_id)

    asyncio.run(asyncio.wait_for(scenario(), 60))


async def _retry_until_given_up(app, session_id: str) -> None:
    lifecycle = app._environment_lifecycle
    async with asyncio.timeout(30):
        while session_id in lifecycle._active_environment_setups:
            await lifecycle._settle_retained_environment_cleanups()
            await asyncio.sleep(0.01)


@pytest.mark.parametrize("task", [None, "fails", "fails_later", "cancelled"])
def test_a_failure_does_not_bring_back_the_marker_that_a_retry_cleared(task, tmp_path) -> None:
    fail_task, attempts = SessionFinalization.fail_task, []

    async def fail_once(self, **kwargs):
        attempts.append(kwargs)
        if task == "fails_later" and len(attempts) == 1:
            raise OSError("the task store is away")
        failed = await fail_task(self, **kwargs)
        # A cancellation that the task's worker had requested wins over its failure.
        return (
            failed.model_copy(update={"status": TaskStatus.CANCELLED})
            if task == "cancelled"
            else failed
        )

    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id = _new_id()
        claim = {"task_id": f"job-{session_id}"} if task else {}
        if task:
            await world.tasks.create_task(TaskCreate(task_id=claim["task_id"], type="job"))
        app, _ = world.app(_place(tmp_path, "on_success"))
        with _Hold("copied").active() as hold, pytest.MonkeyPatch.context() as patch:
            patch.setattr(SessionFinalization, "fail_task", fail_once)
            hold.fails = True
            run = asyncio.create_task(_collect(app.run(_run(session_id, **claim))))
            await _until(hold.reached)
            hold.fails = False
            if task != "cancelled":
                await _retry_until_given_up(app, session_id)
            hold.go.set()
            await asyncio.wait_for(run, 30)
            await _retry_until_given_up(app, session_id)
        ending = await _state(world, [], session_id)
        # The run reports the failure that it saw, but owes nothing any more.
        assert ending["status"] is SessionStatus.FAILED
        [failed] = [payload for kind, payload in ending["events"] if kind == "session.failed"]
        if task != "fails_later":
            assert failed["failure_phase"] == "workspace_finalize"
        assert _MARKER not in ending["checkpoint"]
        assert _copied_back(tmp_path)
        if task:
            assert ending["task"][0] is TaskStatus.FAILED
        else:
            assert await _resume(app, session_id) is EventType.SESSION_COMPLETED
        await app.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("retried", ["after", "before", "never"])
@pytest.mark.parametrize("fault", ["task", "task.failed"])
def test_a_task_whose_failure_was_not_stored_is_failed_by_recovery(
    fault, retried, tmp_path, monkeypatch
) -> None:
    """The copy-back that failed is done, or its environment ended, and the task is owed."""

    persist, ended = RuntimeEventWriter.persist_exact_replay, asyncio.Event()

    async def away(*args, **kwargs):
        raise OSError("the task store is away")

    async def lose(self, event, *args, **kwargs):
        if event.type.value == fault:
            raise OSError("the event could not be stored")
        return await persist(self, event, *args, **kwargs)

    async def gone() -> str:
        await ended.wait()
        return "the environment was deleted"

    kind = "deferred" if retried == "never" else "static"

    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id = _new_id()
        await world.tasks.create_task(TaskCreate(task_id=f"job-{session_id}", type="job"))
        # Only an environment that a factory made can end.
        app, _ = world.app(_environment(kind, tmp_path, "on_success"))
        with _Hold("copied").active() as hold, pytest.MonkeyPatch.context() as patch:
            hold.fails = True
            if fault == "task":
                patch.setattr(SessionFinalization, "fail_task", away)
            else:
                patch.setattr(RuntimeEventWriter, "persist_exact_replay", lose)
            if retried == "never":
                patch.setattr(SyncBinding, "_retained_release_end", lambda self, bound: gone())
            run = asyncio.create_task(
                _collect(app.run(_run(session_id, task_id=f"job-{session_id}")))
            )
            await _until(hold.reached)
            if retried == "before":
                hold.fails = False
                await _retry_until_given_up(app, session_id)
            hold.go.set()
            await asyncio.gather(run, return_exceptions=True)
            if retried == "never":
                ended.set()
                async with asyncio.timeout(30):
                    while session_id in app._environment_lifecycle._active_environment_setups:
                        await asyncio.sleep(0.01)
            hold.fails = False
            await _retry_until_given_up(app, session_id)
        assert _copied_back(tmp_path) is (retried != "never")
        left = await _state(world, [], session_id)
        assert left["status"] is SessionStatus.FAILED
        assert _count(left, EventType.TASK_FAILED) == 0
        # Only this still says that the task has to fail.
        assert (await world.sessions.load_checkpoint(session_id))[_MARKER][
            "task_id"
        ] == f"job-{session_id}"
        later = world.copy("later")
        await app.aclose(timeout_s=0.1)
        await world.close()
        newer = tmp_path / "source" / "work.txt"
        newer.write_text("a person's later edit")
        with _another_process():
            app, _ = later.app(_environment(kind, tmp_path, "on_success"))
            for _ in range(2):
                await _recover(app, session_id)
                ending = await _state(later, [], session_id)
                assert (ending["status"], ending["task"][0]) == (
                    SessionStatus.FAILED,
                    TaskStatus.FAILED,
                )
                assert _MARKER not in ending["checkpoint"]
                assert _count(ending, EventType.TASK_FAILED) == 1
                assert _count(ending, EventType.SESSION_FAILED) == 1
                assert newer.read_text() == "a person's later edit"
            [told] = [payload for kind, payload in ending["events"] if kind == "task.failed"]
            if fault == "task":
                assert told["workspace_output_committed"] is (retried != "never")
            await app.aclose()
        await later.close()

    asyncio.run(asyncio.wait_for(scenario(), 120))


@pytest.mark.parametrize("fails", [None, "record", "clear"])
def test_a_stop_does_not_report_a_failure_that_a_retry_has_repaired(fails, tmp_path) -> None:
    """The retry copied the work back and is storing that when the stop is published."""

    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id = _new_id()
        app, _ = world.app(_place(tmp_path, "on_success"))
        other, _ = world.app(_place(tmp_path, "on_success"))
        lifecycle = app._environment_lifecycle
        name = "clear_completion_finalization" if fails == "clear" else "_emit_release_transition"
        write = getattr(EnvironmentLifecycle, name)
        reached, go = asyncio.Event(), asyncio.Event()

        async def held(self, **kwargs):
            if hold.outcomes == ["completed"] * 2 and not reached.is_set():
                reached.set()
                await go.wait()
                if fails is not None:
                    raise OSError("the store is away")
            return await write(self, **kwargs)

        with _Hold("copied").active() as hold, pytest.MonkeyPatch.context() as patch:
            patch.setattr(EnvironmentLifecycle, name, held)
            hold.fails = True
            run = asyncio.create_task(_collect(app.run(_run(session_id))))
            await _until(hold.reached)
            hold.fails = False
            async with asyncio.timeout(30):
                while not reached.is_set():
                    await lifecycle._settle_retained_environment_cleanups()
                    await asyncio.sleep(0.01)
            stop = asyncio.create_task(_stop(other, session_id))
            await _until_interrupting(world, session_id)
            hold.go.set()
            [stopped] = await asyncio.wait_for(stop, 30)
            await asyncio.wait_for(run, 30)
            assert "binding_finalize_error" not in stopped.payload
            go.set()
            await _retry_until_given_up(app, session_id)
        assert hold.outcomes == ["completed"] * 2
        await _assert_stopped(world, tmp_path, session_id)
        while app._environment_lifecycle._deferred_run_fence_release_tasks:
            await asyncio.sleep(0.01)
        assert await _resume(app, session_id) is EventType.SESSION_COMPLETED
        for closing in (other, app):
            await closing.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("first", ["succeeds", "fails"])
def test_a_finished_copy_back_is_not_repeated_once_its_owner_was_swept(first, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id = _new_id()
        app, _ = world.app(_place(tmp_path, "on_success"))
        other, _ = world.app(_place(tmp_path, "on_success"))
        with _Hold("copied").active() as hold:
            hold.fails = first == "fails"
            run = asyncio.create_task(_collect(app.run(_run(session_id))))
            await _until(hold.reached)
            stop = asyncio.create_task(_stop(other, session_id))
            await _until_interrupting(world, session_id)
            # What other sessions of this process do before they bind an environment. The
            # first one defers the retry of a failed copy-back, and the next one makes it.
            hold.fails = False
            async with asyncio.timeout(30):
                while session_id in app._environment_lifecycle._active_environment_setups:
                    await app._environment_lifecycle._settle_retained_environment_cleanups()
            hold.go.set()
            [stopped] = await asyncio.wait_for(stop, 30)
            await asyncio.wait_for(run, 30)
        assert hold.outcomes == ["completed"] * (1 if first == "succeeds" else 2)
        assert "binding_finalize_error" not in stopped.payload
        await _assert_stopped(world, tmp_path, session_id)
        for closing in (other, app):
            await closing.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


def test_a_cut_copy_back_waits_for_no_other_sessions_cleanup(tmp_path) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id = _new_id()
        app, _ = world.app(_place(tmp_path, "on_success"))
        lifecycle = app._environment_lifecycle
        stuck = [
            SimpleNamespace(
                cleanup_ready_for_retry=False,
                cleanup_settlement_task=asyncio.create_task(asyncio.Event().wait()),
            )
            for _ in range(_MAX_LAZY_ENVIRONMENT_CLEANUP_SETTLEMENTS)
        ]
        with _Hold("copying").active() as hold:
            run = asyncio.create_task(_collect(app.run(_run(session_id))))
            await _until(hold.reached)
            owners = lifecycle._active_environment_setups
            owners.update({f"stuck-{index}": owner for index, owner in enumerate(stuck)})
            await asyncio.wait_for(_stop(app, session_id), 30)
            await asyncio.wait_for(run, 30)
            async with asyncio.timeout(10):
                while session_id in owners or lifecycle._deferred_run_fence_release_tasks:
                    await asyncio.sleep(0.01)
        assert not any(owner.cleanup_settlement_task.done() for owner in stuck)
        await _assert_stopped(world, tmp_path, session_id)
        for index, owner in enumerate(stuck):
            del owners[f"stuck-{index}"]
            owner.cleanup_settlement_task.cancel()
        assert await _resume(app, session_id) is EventType.SESSION_COMPLETED
        await app.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("cut", ["copying", "disposing"])
def test_a_container_disposed_of_after_a_cut_copy_back_is_not_reconnected(
    cut, tmp_path, monkeypatch
) -> None:
    """Its worker finishes the copy-back, or dies between the disposal and its events."""

    async def scenario() -> None:
        factories: list = []
        app, store, provider, containers = _docker_app(
            tmp_path,
            monkeypatch,
            InMemoryTaskStore(),
            wrap=lambda factory: factories.append(factory) or factory,
        )
        provider.requests = 1  # Every call answers.
        disposed = asyncio.Event()
        close = _LocalContainer.close

        async def closes_last(self) -> None:
            await close(self)
            if cut == "disposing" and not disposed.is_set():
                disposed.set()
                await asyncio.Event().wait()

        monkeypatch.setattr(_LocalContainer, "close", closes_last)

        async def run() -> None:
            async for event in app.run(
                RunRequest(
                    session_id="s", agent_name="builder", messages=[Message.text("user", "finish")]
                )
            ):
                if event.type is EventType.MODEL_STARTED:
                    (containers[0].root / "work.txt").write_text("the turn's work")

        with _Hold("copying").active() as hold:
            worker = asyncio.create_task(run())
            await _until(hold.reached)
            if cut == "copying":
                await _collect(app.interrupt_session(InterruptSessionRequest(session_id="s")))
                await asyncio.wait_for(worker, 30)
                async with asyncio.timeout(30):
                    while _MARKER in await store.load_checkpoint("s"):
                        await asyncio.sleep(0.01)
                assert await app.drain_environment_cleanups(timeout_s=10)
            else:
                hold.go.set()
                await _until(disposed)
        if cut == "disposing":
            with monkeypatch.context() as patch:
                patch.setattr(
                    "cayu.runtime._session_control.ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 5
                )
                other = CayuApp(session_store=store, enable_logging=False)
                other.register_provider(provider, default=True)
                other.register_agent(AgentSpec(name="builder", model="test-model"))
                other.register_environment_factory(
                    EnvironmentSpec(
                        name="coding",
                        execution_profile_identity=_docker_identity("tests:lost-call"),
                    ),
                    factories[0],
                    default=True,
                )
                with pytest.raises(TimeoutError):
                    await _collect(other.interrupt_session(InterruptSessionRequest(session_id="s")))
            assert (await store.load_checkpoint("s"))[_MARKER]["disposal_state"]
            app = other
        assert containers[0].container_removed
        with _another_process() if cut == "disposing" else contextlib.nullcontext():
            for _ in range(2):
                assert (await _recover(app, "s")).status is SessionStatus.INTERRUPTED
            assert _MARKER not in await store.load_checkpoint("s")
            assert (tmp_path / "source" / "work.txt").read_text() == "the turn's work"
            events = await store.load_events("s")
            finished = [
                event
                for event in events
                if event.type is EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED
            ]
            released = [
                event
                for event in events
                if event.type is EventType.ENVIRONMENT_LIFECYCLE_TRANSITION
                and event.payload.get("phase") == "release"
                and event.payload.get("outcome") == "released"
            ]
            # A stop that its own process published at once waits for no completion event.
            assert (len(finished), len(released)) == (int(cut == "disposing"), 1)
            assert await _resume(app, "s") is EventType.SESSION_COMPLETED
        assert len(containers) == 2
        worker.cancel()
        await asyncio.gather(worker, return_exceptions=True)
        await app.aclose(timeout_s=0.1)
        await store.close()

    asyncio.run(asyncio.wait_for(scenario(), 90))


@pytest.mark.parametrize("lost", [False, True], ids=["live", "lost"])
def test_a_stop_after_the_container_was_disposed_of_leaves_a_session_that_goes_on(
    lost, tmp_path, monkeypatch
) -> None:
    async def scenario() -> None:
        app, store, provider, containers = _docker_app(tmp_path, monkeypatch, InMemoryTaskStore())
        provider.requests = 1  # Every call answers.
        settled = asyncio.Event()
        runtime = app._runtime_session_store
        read = runtime.load_invocation_settlement_transition

        async def slow_read(*args, **kwargs):
            if containers and containers[0].container_removed and not settled.is_set():
                settled.set()
                await asyncio.Event().wait()
            return await read(*args, **kwargs)

        monkeypatch.setattr(runtime, "load_invocation_settlement_transition", slow_read)

        async def run() -> None:
            async for event in app.run(
                RunRequest(
                    session_id="s",
                    agent_name="builder",
                    messages=[Message.text("user", "finish")],
                )
            ):
                if event.type is EventType.MODEL_STARTED:
                    (containers[0].root / "work.txt").write_text("the turn's work")

        async def die(*args, **kwargs):
            raise RuntimeError("the publisher was lost")

        worker = asyncio.create_task(run())
        await _until(settled)
        if lost:
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(
                    "cayu.runtime._session_control.ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 5
                )
                patch.setattr(SessionFinalization, "handle_session_interrupted", die)
                with pytest.raises((RuntimeError, TimeoutError)):
                    await _collect(app.interrupt_session(InterruptSessionRequest(session_id="s")))
                await asyncio.gather(worker, return_exceptions=True)
            assert (await store.load("s")).status is SessionStatus.INTERRUPTING
            assert (await store.load_checkpoint("s"))[_MARKER]["disposal_state"]
        else:
            await _collect(app.interrupt_session(InterruptSessionRequest(session_id="s")))
            await asyncio.wait_for(worker, 30)
            assert await app.drain_environment_cleanups(timeout_s=10)
        for _ in range(2):
            result = await _recover(app, "s")
            assert result.status is SessionStatus.INTERRUPTED
        assert _MARKER not in await store.load_checkpoint("s")
        assert (tmp_path / "source" / "work.txt").read_text() == "the turn's work"
        assert await _resume(app, "s") is EventType.SESSION_COMPLETED
        # The next turn got a container of its own, not the one that is gone.
        assert len(containers) == 2
        await app.aclose()
        await store.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))

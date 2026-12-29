"""Recovery publishes a stop decided just after its turn closed.

The turn completed and queued messages waited to be delivered when the stop won. The
worker recorded the stop and died before publishing it, or between the two writes that
publish it. Recovery finishes it exactly as the worker would have, and keeps the messages.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import inspect
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from tests.core.test_recorded_stop_recovery import (
    _collect,
    _Factory,
    _Hook,
    _identity,
    _Named,
    _new_id,
    _plain,
    _plan,
    _recover,
    _resume,
)
from tests.core.test_sleep_until import _StableScriptedProvider

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, SessionStatus
from cayu.environments import Environment, EnvironmentSpec, bindings
from cayu.environments.bindings import BoundWorkspace, SyncBinding, WorkspaceBinding
from cayu.environments.factory import EnvironmentFactoryResult
from cayu.providers import ModelStreamEvent
from cayu.runners import LocalRunner
from cayu.runtime import (
    _incomplete_session_recovery,
    _session_finalization,
    _stopped_turn_copy_back,
)
from cayu.runtime._environment_lifecycle import EnvironmentLifecycle
from cayu.runtime._event_writer import RuntimeEventWriter
from cayu.runtime._incomplete_session_recovery import _closed_interaction_of_stop
from cayu.runtime._session_finalization import SessionFinalization
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
from cayu.sessions._invocation_terminal_decision import (
    SETTLED_INVOCATION_TERMINAL_DECISION_CHECKPOINT_KEY,
    invocation_terminal_decision_from_checkpoint,
    settled_invocation_terminal_decision_from_checkpoint,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.messaging import EnqueueSessionMessageRequest, SessionMessageDeliveryMode
from cayu.sessions.records import SessionStatusConflict
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    RecoveryExecutionRequest,
    RecoveryItemExecutionStatus,
    RecoveryPlanAction,
    RecoveryRegistrationStatus,
    SessionExecutionInProgress,
    _incomplete_recovery_claim_from_checkpoint,
)
from cayu.sessions.requests import InterruptSessionRequest, ResumeRequest
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import InMemoryTaskStore, TaskCreate
from cayu.workspaces import LocalWorkspace

_PUBLISH = "publish_closed_interaction_terminal_decision"
_WAIT = "cayu.runtime._session_control.ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS"
_ON_IDLE = ((SessionMessageDeliveryMode.ON_IDLE, "first"),)
_FINALIZED = (IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT,)
_ENDING = [
    "interaction.completed",
    "turn.completed",
    "session.interrupted",
    "hook.started",
    "hook.completed",
]


class _UnmountFails(WorkspaceBinding):
    """An environment whose cleanup fails, which its stop's event then records."""

    @classmethod
    def environment(cls, root: Path) -> Environment:
        spec = EnvironmentSpec(name="place", execution_profile_identity=_identity("place"))
        return Environment(spec, workspace=LocalWorkspace(root), binding=cls())

    async def bind(self, workspace, runner, **kwargs):
        return BoundWorkspace(workspace=workspace, source_workspace=workspace, runner=runner)

    async def finalize(self, bound, **kwargs):
        raise RuntimeError("unmount failed")


def _syncing(root: Path, runner=None) -> Environment:
    """An environment that copies ``source`` to ``target`` and the turn's work back."""

    for name in ("source", "target"):
        (root / name).mkdir(exist_ok=True)
    return Environment(
        EnvironmentSpec(name="place", execution_profile_identity=_identity("place")),
        workspace=LocalWorkspace(root / "source", workspace_id="source"),
        runner=runner,
        binding=SyncBinding(
            target_workspace=LocalWorkspace(root / "target", workspace_id="target"),
            max_file_bytes=1024,
            source_conflict_policy="require_revision",
        ),
    )


class _SyncingFactory(_Factory):
    """Makes the same environment, deferred; records what was copied back at its removal."""

    def __init__(self, root: Path) -> None:
        super().__init__(resource="deferred", root=root)
        self.copied_back: list[bool] = []

    async def create(self, request) -> EnvironmentFactoryResult:
        return EnvironmentFactoryResult(
            environment=_syncing(self.root, LocalRunner(self.root)),
            reconnect_metadata={"resource": "one"},
        )

    reconnect = create

    async def release_deferred_materialization(self, request) -> bool:
        self.copied_back.append((self.root / "source" / "work.txt").exists())
        return await super().release_deferred_materialization(request)


class _World:
    """The durable stores that outlive a worker; ``hours`` ahead, its leases expired."""

    def __init__(self, backend: str, root: Path, request=None, *, hours: int = 0) -> None:
        self.backend, self.root, self.hours = backend, root, hours
        self.during_turn = lambda: None
        self.context_policy = None

        def clock() -> datetime:
            return datetime.now(UTC) + timedelta(hours=self.hours)

        if backend == "memory":
            self.sessions = InMemorySessionStore(ownership_clock=clock)
            self.tasks = InMemoryTaskStore(ownership_clock=clock)
        elif backend == "sqlite":
            root.mkdir(exist_ok=True)
            self.sessions = SQLiteSessionStore(root / "sessions.db", ownership_clock=clock)
            self.tasks = SQLiteTaskStore(root / "tasks.db", ownership_clock=clock)
        else:
            from cayu.storage import PostgresSessionStore
            from cayu.storage.migrations import SchemaMode
            from cayu.storage.tasks_postgres import PostgresTaskStore

            dsn = request.getfixturevalue("postgres_dsn")
            self.sessions = PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)
            self.tasks = PostgresTaskStore(dsn, schema_mode=SchemaMode.CREATE)

    def app(self, factory=None, *, dropped: bool = False):
        hook = _Hook()
        app = CayuApp(
            session_store=self.sessions,
            task_store=self.tasks,
            runtime_hooks=[hook],
            enable_logging=False,
        )

        def respond(_request):
            self.during_turn()
            return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]

        app.register_provider(_StableScriptedProvider(response_factory=respond), default=True)
        app.register_agent(
            AgentSpec(name="worker", model="scripted-model"),
            tools=[_Named("keep"), *([] if dropped else [_Named("lookup")])],
            context_policy=self.context_policy,
        )
        if isinstance(factory, Environment):
            app.register_environment(factory)
        elif factory is not None:
            app.register_environment_factory(
                EnvironmentSpec(name="place", execution_profile_identity=_identity("place")),
                factory,
            )
        return app, hook

    def copy(self, name: str) -> _World:
        """What another process finds if this one dies now, its leases expired."""

        root = self.root.parent / name
        root.mkdir()
        for file in ("sessions.db", "tasks.db"):
            with (
                contextlib.closing(sqlite3.connect(self.root / file)) as source,
                contextlib.closing(sqlite3.connect(root / file)) as target,
            ):
                source.backup(target)
        copy = _World("sqlite", root, hours=self.hours + 1)
        copy.context_policy = self.context_policy
        return copy

    async def close(self) -> None:
        if self.backend != "memory":
            await self.sessions.close()
            await self.tasks.close()


async def _stop(app, session_id: str):
    return await _collect(
        app.interrupt_session(InterruptSessionRequest(session_id=session_id, reason="Stop the job"))
    )


@contextlib.contextmanager
def _status_write(before):
    """Run ``before`` ahead of each write that makes a published stop's status visible."""

    with pytest.MonkeyPatch.context() as patch:
        for store in (InMemorySessionStore, SQLiteSessionStore, *_postgres_store()):
            real = store.transition_status_and_checkpoint

            def wrapped(real):
                @functools.wraps(real)
                async def write(self, *args, **kwargs):
                    if kwargs.get("to_status") is SessionStatus.INTERRUPTED:
                        await before()
                    return await real(self, *args, **kwargs)

                return write

            patch.setattr(store, "transition_status_and_checkpoint", wrapped(real))
        yield


def _postgres_store():
    try:
        from cayu.storage import PostgresSessionStore
    except ImportError:
        return ()
    return (PostgresSessionStore,)


async def _stop_after_turn(
    world: _World,
    session_id: str,
    *,
    lost: str | None = "unpublished",
    queued=_ON_IDLE,
    task: str | None = None,
    factory=None,
    turn: int = 1,
    finished: int = 0,
    killed: bool = True,
):
    """Stop a session between its ``turn``'s close and the delivery of its queued messages.

    The worker dies with the stop decided: before it records its turn's end (``decided``),
    after that (``unpublished``), with its environment also ``cleaned``, or with the stop
    ``half`` published: its event is durable and the session's status is not. Otherwise it
    publishes the stop. The same worker first runs ``finished`` whole turns of the session.

    In these tests the process of a lost worker lives on and cleans up. If it was ``killed``,
    it records no copy-back of that cleanup, and ``_kill_before_copy_back`` undoes the copy.
    """

    app, hook = world.app(factory)
    for number in range(finished):
        said = [Message.text("user", "go")]
        first = RunRequest(
            session_id=session_id,
            agent_name="worker",
            environment_name="place" if factory else None,
            messages=said,
        )
        later = ResumeRequest(session_id=session_id, messages=said)
        events = await _collect(app.resume(later) if number else app.run(first))
        assert events[-1].type is EventType.SESSION_COMPLETED
        turn += 1
    store = type(world.sessions)
    deliver = store.deliver_queued_session_messages
    stops: list[asyncio.Task] = []
    claim = {}
    if task is not None:
        claim["task_id"] = f"job-{session_id}"
        await world.tasks.create_task(TaskCreate(task_id=claim["task_id"], type="job"))
    if task == "claimed":
        claimed = await world.tasks.claim_task("lost-worker")
        claim["task_worker_id"] = "lost-worker"
        claim["task_lease_expires_at"] = claimed.lease_expires_at

    @functools.wraps(deliver)
    async def stop_before_delivery(self, *args, **kwargs):
        kinds = [event.type for event in await self.load_events(session_id)]
        if kinds.count(EventType.INTERACTION_COMPLETED) < turn:
            delivered = await deliver(self, *args, **kwargs)
            if kinds.count(EventType.SESSION_MESSAGE_QUEUED) < turn * len(queued):
                for index, (mode, content) in enumerate(queued):
                    await app.enqueue_session_message(
                        EnqueueSessionMessageRequest(
                            session_id=session_id,
                            idempotency_key=f"queued-{turn}-{index}",
                            content=content,
                            delivery_mode=mode,
                        )
                    )
            return delivered
        if not stops:
            # An operator's stop comes from outside the run and never holds its run fence.
            stops.append(
                asyncio.get_running_loop().create_task(
                    _stop(app, session_id), context=contextvars.Context()
                )
            )
            async with asyncio.timeout(30):
                while (await self.load(session_id)).status is not SessionStatus.INTERRUPTING:
                    await asyncio.sleep(0.01)
        return await deliver(self, *args, **kwargs)

    async def die(*args, **kwargs):
        raise RuntimeError("the publisher was lost")

    async def record_nothing(*args, **kwargs):
        pass

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(store, "deliver_queued_session_messages", stop_before_delivery)
        if lost == "decided":
            patch.setattr(SessionFinalization, "emit_turn_completed_once", die)
        if lost == "unpublished":
            patch.setattr(SessionFinalization, "prepare_terminal_event_for_atomic_transition", die)
        if lost == "cleaned":
            patch.setattr(SessionFinalization, _PUBLISH, die)
        if lost is not None:
            patch.setattr(_WAIT, 5)
        if lost is not None and killed:
            patch.setattr(_stopped_turn_copy_back, "record_aborted_setup_copy_back", record_nothing)
        with _status_write(die) if lost == "half" else contextlib.nullcontext():
            said = [Message.text("user", "go")]
            run = _collect(
                app.run(
                    RunRequest(
                        session_id=session_id,
                        agent_name="worker",
                        environment_name="place" if factory else None,
                        messages=said,
                        **claim,
                    )
                )
                if turn == 1
                else app.resume(ResumeRequest(session_id=session_id, messages=said))
            )
            [ran] = await asyncio.gather(run, return_exceptions=True)
            assert stops, ran
            [stopped] = await asyncio.gather(*stops, return_exceptions=True)
    return app, hook, (ran, stopped)


def _comparable(event) -> tuple[str, dict]:
    payload = _plain(event.payload)
    # A store numbers its queued messages across sessions.
    payload.pop("ordering_key", None)
    return event.type.value, payload


async def _state(world: _World, hooks, session_id: str) -> dict:
    session = await world.sessions.load(session_id)
    task = await world.tasks.load_task(f"job-{session_id}")
    return {
        "status": session.status,
        "events": [
            _comparable(event)
            for event in await world.sessions.load_events(session_id)
            # Only a sweep records that it fenced the lost run.
            if event.type is not EventType.SESSION_RUN_FENCED
        ],
        "hooks": _plain([stop for hook in hooks for stop in hook.stopped]),
        "checkpoint": sorted(await world.sessions.load_checkpoint(session_id)),
        "said": [
            part.text
            for message in await world.sessions.load_transcript(session_id)
            if message.role == "user"
            for part in message.content
        ],
        "task": None if task is None else (task.status, task.status_reason, task.worker_id),
    }


def _count(state: dict, kind: EventType) -> int:
    return [name for name, _ in state["events"]].count(kind.value)


async def _finish(app, session_id: str, entry: str):
    """Recover the session directly or through the scheduled sweep."""

    if entry == "recover":
        return (await _recover(app, session_id),)
    results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
    assert await app.drain_background_interruptions(timeout_s=10)
    return results


async def _worker_ending(world: _World, **options) -> dict:
    """The ending a worker that survives gives the same stop."""

    session_id = _new_id()
    app, hook, (ran, _) = await _stop_after_turn(world, session_id, lost=None, **options)
    assert not isinstance(ran, BaseException), ran
    assert await app.drain_background_interruptions(timeout_s=10)
    ending = await _state(world, [hook], session_id)
    names = [name for name, _ in ending["events"] if not name.startswith("environment.")]
    assert names[-len(_ENDING) :] == _ENDING
    assert ending["status"] is SessionStatus.INTERRUPTED
    assert (len(ending["hooks"]), ending["said"]) == (1, ["go"])
    await app.aclose()
    return ending


async def _lose_worker(world: _World, *, lost: str | None = "unpublished", **options):
    """A session whose stop followed its turn's close and was not (fully) published."""

    session_id = _new_id()
    app, hook, _ = await _stop_after_turn(world, session_id, lost=lost, **options)
    await app.aclose()
    session = await world.sessions.load(session_id)
    checkpoint = await world.sessions.load_checkpoint(session_id)
    assert (session.status, session.run_epoch) == (SessionStatus.INTERRUPTING, 1)
    read = (
        settled_invocation_terminal_decision_from_checkpoint
        if lost == "half"
        else invocation_terminal_decision_from_checkpoint
    )
    decision = read(checkpoint)
    assert decision is not None and decision.interaction_event_id is None
    assert hook.stopped == []
    return session_id, decision


async def _epoch(world: _World, session_id: str) -> int:
    return (await world.sessions.load(session_id)).run_epoch


async def _assert_messages_delivered_once(world: _World, app, session_id: str, said) -> None:
    """The next turn says what was queued, each message once, and leaves none behind."""

    assert (await _state(world, [], session_id))["said"] == ["go"]
    assert await _resume(app, session_id) is EventType.SESSION_COMPLETED
    after = await _state(world, [], session_id)
    assert after["said"] == ["go", "go", *said]
    assert _count(after, EventType.SESSION_MESSAGE_DELIVERED) == len(said)


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.store_semantics
def test_recovery_ends_the_stop_as_its_worker_would_have(backend, tmp_path, request) -> None:
    async def scenario() -> None:
        world = _World(backend, tmp_path / "world", request)
        expected = await _worker_ending(world)
        for lost, entry in (("unpublished", "orphans"), ("half", "recover")):
            session_id, decision = await _lose_worker(world, lost=lost)
            app, hook = world.app()
            [result] = await _finish(app, session_id, entry)
            assert (result.actions, result.status) == (_FINALIZED, SessionStatus.INTERRUPTED)
            ending = await _state(world, [hook], session_id)
            assert ending == expected
            published = [
                event.id
                for event in await world.sessions.load_events(session_id)
                if event.type is EventType.SESSION_INTERRUPTED
            ]
            assert published == [decision.terminal_event_id]
            epoch = await _epoch(world, session_id)
            assert epoch == 3  # the claim, then its release
            for _ in range(3):
                assert await app.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
            [again] = await _finish(app, session_id, "recover")
            assert again.actions == (IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,)
            assert await _state(world, [hook], session_id) == ending
            assert await _epoch(world, session_id) == epoch
            await _assert_messages_delivered_once(world, app, session_id, ["first"])
            await app.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("lost", ["unpublished", "half"])
def test_a_resume_before_any_sweep_finishes_the_stop_first(lost, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world, lost=lost)
        app, hook = world.app()
        await _assert_messages_delivered_once(world, app, session_id, ["first"])
        assert await _resume(app, session_id) is EventType.SESSION_COMPLETED
        after = await _state(world, [hook], session_id)
        assert _count(after, EventType.SESSION_INTERRUPTED) == len(after["hooks"]) == 1
        assert _count(after, EventType.SESSION_MESSAGE_DELIVERED) == 1
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


async def _until(event: asyncio.Event) -> None:
    await asyncio.wait_for(event.wait(), 30)


@contextlib.contextmanager
def _held(finalization, point: str):
    """Hold ``finalization`` once.

    Before it reads what to finish (``claimed``), before its ``event`` or ``status``
    write, or once it ``published``.
    """

    reached, go = asyncio.Event(), asyncio.Event()
    publishing = contextvars.ContextVar("publishing", default=False)
    real = getattr(SessionFinalization, _PUBLISH)
    handle = SessionFinalization.handle_session_interrupted

    async def hold() -> None:
        if not reached.is_set():
            reached.set()
            await go.wait()

    async def start(self, **kwargs):
        if self is finalization and point == "claimed":
            await hold()
        async for event in handle(self, **kwargs):
            yield event

    async def publish(self, **kwargs):
        if self is finalization:
            publishing.set(True)
            if point == "event":
                await hold()
        done = await real(self, **kwargs)
        if self is finalization and point == "published":
            await hold()
        return done

    async def before_status() -> None:
        if point == "status" and publishing.get():
            await hold()

    with pytest.MonkeyPatch.context() as patch, _status_write(before_status):
        patch.setattr(SessionFinalization, _PUBLISH, publish)
        patch.setattr(SessionFinalization, "handle_session_interrupted", start)
        patch.setattr(_WAIT, 5)
        yield reached, go


async def _assert_stopped_once(world: _World, hooks, session_id: str) -> None:
    ending = await _state(world, hooks, session_id)
    assert ending["status"] is SessionStatus.INTERRUPTED
    assert _count(ending, EventType.INTERACTION_COMPLETED) == 1
    assert _count(ending, EventType.INTERACTION_INTERRUPTED) == 0
    assert _count(ending, EventType.SESSION_INTERRUPTED) == 1
    assert [stop["reason"] for stop in ending["hooks"]] == ["Stop the job"]
    assert ending["said"] == ["go"]


@pytest.mark.parametrize("point", ["event", "status"])
@pytest.mark.parametrize("rival", ["recover", "orphans", "resume"])
def test_a_recovery_racing_another_caller_publishes_one_stop(rival, point, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world)
        app, hook = world.app()
        other, other_hook = world.app()
        with _held(app._session_finalization, point) as (reached, go):
            recovery = asyncio.create_task(_recover(app, session_id))
            await _until(reached)
            if rival == "recover":
                assert (await _recover(other, session_id)).actions == (
                    IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,
                )
            elif rival == "orphans":
                assert await other.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
            else:
                with pytest.raises(SessionExecutionInProgress):
                    await _resume(other, session_id)
            assert (await world.sessions.load(session_id)).status is SessionStatus.INTERRUPTING
            go.set()
            assert (await recovery).actions == _FINALIZED
        await _assert_stopped_once(world, [hook, other_hook], session_id)
        await app.aclose()
        await other.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("lost", ["unpublished", "half"])
@pytest.mark.parametrize("point", ["claimed", "event", "status", "published"])
def test_a_stop_retried_during_a_live_recovery_leaves_the_stop_to_it(point, lost, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        gone, factory, others = (_Factory(resource="deferred", root=tmp_path) for _ in range(3))
        session_id, _ = await _lose_worker(world, lost=lost, factory=gone)
        app, hook = world.app(factory)
        other, other_hook = world.app(others)
        with _held(app._session_finalization, point) as (reached, go):
            recovery = asyncio.create_task(_recover(app, session_id))
            await _until(reached)
            before = await world.sessions.load_checkpoint(session_id)
            [retried] = await asyncio.gather(_stop(other, session_id), return_exceptions=True)
            if point == "published":
                assert [event.type for event in retried] == [EventType.SESSION_INTERRUPTED]
            elif lost == "unpublished" and point != "status":
                # There is no stop to report yet, and a retry never publishes it first.
                assert isinstance(retried, TimeoutError), retried
            else:
                assert isinstance(retried, SessionRunFenced), retried
            if point != "published":
                assert await world.sessions.load_checkpoint(session_id) == before
            go.set()
            assert _FINALIZED[0] in (await recovery).actions
        await _assert_stopped_once(world, [hook, other_hook], session_id)
        assert (factory.removed, others.removed) == (["one"], [])
        await _assert_messages_delivered_once(world, other, session_id, ["first"])
        await app.aclose()
        await other.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@contextlib.contextmanager
def _before_the_retry_writes_status(act):
    """Run ``act`` once, just before a retried stop writes the session's status."""

    done = []

    async def once() -> None:
        if not done:
            done.append(True)
            await asyncio.create_task(act(), context=contextvars.Context())

    with _status_write(once):
        yield


@pytest.mark.parametrize("changed", ["interaction", "decision", "instance", "epoch"])
def test_a_retried_stop_is_refused_when_any_proof_of_it_changed(changed, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world, lost="half")
        app, _ = world.app()
        after = []

        async def change() -> None:
            store = world.sessions
            if changed == "interaction":
                events = await store.load_events(session_id)
                [opened] = [e for e in events if e.type is EventType.INTERACTION_STARTED]
                later = opened.model_copy(update={"id": "a-later-event"}, deep=True)
                await store.append_events(session_id, [later])
            elif changed == "decision":
                del store._checkpoints[session_id][
                    SETTLED_INVOCATION_TERMINAL_DECISION_CHECKPOINT_KEY
                ]
            else:
                other = {"instance_id": "another"} if changed == "instance" else {"run_epoch": 2}
                session = store._sessions[session_id]
                store._sessions[session_id] = session.model_copy(update=other)
            after.append(store._checkpoints[session_id])

        with _before_the_retry_writes_status(change), pytest.raises(SessionRunFenced):
            await _stop(app, session_id)
        assert world.sessions._sessions[session_id].status is SessionStatus.INTERRUPTING
        assert [world.sessions._checkpoints[session_id]] == after
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


def test_a_retried_stop_never_finishes_a_newer_stop(tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world, lost="half")
        app, _ = world.app()
        other, _ = world.app()
        left = []

        async def stop_the_next_turn() -> None:
            await _recover(other, session_id)
            await _stop_after_turn(world, session_id, lost="half", turn=2)
            left.append(await _state(world, [], session_id))

        with (
            _before_the_retry_writes_status(stop_the_next_turn),
            pytest.raises(SessionRunFenced),
        ):
            await _stop(app, session_id)
        assert _count(left[0], EventType.SESSION_INTERRUPTED) == 2
        assert left[0]["status"] is SessionStatus.INTERRUPTING
        assert await _state(world, [], session_id) == left[0]
        await app.aclose()
        await other.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("entry", ["recover", "orphans"])
def test_a_stale_recovery_reports_that_the_session_moved_on(entry, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world)
        app, hook = world.app()
        other, other_hook = world.app()
        real = _closed_interaction_of_stop
        moved = []

        async def move_on() -> None:
            assert await _resume(other, session_id) is EventType.SESSION_COMPLETED

        query = InMemorySessionStore.query_events
        observed = contextvars.ContextVar("observed", default=False)

        def observe(session, *args):
            closed = real(session, *args)
            if closed is not None and not moved:
                observed.set(True)
            return closed

        async def query_after_the_next_turn(self, *args, **kwargs):
            if observed.get() and not moved:
                moved.append(True)
                await asyncio.create_task(move_on(), context=contextvars.Context())
            return await query(self, *args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(_incomplete_session_recovery, "_closed_interaction_of_stop", observe)
            patch.setattr(InMemorySessionStore, "query_events", query_after_the_next_turn)
            [result] = await _finish(app, session_id, entry)
        assert moved
        assert result.actions == (IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,)
        after = await _state(world, [hook, other_hook], session_id)
        assert after["status"] is SessionStatus.COMPLETED
        assert _count(after, EventType.SESSION_INTERRUPTED) == len(after["hooks"]) == 1
        await app.aclose()
        await other.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("taken", ["claimed", "published"])
@pytest.mark.parametrize("point", ["event", "status"])
def test_a_recovery_race_lost_after_its_claim_expired_publishes_nothing(
    point, taken, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world)
        app, hook = world.app()
        other, other_hook = world.app()
        with _held(app._session_finalization, point) as (reached, go):
            overtaken = asyncio.create_task(_recover(app, session_id))
            await _until(reached)
            world.hours += 1
            with _held(other._session_finalization, "event") as (claimed, publish):
                successor = asyncio.create_task(_recover(other, session_id))
                await _until(claimed)
                if taken == "published":
                    publish.set()
                    assert (await successor).actions == _FINALIZED
                before = await _state(world, [], session_id)
                go.set()
                # It reports that it lost the session, not a stop it did not publish.
                [outcome] = await asyncio.gather(overtaken, return_exceptions=True)
                assert isinstance(outcome, SessionRunFenced), outcome
                assert await _state(world, [], session_id) == before
                publish.set()
                assert (await successor).actions == _FINALIZED
        await _assert_stopped_once(world, [hook, other_hook], session_id)
        await app.aclose()
        await other.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("old_store", [False, True])
@pytest.mark.parametrize("point", ["event", "status"])
def test_a_recovery_whose_claim_expired_publishes_nothing(
    point, old_store, request, tmp_path
) -> None:
    if old_store:
        request.getfixturevalue("version_one_store")

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world)
        app, hook = world.app()
        with _held(app._session_finalization, point) as (reached, go):
            stalled = asyncio.create_task(_recover(app, session_id))
            await _until(reached)
            world.hours += 1  # No other recovery has taken its claim.
            before = await _state(world, [], session_id)
            go.set()
            [outcome] = await asyncio.gather(stalled, return_exceptions=True)
        assert isinstance(outcome, SessionRunFenced), outcome
        after = await _state(world, [hook], session_id)
        assert (after["status"], after["events"]) == (before["status"], before["events"])
        assert after["hooks"] == []
        other, other_hook = world.app()
        assert (await _recover(other, session_id)).actions == _FINALIZED
        await _assert_stopped_once(world, [hook, other_hook], session_id)
        await app.aclose()
        await other.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("done", [False, True])
def test_a_recovery_whose_claim_expired_leaves_the_copy_back_alone(done, tmp_path) -> None:
    async def die(self, **kwargs):
        raise RuntimeError("the worker died before it cleared its marker")

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        with pytest.MonkeyPatch.context() as patch:
            if done:
                patch.setattr(EnvironmentLifecycle, "clear_completion_finalization", die)
            session_id, _ = await _lose_worker(
                world, lost=None if done else "unpublished", factory=_syncing(tmp_path)
            )
        world.during_turn = lambda: None
        if not done:
            _kill_before_copy_back(tmp_path)
            _work_in(tmp_path)()
        before = await _state(world, [], session_id)
        read = _stopped_turn_copy_back.copy_back_is_done

        async def expire(*args):
            world.hours += 1
            return await read(*args)

        with _another_process():
            app, hook = world.app(_syncing(tmp_path))
            with pytest.MonkeyPatch.context() as patch:
                for reader in (_incomplete_session_recovery, _session_finalization):
                    patch.setattr(reader, "copy_back_is_done", expire)
                with pytest.raises(SessionRunFenced):
                    await _recover(app, session_id)
            after = await _state(world, [hook], session_id)
            assert (after["status"], after["events"]) == (before["status"], before["events"])
            marker = "pending_completion_finalization"
            assert (marker in after["checkpoint"]) is (marker in before["checkpoint"]) is done
            await app.aclose()
        with _another_process():
            app, hook = world.app(_syncing(tmp_path))
            await _recover(app, session_id)
            assert _copied_back(tmp_path)
            assert (await _state(world, [hook], session_id))["status"] is SessionStatus.INTERRUPTED
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("taken", ["claimed", "published"])
@pytest.mark.parametrize("point", ["event", "status"])
def test_a_slow_live_worker_racing_a_recovery_cannot_publish_after_it_claimed(
    point, taken, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id = _new_id()
        other, other_hook = world.app()
        workers = []
        real = SessionFinalization.handle_session_interrupted

        def remember(self, **kwargs):
            if self is not other._session_finalization:
                workers.append(self)
            return real(self, **kwargs)

        reached, go = asyncio.Event(), asyncio.Event()

        async def hold() -> None:
            if workers and not reached.is_set():
                reached.set()
                await go.wait()

        publish_real = getattr(SessionFinalization, _PUBLISH)

        async def publish(self, **kwargs):
            if point == "event" and self is not other._session_finalization:
                await hold()
            return await publish_real(self, **kwargs)

        async def before_status() -> None:
            if point == "status":
                await hold()

        with pytest.MonkeyPatch.context() as patch, _status_write(before_status):
            patch.setattr(SessionFinalization, "handle_session_interrupted", remember)
            patch.setattr(SessionFinalization, _PUBLISH, publish)
            worker = asyncio.create_task(_stop_after_turn(world, session_id, lost=None))
            await _until(reached)
            world.hours += 1  # The worker still runs, but its lease has expired.
            with _held(other._session_finalization, "event") as (claimed, publish_now):
                recovery = asyncio.create_task(_recover(other, session_id))
                await _until(claimed)
                if taken == "published":
                    publish_now.set()
                    assert (await recovery).actions == _FINALIZED
                before = await _state(world, [], session_id)
                go.set()
                app, hook, (ran, stopped) = await worker
                assert isinstance(ran, SessionRunFenced), ran
                if (point, taken) == ("event", "claimed"):
                    assert isinstance(stopped, TimeoutError), stopped
                else:
                    # Its operator hears of the published event, whoever finishes the stop.
                    assert [event.type for event in stopped] == [EventType.SESSION_INTERRUPTED]
                assert await _state(world, [], session_id) == before
                publish_now.set()
                assert (await recovery).actions == _FINALIZED
        await _assert_stopped_once(world, [hook, other_hook], session_id)
        await app.aclose()
        await other.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("acknowledged", [True, False])
def test_a_dead_reservation_does_not_stop_the_worker_that_wrote_the_event(
    acknowledged, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id = _new_id()
        other, other_hook = world.app()
        recovering = contextvars.ContextVar("recovering", default=False)
        reserved, buried = asyncio.Event(), asyncio.Event()
        dead: list[asyncio.Task] = []
        lost: list[bool] = []
        fence = InMemorySessionStore.fence_run_and_transform_checkpoint
        publish = InMemorySessionStore.publish_checkpoint_and_events

        async def never_fence(self, *args, **kwargs):
            if recovering.get():
                reserved.set()
                await buried.wait()
                raise RuntimeError("the recovery was lost")
            return await fence(self, *args, **kwargs)

        async def lose_the_acknowledgement(self, *args, **kwargs):
            done = await publish(self, *args, **kwargs)
            kinds = [event.type for event in kwargs.get("events") or ()]
            if not acknowledged and not lost and EventType.SESSION_INTERRUPTED in kinds:
                lost.append(True)
                raise ConnectionError("acknowledgement lost")
            return done

        async def recover() -> None:
            recovering.set(True)
            await _recover(other, session_id)

        async def reserve_and_die() -> None:
            if not dead:
                world.hours += 1  # The worker still runs, but its lease has expired.
                dead.append(asyncio.create_task(recover(), context=contextvars.Context()))
                await _until(reserved)
                checkpoint = await world.sessions.load_checkpoint(session_id)
                assert _incomplete_recovery_claim_from_checkpoint(checkpoint) is not None
                assert await _epoch(world, session_id) == 1

        with pytest.MonkeyPatch.context() as patch, _status_write(reserve_and_die):
            patch.setattr(InMemorySessionStore, "fence_run_and_transform_checkpoint", never_fence)
            patch.setattr(
                InMemorySessionStore, "publish_checkpoint_and_events", lose_the_acknowledgement
            )
            try:
                app, hook, (ran, _) = await _stop_after_turn(world, session_id, lost=None)
                assert not isinstance(ran, BaseException), ran
                assert (len(dead), len(lost)) == (1, 0 if acknowledged else 1)
                await _assert_stopped_once(world, [hook, other_hook], session_id)
            finally:
                buried.set()
                await asyncio.gather(*dead, return_exceptions=True)
        await app.aclose()
        await other.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


def test_a_stop_can_be_retried_after_a_recovery_failed_and_released_its_claim(tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world, lost="half")
        app, hook = world.app()
        reserve = InMemorySessionStore.reserve_stalled_run_recovery
        failed = []

        async def fail_once_reserved(self, *args, **kwargs):
            done = await reserve(self, *args, **kwargs)
            if not failed:
                checkpoint = await self.load_checkpoint(session_id)
                failed.append(_incomplete_recovery_claim_from_checkpoint(checkpoint))
                raise RuntimeError("failed after reserving")
            return done

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(InMemorySessionStore, "reserve_stalled_run_recovery", fail_once_reserved)
            with pytest.raises(RuntimeError, match="failed after reserving"):
                await _recover(app, session_id)
        assert failed != [None]
        checkpoint = await world.sessions.load_checkpoint(session_id)
        assert _incomplete_recovery_claim_from_checkpoint(checkpoint) is None
        assert await _epoch(world, session_id) == 1
        [event] = await _stop(app, session_id)
        assert event.type is EventType.SESSION_INTERRUPTED
        ending = await _state(world, [hook], session_id)
        assert ending["status"] is SessionStatus.INTERRUPTED
        assert _count(ending, EventType.SESSION_INTERRUPTED) == 1
        assert ending["hooks"] == []
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


def test_a_recovery_may_repeat_its_own_publication(tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world)
        app, hook = world.app()
        real = getattr(SessionFinalization, _PUBLISH)

        async def twice(self, **kwargs):
            first = await real(self, **kwargs)
            assert await real(self, **kwargs) == first
            return first

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(SessionFinalization, _PUBLISH, twice)
            assert (await _recover(app, session_id)).actions == _FINALIZED
        await _assert_stopped_once(world, [hook], session_id)
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("lost", ["unpublished", "half"])
def test_publishing_under_another_recoverys_claim_is_refused(lost, tmp_path) -> None:
    async def scenario() -> None:
        # Each state leaves a different write as the first one that must check the claim.
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world, lost=lost)
        app, hook = world.app()
        real = getattr(SessionFinalization, _PUBLISH)

        async def substitute(self, **kwargs):
            assert kwargs["recovery_claim_id"] is not None
            return await real(self, **{**kwargs, "recovery_claim_id": "another-claim"})

        before = await _state(world, [], session_id)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(SessionFinalization, _PUBLISH, substitute)
            with pytest.raises(SessionRunFenced):
                await _recover(app, session_id)
        assert await _state(world, [hook], session_id) == before
        # The refused attempt advanced the epoch; the next one still finishes the stop.
        assert (await _recover(app, session_id)).actions == _FINALIZED
        await _assert_stopped_once(world, [hook], session_id)
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("entry", ["recover", "orphans", "resume", "stop", "plan"])
@pytest.mark.parametrize("lost", ["unpublished", "cleaned", "half"])
def test_a_stop_whose_environment_cleanup_failed_is_finished(lost, entry, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")

        def stopped_with(state: dict) -> list[dict]:
            return [payload for name, payload in state["events"] if name == "session.interrupted"]

        expected = await _worker_ending(world, factory=_UnmountFails.environment(tmp_path))
        [full] = stopped_with(expected)
        assert "binding_finalize_error" in full
        assert "unmount failed" in str(full["binding_finalize_error"])
        session_id, _ = await _lose_worker(
            world, lost=lost, factory=_UnmountFails.environment(tmp_path)
        )
        app, hook = world.app(_UnmountFails.environment(tmp_path))
        if entry in ("recover", "orphans"):
            [result] = await _finish(app, session_id, entry)
            assert result.actions == _FINALIZED
        elif entry == "plan":
            plan = await _plan(app, session_id)
            assert RecoveryPlanAction.AUTOMATIC_REPAIR in plan.items[0].allowed_actions
            receipt = await app.execute_recovery(
                RecoveryExecutionRequest(plan=plan, execution_id="finish-the-stop")
            )
            assert receipt.items[0].status is RecoveryItemExecutionStatus.EXECUTED
        elif entry == "stop" and lost == "half":
            [event] = await _stop(app, session_id)
            assert event.type is EventType.SESSION_INTERRUPTED
        elif entry == "stop":
            with pytest.raises(TimeoutError):
                await _stop(app, session_id)
            await _recover(app, session_id)
        assert await app.drain_background_interruptions(timeout_s=10)
        if entry != "resume":
            ending = await _state(world, [hook], session_id)
            assert ending["status"] is SessionStatus.INTERRUPTED
            assert len(ending["hooks"]) == (0 if (entry, lost) == ("stop", "half") else 1)
        if (entry, lost) == ("stop", "half"):
            # A retried stop does not release the lost run; the session continues once this did.
            assert (await _recover(app, session_id)).actions == (
                IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_OWNERSHIP,
            )
        await _assert_messages_delivered_once(world, app, session_id, ["first"])
        after = await _state(world, [hook], session_id)
        # Only the lost worker saw its cleanup fail. A stop it had not published lacks that,
        # but the event that recorded the failure stays.
        failed = _count(after, EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED)
        assert failed == (1 if lost == "unpublished" else 2)
        evidence = {"binding_finalize_error", "final_revision"} if lost != "half" else set()
        assert stopped_with(after) == [
            {key: value for key, value in full.items() if key not in evidence}
        ]
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


_READS = ("_", "load", "list", "query", "get", "supports", "count", "close", "inspect", "require")
_RECOVERY_WRITES = [
    "reserve_stalled_run_recovery",
    "fence_run_and_transform_checkpoint",
    "publish_checkpoint_and_events",  # the event and the settled decision
    "transition_status_and_checkpoint",
]


async def _copies_after_each_write(
    world,
    app,
    hook,
    session_id: str,
    last: str | None = _RECOVERY_WRITES[-1],
    wanted=lambda index: True,
):
    """Recover; return the stores as each write up to ``last``, or every one, left them.

    A write whose index is not ``wanted`` is listed without its copy.
    """

    copies: list[tuple[str, _World | None, dict]] = []
    seen = [await _state(world, [], session_id), await _epoch(world, session_id)]

    def watched(name: str, write):
        @functools.wraps(write)
        async def watch(self, *args, **kwargs):
            result = await write(self, *args, **kwargs)
            if self is world.sessions and not (copies and copies[-1][0] == last):
                now = [await _state(world, [], session_id), await _epoch(world, session_id)]
                if now != seen:
                    seen[:] = now
                    index = len(copies)
                    copy = world.copy(f"after-{index}") if wanted(index) else None
                    copies.append((name, copy, now[0]))
                    assert last is None or hook.stopped == []
            return result

        return watch

    with pytest.MonkeyPatch.context() as patch:
        for name in dir(SQLiteSessionStore):
            write = inspect.getattr_static(SQLiteSessionStore, name)
            if inspect.iscoroutinefunction(write) and not name.startswith(_READS):
                patch.setattr(SQLiteSessionStore, name, watched(name, write))
        await _recover(app, session_id)
    return copies


@pytest.mark.parametrize("died", ["claiming", "publishing"])
@pytest.mark.parametrize("entry", ["recover", "orphans"])
def test_a_recovery_that_dies_after_any_write_is_finished_by_the_next(
    entry, died, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        session_id, _ = await _lose_worker(world)
        app, hook = world.app()
        copies = await _copies_after_each_write(world, app, hook, session_id)
        await app.aclose()
        await world.close()
        assert [name for name, *_ in copies] == _RECOVERY_WRITES
        half = slice(0, 2) if died == "claiming" else slice(2, None)
        for name, copy, left in copies[half]:
            app, hook = copy.app()
            if entry == "orphans" and died == "claiming":
                # As long as its claim runs, the first recovery may still be alive.
                copy.hours -= 1
                await _finish(app, session_id, entry)
                assert await _state(copy, [hook], session_id) == left
                copy.hours += 1
                direct = copy.copy(f"direct-{name}")
            await _finish(app, session_id, entry)
            await _finish(app, session_id, entry)
            ending = await _state(copy, [hook], session_id)
            if entry == "orphans" and died == "claiming":
                app_there, hook_there = direct.app()
                await _finish(app_there, session_id, "recover")
                assert ending == await _state(direct, [hook_there], session_id)
                await app_there.aclose()
                await direct.close()
            assert ending["status"] is SessionStatus.INTERRUPTED
            assert _count(ending, EventType.INTERACTION_COMPLETED) == 1, name
            assert _count(ending, EventType.SESSION_INTERRUPTED) == 1, name
            # A stop already published is never announced again, as when its worker dies there.
            published = left["status"] is SessionStatus.INTERRUPTED
            assert len(ending["hooks"]) == (0 if published else 1), name
            if published:
                # Its child sessions were not stopped yet: only a retried stop does that.
                with pytest.raises(RuntimeError, match="Retry the interruption"):
                    await _resume(app, session_id)
                await _stop(app, session_id)
                assert await app.drain_background_interruptions(timeout_s=10)
            await _assert_messages_delivered_once(copy, app, session_id, ["first"])
            await app.aclose()
        for _, copy, _ in copies:
            await copy.close()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize(
    "entry",
    ["recover_incomplete_session", "recover_abandoned_sessions", "reconcile_orphaned_sessions"],
)
@pytest.mark.parametrize(
    ("lost", "write"),
    [
        ("unpublished", "publish_checkpoint_and_events"),
        # It claimed the session and died before replacing the run.
        ("half", "reserve_stalled_run_recovery"),
        # It replaced the run and died before recording itself as the new run's owner.
        ("half", "fence_run_and_transform_checkpoint"),
    ],
)
def test_after_a_dead_recovery_only_another_recovery_finishes_the_half_published_stop(
    lost, write, entry, tmp_path
) -> None:
    async def scenario() -> None:
        def made() -> _Factory:
            return _Factory(resource="deferred", root=tmp_path)

        world = _World("sqlite", tmp_path / "world")
        session_id, _ = await _lose_worker(world, lost=lost, factory=made())
        app, hook = world.app(made())
        copies = await _copies_after_each_write(world, app, hook, session_id, write)
        await app.aclose()
        await world.close()
        name, copy, left = copies[-1]
        assert (name, left["status"]) == (write, SessionStatus.INTERRUPTING)
        assert _count(left, EventType.SESSION_INTERRUPTED) == 1
        claimed_only = write == "reserve_stalled_run_recovery"
        assert await _epoch(copy, session_id) == (1 if claimed_only else 2)
        factory = made()
        app, hook = copy.app(factory)
        for _ in range(2):
            with pytest.raises(SessionRunFenced):
                await _stop(app, session_id)
        # As long as its claim runs, the first recovery may still be alive.
        copy.hours -= 1
        await _finish(app, session_id, "orphans")
        copy.hours += 1
        assert await _state(copy, [hook], session_id) == left
        if entry == "recover_incomplete_session":
            result = await _recover(app, session_id)
        else:
            [result] = await getattr(app, entry)(inactive_for_seconds=0)
            assert await app.drain_background_interruptions(timeout_s=10)
        assert _FINALIZED[0] in result.actions
        await _assert_stopped_once(copy, [hook], session_id)
        assert factory.removed == ["one"]
        await _assert_messages_delivered_once(copy, app, session_id, ["first"])
        await app.aclose()
        for _, copy, _ in copies:
            await copy.close()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize(
    ("entry", "queued", "delivered"),
    [
        ("recover", ((SessionMessageDeliveryMode.NEXT_TURN, "steer"),), ["steer"]),
        (
            "orphans",
            (
                (SessionMessageDeliveryMode.ON_IDLE, "first"),
                (SessionMessageDeliveryMode.NEXT_TURN, "steer"),
                (SessionMessageDeliveryMode.ON_IDLE, "second"),
            ),
            ["steer", "first", "second"],
        ),
    ],
    ids=["next-turn", "several"],
)
def test_recovery_keeps_every_queued_message_for_the_next_turn(
    queued, delivered, entry, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        expected = await _worker_ending(world, queued=queued)
        session_id, _ = await _lose_worker(world, queued=queued)
        app, hook = world.app()
        await _finish(app, session_id, entry)
        assert await _state(world, [hook], session_id) == expected
        await _assert_messages_delivered_once(world, app, session_id, delivered)
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("task", ["unclaimed", "claimed"])
def test_recovery_leaves_the_task_of_the_stopped_session_as_its_worker_would(
    task, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        expected = await _worker_ending(world, task=task)
        assert expected["task"] is not None
        session_id, _ = await _lose_worker(world, task=task)
        app, hook = world.app()
        before = await _state(world, [hook], session_id)
        # A sweep leaves a session with an open task to the task's own recovery.
        assert await _finish(app, session_id, "orphans") == ()
        assert await _state(world, [hook], session_id) == before
        [result] = await _finish(app, session_id, "recover")
        assert result.actions == _FINALIZED
        assert await _state(world, [hook], session_id) == expected
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("resource", ["bound", "deferred"])
@pytest.mark.parametrize(("lost", "entry"), [("unpublished", "orphans"), ("half", "recover")])
def test_recovery_releases_an_environment_once_after_the_stop(
    resource, lost, entry, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")

        def made() -> _Factory:
            return _Factory(resource=resource, root=tmp_path)

        kept = made()
        expected = await _worker_ending(world, factory=kept)
        assert kept.removed == []
        gone = made()
        session_id, _ = await _lose_worker(world, lost=lost, factory=gone)
        factory = made()
        released_as = []
        release = factory.release_deferred_materialization

        async def watch(request):
            released_as.append((await world.sessions.load(session_id)).status)
            return await release(request)

        factory.release_deferred_materialization = watch
        app, hook = world.app(factory)
        await _finish(app, session_id, entry)
        assert await _state(world, [hook], session_id) == expected
        await _finish(app, session_id, "recover")
        # The session keeps a bound environment. Recovery releases a deferred one.
        assert factory.removed == ([] if resource == "bound" else ["one"])
        assert released_as == ([] if resource == "bound" else [SessionStatus.INTERRUPTED])
        assert gone.removed == []
        await _assert_messages_delivered_once(world, app, session_id, ["first"])
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("later", ["closed", "opened"])
def test_a_stop_that_followed_another_close_is_refused_before_any_claim(later, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, decision = await _lose_worker(world)
        events = await world.sessions.load_events(session_id)
        [closed] = [event for event in events if event.type is EventType.INTERACTION_COMPLETED]
        [opened] = [event for event in events if event.type is EventType.INTERACTION_STARTED]
        assert closed.id == decision.predecessor_interaction_event_id
        event = closed if later == "closed" else opened
        await world.sessions.append_events(
            session_id, [event.model_copy(update={"id": "a-later-event"}, deep=True)]
        )
        app, hook = world.app()
        before = (await _state(world, [hook], session_id), await _epoch(world, session_id))
        for _ in range(2):
            with pytest.raises(
                RuntimeError, match="does not follow the session's latest interaction"
            ):
                await _recover(app, session_id)
            [swept] = await _finish(app, session_id, "orphans")
            assert swept.actions == (IncompleteSessionRecoveryAction.FAILED,)
        assert (await _state(world, [hook], session_id), await _epoch(world, session_id)) == before
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.store_semantics
def test_a_stop_is_not_published_once_another_interaction_event_followed(
    backend, tmp_path, request
) -> None:
    async def scenario() -> None:
        world = _World(backend, tmp_path / "world", request)
        session_id, decision = await _lose_worker(world)
        app, hook = world.app()
        store = type(world.sessions)
        publish = store.publish_checkpoint_and_events
        before: list = []

        @functools.wraps(publish)
        async def after_another_event(self, *args, **kwargs):
            if [event.id for event in kwargs["events"]] == [decision.terminal_event_id]:
                events = await self.load_events(session_id)
                [opened] = [e for e in events if e.type is EventType.INTERACTION_STARTED]
                # From outside the recovery, once it can no longer read before its write.
                await asyncio.get_running_loop().create_task(
                    self.append_events(
                        session_id, [opened.model_copy(update={"id": "a-later-event"}, deep=True)]
                    ),
                    context=contextvars.Context(),
                )
                before.extend((await _state(world, [], session_id))["events"])
            return await publish(self, *args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(store, "publish_checkpoint_and_events", after_another_event)
            # The status write would refuse it, so the event must not become visible first.
            with pytest.raises(SessionRunFenced, match="before the checkpoint publication"):
                await _recover(app, session_id)
        after = await _state(world, [hook], session_id)
        assert before
        assert (after["events"], after["hooks"]) == (before, [])
        assert after["status"] is SessionStatus.INTERRUPTING
        checkpoint = await world.sessions.load_checkpoint(session_id)
        assert invocation_terminal_decision_from_checkpoint(checkpoint) == decision
        await app.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 300))


def test_a_half_published_stop_still_needs_the_agent_that_decided_it(tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world, lost="half")
        app, hook = world.app(dropped=True)
        before = (await world.sessions.load_checkpoint(session_id), await _epoch(world, session_id))
        with pytest.raises(ExecutionProfileMismatchError):
            await _recover(app, session_id)
        after = (await world.sessions.load_checkpoint(session_id), await _epoch(world, session_id))
        assert (after, hook.stopped) == (before, [])
        assert (await world.sessions.load(session_id)).status is SessionStatus.INTERRUPTING
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("followed", [False, True])
def test_an_upgraded_runtime_finishes_only_a_stop_that_nothing_followed(followed, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world)
        if followed:
            events = await world.sessions.load_events(session_id)
            [opened] = [event for event in events if event.type is EventType.INTERACTION_STARTED]
            await world.sessions.append_events(
                session_id, [opened.model_copy(update={"id": "a-later-event"}, deep=True)]
            )
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                "cayu.runtime._execution_profile_continuation._runtime_version", lambda: "999.0.0"
            )
            app, hook = world.app()
            epoch = await _epoch(world, session_id)
            if followed:
                assert [str(part) for part in await _resume(app, session_id)] == ["runtime"]
                assert await _epoch(world, session_id) == epoch
            else:
                await _assert_messages_delivered_once(world, app, session_id, ["first"])
            assert len(hook.stopped) == (0 if followed else 1)
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


def test_a_changed_agent_is_named_even_after_a_later_interaction_event(tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world)
        events = await world.sessions.load_events(session_id)
        [opened] = [event for event in events if event.type is EventType.INTERACTION_STARTED]
        await world.sessions.append_events(
            session_id, [opened.model_copy(update={"id": "a-later-event"}, deep=True)]
        )
        app, _ = world.app(dropped=True)
        epoch = await _epoch(world, session_id)
        with pytest.raises(ExecutionProfileMismatchError, match="tools"):
            await _recover(app, session_id)
        assert await _epoch(world, session_id) == epoch
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("lost", ["unpublished", "half"])
def test_a_plan_offers_the_recovery_that_publishes_the_stop(lost, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world, lost=lost)
        app, hook = world.app()
        before = await _state(world, [hook], session_id)
        plan, stale = await _plan(app, session_id), await _plan(app, session_id)
        [item] = plan.items
        assert item.registration.status is RecoveryRegistrationStatus.READY
        assert item.blockers == ()
        assert item.allowed_actions == (
            RecoveryPlanAction.LEAVE_INTACT,
            RecoveryPlanAction.AUTOMATIC_REPAIR,
        )
        assert await _state(world, [hook], session_id) == before
        receipt = await app.execute_recovery(
            RecoveryExecutionRequest(plan=plan, execution_id="publish-the-stop")
        )
        assert await app.drain_background_interruptions(timeout_s=10)
        assert receipt.items[0].status is RecoveryItemExecutionStatus.EXECUTED
        assert receipt.items[0].final_session_status is SessionStatus.INTERRUPTED
        await _assert_stopped_once(world, [hook], session_id)
        ending, epoch = await _state(world, [hook], session_id), await _epoch(world, session_id)
        late = await app.execute_recovery(
            RecoveryExecutionRequest(plan=stale, execution_id="publish-it-again")
        )
        assert late.items[0].status is RecoveryItemExecutionStatus.BLOCKED
        assert await _state(world, [hook], session_id) == ending
        assert await _epoch(world, session_id) == epoch
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


def test_recovery_records_the_end_of_the_turn_before_the_stop(tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        expected = await _worker_ending(world)
        session_id, _ = await _lose_worker(world, lost="decided")
        assert _count(await _state(world, [], session_id), EventType.TURN_COMPLETED) == 0
        app, hook = world.app()
        assert (await _recover(app, session_id)).actions == _FINALIZED
        # Only the lost worker counted its turn's steps, tools and tokens.
        counted = {"models", "provider_names", "step_count", "token_usage", "tool_call_count"}
        for name, payload in expected["events"]:
            if name == EventType.TURN_COMPLETED.value:
                assert counted <= payload.keys()
                for key in counted:
                    del payload[key]
        assert await _state(world, [hook], session_id) == expected
        events = await world.sessions.load_events(session_id)
        [opened] = [event for event in events if event.type is EventType.INTERACTION_STARTED]
        [ended] = [event for event in events if event.type is EventType.TURN_COMPLETED]
        assert ended.payload["status"] == "interrupted"
        assert ended.payload["interaction_ids"] == [opened.interaction_id]
        await _assert_messages_delivered_once(world, app, session_id, ["first"])
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


def _work_in(root: Path):
    return lambda: (root / "target" / "work.txt").write_text("the turn's work")


def _kill_before_copy_back(root: Path) -> None:
    """A process that closes copies back what it can. Undo that: a killed one does not."""

    (root / "source" / "work.txt").unlink(missing_ok=True)


def _copied_back(root: Path) -> bool:
    copy = root / "source" / "work.txt"
    return copy.exists() and copy.read_text() == "the turn's work"


@pytest.mark.parametrize("environment", ["static", "deferred"])
@pytest.mark.parametrize("entry", ["recover", "orphans", "resume"])
@pytest.mark.parametrize("lost", ["decided", "unpublished", "closed", "cleaned", "half"])
def test_recovery_copies_back_the_work_of_the_closed_turn(
    lost, entry, environment, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        gone, kept = (
            _syncing(tmp_path) if environment == "static" else _SyncingFactory(tmp_path)
            for _ in range(2)
        )
        world.during_turn = _work_in(tmp_path)
        session_id, _ = await _lose_worker(
            world, lost="unpublished" if lost == "closed" else lost, factory=gone
        )
        world.during_turn = lambda: None
        if lost in ("decided", "unpublished"):
            _kill_before_copy_back(tmp_path)
        assert _copied_back(tmp_path) is (lost in ("closed", "cleaned", "half"))
        app, hook = world.app(kept)
        if entry != "resume":
            await _finish(app, session_id, entry)
            ending = await _state(world, [hook], session_id)
            assert ending["status"] is SessionStatus.INTERRUPTED
            assert _count(ending, EventType.SESSION_INTERRUPTED) == len(ending["hooks"]) == 1
            # Work that the lost worker had copied back is not copied again.
            assert _count(ending, EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED) == 1
            kinds = [name for name, _ in ending["events"]]
            assert kinds.index("environment.binding.finalize_completed") < kinds.index(
                "session.interrupted"
            )
            assert "pending_completion_finalization" not in ending["checkpoint"]
            assert _copied_back(tmp_path)
        await _assert_messages_delivered_once(world, app, session_id, ["first"])
        assert _copied_back(tmp_path)
        if environment == "deferred":
            assert kept.copied_back and all(kept.copied_back)
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@contextlib.contextmanager
def _another_process():
    """It has none of the earlier one's reservations of the two directories."""

    before = asyncio.all_tasks()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
        yield
    # Closing an application starts a last retry, which must not outlive this process.
    for task in asyncio.all_tasks() - before:
        if task.get_name().startswith("cayu-environment-cleanup-"):
            task.cancel()


@contextlib.contextmanager
def _source_offline():
    async def fail(self, *args, **kwargs):
        raise OSError("the source is away")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(SyncBinding, "finalize", fail)
        yield


async def _assert_resume_is_refused(world: _World, app, root: Path, session_id: str) -> None:
    """While its copy-back fails; the stop stays unpublished and the work where it was."""

    source = sorted(path.name for path in (root / "source").iterdir())
    with pytest.raises((RuntimeError, ValueError, ExceptionGroup)):
        await _resume(app, session_id)
    left = await _state(world, [], session_id)
    assert left["status"] is SessionStatus.INTERRUPTING
    assert _count(left, EventType.SESSION_INTERRUPTED) == 0
    assert (root / "target" / "work.txt").read_text() == "the turn's work"
    assert sorted(path.name for path in (root / "source").iterdir()) == source


async def _assert_recovery_copies_back(world: _World, root: Path, make, session_id: str) -> None:
    """In a new process, and the next turn finds the work."""

    with _another_process():
        app, _ = world.app(make(root))
        result = await _recover(app, session_id)
        assert IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION in result.actions
        assert _copied_back(root)
        seen = []
        world.during_turn = lambda: seen.append((root / "target" / "work.txt").read_text())
        await _assert_messages_delivered_once(world, app, session_id, ["first"])
        assert seen == ["the turn's work"]
        assert _copied_back(root)
        await app.aclose()


@pytest.mark.parametrize("make", [_syncing, _SyncingFactory])
@pytest.mark.parametrize("cause", ["conflict", "offline"])
def test_a_stop_waits_for_the_copy_back_of_its_turn(cause, make, tmp_path, caplog) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id, _ = await _lose_worker(world, factory=make(tmp_path))
        world.during_turn = lambda: None
        _kill_before_copy_back(tmp_path)
        source = tmp_path / "source" / "work.txt"
        if cause == "conflict":
            source.write_text("someone else's work")
        environment = make(tmp_path)
        app, hook = world.app(environment)
        with _source_offline() if cause == "offline" else contextlib.nullcontext():
            result = await _recover(app, session_id)
            assert result.actions == (IncompleteSessionRecoveryAction.FAILED,)
            assert result.status is SessionStatus.INTERRUPTING
            [warned] = [r for r in caplog.records if "stays interrupting" in r.getMessage()]
            assert (warned.levelname, session_id in warned.getMessage()) == ("WARNING", True)
            if make is _SyncingFactory:
                assert environment.removed == []
            await _assert_resume_is_refused(world, app, tmp_path, session_id)
            for attempt in range(2):  # however often it fails
                later = world.copy(f"later-{attempt}")
                with _another_process():
                    other, _ = later.app(make(tmp_path))
                    await _assert_resume_is_refused(later, other, tmp_path, session_id)
                    with pytest.raises(TimeoutError, match="still finalizing"):
                        await _stop(other, session_id)
                    await _finish(other, session_id, "orphans")
                    await _assert_resume_is_refused(later, other, tmp_path, session_id)
                    await other.aclose(timeout_s=0.1)
            # A retry still under way could save the work as soon as nothing is in its way.
            await asyncio.gather(
                *(
                    task
                    for task in asyncio.all_tasks()
                    if task.get_name().startswith("cayu-environment-cleanup-")
                ),
                return_exceptions=True,
            )
        assert hook.stopped == []
        if cause == "conflict":
            assert source.read_text() == "someone else's work"
            source.unlink()
        await _assert_recovery_copies_back(later, tmp_path, make, session_id)
        await later.close()
        await app.aclose(timeout_s=0.1)
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 300))


def test_recovery_never_replaces_another_marker_with_the_one_it_read(tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id, _ = await _lose_worker(world, factory=_syncing(tmp_path))
        world.during_turn = lambda: None
        _kill_before_copy_back(tmp_path)
        key = "pending_completion_finalization"
        planted = []
        real = InMemorySessionStore.transform_checkpoint_with_store_time

        @functools.wraps(real)
        async def write(self, session, transform):
            def changed_first(current, checkpoint, now):
                ours = transform(current, checkpoint, now)
                if planted or key in checkpoint or key not in (ours or {}):
                    return ours
                planted.append({**ours[key], "binding_generation_id": "another"})
                return transform(current, {**checkpoint, key: planted[0]}, now)

            return await real(self, session, changed_first)

        with _another_process():
            app, hook = world.app(_syncing(tmp_path))
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(InMemorySessionStore, "transform_checkpoint_with_store_time", write)
                with pytest.raises(SessionRunFenced, match="exact durable marker"):
                    await _recover(app, session_id)
            assert planted and hook.stopped == [] and not _copied_back(tmp_path)
            left = await _state(world, [], session_id)
            assert left["status"] is SessionStatus.INTERRUPTING
            assert _count(left, EventType.SESSION_INTERRUPTED) == 0
            await app.aclose(timeout_s=0.1)

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("make", [_syncing, _SyncingFactory])
@pytest.mark.parametrize("lost", ["cleaned", "half"])
def test_recovery_finishes_the_copy_back_that_the_lost_worker_failed(lost, make, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        with _source_offline():
            session_id, _ = await _lose_worker(world, lost=lost, factory=make(tmp_path))
        world.during_turn = lambda: None
        _kill_before_copy_back(tmp_path)
        _work_in(tmp_path)()
        await _assert_recovery_copies_back(world, tmp_path, make, session_id)
        ending = await _state(world, [], session_id)
        assert _count(ending, EventType.SESSION_INTERRUPTED) == 1

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("make", [_syncing, _SyncingFactory])
@pytest.mark.parametrize("entry", ["recover", "orphans", "resume"])
def test_recovery_never_repeats_a_copy_back_recorded_as_done(entry, make, tmp_path) -> None:
    async def die(self, **kwargs):
        raise RuntimeError("the worker died before it cleared its marker")

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(EnvironmentLifecycle, "clear_completion_finalization", die)
            session_id, _ = await _lose_worker(world, factory=make(tmp_path), lost=None)
        world.during_turn = lambda: None
        left = await _state(world, [], session_id)
        assert "pending_completion_finalization" in left["checkpoint"]
        assert _count(left, EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED) == 1
        assert _copied_back(tmp_path)
        source = tmp_path / "source" / "work.txt"
        source.write_text("a later edit")
        world.hours += 1  # The dead worker's lease has expired.
        with _another_process():
            app, hook = world.app(make(tmp_path))
            if entry != "resume":
                await _finish(app, session_id, entry)
                ending = await _state(world, [hook], session_id)
                assert ending["status"] is SessionStatus.INTERRUPTED
                assert _count(ending, EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED) == 1
                assert _count(ending, EventType.SESSION_INTERRUPTED) == len(ending["hooks"]) == 1
                assert "pending_completion_finalization" not in ending["checkpoint"]
            await _assert_messages_delivered_once(world, app, session_id, ["first"])
            assert source.read_text() == "a later edit"
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("left", ["disposal", "owner"])
def test_cleanup_the_copy_back_left_is_finished_without_copying_again(left, tmp_path) -> None:
    async def die(self, **kwargs):
        raise RuntimeError("the worker died before it cleared its marker")

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(EnvironmentLifecycle, "clear_completion_finalization", die)
            session_id, _ = await _lose_worker(world, factory=_SyncingFactory(tmp_path), lost=None)
        world.during_turn = lambda: None
        world.hours += 1

        def disposing(session, checkpoint):
            checkpoint["pending_completion_finalization"]["disposal_state"] = {"step": "removing"}
            return checkpoint

        if left == "disposal":
            await world.sessions.transform_checkpoint(session_id, disposing)
        source = tmp_path / "source" / "work.txt"
        source.write_text("a later edit")
        disposed = []

        async def dispose(self, *, marker, **kwargs):
            disposed.append(marker.get("disposal_state"))
            return True

        with _another_process(), pytest.MonkeyPatch.context() as patch:
            patch.setattr(EnvironmentLifecycle, "recover_completion_disposal", dispose)
            if left == "owner":
                patch.setattr(EnvironmentLifecycle, "owns_environment_setup", lambda *_: True)
            app, hook = world.app(_SyncingFactory(tmp_path))
            await _recover(app, session_id)
            ending = await _state(world, [hook], session_id)
            assert disposed == [{"step": "removing"} if left == "disposal" else None]
            assert ending["status"] is SessionStatus.INTERRUPTED
            assert "pending_completion_finalization" not in ending["checkpoint"]
            assert source.read_text() == "a later edit"
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.fixture
def overwriting(monkeypatch) -> None:
    """Let ``_syncing`` environments replace what changed in the source, as by default."""

    real = SyncBinding.__init__

    @functools.wraps(real)
    def init(self, **options):
        real(self, **{**options, "source_conflict_policy": "overwrite"})

    monkeypatch.setattr(SyncBinding, "__init__", init)


async def _fail_to_copy_back(world: _World, root: Path, environment, make):
    """A recovery that failed to copy back, in a process that keeps the workspace."""

    world.during_turn = _work_in(root)
    session_id, _ = await _lose_worker(world, factory=make(root))
    world.during_turn = lambda: None
    _kill_before_copy_back(root)
    bindings._SYNC_RESOURCE_OWNERS.clear()
    app, _ = world.app(environment)
    with _source_offline():
        result = await _recover(app, session_id)
    assert result.actions == (IncompleteSessionRecoveryAction.FAILED,)
    assert not _copied_back(root)
    return app, session_id


async def _assert_edit_survives(world: _World, root: Path, make, session_id, entry) -> None:
    """The work was copied back. The next process copies nothing over a later edit."""

    source = root / "source" / "work.txt"
    source.write_text("a later edit")
    world.hours += 1
    with _another_process():
        app, hook = world.app(make(root))
        if entry == "recover":
            await _recover(app, session_id)
            ending = await _state(world, [hook], session_id)
            assert ending["status"] is SessionStatus.INTERRUPTED
            assert _count(ending, EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED) == 1
            assert _count(ending, EventType.SESSION_INTERRUPTED) == len(ending["hooks"]) == 1
            assert "pending_completion_finalization" not in ending["checkpoint"]
            assert source.read_text() == "a later edit"
        await _assert_messages_delivered_once(world, app, session_id, ["first"])
        assert source.read_text() == "a later edit"
        await app.aclose()


@pytest.mark.usefixtures("overwriting")
@pytest.mark.parametrize("make", [_syncing, _SyncingFactory])
@pytest.mark.parametrize("entry", ["recover", "resume"])
@pytest.mark.parametrize("fault", [None, "event", "clear"])
def test_a_copy_back_that_a_retry_finished_is_not_repeated(fault, entry, make, tmp_path) -> None:
    persist = RuntimeEventWriter.persist

    async def lose_event(self, event):
        if event.type is EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED:
            raise OSError("the event could not be stored")
        return await persist(self, event)

    async def keep_marker(self, **kwargs):
        raise OSError("the marker could not be cleared")

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        with _another_process():
            first, session_id = await _fail_to_copy_back(world, tmp_path, make(tmp_path), make)
            with pytest.MonkeyPatch.context() as patch:
                if fault == "event":
                    patch.setattr(RuntimeEventWriter, "persist", lose_event)
                if fault == "clear":
                    patch.setattr(
                        EnvironmentLifecycle, "clear_completion_finalization", keep_marker
                    )
                assert await first.drain_environment_cleanups(timeout_s=2) is (fault is None)
            assert _copied_back(tmp_path)
            left = await _state(world, [], session_id)
            assert left["status"] is SessionStatus.INTERRUPTING
            assert ("pending_completion_finalization" in left["checkpoint"]) is (fault is not None)
            recorded = _count(left, EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED)
            assert recorded == (0 if fault == "event" else 1)
            if fault == "event":  # The same process records it later, and does not copy again.
                (tmp_path / "source" / "work.txt").write_text("an edit before that")
                assert await first.drain_environment_cleanups(timeout_s=20)
                assert (tmp_path / "source" / "work.txt").read_text() == "an edit before that"
            await _assert_edit_survives(world, tmp_path, make, session_id, entry)
            await first.aclose()
            assert (tmp_path / "source" / "work.txt").read_text() == "a later edit"

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("make", [_syncing, _SyncingFactory])
def test_a_retry_that_cannot_read_the_session_copies_nothing_yet(make, tmp_path) -> None:
    async def fail(*args, **kwargs):
        raise OSError("the session could not be read")

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        with _another_process():
            app, session_id = await _fail_to_copy_back(world, tmp_path, make(tmp_path), make)
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(_stopped_turn_copy_back, "is_stopping", fail)
                assert not await app.drain_environment_cleanups(timeout_s=2)
            assert not _copied_back(tmp_path)
            left = await _state(world, [], session_id)
            assert "pending_completion_finalization" in left["checkpoint"]
            assert await app.drain_environment_cleanups(timeout_s=20)
            assert _copied_back(tmp_path)
            after = await _state(world, [], session_id)
            assert _count(after, EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED) == 1
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.usefixtures("overwriting")
@pytest.mark.parametrize("make", [_syncing, _SyncingFactory])
def test_a_copy_back_of_an_aborted_recovery_is_not_repeated(make, tmp_path) -> None:
    async def die(self, **kwargs):
        raise RuntimeError("the recovery failed after it bound the workspace")

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id, _ = await _lose_worker(world, factory=make(tmp_path))
        world.during_turn = lambda: None
        _kill_before_copy_back(tmp_path)
        with _another_process():
            app, _ = world.app(make(tmp_path))
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(EnvironmentLifecycle, "finalize_terminal_event", die)
                with pytest.raises((RuntimeError, ExceptionGroup)):
                    await _recover(app, session_id)
            assert _copied_back(tmp_path)  # by the cleanup of its setup
            left = await _state(world, [], session_id)
            assert left["status"] is SessionStatus.INTERRUPTING
            assert "pending_completion_finalization" in left["checkpoint"]
            assert _count(left, EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED) == 1
            await _assert_edit_survives(world, tmp_path, make, session_id, "recover")
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("make", [_syncing, _SyncingFactory])
@pytest.mark.parametrize("fault", ["cancelled", "fails"])
def test_an_aborted_recovery_that_cannot_read_its_turn_keeps_the_work(
    fault, make, tmp_path
) -> None:
    """Nothing is finalized without that read, and nothing holds the workspace after it."""

    async def die(self, **kwargs):
        raise RuntimeError("the recovery failed after it bound the workspace")

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id, _ = await _lose_worker(world, factory=make(tmp_path))
        world.during_turn = lambda: None
        _kill_before_copy_back(tmp_path)

        async def unread(*args):
            if fault == "fails":
                raise OSError("the store is away")
            asyncio.current_task().cancel()
            await asyncio.Event().wait()

        with _another_process():
            app, _ = world.app(make(tmp_path))
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(EnvironmentLifecycle, "finalize_terminal_event", die)
                patch.setattr(_stopped_turn_copy_back, "close_before_stop", unread)
                with pytest.raises((RuntimeError, asyncio.CancelledError, BaseExceptionGroup)):
                    await _recover(app, session_id)
            assert session_id not in app._environment_lifecycle._active_environment_setups
            left = await _state(world, [], session_id)
            assert left["status"] is SessionStatus.INTERRUPTING
            assert "pending_completion_finalization" in left["checkpoint"]
            assert _count(left, EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED) == 0
            world.hours += 1
            await _recover(app, session_id)
            ending = await _state(world, [], session_id)
            assert ending["status"] is SessionStatus.INTERRUPTED
            assert "pending_completion_finalization" not in ending["checkpoint"]
            assert _copied_back(tmp_path)
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 120))


@pytest.mark.usefixtures("overwriting")
@pytest.mark.parametrize("make", [_syncing, _SyncingFactory])
@pytest.mark.parametrize(
    ("lost", "entry"),
    [
        ("unpublished", "recover"),
        ("unpublished", "resume"),
        ("decided", "recover"),
        ("half", "recover"),
    ],
)
def test_a_copy_back_by_the_cleanup_of_a_failed_worker_is_not_repeated(
    lost, entry, make, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id, _ = await _lose_worker(world, lost=lost, factory=make(tmp_path), killed=False)
        world.during_turn = lambda: None
        assert _copied_back(tmp_path)
        left = await _state(world, [], session_id)
        assert left["status"] is SessionStatus.INTERRUPTING
        assert _count(left, EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED) == 1
        await _assert_edit_survives(world, tmp_path, make, session_id, entry)

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("make", [_syncing, _SyncingFactory])
@pytest.mark.parametrize("cause", ["conflict", "offline"])
def test_a_failed_copy_back_never_leaves_a_completion_event(cause, make, tmp_path) -> None:
    async def die(self, **kwargs):
        raise RuntimeError("the recovery failed after it bound the workspace")

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        source = tmp_path / "source" / "work.txt"

        def work() -> None:
            _work_in(tmp_path)()
            if cause == "conflict":
                source.write_text("someone else's work")

        async def assert_nothing_recorded() -> None:
            left = await _state(world, [], session_id)
            assert left["status"] is SessionStatus.INTERRUPTING
            assert _count(left, EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED) == 0
            assert not _copied_back(tmp_path)

        world.during_turn = work
        with _source_offline() if cause == "offline" else contextlib.nullcontext():
            # The cleanup of the worker, then of a recovery that broke off.
            session_id, _ = await _lose_worker(world, factory=make(tmp_path), killed=False)
            world.during_turn = lambda: None
            await assert_nothing_recorded()
            world.hours += 1
            with _another_process():
                app, _ = world.app(make(tmp_path))
                with pytest.MonkeyPatch.context() as patch:
                    patch.setattr(EnvironmentLifecycle, "finalize_terminal_event", die)
                    with pytest.raises((RuntimeError, ExceptionGroup)):
                        await _recover(app, session_id)
                await assert_nothing_recorded()
            # A recovery that failed to copy back, and its retry.
            with _another_process():
                app, _ = world.app(make(tmp_path))
                result = await _recover(app, session_id)
                assert result.actions == (IncompleteSessionRecoveryAction.FAILED,)
                assert not await app.drain_environment_cleanups(timeout_s=2)
                await assert_nothing_recorded()
        source.unlink(missing_ok=True)
        world.hours += 1
        await _assert_recovery_copies_back(world, tmp_path, make, session_id)

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.usefixtures("overwriting")
def test_a_recovery_lost_after_it_finished_the_disposal_is_not_copied_again(tmp_path) -> None:
    async def die(*args, **kwargs):
        raise RuntimeError("the recovery died before it published the stop")

    async def dispose(self, **kwargs):
        return True

    def disposing(session, checkpoint):
        checkpoint["pending_completion_finalization"]["disposal_state"] = {"step": "removing"}
        return checkpoint

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        make = _SyncingFactory
        with _another_process():
            _, session_id = await _fail_to_copy_back(world, tmp_path, make(tmp_path), make)
            # As if it had copied the work and died while it removed the environment.
            (tmp_path / "source" / "work.txt").write_text("the turn's work")
            await world.sessions.transform_checkpoint(session_id, disposing)
            world.hours += 1
            with _another_process(), pytest.MonkeyPatch.context() as patch:
                patch.setattr(EnvironmentLifecycle, "recover_completion_disposal", dispose)
                patch.setattr(
                    SessionFinalization, "prepare_terminal_event_for_atomic_transition", die
                )
                app, _ = world.app(make(tmp_path))
                with contextlib.suppress(RuntimeError, ExceptionGroup):
                    await _recover(app, session_id)
            left = await _state(world, [], session_id)
            assert left["status"] is SessionStatus.INTERRUPTING
            assert "pending_completion_finalization" not in left["checkpoint"]
            assert _count(left, EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED) == 1
            await _assert_edit_survives(world, tmp_path, make, session_id, "recover")

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("make", [_syncing, _SyncingFactory])
@pytest.mark.parametrize("unreadable", [False, True])
def test_a_retry_adds_no_event_to_a_session_that_is_not_stopping(
    unreadable, make, tmp_path
) -> None:
    async def fail(*args, **kwargs):
        raise OSError("the session could not be read")

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id = _new_id()
        with _another_process():
            app, _ = world.app(make(tmp_path))
            with _source_offline():
                events = await _collect(
                    app.run(
                        RunRequest(
                            session_id=session_id,
                            agent_name="worker",
                            environment_name="place",
                            messages=[Message.text("user", "go")],
                        )
                    )
                )
            assert events[-1].type is EventType.SESSION_FAILED
            before = await _state(world, [], session_id)
            with pytest.MonkeyPatch.context() as patch:
                if unreadable:  # After the copy, which must not keep the marker.
                    patch.setattr(_stopped_turn_copy_back, "record_stopped_turn_copy_back", fail)
                assert await app.drain_environment_cleanups(timeout_s=20)
            assert _copied_back(tmp_path)
            after = await _state(world, [], session_id)
            assert "pending_completion_finalization" not in after["checkpoint"]
            kind = EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED
            assert _count(after, kind) == _count(before, kind) == 0
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("make", [_syncing, _SyncingFactory])
def test_a_retried_stop_leaves_an_owed_copy_back_to_recovery(make, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        with _source_offline():
            session_id, _ = await _lose_worker(world, lost="half", factory=make(tmp_path))
        world.during_turn = lambda: None
        _kill_before_copy_back(tmp_path)
        _work_in(tmp_path)()
        before = await _state(world, [], session_id)
        with _another_process():
            app, _ = world.app(make(tmp_path))
            with pytest.raises(SessionRunFenced, match="still owes a workspace copy-back"):
                await _stop(app, session_id)
            assert await _state(world, [], session_id) == before
            await app.aclose(timeout_s=0.1)
        await _assert_recovery_copies_back(world, tmp_path, make, session_id)

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("make", [_syncing, _SyncingFactory])
@pytest.mark.parametrize("lost", ["unpublished", "half"])
@pytest.mark.parametrize("entry", ["expired task", "close", "abandon", "orphans"])
def test_without_its_environment_the_stop_is_left_alone(entry, lost, make, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        with _source_offline() if lost == "half" else contextlib.nullcontext():
            session_id, _ = await _lose_worker(
                world,
                lost=lost,
                factory=make(tmp_path),
                task="claimed" if entry == "expired task" else None,
            )
        world.during_turn = lambda: None
        world.hours += 1
        _kill_before_copy_back(tmp_path)
        _work_in(tmp_path)()
        before = await _state(world, [], session_id), await _epoch(world, session_id)
        with _another_process():
            app, hook = world.app()
            refused = pytest.raises((KeyError, SessionStatusConflict))
            with contextlib.nullcontext() if entry == "orphans" else refused:
                if entry == "orphans":
                    await _finish(app, session_id, entry)
                elif entry == "expired task":
                    await app._recover_expired_attached_task_session(
                        await world.sessions.load(session_id),
                        await world.tasks.load_task(f"job-{session_id}"),
                    )
                elif entry == "close":
                    await app.close_session(session_id, reason="Not needed any more")
                else:
                    await app.abandon_session(session_id, reason="Not needed any more")
            after = await _state(world, [hook], session_id), await _epoch(world, session_id)
            assert after == before
            await app.aclose()
        with _another_process():
            app, _ = world.app(make(tmp_path))
            result = await _recover(app, session_id)
            assert IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION in result.actions
            assert _copied_back(tmp_path)
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("owed", ["no", "yes", "unknown"])
@pytest.mark.parametrize("make", [_syncing, _SyncingFactory])
@pytest.mark.parametrize("entry", ["close", "orphans"])
def test_only_a_published_stop_that_owes_nothing_ends_without_its_environment(
    entry, make, owed, tmp_path
) -> None:
    async def fail(self, *args, **kwargs):
        raise NotImplementedError("the store is not able to do this")

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        away = _source_offline() if owed == "yes" else contextlib.nullcontext()
        with away, pytest.MonkeyPatch.context() as patch:
            if owed == "yes":  # The copy-back failed before it left a marker.
                patch.setattr(EnvironmentLifecycle, "checkpoint_completion_finalization", fail)
            session_id, _ = await _lose_worker(world, lost="half", factory=make(tmp_path))
        world.during_turn = lambda: None
        world.hours += 1
        before = await _state(world, [], session_id)
        assert "pending_completion_finalization" not in before["checkpoint"]
        assert _copied_back(tmp_path) is (owed != "yes")
        with _another_process(), pytest.MonkeyPatch.context() as patch:
            if owed == "unknown":
                read = "_load_historical_interaction_settlement_record"
                patch.setattr(InMemorySessionStore, read, fail)
            app, hook = world.app()
            refused = entry == "close" and owed != "no"
            with pytest.raises(SessionStatusConflict) if refused else contextlib.nullcontext():
                if entry == "close":
                    await app.close_session(session_id, reason="Not needed any more")
                else:
                    await _finish(app, session_id, entry)
            after = await _state(world, [hook], session_id)
            if owed == "no":
                assert after["status"] is SessionStatus.FAILED
            else:
                assert after == before
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("registered", [True, False])
@pytest.mark.parametrize("make", [_syncing, _SyncingFactory])
def test_a_retried_stop_is_refused_while_an_unrecorded_copy_back_is_owed(
    make, registered, tmp_path
) -> None:
    async def fail(self, *args, **kwargs):
        raise OSError("the marker could not be written")

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        with _source_offline(), pytest.MonkeyPatch.context() as patch:
            patch.setattr(EnvironmentLifecycle, "checkpoint_completion_finalization", fail)
            session_id, _ = await _lose_worker(world, lost="half", factory=make(tmp_path))
        world.during_turn = lambda: None
        _kill_before_copy_back(tmp_path)
        _work_in(tmp_path)()
        before = await _state(world, [], session_id)
        assert "pending_completion_finalization" not in before["checkpoint"]
        with _another_process():
            app, hook = world.app(make(tmp_path) if registered else None)
            with pytest.raises(SessionRunFenced, match="still owes a workspace copy-back"):
                await _stop(app, session_id)
            assert await _state(world, [hook], session_id) == before
            await app.aclose()
        world.hours += 1
        await _assert_recovery_copies_back(world, tmp_path, make, session_id)

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("lost", ["unpublished", "half"])
def test_a_store_without_receipts_is_refused_before_the_claim(lost, monkeypatch, tmp_path) -> None:
    async def no_receipts(self, *args, **kwargs):
        raise NotImplementedError("this store keeps no receipts")

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id, _ = await _lose_worker(world, lost=lost, factory=_syncing(tmp_path))
        world.during_turn = lambda: None
        monkeypatch.setattr(
            InMemorySessionStore, "_load_historical_interaction_settlement_record", no_receipts
        )
        before = [await _state(world, [], session_id), await _epoch(world, session_id)]
        with _another_process():
            app, hook = world.app(_syncing(tmp_path))
            with pytest.raises(RuntimeError, match="cannot tell whether"):
                await _recover(app, session_id)
            await _finish(app, session_id, "orphans")
            assert [await _state(world, [hook], session_id), await _epoch(world, session_id)] == (
                before
            )
            if lost == "half":  # As on main, repeating the stop is the way out.
                await _stop(app, session_id)
                after = await _state(world, [], session_id)
                assert after["status"] is SessionStatus.INTERRUPTED
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("part", range(8))
@pytest.mark.parametrize("first", ["recover", "resume"])
def test_the_work_survives_a_recovery_that_died_at_any_write(first, part, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id, _ = await _lose_worker(world, factory=_syncing(tmp_path))
        world.during_turn = lambda: None
        seal_path = tmp_path / "target" / ".cayu-bind-seal"
        saved_seal = seal_path.read_bytes() if seal_path.is_file() else None
        app, hook = world.app(_syncing(tmp_path))
        copies = await _copies_after_each_write(
            world, app, hook, session_id, None, wanted=lambda index: index % 8 == part
        )
        await app.aclose()
        await world.close()
        assert len(copies) >= 16  # so that every part has some of the writes
        source = tmp_path / "source" / "work.txt"
        for index, (name, copy, left) in enumerate(copies):
            if copy is None:  # Another part tests this write.
                continue
            at = f"{index} {name}"
            copied = _count(left, EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED)
            # The stop is published only once the work is back.
            assert copied or not _count(left, EventType.SESSION_INTERRUPTED), at
            assert copied or left["status"] is SessionStatus.INTERRUPTING, at
            if copied:
                # A copy-back recorded as done is never repeated over a later edit.
                source.write_text("a later edit")
            else:
                _kill_before_copy_back(tmp_path)
                if saved_seal is not None:
                    seal_path.write_bytes(saved_seal)
            _work_in(tmp_path)()
            with _another_process():
                app, _ = copy.app(_syncing(tmp_path))
                if first == "resume":
                    with contextlib.suppress(ValueError, RuntimeError):
                        await _resume(app, session_id)
                    assert source.exists() or (tmp_path / "target" / "work.txt").exists(), at
                await _finish(app, session_id, "recover")
                assert source.read_text() == ("a later edit" if copied else "the turn's work"), at
                ending = await _state(copy, [], session_id)
                assert "pending_completion_finalization" not in ending["checkpoint"], at
                assert _count(ending, EventType.SESSION_INTERRUPTED) == 1, at
                if first == "recover":
                    assert ending["status"] is SessionStatus.INTERRUPTED
                await app.aclose()
            await copy.close()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("environment", ["static", "deferred"])
@pytest.mark.parametrize("finished", [1, 2])
def test_recovery_copies_back_a_later_turn_of_the_same_worker(
    finished, environment, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        make = _syncing if environment == "static" else _SyncingFactory
        written = []

        def work() -> None:
            written.append(f"turn {len(written) + 1}")
            (tmp_path / "target" / "work.txt").write_text(written[-1])

        world.during_turn = work
        session_id = _new_id()
        app, *_ = await _stop_after_turn(
            world, session_id, factory=make(tmp_path), finished=finished
        )
        await app.aclose()
        world.during_turn = lambda: None
        source = tmp_path / "source" / "work.txt"
        assert len(written) == finished + 1
        source.write_text(written[-2])  # as a killed worker leaves it
        bound = [
            (event.type, event.payload["binding_generation_id"])
            for event in await world.sessions.load_events(session_id)
            if event.type
            in (
                EventType.ENVIRONMENT_BINDING_COMPLETED,
                EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED,
            )
        ]
        # A static environment is one generation however many turns it serves.
        assert len({generation for _, generation in bound}) == (
            1 if environment == "static" else finished + 1
        )
        assert [kind for kind, _ in bound].count(
            EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED
        ) == finished
        with _another_process():
            app, _ = world.app(make(tmp_path))
            result = await _recover(app, session_id)
            assert IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION in result.actions
            assert source.read_text() == written[-1]
            assert await _resume(app, session_id) is EventType.SESSION_COMPLETED
            assert source.read_text() == written[-1]
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


def test_only_the_turns_own_binding_can_have_copied_its_work_back(tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id, _ = await _lose_worker(world, factory=_syncing(tmp_path))
        world.during_turn = lambda: None
        _kill_before_copy_back(tmp_path)
        [bound] = [
            event
            for event in await world.sessions.load_events(session_id)
            if event.type is EventType.ENVIRONMENT_BINDING_COMPLETED
        ]
        of_another = {
            "id": "of-another",
            "type": EventType.ENVIRONMENT_BINDING_FINALIZE_COMPLETED,
            "payload": {**bound.payload, "binding_generation_id": "another-binding"},
        }
        await world.sessions.append_events(
            session_id, [bound.model_copy(update=of_another, deep=True)]
        )
        with _another_process():
            app, _ = world.app(_syncing(tmp_path))
            await _recover(app, session_id)
            assert _copied_back(tmp_path)
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.mark.parametrize("make", [_syncing, _SyncingFactory])
def test_the_copy_back_of_a_turn_with_an_open_task_leaves_the_task_alone(make, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id, _ = await _lose_worker(world, factory=make(tmp_path), task="unclaimed")
        world.during_turn = lambda: None
        _kill_before_copy_back(tmp_path)
        before = (await _state(world, [], session_id))["task"]
        with _another_process(), _source_offline():
            first, _ = world.app(make(tmp_path))
            await _recover(first, session_id)
            owed = (await world.sessions.load_checkpoint(session_id))[
                "pending_completion_finalization"
            ]
            # As a worker records it for a stopped turn: finishing it settles no task.
            assert (owed["outcome"], owed["task_id"]) == ("interrupted", None)
        with _another_process():
            app, hook = world.app(make(tmp_path))
            result = await _recover(app, session_id)
            assert IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION in result.actions
            assert _copied_back(tmp_path)
            ending = await _state(world, [hook], session_id)
            assert (ending["task"], len(ending["hooks"])) == (before, 1)
            assert ending["status"] is SessionStatus.INTERRUPTED
            await app.aclose()
        await first.aclose(timeout_s=0.1)

    asyncio.run(asyncio.wait_for(scenario(), 300))


def test_a_surviving_worker_never_reads_the_receipt_of_its_turns_close(
    monkeypatch, tmp_path
) -> None:
    async def no_receipts(self, *args, **kwargs):
        raise NotImplementedError("this store keeps no receipts")

    monkeypatch.setattr(
        InMemorySessionStore, "_load_historical_interaction_settlement_record", no_receipts
    )

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        world.during_turn = _work_in(tmp_path)
        session_id = _new_id()
        app, hook, (ran, _) = await _stop_after_turn(
            world, session_id, lost=None, factory=_syncing(tmp_path)
        )
        assert not isinstance(ran, BaseException), ran
        ending = await _state(world, [hook], session_id)
        assert (ending["status"], len(ending["hooks"])) == (SessionStatus.INTERRUPTED, 1)
        assert _copied_back(tmp_path)
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


@pytest.fixture
def version_one_store(monkeypatch) -> None:
    """The memory store as written before its event write took the latest interaction event."""

    publish = InMemorySessionStore.publish_checkpoint_and_events

    async def old_publish(
        self,
        session_id,
        *,
        checkpoint_transform,
        events,
        expected_statuses=None,
        expected_run_epoch=None,
        expected_transcript_cursor=None,
    ):
        return await publish(
            self,
            session_id,
            checkpoint_transform=checkpoint_transform,
            events=events,
            expected_statuses=expected_statuses,
            expected_run_epoch=expected_run_epoch,
            expected_transcript_cursor=expected_transcript_cursor,
        )

    monkeypatch.setattr(InMemorySessionStore, "terminal_interaction_publication_version", 1)
    monkeypatch.setattr(InMemorySessionStore, "publish_checkpoint_and_events", old_publish)


def test_a_version_one_store_publishes_the_stop_too(version_one_store, tmp_path) -> None:
    async def scenario() -> None:
        expected = await _worker_ending(_World("sqlite", tmp_path / "world"))
        world = _World("memory", tmp_path / "old")
        assert await _worker_ending(world) == expected
        for lost in ("unpublished", "half"):
            session_id, _ = await _lose_worker(world, lost=lost)
            app, hook = world.app()
            assert (await _recover(app, session_id)).actions == _FINALIZED
            assert await _state(world, [hook], session_id) == expected
            await _assert_messages_delivered_once(world, app, session_id, ["first"])
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))


def test_recovery_reads_the_latest_interaction_event_of_a_version_one_store(
    version_one_store, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "old")
        session_id, _ = await _lose_worker(world)
        app, hook = world.app()
        publish = getattr(SessionFinalization, _PUBLISH)
        [opened] = [
            event
            for event in await world.sessions.load_events(session_id)
            if event.type is EventType.INTERACTION_STARTED
        ]

        @functools.wraps(publish)
        async def after_another_event(self, **kwargs):
            await asyncio.get_running_loop().create_task(
                world.sessions.append_events(
                    session_id, [opened.model_copy(update={"id": "a-later-event"}, deep=True)]
                ),
                context=contextvars.Context(),
            )
            return await publish(self, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(SessionFinalization, _PUBLISH, after_another_event)
            with pytest.raises(SessionRunFenced, match="latest interaction changed"):
                await _recover(app, session_id)
        after = await _state(world, [hook], session_id)
        assert (_count(after, EventType.SESSION_INTERRUPTED), after["hooks"]) == (0, [])
        assert after["status"] is SessionStatus.INTERRUPTING
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 300))

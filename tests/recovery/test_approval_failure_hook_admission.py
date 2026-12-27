"""Recovery runs an approval failure's owed hooks only for a session that it may recover."""

from __future__ import annotations

import asyncio
from contextvars import copy_context
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from tests.core import test_failure_publication_stop
from tests.core.test_continuation_failure_stop import (
    _ask_and_approve,
    _lose_a_write,
    _lose_the_read_after_the_close,
)
from tests.core.test_failure_publication_stop import _build, _TerminalHook
from tests.core.test_sleep_until import _collect
from tests.recovery.test_approval_failure_matrix import _App, _keep, _lose_the_process

from cayu import CayuApp, EventType, Message, ResumeRequest
from cayu.approvals.tools import ToolApprovalRecoveryOutcome, ToolApprovalRecoveryRequest
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
    active_invocation_execution_profile_is_released,
)
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.messaging import EnqueueSessionMessageRequest
from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
)
from cayu.sessions.requests import (
    ForkSessionRequest,
    InterruptSessionRequest,
)
from cayu.tasks import DispatchRequest, TaskCreate
from cayu.tasks.records import TaskStatus

# The stores a test runs on: sessions and tasks, for each backend.
sqlite_paths = test_failure_publication_stop.sqlite_paths
postgres_schema = test_failure_publication_stop.postgres_schema
stores = test_failure_publication_stop.stores

_BOUND = 60
_SKIPPED = {
    IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,
    IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,
    IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,
}
# Who released the lost run: nobody, its own process, or another application's recovery,
# which also ends the interaction.
_RUNS = ["held", "released", "released_by_another"]
_runs = pytest.mark.parametrize("run", _RUNS)
_released = pytest.mark.parametrize("run", _RUNS[1:])
_backends = pytest.mark.parametrize("backend", ["memory", "sqlite"])


def _later(store, seconds: int = 3600) -> None:
    """Move the store's clock, by which it measures idleness and leases."""

    store._ownership_clock = lambda: datetime.now(UTC) + timedelta(seconds=seconds)


async def _is_released(sessions, session_id: str) -> bool:
    session = await sessions.load(session_id)
    active = active_invocation_execution_profile_from_checkpoint(
        await sessions.load_checkpoint(session_id)
    )
    return active_invocation_execution_profile_is_released(
        active, session_id=session_id, run_epoch=session.run_epoch
    )


async def _stored(sessions, session_id: str) -> tuple:
    records = await sessions.query_events(EventQuery(session_id=session_id, limit=500))
    return (
        await sessions.load(session_id),
        await sessions.load_checkpoint(session_id),
        [record.event.id for record in records],
    )


async def _lose_the_hooks(stores, monkeypatch, hook: _TerminalHook, *, run: str) -> str:
    """Store a closed approval's failure, lose its hooks, and leave its run as ``run`` says."""

    sessions, tasks = stores
    session_id = f"s_{uuid4().hex}"
    app = _build(sessions, tasks, hook)
    publish = app._terminal_event_publication.publish_recovered
    store = app._runtime_session_store
    release = store.apply_invocation_lifecycle_command
    lost: list[bool] = []

    async def publish_and_lose_the_hooks(request):
        async for event in publish(request):
            yield event
            if event.type is EventType.SESSION_FAILED:
                lost.append(True)
                raise OSError("The process was lost.")

    async def lose_the_release(command):
        if lost and run != "released":
            raise OSError("The process was lost.")
        return await release(command)

    try:
        approved = await _ask_and_approve(app, session_id, None)
        hook.seen.clear()
        hook.approved = approved
        with monkeypatch.context() as patch:
            _lose_the_read_after_the_close(patch, app)
            patch.setattr(
                app._terminal_event_publication, "publish_recovered", publish_and_lose_the_hooks
            )
            patch.setattr(store, "apply_invocation_lifecycle_command", lose_the_release)
            with pytest.raises(OSError, match="The process was lost"):
                await _collect(app.resolve_tool_approval(approved))
    finally:
        await app.aclose()
    assert (await sessions.load(session_id)).status is SessionStatus.FAILED
    if run == "released_by_another":
        another = CayuApp(session_store=sessions, task_store=tasks, enable_logging=False)
        try:
            await _recover(another, session_id, None)
        finally:
            await another.aclose()
    assert await _is_released(sessions, session_id) is (run != "held")
    assert hook.seen == []
    return session_id


async def _recover(app: CayuApp, session_id: str, bound: int | None):
    return await app.recover_incomplete_session(
        IncompleteSessionRecoveryRequest(session_id=session_id, inactive_for_seconds=bound)
    )


@_runs
@pytest.mark.parametrize(
    ("backend", "bound"),
    # The clock of a PostgreSQL store is its server's, so its session cannot be made idle.
    [
        ("memory", None),
        ("memory", _BOUND),
        ("sqlite", None),
        ("sqlite", _BOUND),
        ("postgres", None),
    ],
)
def test_recovery_of_an_idle_session_runs_its_hooks_and_releases_the_run(
    bound, run, stores, monkeypatch
) -> None:
    async def scenario() -> None:
        sessions, tasks = stores
        hook = _TerminalHook()
        session_id = await _lose_the_hooks(stores, monkeypatch, hook, run=run)
        if bound is not None:
            _later(sessions)
        app = _build(sessions, tasks, hook)
        try:
            recovered = await _recover(app, session_id, bound)
            assert recovered.actions == (
                IncompleteSessionRecoveryAction.FAILED,
                IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_OWNERSHIP,
            )
            assert [event.type for event in recovered.events][:2] == [
                EventType.HOOK_STARTED,
                EventType.HOOK_COMPLETED,
            ]
            assert hook.seen == ["failed"]
            assert await _is_released(sessions, session_id)
            again = await _recover(app, session_id, bound)
            assert again.actions == (IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,)
            assert hook.seen == ["failed"]
        finally:
            await app.aclose()

    asyncio.run(scenario())


@_runs
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_recovery_writes_nothing_for_a_session_inside_the_grace_period(
    run, stores, monkeypatch
) -> None:
    async def scenario() -> None:
        sessions, tasks = stores
        hook = _TerminalHook()
        session_id = await _lose_the_hooks(stores, monkeypatch, hook, run=run)
        app = _build(sessions, tasks, hook)
        try:
            before = await _stored(sessions, session_id)
            for _ in range(2):
                skipped = await _recover(app, session_id, 3600)
                assert skipped.actions == (IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,)
                assert skipped.events == ()
                assert hook.seen == []
                assert await _stored(sessions, session_id) == before
            recovered = await _recover(app, session_id, None)
            assert not _SKIPPED & {*recovered.actions}
            assert hook.seen == ["failed"]
        finally:
            await app.aclose()

    asyncio.run(scenario())


class _HeldHook(_TerminalHook):
    """The same hook, which waits until the test lets it end."""

    def __init__(self) -> None:
        super().__init__()
        self.started, self.go_on = asyncio.Event(), asyncio.Event()

    async def after_session_failed(self, context) -> None:
        await super().after_session_failed(context)
        self.started.set()
        await self.go_on.wait()


@_runs
@pytest.mark.parametrize("bound", [None, _BOUND])
@_backends
def test_two_recoveries_at_once_run_the_hooks_once(bound, run, stores, monkeypatch) -> None:
    async def scenario() -> None:
        sessions, tasks = stores
        hook = _HeldHook()
        session_id = await _lose_the_hooks(stores, monkeypatch, hook, run=run)
        if bound is not None:
            _later(sessions)
        first, second = (_build(sessions, tasks, hook) for _ in range(2))
        try:
            running = asyncio.create_task(_recover(first, session_id, bound))
            async with asyncio.timeout(60):
                await hook.started.wait()
                other = await _recover(second, session_id, bound)
            assert {*other.actions} <= _SKIPPED
            assert not await _is_released(sessions, session_id)
            hook.go_on.set()
            ran = await running
            assert not _SKIPPED & {*ran.actions}
            await asyncio.gather(*(_recover(app, session_id, None) for app in (first, second)))
            assert hook.seen == ["failed"]
            assert await _is_released(sessions, session_id)
        finally:
            hook.go_on.set()
            await first.aclose()
            await second.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("lost", ["before_the_hooks", "before_the_release"])
@_runs
@_backends
def test_a_recovery_that_fails_under_its_claim_leaves_the_hooks_to_the_next(
    run, lost, stores, monkeypatch
) -> None:
    async def scenario() -> None:
        sessions, tasks = stores
        hook = _TerminalHook()
        session_id = await _lose_the_hooks(stores, monkeypatch, hook, run=run)
        _later(sessions)
        failing, next_app = (_build(sessions, tasks, hook) for _ in range(2))
        replay = failing._terminal_event_publication.replay_recovered_hooks

        async def lose_it(request):
            assert not await _is_released(sessions, session_id)
            if lost == "before_the_release":
                async for event in replay(request):
                    yield event
            raise OSError("The process was lost.")
            yield

        try:
            with monkeypatch.context() as patch:
                patch.setattr(
                    failing._terminal_event_publication, "replay_recovered_hooks", lose_it
                )
                with pytest.raises(OSError, match="The process was lost"):
                    await _recover(failing, session_id, _BOUND)
            await failing.aclose()
            assert not await _is_released(sessions, session_id)
            _later(sessions, 7200)
            recovered = await _recover(next_app, session_id, _BOUND)
            assert not _SKIPPED & {*recovered.actions}
            assert hook.seen == ["failed"]
            assert await _is_released(sessions, session_id)
        finally:
            await next_app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("released", [False, True], ids=["held", "released_by_another"])
@pytest.mark.parametrize("lost", ["before_the_hooks", "before_the_release"])
def test_a_process_lost_under_its_recovery_claim_leaves_the_hooks_to_the_next(
    lost, released, tmp_path: Path, monkeypatch
) -> None:
    """Unlike a failure, a lost process leaves its claim in the stores."""

    async def scenario() -> None:
        lived, answer = await _lose_the_process(
            tmp_path / "lost", monkeypatch, lost="first_hook", task="none"
        )
        session_id, hooks = answer.session_id, lived["hooks"]
        if released:
            async with _App(tmp_path / "lost", "agent") as other:
                await other.recover("child")
                assert await _is_released(other.sessions, session_id)
        async with _App(tmp_path / "lost") as first:
            _later(first.sessions)
            replay = first.app._terminal_event_publication.replay_recovered_hooks

            async def replay_and_keep(request):
                if lost == "before_the_hooks":
                    _keep(tmp_path / "lost", tmp_path / "again")
                async for event in replay(request):
                    yield event
                if lost == "before_the_release":
                    _keep(tmp_path / "lost", tmp_path / "again")

            monkeypatch.setattr(
                first.app._terminal_event_publication, "replay_recovered_hooks", replay_and_keep
            )
            await first.recover("child", inactive_for_seconds=_BOUND)
            assert (await first.ended())["hooks"] == hooks
        async with _App(tmp_path / "again") as right:
            assert not await _is_released(right.sessions, session_id)
            # The lost claim still lives, without a bound too.
            _later(right.sessions, 3601)
            before = await _stored(right.sessions, session_id)
            skipped = await right.recover("child")
            assert skipped.actions == (IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,)
            assert await _stored(right.sessions, session_id) == before
            _later(right.sessions, 7200)
            recovered = await right.recover("child", inactive_for_seconds=_BOUND)
            assert not _SKIPPED & {*recovered.actions}
            await right.recover("child", inactive_for_seconds=_BOUND)
            assert (await right.ended())["hooks"] == hooks
            events = await right.sessions.load_events(session_id)
            assert [event.type for event in events].count(EventType.HOOK_COMPLETED) == 2
            assert await _is_released(right.sessions, session_id)
            assert (await _go_on(right.app, session_id))[-1].type is EventType.SESSION_COMPLETED

    asyncio.run(scenario())


def test_a_process_lost_between_the_release_and_its_claim_leaves_the_hooks_to_the_next(
    tmp_path: Path, monkeypatch
) -> None:
    async def scenario() -> None:
        lived, answer = await _lose_the_process(
            tmp_path / "lost", monkeypatch, lost="first_hook", task="none"
        )
        session_id, hooks = answer.session_id, lived["hooks"]
        async with _App(tmp_path / "lost", "agent") as other:
            _later(other.sessions)
            ownership = other.app._session_recovery._incomplete_recovery._recovery_ownership
            release_claim = ownership.release_claim

            async def keep_and_release(session_id, claim_id):
                _keep(tmp_path / "lost", tmp_path / "again")
                await release_claim(session_id, claim_id)

            monkeypatch.setattr(ownership, "release_claim", keep_and_release)
            await other.recover("child", inactive_for_seconds=_BOUND)
        async with _App(tmp_path / "again") as right:
            assert await _is_released(right.sessions, session_id)
            _later(right.sessions, 3601)
            before = await _stored(right.sessions, session_id)
            skipped = await right.recover("child", inactive_for_seconds=_BOUND)
            assert skipped.actions == (IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,)
            assert await _stored(right.sessions, session_id) == before
            _later(right.sessions, 7200)
            recovered = await right.recover("child", inactive_for_seconds=_BOUND)
            assert not _SKIPPED & {*recovered.actions}
            await right.recover("child", inactive_for_seconds=_BOUND)
            assert (await right.ended())["hooks"] == hooks
            assert await _is_released(right.sessions, session_id)

    asyncio.run(scenario())


def test_the_hooks_run_after_another_application_released_an_idle_run(
    tmp_path: Path, monkeypatch
) -> None:
    async def scenario() -> None:
        lived, answer = await _lose_the_process(
            tmp_path / "lost", monkeypatch, lost="first_hook", task="none"
        )
        session_id, hooks = answer.session_id, lived["hooks"]
        async with _App(tmp_path / "lost", "agent") as other:
            _later(other.sessions)
            released = await other.recover("child", inactive_for_seconds=_BOUND)
            assert released.actions == (
                IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_OWNERSHIP,
            )
        async with _App(tmp_path / "lost") as right:
            _later(right.sessions)
            before = await _stored(right.sessions, session_id)
            skipped = await right.recover("child", inactive_for_seconds=_BOUND)
            assert skipped.actions == (IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,)
            assert await _stored(right.sessions, session_id) == before
            _later(right.sessions, 7200)
            recovered = await right.recover("child", inactive_for_seconds=_BOUND)
            assert not _SKIPPED & {*recovered.actions}
            assert (await right.ended())["hooks"] == hooks

    asyncio.run(scenario())


@pytest.mark.parametrize("lost", ["task_failure", "session_event"])
@_backends
def test_an_unpublished_failure_waits_for_the_grace_period_and_then_finishes(
    lost, stores, monkeypatch
) -> None:
    async def scenario() -> None:
        sessions, tasks = stores
        session_id = f"s_{uuid4().hex}"
        hook = _TerminalHook()
        app, other = (_build(sessions, tasks, hook) for _ in range(2))
        task_id = (await app.create_task(TaskCreate(type="job"))).id
        try:
            approved = await _ask_and_approve(app, session_id, task_id)
            hook.seen.clear()
            with monkeypatch.context() as patch:
                _lose_the_read_after_the_close(patch, app)
                _lose_a_write(patch, tasks, lost)
                with pytest.raises(OSError, match="The write was lost"):
                    await _collect(app.resolve_tool_approval(approved))
            await app.aclose()
            before = await _stored(sessions, session_id), await tasks.load_task(task_id)
            skipped = await _recover(other, session_id, 3600)
            assert {*skipped.actions} <= _SKIPPED
            assert (await _stored(sessions, session_id), await tasks.load_task(task_id)) == before
            _later(sessions, 7200)
            recovered = await _recover(other, session_id, 3600)
            assert recovered.actions == (IncompleteSessionRecoveryAction.FAILED,)
            assert (await tasks.load_task(task_id)).status is TaskStatus.FAILED
            assert hook.seen == ["failed"]
            assert await _is_released(sessions, session_id)
        finally:
            await other.aclose()

    asyncio.run(scenario())


async def _go_on(app: CayuApp, session_id: str):
    return await _collect(
        app.resume(ResumeRequest(session_id=session_id, messages=[Message.text("user", "go on")]))
    )


class _WatchingHook(_HeldHook):
    """Notes the session that the hook sees, before and after it waits."""

    def __init__(self, sessions) -> None:
        super().__init__()
        self._sessions = sessions
        self.statuses: list[SessionStatus] = []

    async def after_session_failed(self, context) -> None:
        self.statuses.append((await self._sessions.load(context.session.id)).status)
        await super().after_session_failed(context)
        self.statuses.append((await self._sessions.load(context.session.id)).status)


@pytest.mark.parametrize("bound", [None, _BOUND])
@pytest.mark.parametrize("moment", ["before_the_first_hook", "during_a_slow_hook"])
@_runs
@_backends
def test_a_turn_cannot_start_while_an_old_failures_hooks_run(
    run, moment, bound, stores, monkeypatch
) -> None:
    async def scenario() -> None:
        sessions, tasks = stores
        hook = _WatchingHook(sessions)
        session_id = await _lose_the_hooks(stores, monkeypatch, hook, run=run)
        if bound is not None:
            _later(sessions)
        recovering, other = (_build(sessions, tasks, hook) for _ in range(2))
        replay = recovering._terminal_event_publication.replay_recovered_hooks
        claimed, start = asyncio.Event(), asyncio.Event()

        async def wait_and_replay(request):
            claimed.set()
            await start.wait()
            async for event in replay(request):
                yield event

        monkeypatch.setattr(
            recovering._terminal_event_publication, "replay_recovered_hooks", wait_and_replay
        )
        try:
            running = asyncio.create_task(_recover(recovering, session_id, bound))
            async with asyncio.timeout(60):
                await claimed.wait()
                if moment == "during_a_slow_hook":
                    start.set()
                    await hook.started.wait()
                before = await _stored(sessions, session_id)
                transcript = await sessions.load_transcript(session_id)
                with pytest.raises(RuntimeError, match="active incomplete-session recovery"):
                    await _go_on(other, session_id)
            assert await _stored(sessions, session_id) == before
            start.set()
            hook.go_on.set()
            ran = await running
            assert not _SKIPPED & {*ran.actions}
            assert hook.seen == ["failed"]
            assert hook.statuses == [SessionStatus.FAILED] * 2
            assert await _is_released(sessions, session_id)
            assert (await _go_on(other, session_id))[-1].type is EventType.SESSION_COMPLETED
            after = await sessions.load_transcript(session_id)
            assert after[: len(transcript)] == transcript
            assert [message.role for message in after[len(transcript) :]] == ["user", "assistant"]
            assert hook.seen == ["failed"]
        finally:
            start.set()
            hook.go_on.set()
            await recovering.aclose()
            await other.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("turn", ["running", "completed"])
@_released
@_backends
def test_a_turn_that_starts_before_the_claim_leaves_recovery_nothing_to_write(
    run, turn, stores, monkeypatch
) -> None:
    """Recovery has read the owed hooks, and the turn starts before it claims."""

    async def scenario() -> None:
        sessions, tasks = stores
        hook = _TerminalHook()
        session_id = await _lose_the_hooks(stores, monkeypatch, hook, run=run)
        recovering, other = (_build(sessions, tasks, hook) for _ in range(2))
        ownership = recovering._session_recovery._incomplete_recovery._recovery_ownership
        claim = ownership.claim
        # The turn belongs to another caller, not to the recovery that it overtakes.
        caller = copy_context()
        turns, stored = [], []

        async def start_a_turn():
            stream = other.resume(
                ResumeRequest(session_id=session_id, messages=[Message.text("user", "go on")])
            )
            turns.append(stream)
            async for event in stream:
                if turn == "running" and event.type is EventType.SESSION_RESUMED:
                    break
            stored.append(await _stored(sessions, session_id))

        async def claim_after_a_turn(**options):
            await asyncio.create_task(start_a_turn(), context=caller.copy())
            return await claim(**options)

        monkeypatch.setattr(ownership, "claim", claim_after_a_turn)
        try:
            skipped = await _recover(recovering, session_id, None)
            assert skipped.actions == (IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,)
            assert skipped.events == ()
            assert [await _stored(sessions, session_id)] == stored
            assert hook.seen == []
            async for _ in turns[0]:
                pass
            assert (await sessions.load(session_id)).status is SessionStatus.COMPLETED
            assert hook.seen == []
        finally:
            await recovering.aclose()
            await other.aclose()

    asyncio.run(scenario())


@_released
@_backends
def test_a_turn_that_was_checked_before_the_claim_is_refused_after_it(
    run, stores, monkeypatch
) -> None:
    """A resume looks for a claim, recovery claims, and only then does the resume commit."""

    async def scenario() -> None:
        sessions, tasks = stores
        hook = _HeldHook()
        session_id = await _lose_the_hooks(stores, monkeypatch, hook, run=run)
        recovering, other = (_build(sessions, tasks, hook) for _ in range(2))
        store = other._runtime_session_store
        checked, claimed = asyncio.Event(), asyncio.Event()

        def wait_for_the_claim(admit):
            async def admitted(*args, **options):
                checked.set()
                await claimed.wait()
                return await admit(*args, **options)

            return admitted

        for name in ("admit_execution_profile_resume", "admit_session_invocation"):
            monkeypatch.setattr(store, name, wait_for_the_claim(getattr(store, name)))
        try:
            async with asyncio.timeout(60):
                resuming = asyncio.create_task(_go_on(other, session_id))
                await checked.wait()
                running = asyncio.create_task(_recover(recovering, session_id, None))
                await hook.started.wait()
                before = await _stored(sessions, session_id)
                claimed.set()
                [refused] = await asyncio.gather(resuming, return_exceptions=True)
                assert isinstance(refused, RuntimeError), refused
                assert await _stored(sessions, session_id) == before
                hook.go_on.set()
                await running
            assert hook.seen == ["failed"]
            monkeypatch.undo()
            assert (await _go_on(other, session_id))[-1].type is EventType.SESSION_COMPLETED
        finally:
            claimed.set()
            hook.go_on.set()
            await recovering.aclose()
            await other.aclose()

    asyncio.run(scenario())


@_released
@_backends
def test_every_entrance_leaves_the_session_alone_while_the_hooks_run(
    run, stores, monkeypatch
) -> None:
    async def scenario() -> None:
        sessions, tasks = stores
        hook = _HeldHook()
        session_id = await _lose_the_hooks(stores, monkeypatch, hook, run=run)
        recovering, other = (_build(sessions, tasks, hook) for _ in range(2))
        task_id = (await other.create_task(TaskCreate(type="job"))).id
        messages = [Message.text("user", "go on")]
        entrances = {
            "resume": lambda: _go_on(other, session_id),
            "dispatch_inline": lambda: _collect(
                other.dispatch_inline(
                    DispatchRequest(session_id=session_id, task_id=task_id, messages=messages)
                )
            ),
            "fork_session": lambda: _collect(
                other.fork_session(ForkSessionRequest(source_session_id=session_id))
            ),
            "interrupt_session": lambda: _collect(
                other.interrupt_session(InterruptSessionRequest(session_id=session_id))
            ),
            "recover_tool_approval": lambda: _collect(
                other.recover_tool_approval(
                    ToolApprovalRecoveryRequest(
                        session_id=session_id,
                        approval_id=hook.approved.approval_id,
                        tool_round_id=hook.approved.tool_round_id,
                        tool_call_id=hook.approved.tool_call_id,
                        outcome=ToolApprovalRecoveryOutcome.COMPLETED,
                        message="recorded outside",
                    )
                )
            ),
            "enqueue_session_message": lambda: other.enqueue_session_message(
                EnqueueSessionMessageRequest(
                    session_id=session_id,
                    idempotency_key="later",
                    content="go on",
                    delivery_mode="next_turn",
                )
            ),
            "close_session": lambda: other.close_session(session_id, reason="done with it"),
        }
        try:
            running = asyncio.create_task(_recover(recovering, session_id, None))
            async with asyncio.timeout(100):
                await hook.started.wait()
                before = await _stored(sessions, session_id)
                for name, enter in entrances.items():
                    [refused] = await asyncio.gather(enter(), return_exceptions=True)
                    assert isinstance(refused, (RuntimeError, ValueError)), (name, refused)
                    assert await _stored(sessions, session_id) == before, name
                # An exact retry of the approval answers with the stored failure.
                replayed = await _collect(other.resolve_tool_approval(hook.approved))
                assert EventType.SESSION_FAILED in {event.type for event in replayed}
                assert await _stored(sessions, session_id) == before
                for skipped in (
                    await _recover(other, session_id, None),
                    await other.abandon_session(session_id),
                ):
                    assert skipped.actions == (IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,)
                await other.recover_abandoned_sessions(
                    inactive_for_seconds=0, abandon_sessions_of_terminal_tasks=True
                )
                assert await _stored(sessions, session_id) == before
                hook.go_on.set()
                await running
            assert hook.seen == ["failed"]
            assert (await _go_on(other, session_id))[-1].type is EventType.SESSION_COMPLETED
        finally:
            hook.go_on.set()
            await recovering.aclose()
            await other.aclose()

    asyncio.run(scenario())

"""A used idempotency key is reported whatever a later send of it is refused for, and
pruning the fork's events neither forgets the key nor leaves half an interaction."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from tests.core.test_fork_controller_host_tool_rule import HostTool
from tests.core.test_fork_controller_lost_answers import FORK, _code, _expired, _resume, _send
from tests.core.test_fork_controller_total_budget import GatedProvider
from tests.core.test_session_fork_overlays import (
    CONTROLLER,
    HOST_AGENT,
    SUBJECT,
    USAGE,
    ScriptedProvider,
    _completed,
    _controller_server,
    _controller_toolset,
    _drain,
    _fork_request,
    _host_app,
    _overlay,
    _run_trunk,
    durable_budget_ledger,
    fork_budget_limit,
)

from cayu import AgentSpec, CayuApp, EventType, ResumeRequest
from cayu.fork_controllers import ForkController, ForkControllerAccess, ForkControllerDenied
from cayu.providers import ModelStreamEvent
from cayu.runtime.application_lifecycle import ApplicationAdmissionsSealed
from cayu.runtime.execution_profiles import (
    ExecutionProfileAdoptionRejected,
    ExecutionProfileMigrationRequired,
    ExecutionProfileMismatchError,
    ExecutionProfileRunSettingsMismatch,
)
from cayu.sessions import InterruptSessionRequest
from cayu.sessions.active_time import active_seconds
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.forks import (
    ForkRefusalReason,
    ForkRefused,
    ForkWorkspaceUnavailable,
    _fork_refused,
)
from cayu.sessions.interactions import INTERACTION_LIFECYCLE_EVENT_TYPES
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.queries import SessionQuery
from cayu.sessions.records import (
    SessionApprovalCheckpointPending,
    SessionInputCheckpointPending,
    SessionStatus,
    SessionStatusConflict,
    SessionToolEffectPending,
    SessionWakeCheckpointPending,
)
from cayu.sessions.recovery import SessionExecutionInProgress
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tasks import InMemoryTaskStore
from cayu.tools import ToolCapabilityCeiling, UserInputTool
from cayu.tools.base import ToolEffect
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy
from cayu.tools.sleep_until import SleepUntilTool

KEY = "turn-1"
_PAUSES = {
    "approval": ("submit_close", {}),
    "answer": ("ask_user", {"question": "Which month?"}),
    "wake": ("sleep_until", {"duration_seconds": 3600}),
}


def _pause(kind: str) -> list[ModelStreamEvent]:
    name, arguments = _PAUSES[kind]
    return [
        ModelStreamEvent.tool_call(id=f"call-{kind}", name=name, arguments=arguments),
        ModelStreamEvent.completed({"finish_reason": "tool_calls", "usage": USAGE}),
    ]


class _Failing(GatedProvider):
    """Raises for a batch that is ``None``."""

    async def stream(self, request):
        if self.batches[len(self.requests)] is None:
            self.requests.append(request)
            raise RuntimeError("The provider is down.")
        async for event in super().stream(request):
            yield event


def _pausing_app(store, provider) -> CayuApp:
    app = CayuApp(
        session_store=store,
        task_store=InMemoryTaskStore(),
        enable_logging=False,
        budget_ledger=durable_budget_ledger(store),
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name=HOST_AGENT, model="fake-model", system_prompt="Close the books."),
        tools=[SleepUntilTool(), UserInputTool(), HostTool("submit_close", ToolEffect.NONE)],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=frozenset({"submit_close"})),
    )
    app.enroll_fork_controller(
        ForkController(
            name=CONTROLLER,
            subjects=(SUBJECT,),
            agents=(HOST_AGENT,),
            allow_model_runs=True,
            fork_budget_limit=fork_budget_limit(),
            host_tools=tuple(name for name, _arguments in _PAUSES.values()),
        )
    )
    return app


async def _forked(app: CayuApp) -> None:
    await _run_trunk(app)
    request = _fork_request(
        tool_capability_ceiling=ToolCapabilityCeiling(
            tool_names=tuple(name for name, _arguments in _PAUSES.values())
        ),
        execution_profile_selection="inherit_parent",
        profile_adoption=None,
        overlay=_overlay(tools=()),
    )
    await _drain(app.fork_controller_access(SUBJECT).fork(request))


def _bare(error_type: type[Exception]) -> Exception:
    error = error_type.__new__(error_type)
    error.changed_component_classes = ()
    return error


# What a resume can be refused with before its stream starts, and errors nobody planned for.
_REFUSALS: tuple[Exception, ...] = (
    ForkControllerDenied("private"),
    _fork_refused(ForkRefusalReason.RESUME_CONTINUES_PENDING_WORK, "private"),
    SessionRunFenced("private"),
    SessionStatusConflict("private"),
    SessionExecutionInProgress("private", SessionStatus.RUNNING),
    SessionApprovalCheckpointPending("private"),
    SessionInputCheckpointPending("private"),
    SessionWakeCheckpointPending("private"),
    SessionToolEffectPending(tool_name="private", tool_call_id="private"),
    _bare(ExecutionProfileMismatchError),
    _bare(ExecutionProfileMigrationRequired),
    _bare(ExecutionProfileRunSettingsMismatch),
    _bare(ExecutionProfileAdoptionRejected),
    ForkWorkspaceUnavailable("private"),
    _expired(),
    ApplicationAdmissionsSealed("private"),
    KeyError("private"),
    ValueError("private"),
    RuntimeError("private"),
    NotImplementedError("private"),
    PermissionError("private"),
    TimeoutError("private"),
    ExceptionGroup("private", [RuntimeError("private")]),
)


@pytest.mark.parametrize(
    "outcome", ["running", "completed", "failed", "approval", "answer", "wake", "closed"]
)
def test_every_refusal_says_that_the_key_was_used_meanwhile(monkeypatch, outcome: str) -> None:
    """Each send passes the first lookup; the other send is admitted before the refusal."""

    turn: Any = {
        "running": _completed("on it"),
        "completed": _completed("done"),
        "failed": None,
        "closed": _pause("answer"),
    }
    batch = turn[outcome] if outcome in turn else _pause(outcome)

    async def scenario() -> None:
        store = InMemorySessionStore()
        provider = _Failing(
            [_completed("closed"), batch, _completed("a second run")],
            hold=1 if outcome == "running" else -1,
        )
        app = _pausing_app(store, provider)
        await _forked(app)
        server = _controller_server(app)
        look_up = ForkControllerAccess._refuse_admitted_resume
        others: list[asyncio.Task] = []

        async def the_other_send() -> None:
            if others:
                return
            others.append(asyncio.create_task(_send(server, KEY)))
            if outcome == "running":
                await asyncio.wait_for(provider.holding.wait(), 30)
                return
            assert (await others[0]).status_code == 200
            if outcome == "closed":
                await app.close_session(FORK, reason="Nobody will answer.")

        async def late_send():
            async def passed(_self, _session_id, _event_id) -> None:
                monkeypatch.setattr(ForkControllerAccess, "_refuse_admitted_resume", look_up)
                await the_other_send()

            monkeypatch.setattr(ForkControllerAccess, "_refuse_admitted_resume", passed)
            return await _send(server, KEY)

        # What the store itself refuses the late send with.
        assert _code(await late_send()) == "resume_already_admitted"
        expected = {
            "running": SessionStatus.RUNNING,
            "completed": SessionStatus.COMPLETED,
            "failed": SessionStatus.FAILED,
            "closed": SessionStatus.FAILED,
        }.get(outcome, SessionStatus.INTERRUPTED)
        assert (await store.load(FORK)).status is expected

        for error in _REFUSALS:

            async def refuses(_request, error=error):
                raise error
                yield

            with monkeypatch.context() as patched:
                patched.setattr(app, "resume", refuses)
                assert _code(await late_send()) == "resume_already_admitted", repr(error)
        assert len(provider.requests) == 2
        provider.release.set()
        await others[0]

    asyncio.run(scenario())


def test_an_unread_key_is_never_answered_as_a_refusal(monkeypatch) -> None:
    async def scenario() -> None:
        app = _pausing_app(InMemorySessionStore(), ScriptedProvider([_completed("closed")]))
        await _forked(app)
        access = app.fork_controller_access(SUBJECT)
        refusal: BaseException = SessionWakeCheckpointPending("waits")
        look_ups = 0

        async def resume(_request):
            raise refusal
            yield

        async def look_up(_self, _session_id, _event_id) -> None:
            nonlocal look_ups
            look_ups += 1
            if look_ups > 1:
                raise ConnectionError("The store is away.")

        monkeypatch.setattr(app, "resume", resume)
        monkeypatch.setattr(ForkControllerAccess, "_refuse_admitted_resume", look_up)
        request = ResumeRequest(**_resume())
        with pytest.raises(ExceptionGroup) as failed:
            await _drain(access.resume(request, idempotency_key=KEY))
        assert [type(error) for error in failed.value.exceptions] == [
            SessionWakeCheckpointPending,
            ConnectionError,
        ]
        # A cancellation answers nobody, so it is neither replaced nor held up.
        look_ups, refusal = 0, asyncio.CancelledError()
        with pytest.raises(asyncio.CancelledError):
            await _drain(access.resume(request, idempotency_key=KEY))
        assert look_ups == 1

    asyncio.run(scenario())


# Each turn of the fork, and whether it carries a key. "open" is a turn whose worker was
# lost right after its admission; "interrupted" was stopped while it waited for its model.
_SEQUENCES = {
    "completed": [("completed", True)],
    "failed": [("failed", True)],
    "interrupted": [("interrupted", True)],
    "open": [("open", True)],
    "paused, then closed": [("closed", True)],
    "two keys": [("failed", True), ("failed", True)],
    "key, then none": [("failed", True), ("failed", False)],
    "key, then open": [("failed", True), ("open", False)],
}
# A committed model step leaves a receipt, which keeps every event of its session.
_KEPT_WHOLE = ("completed", "paused, then closed")


def _snapshot(live, path) -> None:
    with closing(sqlite3.connect(live)) as source, closing(sqlite3.connect(path)) as copy:
        source.backup(copy)


async def _lifecycle(store) -> dict[str, list[EventType]]:
    records = await store.query_events(
        EventQuery(session_id=FORK, event_types=INTERACTION_LIFECYCLE_EVENT_TYPES, limit=5000)
    )
    turns: dict[str, list[EventType]] = {}
    for record in records:
        turns.setdefault(record.event.interaction_id, []).append(record.event.type)
    return turns


@pytest.mark.parametrize("sequence", _SEQUENCES)
def test_pruning_treats_a_keyed_turn_as_any_other_and_keeps_its_key(
    tmp_path, sequence: str
) -> None:
    turns = _SEQUENCES[sequence]

    async def recorded(name: str, *, keyed: bool):
        path = tmp_path / f"{name}.db"
        store = SQLiteSessionStore(tmp_path / f"{name}-live.db")
        batches = {
            "completed": _completed("done"),
            "closed": _pause("answer"),
            "interrupted": _completed("never finished"),
        }
        hold = next((i for i, (kind, _) in enumerate(turns, 1) if kind == "interrupted"), -1)
        provider = _Failing(
            [_completed("closed"), *(batches.get(kind) for kind, _ in turns)], hold=hold
        )
        app = _pausing_app(store, provider)

        async def stop_the_request() -> None:
            # A run that is still starting may or may not write its next event before the
            # stop cancels it. One that waits for its model has written them all.
            await provider.holding.wait()
            await _drain(app.interrupt_session(InterruptSessionRequest(session_id=FORK)))

        await _forked(app)
        access = app.fork_controller_access(SUBJECT)
        for number, (kind, has_key) in enumerate(turns):
            key = f"turn-{number}" if keyed and has_key else None
            stopping: list[asyncio.Task] = []
            async for event in access.resume(ResumeRequest(**_resume()), idempotency_key=key):
                if event.type is not EventType.INTERACTION_STARTED:
                    continue
                if kind == "open":
                    _snapshot(tmp_path / f"{name}-live.db", path)
                elif kind == "interrupted":
                    stopping.append(asyncio.create_task(stop_the_request()))
            await asyncio.gather(*stopping)
            if kind == "closed":
                await app.close_session(FORK, reason="Nobody will answer.")
        await store.close()
        if not path.exists():
            _snapshot(tmp_path / f"{name}-live.db", path)
        reopened = SQLiteSessionStore(path)
        records = await reopened.query_events(EventQuery(session_id=FORK, limit=5000))
        await reopened.close()
        return path, records

    async def types_left(store, records, position: int) -> list[EventType]:
        cutoff = records[position].event.timestamp + timedelta(microseconds=1)
        await store.prune_events(before=cutoff, session_id=FORK)
        left = await store.query_events(EventQuery(session_id=FORK, limit=5000))
        return [record.event.type for record in left]

    async def scenario() -> None:
        keyed_path, keyed = await recorded("keyed", keyed=True)
        plain_path, plain = await recorded("plain", keyed=False)
        assert [r.event.type for r in keyed] == [r.event.type for r in plain]
        store, unkeyed = SQLiteSessionStore(keyed_path), SQLiteSessionStore(plain_path)
        server = _controller_server(_pausing_app(store, ScriptedProvider([])))
        before = await _lifecycle(store)
        epoch = (await store.load(FORK)).run_epoch
        left: list[EventType] = []
        # The cutoff moves over the log one event at a time.
        for position in range(len(keyed)):
            left = await types_left(store, keyed, position)
            assert left == await types_left(unkeyed, plain, position), position
            # A turn that is still there reads as it did, by its newest event.
            after = await _lifecycle(store)
            assert all(before[turn][-1] == events[-1] for turn, events in after.items())
            await active_seconds(store, SessionQuery())
            for number, (_kind, has_key) in enumerate(turns):
                if has_key:
                    answer = await _send(server, f"turn-{number}")
                    assert _code(answer) == "resume_already_admitted", position
        assert (await store.load(FORK)).run_epoch == epoch
        assert (len(left) < len(keyed)) is (sequence not in _KEPT_WHOLE)
        await store.close()
        await unkeyed.close()

    asyncio.run(scenario())


def test_a_key_pruned_after_the_lookup_still_admits_no_second_run(tmp_path, monkeypatch) -> None:
    async def scenario() -> None:
        store = SQLiteSessionStore(tmp_path / "sessions.db")
        toolset, _server = _controller_toolset()
        provider = _Failing([_completed("closed"), None, _completed("a second run")], hold=-1)
        app, _journal = _host_app(store, provider, toolset=toolset)
        await _run_trunk(app)
        await _drain(app.fork_controller_access(SUBJECT).fork(_fork_request()))
        access = app.fork_controller_access(SUBJECT)
        request = ResumeRequest(**_resume())
        resume = app.resume

        async def overtaken(late_request):
            monkeypatch.setattr(app, "resume", resume)
            await _drain(access.resume(request, idempotency_key=KEY))
            assert await store.prune_events(before=datetime.now(UTC) + timedelta(days=1))
            assert not await _lifecycle(store)
            async for event in resume(late_request):
                yield event

        monkeypatch.setattr(app, "resume", overtaken)
        with pytest.raises(ForkRefused) as refused:
            await _drain(access.resume(request, idempotency_key=KEY))
        assert refused.value.reason is ForkRefusalReason.RESUME_ALREADY_ADMITTED
        assert len(provider.requests) == 2
        await store.close()

    asyncio.run(scenario())

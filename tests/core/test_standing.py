"""Focused tests for standing-agent registration, ordering, deferral, and observers."""

from __future__ import annotations

import asyncio
import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from cayu import AgentSpec, CayuApp, Message, RunRequest, Tool, ToolContext, ToolResult, ToolSpec
from cayu._resource_access_errors import ResourceAccessDenied
from cayu.collaboration.access import CollaborationAccessContext
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.resource_access import ResourceAccessPolicy, admit_access, execution_access
from cayu.runtime._settled_delivery import _SettledDeliveryUncertain
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import (
    InMemorySessionStore,
    InterruptSessionRequest,
    SessionRunFenced,
    SessionStatus,
)
from cayu.sessions._access_rules import SessionAccessRule, SessionAccessScope
from cayu.sessions.records import PendingActionKind
from cayu.sessions.turns import TurnRequest, send_turn
from cayu.standing import (
    StandingAgent,
    StandingDeliveryError,
    StandingEventOutcome,
    StandingEventStatus,
    StandingInputError,
    StandingScope,
    StandingSessionConflictError,
    _prepare_pin,
    _validate_live,
    register_standing_agent,
    standing_concurrency_key,
    standing_event_key,
    standing_session_id,
    standing_task_id,
)
from cayu.storage import SQLiteSessionStore
from cayu.storage.task_steps_sqlite import SQLiteTaskStepStore
from cayu.storage.tasks_sqlite import SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStepStore,
    InMemoryTaskStore,
    TaskCreationConflict,
    TaskStatus,
    run_task_worker,
    task_steps,
)
from cayu.tasks import creation as task_creation
from cayu.tasks._managed_delivery import (
    _delivery_step_name,
    _managed_delivery_task_input,
    _ManagedDeliveryScope,
    _ManagedDeliveryStatus,
    _run_managed_text_delivery,
    _TaskStepDeliveryOwner,
)
from cayu.tasks.store import TaskStore
from cayu.tasks.worker import TaskDeferred
from cayu.tools import (
    SleepUntilTool,
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyResult,
    UserInputTool,
)


class _Clock:
    def __init__(self, start: datetime | None = None) -> None:
        self.now = (start or datetime.now(UTC)).replace(microsecond=0)

    def advance(self, seconds: float) -> None:
        self.now += timedelta(seconds=seconds)


class _ApprovePolicy(ToolPolicy):
    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:standing:approval", behavior_version="1", implementation_version="1"
        )

    async def authorize(self, request: Any) -> ToolPolicyResult:
        return ToolPolicyResult(decision=ToolPolicyDecision.REQUIRE_APPROVAL, reason="approval")


class _DangerousTool(Tool):
    def __init__(self, on_run: Any = None) -> None:
        self._on_run = on_run
        self.spec = ToolSpec(
            name="dangerous",
            description="Test tool.",
            input_schema={"type": "object", "properties": {}, "additionalProperties": False},
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name="tests:standing:tool", behavior_version="1", implementation_version="1"
            ),
        )
        super().__init__()

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        if self._on_run is not None:
            await self._on_run(ctx)
        return ToolResult(content="ran")


class _ScopedPolicy(ResourceAccessPolicy):
    authority = "auth-standing"

    def __init__(self) -> None:
        rules = (SessionAccessRule(allow_all=True),)
        self._full = SessionAccessScope(
            read=rules, inspect_state=rules, create=rules, execute=rules, modify=rules
        )
        self.grant_denied = self._full

    async def resolve(self, subject: str) -> SessionAccessScope:
        if subject == "tenant-a":
            return self._full
        if subject == "tenant-b":
            return self.grant_denied
        return SessionAccessScope()


def _text(text: str) -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.text_delta(text),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    ]


def _tool_call(name: str, arguments: dict[str, Any], call_id: str) -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.tool_call(name=name, arguments=arguments, id=call_id),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def _last_user_text(req: Any) -> str:
    return "".join(getattr(p, "text", "") for p in req.messages[-1].content)


def _scope(s: str = "1") -> StandingScope:
    return StandingScope(f"tasks-{s}", f"sessions-{s}", f"caller-{s}", f"access-{s}")


def _mscope(scope: StandingScope) -> _ManagedDeliveryScope:
    return _ManagedDeliveryScope(
        scope.task_store_namespace,
        scope.session_store_namespace,
        scope.caller_scope,
        scope.access_scope,
    )


def _stores(backend: str, tmp_path: Path, clock: _Clock):
    if backend == "memory":
        return (
            InMemorySessionStore(),
            InMemoryTaskStore(clock=lambda: clock.now, ownership_clock=lambda: clock.now),
            InMemoryTaskStepStore(),
        )
    db = tmp_path / "standing.db"
    return (
        SQLiteSessionStore(db),
        SQLiteTaskStore(db, clock=lambda: clock.now, ownership_clock=lambda: clock.now),
        SQLiteTaskStepStore(db),
    )


def _app(
    sstore,
    tstore,
    pstore,
    provider: ScriptedModelProvider,
    *,
    tools: list[Tool] | None = None,
    tool_policy: ToolPolicy | None = None,
    resource_access_policy: ResourceAccessPolicy | None = None,
) -> CayuApp:
    app = CayuApp(
        session_store=sstore,
        task_store=tstore,
        task_step_store=pstore,
        resource_access_policy=resource_access_policy,
        enable_logging=False,
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="triage", model="scripted-model"), tools=tools, tool_policy=tool_policy
    )
    return app


def test_scope_derivation_validation_and_idempotent_enqueue() -> None:
    scope = StandingScope("a", "b", "c", "d")
    sid = standing_session_id(scope, "triage", "example/widgets/issues/7")
    assert sid == standing_session_id(scope, "triage", "example/widgets/issues/7")
    for alt in (
        StandingScope("x", "b", "c", "d"),
        StandingScope("a", "x", "c", "d"),
        StandingScope("a", "b", "x", "d"),
        StandingScope("a", "b", "c", "x"),
    ):
        assert sid != standing_session_id(alt, "triage", "example/widgets/issues/7")
    assert standing_concurrency_key(scope, "triage", "t1") != standing_concurrency_key(
        scope, "triage", "t2"
    )
    assert standing_task_id(scope, "triage", "e1") != standing_task_id(scope, "triage", "e2")
    assert standing_event_key(scope, "triage", "e1") != standing_event_key(scope, "triage", "e2")

    with pytest.raises(StandingInputError):
        StandingScope(" ", "b", "c", "d")
    for bad in (True, False, 0, -1.0, float("inf"), float("nan"), 1e100):
        app = _app(
            InMemorySessionStore(),
            InMemoryTaskStore(),
            InMemoryTaskStepStore(),
            ScriptedModelProvider([]),
        )
        with pytest.raises(StandingInputError):
            register_standing_agent(app, "triage", scope=scope, defer_seconds=bad)  # type: ignore[arg-type]

    async def scenario() -> None:
        app = _app(
            InMemorySessionStore(),
            InMemoryTaskStore(),
            InMemoryTaskStepStore(),
            ScriptedModelProvider([]),
        )
        async with app:
            standing = register_standing_agent(app, "triage", scope=scope, defer_seconds=5)
            first = await standing.enqueue(app, thread_key="th-1", event_id="ev-1", text="hello")
            repeat = await standing.enqueue(app, thread_key="th-1", event_id="ev-1", text="hello")
            assert first.id == repeat.id == standing.task_id("ev-1")
            assert first.restartable is True
            assert first.concurrency_key == standing.concurrency_key("th-1")
            with pytest.raises(TaskCreationConflict):
                await standing.enqueue(app, thread_key="th-1", event_id="ev-1", text="changed")
            with pytest.raises(TaskCreationConflict):
                await standing.enqueue(app, thread_key="th-2", event_id="ev-1", text="hello")

    asyncio.run(scenario())


def test_rejects_participant_context_before_registration() -> None:
    async def scenario() -> None:
        tstore = InMemoryTaskStore()
        app = _app(
            InMemorySessionStore(), tstore, InMemoryTaskStepStore(), ScriptedModelProvider([])
        )
        async with app:
            with pytest.raises(StandingInputError, match="participant context"):
                register_standing_agent(
                    app,
                    "triage",
                    scope=_scope("ctx"),
                    defer_seconds=5,
                    task_type_name="cayu.standing.rejected",
                    context=CollaborationAccessContext(principal="operator"),
                )
            assert all(spec.name != "cayu.standing.rejected" for spec in app.list_task_types())
            assert await tstore.list_tasks() == []

    asyncio.run(scenario())


def test_observer_failures_do_not_change_disposition_and_preserve_cancellation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def scenario() -> None:
        clock = _Clock()
        sstore, tstore, pstore = _stores("memory", Path("."), clock)
        provider = ScriptedModelProvider(
            [_text("r1"), _text("r2"), _tool_call("ask_user", {"question": "Which?"}, "c1")]
        )
        seen: list[StandingEventStatus] = []

        def sync_boom(out: StandingEventOutcome) -> Any:
            seen.append(out.status)
            if out.event_id == "ev-1":
                raise RuntimeError("secret-sync-leak")
            if out.event_id == "ev-3":

                async def async_boom() -> None:
                    raise RuntimeError("secret-async-leak")

                return async_boom()
            return None

        app = _app(sstore, tstore, pstore, provider, tools=[UserInputTool()])
        async with app:
            standing = register_standing_agent(
                app, "triage", scope=_scope("obs"), defer_seconds=7, on_outcome=sync_boom
            )
            e1 = await standing.enqueue(app, thread_key="th", event_id="ev-1", text="secret-text-1")
            clock.advance(1)
            e2 = await standing.enqueue(app, thread_key="th", event_id="ev-2", text="secret-text-2")
            clock.advance(1)
            e3 = await standing.enqueue(app, thread_key="th", event_id="ev-3", text="secret-text-3")

            with caplog.at_level(logging.WARNING, logger="cayu.standing"):
                assert (
                    await run_task_worker(
                        app,
                        tstore,
                        standing.handler,
                        worker_id="w1",
                        query=standing.query,
                        max_tasks=3,
                    )
                    == 3
                )
            d1, d2, d3 = (
                await tstore.load_task(e1.id),
                await tstore.load_task(e2.id),
                await tstore.load_task(e3.id),
            )
            assert d1 is not None and d1.status is TaskStatus.COMPLETED and d1.result is not None
            assert d2 is not None and d2.status is TaskStatus.COMPLETED and d2.result is not None
            assert d3 is not None and d3.status is TaskStatus.PENDING
            assert d3.available_at == clock.now + timedelta(seconds=7) and d3.error is None
            assert seen == [
                StandingEventStatus.COMPLETED,
                StandingEventStatus.COMPLETED,
                StandingEventStatus.ADMITTED,
            ]
            assert "RuntimeError" in caplog.text
            for leaked in (
                "secret-sync-leak",
                "secret-async-leak",
                "secret-text-1",
                "secret-text-3",
            ):
                assert leaked not in caplog.text

            # CancelledError from observer must propagate (not swallowed).
            async def cancel_obs(_out: StandingEventOutcome) -> None:
                raise asyncio.CancelledError()

            cancel_standing = register_standing_agent(
                app, "triage", scope=_scope("cancel"), defer_seconds=5, on_outcome=cancel_obs
            )
            c_task = await cancel_standing.enqueue(
                app, thread_key="th-c", event_id="ev-c1", text="c"
            )
            claimed = await tstore.claim_task("w-c", query=cancel_standing.query)
            assert claimed is not None and claimed.id == c_task.id
            with pytest.raises(asyncio.CancelledError):
                await cancel_standing.handler(app, claimed, "w-c")

    asyncio.run(scenario())


def test_initial_claim_check_uses_task_store_lease_clock() -> None:
    async def scenario() -> None:
        # Ownership clock is 10 minutes behind wall clock; 300s lease is expired vs wall UTC
        # but live on task_store.lease_clock().
        offset_clock = _Clock(datetime.now(UTC) - timedelta(minutes=10))
        sstore = InMemorySessionStore()
        tstore = InMemoryTaskStore(
            clock=lambda: offset_clock.now, ownership_clock=lambda: offset_clock.now
        )
        pstore = InMemoryTaskStepStore()
        app = _app(sstore, tstore, pstore, ScriptedModelProvider([]))
        async with app:
            standing = register_standing_agent(
                app, "triage", scope=_scope("clock"), defer_seconds=5
            )
            e1 = await standing.enqueue(app, thread_key="th", event_id="ev-1", text="one")
            offset_clock.advance(1)
            e2 = await standing.enqueue(app, thread_key="th", event_id="ev-2", text="two")
            c1 = await tstore.claim_task("pre", query=standing.query)
            assert c1 is not None and c1.id == e1.id
            await tstore.release_task(
                c1.id, "pre", claim_generation=c1.claim_generation, defer_seconds=30
            )
            c2 = await tstore.claim_task("w1", query=standing.query, lease_seconds=300)
            assert c2 is not None and c2.id == e2.id
            assert c2.lease_expires_at is not None and c2.lease_expires_at < datetime.now(UTC)
            # Live on task_store.lease_clock() -> passes initial check and defers cleanly.
            res = await standing.handler(app, c2, "w1")
            assert isinstance(res, TaskDeferred) and res.delay_seconds == 5.0
            # Advance ownership_clock past lease expiry -> rejected cleanly.
            offset_clock.advance(305)
            with pytest.raises(StandingDeliveryError, match="live task claim"):
                await standing.handler(app, c2, "w1")

    asyncio.run(scenario())


async def _work_once(
    app: CayuApp, store: TaskStore, standing: StandingAgent, worker_id: str
) -> None:
    assert (
        await run_task_worker(
            app, store, standing.handler, worker_id=worker_id, query=standing.query, max_tasks=1
        )
        == 1
    )


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_fifo_delayed_predecessor_barrier_and_parallel_threads(
    backend: str, tmp_path: Path
) -> None:
    async def scenario() -> None:
        clock = _Clock()
        sstore, tstore, pstore = _stores(backend, tmp_path, clock)
        seen: list[str] = []

        def respond(req: Any) -> list[ModelStreamEvent]:
            last = _last_user_text(req)
            seen.append(last)
            return _text(f"ack:{last}")

        outcomes: list[StandingEventOutcome] = []
        app = _app(sstore, tstore, pstore, ScriptedModelProvider(response_factory=respond))
        async with app:
            standing = register_standing_agent(
                app, "triage", scope=_scope(backend), defer_seconds=10, on_outcome=outcomes.append
            )
            t1 = await standing.enqueue(app, thread_key="thread-a", event_id="ev-1", text="first-a")
            clock.advance(1)
            t2 = await standing.enqueue(
                app, thread_key="thread-a", event_id="ev-2", text="second-a"
            )
            clock.advance(1)
            t3 = await standing.enqueue(app, thread_key="thread-b", event_id="ev-3", text="only-b")

            c1 = await tstore.claim_task("pre", query=standing.query)
            assert c1 is not None and c1.id == t1.id
            await tstore.release_task(
                c1.id, "pre", claim_generation=c1.claim_generation, defer_seconds=30
            )
            assert (
                await run_task_worker(
                    app, tstore, standing.handler, worker_id="w1", query=standing.query, max_tasks=2
                )
                == 2
            )
            t2_after, t3_after = await tstore.load_task(t2.id), await tstore.load_task(t3.id)
            assert t2_after is not None and t2_after.status is TaskStatus.PENDING
            assert t2_after.available_at == clock.now + timedelta(seconds=10)
            assert await pstore.list_steps(t2.id) == []
            assert t3_after is not None and t3_after.status is TaskStatus.COMPLETED
            assert seen == ["only-b"]

            clock.advance(35)
            # Both are ready, but the follower's shorter deferral expired first.
            await _work_once(app, tstore, standing, "w1")
            waiting = await tstore.load_task(t2.id)
            assert waiting and waiting.status is TaskStatus.PENDING
            assert waiting.available_at == clock.now + timedelta(seconds=standing.defer_seconds)
            assert outcomes[-1].event_id == "ev-2"
            assert outcomes[-1].status is StandingEventStatus.DEFERRED
            assert await pstore.list_steps(t2.id) == []
            assert seen == ["only-b"]

            await _work_once(app, tstore, standing, "w1")
            assert seen == ["only-b", "first-a"]
            assert await tstore.claim_task("early", query=standing.query) is None
            clock.advance(standing.defer_seconds)
            await _work_once(app, tstore, standing, "w1")
            d1, d2 = await tstore.load_task(t1.id), await tstore.load_task(t2.id)
            assert d1 is not None and d1.status is TaskStatus.COMPLETED
            assert d2 is not None and d2.status is TaskStatus.COMPLETED
            assert d1.result["kind"] == "first" and d1.result["admitted_run_epoch"] == 1
            assert d1.result["released_run_epoch"] == 2
            assert d2.result["kind"] == "settled" and d2.result["admitted_run_epoch"] == 3
            assert d2.result["released_run_epoch"] == 4
            assert seen == ["only-b", "first-a", "second-a"]
            assert all("second-a" not in str(s.result) for s in await pstore.list_steps(t2.id))
            assert any(o.status is StandingEventStatus.DEFERRED for o in outcomes)

    asyncio.run(scenario())


def test_fifo_tie_break_multipage_scan_and_fail_closed_if_disappeared() -> None:
    async def scenario() -> None:
        clock = _Clock()
        sstore, tstore, pstore = _stores("memory", Path("."), clock)
        app = _app(
            sstore, tstore, pstore, ScriptedModelProvider(response_factory=lambda _: _text("ok"))
        )
        async with app:
            standing = register_standing_agent(app, "triage", scope=_scope("page"), defer_seconds=5)
            for i in range(105):
                await standing.enqueue(
                    app, thread_key=f"other-{i}", event_id=f"other-{i}", text="x"
                )
            a = await standing.enqueue(app, thread_key="th", event_id="ev-alpha", text="one")
            b = await standing.enqueue(app, thread_key="th", event_id="ev-beta", text="two")
            same_ts = max(a.created_at, b.created_at)
            tstore._tasks[a.id] = a.model_copy(update={"created_at": same_ts})
            tstore._tasks[b.id] = b.model_copy(update={"created_at": same_ts})
            first, second = tstore._tasks[a.id], tstore._tasks[b.id]
            if first.id > second.id:
                first, second = second, first

            tstore._tasks[second.id] = second.model_copy(
                update={
                    "status": TaskStatus.CLAIMED,
                    "worker_id": "w-direct",
                    "claim_generation": 1,
                    "lease_expires_at": clock.now + timedelta(minutes=5),
                }
            )
            res = await standing.handler(app, tstore._tasks[second.id], "w-direct")
            assert isinstance(res, TaskDeferred) and res.delay_seconds == 5.0

            tstore._tasks[first.id] = first.model_copy(
                update={
                    "status": TaskStatus.CLAIMED,
                    "worker_id": "w-first",
                    "claim_generation": 1,
                    "lease_expires_at": clock.now + timedelta(minutes=5),
                }
            )
            ghost, orig_list = tstore._tasks[first.id], tstore.list_tasks

            async def drop_ghost(query=None):
                return [t for t in await orig_list(query) if t.id != ghost.id]

            tstore.list_tasks = drop_ghost  # type: ignore[method-assign]
            with pytest.raises(StandingDeliveryError, match="disappeared"):
                await standing.handler(app, ghost, "w-first")

    asyncio.run(scenario())


@pytest.mark.parametrize("variant", ["unsubmitted_pin", "elected_prefix"])
def test_late_lower_key_both_variants_deliver_once(
    variant: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def scenario() -> None:
        clock = _Clock()
        sstore, tstore, pstore = _stores("sqlite", tmp_path, clock)
        seen: list[str] = []

        class _FrozenDatetime(datetime):
            @classmethod
            def now(cls, tz=None):
                return clock.now if tz is None else clock.now.astimezone(tz)

        monkeypatch.setattr(task_creation, "datetime", _FrozenDatetime)

        def respond(req: Any) -> list[ModelStreamEvent]:
            txt = _last_user_text(req)
            seen.append(txt)
            return _text(f"ack:{txt}")

        app = _app(sstore, tstore, pstore, ScriptedModelProvider(response_factory=respond))
        async with app:
            standing = register_standing_agent(
                app, "triage", scope=_scope(variant), defer_seconds=10
            )
            # Pick deterministic event IDs where low_id has a strictly lower task_id than high_id.
            id_a, id_b = "ev-ord-a", "ev-ord-b"
            low_ev, high_ev = (
                (id_a, id_b) if standing.task_id(id_a) < standing.task_id(id_b) else (id_b, id_a)
            )
            high = await standing.enqueue(app, thread_key="th", event_id=high_ev, text="high")
            ch = await tstore.claim_task("w1", query=standing.query)
            assert ch is not None and ch.id == high.id
            ms = _mscope(standing.scope)
            ev_h = _validate_live(
                ch, ch, "w1", standing.scope, "triage", standing.task_type.name, clock.now
            )
            pin_h, rsn = await _prepare_pin(
                app, tstore, pstore, ch, "w1", ev_h, standing.scope, ms, standing.task_type.name
            )
            assert rsn is None and pin_h is not None
            if variant == "elected_prefix":
                # H elects & delivers before worker loss (complete_managed_task not yet called).
                delivered = await _run_managed_text_delivery(
                    app,
                    tstore,
                    ch,
                    "w1",
                    scope=ms,
                    delivery_input=_managed_delivery_task_input(
                        event_key=ev_h["event_key"], pin=pin_h, scope=ms
                    ),
                )
                assert delivered.status is _ManagedDeliveryStatus.COMPLETED and seen == ["high"]
                await tstore.release_task(
                    ch.id, "w1", claim_generation=ch.claim_generation, defer_seconds=30
                )
            else:
                await tstore.release_task(ch.id, "w1", claim_generation=ch.claim_generation)

            # Enqueue late lower-key L with identical created_at via frozen creation clock.
            low = await standing.enqueue(app, thread_key="th", event_id=low_ev, text="low")
            assert low.id < high.id and low.created_at == high.created_at

            if variant == "unsubmitted_pin":
                # Delay L so H is claimed first: H must NOT jump ahead of unresolved L.
                saved_pin = await pstore.list_steps(high.id)
                cl = await tstore.claim_task("pre", query=standing.query)
                assert cl is not None and cl.id == low.id
                await tstore.release_task(
                    cl.id, "pre", claim_generation=cl.claim_generation, defer_seconds=30
                )
                assert (
                    await run_task_worker(
                        app,
                        tstore,
                        standing.handler,
                        worker_id="w2",
                        query=standing.query,
                        max_tasks=1,
                    )
                    == 1
                )
                h_mid = await tstore.load_task(high.id)
                assert h_mid is not None and h_mid.status is TaskStatus.PENDING and seen == []
                assert h_mid.available_at == clock.now + timedelta(seconds=standing.defer_seconds)
                clock.advance(35)
                # H became ready before L. Its unsubmitted pin still cannot authorize a send.
                await _work_once(app, tstore, standing, "w2")
                waiting = await tstore.load_task(high.id)
                assert waiting and waiting.status is TaskStatus.PENDING
                assert waiting.available_at == clock.now + timedelta(seconds=standing.defer_seconds)
                assert await pstore.list_steps(high.id) == saved_pin
                assert seen == []

                await _work_once(app, tstore, standing, "w2")
                assert seen == ["low"]
                assert await tstore.claim_task("early", query=standing.query) is None
                clock.advance(standing.defer_seconds)
                await _work_once(app, tstore, standing, "w2")
                dl, dh = await tstore.load_task(low.id), await tstore.load_task(high.id)
                assert dl is not None and dl.status is TaskStatus.COMPLETED
                assert dh is not None and dh.status is TaskStatus.COMPLETED
                assert dl.result["session_instance_id"] == dh.result["session_instance_id"]
                assert dl.result["released_run_epoch"] == 2 and dh.result["released_run_epoch"] == 4
                assert seen == ["low", "high"]
            else:
                # L is claimed first while elected H is delayed -> L must wait behind elected H.
                assert (
                    await run_task_worker(
                        app,
                        tstore,
                        standing.handler,
                        worker_id="w2",
                        query=standing.query,
                        max_tasks=1,
                    )
                    == 1
                )
                l_mid = await tstore.load_task(low.id)
                assert l_mid is not None and l_mid.status is TaskStatus.PENDING and seen == ["high"]
                # Advance so H replays from its elected g1 pin (0 extra send), then L resumes at epoch 2.
                clock.advance(35)
                assert (
                    await run_task_worker(
                        app,
                        tstore,
                        standing.handler,
                        worker_id="w2",
                        query=standing.query,
                        max_tasks=2,
                    )
                    == 2
                )
                clock.advance(15)
                assert (
                    await run_task_worker(
                        app,
                        tstore,
                        standing.handler,
                        worker_id="w2",
                        query=standing.query,
                        max_tasks=1,
                    )
                    == 1
                )
                dh, dl = await tstore.load_task(high.id), await tstore.load_task(low.id)
                assert dh is not None and dh.status is TaskStatus.COMPLETED
                assert dl is not None and dl.status is TaskStatus.COMPLETED
                assert dh.result["session_instance_id"] == dl.result["session_instance_id"]
                assert dh.result["released_run_epoch"] == 2 and dl.result["released_run_epoch"] == 4
                assert seen == ["high", "low"]

    asyncio.run(scenario())


def test_non_appropriation_and_session_replacement_conflict() -> None:
    async def scenario() -> None:
        clock = _Clock()
        sstore, tstore, pstore = _stores("memory", Path("."), clock)
        app = _app(
            sstore, tstore, pstore, ScriptedModelProvider(response_factory=lambda _: _text("hi"))
        )
        async with app:
            standing = register_standing_agent(app, "triage", scope=_scope("occ"), defer_seconds=5)
            occupied_sid = standing.session_id("occupied")
            async for _ in app.run(
                RunRequest(
                    agent_name="triage",
                    session_id=occupied_sid,
                    messages=[Message.text("user", "preexisting")],
                )
            ):
                pass
            before = (await sstore.load_sessions([occupied_sid]))[occupied_sid]
            t1 = await standing.enqueue(app, thread_key="occupied", event_id="ev-1", text="new")
            c1 = await tstore.claim_task("w1", query=standing.query)
            assert c1 is not None and c1.id == t1.id
            with pytest.raises(StandingSessionConflictError):
                await standing.handler(app, c1, "w1")
            assert (await sstore.load_sessions([occupied_sid]))[
                occupied_sid
            ].run_epoch == before.run_epoch

            t2 = await standing.enqueue(app, thread_key="clean", event_id="ev-2", text="start")
            await tstore.cancel_task(t1.id)
            assert (
                await run_task_worker(
                    app, tstore, standing.handler, worker_id="w1", query=standing.query, max_tasks=1
                )
                == 1
            )
            assert (await tstore.load_task(t2.id)).status is TaskStatus.COMPLETED  # type: ignore[union-attr]
            await sstore.delete_session(standing.session_id("clean"))
            t3 = await standing.enqueue(app, thread_key="clean", event_id="ev-3", text="next")
            c3 = await tstore.claim_task("w1", query=standing.query)
            assert c3 is not None and c3.id == t3.id
            with pytest.raises(StandingSessionConflictError):
                await standing.handler(app, c3, "w1")

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "blocker", ["user_input", "tool_approval", "wake", "external_interrupt", "running"]
)
def test_scoped_pending_actions_distinguish_waits_and_external_interruption(blocker: str) -> None:
    async def scenario() -> None:
        clock = _Clock()
        policy_ra = _ScopedPolicy()
        sstore, tstore, pstore = _stores("memory", Path("."), clock)
        responses = [_text("ok")]
        tools: list[Tool] = []
        tool_policy: ToolPolicy | None = None
        entered = asyncio.Event()

        async def wait_for_cancel(_ctx: ToolContext) -> None:
            entered.set()
            await asyncio.Event().wait()

        if blocker == "user_input":
            tools.append(UserInputTool())
            responses.append(_tool_call("ask_user", {"question": "Env?"}, "c-ask"))
        elif blocker == "tool_approval":
            tools.append(_DangerousTool())
            tool_policy = _ApprovePolicy()
            responses.append(_tool_call("dangerous", {}, "c-app"))
        elif blocker == "wake":
            tools.append(SleepUntilTool())
            responses.append(_tool_call("sleep_until", {"duration_seconds": 60}, "c-wake"))
        elif blocker == "external_interrupt":
            tools.append(_DangerousTool(on_run=wait_for_cancel))
            responses.append(_tool_call("dangerous", {}, "c-ext"))

        app = _app(
            sstore,
            tstore,
            pstore,
            ScriptedModelProvider([_text("seed-a"), _text("seed-b"), *responses]),
            tools=tools,
            tool_policy=tool_policy,
            resource_access_policy=policy_ra,
        )
        async with app:
            scoped_a = await admit_access(app, "tenant-a")
            scoped_b = await admit_access(app, "tenant-b")
            # Obtain ResourceExecutionBinding for tenant-a and tenant-b via scoped seed runs.
            for sc, seed_id in ((scoped_a, "seed-a"), (scoped_b, "seed-b")):
                async for _ in sc.run(
                    RunRequest(
                        agent_name="triage",
                        session_id=seed_id,
                        messages=[Message.text("user", "seed")],
                    )
                ):
                    pass
            binding_a = (await sstore.load("seed-a")).invocation.resource_access  # type: ignore[union-attr]
            binding_b = (await sstore.load("seed-b")).invocation.resource_access  # type: ignore[union-attr]
            assert binding_a is not None and binding_b is not None
            policy_ra.grant_denied = SessionAccessScope()

            outcomes: list[StandingEventOutcome] = []
            standing = register_standing_agent(
                app, "triage", scope=_scope(blocker), defer_seconds=7, on_outcome=outcomes.append
            )
            e1 = await standing.enqueue(app, thread_key="th", event_id="ev-1", text="boot")
            assert (
                await run_task_worker(
                    app,
                    tstore,
                    standing.handler,
                    worker_id="w1",
                    query=standing.query,
                    max_tasks=1,
                )
                == 1
            )
            assert (await tstore.load_task(e1.id)).status is TaskStatus.COMPLETED  # type: ignore[union-attr]
            sid = standing.session_id("th")

            if blocker == "running":
                s = (await sstore.load_sessions([sid]))[sid]
                sstore._sessions[sid] = s.model_copy(update={"status": SessionStatus.RUNNING})
            else:
                e2 = await standing.enqueue(app, thread_key="th", event_id="ev-2", text="trigger")
                worker_fut = asyncio.create_task(
                    run_task_worker(
                        app,
                        tstore,
                        standing.handler,
                        worker_id="w1",
                        query=standing.query,
                        max_tasks=1,
                    )
                )
                if blocker == "external_interrupt":
                    await asyncio.wait_for(entered.wait(), timeout=10)
                    interrupt_events = [
                        ev
                        async for ev in app.interrupt_session(
                            InterruptSessionRequest(session_id=sid, reason="external_stop")
                        )
                    ]
                    assert interrupt_events
                assert await asyncio.wait_for(worker_fut, timeout=15) == 1
                e2_after = await tstore.load_task(e2.id)
                assert e2_after is not None and e2_after.status is TaskStatus.PENDING
                assert e2_after.available_at == clock.now + timedelta(seconds=7)
                assert e2_after.result is None and e2_after.error is None
                last_out = outcomes[-1]
                assert last_out.status is StandingEventStatus.ADMITTED
                assert last_out.session_id == sid

                # Authorized caller distinguishes all 4 native typed pending actions by session_id.
                async with execution_access(binding_a, policy_ra, {}):
                    pending = await app.session_store.query_pending_actions_for_sessions(
                        [last_out.session_id]
                    )
                assert not pending.issues and len(pending.actions) == 1
                act = pending.actions[0]
                assert act.session.id == last_out.session_id
                assert (
                    act.session.instance_id == (await sstore.load_sessions([sid]))[sid].instance_id
                )
                if blocker == "user_input":
                    assert act.kind is PendingActionKind.USER_INPUT and act.input_id
                elif blocker == "tool_approval":
                    assert act.kind is PendingActionKind.TOOL_APPROVAL and act.approval_id
                elif blocker == "wake":
                    assert act.kind is PendingActionKind.WAKE and act.wake_id and act.wake_at
                else:
                    assert act.kind is PendingActionKind.MANUAL_RECOVERY
                    assert (await sstore.load_sessions([sid]))[
                        sid
                    ].status is SessionStatus.INTERRUPTED

                # Denied caller (empty SessionAccessScope) cannot enter or inspect pending actions.
                with pytest.raises(ResourceAccessDenied):
                    async with execution_access(binding_b, policy_ra, {}):
                        await app.session_store.query_pending_actions_for_sessions([sid])

            e3 = await standing.enqueue(app, thread_key="th", event_id="ev-3", text="later")
            assert (
                await run_task_worker(
                    app,
                    tstore,
                    standing.handler,
                    worker_id="w1",
                    query=standing.query,
                    max_tasks=1,
                )
                == 1
            )
            e3_after = await tstore.load_task(e3.id)
            assert e3_after is not None and e3_after.status is TaskStatus.PENDING
            assert await pstore.list_steps(e3.id) == []

    asyncio.run(scenario())


def test_frozen_pin_replay_after_session_moves_and_superseded_sqlite(tmp_path: Path) -> None:
    async def scenario() -> None:
        clock = _Clock()
        sstore, tstore, pstore = _stores("sqlite", tmp_path, clock)
        calls = 0

        def respond(req: Any) -> list[ModelStreamEvent]:
            nonlocal calls
            calls += 1
            return _text(f"reply-{calls}")

        app = _app(sstore, tstore, pstore, ScriptedModelProvider(response_factory=respond))
        async with app:
            standing = register_standing_agent(
                app, "triage", scope=_scope("replay"), defer_seconds=5
            )
            e1 = await standing.enqueue(app, thread_key="th", event_id="ev-1", text="one")
            assert (
                await run_task_worker(
                    app, tstore, standing.handler, worker_id="w1", query=standing.query, max_tasks=1
                )
                == 1
            )
            assert (await tstore.load_task(e1.id)).status is TaskStatus.COMPLETED  # type: ignore[union-attr]
            assert calls == 1

            # Freeze a generation pin without electing a delivery.
            e2 = await standing.enqueue(app, thread_key="th", event_id="ev-2", text="two")
            c2 = await tstore.claim_task("w1", query=standing.query)
            assert c2 is not None and c2.id == e2.id
            ms = _mscope(standing.scope)
            ev2 = _validate_live(
                c2, c2, "w1", standing.scope, "triage", standing.task_type.name, clock.now
            )
            pin, reason = await _prepare_pin(
                app, tstore, pstore, c2, "w1", ev2, standing.scope, ms, standing.task_type.name
            )
            assert reason is None and pin is not None
            # An external turn makes this generation's unelected pin stale.
            turn = await send_turn(
                app,
                TurnRequest(
                    agent_name="triage",
                    session_id=standing.session_id("th"),
                    messages=[Message.text("user", "outside")],
                ),
            )
            assert turn.ok and calls == 2
            before = await pstore.list_steps(c2.id)
            assert len(before) == 1 and before[0].step.startswith("cayu:standing:pin:")
            session_before = await sstore.load(pin.session_id)
            with pytest.raises(SessionRunFenced):
                await _run_managed_text_delivery(
                    app,
                    tstore,
                    c2,
                    "w1",
                    scope=ms,
                    delivery_input=_managed_delivery_task_input(
                        event_key=ev2["event_key"], pin=pin, scope=ms
                    ),
                )
            assert calls == 2 and await pstore.list_steps(c2.id) == before
            assert await sstore.load(pin.session_id) == session_before
            # The next generation can reassess the completed predecessor and send once.
            await tstore.release_task(c2.id, "w1", claim_generation=c2.claim_generation)
            assert (
                await run_task_worker(
                    app, tstore, standing.handler, worker_id="w2", query=standing.query, max_tasks=1
                )
                == 1
            )
            e2_done = await tstore.load_task(e2.id)
            assert e2_done is not None and e2_done.status is TaskStatus.COMPLETED
            assert e2_done.claim_generation > c2.claim_generation
            assert e2_done.result["elected"] and e2_done.result["admitted_run_epoch"] == 5
            assert e2_done.result["released_run_epoch"] == 6 and calls == 3

            # Lose the acknowledgement after a real election, before native admission.
            e3 = await standing.enqueue(app, thread_key="th", event_id="ev-3", text="three")
            c3 = await tstore.claim_task("w1", query=standing.query)
            assert c3 is not None and c3.id == e3.id
            acknowledge = _TaskStepDeliveryOwner.acknowledge_preparation

            async def lose_reply(owner, election, preparation):
                await acknowledge(owner, election, preparation)
                raise TimeoutError("lost preparation acknowledgement")

            with (
                patch.object(_TaskStepDeliveryOwner, "acknowledge_preparation", lose_reply),
                pytest.raises(_SettledDeliveryUncertain, match="acknowledgement failed"),
            ):
                await standing.handler(app, c3, "w1")
            slot = task_steps(pstore, c3)
            name = _delivery_step_name(
                scope=ms, binding=None, task=c3, event_key=standing.event_key("ev-3")
            )
            claim, saved = await slot.claim(name), await slot.load(name)
            assert claim is not None and saved is not None and calls == 3
            assert saved.result["reservation_id"] == claim.token
            assert saved.result["expected_run_epoch"] == 6
            turn = await send_turn(
                app,
                TurnRequest(
                    agent_name="triage",
                    session_id=standing.session_id("th"),
                    messages=[Message.text("user", "outside again")],
                ),
            )
            assert turn.ok and calls == 4
            await tstore.release_task(c3.id, "w1", claim_generation=c3.claim_generation)
            assert (
                await run_task_worker(
                    app, tstore, standing.handler, worker_id="w2", query=standing.query, max_tasks=1
                )
                == 1
            )
            failed = await tstore.load_task(e3.id)
            assert failed is not None and failed.status is TaskStatus.FAILED
            assert failed.error is not None and failed.result is None
            assert failed.error["status"] == StandingEventStatus.SUPERSEDED.value
            assert not failed.error["elected"] and calls == 4
            assert await slot.claim(name) == claim and await slot.load(name) == saved

            # Real settled election replay: s2 elects & completes before worker loss, then replays
            # via worker from its frozen elected g1 pin with ZERO extra model call.
            s1 = await standing.enqueue(app, thread_key="th-set", event_id="s-1", text="start")
            assert (
                await run_task_worker(
                    app, tstore, standing.handler, worker_id="w1", query=standing.query, max_tasks=1
                )
                == 1
            )
            assert (await tstore.load_task(s1.id)).status is TaskStatus.COMPLETED  # type: ignore[union-attr]
            s2 = await standing.enqueue(app, thread_key="th-set", event_id="s-2", text="follow")
            cs2 = await tstore.claim_task("w-lost", query=standing.query)
            assert cs2 is not None and cs2.id == s2.id
            ev_s2 = _validate_live(
                cs2, cs2, "w-lost", standing.scope, "triage", standing.task_type.name, clock.now
            )
            pin_s2, rsn_s2 = await _prepare_pin(
                app,
                tstore,
                pstore,
                cs2,
                "w-lost",
                ev_s2,
                standing.scope,
                ms,
                standing.task_type.name,
            )
            assert rsn_s2 is None and pin_s2 is not None
            del_s2 = await _run_managed_text_delivery(
                app,
                tstore,
                cs2,
                "w-lost",
                scope=ms,
                delivery_input=_managed_delivery_task_input(
                    event_key=ev_s2["event_key"], pin=pin_s2, scope=ms
                ),
            )
            assert del_s2.status is _ManagedDeliveryStatus.COMPLETED and calls == 6
            await tstore.release_task(cs2.id, "w-lost", claim_generation=cs2.claim_generation)
            assert (
                await run_task_worker(
                    app, tstore, standing.handler, worker_id="w2", query=standing.query, max_tasks=1
                )
                == 1
            )
            s2_done = await tstore.load_task(s2.id)
            assert s2_done is not None and s2_done.status is TaskStatus.COMPLETED
            assert s2_done.result["kind"] == "settled" and s2_done.result["released_run_epoch"] == 4
            assert calls == 6

            # Corrupt/missing elected pin must fail closed without writing a replacement pin.
            r1 = await standing.enqueue(app, thread_key="th-miss", event_id="m-1", text="init")
            cm = await tstore.claim_task("w1", query=standing.query)
            assert cm is not None and cm.id == r1.id
            ev_m = _validate_live(
                cm, cm, "w1", standing.scope, "triage", standing.task_type.name, clock.now
            )
            pin_m, rsn_m = await _prepare_pin(
                app, tstore, pstore, cm, "w1", ev_m, standing.scope, ms, standing.task_type.name
            )
            assert rsn_m is None and pin_m is not None
            await _run_managed_text_delivery(
                app,
                tstore,
                cm,
                "w1",
                scope=ms,
                delivery_input=_managed_delivery_task_input(
                    event_key=ev_m["event_key"], pin=pin_m, scope=ms
                ),
            )
            pin_steps = [
                s.step for s in await pstore.list_steps(r1.id) if s.step.startswith("cayu:standing")
            ]
            assert len(pin_steps) == 1
            await pstore.delete_steps(r1.id, step=pin_steps[0])
            await tstore.release_task(cm.id, "w1", claim_generation=cm.claim_generation)
            cm2 = await tstore.claim_task("w2", query=standing.query)
            assert cm2 is not None and cm2.id == r1.id
            with pytest.raises(StandingDeliveryError, match="missing or mismatched"):
                await standing.handler(app, cm2, "w2")
            assert [
                s.step for s in await pstore.list_steps(r1.id) if s.step.startswith("cayu:standing")
            ] == []

    asyncio.run(scenario())


def test_send_turn_unchanged() -> None:
    async def scenario() -> None:
        app = _app(
            InMemorySessionStore(),
            InMemoryTaskStore(),
            InMemoryTaskStepStore(),
            ScriptedModelProvider([_text("plain")]),
        )
        async with app:
            out = await send_turn(
                app,
                TurnRequest(
                    agent_name="triage",
                    session_id="plain-session",
                    messages=[Message.text("user", "hi")],
                ),
            )
            assert out.ok and out.final_text == "plain"

    asyncio.run(scenario())

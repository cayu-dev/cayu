"""Recovery publishes a stop decided while its model call was still unanswered.

The worker recorded the stop and died before publishing it. Recovery settles the call
as interrupted with an unknown outcome and publishes the recorded stop, exactly as the
worker would have.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import inspect
import sqlite3
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest
from tests.core.test_abandoned_session_resume import _runtime_build
from tests.core.test_provider_operations import (
    _InterruptibleOperationAdapter,
    _ReconnectableProvider,
)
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

from cayu import (
    AgentSpec,
    CayuApp,
    EventType,
    Message,
    RunRequest,
    SessionStatus,
    Tool,
    ToolResult,
)
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.approvals.user_input import UserInputResponse
from cayu.budgets.base import (
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    InMemoryBudgetLedger,
    budget_settlement_id,
)
from cayu.budgets.pricing import ModelPrice, PriceBook
from cayu.build_provenance import (
    RUNTIME_BUILD_PROVENANCE_ENV,
    current_runtime_build_provenance,
)
from cayu.context.base import CheckpointCompactionContextPolicy, ModelCompactor
from cayu.environments import EnvironmentSpec
from cayu.providers import ModelContextOverflowError, ModelRequest, ModelStreamEvent
from cayu.runtime import _run_limits
from cayu.runtime._external_execution_to_wait import _ExternalExecutionToWait
from cayu.runtime._model_completion_contracts import ModelCompletionManualRecoveryRequired
from cayu.runtime._run_limits import (
    UNKNOWN_POST_DISPATCH_BUDGET_REASON,
    ModelCompletionBudgetSettlementPending,
    RunLimitController,
)
from cayu.runtime._session_finalization import SessionFinalization
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
from cayu.runtime.provider_operations import (
    ProviderOperationResolutionAction,
    ProviderOperationResolutionRequest,
)
from cayu.server import create_server
from cayu.server.config import DashboardConfig, ServerConfig, ServerLifecycleConfig
from cayu.sessions._invocation_terminal_decision import (
    invocation_terminal_decision_from_checkpoint,
)
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.messaging import EnqueueSessionMessageRequest, SessionMessageDeliveryMode
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
    RecoveryBlockerCode,
    RecoveryExecutionRequest,
    RecoveryItemExecutionStatus,
    RecoveryPlanAction,
    SessionExecutionInProgress,
)
from cayu.sessions.requests import InterruptSessionRequest, ResumeRequest
from cayu.storage import SQLiteBudgetLedger, SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import (
    InMemoryTaskStore,
    TaskCreate,
    TaskHandlerOutcome,
    TaskStatus,
    run_task_worker,
)
from cayu.tools import (
    AlwaysRequireApprovalToolPolicy,
    SleepUntilTool,
    SubagentSpec,
    SubagentTool,
    UserInputTool,
)
from cayu.tools.inference import AuxiliaryInferencePolicy, InferenceLimits

_USAGE = {"usage": {"input_tokens": 1, "output_tokens": 1}}
_LIMITS = InferenceLimits(max_input_tokens=100, max_output_tokens=100, timeout_seconds=60)


class _Provider(_StableScriptedProvider):
    """Leaves a request for "block" unanswered and answers any other."""

    def __init__(self, *, blocks: bool = False) -> None:
        super().__init__(response_factory=self._answer)
        self.blocks = blocks
        self.sent = asyncio.Event()

    @staticmethod
    def _said(request) -> str:
        return [
            part.text
            for message in request.messages
            if message.role == "user"
            for part in message.content
            if getattr(part, "text", None)
        ][-1]

    def _answer(self, request):
        if self._said(request) == "summarize" and request.messages[-1].role == "user":
            return [
                ModelStreamEvent.tool_call(id="call-1", name="summarize", arguments={}),
                ModelStreamEvent.completed({"finish_reason": "tool_calls", **_USAGE}),
            ]
        return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed(_USAGE)]

    async def stream(self, request):
        if self.blocks or self._said(request) == "block":
            self.sent.set()
            await asyncio.Event().wait()
        async for event in super().stream(request):
            yield event


class _OverflowingProvider(_Provider):
    """Finds a request for "block" too large, so the turn compacts its context."""

    async def stream(self, request):
        if self._said(request) == "block":
            error = ModelContextOverflowError(
                "context too large",
                provider=self.name,
                status_code=400,
                error_code="context_length_exceeded",
            )
            yield ModelStreamEvent.error(str(error), cause=error)
            return
        async for event in super().stream(request):
            yield event


class _Summarize(Tool):
    def __init__(self) -> None:
        self.spec = _Named("summarize").spec.model_copy(
            update={
                "auxiliary_inference": AuxiliaryInferencePolicy(
                    limits=_LIMITS, purposes=("tool.summary",)
                )
            }
        )

    async def run(self, ctx, args):
        response = await ctx.inference.invoke(
            ModelRequest(model="scripted-model", messages=[Message.text("user", "block")]),
            purpose="tool.summary",
            limits=_LIMITS,
        )
        return ToolResult(content=response.text)


class _World:
    """The durable stores that outlive a worker; ``hours`` ahead, its leases expired."""

    def __init__(self, backend: str, root: Path, request=None, *, hours: int = 0) -> None:
        self.backend, self.root, self.hours = backend, root, hours

        def clock() -> datetime:
            return datetime.now(UTC) + timedelta(hours=self.hours)

        if backend == "memory":
            self.sessions = InMemorySessionStore(ownership_clock=clock)
            self.ledger = InMemoryBudgetLedger(reservation_ttl_seconds=None)
            self.tasks = InMemoryTaskStore(ownership_clock=clock)
        elif backend == "sqlite":
            root.mkdir(exist_ok=True)
            self.sessions = SQLiteSessionStore(root / "sessions.db", ownership_clock=clock)
            self.ledger = SQLiteBudgetLedger(root / "budgets.db", reservation_ttl_seconds=None)
            self.tasks = SQLiteTaskStore(root / "tasks.db", ownership_clock=clock)
        else:
            from cayu.storage import PostgresBudgetLedger, PostgresSessionStore
            from cayu.storage.migrations import SchemaMode
            from cayu.storage.tasks_postgres import PostgresTaskStore

            dsn = request.getfixturevalue("postgres_dsn")
            self.sessions = PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)
            self.ledger = PostgresBudgetLedger(
                dsn, schema_mode=SchemaMode.CREATE, reservation_ttl_seconds=None
            )
            self.tasks = PostgresTaskStore(dsn, schema_mode=SchemaMode.CREATE)

    def copy(self, name: str) -> _World:
        """What another process finds if this one dies now, its leases expired."""

        root = self.root.parent / name
        root.mkdir()
        for file in ("sessions.db", "budgets.db", "tasks.db"):
            with (
                contextlib.closing(sqlite3.connect(self.root / file)) as source,
                contextlib.closing(sqlite3.connect(root / file)) as target,
            ):
                source.backup(target)
        return _World("sqlite", root, hours=self.hours + 1)

    async def close(self) -> None:
        if self.backend != "memory":
            for store in (self.sessions, self.ledger, self.tasks):
                await store.close()


class _UncleanProvider(_Provider):
    """Its stream fails to close when a stop cancels the request."""

    async def stream(self, request):
        try:
            async for event in super().stream(request):
                yield event
        except asyncio.CancelledError:
            raise RuntimeError("the stream did not close") from None


class _PausingProvider(_Provider):
    """Calls a tool that pauses the session. With ``blocks``, a later request hangs."""

    CALLS = {
        "approval": ("lookup", {}),
        "input": ("ask_user", {"question": "Which one?"}),
        "sleep": ("sleep_until", {"duration_seconds": 86_400}),
        "child": ("subagent", {"agent": "child", "task": "input"}),
    }

    def _answer(self, request):
        if self._said(request) in self.CALLS and request.messages[-1].role == "user":
            name, arguments = self.CALLS[self._said(request)]
            return [
                ModelStreamEvent.tool_call(id=f"call-{name}", name=name, arguments=arguments),
                ModelStreamEvent.completed({"finish_reason": "tool_calls", **_USAGE}),
            ]
        return super()._answer(request)

    async def stream(self, request):
        if self.blocks and request.messages[-1].role == "tool":
            self.sent.set()
            await asyncio.Event().wait()
        async for event in _StableScriptedProvider.stream(self, request):
            yield event


def _app(world: _World, *, point: str = "turn", blocks: bool = False, factory=None, provider=None):
    hook = _Hook()
    provider = provider or (_OverflowingProvider() if point == "overflow" else _Provider())
    price = ModelPrice.fixed(
        provider_name=provider.name,
        model="scripted-model",
        input_per_million=1,
        output_per_million=1,
    )
    app = CayuApp(
        session_store=world.sessions,
        budget_ledger=world.ledger,
        task_store=world.tasks,
        runtime_hooks=[hook],
        enable_logging=False,
        budget_policy=BudgetPolicy(
            limits=(
                BudgetLimit(
                    scope="app",
                    max_estimated_cost=Decimal("100"),
                    pricing=PriceBook(prices=(price,)),
                    reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=1000),
                ),
            )
        ),
    )
    app.register_provider(provider, default=True)
    options = {}
    if point == "compaction":
        provider = _Provider(blocks=blocks)
        options["context_policy"] = CheckpointCompactionContextPolicy(
            compactor=ModelCompactor(provider=provider, model="scripted-model"),
            max_user_turns=1,
            compact_after_messages=2,
        )
    if point == "overflow":
        provider = _Provider(blocks=blocks)
        options["context_overflow_policy"] = CheckpointCompactionContextPolicy(
            compactor=ModelCompactor(provider=provider, model="scripted-model"),
            max_user_turns=1,
            compact_after_messages=1,
        )
    tools = [_Named("lookup"), *([_Summarize()] if point == "auxiliary" else [])]
    if point == "pause":
        options["tool_policy"] = AlwaysRequireApprovalToolPolicy(tools=["lookup"])
        subagent = SubagentTool(
            app,
            agents={"child": SubagentSpec(agent_name="child")},
            execution_profile_identity=_identity("subagent"),
        )
        tools += [UserInputTool(), SleepUntilTool(), subagent]
        app.register_agent(AgentSpec(name="child", model="scripted-model"), tools=[UserInputTool()])
    app.register_agent(AgentSpec(name="worker", model="scripted-model"), tools=tools, **options)
    if factory is not None:
        app.register_environment_factory(
            EnvironmentSpec(name="place", execution_profile_identity=_identity("place")), factory
        )
    return app, hook, provider


async def _stop(app, session_id: str):
    return await _collect(
        app.interrupt_session(InterruptSessionRequest(session_id=session_id, reason="Stop the job"))
    )


async def _stop_during_call(
    world: _World,
    session_id: str,
    *,
    lost: bool = True,
    ledger_down: bool = False,
    turn_recorded: bool = True,
    continues: bool = False,
    point: str = "turn",
    task: str | None = None,
    factory=None,
    operation=None,
    unclean: bool = False,
):
    """Stop a session whose model call is unanswered; return that call's stage and app.

    A ``lost`` worker dies with its stop decided and unpublished. With ``ledger_down``
    it does not die: it cannot charge the call, which publishing the stop requires.
    Without ``turn_recorded`` it dies before it records the turn that the stop ended.
    At the ``overflow`` point the model refused the call as too large and a compaction runs
    inside it, on a reservation of its own. At the ``queued`` point the call answers a
    message queued during the turn's first call.
    ``continues`` an earlier turn that ended without its record.
    An ``unclean`` call's stream fails to close, which the stop then records.
    """

    used = _UncleanProvider() if unclean else operation
    app, hook, provider = _app(world, point=point, blocks=True, factory=factory, provider=used)
    sent_event = provider.sent if operation is None else operation.adapter.stream_started
    claim = {}
    if task is not None:
        claim["task_id"] = f"job-{session_id}"
        await world.tasks.create_task(TaskCreate(task_id=claim["task_id"], type="job"))
    if task == "claimed":
        claimed = await world.tasks.claim_task("lost-worker")
        claim["task_worker_id"] = "lost-worker"
        claim["task_lease_expires_at"] = claimed.lease_expires_at
    said = {
        "compaction": [
            Message.text("user", "old"),
            Message.text("assistant", "old answer"),
            Message.text("user", "go"),
        ],
        "overflow": [Message.text("user", "old"), Message.text("user", "block")],
        "auxiliary": [Message.text("user", "summarize")],
        "queued": [Message.text("user", "go")],
    }.get(point, [Message.text("user", "block")])

    async def die(*args, **kwargs):
        raise RuntimeError("the publisher was lost")

    async def unavailable(*args, **kwargs):
        raise OSError("the ledger is unavailable")

    answer = _Provider.stream
    queued = []

    async def queue_first(self, request):
        if not queued:
            queued.append(
                await app.enqueue_session_message(
                    EnqueueSessionMessageRequest(
                        session_id=session_id,
                        idempotency_key="queued",
                        content="block",
                        delivery_mode=SessionMessageDeliveryMode.ON_IDLE,
                    )
                )
            )
        async for event in answer(self, request):
            yield event

    async def unrecorded(*args, **kwargs):
        return ()

    request = RunRequest(
        session_id=session_id,
        agent_name="worker",
        environment_name="place" if factory else None,
        messages=said,
        **claim,
    )
    if continues:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(SessionFinalization, "emit_turn_completed_once", unrecorded)
            earlier = request.model_copy(update={"messages": [Message.text("user", "go")]})
            await _collect(app.run(earlier))
    with pytest.MonkeyPatch.context() as patch:
        if point == "queued":
            patch.setattr(_Provider, "stream", queue_first)
        if lost and not ledger_down:
            patch.setattr(SessionFinalization, "prepare_terminal_event_for_atomic_transition", die)
        if not turn_recorded:
            patch.setattr(SessionFinalization, "emit_turn_completed_once", die)
        if lost or ledger_down:
            patch.setattr("cayu.runtime._session_control.ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 5)
        stream = (
            app.resume(ResumeRequest(session_id=session_id, messages=said))
            if continues
            else app.run(request)
        )
        run = asyncio.create_task(_collect(stream))
        sent = asyncio.create_task(sent_event.wait())
        await asyncio.wait({run, sent}, timeout=30, return_when=asyncio.FIRST_COMPLETED)
        assert sent_event.is_set(), run
        if ledger_down:
            patch.setattr(world.ledger, "reconcile", unavailable)
        stage = (await world.sessions.load_active_model_completion_stage(session_id)).stage
        # An operator's stop comes from outside the run and never holds its run fence.
        stopping = asyncio.get_running_loop().create_task(
            _stop(app, session_id), context=contextvars.Context()
        )
        outcomes = await asyncio.gather(run, stopping, return_exceptions=True)
    return app, hook, stage, outcomes


def _comparable(event) -> tuple[str, object]:
    """An event without the running totals and times that differ between two sessions."""

    if event.type is EventType.BUDGET_CHECKED:
        return event.type.value, None
    payload = _plain(event.payload)
    for key in ("actual", "settled_at_unix_us", "elapsed_ms"):
        payload.pop(key, None)
    return event.type.value, payload


async def _state(world: _World, hooks, session_id: str, stage) -> dict:
    session = await world.sessions.load(session_id)
    settlement = await world.sessions.load_model_completion_stage_settlement(
        session_id, stage.stage_id
    )
    active = await world.sessions.load_active_model_completion_stage(session_id)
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
        "call": settlement and (settlement.disposition.value, settlement.reason_code),
        "active": active and active.stage.state,
        "charged": [
            (record.status, record.actual_amount, record.reason)
            for reservation_id in stage.reservation_ids
            for record in [await world.ledger.load_reservation(reservation_id)]
        ],
        "task": None if task is None else (task.status, task.status_reason, task.worker_id),
    }


async def _finish(app, session_id: str, entry: str):
    """Recover the session directly or through the scheduled sweep."""

    if entry == "recover":
        return (await _recover(app, session_id),)
    results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
    assert await app.drain_background_interruptions(timeout_s=10)
    return results


async def _epoch(world: _World, session_id: str) -> int:
    return (await world.sessions.load(session_id)).run_epoch


def _count(state: dict, kind: EventType) -> int:
    return [name for name, _ in state["events"]].count(kind.value)


async def _worker_ending(world: _World, **options) -> dict:
    """The ending a worker that survives gives the same stop."""

    session_id = _new_id()
    app, hook, stage, outcomes = await _stop_during_call(world, session_id, lost=False, **options)
    assert not [outcome for outcome in outcomes if isinstance(outcome, BaseException)]
    assert await app.drain_background_interruptions(timeout_s=10)
    ending = await _state(world, [hook], session_id, stage)
    assert ending["status"] is SessionStatus.INTERRUPTED
    assert len(ending["hooks"]) == 1
    await app.aclose()
    return ending


async def _lose_worker(world: _World, **options):
    """A session whose decided stop nobody published, and its unanswered call."""

    session_id = _new_id()
    app, hook, stage, _ = await _stop_during_call(world, session_id, **options)
    await app.aclose()
    session = await world.sessions.load(session_id)
    checkpoint = await world.sessions.load_checkpoint(session_id)
    assert (session.status, session.run_epoch) == (SessionStatus.INTERRUPTING, 1)
    assert invocation_terminal_decision_from_checkpoint(checkpoint) is not None
    assert hook.stopped == []
    return session_id, stage


_CHARGED = [("reconciled", Decimal("0.002"), UNKNOWN_POST_DISPATCH_BUDGET_REASON)]
_INTERRUPTED_CALL = ("provider_effect_outcome_unknown", "model_attempt_interrupted")


@pytest.mark.parametrize(
    ("backend", "entry"),
    [
        ("memory", "recover"),
        ("memory", "orphans"),
        ("sqlite", "orphans"),
        ("postgres", "recover"),
    ],
)
@pytest.mark.store_semantics
def test_recovery_ends_the_stop_as_its_worker_would_have(backend, entry, tmp_path, request) -> None:
    async def scenario() -> None:
        world = _World(backend, tmp_path / "world", request)
        expected = await _worker_ending(world)
        assert (expected["call"], expected["charged"]) == (_INTERRUPTED_CALL, _CHARGED)
        session_id, stage = await _lose_worker(world)
        app, hook, _ = _app(world)
        [result] = await _finish(app, session_id, entry)
        assert result.actions == (IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT,)
        assert result.status is SessionStatus.INTERRUPTED
        ending = await _state(world, [hook], session_id, stage)
        assert ending == expected
        epoch = await _epoch(world, session_id)
        assert epoch == 3  # the claim, then its release
        for _ in range(3):
            assert await app.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        [again] = await _finish(app, session_id, "recover")
        assert again.actions == (IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,)
        assert await _state(world, [hook], session_id, stage) == ending
        assert await _epoch(world, session_id) == epoch
        assert await _resume(app, session_id) is EventType.SESSION_COMPLETED
        await app.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.store_semantics
def test_a_live_worker_that_could_not_charge_the_call_is_finished_once(
    backend, tmp_path, request
) -> None:
    async def scenario() -> None:
        world = _World(backend, tmp_path / "world", request)
        expected = await _worker_ending(world)
        session_id = _new_id()
        lost, lost_hook, stage, outcomes = await _stop_during_call(
            world, session_id, ledger_down=True
        )
        assert isinstance(outcomes[0], ModelCompletionBudgetSettlementPending)
        assert lost_hook.stopped == []
        stuck = await _state(world, [], session_id, stage)
        assert (stuck["status"], stuck["charged"]) == (
            SessionStatus.INTERRUPTING,
            [("active", None, None)],
        )
        # The worker that could not publish the stop is still running.
        app, hook, _ = _app(world)
        [result] = await _finish(app, session_id, "recover")
        assert result.actions == (IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT,)
        ending = await _state(world, [lost_hook, hook], session_id, stage)
        # Only the charge moves: it now follows the turn it could not precede.
        assert sorted(ending.pop("events"), key=repr) == sorted(expected.pop("events"), key=repr)
        assert ending == expected
        await _finish(app, session_id, "recover")
        assert (await _state(world, [hook], session_id, stage))["charged"] == _CHARGED
        await app.aclose()
        await lost.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


def _without_lost_counters(state: dict) -> dict:
    """Recovery knows how a lost turn ended, but not its duration or usage."""

    known = ("status", "interaction_ids")
    events = [
        (name, {key: payload[key] for key in known} if name == "turn.completed" else payload)
        for name, payload in state["events"]
    ]
    return {**state, "events": events}


@pytest.mark.parametrize(
    ("backend", "entry", "recovery_dies"),
    [
        ("memory", "recover", False),
        ("memory", "recover", True),
        ("memory", "orphans", True),
        ("postgres", "orphans", False),
    ],
)
@pytest.mark.store_semantics
def test_recovery_records_the_stopped_turn_its_worker_did_not(
    backend, entry, recovery_dies, tmp_path, request
) -> None:
    async def scenario() -> None:
        world = _World(backend, tmp_path / "world", request)
        expected = await _worker_ending(world)
        session_id, stage = await _lose_worker(world, turn_recorded=False)
        left = await _state(world, [], session_id, stage)
        assert _count(left, EventType.TURN_COMPLETED) == 0
        app, hook, _ = _app(world)
        if recovery_dies:
            # It dies with the turn recorded and the stop still unpublished.
            async def die(*args, **kwargs):
                raise RuntimeError("the recovery was lost")

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(
                    SessionFinalization, "prepare_terminal_event_for_atomic_transition", die
                )
                with pytest.raises(RuntimeError, match="the recovery was lost"):
                    await _recover(app, session_id)
            left = await _state(world, [], session_id, stage)
            assert _count(left, EventType.TURN_COMPLETED) == 1
            assert left["status"] is SessionStatus.INTERRUPTING
        for _ in range(2):
            await _finish(app, session_id, entry)
            ending = await _state(world, [hook], session_id, stage)
            assert _count(ending, EventType.TURN_COMPLETED) == 1
            assert _without_lost_counters(ending) == _without_lost_counters(expected)
        await app.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


async def _until_stopped_by_resume(app, session_id: str) -> None:
    """Resume until the takeover has published the stop, before the new turn starts."""

    events = app.resume(ResumeRequest(session_id=session_id, messages=[Message.text("user", "go")]))
    async with contextlib.aclosing(events):
        async for event in events:
            if event.type is EventType.SESSION_INTERRUPTED:
                return


async def _turn_and_interactions(world: _World, session_id: str) -> tuple[list[str], list[str]]:
    """The interactions in the latest turn record, and those the session opened, in order."""

    events = await world.sessions.load_events(session_id)
    turns = [event for event in events if event.type is EventType.TURN_COMPLETED]
    opened = [event for event in events if event.type is EventType.INTERACTION_STARTED]
    return turns[-1].payload["interaction_ids"], [event.interaction_id for event in opened]


@pytest.mark.parametrize("point", ["queued", "continues"])
@pytest.mark.parametrize("entry", ["recover", "orphans", "resume"])
def test_a_recovered_turn_names_every_interaction_of_that_turn_only(entry, point, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        options = {"point": "queued"} if point == "queued" else {"continues": True}
        # A turn that took a queued message has two interactions. An earlier turn's is not one.
        mine = slice(0, 2) if point == "queued" else slice(1, 2)
        session_id = _new_id()
        app, *_ = await _stop_during_call(world, session_id, lost=False, **options)
        await app.aclose()
        recorded, opened = await _turn_and_interactions(world, session_id)
        assert (len(opened), recorded) == (2, opened[mine])

        session_id = _new_id()
        app, *_ = await _stop_during_call(world, session_id, turn_recorded=False, **options)
        await app.aclose()
        app, _, _ = _app(world)
        if entry == "resume":
            await _until_stopped_by_resume(app, session_id)
        else:
            await _finish(app, session_id, entry)
        recorded, opened = await _turn_and_interactions(world, session_id)
        assert (len(opened), recorded) == (2, opened[mine])
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


async def _pause(app, session_id: str, kind: str) -> None:
    said = [Message.text("user", kind)]
    events = await _collect(
        app.run(RunRequest(session_id=session_id, agent_name="worker", messages=said))
    )
    assert EventType.SESSION_INTERRUPTED in [event.type for event in events], events[-1]


async def _publisher_dies(*args, **kwargs):
    raise RuntimeError("the publisher was lost")


async def _events(world: _World, session_id: str) -> list:
    return [_comparable(event) for event in await world.sessions.load_events(session_id)]


@pytest.mark.parametrize("entry", ["recover_incomplete_session", "recover_abandoned_sessions"])
@pytest.mark.parametrize("kind", ["approval", "input", "sleep", "child"])
def test_recovering_a_stop_of_a_paused_session_ends_no_second_turn(kind, entry, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        endings = []
        for lost in (False, True):
            session_id = _new_id()
            app, _, _ = _app(world, point="pause", provider=_PausingProvider())
            await _pause(app, session_id, kind)
            paused = await _events(world, session_id)
            with pytest.MonkeyPatch.context() as patch:
                if lost:
                    patch.setattr(
                        SessionFinalization,
                        "prepare_terminal_event_for_atomic_transition",
                        _publisher_dies,
                    )
                [stopped] = await asyncio.gather(_stop(app, session_id), return_exceptions=True)
            assert isinstance(stopped, RuntimeError) is lost
            assert await app.drain_background_interruptions(timeout_s=10)
            await app.aclose()
            if lost:
                checkpoint = await world.sessions.load_checkpoint(session_id)
                assert invocation_terminal_decision_from_checkpoint(checkpoint) is not None
                stored = await _events(world, session_id)
                assert stored[: len(paused)] == paused
                # A wait for a subagent has its round closed before the stop is decided.
                assert [name for name, _ in stored[len(paused) :]] == (
                    [EventType.TOOL_CALL_FAILED] if kind == "child" else []
                )
                world.hours += 1
                app, _, _ = _app(world, point="pause", provider=_PausingProvider())
                if entry == "recover_incomplete_session":
                    await _recover(app, session_id)
                else:
                    await app.recover_abandoned_sessions(inactive_for_seconds=0)
                    assert await app.drain_background_interruptions(timeout_s=10)
                await app.aclose()
            names = [name for name, _ in await _events(world, session_id)]
            # The turn ended with the pause, before the stop.
            assert names.count(EventType.TURN_COMPLETED) == 1
            assert names[: len(paused)] == [name for name, _ in paused]
            # Only a sweep records that it fenced the run.
            added = names[len(paused) :]
            endings.append([name for name in added if name != EventType.SESSION_RUN_FENCED])
        assert endings[1] == endings[0]
        assert endings[0].count(EventType.SESSION_INTERRUPTED) == 1

    asyncio.run(asyncio.wait_for(scenario(), 60))


async def _stop_a_resolved_pause(world: _World, session_id: str, kind: str, died_at: str):
    """Resolve a pause and stop the run in its next model call; copy the stores at ``died_at``."""

    provider = _PausingProvider(blocks=True)
    app, _, _ = _app(world, point="pause", provider=provider)
    await _pause(app, session_id, kind)
    checkpoint = await world.sessions.load_checkpoint(session_id)
    if kind == "approval":
        asked = checkpoint["pending_tool_approval"]
        keys = ("approval_id", "tool_round_id", "tool_call_id")
        stream = app.resolve_tool_approval(
            ToolApprovalRequest(
                session_id=session_id,
                decision=ToolApprovalDecision.APPROVE,
                **{key: asked[key] for key in keys},
            )
        )
    else:
        input_id = checkpoint["pending_user_input"]["input_id"]
        stream = app.resolve_user_input(
            UserInputResponse(session_id=session_id, input_id=input_id, answer="the first")
        )
    copies = []
    real = getattr(SessionFinalization, died_at)

    async def leave_a_copy(self, *args, **kwargs):
        if not copies:
            copies.append(world.copy("lost"))
        return await real(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(SessionFinalization, died_at, leave_a_copy)
        run = asyncio.create_task(_collect(stream))
        await asyncio.wait_for(provider.sent.wait(), 30)
        stopping = asyncio.get_running_loop().create_task(
            _stop(app, session_id), context=contextvars.Context()
        )
        await asyncio.gather(run, stopping)
    await app.aclose()
    return copies[0]


@pytest.mark.parametrize(
    "died_at", ["emit_turn_completed_once", "prepare_terminal_event_for_atomic_transition"]
)
@pytest.mark.parametrize("kind", ["approval", "input"])
def test_a_stop_after_a_resolved_pause_ends_the_second_turn_once(kind, died_at, tmp_path) -> None:
    async def scenario() -> None:
        world, session_id = _World("sqlite", tmp_path / "world"), _new_id()
        lost = await _stop_a_resolved_pause(world, session_id, kind, died_at)
        app, _, _ = _app(lost, point="pause", provider=_PausingProvider())
        await _finish(app, session_id, "recover")
        await app.aclose()
        endings = []
        for stores in (world, lost):
            events = await _events(stores, session_id)
            turns = [body["interaction_ids"] for name, body in events if name == "turn.completed"]
            assert len(turns) == 2
            endings.append(([name for name, _ in events], turns))
            await stores.close()
        assert endings[1] == endings[0]

    asyncio.run(asyncio.wait_for(scenario(), 60))


class _StepsProvider(_Provider):
    """Calls a tool first, so a second model step follows."""

    def _answer(self, request):
        if self._said(request) == "block" and request.messages[-1].role == "user":
            return [
                ModelStreamEvent.tool_call(id="call-1", name="lookup", arguments={}),
                ModelStreamEvent.completed({"finish_reason": "tool_calls", **_USAGE}),
            ]
        return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed(_USAGE)]

    async def stream(self, request):
        async for event in _StableScriptedProvider.stream(self, request):
            yield event


async def _lose_worker_between_steps(world: _World):
    """A session whose decided stop nobody published, with no model call open."""

    session_id = _new_id()
    app, _, _ = _app(world, provider=_StepsProvider())
    stages, held = [], asyncio.Event()
    real = type(world.sessions).prepare_model_completion_stage

    async def prepare(self, *args, **kwargs):
        if stages:
            held.set()
            await asyncio.Event().wait()
        prepared = await real(self, *args, **kwargs)
        stages.append((await self.load_active_model_completion_stage(session_id)).stage)
        return prepared

    async def die(*args, **kwargs):
        raise RuntimeError("the publisher was lost")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(type(world.sessions), "prepare_model_completion_stage", prepare)
        patch.setattr(SessionFinalization, "prepare_terminal_event_for_atomic_transition", die)
        patch.setattr("cayu.runtime._session_control.ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 5)
        run = asyncio.create_task(
            _collect(
                app.run(
                    RunRequest(
                        session_id=session_id,
                        agent_name="worker",
                        messages=[Message.text("user", "block")],
                    )
                )
            )
        )
        await asyncio.wait_for(held.wait(), 30)
        stopping = asyncio.get_running_loop().create_task(
            _stop(app, session_id), context=contextvars.Context()
        )
        await asyncio.gather(run, stopping, return_exceptions=True)
    await app.aclose()
    checkpoint = await world.sessions.load_checkpoint(session_id)
    assert invocation_terminal_decision_from_checkpoint(checkpoint) is not None
    assert await world.sessions.load_active_model_completion_stage(session_id) is None
    return session_id, stages[0]


def _continue(app, session_id: str, stage, entry: str):
    """Continue the session through one of the entrances that take over a lost run."""

    if entry == "resume":
        return app.resume(
            ResumeRequest(session_id=session_id, messages=[Message.text("user", "go")])
        )
    if entry == "answer":
        return app.resolve_user_input(
            UserInputResponse(session_id=session_id, input_id="none", answer="yes")
        )
    if entry == "approve":
        return app.resolve_tool_approval(
            ToolApprovalRequest(
                session_id=session_id,
                approval_id="none",
                tool_round_id="none",
                tool_call_id="none",
                decision=ToolApprovalDecision.APPROVE,
            )
        )
    return app.resolve_provider_operation(
        ProviderOperationResolutionRequest(
            session_id=session_id,
            stage_id=stage.stage_id,
            expected_run_epoch=1,
            action=ProviderOperationResolutionAction.FAIL,
        )
    )


async def _continued_twice(world: _World, session_id: str, stage, entry: str) -> dict:
    """What two continuations report and add, before any sweep has run."""

    app, hook, _ = _app(world)
    before = len((await _state(world, [], session_id, stage))["events"])
    reports, epochs = [], []
    for _ in range(2):
        try:
            events = await _collect(_continue(app, session_id, stage, entry))
            reports.append(events[-1].type)
        except Exception as refused:
            reports.append((type(refused), str(refused)))
        epochs.append(await _epoch(world, session_id))
    ending = await _state(world, [hook], session_id, stage)
    await app.aclose()
    return {
        "reports": reports,
        "epochs": epochs,
        "status": ending["status"],
        "hooks": ending["hooks"],
        "charged": ending["charged"],
        "active": ending["active"],
        "events": [name for name, _ in ending["events"][before:]],
        "stops": _count(ending, EventType.SESSION_INTERRUPTED),
    }


@pytest.mark.parametrize(
    ("entry", "upgraded"),
    [
        ("resume", False),
        ("resume", True),
        ("answer", False),
        ("approve", False),
        ("resolve", False),
    ],
)
def test_a_continuation_before_any_sweep_finishes_the_stop_first(
    entry, upgraded, tmp_path, monkeypatch
) -> None:
    def build(marker: str) -> None:
        if upgraded:
            monkeypatch.setenv(RUNTIME_BUILD_PROVENANCE_ENV, _runtime_build(marker))
            current_runtime_build_provenance.cache_clear()

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        build("a")
        between = await _lose_worker_between_steps(world)
        lost = await _lose_worker(world)
        uncharged = None if upgraded else await _lose_worker(world, ledger_down=True)
        build("b")
        expected = await _continued_twice(world, *between, entry)
        assert (expected["stops"], len(expected["hooks"])) == (1, 1)
        ending = await _continued_twice(world, *lost, entry)
        assert ending.pop("charged") == _CHARGED
        assert ending == {key: expected[key] for key in ending}
        if entry == "resume":
            assert ending["reports"] == [EventType.SESSION_COMPLETED] * 2
        if uncharged is not None:
            charged = await _continued_twice(world, *uncharged, entry)
            assert charged.pop("charged") == _CHARGED
            # The takeover charges the call that the worker could not.
            assert charged["events"].pop(0) == EventType.BUDGET_RECONCILED
            assert charged == ending

    try:
        asyncio.run(asyncio.wait_for(scenario(), 60))
    finally:
        if upgraded:
            current_runtime_build_provenance.cache_clear()


def test_after_a_runtime_change_a_sweep_finishes_the_stop_and_a_direct_recovery_refuses(
    tmp_path, monkeypatch
) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        monkeypatch.setenv(RUNTIME_BUILD_PROVENANCE_ENV, _runtime_build("a"))
        current_runtime_build_provenance.cache_clear()
        session_id, stage = await _lose_worker(world)
        monkeypatch.setenv(RUNTIME_BUILD_PROVENANCE_ENV, _runtime_build("b"))
        current_runtime_build_provenance.cache_clear()
        app, hook, _ = _app(world)
        with pytest.raises(ExecutionProfileMismatchError):
            await _recover(app, session_id)
        assert await _epoch(world, session_id) == 1
        [item] = (await _plan(app, session_id)).items
        assert item.allowed_actions == (RecoveryPlanAction.LEAVE_INTACT,)
        [result] = await _finish(app, session_id, "orphans")
        assert result.actions == (IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT,)
        await _assert_stopped_once(world, [hook], session_id, stage)
        await app.aclose()

    try:
        asyncio.run(asyncio.wait_for(scenario(), 60))
    finally:
        current_runtime_build_provenance.cache_clear()


@pytest.mark.parametrize("unclean", [False, True])
def test_a_stop_recovered_during_a_ledger_outage_is_finished_once_it_ends(
    unclean, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, stage = await _lose_worker(world, ledger_down=True, unclean=unclean)
        app, hook, _ = _app(world)

        async def unavailable(*args, **kwargs):
            raise OSError("the ledger is unavailable")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(world.ledger, "reconcile", unavailable)
            [swept] = await _finish(app, session_id, "orphans")
            assert swept.actions == (IncompleteSessionRecoveryAction.FAILED,)
            with pytest.raises(ModelCompletionBudgetSettlementPending) as refused:
                await _recover(app, session_id)
            assert isinstance(refused.value.__cause__, OSError)
        # Reading the ledger did not show that it cannot charge, so each attempt took over
        # the run. Only the epoch says so: a sweep that fails every minute adds no event.
        assert await _epoch(world, session_id) == 3
        kinds = [event.type for event in await world.sessions.load_events(session_id)]
        assert EventType.SESSION_RUN_FENCED not in kinds
        assert (await _state(world, [hook], session_id, stage))["hooks"] == []
        [result] = await _finish(app, session_id, "orphans")
        assert result.status is SessionStatus.INTERRUPTED
        await _assert_stopped_once(world, [hook], session_id, stage)
        assert await _finish(app, session_id, "orphans") == ()
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


def _methods(store) -> list[str]:
    """Every asynchronous method that a store offers."""

    return [
        name
        for name in dir(type(store))
        if not name.startswith("_") and inspect.iscoroutinefunction(getattr(type(store), name))
    ]


@contextlib.contextmanager
def _ledger_trouble(world: _World, trouble: str):
    """The budget ledger lost the reservation, is down, or holds another record for it."""

    ledger = world.ledger
    load = ledger.load_reservation
    other = {"released": {"status": "released"}, "another call": {"dispatch_id": "another"}}

    async def unavailable(*args, **kwargs):
        raise OSError("the ledger is unavailable")

    async def changed(reservation_id):
        return (await load(reservation_id)).model_copy(update=other[trouble])

    with pytest.MonkeyPatch.context() as patch:
        if trouble == "lost":  # A process-local ledger dies with its process.
            patch.setattr(world, "ledger", InMemoryBudgetLedger(reservation_ttl_seconds=None))
        elif trouble == "down":
            for name in _methods(ledger):
                patch.setattr(ledger, name, unavailable)
        elif trouble == "cannot charge":
            patch.setattr(ledger, "reconcile", unavailable)
        else:
            patch.setattr(ledger, "load_reservation", changed)
        yield


_TROUBLES = ["lost", "down", "cannot charge", "released", "another call"]


async def _start_up(app, entry: str):
    """Sweep as a starting server does, or start one; return what the sweep reported."""

    if entry == "sweep":
        await app.resume_pending_interruption_cascades(interrupting_inactive_for_seconds=0)
        return await app.get_startup_recovery_status()
    statuses = {SessionStatus.INTERRUPTING} if entry == "server that recovers" else None
    server = create_server(
        app,
        config=ServerConfig.local_development(
            dashboard=DashboardConfig(enabled=False),
            lifecycle=ServerLifecycleConfig(
                startup_recovery_statuses=statuses,
                recovery_inactive_after_seconds=0,
                orphaned_session_reconcile_interval_seconds=None,
            ),
        ),
    )
    async with server.router.lifespan_context(server):
        return await app.get_startup_recovery_status()


@pytest.mark.parametrize("entry", ["sweep", "server", "server that recovers"])
@pytest.mark.parametrize("trouble", _TROUBLES)
def test_startup_survives_a_ledger_that_cannot_settle_the_call(trouble, entry, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        session_id, stage = await _lose_worker(world, ledger_down=True)
        restarted = world.copy("restarted")
        with _ledger_trouble(restarted, trouble):
            app, hook, _ = _app(restarted)
            status = await _start_up(app, entry)
            assert status.completed
            # Preflight cannot see a failure that only happens when charging.
            # The settlement boundary reports that failure separately.
            expected = (
                RecoveryBlockerCode.BUDGET_SETTLEMENT_PENDING
                if trouble == "cannot charge"
                else RecoveryBlockerCode.MODEL_EFFECT_OUTCOME_UNKNOWN
            )
            assert [(item.session_id, item.blocker_codes) for item in status.blocked_sessions] == [
                (session_id, (expected,))
            ]
            await app.aclose()
        assert hook.stopped == []
        assert (await restarted.sessions.load(session_id)).status is SessionStatus.INTERRUPTING
        restarted.hours += 1
        app, hook, _ = _app(restarted)
        [result] = await _finish(app, session_id, "orphans")
        assert result.status is SessionStatus.INTERRUPTED
        await _assert_stopped_once(restarted, [hook], session_id, stage)
        await app.aclose()
        for each in (world, restarted):
            await each.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize(
    "entry", ["sweep", "server", "orphans", "abandoned", "recover", "resume", "plan"]
)
def test_a_charge_the_session_records_is_not_repeated_after_the_ledger_was_lost(
    entry, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        # Only the second call was charged. The first must not keep it from being finished.
        blocked, _ = await _lose_worker(world, ledger_down=True)
        session_id, stage = await _lose_worker(world)
        restarted = world.copy("restarted")
        with _ledger_trouble(restarted, "lost"):
            app, hook, _ = _app(restarted)
            if entry in ("sweep", "server"):
                await _start_up(app, entry)
            elif entry == "abandoned":
                await app.recover_abandoned_sessions(inactive_for_seconds=0)
            elif entry == "resume":
                assert await _resume(app, session_id) is EventType.SESSION_COMPLETED
            elif entry == "plan":
                plan = await _plan(app, session_id)
                assert plan.items[0].allowed_actions == (
                    RecoveryPlanAction.LEAVE_INTACT,
                    RecoveryPlanAction.AUTOMATIC_REPAIR,
                )
                await app.execute_recovery(
                    RecoveryExecutionRequest(plan=plan, execution_id="publish-the-stop")
                )
            else:
                await _finish(app, session_id, entry)
            if entry != "server":
                assert await app.drain_background_interruptions(timeout_s=10)
            await app.aclose()
        assert (await restarted.sessions.load(blocked)).status is SessionStatus.INTERRUPTING
        assert len(hook.stopped) == 1
        kinds = [event.type for event in await restarted.sessions.load_events(session_id)]
        assert kinds.count(EventType.SESSION_INTERRUPTED) == 1
        # A resumed session charges its next call too.
        assert kinds.count(EventType.BUDGET_RECONCILED) == (2 if entry == "resume" else 1)
        settlement = await restarted.sessions.load_model_completion_stage_settlement(
            session_id, stage.stage_id
        )
        assert (settlement.disposition.value, settlement.reason_code) == _INTERRUPTED_CALL
        for each in (world, restarted):
            await each.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("trouble", _TROUBLES)
def test_a_ledger_that_cannot_settle_the_call_gives_one_typed_error(
    trouble, tmp_path, caplog
) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        session_id, stage = await _lose_worker(world, ledger_down=True)
        with _ledger_trouble(world, trouble):
            lost, _, _ = _app(world)
            [item] = (await _plan(lost, session_id)).items
            if trouble == "cannot charge":  # Planning writes nothing, so it cannot know.
                assert item.blockers == ()
            else:
                [blocker] = item.blockers
                assert blocker.code is RecoveryBlockerCode.MODEL_EFFECT_OUTCOME_UNKNOWN
                assert RecoveryPlanAction.AUTOMATIC_REPAIR not in item.allowed_actions
            with pytest.raises(ModelCompletionBudgetSettlementPending):
                await _recover(lost, session_id)
            with pytest.raises(ModelCompletionBudgetSettlementPending):
                await _resume(lost, session_id)
            for sweep in (lost.reconcile_orphaned_sessions, lost.recover_abandoned_sessions):
                [swept] = await sweep(inactive_for_seconds=0)
                assert swept.actions == (IncompleteSessionRecoveryAction.FAILED,)
                assert "ModelCompletionBudgetSettlementPending" in swept.message
            await lost.aclose()
        cause, reason = {
            "lost": ("ModelCompletionBudgetSettlementPending", "reservation_missing"),
            "down": ("OSError", "ledger_error"),
            "cannot charge": ("OSError", "ledger_error"),
        }.get(trouble, ("RuntimeError", "ledger_error"))
        # Six attempts met the same call: one warning.
        [logged] = [line for line in caplog.messages if "is unsettled" in line]
        assert logged.endswith(f"session={session_id} cause={cause} reason={reason}")
        assert (await world.sessions.load(session_id)).status is SessionStatus.INTERRUPTING
        app, hook, _ = _app(world)
        await _finish(app, session_id, "recover")
        await _assert_stopped_once(world, [hook], session_id, stage)
        await app.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize(
    # A compaction inside the call takes every step that a call without one takes, so its
    # start fails only once at each read that it repeats.
    ("point", "onwards"),
    [("turn", True), ("overflow", False)],
)
def test_startup_survives_a_ledger_that_fails_at_any_call(point, onwards, tmp_path) -> None:
    async def scenario() -> None:
        stopped = _World("sqlite", tmp_path / "stopped")
        session_id, _ = await _lose_worker(stopped, ledger_down=True, point=point)
        events = await stopped.sessions.load_events(session_id)
        failed = []
        runs = [0]  # The first start fails at no call and finds the calls to fail at.
        for fails_at in runs:
            world = stopped.copy(f"fails-at-{fails_at}")
            app, hook, _ = _app(world, point=point)
            calls, steps = [], {}

            def counted(name, real, world=world, calls=calls, steps=steps, fails_at=fails_at):
                async def call(*args, **kwargs):
                    calls.append(name)
                    if fails_at and (len(calls) == fails_at or (onwards and len(calls) > fails_at)):
                        raise OSError("the ledger is unavailable")
                    if not fails_at:
                        recorded = len(await world.sessions.load_events(session_id))
                        writes = [each for each in calls if not each.startswith(("load", "list"))]
                        state = await _epoch(world, session_id), recorded, len(writes)
                        # With everything unchanged, the same read fails the same way.
                        step = len(calls) if onwards else (name, repr((args, kwargs)), state)
                        steps.setdefault(step, len(calls))
                    return await real(*args, **kwargs)

                return call

            with pytest.MonkeyPatch.context() as patch:
                for name in _methods(world.ledger):
                    patch.setattr(world.ledger, name, counted(name, getattr(world.ledger, name)))
                blocked = (await _start_up(app, "sweep")).blocked_session_count
            assert blocked == bool(fails_at)
            runs.extend(steps.values())
            if blocked:
                failed.append(calls[fails_at - 1])
            if blocked and await _epoch(world, session_id) == 1:
                # It failed while it only read, so the session is as it was.
                assert await world.sessions.load_events(session_id) == events
                assert hook.stopped == []
            else:
                if blocked:
                    world.hours += 1
                    await _finish(app, session_id, "recover")
                assert await app.drain_background_interruptions(timeout_s=10)
                await _assert_stopped_after_charges(
                    world, hook, session_id, 2 if point == "overflow" else 1
                )
            await app.aclose()
            await world.close()
        # The sweep plans, charges the call and publishes the stop; each reads the ledger.
        assert len(failed) > 6
        assert ("list_pending_settlements" in failed) == (point == "overflow")
        await stopped.close()

    asyncio.run(asyncio.wait_for(scenario(), 300))


async def _assert_stopped_after_charges(world: _World, hook, session_id: str, charges: int) -> None:
    assert (await world.sessions.load(session_id)).status is SessionStatus.INTERRUPTED
    assert len(hook.stopped) == 1
    kinds = [event.type for event in await world.sessions.load_events(session_id)]
    assert kinds.count(EventType.SESSION_INTERRUPTED) == 1
    assert kinds.count(EventType.BUDGET_RECONCILED) == charges


async def _assert_blocked(app, session_id: str, *other: RecoveryBlockerCode) -> None:
    """Startup leaves the session alone, a plan offers no repair, a direct call says why."""

    status = await _start_up(app, "sweep")
    assert status.completed
    assert [item.blocker_codes for item in status.blocked_sessions] == [
        (*other, RecoveryBlockerCode.MODEL_EFFECT_OUTCOME_UNKNOWN)
    ]
    [item] = (await _plan(app, session_id)).items
    assert RecoveryPlanAction.AUTOMATIC_REPAIR not in item.allowed_actions
    with pytest.raises(ModelCompletionBudgetSettlementPending):
        await _recover(app, session_id)


@pytest.mark.parametrize("trouble", ["lost", "down"])
@pytest.mark.parametrize("charged", [True, False])
def test_a_stop_during_a_compaction_inside_the_call_waits_for_its_ledger(
    charged, trouble, tmp_path, caplog
) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        session_id, _ = await _lose_worker(world, ledger_down=not charged, point="overflow")
        kinds = [event.type for event in await world.sessions.load_events(session_id)]
        assert kinds.count(EventType.BUDGET_RECONCILED) == (2 if charged else 0)
        with _ledger_trouble(world, trouble):
            app, hook, _ = _app(world, point="overflow")
            # Even a recorded charge does not free the compaction's lost reservation.
            await _assert_blocked(app, session_id)
            await app.aclose()
        [logged] = [line for line in caplog.messages if "is unsettled" in line]
        assert logged.endswith(
            "cause=KeyError reason=reservation_missing"
            if trouble == "lost"
            else "cause=OSError reason=ledger_error"
        )
        assert hook.stopped == []
        world.hours += 1
        app, hook, _ = _app(world, point="overflow")
        await _finish(app, session_id, "orphans")
        await _assert_stopped_after_charges(world, hook, session_id, 2)
        await app.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize(
    "held", ["another reason", "a backup from before the charge", "a charge made again since"]
)
def test_a_ledger_that_holds_another_charge_is_never_charged_again(held, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        session_id, stage = await _lose_worker(world, ledger_down=True)
        [reservation_id] = stage.reservation_ids
        backup = world.copy("backup")
        if held == "another reason":
            await world.ledger.reconcile(
                reservation_id=reservation_id,
                actual_amount=Decimal("0.002"),
                settlement_kind="conservative",
                reason="charged by hand",
                occurred_at=datetime.now(UTC),
            )
        else:

            async def die(*args, **kwargs):
                raise RuntimeError("the publisher was lost")

            app, _, _ = _app(world)
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(
                    SessionFinalization, "prepare_terminal_event_for_atomic_transition", die
                )
                await _finish(app, session_id, "orphans")
            await app.aclose()
            world.hours += 1
            world.ledger, backup.ledger = backup.ledger, world.ledger
            if held == "a charge made again since":
                await world.ledger.reconcile(
                    reservation_id=reservation_id,
                    actual_amount=Decimal("0.002"),
                    settlement_kind="conservative",
                    reason=UNKNOWN_POST_DISPATCH_BUDGET_REASON,
                    occurred_at=datetime.now(UTC),
                )
        before = await world.ledger.load_reservation(reservation_id)
        app, hook, _ = _app(world)
        await _assert_blocked(app, session_id)
        assert await world.ledger.load_reservation(reservation_id) == before
        assert hook.stopped == []
        await app.aclose()
        for each in (world, backup):
            await each.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("charges", [1, 2])
def test_a_ledger_restored_from_before_a_compaction_is_never_charged_again(
    charges, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        session_id, stage = await _lose_worker(world, ledger_down=True, point="overflow")
        backup = world.copy("backup")
        published = world.ledger.mark_settlement_event_published
        marked, crashed = [], []

        async def die_after(*args, **kwargs):
            marked.append(await published(*args, **kwargs))
            if len(marked) == charges:
                crashed.append(world.copy("crashed"))
                raise RuntimeError("the recovery was lost")
            return marked[-1]

        app, _, _ = _app(world, point="overflow")
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(world.ledger, "mark_settlement_event_published", die_after)
            await _finish(app, session_id, "orphans")
        await app.aclose()
        reservations = [item.reservation_id for item in marked] + list(stage.reservation_ids)
        # The compaction is charged first, then the call that it ran in.
        assert (marked[0].reservation_id in stage.reservation_ids) is False
        [restarted] = crashed
        restarted.ledger, backup.ledger = backup.ledger, restarted.ledger

        async def durable():
            return (
                [await restarted.ledger.load_reservation(item) for item in reservations],
                await restarted.sessions.load_events(session_id),
            )

        before = await durable()
        epoch = await _epoch(restarted, session_id)
        assert {record.status for record in before[0]} == {"active"}
        assert [event.type for event in before[1]].count(EventType.BUDGET_RECONCILED) == charges
        for entry in ("sweep", "server", "server", "server that recovers"):
            app, hook, _ = _app(restarted, point="overflow")
            status = await _start_up(app, entry)
            assert (status.status, status.blocked_session_count) == ("completed", 1)
            assert hook.stopped == []
            await app.aclose()
        assert await _epoch(restarted, session_id) == epoch
        # The lost recovery's claim still looks live by this process's clock, which a plan
        # reports. By the session store's clock, which decides a takeover, it expired.
        for _ in range(3):
            app, hook, _ = _app(restarted, point="overflow")
            with pytest.raises(ModelCompletionBudgetSettlementPending):
                await _recover(app, session_id)
            await _assert_blocked(app, session_id, RecoveryBlockerCode.ACTIVE_RECOVERY_CLAIM)
            assert await _epoch(restarted, session_id) == epoch
            await app.aclose()
        assert await durable() == before
        for each in (world, restarted, backup):
            await each.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


def test_an_earlier_charge_that_the_ledger_made_again_blocks_only_the_session(tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id = _new_id()
        lost, _, _, _ = await _stop_during_call(
            world, session_id, ledger_down=True, point="overflow", continues=True
        )
        await lost.aclose()
        world.hours += 1
        charged = [
            event.payload["reservation_id"]
            for event in await world.sessions.load_events(session_id)
            if event.type is EventType.BUDGET_RECONCILED
        ]
        # A ledger restored from a backup lost the first charge, then made it again.
        ledger = world.ledger
        settlement = await ledger.load_settlement(budget_settlement_id(charged[0]))
        record = await ledger.load_reservation(charged[0])
        del ledger._settlements[settlement.settlement_id]
        ledger._records[record.reservation_id] = record.model_copy(
            update={"status": "active", "actual_amount": None, "reason": None}
        )
        await ledger.reconcile(
            reservation_id=record.reservation_id,
            actual_amount=record.actual_amount,
            settlement_kind="conservative",
            reason=UNKNOWN_POST_DISPATCH_BUDGET_REASON,
            occurred_at=datetime.now(UTC),
        )
        before = len(await world.sessions.load_events(session_id))
        app, hook, _ = _app(world, point="overflow")
        await _assert_blocked(app, session_id)
        assert len(await world.sessions.load_events(session_id)) == before
        assert hook.stopped == []
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


def _record_charges_as(patch, world: _World, change: dict) -> None:
    """Let the session's events record its charges with other values."""

    query = world.sessions.query_events

    async def altered(*args, **kwargs):
        rows = await query(*args, **kwargs)
        for index, row in enumerate(rows):
            if row.event.type is EventType.BUDGET_RECONCILED:
                payload = {**row.event.payload, **change}
                event = row.event.model_copy(update={"payload": payload})
                rows[index] = row.model_copy(update={"event": event})
        return rows

    patch.setattr(world.sessions, "query_events", altered)


def test_a_recorded_full_charge_counts_in_any_notation(tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world)
        with _ledger_trouble(world, "lost"), pytest.MonkeyPatch.context() as patch:
            app, _, _ = _app(world)
            _record_charges_as(patch, world, {"actual_amount": "2E-3"})
            [result] = await _finish(app, session_id, "orphans")
            assert result.status is SessionStatus.INTERRUPTED
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


async def _attempt(app, session_id: str, entry: str) -> None:
    """One attempt to finish a stopped session whose call the ledger cannot settle."""

    if entry == "startup":
        assert (await _start_up(app, "sweep")).blocked_session_count == 1
        return
    if entry in ("orphans", "abandoned"):
        sweep = {
            "orphans": app.reconcile_orphaned_sessions,  # as the server calls it
            "abandoned": functools.partial(app.recover_abandoned_sessions, inactive_for_seconds=0),
        }[entry]
        [swept] = await sweep()
        assert swept.actions == (IncompleteSessionRecoveryAction.FAILED,)
        return
    with pytest.raises(ModelCompletionBudgetSettlementPending):
        await (_resume if entry == "resume" else _recover)(app, session_id)


@pytest.mark.parametrize("trouble", ["lost", "down"])
@pytest.mark.parametrize("entry", ["orphans", "abandoned", "resume", "recover", "startup"])
def test_attempts_that_cannot_settle_the_call_leave_nothing_behind(
    entry, trouble, tmp_path, caplog
) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        session_id, stage = await _lose_worker(world, ledger_down=True)
        world.hours += 1
        checkpoint = await world.sessions.load_checkpoint(session_id)
        events = await world.sessions.load_events(session_id)
        with _ledger_trouble(world, trouble):
            app, hook, _ = _app(world)
            for _ in range(6):
                await _attempt(app, session_id, entry)
            await app.aclose()
        assert await _epoch(world, session_id) == 1
        assert await world.sessions.load_events(session_id) == events
        assert await world.sessions.load_checkpoint(session_id) == checkpoint
        assert hook.stopped == []
        warned = [item.getMessage() for item in caplog.records if item.levelname == "WARNING"]
        blocked = [line for line in warned if line.startswith("Startup recovery blocked session")]
        # Startup names each blocked session on every start.
        assert len(blocked) == (6 if entry == "startup" else 0)
        [settlement] = [line for line in warned if line not in blocked]
        assert "is unsettled" in settlement
        # The first sweep after the ledger is back finishes the session.
        app, hook, _ = _app(world)
        [result] = await app.reconcile_orphaned_sessions()
        assert result.status is SessionStatus.INTERRUPTED
        assert await app.drain_background_interruptions(timeout_s=10)
        await _assert_stopped_once(world, [hook], session_id, stage)
        await app.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


def _set_clock(app, hours: int) -> None:
    """Let the worker's own clock run ahead of or behind the session store's."""

    app._incomplete_recovery._clock = lambda: datetime.now(UTC) + timedelta(hours=hours)


@pytest.mark.parametrize("app_hours", [-5, 0, 5])
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.store_semantics
def test_the_store_clock_decides_whether_an_unsettled_call_is_refused(
    backend, app_hours, tmp_path, request
) -> None:
    async def scenario() -> None:
        world = _World(backend, tmp_path / "world", request)
        session_id, _ = await _lose_worker(world, ledger_down=True)
        world.hours += 1

        async def durable():
            return (
                await world.sessions.load(session_id),
                await world.sessions.load_checkpoint(session_id),
                await world.sessions.load_events(session_id),
            )

        before = await durable()
        app, _, _ = _app(world)
        _set_clock(app, app_hours)
        with _ledger_trouble(world, "down"):
            for _ in range(2):
                with pytest.raises(ModelCompletionBudgetSettlementPending):
                    await app.recover_incomplete_session(
                        IncompleteSessionRecoveryRequest(
                            session_id=session_id,
                            # The clock of a PostgreSQL store is the database's.
                            inactive_for_seconds=None if backend == "postgres" else 1800,
                        )
                    )
        assert await durable() == before
        await app.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("held", ["a live recovery claim", "recent activity"])
@pytest.mark.parametrize("app_hours", [-5, 0, 5])
def test_a_ledger_outage_does_not_hide_why_a_recovery_is_skipped(app_hours, held, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world, ledger_down=True)
        world.hours += 1
        app, _, _ = _app(world)
        _set_clock(app, app_hours)
        inactive_for_seconds = 7200
        skipped = []

        async def recover() -> None:
            result = await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id, inactive_for_seconds=inactive_for_seconds
                )
            )
            skipped.append(result.actions)

        if held == "recent activity":
            with _ledger_trouble(world, "down"):
                await recover()
        else:
            inactive_for_seconds = None
            charge = RunLimitController.reconcile_manual_model_completion_reservations

            async def meanwhile(self, *args, **kwargs):
                if not kwargs["inspect_only"] and not skipped:
                    with _ledger_trouble(world, "down"):
                        await asyncio.get_running_loop().create_task(
                            recover(), context=contextvars.Context()
                        )
                return await charge(self, *args, **kwargs)

            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(
                    RunLimitController,
                    "reconcile_manual_model_completion_reservations",
                    meanwhile,
                )
                await _recover(app, session_id)
        assert skipped == [(IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,)]
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize(
    "option", [None, "preserve_interaction_id", "manual tool recovery", "execution_to_wait"]
)
def test_only_a_recovery_that_publishes_the_stop_reads_the_ledger_before_its_claim(
    option, tmp_path
) -> None:
    """The others leave the recorded stop, and so its call's budget, to their own paths."""

    class Claiming(Exception):
        pass

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, stage = await _lose_worker(world, ledger_down=True)
        world.hours += 1
        app, _, _ = _app(world)
        recovery = app._incomplete_recovery
        read = []
        load = world.ledger.load_reservation

        async def loaded(reservation_id):
            read.append(reservation_id)
            return await load(reservation_id)

        async def claim(**kwargs):
            raise Claiming

        async def inspected(self, session):
            return object(), True

        async def owned():
            pass

        recover, options = recovery.recover_incomplete_session, {}
        if option == "manual tool recovery":
            recover = recovery.interrupt_incomplete_session_for_manual_tool_recovery
        elif option == "preserve_interaction_id":
            options = {option: "interaction", "before_mutation": owned}
        elif option == "execution_to_wait":
            wait = options[option] = object.__new__(_ExternalExecutionToWait)
            wait.request_loop_policies = ()
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(world.ledger, "load_reservation", loaded)
            patch.setattr(recovery._recovery_ownership, "claim", claim)
            patch.setattr(_ExternalExecutionToWait, "inspect_recovery", inspected)
            with pytest.raises(Claiming):
                await recover(IncompleteSessionRecoveryRequest(session_id=session_id), **options)
        assert set(read) == (set() if option else set(stage.reservation_ids))
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


def test_the_memory_of_logged_calls_is_bounded(monkeypatch, caplog) -> None:
    reported = {(f"session-{number}", "OSError", "ledger_error") for number in range(9_999)}
    monkeypatch.setattr(_run_limits, "_REPORTED_UNSETTLED_CALLS", reported)
    for session_id, remembered in [("one", 10_000), ("one", 10_000), ("two", 1), ("one", 2)]:
        _run_limits._report_unsettled_call(session_id, "OSError", "ledger_error")
        assert len(reported) == remembered
    assert [item.args[0] for item in caplog.records if item.levelname == "WARNING"] == [
        "one",
        "two",
        "one",
    ]


@pytest.mark.parametrize("entry", ["orphans", "abandoned"])
def test_a_sweep_still_warns_about_an_unsettled_budget_that_nothing_else_logged(
    entry, tmp_path, caplog
) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world)
        world.hours += 1
        app, _, _ = _app(world)

        async def unsettled(**kwargs):
            raise ModelCompletionBudgetSettlementPending("Another call is unsettled.")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(app._incomplete_recovery, "recover_incomplete_session_scoped", unsettled)
            await _attempt(app, session_id, entry)
        await app.aclose()
        assert [item.levelname for item in caplog.records if session_id in item.getMessage()] == [
            "WARNING"
        ]

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize(
    "change", [{"actual_amount": "0.0000001"}, {"settlement_kind": "completed"}]
)
def test_only_a_recorded_full_charge_replaces_a_lost_reservation(change, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world)
        with _ledger_trouble(world, "lost"), pytest.MonkeyPatch.context() as patch:
            app, _, _ = _app(world)
            _record_charges_as(patch, world, change)
            await _assert_blocked(app, session_id)
            await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("charged", [False, True])
def test_a_session_store_failure_while_settling_the_call_still_fails_startup(
    charged, tmp_path
) -> None:
    """Fail each call to the session store that settling the call makes, one at a time."""

    async def scenario() -> None:
        stopped = _World("sqlite", tmp_path / "stopped")
        session_id, _ = await _lose_worker(stopped, ledger_down=not charged, point="overflow")
        events = await stopped.sessions.load_events(session_id)
        failed = set()
        inside = contextvars.ContextVar("inside", default=False)
        for fails_at in range(1, 200):
            world = stopped.copy(f"fails-at-{fails_at}")
            app, hook, _ = _app(world, point="overflow")
            calls = []

            def counted(name, real, world=world, calls=calls, fails_at=fails_at):
                @functools.wraps(real)
                async def call(self, *args, **kwargs):
                    if (
                        self is not world.sessions
                        or inside.get()
                        or _run_limits._SESSION_STORE_FAILURES.get() is None
                    ):
                        return await real(self, *args, **kwargs)
                    calls.append(name)
                    if len(calls) == fails_at:
                        raise OSError("the session store is unavailable")
                    token = inside.set(True)
                    try:
                        return await real(self, *args, **kwargs)
                    finally:
                        inside.reset(token)

                return call

            raised = None
            with pytest.MonkeyPatch.context() as patch:
                for name in _methods(world.sessions):
                    real = getattr(SQLiteSessionStore, name)
                    patch.setattr(SQLiteSessionStore, name, counted(name, real))
                try:
                    await _start_up(app, "sweep")
                except OSError as error:
                    raised = str(error)
            status = await app.get_startup_recovery_status()
            assert status.blocked_session_count == 0
            if len(calls) < fails_at:
                assert raised is None
            elif calls[fails_at - 1] == "mark_persisted_event_side_effect_delivered":
                # The event writer leaves an unacknowledged delivery for a later one.
                assert (status.status, raised) == ("completed", None)
            else:
                failed.add(calls[fails_at - 1])
                assert (status.status, raised) == ("failed", "the session store is unavailable")
                world.hours += 1
            if raised is not None and await _epoch(world, session_id) == 1:
                assert await world.sessions.load_events(session_id) == events
                assert hook.stopped == []
            else:
                if raised is not None:
                    await _finish(app, session_id, "recover")
                assert await app.drain_background_interruptions(timeout_s=10)
                await _assert_stopped_after_charges(world, hook, session_id, 2)
            await app.aclose()
            await world.close()
            if len(calls) < fails_at:
                break
        assert len(calls) < fails_at
        assert {"load_session_operation", "query_events"} <= failed
        if not charged:
            assert {
                "append_event",
                "claim_persisted_event_side_effect",
                "load",
                "publish_session_operation",
            } <= failed
        await stopped.close()

    asyncio.run(asyncio.wait_for(scenario(), 300))


def test_a_failed_read_of_a_reservation_event_is_a_session_store_failure(tmp_path) -> None:
    """The one marked store call that no recovery above makes."""

    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, stage = await _lose_worker(world)
        record = await world.ledger.load_reservation(stage.reservation_ids[0])

        async def unavailable(*args, **kwargs):
            raise OSError("the session store is unavailable")

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(world.sessions, "query_events", unavailable)
            with (
                pytest.raises(OSError, match="the session store is unavailable"),
                _run_limits.recovered_call_settlement(session_id),
            ):
                await _run_limits._reserved_billing_identity(world.sessions, record)

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("ledger_down", [False, True])
@pytest.mark.parametrize("entry", ["recover", "orphans", "resume"])
def test_a_stop_whose_stream_failed_to_close_is_published_and_charged_once(
    entry, ledger_down, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        expected = await _worker_ending(world, unclean=True)
        session_id, stage = await _lose_worker(world, unclean=True, ledger_down=ledger_down)
        checkpoint = await world.sessions.load_checkpoint(session_id)
        assert checkpoint["pending_session_interrupt"]["provider_cancellation_failures"]
        app, hook, _ = _app(world)
        if entry == "resume":
            await _until_stopped_by_resume(app, session_id)
        else:
            await _finish(app, session_id, entry)
        await _finish(app, session_id, "recover")
        await _assert_stopped_once(world, [hook], session_id, stage)
        ending = await _state(world, [hook], session_id, stage)
        # A charge that the worker could not make follows the turn.
        assert sorted(ending.pop("events"), key=repr) == sorted(expected.pop("events"), key=repr)
        assert ending == expected
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize(
    "lost", [{}, {"ledger_down": True}, {"turn_recorded": False}, {"unclean": True}], ids=str
)
@pytest.mark.parametrize("entry", ["recover", "orphans", "resume", "plan"])
def test_a_recovery_reports_every_event_it_recorded(entry, lost, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, _ = await _lose_worker(world, **lost)
        before = len(await world.sessions.load_events(session_id))
        app, _, _ = _app(world)
        if entry == "resume":
            said = [Message.text("user", "go")]
            events = await _collect(app.resume(ResumeRequest(session_id=session_id, messages=said)))
            reported = [event.type for event in events]
            reported = reported[: reported.index(EventType.SESSION_INTERRUPTED) + 1]
        elif entry == "plan":
            receipt = await app.execute_recovery(
                RecoveryExecutionRequest(
                    plan=await _plan(app, session_id), execution_id="report-the-stop"
                )
            )
            reported = len(receipt.items[0].event_ids)
        else:
            [result] = await _finish(app, session_id, entry)
            reported = [event.type for event in result.events]
        recorded = [
            event.type
            for event in (await world.sessions.load_events(session_id))[before:]
            if event.type not in _RECEIPTS
        ]
        if entry == "resume":
            recorded = recorded[: recorded.index(EventType.SESSION_INTERRUPTED) + 1]
        assert recorded.count(EventType.BUDGET_RECONCILED) == bool(lost.get("ledger_down"))
        assert reported == (len(recorded) if entry == "plan" else recorded)
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


_RECOVERY_WRITES = [
    "reserve_stalled_run_recovery",
    "fence_run_and_transform_checkpoint",
    "append_events",  # the call's budget is charged
    "publish_interaction_transition",
]
_ONCE = (
    EventType.INTERACTION_INTERRUPTED,
    EventType.SESSION_INTERRUPTED,
    EventType.BUDGET_RECONCILED,
)
_RECEIPTS = ("recovery.plan.item.executed",)
_READS = ("_", "load", "list", "query", "get", "supports", "count", "close", "inspect", "require")


async def _copies_after_each_write(world: _World, act, hook, session_id: str, stage, factory):
    """Run ``act``; return the stores, hooks and releases as each durable write left them."""

    copies: list[tuple[str, _World, dict, int, int]] = []
    seen = [await _state(world, [], session_id, stage), await _epoch(world, session_id)]

    async def copy_if_changed(name: str) -> None:
        now = [await _state(world, [], session_id, stage), await _epoch(world, session_id)]
        if now != seen and len(copies) < len(_RECOVERY_WRITES):
            seen[:] = now
            copy = world.copy(f"after-{len(copies)}")
            copies.append((name, copy, now[0], len(hook.stopped), len(factory.removed)))

    def watched(name: str, write):
        @functools.wraps(write)
        async def watch(self, *args, **kwargs):
            result = await write(self, *args, **kwargs)
            if self is world.sessions or self is world.ledger:
                await copy_if_changed(name)
            return result

        return watch

    with pytest.MonkeyPatch.context() as patch:
        for store in (SQLiteSessionStore, SQLiteBudgetLedger):
            for name, write in list(vars(store).items()):
                if inspect.iscoroutinefunction(write) and not name.startswith(_READS):
                    patch.setattr(store, name, watched(name, write))
        await act()
    return copies


@pytest.mark.parametrize("died", ["claiming", "publishing"])
@pytest.mark.parametrize("entry", ["recover", "orphans"])
def test_a_recovery_that_dies_after_any_write_is_finished_by_the_next(
    entry, died, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        lost = _Factory(resource="deferred", root=tmp_path)
        # The call is not charged yet, so the recovery has every write to make.
        session_id, stage = await _lose_worker(world, ledger_down=True, factory=lost)
        factory = _Factory(resource="deferred", root=tmp_path)
        app, hook, _ = _app(world, factory=factory)
        copies = await _copies_after_each_write(
            world, lambda: _recover(app, session_id), hook, session_id, stage, factory
        )
        await app.aclose()
        await world.close()
        assert [name for name, *_ in copies] == _RECOVERY_WRITES
        half = slice(0, 2) if died == "claiming" else slice(2, None)
        for name, copy, left, hooks, removed in copies[half]:
            assert (hooks, removed) == (0, 0)
            factory = _Factory(resource="deferred", root=tmp_path)
            app, hook, _ = _app(copy, factory=factory)
            if entry == "orphans" and died == "claiming":
                before = await _state(copy, [hook], session_id, stage)
                # As long as its claim runs, the first recovery may still be alive.
                copy.hours -= 1
                await _finish(app, session_id, entry)
                assert await _state(copy, [hook], session_id, stage) == before
                copy.hours += 1
                direct = copy.copy(f"direct-{name}")
            await _finish(app, session_id, entry)
            await _finish(app, session_id, entry)
            ending = await _state(copy, [hook], session_id, stage)
            if entry == "orphans" and died == "claiming":
                there = _Factory(resource="deferred", root=tmp_path)
                app_there, hook_there, _ = _app(direct, factory=there)
                await _finish(app_there, session_id, "recover")
                assert ending == await _state(direct, [hook_there], session_id, stage)
                assert there.removed == ["one"]
                await app_there.aclose()
                await direct.close()
            assert ending["status"] is SessionStatus.INTERRUPTED
            assert (ending["call"], ending["charged"]) == (_INTERRUPTED_CALL, _CHARGED)
            for kind in _ONCE:
                assert _count(ending, kind) == 1, (name, kind)
            # A stop already published is never announced again, as when its worker dies there.
            published = left["status"] is SessionStatus.INTERRUPTED
            assert len(ending["hooks"]) == (0 if published else 1)
            assert len(factory.removed) <= 1 if published else factory.removed == ["one"]
            await app.aclose()
        for _, copy, *_ in copies:
            await copy.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@contextlib.contextmanager
def _held(owner, name: str, app_part):
    """Hold ``app_part``'s next call of ``owner.name`` until ``go`` is set."""

    reached, go = asyncio.Event(), asyncio.Event()
    real = getattr(owner, name)

    async def hold(self, *args, **kwargs):
        if self is app_part and not reached.is_set():
            reached.set()
            await go.wait()
        return await real(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(owner, name, hold)
        patch.setattr("cayu.runtime._session_control.ACTIVE_INTERRUPTED_EVENT_WAIT_ATTEMPTS", 5)
        yield reached, go


async def _assert_stopped_once(world: _World, hooks, session_id: str, stage) -> None:
    ending = await _state(world, hooks, session_id, stage)
    assert ending["status"] is SessionStatus.INTERRUPTED
    assert (ending["call"], ending["charged"]) == (_INTERRUPTED_CALL, _CHARGED)
    assert [_count(ending, kind) for kind in _ONCE] == [1, 1, 1]
    assert [stop["reason"] for stop in ending["hooks"]] == ["Stop the job"]


@pytest.mark.parametrize("rival", ["recover", "orphans", "stop", "resume", "claim expired"])
def test_a_recovery_racing_another_caller_publishes_one_stop(rival, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, stage = await _lose_worker(world)
        app, hook, _ = _app(world)
        other, other_hook, _ = _app(world)
        with _held(
            SessionFinalization,
            "prepare_terminal_event_for_atomic_transition",
            app._session_finalization,
        ) as (reached, go):
            recovery = asyncio.create_task(_recover(app, session_id))
            await asyncio.wait_for(reached.wait(), 30)
            if rival == "recover":
                assert (await _recover(other, session_id)).actions == (
                    IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,
                )
            elif rival == "orphans":
                assert await other.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
            elif rival == "stop":
                with pytest.raises(TimeoutError, match="still finalizing"):
                    await _stop(other, session_id)
            elif rival == "resume":
                with pytest.raises(SessionExecutionInProgress):
                    await _resume(other, session_id)
            else:
                world.hours += 1
                assert (await _recover(other, session_id)).actions == (
                    IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT,
                )
            go.set()
            [outcome] = await asyncio.gather(recovery, return_exceptions=True)
        if rival == "claim expired":
            assert isinstance(outcome, SessionRunFenced)
        else:
            assert outcome.actions == (IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT,)
        await _assert_stopped_once(world, [hook, other_hook], session_id, stage)
        await app.aclose()
        await other.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize(
    "point", ["emit_turn_completed_once", "prepare_terminal_event_for_atomic_transition"]
)
@pytest.mark.parametrize("entry", ["recover", "orphans"])
def test_a_slow_live_worker_racing_recovery_reports_the_one_published_stop(
    entry, point, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id = _new_id()
        other, other_hook, _ = _app(world)
        overtaken = []
        real = getattr(SessionFinalization, point)

        async def slow(self, *args, **kwargs):
            if self is not other._session_finalization and not overtaken:
                world.hours += 1  # The worker still runs, but its lease has expired.
                # Another process recovers it, holding none of the worker's run authority.
                rival = asyncio.get_running_loop().create_task(
                    _finish(other, session_id, entry), context=contextvars.Context()
                )
                overtaken.append(await rival)
            return await real(self, *args, **kwargs)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(SessionFinalization, point, slow)
            app, hook, stage, outcomes = await _stop_during_call(world, session_id, lost=False)
        [[result]] = overtaken
        assert result.actions == (IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT,)
        ran, stopped = outcomes
        # The recovery took over the run, so the worker can add nothing to it.
        assert isinstance(ran, SessionRunFenced), ran
        # The operator hears of the stop that was published, whoever published it.
        assert [event.type for event in stopped] == [EventType.SESSION_INTERRUPTED]
        await _assert_stopped_once(world, [hook, other_hook], session_id, stage)
        ending = await _state(world, [], session_id, stage)
        assert _count(ending, EventType.TURN_COMPLETED) == 1
        await app.aclose()
        await other.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("resource", ["bound", "deferred"])
@pytest.mark.parametrize("entry", ["recover", "orphans"])
def test_recovery_releases_an_environment_once_after_the_stop(resource, entry, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")

        def made() -> _Factory:
            return _Factory(resource=resource, root=tmp_path)

        expected = await _worker_ending(world, factory=made())
        lost = made()
        session_id, stage = await _lose_worker(world, factory=lost)
        factory = made()
        released_as = []
        release = factory.release_deferred_materialization

        async def watch(request):
            released_as.append((await world.sessions.load(session_id)).status)
            return await release(request)

        factory.release_deferred_materialization = watch
        app, hook, _ = _app(world, factory=factory)
        await _finish(app, session_id, entry)
        assert await _state(world, [hook], session_id, stage) == expected
        await _finish(app, session_id, "recover")
        # The session keeps a bound environment. Recovery releases a deferred one.
        assert factory.removed == ([] if resource == "bound" else ["one"])
        assert released_as == ([] if resource == "bound" else [SessionStatus.INTERRUPTED])
        assert lost.removed == []
        assert await _resume(app, session_id) is EventType.SESSION_COMPLETED
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("entry", ["recover_incomplete_session", "recover_abandoned_sessions"])
@pytest.mark.parametrize("task", ["unclaimed", "claimed"])
def test_recovery_leaves_the_task_of_the_stopped_session_as_its_worker_would(
    task, entry, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        expected = await _worker_ending(world, task=task)
        assert expected["task"] is not None
        session_id, stage = await _lose_worker(world, task=task)
        app, hook, _ = _app(world)
        before = await _state(world, [hook], session_id, stage)
        # A sweep leaves a session with an open task to the task's own recovery.
        assert await _finish(app, session_id, "orphans") == ()
        assert await _state(world, [hook], session_id, stage) == before
        [result] = (
            [await _recover(app, session_id)]
            if entry == "recover_incomplete_session"
            else await app.recover_abandoned_sessions(inactive_for_seconds=0)
        )
        assert await _epoch(world, session_id) == 3
        assert result.actions == (IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT,)
        assert await _state(world, [hook], session_id, stage) == expected
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("point", ["compaction", "auxiliary"])
def test_a_stop_during_another_kind_of_call_keeps_its_own_recovery(point, tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, stage = await _lose_worker(world, point=point)
        app, hook, _ = _app(world, point=point)
        session = await world.sessions.load(session_id)
        checkpoint = await world.sessions.load_checkpoint(session_id)
        # The worker settles these calls before it decides the stop.
        active = await world.sessions.load_active_model_completion_stage(session_id)
        assert active is None or active.stage.state == "completed"
        recovery = app._incomplete_recovery
        assert await recovery.decided_stop_model_call(session, checkpoint) is None
        [result] = await _finish(app, session_id, "recover")
        assert result.actions == (IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT,)
        ending = await _state(world, [hook], session_id, stage)
        assert ending["status"] is SessionStatus.INTERRUPTED
        assert _count(ending, EventType.SESSION_INTERRUPTED) == len(ending["hooks"]) == 1
        assert [charge[:2] for charge in ending["charged"]] == [("reconciled", Decimal("0.002"))]
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


class _OperationProvider(_ReconnectableProvider):
    execution_profile_identity = _identity("operations")

    def __init__(self) -> None:
        super().__init__(background=True)
        self.adapter = _InterruptibleOperationAdapter()


def test_a_provider_operation_that_owns_the_call_keeps_its_own_cancellation(tmp_path) -> None:
    async def scenario() -> None:
        world = _World("sqlite", tmp_path / "world")
        session_id, lost = _new_id(), _OperationProvider()
        copies = []
        cancel = lost.adapter.cancel

        async def die_while_cancelling(state):
            copies.append(world.copy("lost"))
            return await cancel(state)

        lost.adapter.cancel = die_while_cancelling
        app, _, stage, _ = await _stop_during_call(world, session_id, operation=lost)
        await app.aclose()
        await world.close()
        [world] = copies
        provider = _OperationProvider()
        app, hook, _ = _app(world, provider=provider)
        session = await world.sessions.load(session_id)
        checkpoint = await world.sessions.load_checkpoint(session_id)
        assert session.status is SessionStatus.INTERRUPTING
        assert await app._incomplete_recovery.decided_stop_model_call(session, checkpoint) is None
        [result] = await _finish(app, session_id, "recover")
        assert result.actions == (IncompleteSessionRecoveryAction.FINALIZED_INTERRUPT,)
        ending = await _state(world, [hook], session_id, stage)
        # Its cancellation pauses the interaction and keeps the call and its reservation.
        assert (ending["call"], ending["active"]) == (None, "in_flight")
        assert ending["charged"] == [("active", None, None)]
        assert _count(ending, EventType.PROVIDER_OPERATION_CANCEL_RESOLVED) == 1
        assert _count(ending, EventType.INTERACTION_PAUSED) == 1
        assert _count(ending, EventType.SESSION_INTERRUPTED) == len(ending["hooks"]) == 1
        await app.aclose()
        await world.close()

    asyncio.run(asyncio.wait_for(scenario(), 60))


def test_a_decided_stop_leaves_an_owned_call_to_its_provider_operation(tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        session_id, stage = await _lose_worker(world)
        app, hook, _ = _app(world)

        async def owned(store, active) -> bool:
            return True

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(
                "cayu.runtime._incomplete_session_recovery"
                "._provider_operation_owns_model_completion",
                owned,
            )
            with pytest.raises(ModelCompletionManualRecoveryRequired):
                await _recover(app, session_id)
        ending = await _state(world, [hook], session_id, stage)
        assert (ending["status"], ending["active"]) == (SessionStatus.INTERRUPTING, "in_flight")
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


def test_a_plan_offers_the_recovery_that_publishes_the_stop(tmp_path) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        expected = await _worker_ending(world)
        session_id, stage = await _lose_worker(world)
        app, hook, _ = _app(world)
        before = await _state(world, [hook], session_id, stage)
        plan = await _plan(app, session_id)
        [item] = plan.items
        # No operator decision: the recorded stop refuses any other outcome for its call.
        assert item.allowed_actions == (
            RecoveryPlanAction.LEAVE_INTACT,
            RecoveryPlanAction.AUTOMATIC_REPAIR,
        )
        assert item.blockers == ()
        assert await _state(world, [hook], session_id, stage) == before
        receipt = await app.execute_recovery(
            RecoveryExecutionRequest(plan=plan, execution_id="publish-the-stop")
        )
        assert await app.drain_background_interruptions(timeout_s=10)
        assert receipt.items[0].status is RecoveryItemExecutionStatus.EXECUTED
        assert receipt.items[0].final_session_status is SessionStatus.INTERRUPTED
        ending = await _state(world, [hook], session_id, stage)
        events = [event for event in ending.pop("events") if event[0] not in _RECEIPTS]
        assert events == expected.pop("events")
        assert ending == expected
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))


@pytest.mark.parametrize("task", ["unclaimed", "claimed", "expired"])
def test_a_plan_hands_off_the_task_of_the_stopped_session_once_its_lease_expired(
    task, tmp_path
) -> None:
    async def scenario() -> None:
        world = _World("memory", tmp_path / "world")
        lease = "claimed" if task == "expired" else task
        session_id, stage = await _lose_worker(world, task=lease)
        app, hook, _ = _app(world)
        if task == "expired":
            world.hours += 2
        plan = await _plan(app, session_id)
        [item] = plan.items
        if task != "expired":
            assert item.allowed_actions == (RecoveryPlanAction.LEAVE_INTACT,)
            await app.aclose()
            return
        assert item.allowed_actions == (
            RecoveryPlanAction.LEAVE_INTACT,
            RecoveryPlanAction.AUTOMATIC_REPAIR,
        )
        assert item.blockers == ()
        assert [claim.ownership_status for claim in item.task_claims] == ["expired"]
        receipt = await app.execute_recovery(
            RecoveryExecutionRequest(plan=plan, execution_id="stop-and-hand-off")
        )
        assert await app.drain_background_interruptions(timeout_s=10)
        assert receipt.items[0].status is RecoveryItemExecutionStatus.EXECUTED
        await _assert_stopped_once(world, [hook], session_id, stage)
        left = await world.tasks.load_task(f"job-{session_id}")
        # No worker holds the task, and the next one continues it.
        assert (left.status, left.worker_id, left.lease_expires_at) == (
            TaskStatus.RUNNING,
            None,
            None,
        )
        continued = []

        async def continue_task(app, task, worker_id):
            continued.append(task.id)
            return TaskHandlerOutcome.SESSION_INTERRUPTED

        await run_task_worker(
            app,
            world.tasks,
            continue_task,
            worker_id="next-worker",
            max_tasks=1,
            poll_interval_s=0.01,
            recovered_interrupted_task_handler=continue_task,
        )
        assert continued == [left.id]
        await app.aclose()

    asyncio.run(asyncio.wait_for(scenario(), 60))

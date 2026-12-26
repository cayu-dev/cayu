"""A model-step stop owes its terminal evidence even after a consumer disconnects."""

from contextlib import aclosing
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import pytest
from tests.core.test_run_limit_elapsed_in_flight import only
from tests.core.test_run_limit_finish import ReadTool
from tests.runtime.runtime_compaction_support import compaction_price_book
from tests.runtime.runtime_provider_support import FakeProvider

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, SessionStatus
from cayu.budgets import BudgetLimit, BudgetPolicy, BudgetReservation
from cayu.budgets.run_limits import RunLimits
from cayu.context import CheckpointCompactionContextPolicy, ModelCompactor
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.sessions import InMemorySessionStore
from cayu.sessions._paired_writes import unsettled_owed_decision
from cayu.storage import SQLiteSessionStore


@pytest.mark.anyio
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(
    "close_at", [None, EventType.INTERACTION_INTERRUPTED, EventType.TURN_COMPLETED]
)
async def test_close_after_model_step_limit_commits(backend, close_at, sqlite_resources):
    async with sqlite_resources as resources:
        store = (
            InMemorySessionStore()
            if backend == "memory"
            else resources.own(SQLiteSessionStore(resources.path()))
        )
        app = CayuApp(session_store=store, enable_logging=False)
        provider = ScriptedModelProvider(
            [
                ModelStreamEvent.tool_call(id="read-1", name="read", arguments={}),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ]
        )
        app.register_provider(provider, default=True)
        tool = ReadTool()
        app.register_agent(AgentSpec(name="helper", model="fake"), tools=[tool])
        sid = "limit-close"
        stream = app.run(
            RunRequest(
                session_id=sid,
                agent_name="helper",
                messages=[Message.text("user", "Read the answer")],
                max_steps=1,
            )
        )
        try:
            try:
                async for event in stream:
                    if event.type is close_at:
                        assert (await store.load(sid)).status is SessionStatus.INTERRUPTED
                        break
                else:
                    assert close_at is None
            finally:
                await stream.aclose()
            assert await app.drain_recovery_cleanups(timeout_s=5)
            assert await app.drain_environment_cleanups(timeout_s=5)
            assert tool.calls == 1
            assert (await store.load(sid)).status is SessionStatus.INTERRUPTED
            events = await store.load_events(sid)
            types = [e.type for e in events]
            assert types.count(EventType.SESSION_LIMIT_REACHED) == 1
            assert types.count(EventType.INTERACTION_INTERRUPTED) == 1
            stops = [e for e in events if e.type is EventType.SESSION_INTERRUPTED]
            assert len(stops) == 1, [str(t) for t in types[-5:]]
            assert stops[0].payload["interruption_type"] == "limit_reached"
            assert stops[0].payload["limit"] == "model_steps"
            assert types.count(EventType.TURN_COMPLETED) == 1
        finally:
            await app.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("reservation", [False, True], ids=["compaction", "reservation"])
async def test_close_after_model_step_budget_stop(backend, reservation, sqlite_resources):
    # Compaction either exhausts the budget or leaves too little for the main reservation.
    limit = BudgetLimit(
        scope="app",
        max_estimated_cost=Decimal("0.000025" if reservation else "0.00002"),
        pricing=compaction_price_book(),
        reservation=BudgetReservation(max_input_tokens=10, max_output_tokens=0)
        if reservation
        else None,
    )
    compactor = FakeProvider(
        [
            ModelStreamEvent.text_delta("summary"),
            ModelStreamEvent.completed({"usage": {"input_tokens": 20, "output_tokens": 0}}),
        ]
    )
    provider = FakeProvider([])
    sid = "model-step-budget-stop"
    request = RunRequest(
        session_id=sid,
        agent_name="helper",
        messages=[
            Message.text("user", "old"),
            Message.text("assistant", "old answer"),
            Message.text("user", "current"),
        ],
    )
    async with sqlite_resources as resources:
        store = (
            InMemorySessionStore()
            if backend == "memory"
            else resources.own(SQLiteSessionStore(resources.path()))
        )
        async with CayuApp(
            session_store=store, budget_policy=BudgetPolicy(limits=(limit,)), enable_logging=False
        ) as app:
            app.register_provider(provider, default=True)
            app.register_agent(
                AgentSpec(name="helper", model="fake-model"),
                context_policy=CheckpointCompactionContextPolicy(
                    compactor=ModelCompactor(provider=compactor, model="summary-model"),
                    max_user_turns=1,
                    compact_after_messages=2,
                ),
            )
            async with aclosing(app.run(request)) as stream:
                async for event in stream:
                    if event.type is EventType.INTERACTION_INTERRUPTED:
                        assert (await store.load(sid)).status is SessionStatus.INTERRUPTED
                        break
                else:
                    pytest.fail("Expected a committed budget interruption")
            assert await app.drain_recovery_cleanups(timeout_s=5)
            assert await app.drain_environment_cleanups(timeout_s=5)
            assert len(compactor.requests) == 1
            assert not provider.requests
            events = await store.load_events(sid)
            types = [event.type for event in events]
            assert types.count(EventType.BUDGET_RESERVATION_FAILED) == int(reservation)
            assert types.count(EventType.BUDGET_LIMIT_REACHED) == 1
            assert types.count(EventType.SESSION_LIMIT_REACHED) == 1
            assert types.count(EventType.INTERACTION_INTERRUPTED) == 1
            assert types.count(EventType.TURN_COMPLETED) == 1
            assert types.count(EventType.SESSION_INTERRUPTED) == 1
            assert events[-1].payload["limit"] == "estimated_cost"


@pytest.mark.anyio
async def test_elapsed_limit_does_not_replace_budget_reservation_stop(sqlite_resources):
    now = datetime.now(UTC)
    limit = BudgetLimit(
        scope="app",
        max_estimated_cost=Decimal("0.000005"),
        pricing=compaction_price_book(),
        reservation=BudgetReservation(max_input_tokens=10, max_output_tokens=0),
    )
    provider = FakeProvider([])
    sid = "reservation-stop"
    request = RunRequest(
        session_id=sid,
        agent_name="helper",
        messages=[Message.text("user", "Answer")],
        limits=RunLimits(scope="session", max_elapsed_seconds=60),
    )
    async with sqlite_resources as resources:
        store = resources.own(SQLiteSessionStore(resources.path()))
        async with CayuApp(
            session_store=store,
            budget_policy=BudgetPolicy(limits=(limit,)),
            clock=lambda: now,
            enable_logging=False,
        ) as app:
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="helper", model="fake-model"))
            decision = None
            async for event in app.run(request):
                if event.type is EventType.TURN_COMPLETED:
                    decision = unsettled_owed_decision(await store.load_checkpoint(sid))
                    # The consumer resumes after the elapsed limit has passed.
                    now += timedelta(seconds=61)
            assert decision is not None
            assert not provider.requests
            events = await store.load_events(sid)
            assert only(events, EventType.BUDGET_RESERVATION_FAILED)
            reached = only(events, EventType.SESSION_LIMIT_REACHED)
            assert reached.payload["limit"] == "estimated_cost"
            stop = only(events, EventType.SESSION_INTERRUPTED)
            assert stop.payload["limit"] == "estimated_cost"
            assert stop.id == decision.terminal_event_id
            assert unsettled_owed_decision(await store.load_checkpoint(sid)) is None
            assert (await store.load(sid)).run_epoch > decision.run_epoch

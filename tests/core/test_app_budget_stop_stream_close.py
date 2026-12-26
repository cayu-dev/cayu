"""A committed policy-budget stop must publish its session outcome even on disconnect."""

from contextlib import aclosing
from decimal import Decimal

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, SessionStatus
from cayu.budgets import BudgetLimit, BudgetPolicy, ModelPrice, PriceBook
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.sessions import InMemorySessionStore
from cayu.storage import SQLiteSessionStore


@pytest.mark.anyio
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("close_after_stop", [False, True])
async def test_app_budget_stop_publishes_after_interaction_interrupt(
    backend, close_after_stop, sqlite_resources
):
    async with sqlite_resources as resources:
        store = (
            InMemorySessionStore()
            if backend == "memory"
            else resources.own(SQLiteSessionStore(resources.path()))
        )
        price = ModelPrice.fixed(
            provider_name="scripted",
            model="model",
            input_per_million=Decimal("1"),
            output_per_million=Decimal("10"),
        )
        limit = BudgetLimit(
            scope="app", max_estimated_cost=Decimal("0.00002"), pricing=PriceBook(prices=(price,))
        )
        policy = BudgetPolicy(limits=(limit,))
        provider = ScriptedModelProvider(
            [
                ModelStreamEvent.text_delta("A long answer"),
                ModelStreamEvent.completed({"usage": {"input_tokens": 1, "output_tokens": 10}}),
            ]
        )
        async with CayuApp(session_store=store, budget_policy=policy, enable_logging=False) as app:
            app.register_provider(provider, default=True)
            app.register_agent(AgentSpec(name="agent", model="model"))
            sid = "budget-stop"
            request = RunRequest(
                session_id=sid, agent_name="agent", messages=[Message.text("user", "Answer")]
            )
            async with aclosing(app.run(request)) as stream:
                async for event in stream:
                    if close_after_stop and event.type is EventType.INTERACTION_INTERRUPTED:
                        assert (await store.load(sid)).status is SessionStatus.INTERRUPTED
                        break
                else:
                    assert not close_after_stop
            assert await app.drain_recovery_cleanups(timeout_s=5)
            assert await app.drain_environment_cleanups(timeout_s=5)
            assert len(provider.requests) == 1
            assert (await store.load(sid)).status is SessionStatus.INTERRUPTED
            events = await store.load_events(sid)
            types = [e.type for e in events]
            assert types.count(EventType.BUDGET_LIMIT_REACHED) == 1
            assert types.count(EventType.SESSION_LIMIT_REACHED) == 1
            assert types.count(EventType.INTERACTION_INTERRUPTED) == 1
            assert types.count(EventType.SESSION_INTERRUPTED) == 1, [t.value for t in types[-6:]]
            assert types.count(EventType.TURN_COMPLETED) == 1
            assert events[-1].payload["limit"] == "estimated_cost"

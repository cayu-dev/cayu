import asyncio
import multiprocessing
import os

import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.budgets import (
    BudgetLimit,
    BudgetReservation,
    InMemoryBudgetLedger,
    InMemoryBudgetStore,
    default_price_book,
)
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelContextOverflowError, ModelProviderError, ModelStreamEvent
from cayu.sessions import EventQuery, InMemorySessionStore, run_to_completion
from cayu.storage.budget_ledger import SQLiteBudgetLedger
from cayu.storage.sqlite import SQLiteSessionStore

_COMPLETE = ModelStreamEvent.completed(
    {"finish_reason": "stop", "usage": {"input_tokens": 10, "output_tokens": 10}}
)


class _Provider(ScriptedModelProvider):
    case = "ok"
    in_stream: asyncio.Event

    async def stream(self, request):
        self.requests.append(request)
        if len(self.requests) == 1:
            if self.case == "refused":
                raise ModelProviderError("refused", provider="anthropic", status_code=401)
            if self.case == "outage":
                raise ModelProviderError("unavailable", provider="anthropic", status_code=500)
            if self.case == "search":
                yield ModelStreamEvent.hosted_tool_call(
                    {
                        "tool_type": "web_search",
                        "hosted_tool": "web_search",
                        "call_id": "search",
                        "status": "outcome_unknown",
                    }
                )
                raise ConnectionError("dropped")
            yield ModelStreamEvent.text_delta("Hello")
            if self.case == "exit":
                os._exit(17)
            if self.case == "cancel":
                self.in_stream.set()
                await asyncio.Event().wait()
            if self.case == "frame":
                yield ModelStreamEvent.error(
                    "failed",
                    cause=ModelProviderError("failed", provider="anthropic", status_code=500),
                )
                return
            if self.case == "group":
                raise ExceptionGroup("stream", [ConnectionError("dropped")])
            if self.case == "overflow":
                raise ModelContextOverflowError(
                    "request too long", provider="anthropic", status_code=400
                )
            if self.case == "partial":
                raise ConnectionError("dropped")
            if self.case in {"retry", "permissive"}:
                raise ModelProviderError("failed", provider="anthropic", status_code=500)
            if self.case == "missing":
                yield ModelStreamEvent.completed({"finish_reason": "stop"})
                return
        yield ModelStreamEvent.text_delta("Done")
        yield _COMPLETE


@pytest.mark.anyio
@pytest.mark.parametrize("backend", ["memory", "separate", "sqlite", "postgres"])
@pytest.mark.parametrize(
    "case",
    [
        "cancel",
        "frame",
        "overflow",
        "group",
        "partial",
        "search",
        "refused",
        "missing",
        "retry",
        "outage",
        "permissive",
    ],
)
async def test_interrupted_cost_stops_only_strict_unreserved_calls(
    tmp_path, request, backend, case
):
    if backend in {"memory", "separate"}:
        store = InMemorySessionStore()
    elif backend == "sqlite":
        store = SQLiteSessionStore(tmp_path / "cost.sqlite")
    else:
        from cayu.storage import PostgresSessionStore
        from cayu.storage.migrations import SchemaMode

        store = PostgresSessionStore(
            request.getfixturevalue("postgres_test_dsn"), schema_mode=SchemaMode.CREATE
        )
    provider = _Provider(events=[], name="anthropic")
    provider.case = case
    app = CayuApp(
        session_store=store,
        budget_store=InMemoryBudgetStore() if backend == "separate" else None,
        budget_ledger=InMemoryBudgetLedger(),
    )
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="claude-opus-5-5", provider_name="anthropic")
    )
    limit = BudgetLimit.usd(5, scope="app", allow_unpriced=case == "permissive")

    async def run(sid):
        return await run_to_completion(
            app,
            RunRequest(
                agent_name="assistant",
                session_id=sid,
                messages=[Message.text("user", "hi")],
                budget_limits=(limit,),
            ),
        )

    try:
        if case == "cancel":
            provider.in_stream = asyncio.Event()
            task = asyncio.create_task(run("first"))
            try:
                await asyncio.wait_for(provider.in_stream.wait(), timeout=30)
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
        else:
            await run("first")
        totals = (await app.get_sessions_cost(EventQuery(), default_price_book())).totals
        retried = case in {"permissive", "outage"}
        assert len(provider.requests) == 1 + int(retried)
        assert totals.model_steps == int(case != "refused") + int(case == "permissive")
        assert totals.unpriced_model_steps == int(case not in {"refused", "outage"})
        assert totals.unpriced_auxiliary_attempts == 0
        before = len(provider.requests)
        outcome = await run("second")
        blocked = case not in {"refused", "outage", "permissive"}
        assert len(provider.requests) == before + int(not blocked)
        if blocked:
            diagnostic = (
                "missing or invalid completion usage"
                if case == "missing"
                else "broke off before reporting usage"
            )
            assert any(
                event.type == EventType.SESSION_LIMIT_REACHED and diagnostic in str(event.payload)
                for event in outcome.events
            )
    finally:
        await app.aclose()


def _exit_after_output(folder):
    async def run():
        provider = _Provider(events=[], name="anthropic")
        provider.case = "exit"
        app = CayuApp(
            session_store=SQLiteSessionStore(folder / "sessions.db"),
            budget_ledger=SQLiteBudgetLedger(folder / "ledger.db"),
        )
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="claude-opus-5-5", provider_name="anthropic")
        )
        await run_to_completion(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="lost",
                messages=[Message.text("user", "hi")],
                budget_limits=(
                    BudgetLimit.usd(
                        5,
                        scope="app",
                        reservation=BudgetReservation(
                            max_input_tokens=1000, max_output_tokens=1000
                        ),
                    ),
                ),
            ),
        )

    asyncio.run(run())


def test_a_killed_worker_leaves_its_reservation_in_force(tmp_path):
    worker = multiprocessing.get_context("spawn").Process(
        target=_exit_after_output, args=(tmp_path,)
    )
    worker.start()
    worker.join(90)
    if worker.is_alive():
        worker.kill()
        worker.join()
    assert worker.exitcode == 17

    async def read():
        ledger = SQLiteBudgetLedger(tmp_path / "ledger.db")
        try:
            [entry] = (await ledger.list_reservations(scope="app", key=None)).entries
            assert entry.counted > 0
        finally:
            await ledger.close()

    asyncio.run(read())

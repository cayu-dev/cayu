"""Usage that the session store refuses was spent all the same: no more work, and it's unknown."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any

import httpx
import pytest
from fastapi import FastAPI

from cayu import CayuApp, RunRequest
from cayu.budgets import BudgetLimit, ModelPrice, PriceBook
from cayu.deadlines import ExecutionDeadline
from cayu.events import Event
from cayu.external_agents import (
    ExternalAgentBudgetExceeded,
    ExternalAgentError,
    ExternalAgentEvent,
    run_external_agent,
)
from cayu.external_agents.server import ExternalAgentGateway, ExternalModelRoute
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.tasks import InMemoryTaskStore, TaskQuery, TaskStatus

_STEP = {"input_tokens": 1_000_000, "output_tokens": 0}  # A dollar.
_REPORT = {**_STEP, "input_tokens": 7, "cost_status": "reported", "cost_usd": "1"}


class _Refusal:
    """The store refuses the event with this many input tokens, or fails on it first."""

    tokens = 0
    fails_first = False
    tries = 0

    def __init__(self, store: Any) -> None:
        # The store itself, not a subclass: that couldn't enforce who has the run.
        for name in ("append_event", "append_events", "append_event_and_claim_side_effect"):
            setattr(store, name, self._watched(getattr(store, name)))

    def _watched(self, append: Any) -> Any:
        async def call(session_id: str, given: Any, **options: Any) -> Any:
            for event in given if isinstance(given, list) else [given]:
                self._look_at(event)
            return await append(session_id, given, **options)

        return call

    def _look_at(self, event: Event) -> None:
        if self.tokens and event.payload.get("usage", {}).get("input_tokens") == self.tokens:
            self.tries += 1
            if self.fails_first and self.tries == 1:
                raise OSError("The store is away.")
            raise ValueError("Not this one.")


class _Adapter:
    name, provider_name, model = "scripted", "test", "model"

    def __init__(self, stream: Any) -> None:
        self.stream = stream


def _app() -> tuple[CayuApp, _Refusal]:
    store = InMemorySessionStore()
    app = CayuApp(session_store=store, task_store=InMemoryTaskStore(), enable_logging=False)
    return app, _Refusal(store)


def _request() -> RunRequest:
    price = ModelPrice.fixed(
        provider_name="test",
        model="model",
        input_per_million=Decimal(1),
        output_per_million=Decimal(1),
    )
    limit = BudgetLimit.usd("5", pricing=PriceBook(prices=(price,)))
    return RunRequest(
        agent_name="test",
        messages=[],
        execution_deadline=ExecutionDeadline.after(60),
        budget_limits=(limit.model_copy(update={"scope": "agent", "key": "test"}),),
    )


async def _left(app: CayuApp) -> tuple[Any, Any, list[dict[str, Any]]]:
    assert app.task_store is not None
    [task] = await app.task_store.list_tasks(TaskQuery())
    assert task.session_id is not None
    session = await app.session_store.load(task.session_id)
    events = await app.session_store.load_events(task.session_id)
    return session, task, [event.payload for event in events if "usage" in event.payload]


async def _next_run_is_refused(app: CayuApp) -> bool:
    """Whether the agent's budget sees a step of the run before that it can't price."""

    started = []

    async def stream(_context: Any) -> AsyncIterator[ExternalAgentEvent]:
        started.append(1)
        yield ExternalAgentEvent("usage", {"input_tokens": 1, "output_tokens": 0}, "next")
        yield ExternalAgentEvent("result", {"output": "done"}, "result")

    try:
        await run_external_agent(app, _request(), _Adapter(stream), prompt="go")
    except ExternalAgentBudgetExceeded:
        return not started
    return False


def test_no_tool_is_allowed_after_usage_was_refused() -> None:
    async def scenario() -> None:
        app, refusal = _app()
        refusal.tokens = _STEP["input_tokens"]
        allowed: list[Any] = []

        async def stream(context: Any) -> AsyncIterator[ExternalAgentEvent]:
            allowed.append(await context.allow_tool("Read", {}, "before"))
            try:
                yield ExternalAgentEvent("usage", _STEP, "step")
            finally:
                # A request that came with the step, and is looked at after it.
                try:
                    allowed.append(await context.allow_tool("Read", {}, "after"))
                except ExternalAgentError as refused:
                    allowed.append(refused.codes)

        async def authorize(*_: Any) -> bool:
            return True

        with pytest.raises(ExternalAgentError) as failed:
            await run_external_agent(
                app, _request(), _Adapter(stream), prompt="go", authorize=authorize
            )
        codes = {"observation": "usage", "reason": "refused_by_store"}
        assert failed.value.codes == codes and allowed == [True, codes]
        session, task, usage = await _left(app)
        assert (session.status, task.status) == (SessionStatus.FAILED, TaskStatus.FAILED)
        assert [step["usage"] for step in usage] == [{}]
        assert await _next_run_is_refused(app)

    asyncio.run(scenario())


@pytest.mark.parametrize("first", ["is refused", "fails, and is refused at the end"])
def test_a_refused_gateway_receipt_is_a_step_of_unknown_cost(first: str) -> None:
    app, refusal = _app()
    refusal.tokens, refusal.fails_first = _STEP["input_tokens"], first.startswith("fails")
    calls, statuses = _run_with_gateway(app, report=False)
    # The model answered once. The guest gets neither that answer nor another call.
    assert (calls, statuses) == (1, [500, 403])

    async def after() -> None:
        session, task, usage = await _left(app)
        assert (session.status, task.status) == (SessionStatus.FAILED, TaskStatus.FAILED)
        assert [step["usage"] for step in usage] == [{}]
        assert await _next_run_is_refused(app)

    asyncio.run(after())


def test_a_refused_report_of_the_sdk_adds_nothing_to_the_gateways_receipts() -> None:
    app, refusal = _app()
    refusal.tokens = _REPORT["input_tokens"]
    calls, statuses = _run_with_gateway(app, report=True)
    assert (calls, statuses) == (2, [200, 200]) and refusal.tries

    async def after() -> None:
        session, _, usage = await _left(app)
        assert session.status is SessionStatus.FAILED
        # Both receipts are there with their cost, and nothing is said to be unknown.
        assert [step["usage"]["input_tokens"] for step in usage] == [1_000_000, 1_000_000]
        assert not await _next_run_is_refused(app)

    asyncio.run(after())


def _run_with_gateway(app: CayuApp, *, report: bool) -> tuple[int, list[int]]:
    calls: list[Any] = []
    statuses: list[int] = []

    def answers(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={"model": "model", "usage": _STEP})

    async def scenario() -> None:
        async with httpx.AsyncClient(transport=httpx.MockTransport(answers)) as upstream:
            gateway = ExternalAgentGateway(
                client=upstream,
                public_base_url="http://gateway",
                routes={"model": ExternalModelRoute("https://model.test", {}, ("/responses",))},
            )
            surface = FastAPI()
            surface.include_router(gateway.router)
            transport = httpx.ASGITransport(app=surface, raise_app_exceptions=False)
            async with httpx.AsyncClient(transport=transport) as guest:

                async def stream(context: Any) -> AsyncIterator[ExternalAgentEvent]:
                    async with gateway.grant(
                        context, route="model", models=frozenset({"model"})
                    ) as grant:
                        for _ in range(2):
                            response = await guest.post(
                                grant.model_base_url + "/responses",
                                headers={"Authorization": f"Bearer {grant.token}"},
                                json={"model": "model"},
                            )
                            statuses.append(response.status_code)
                    if report:
                        yield ExternalAgentEvent("usage", _REPORT, "sdk", counts_as_request=False)
                    yield ExternalAgentEvent("result", {"output": "done"}, "result")

                with pytest.raises(ExternalAgentError):
                    await run_external_agent(app, _request(), _Adapter(stream), prompt="go")

    asyncio.run(scenario())
    return len(calls), statuses

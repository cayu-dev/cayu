"""A knowledge recheck's cap priced from a Cayu Gateway's catalog as it refreshes."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from tests.core.test_ceiling_gateway_prices import MODEL, Gateway
from tests.core.test_ceiling_gateway_prices import clock as clock
from tests.core.test_knowledge_agent_checks import SCOPE, _entry, _pass

from cayu._fork_controller_errors import ForkControllerDenied
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.budgets import BudgetLimit, BudgetReservation, ModelPrice, default_price_book
from cayu.budgets.base import session_budget_inspection
from cayu.context.structured_output import STRUCTURED_OUTPUT_TOOL_NAME
from cayu.events import EventType
from cayu.fork_controllers import gateway_fork_cap_pricing
from cayu.knowledge._recheck_caps import KnowledgeRecheckCaps
from cayu.knowledge.agent_checks import agent_knowledge_check
from cayu.knowledge.checks import KnowledgeChecks
from cayu.notices import InMemoryNoticeStore
from cayu.providers import GatewayPrices, GatewayPricesUnavailable
from cayu.sessions.queries import SessionQuery
from cayu.storage import InMemoryKnowledgeStore

pytestmark = pytest.mark.anyio

AGENT = "rechecker"
STEP = BudgetReservation(max_input_tokens=20_000, max_output_tokens=2_000)


def _verdict(request: httpx.Request) -> httpx.Response:
    """The Gateway's model answering still_correct through the structured-output tool."""

    model = json.loads(request.content)["model"]
    arguments = json.dumps(
        {"output": {"outcome": "still_correct", "reason": "Read it.", "evidence": "It holds."}}
    )
    call = {
        "index": 0,
        "id": "verdict",
        "type": "function",
        "function": {"name": STRUCTURED_OUTPUT_TOOL_NAME, "arguments": arguments},
    }
    chunks = [
        {
            "id": "generation",
            "model": model,
            "choices": [{"index": 0, "delta": {"tool_calls": [call]}, "finish_reason": None}],
        },
        {
            "id": "generation",
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
        },
    ]
    body = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=httpx.ByteStream(body.encode())
    )


class Answering(Gateway):
    async def _handle(self, request: httpx.Request) -> httpx.Response:
        if request.method != "GET":
            self.posts += 1
            return _verdict(request)
        return await super()._handle(request)


_APPS: list[CayuApp] = []


@pytest.fixture(autouse=True)
async def _close_apps():
    yield
    while _APPS:
        await _APPS.pop().aclose()


def _app(upstream: Gateway) -> CayuApp:
    app = CayuApp(enable_logging=False)
    _APPS.append(app)
    app.register_provider(upstream.provider, default=True)
    app.register_agent(
        AgentSpec(
            name=AGENT,
            model=MODEL,
            provider_options={"cayu_gateway": {"max_completion_tokens": 32}},
        )
    )
    return app


def _checks(
    app: CayuApp,
    upstream: Gateway | None,
    *,
    timeout_seconds: float = 30,
    pricing: Any = None,
) -> KnowledgeChecks:
    if pricing is None and upstream is not None:
        pricing = gateway_fork_cap_pricing([GatewayPrices(upstream.provider)])
    check = agent_knowledge_check(
        id="file-notes",
        reason="function_changed",
        app=app,
        agent_name=AGENT,
        budget="knowledge-rechecks",
        cap=BudgetLimit.usd(1, reservation=STEP),
        cap_pricing=pricing,
        timeout_seconds=timeout_seconds,
        basis_kinds={"file"},
    )
    return KnowledgeChecks([check])


async def _recheck(app: CayuApp, checks: KnowledgeChecks) -> tuple[Any, list[Any]]:
    knowledge, notices = InMemoryKnowledgeStore(), InMemoryNoticeStore()
    await knowledge.create_entry(_entry(), access_scope=SCOPE)
    await _pass(knowledge, notices, checks).run()
    listed = await app.session_store.list_sessions(SessionQuery(agent_name=AGENT))
    [session] = listed.sessions
    confirmed = await knowledge.read_confirmation("parse-note", access_scope=SCOPE)
    return confirmed, await app.session_store.load_events(session.id)


async def test_a_cap_priced_from_the_catalog_reserves_and_runs_the_recheck() -> None:
    upstream = Answering()
    app = _app(upstream)
    confirmed, events = await _recheck(app, _checks(app, upstream))
    assert confirmed is not None and upstream.posts == 1 and upstream.reads == 1
    inspection = session_budget_inspection(events)
    assert inspection.reservation_count == 1 and inspection.pending_reservation_count == 0


async def test_without_cap_pricing_a_gateway_model_is_refused_before_it_is_sent() -> None:
    upstream = Answering()
    app = _app(upstream)
    confirmed, events = await _recheck(app, _checks(app, None))
    assert confirmed is None and upstream.posts == 0 and upstream.reads == 0
    assert events[-1].type is EventType.SESSION_INTERRUPTED


async def test_a_final_catalog_failure_refuses_the_step_without_retrying() -> None:
    upstream = Answering()
    upstream.status = 403
    app = _app(upstream)
    confirmed, events = await _recheck(app, _checks(app, upstream))
    # One read, for the cap's prices, not retried.
    assert confirmed is None and upstream.posts == 0 and upstream.reads == 1
    assert session_budget_inspection(events).reservation_count == 0


async def test_a_price_that_fails_once_refuses_the_step_that_needed_it() -> None:
    """Settling the lineage before the run doesn't ask for the price, so a failure isn't
    swallowed there and asked again for the step."""

    upstream = Answering()
    real = gateway_fork_cap_pricing([GatewayPrices(upstream.provider)])
    calls = 0

    async def pricing() -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise GatewayPricesUnavailable("catalog down")
        return await real()

    app = _app(upstream)
    confirmed, events = await _recheck(app, _checks(app, upstream, pricing=pricing))
    assert confirmed is None and upstream.posts == 0 and calls == 1
    assert session_budget_inspection(events).reservation_count == 0


async def test_a_rate_limited_catalog_is_read_again_after_its_retry_after() -> None:
    upstream = Answering()
    upstream.statuses = [429]
    upstream.failure_headers = {"Retry-After": "1"}
    app = _app(upstream)
    confirmed, _ = await _recheck(app, _checks(app, upstream))
    assert confirmed is not None and upstream.reads == 2 and upstream.posts == 1
    first, second = upstream.read_at
    assert second - first >= 1


async def test_a_stalled_catalog_ends_at_the_checks_timeout() -> None:
    upstream = Answering()
    upstream.stalled = asyncio.Event()
    app = _app(upstream)
    checks = _checks(app, upstream, timeout_seconds=1)
    confirmed, _ = await asyncio.wait_for(_recheck(app, checks), 30)
    assert confirmed is None and upstream.posts == 0
    for _ in range(100):
        if checks.health().running == 0:
            break
        await asyncio.sleep(0.05)
    assert checks.health().running == 0
    upstream.stalled.set()


async def test_a_new_book_reprices_the_cap_and_keeps_its_ledger_identity() -> None:
    first = default_price_book()
    second = first.with_prices(
        ModelPrice.fixed(
            provider_name="cayu_gateway",
            model=MODEL,
            input_per_million=Decimal(1),
            output_per_million=Decimal(2),
        )
    )
    books: list[Any] = [first, second, RuntimeError("catalog down")]
    asked = 0

    async def pricing() -> Any:
        nonlocal asked
        asked += 1
        book = books.pop(0)
        if isinstance(book, Exception):
            raise book
        return book

    caps = KnowledgeRecheckCaps()
    session: Any = SimpleNamespace(id="recheck", instance_id="one", metadata={})
    caps.hold("recheck", "file-notes", BudgetLimit.usd(1, reservation=STEP), pricing)
    [unpriced] = caps.limits(session)
    await caps.price(session)
    [priced_first] = caps.limits(session)
    await caps.price(session)
    [priced_second] = caps.limits(session)
    assert priced_first.pricing == first and priced_second.pricing == second
    assert len({cap.budget_limit_id for cap in (unpriced, priced_first, priced_second)}) == 1
    # A hook that fails refuses the step that asked; synchronous readers keep the cap
    # as last priced.
    with pytest.raises(ForkControllerDenied, match="cannot be read"):
        await caps.price(session)
    [kept] = caps.limits(session)
    assert kept.pricing == second and asked == 3


async def test_cap_pricing_needs_a_cap() -> None:
    upstream = Answering()
    app = _app(upstream)
    with pytest.raises(ValueError, match="give a cap"):
        agent_knowledge_check(
            id="file-notes",
            reason="function_changed",
            app=app,
            agent_name=AGENT,
            budget="knowledge-rechecks",
            cap_pricing=gateway_fork_cap_pricing([GatewayPrices(upstream.provider)]),
            timeout_seconds=30,
        )

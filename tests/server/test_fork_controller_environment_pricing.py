"""Fork caps price models under the book the host names, or the Gateway's live prices."""

from __future__ import annotations

import asyncio
import hashlib
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from tests.core.test_gateway_prices import Clock, catalog, completion, gateway, listed
from tests.core.test_model_slots import FakeBroker
from tests.core.test_session_fork_overlays import ScriptedProvider, _completed, _http

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.budgets import BudgetLimit, BudgetReservation, ModelPrice, PriceBook, dump_price_book
from cayu.connections import ModelSlots
from cayu.fork_controllers import (
    ForkController,
    ForkControllerDenied,
    fork_controller_budget_limits,
    gateway_fork_cap_pricing,
    priced_fork_controller,
)
from cayu.providers import GatewayPrices
from cayu.server.fork_controller import environment_fork_controller_router
from cayu.sessions import ForkOverlay, ForkSessionRequest
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore

NAME = "compass"
AGENT = "host"
TOKEN = "pricing-" + "t" * 40
AUTH = {"Authorization": f"Bearer {TOKEN}"}
ENVIRONMENT = {
    "CAYU_FORK_CONTROLLER_NAME": NAME,
    "CAYU_FORK_CONTROLLER_AGENTS": AGENT,
    "CAYU_FORK_CONTROLLER_TOKEN_SHA256": hashlib.sha256(TOKEN.encode()).hexdigest(),
    "CAYU_FORK_CONTROLLER_ALLOW_MODEL_RUNS": "true",
    "CAYU_FORK_CONTROLLER_FORK_BUDGET_USD": "100",
    "CAYU_FORK_CONTROLLER_FORK_RESERVATION_INPUT_TOKENS": "100000",
    "CAYU_FORK_CONTROLLER_FORK_RESERVATION_OUTPUT_TOKENS": "600",
    "CAYU_FORK_CONTROLLER_TOTAL_BUDGET_USD": "500",
}


class NamedProvider(ScriptedProvider):
    """The overlay tests' scripted provider, registered under its own name."""

    def __init__(self, name: str, batches) -> None:
        super().__init__(batches)
        self.name = name

    def output_token_option_path(self) -> tuple[str, ...]:
        return (self.name, "max_output_tokens")


def _environment(price_book: Path | None) -> dict[str, str]:
    if price_book is None:
        return dict(ENVIRONMENT)
    return {**ENVIRONMENT, "CAYU_FORK_CONTROLLER_PRICE_BOOK": str(price_book)}


def _write(tmp_path: Path, book: PriceBook) -> Path:
    path = tmp_path / "prices.json"
    path.write_text(dump_price_book(book))
    return path


async def _fork_and_resume(
    app: CayuApp, store, environ: dict[str, str], server: FastAPI | None = None
):
    """Run the trunk, then fork and resume it over the controller's routes."""

    async for _ in app.run(
        RunRequest(session_id="trunk", agent_name=AGENT, messages=[Message.text("user", "Go.")])
    ):
        pass
    if server is None:
        server = FastAPI()
        server.include_router(environment_fork_controller_router(app, environ=environ))
    enrollment = await _http(server, "GET", "/fork-controller/enrollment", headers=AUTH)
    forked = await _http(
        server,
        "POST",
        "/fork-controller/fork",
        json=ForkSessionRequest(
            source_session_id="trunk",
            session_id="child",
            overlay=ForkOverlay(controller=NAME, instructions="Investigate one thing."),
        ).model_dump(mode="json"),
        headers=AUTH,
    )
    resumed = await _http(
        server,
        "POST",
        "/fork-controller/resume",
        json=ResumeRequest(
            session_id="child", messages=[Message.text("user", "Investigate.")]
        ).model_dump(mode="json"),
        headers=AUTH,
    )
    assert forked.status_code == 200 and resumed.status_code == 200
    records = await store.query_events(EventQuery(session_id="child", limit=5000))
    availability = enrollment.json()["agent_availability"]
    return availability, [record.event for record in records]


def _ran(events) -> bool:
    return (
        any(event.type is EventType.MODEL_STARTED for event in events)
        and events[-1].type is EventType.SESSION_COMPLETED
    )


def _named_run(environ: dict[str, str]):
    async def scenario():
        provider = NamedProvider("custom-endpoint", [_completed("trunk"), _completed("fork")])
        store = InMemorySessionStore()
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name=AGENT, model="gpt-6-sol"))
        availability, events = await _fork_and_resume(app, store, environ)
        return availability, events, len(provider.requests) - 1

    return asyncio.run(scenario())


def test_a_custom_named_provider_runs_under_the_named_price_book(tmp_path: Path) -> None:
    availability, events, calls = _named_run(_environment(None))
    # The bundled book prices gpt-6-sol under openai only, so both caps refuse it.
    assert availability == [{"agent": AGENT, "forkable": False, "reason": "model_unpriced"}]
    assert calls == 0 and not _ran(events)

    book = PriceBook(
        prices=(
            ModelPrice.fixed(
                provider_name="custom-endpoint",
                model="gpt-6-sol",
                input_per_million=Decimal("1"),
                output_per_million=Decimal("4"),
                match="exact",
            ),
        )
    )
    availability, events, calls = _named_run(_environment(_write(tmp_path, book)))
    assert availability == [{"agent": AGENT, "forkable": True, "reason": None}]
    assert calls == 1 and _ran(events)


# Prices only a model no test agent runs.
OTHER_BOOK = PriceBook(
    prices=(
        ModelPrice.fixed(
            provider_name="custom-endpoint",
            model="other-model",
            input_per_million=Decimal("1"),
            output_per_million=Decimal("1"),
            match="exact",
        ),
    )
)


def _gateway_handler(posts: list[dict[str, Any]], prices: dict[str, int]):
    """A Gateway listing ``example/model`` at the current ``prices``, counting posts."""

    def handle(request):
        if request.method == "GET":
            if prices.get("down"):
                return httpx.Response(404)
            return catalog([listed("example/model", input_nano_usd=prices["input"])])
        posts.append(json.loads(request.content))
        return completion(posts[-1]["model"])

    return handle


def _gateway_app(provider) -> tuple[CayuApp, InMemorySessionStore]:
    store = InMemorySessionStore()
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(
            name=AGENT,
            model="example/model",
            provider_options={"cayu_gateway": {"max_completion_tokens": 32}},
        )
    )
    return app, store


def test_a_gateway_agent_runs_under_the_gateways_live_prices_or_the_named_book(
    tmp_path: Path,
) -> None:
    async def scenario(book: PriceBook | None):
        posts: list[dict[str, Any]] = []
        provider = gateway(_gateway_handler(posts, {"input": 1000}))
        try:
            app, store = _gateway_app(provider)
            path = None if book is None else _write(tmp_path, book)
            availability, events = await _fork_and_resume(app, store, _environment(path))
            return availability, events, len(posts) - 1
        finally:
            await provider.aclose()

    # Without a price book the caps follow the Gateway's catalog.
    availability, events, calls = asyncio.run(scenario(None))
    assert availability == [{"agent": AGENT, "forkable": True, "reason": None}]
    assert calls == 1 and _ran(events)

    # A named book overrides the Gateway: one that leaves the model out refuses it.
    availability, events, calls = asyncio.run(scenario(OTHER_BOOK))
    assert availability == [{"agent": AGENT, "forkable": False, "reason": "model_unpriced"}]
    assert calls == 0 and not _ran(events)

    async def gateway_book() -> PriceBook:
        provider = gateway(_gateway_handler([], {"input": 1000}))
        try:
            return await GatewayPrices(provider).priced()
        finally:
            await provider.aclose()

    availability, events, calls = asyncio.run(scenario(asyncio.run(gateway_book())))
    assert availability == [{"agent": AGENT, "forkable": True, "reason": None}]
    assert calls == 1 and _ran(events)


def _controller(**changes: Any) -> ForkController:
    reservation = BudgetReservation(max_input_tokens=50_000, max_output_tokens=500)
    options: dict[str, Any] = {
        "allow_model_runs": True,
        "fork_budget_limit": BudgetLimit.usd(100, reservation=reservation),
        "total_budget_limit": BudgetLimit.usd(500, reservation=reservation),
        **changes,
    }
    return ForkController(name=NAME, subjects=("svc:probe",), agents=(AGENT,), **options)


async def _resume_child(app: CayuApp, text: str) -> list[Any]:
    access = app.fork_controller_access("svc:probe")
    return [
        event
        async for event in access.resume(
            ResumeRequest(session_id="child", messages=[Message.text("user", text)])
        )
    ]


async def _trunk_and_fork(app: CayuApp) -> None:
    async for _ in app.run(
        RunRequest(session_id="trunk", agent_name=AGENT, messages=[Message.text("user", "Go.")])
    ):
        pass
    async for _ in app.fork_controller_access("svc:probe").fork(
        ForkSessionRequest(
            source_session_id="trunk",
            session_id="child",
            overlay=ForkOverlay(controller=NAME, instructions="Investigate one thing."),
        )
    ):
        pass


def _settled(events, limit_id: str) -> list[Decimal]:
    return [
        Decimal(event.payload["actual_amount"])
        for event in events
        if event.type is EventType.BUDGET_RECONCILED
        and event.payload["budget_limit_id"] == limit_id
    ]


def test_each_fork_model_step_counts_at_the_gateways_price_when_it_runs() -> None:
    async def scenario():
        posts: list[dict[str, Any]] = []
        prices = {"input": 1000}
        provider = gateway(_gateway_handler(posts, prices))
        clock = Clock()
        try:
            app, store = _gateway_app(provider)
            app.enroll_fork_controller(
                _controller(),
                cap_pricing=gateway_fork_cap_pricing([GatewayPrices(provider, clock=clock)]),
            )
            await _trunk_and_fork(app)
            first = await _resume_child(app, "Look once.")
            # The Gateway raises its input price; the next catalog read sees it.
            prices["input"] = 5000
            clock.now += 301
            second = await _resume_child(app, "Look again.")
            records = await store.query_events(EventQuery(session_id="child", limit=5000))
            return first, second, [record.event for record in records]
        finally:
            await provider.aclose()

    first, second, events = asyncio.run(scenario())
    assert first[-1].type is EventType.SESSION_COMPLETED
    assert second[-1].type is EventType.SESSION_COMPLETED
    limits = {
        event.payload["budget_limit_id"]
        for event in events
        if event.type is EventType.BUDGET_RECONCILED
    }
    assert len(limits) == 2  # the per-fork cap and the total
    # 10 input and 2 output tokens: 10 x 1000 + 2 x 2000 nano-USD, then 10 x 5000 + 2 x 2000.
    for limit_id in limits:
        assert _settled(events, limit_id) == [Decimal("0.000014"), Decimal("0.000054")]


def test_unreadable_gateway_prices_refuse_the_step_before_any_request() -> None:
    async def scenario():
        posts: list[dict[str, Any]] = []
        prices: dict[str, int] = {"input": 1000}
        provider = gateway(_gateway_handler(posts, prices))
        clock = Clock()
        try:
            app, _ = _gateway_app(provider)
            app.enroll_fork_controller(
                _controller(),
                cap_pricing=gateway_fork_cap_pricing([GatewayPrices(provider, clock=clock)]),
            )
            await _trunk_and_fork(app)
            await _resume_child(app, "Look once.")
            before = len(posts)
            prices["down"] = 1
            clock.now += 301
            with pytest.raises(ForkControllerDenied, match="prices for the controller's caps"):
                await _resume_child(app, "Look again.")
            return len(posts) - before
        finally:
            await provider.aclose()

    assert asyncio.run(scenario()) == 0


def test_cap_pricing_is_optional_and_needs_a_cap() -> None:
    async def fixed() -> PriceBook:
        return OTHER_BOOK

    app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
    app.register_agent(AgentSpec(name=AGENT, model="example/model"))
    with pytest.raises(ValueError, match="cap_pricing needs fork_budget_limit"):
        app.enroll_fork_controller(
            ForkController(name=NAME, subjects=("svc:probe",), agents=(AGENT,)),
            cap_pricing=fixed,
        )
    with pytest.raises(TypeError, match="cap_pricing must be"):
        app.enroll_fork_controller(_controller(), cap_pricing="prices")  # type: ignore[arg-type]
    # Without it, the caps keep their own book.
    app.enroll_fork_controller(_controller())
    assert app._agent_registry.priced_fork_controller(NAME) == _controller()


def test_a_priced_controller_keeps_amounts_reservation_and_identity() -> None:
    controller = _controller()
    book = OTHER_BOOK
    priced = priced_fork_controller(controller, book)
    for limit in ("fork_budget_limit", "total_budget_limit"):
        before, after = getattr(controller, limit), getattr(priced, limit)
        assert after.pricing == book
        assert after.max_estimated_cost == before.max_estimated_cost
        assert after.reservation == before.reservation
    assert fork_controller_budget_limits(controller, "s", "i")[0].budget_limit_id == (
        fork_controller_budget_limits(priced, "s", "i")[0].budget_limit_id
    )


def test_a_gateway_agent_on_a_model_slot_is_priced_once_its_binding_is_read() -> None:
    """The router is built before the app reads its slots, as create_server does."""

    async def scenario():
        posts: list[dict[str, Any]] = []
        provider = gateway(_gateway_handler(posts, {"input": 1000}))
        broker = FakeBroker()
        try:
            store = InMemorySessionStore()
            app = CayuApp(session_store=store, enable_logging=False, model_slots=ModelSlots(broker))
            app.register_provider(provider, default=True)
            app.require_model("primary", default=None)
            app.register_agent(
                AgentSpec(
                    name=AGENT,
                    model="unbound",
                    provider_options={"cayu_gateway": {"max_completion_tokens": 32}},
                ),
                model_slot="primary",
            )
            server = FastAPI()
            server.include_router(environment_fork_controller_router(app, environ=ENVIRONMENT))
            broker.bind("primary", "example/model")
            await app.start_model_slots()
            try:
                availability, events = await _fork_and_resume(app, store, ENVIRONMENT, server)
            finally:
                await app.stop_model_slots()
            return availability, events, len(posts) - 1
        finally:
            await provider.aclose()

    availability, events, calls = asyncio.run(scenario())
    assert availability == [{"agent": AGENT, "forkable": True, "reason": None}]
    assert calls == 1 and _ran(events)


def test_forks_on_the_gateway_keep_its_prices_after_their_slot_moves_off_it() -> None:
    """A fork keeps the provider it started on, so a rebinding cannot unprice it."""

    async def scenario():
        posts: list[dict[str, Any]] = []
        provider = gateway(_gateway_handler(posts, {"input": 1000}))
        direct = NamedProvider("custom-endpoint", [])
        broker = FakeBroker()
        slots = ModelSlots(broker)
        try:
            store = InMemorySessionStore()
            app = CayuApp(session_store=store, enable_logging=False, model_slots=slots)
            app.register_provider(provider, default=True)
            app.register_provider(direct, model_patterns=("direct-*",))
            app.require_model("primary", default=None)
            app.register_agent(
                AgentSpec(
                    name=AGENT,
                    model="unbound",
                    provider_options={"cayu_gateway": {"max_completion_tokens": 32}},
                ),
                model_slot="primary",
            )
            server = FastAPI()
            server.include_router(environment_fork_controller_router(app, environ=ENVIRONMENT))
            broker.bind("primary", "example/model")
            await app.start_model_slots()
            try:
                _, events = await _fork_and_resume(app, store, ENVIRONMENT, server)
                assert _ran(events)
                before = len(posts)
                # The slot moves to a direct provider; the fork stays on the Gateway.
                broker.bind("primary", "direct-model")
                await slots.poll_once()
                target = app.resolve_run_model_target(RunRequest(agent_name=AGENT, messages=[]))
                assert target.provider_name == "custom-endpoint"
                resumed = await _http(
                    server,
                    "POST",
                    "/fork-controller/resume",
                    json=ResumeRequest(
                        session_id="child", messages=[Message.text("user", "Again.")]
                    ).model_dump(mode="json"),
                    headers=AUTH,
                )
                assert resumed.status_code == 200
            finally:
                await app.stop_model_slots()
            records = await store.query_events(EventQuery(session_id="child", limit=5000))
            return [record.event for record in records], len(posts) - before, direct.requests
        finally:
            await provider.aclose()

    events, gateway_calls, direct_requests = asyncio.run(scenario())
    assert gateway_calls == 1 and not direct_requests
    assert events[-1].type is EventType.SESSION_COMPLETED


def test_cap_pricing_prices_a_total_without_a_per_fork_cap() -> None:
    from cayu.server.fork_controller import _environment_gateway_cap_pricing

    async def fixed() -> PriceBook:
        return OTHER_BOOK

    def controller(**caps) -> ForkController:
        return ForkController(
            name=NAME, subjects=("svc:probe",), agents=(AGENT,), allow_model_runs=True, **caps
        )

    total = BudgetLimit.usd(
        "500", reservation=BudgetReservation(max_input_tokens=100_000, max_output_tokens=600)
    )
    app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
    app.register_agent(AgentSpec(name=AGENT, model="example/model"))
    # An uncapped controller has nothing to price, from the environment or in code.
    assert _environment_gateway_cap_pricing(app, controller()) is None
    assert _environment_gateway_cap_pricing(app, controller(total_budget_limit=total)) is not None
    app.enroll_fork_controller(controller(total_budget_limit=total), cap_pricing=fixed)
    asyncio.run(app._agent_registry.price_fork_controller_caps(NAME))
    priced = app._agent_registry.priced_fork_controller(NAME)
    assert priced.fork_budget_limit is None
    assert priced.total_budget_limit is not None and priced.total_budget_limit.pricing == OTHER_BOOK

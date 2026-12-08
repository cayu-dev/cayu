"""Fork caps enrolled from the environment price models under the book the host names."""

from __future__ import annotations

import asyncio
import hashlib
import json
from decimal import Decimal
from pathlib import Path
from typing import Any

from fastapi import FastAPI
from tests.core.test_gateway_prices import catalog, completion, gateway, listed
from tests.core.test_session_fork_overlays import ScriptedProvider, _completed, _http

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.budgets import ModelPrice, PriceBook, dump_price_book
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


async def _fork_and_resume(app: CayuApp, store, environ: dict[str, str]):
    """Run the trunk, then fork and resume it over the controller's routes."""

    async for _ in app.run(
        RunRequest(session_id="trunk", agent_name=AGENT, messages=[Message.text("user", "Go.")])
    ):
        pass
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


def test_a_gateway_agent_runs_under_gateway_prices_from_the_price_book(tmp_path: Path) -> None:
    async def scenario(with_book: bool):
        posts: list[dict[str, Any]] = []

        def handle(request):
            if request.method == "GET":
                return catalog([listed("example/model")])
            posts.append(json.loads(request.content))
            return completion(posts[-1]["model"])

        provider = gateway(handle)
        try:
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
            path = None
            if with_book:
                path = _write(tmp_path, await GatewayPrices(provider).priced())
            availability, events = await _fork_and_resume(app, store, _environment(path))
            return availability, events, len(posts) - 1
        finally:
            await provider.aclose()

    availability, events, calls = asyncio.run(scenario(with_book=False))
    assert availability == [{"agent": AGENT, "forkable": False, "reason": "model_unpriced"}]
    assert calls == 0 and not _ran(events)

    availability, events, calls = asyncio.run(scenario(with_book=True))
    assert availability == [{"agent": AGENT, "forkable": True, "reason": None}]
    assert calls == 1 and _ran(events)

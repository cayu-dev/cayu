"""A request the provider refused over HTTP costs its budget nothing."""

from __future__ import annotations

import asyncio
import json
from decimal import Decimal

import httpx
import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest, SessionStatus
from cayu.budgets.base import (
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    session_budget_inspection,
)
from cayu.budgets.pricing import ModelPrice, PriceBook
from cayu.providers.anthropic import AnthropicProvider, HttpxAnthropicTransport
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime._run_limits import (
    REFUSED_REQUEST_BUDGET_RELEASE_REASON,
    UNKNOWN_POST_DISPATCH_BUDGET_REASON,
)
from cayu.sessions import run_to_completion
from cayu.storage import SQLiteBudgetLedger, SQLiteSessionStore

_MODEL = "claude-test"


def _refusal(status: int, kind: str) -> httpx.Response:
    return httpx.Response(status, json={"type": "error", "error": {"type": kind, "message": "no"}})


def _stream(*events: dict) -> httpx.Response:
    body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=httpx.ByteStream(body.encode())
    )


def _answer() -> httpx.Response:
    return _stream(
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": _MODEL,
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 10, "output_tokens": 0},
            },
        },
        {
            "type": "content_block_start",
            "index": 0,
            "content_block": {"type": "text", "text": ""},
        },
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "Answered."},
        },
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn"},
            "usage": {"output_tokens": 5},
        },
        {"type": "message_stop"},
    )


class _Run:
    """One app on SQLite whose provider answers with the given responses in order."""

    def __init__(self, tmp_path, *responses: httpx.Response, attempts: int = 2) -> None:
        self.store = SQLiteSessionStore(tmp_path / "sessions.sqlite")
        self.ledger = SQLiteBudgetLedger(tmp_path / "budgets.sqlite")
        self.responses = list(responses)
        transport = HttpxAnthropicTransport()
        transport._client._client = httpx.AsyncClient(
            transport=httpx.MockTransport(lambda request: self.responses.pop(0))
        )
        self.app = CayuApp(
            session_store=self.store,
            budget_ledger=self.ledger,
            enable_logging=False,
            budget_policy=BudgetPolicy(
                limits=(
                    BudgetLimit(
                        scope="app",
                        max_estimated_cost=Decimal("0.0025"),
                        pricing=PriceBook(
                            prices=(
                                ModelPrice.fixed(
                                    provider_name="anthropic",
                                    model=_MODEL,
                                    input_per_million=1,
                                    output_per_million=1,
                                ),
                            )
                        ),
                        reservation=BudgetReservation(
                            max_input_tokens=1000, max_output_tokens=1000
                        ),
                    ),
                )
            ),
        )
        self.app.register_provider(
            AnthropicProvider(api_key="private-key-canary", transport=transport, max_tokens=1000),
            default=True,
        )
        self.app.register_agent(AgentSpec(name="assistant", model=_MODEL))
        self.retry_policy = RetryPolicy(max_attempts=attempts, initial_delay_s=0.0, jitter_s=0.0)

    async def run(self, session_id: str = "refused"):
        return await run_to_completion(
            self.app,
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "answer")],
                retry_policy=self.retry_policy,
            ),
        )

    async def reservations(self, session_id: str = "refused"):
        events = await self.store.load_events(session_id)
        return [
            await self.ledger.load_reservation(event.payload["reservation_id"])
            for event in events
            if event.type is EventType.BUDGET_RESERVED
        ]

    async def close(self) -> None:
        await self.ledger.close()
        await self.store.close()


def _with(tmp_path, *responses, attempts: int = 2):
    def decorate(scenario):
        async def main() -> None:
            run = _Run(tmp_path, *responses, attempts=attempts)
            try:
                await scenario(run)
            finally:
                await run.close()

        asyncio.run(main())

    return decorate


def test_a_rate_limited_request_leaves_its_reservation_to_the_next_calls(tmp_path) -> None:
    # One call reserves 0.002 of 0.0025, so a charge for the refusal would refuse the retry.
    @_with(tmp_path, _refusal(429, "rate_limit_error"), _answer(), _answer())
    async def scenario(run: _Run) -> None:
        assert (await run.run()).status is SessionStatus.COMPLETED
        refused, answered = await run.reservations()
        assert (refused.status, refused.actual_amount) == ("released", None)
        assert refused.reason == REFUSED_REQUEST_BUDGET_RELEASE_REASON
        assert (answered.status, answered.actual_amount) == ("reconciled", Decimal("0.000015"))
        inspection = session_budget_inspection(await run.store.load_events("refused"))
        assert (inspection.cost_state, inspection.amount) == ("priced", "0.000015")
        assert (await run.run("next")).status is SessionStatus.COMPLETED


@pytest.mark.parametrize(
    ("status", "kind"),
    [
        (400, "invalid_request_error"),
        (401, "authentication_error"),
        (403, "permission_error"),
        (404, "not_found_error"),
        (429, "rate_limit_error"),
    ],
)
def test_a_session_that_ends_on_a_refusal_is_not_charged(tmp_path, status: int, kind: str) -> None:
    @_with(tmp_path, _refusal(status, kind), _answer(), attempts=1)
    async def scenario(run: _Run) -> None:
        assert (await run.run()).status is SessionStatus.FAILED
        [refused] = await run.reservations()
        assert refused.status == "released"
        assert await run.store.load_active_model_completion_stage("refused") is None
        resumed = await run_to_completion(
            run.app, ResumeRequest(session_id="refused", messages=[Message.text("user", "Again")])
        )
        assert resumed.status is SessionStatus.COMPLETED


@pytest.mark.parametrize(
    "response",
    [
        pytest.param(lambda: _refusal(500, "api_error"), id="server-error"),
        pytest.param(lambda: _refusal(529, "overloaded_error"), id="overloaded"),
        pytest.param(
            lambda: _stream(
                {"type": "error", "error": {"type": "rate_limit_error", "message": "no"}}
            ),
            id="refused-inside-the-stream",
        ),
    ],
)
def test_a_request_that_may_have_run_is_still_charged(tmp_path, response) -> None:
    @_with(tmp_path, response(), attempts=1)
    async def scenario(run: _Run) -> None:
        assert (await run.run()).status is SessionStatus.FAILED
        [charged] = await run.reservations()
        assert (charged.status, charged.actual_amount) == ("reconciled", Decimal("0.002"))
        assert charged.reason == UNKNOWN_POST_DISPATCH_BUDGET_REASON


def test_a_caller_that_stops_at_the_refusal_is_not_charged(tmp_path) -> None:
    @_with(tmp_path, _refusal(429, "rate_limit_error"), attempts=1)
    async def scenario(run: _Run) -> None:
        events = run.app.run(
            RunRequest(
                agent_name="assistant",
                session_id="refused",
                messages=[Message.text("user", "answer")],
                retry_policy=run.retry_policy,
            )
        )
        async for event in events:
            if event.type is EventType.MODEL_ERROR:
                break
        await events.aclose()
        [refused] = await run.reservations()
        assert (refused.status, refused.reason) == (
            "released",
            REFUSED_REQUEST_BUDGET_RELEASE_REASON,
        )

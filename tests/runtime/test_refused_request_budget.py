"""A request the provider refused over HTTP costs nothing, its fee per request included.

One that got no answer in time may have been processed, so it keeps its reserved amount.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import httpx
import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest, SessionStatus
from cayu.budgets.aggregates import estimate_usage_rollup_cost
from cayu.budgets.base import (
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    session_budget_inspection,
)
from cayu.budgets.pricing import ModelPrice, PriceBook, estimate_session_cost
from cayu.providers.anthropic import AnthropicProvider, HttpxAnthropicTransport
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime._run_limits import (
    REFUSED_REQUEST_BUDGET_RELEASE_REASON,
    UNKNOWN_POST_DISPATCH_BUDGET_REASON,
)
from cayu.sessions import run_to_completion
from cayu.sessions._call_inspection import CallPricer
from cayu.sessions.usage import UsageRollupQuery
from cayu.storage import SQLiteBudgetLedger, SQLiteSessionStore

_MODEL = "claude-test"


def _refusal(status: int, kind: str) -> httpx.Response:
    return httpx.Response(status, json={"type": "error", "error": {"type": kind, "message": "no"}})


def _stream(*events: dict) -> httpx.Response:
    body = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
    return httpx.Response(
        200, headers={"content-type": "text/event-stream"}, stream=httpx.ByteStream(body.encode())
    )


def _answer(input_tokens: int = 10, output_tokens: int = 5) -> httpx.Response:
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
                "usage": {"input_tokens": input_tokens, "output_tokens": 0},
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
            "usage": {"output_tokens": output_tokens},
        },
        {"type": "message_stop"},
    )


class _Run:
    """One app on SQLite whose provider answers with the given responses in order."""

    def __init__(
        self,
        tmp_path,
        *responses: httpx.Response | Exception,
        attempts: int = 2,
        cap: str = "0.0025",
        reserve: bool = True,
        **fee,
    ) -> None:
        self.store = SQLiteSessionStore(tmp_path / "sessions.sqlite")
        self.ledger = SQLiteBudgetLedger(tmp_path / "budgets.sqlite")
        self.responses = list(responses)
        transport = HttpxAnthropicTransport()

        def answer(request: httpx.Request) -> httpx.Response:
            response = self.responses.pop(0)
            if isinstance(response, Exception):
                raise response
            return response

        transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(answer))
        self.pricing = PriceBook(
            prices=(
                ModelPrice.fixed(
                    provider_name="anthropic",
                    model=_MODEL,
                    input_per_million=1,
                    output_per_million=1,
                    **fee,
                ),
            )
        )
        self.app = CayuApp(
            session_store=self.store,
            budget_ledger=self.ledger,
            enable_logging=False,
            budget_policy=BudgetPolicy(
                limits=(
                    BudgetLimit(
                        scope="app",
                        max_estimated_cost=Decimal(cap),
                        pricing=self.pricing,
                        reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=1000)
                        if reserve
                        else None,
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


def _with(tmp_path, *responses, attempts: int = 2, **options):
    def decorate(scenario):
        async def main() -> None:
            run = _Run(tmp_path, *responses, attempts=attempts, **options)
            try:
                await scenario(run)
            finally:
                await run.close()

        asyncio.run(main())

    return decorate


@pytest.mark.parametrize("repeated", [True, False])
def test_a_request_without_an_answer_in_time_keeps_its_reservation(tmp_path, repeated) -> None:
    @_with(tmp_path, httpx.ReadTimeout("no answer"), _answer(), cap="1")
    async def scenario(run: _Run) -> None:
        run.retry_policy = run.retry_policy.model_copy(update={"retry_on_timeout": repeated})
        ended = SessionStatus.COMPLETED if repeated else SessionStatus.FAILED
        assert (await run.run()).status is ended
        timed_out, *later = await run.reservations()
        assert (timed_out.status, timed_out.actual_amount) == ("reconciled", Decimal("0.002"))
        assert timed_out.reason == UNKNOWN_POST_DISPATCH_BUDGET_REASON
        assert len(later) == repeated
        assert len(run.responses) == (not repeated)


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


async def _charged(run: _Run, session_id: str = "refused") -> dict[str, Decimal]:
    """What each reader of cost says the session cost."""

    book = run.pricing
    events = await run.store.load_events(session_id)
    now = datetime.now(UTC)
    grouped = estimate_usage_rollup_cost(
        await run.store.aggregate_usage(
            UsageRollupQuery(
                start_at=now - timedelta(days=1),
                end_at=now + timedelta(days=1),
                include_pricing_inputs=True,
            )
        ),
        book,
    )
    pricer = CallPricer(book)
    calls = [pricer.observe(event) for event in events if event.type is EventType.MODEL_COMPLETED]
    inspection = session_budget_inspection(events)
    assert all(call is not None and call.amount is not None for call in calls)
    return {
        "ledger": sum(
            (record.actual_amount or Decimal(0) for record in await run.reservations(session_id)),
            Decimal(0),
        ),
        "session": estimate_session_cost(
            session_id=session_id, events=events, pricing=book
        ).total_cost,
        "grouped": grouped.currencies[0].total_cost,
        "calls": sum((call.amount for call in calls if call and call.amount), Decimal(0)),
        "inspection": Decimal(inspection.amount or 0),
    }


@pytest.mark.parametrize(
    ("answer", "cost"),
    [
        pytest.param((10, 5), Decimal("0.001015"), id="tokens"),
        # The call was made, whatever tokens it reports.
        pytest.param((0, 0), Decimal("0.001"), id="zero-tokens"),
    ],
)
def test_every_reader_charges_an_answer_its_fee_and_a_refusal_nothing(
    tmp_path, answer: tuple[int, int], cost: Decimal
) -> None:
    # Each call holds 0.003 of 0.0045: the retry fits only once the refusal is free.
    @_with(
        tmp_path,
        _refusal(429, "rate_limit_error"),
        _answer(*answer),
        cap="0.0045",
        per_request=Decimal("0.001"),
    )
    async def scenario(run: _Run) -> None:
        assert (await run.run()).status is SessionStatus.COMPLETED
        refused, answered = await run.reservations()
        assert (refused.status, refused.reason) == (
            "released",
            REFUSED_REQUEST_BUDGET_RELEASE_REASON,
        )
        assert answered.reserved_amount == Decimal("0.003")
        charged = await _charged(run)
        assert charged == dict.fromkeys(charged, cost)


@pytest.mark.parametrize("answer", [(10, 5), (0, 0)], ids=["tokens", "zero-tokens"])
def test_a_limit_without_a_reservation_counts_the_same(tmp_path, answer) -> None:
    # Two answers reach the cap and one doesn't. With the refusal's fee the first run would
    # reach it, and without the answers' fees the second wouldn't.
    @_with(
        tmp_path,
        _refusal(429, "rate_limit_error"),
        _answer(*answer),
        _answer(*answer),
        cap="0.002",
        reserve=False,
        per_request=Decimal("0.001"),
    )
    async def scenario(run: _Run) -> None:
        assert (await run.run("first")).status is SessionStatus.COMPLETED
        assert (await run.run("second")).status is SessionStatus.INTERRUPTED


def test_the_fee_counts_against_a_strict_cap_before_the_call(tmp_path) -> None:
    @_with(tmp_path, _answer(), per_request=Decimal("0.001"))
    async def scenario(run: _Run) -> None:
        assert (await run.run()).status is not SessionStatus.COMPLETED
        assert len(run.responses) == 1


def test_a_fee_is_refused_before_a_client_that_may_repeat_the_request(tmp_path) -> None:
    @_with(tmp_path, _answer(), cap="1", per_request=Decimal("0.001"))
    async def scenario(run: _Run) -> None:
        provider = run.app.get_provider("anthropic")
        provider.may_repeat_requests = True
        assert (await run.run()).status is SessionStatus.FAILED
        assert len(run.responses) == 1
        provider.may_repeat_requests = False
        assert (await run.run("once")).status is SessionStatus.COMPLETED

from __future__ import annotations

import asyncio
import json
from datetime import date
from decimal import Decimal, localcontext
from uuid import uuid4

import httpx
import pytest

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.budgets import BudgetLimit, BudgetPolicy, BudgetReservation
from cayu.budgets.base import InMemoryBudgetLedger
from cayu.budgets.pricing import PriceBook, estimate_model_step_cost
from cayu.budgets.usage import UsageMetrics
from cayu.providers import GatewayCatalog, GatewayProvider
from cayu.providers.gateway import HttpxGatewayTransport
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
from cayu.sessions import InMemorySessionStore
from cayu.storage.budget_ledger import SQLiteBudgetLedger
from cayu.storage.budget_postgres import PostgresBudgetLedger
from cayu.storage.migrations import SchemaMode
from cayu.storage.postgres import PostgresSessionStore
from cayu.storage.sqlite import SQLiteSessionStore


def component(dimension, nano_usd, per_units=1):
    return dict(schema_version=1, dimension=dimension, nano_usd=nano_usd, per_units=per_units)


def model(identity="example/model", *, extra=()):
    return {
        "schema_version": 1,
        "id": identity,
        "object": "model",
        "owned_by": "example",
        "cayu": {
            "schema_version": 1,
            "protocol": "chat_completions",
            "price_id": "price-v1",
            "currency": "USD",
            "components": [
                component("input_tokens", 1000),
                component("output_tokens", 2000),
                *extra,
            ],
        },
    }


def mock_transport(handler):
    transport = HttpxGatewayTransport()
    transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return transport


def provider_for(handler, *, base_url="https://gateway.example/v1", api_key="test-key"):
    return GatewayProvider(base_url=base_url, api_key=api_key, transport=mock_transport(handler))


async def book_for(rows):
    provider = provider_for(lambda _: catalog_response(rows))
    try:
        return await provider.price_book()
    finally:
        await provider.aclose()


def catalog_response(rows):
    return httpx.Response(
        200,
        headers={"content-type": "application/json"},
        stream=httpx.ByteStream(json.dumps({"data": rows}).encode()),
    )


@pytest.mark.anyio
@pytest.mark.parametrize("reasoning,expected", [(1000, "2"), (2000, "2"), (3000, "3")])
async def test_catalog_maps_dimensions_and_retains_exact_provenance(reasoning, expected):
    row = model(
        extra=[
            component("cached_input_tokens", 500),
            component("cache_write_tokens", 1500),
            component("reasoning_tokens", reasoning),
        ]
    )
    row["cayu"]["components"][0] = component("input_tokens", 3000, 2)
    book = await book_for([row])
    price = book.prices[0]
    assert price.provider_name == "cayu_gateway"
    assert price.match == "exact"
    tier = price.schedules[0].pricing.base()
    assert tier.input_per_million == Decimal("1.5")
    assert tier.output_per_million == Decimal(expected)
    assert tier.cache_read_input_per_million == Decimal("0.5")
    assert tier.cache_write_input_per_million == Decimal("1.5")
    provenance = price.schedules[0].provenance
    assert provenance.source == "Gateway catalog price_id=price-v1"
    assert provenance.url == "https://gateway.example/v1/models"
    assert provenance.as_of == book.generated_at
    assert PriceBook.model_validate_json(book.model_dump_json()) == book
    estimate = estimate_model_step_cost(
        metrics=UsageMetrics(
            provider_name="cayu_gateway", model="example/model-unknown", input_tokens=1
        ),
        pricing=book,
        effective_on=date.today(),
    )
    assert not estimate.priced


@pytest.mark.anyio
@pytest.mark.parametrize("amount", [0, 1])
async def test_unsupported_charges_are_not_free(amount):
    book = await book_for([model("other"), model(extra=[component("provider_tool_calls", amount)])])
    assert ("example/model" in [p.model for p in book.prices]) is (amount == 0)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "change",
    [
        {"nano_usd": True},
        {"nano_usd": -1},
        {"nano_usd": 1.0},
        {"nano_usd": "1"},
        {"nano_usd": 1 << 53},
        {"per_units": 0},
        {"per_units": False},
        {"per_units": 1 << 53},
        {"dimension": "future_charge"},
        {"schema_version": True},
        {"unrecognized_modifier": 2},
    ],
)
async def test_malformed_component_leaves_model_unpriced(change):
    row = model()
    row["cayu"]["components"][0].update(change)
    book = await book_for([row, model("other")])
    assert [p.model for p in book.prices] == ["other"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "case", ["currency", "missing-output", "duplicate-component", "no-price-id", "future-version"]
)
async def test_incomplete_or_ambiguous_prices_are_unpriced(case):
    row = model()
    metadata = row["cayu"]
    if case == "currency":
        metadata["currency"] = "EUR"
    elif case == "missing-output":
        metadata["components"].pop()
    elif case == "duplicate-component":
        metadata["components"].append(component("input_tokens", 999))
    elif case == "no-price-id":
        del metadata["price_id"]
    else:
        metadata["schema_version"] = 2
    book = await book_for([model("other"), row])
    assert [p.model for p in book.prices] == ["other"]


@pytest.mark.anyio
async def test_catalog_bounds_empty_duplicate_and_numeric_precision():
    for rows in ([], [model(), model()], [model(str(i)) for i in range(257)]):
        with pytest.raises(ValueError, match="Gateway catalog"):
            await book_for(rows)
    row = model(extra=[component("provider_tool_calls", 1)])
    with pytest.raises(ValueError, match="no supported"):
        await book_for([row])
    row = model()
    row["cayu"]["components"][0] = component("input_tokens", 1, 3)
    with localcontext() as context:
        context.prec = 3
        book = await book_for([row])
    rate = book.prices[0].schedules[0].pricing.base().input_per_million
    with localcontext() as context:
        context.prec = 80
        assert rate * 3000 >= 1
    assert len((await book_for([model(str(i)) for i in range(256)])).prices) == 256


@pytest.mark.anyio
async def test_refresh_is_explicit_detached_and_failure_preserves_previous_book():
    rows = [model()]
    calls = []

    def handle(request):
        calls.append(request)
        assert request.method == "GET"
        assert request.url.path == "/v1/models"
        return catalog_response(rows)

    provider = provider_for(handle)
    try:
        original = await provider.price_book()
        app = CayuApp(
            budget_policy=BudgetPolicy(
                limits=(
                    BudgetLimit(
                        scope="app",
                        max_estimated_cost=Decimal("1"),
                        pricing=original,
                        reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=32),
                    ),
                )
            )
        )
        rows[0]["cayu"]["price_id"] = "price-v2"
        rows[0]["cayu"]["components"][0]["nano_usd"] = 5000
        refreshed = await provider.price_book()
        assert original.prices[0].schedules[0].pricing.base().input_per_million == 1
        assert refreshed.prices[0].schedules[0].pricing.base().input_per_million == 5
        assert refreshed.price_book_version != original.price_book_version
        assert app.budget_policy.limits[0].pricing == original
        app.budget_policy = BudgetPolicy(
            limits=(
                BudgetLimit(
                    scope="app",
                    max_estimated_cost=Decimal("1"),
                    pricing=refreshed,
                    reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=32),
                ),
            )
        )
        assert app.budget_policy.limits[0].pricing == refreshed
        rows.clear()
        with pytest.raises(ValueError):
            await provider.price_book()
        assert refreshed.prices[0].schedules[0].pricing.base().input_per_million == 5
        assert app.budget_policy.limits[0].pricing == refreshed
        assert len(calls) == 3
    finally:
        await provider.aclose()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "backend", ["memory", "sqlite", pytest.param("postgres", marks=pytest.mark.postgres)]
)
async def test_unchanged_catalog_preserves_resume_identity_after_reconstruction(
    tmp_path, request, backend
):
    identity = "refresh-" + uuid4().hex
    rows = [model(), model("other")]
    posts = []

    class DeclaredGatewayProvider(GatewayProvider):
        @property
        def execution_profile_identity(self):
            # Declare the deterministic test transport from the initial run;
            # opaque provider instances intentionally cannot survive restart.
            return ExecutionProfileBehaviorIdentity(
                name="tests:catalog-refresh-gateway",
                behavior_version="1",
                implementation_version="1",
            )

    def open_provider():
        transport = HttpxGatewayTransport()
        transport._client._client = httpx.AsyncClient(transport=httpx.MockTransport(handle))
        return DeclaredGatewayProvider(
            base_url="https://gateway.example/v1", api_key="test-key", transport=transport
        )

    def handle(http_request):
        if http_request.method == "GET":
            return catalog_response(rows)
        posts.append(json.loads(http_request.content))
        chunks = [
            {
                "id": "response",
                "model": "example/model",
                "choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": None}],
            },
            {
                "id": "response",
                "model": "example/model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
        ]
        body = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=httpx.ByteStream((body + "data: [DONE]\n\n").encode()),
        )

    def open_store():
        if backend == "sqlite":
            return SQLiteSessionStore(tmp_path / "refresh.db")
        if backend == "postgres":
            return PostgresSessionStore(
                request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
            )
        return InMemorySessionStore()

    def application(store, provider, book):
        app = CayuApp(
            session_store=store,
            budget_ledger=ledger,
            budget_policy=BudgetPolicy(
                limits=(
                    BudgetLimit(
                        scope="agent",
                        key=identity,
                        max_estimated_cost=Decimal("1"),
                        pricing=book,
                        reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=32),
                    ),
                )
            ),
        )
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(
                name=identity,
                model="example/model",
                provider_options={"cayu_gateway": {"max_completion_tokens": 32}},
            )
        )
        return app

    def open_ledger():
        if backend == "sqlite":
            return SQLiteBudgetLedger(tmp_path / "budgets.db")
        if backend == "postgres":
            return PostgresBudgetLedger(
                request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
            )
        return InMemoryBudgetLedger()

    store = open_store()
    ledger = open_ledger()
    provider = open_provider()
    try:
        original = await provider.price_book()
        app = application(store, provider, original)
        events = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name=identity, session_id=identity, messages=[Message.text("user", "Hi")]
                )
            )
        ]
        assert events[-1].type is EventType.SESSION_COMPLETED
        await provider.aclose()
        if backend != "memory":
            await store.close()
            await ledger.close()
            store = open_store()
            ledger = open_ledger()
        provider = open_provider()
        rows.reverse()
        refreshed = await provider.price_book()
        assert refreshed == original
        assert refreshed.generated_at == "unspecified"
        app = application(store, provider, refreshed)
        events = [
            event
            async for event in app.resume(
                ResumeRequest(session_id=identity, messages=[Message.text("user", "Again")])
            )
        ]
        assert events[-1].type is EventType.SESSION_COMPLETED
        assert len(posts) == 2
        selected = next(row for row in rows if row["id"] == "example/model")
        selected["cayu"]["price_id"] = "price-v2"
        selected["cayu"]["components"][0]["nano_usd"] = 5000
        changed = await provider.price_book()
        assert changed.price_book_version != original.price_book_version
        app = application(store, provider, changed)
        with pytest.raises(ExecutionProfileMismatchError):
            _ = [
                event
                async for event in app.resume(
                    ResumeRequest(
                        session_id=identity, messages=[Message.text("user", "Changed prices")]
                    )
                )
            ]
        assert len(posts) == 2
    finally:
        await provider.aclose()
        if backend != "memory":
            await store.close()
            await ledger.close()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "backend", ["memory", "sqlite", pytest.param("postgres", marks=pytest.mark.postgres)]
)
@pytest.mark.parametrize("case", ["affordable", "at-budget", "over-budget", "unpriced"])
async def test_public_run_uses_ordinary_reservations(tmp_path, request, backend, case):
    identity = "budgeted-" + uuid4().hex
    posts = []
    selected = model(extra=[component("provider_tool_calls", 1)] if case == "unpriced" else [])

    def handle(request):
        if request.method == "GET":
            return catalog_response([selected, model("other")])
        posts.append(json.loads(request.content))
        chunks = [
            {
                "id": "generation",
                "model": "example/model",
                "choices": [{"index": 0, "delta": {"content": "OK"}, "finish_reason": None}],
            },
            {
                "id": "generation",
                "model": "example/model",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            },
        ]
        body = "".join("data: " + json.dumps(c) + "\n\n" for c in chunks) + "data: [DONE]\n\n"
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=httpx.ByteStream(body.encode()),
        )

    provider = provider_for(handle)
    store = SQLiteSessionStore(tmp_path / "runtime.db") if backend == "sqlite" else None
    if backend == "postgres":
        store = PostgresSessionStore(
            request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
        )
    try:
        book = await provider.price_book()
        app = CayuApp(
            session_store=store,
            budget_policy=BudgetPolicy(
                limits=(
                    BudgetLimit(
                        scope="agent",
                        key=identity,
                        max_estimated_cost=Decimal(
                            {
                                "affordable": "0.001065",
                                "at-budget": "0.001064",
                                "over-budget": "0.001063",
                                "unpriced": "1",
                            }[case]
                        ),
                        pricing=book,
                        reservation=BudgetReservation(max_input_tokens=1000, max_output_tokens=32),
                    ),
                )
            ),
        )
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(
                name=identity,
                model="example/model",
                provider_options={"cayu_gateway": {"max_completion_tokens": 32}},
            )
        )
        events = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name=identity, session_id=identity, messages=[Message.text("user", "Hi")]
                )
            )
        ]
        if case in {"affordable", "at-budget"}:
            assert len(posts) == 1
            assert "cayu" not in posts[0]
            assert any(e.type is EventType.BUDGET_RESERVED for e in events)
            assert events[-1].type is EventType.SESSION_COMPLETED
            persisted = await app.session_store.load_events(identity)
            assert any(e.type is EventType.BUDGET_RESERVED for e in persisted)
            reserved = next(e for e in persisted if e.type is EventType.BUDGET_RESERVED)
            record = await app.budget_ledger.load_reservation(reserved.payload["reservation_id"])
            assert record is not None and record.status == "reconciled"
            assert record.reserved_amount == Decimal("0.001064")
            assert record.actual_amount == Decimal("0.000014")
            if store is not None:
                await store.close()
                store = (
                    SQLiteSessionStore(tmp_path / "runtime.db")
                    if backend == "sqlite"
                    else PostgresSessionStore(request.getfixturevalue("postgres_dsn"))
                )
                reconstructed = await store.load_events(identity)
                assert any(e.type is EventType.BUDGET_RECONCILED for e in reconstructed)
                assert len(posts) == 1
        else:
            assert posts == []
            assert not any(e.type is EventType.MODEL_COMPLETED for e in events)
    finally:
        await provider.aclose()
        if store is not None:
            await store.close()


@pytest.mark.anyio
async def test_price_lookup_preserves_real_cancellation_and_does_not_retry():
    entered = asyncio.Event()
    calls = 0

    async def handle(request):
        nonlocal calls
        calls += 1
        entered.set()
        await asyncio.Event().wait()

    provider = provider_for(handle)
    handled = []

    async def lookup():
        try:
            await provider.price_book()
        except asyncio.CancelledError:
            handled.append(True)
            raise

    task = asyncio.create_task(lookup())
    try:
        await entered.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled() and task.cancelling() == 1
        assert handled == [True] and calls == 1
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_explicit_free_prices_and_absent_cache_prices_remain_distinct():
    row = model()
    row["cayu"]["components"] = [component("input_tokens", 0), component("output_tokens", 0)]
    book = await book_for([row])
    tier = book.prices[0].schedules[0].pricing.base()
    assert tier.input_per_million == tier.output_per_million == 0
    assert tier.cache_read_input_per_million is None
    assert tier.cache_write_input_per_million is None


@pytest.mark.anyio
@pytest.mark.parametrize(
    "status,code,retryable,should_retry,retried",
    [
        (401, None, None, None, False),
        (502, "upstream_unavailable", None, None, False),
        (429, None, None, None, True),
        (503, None, None, None, True),
        (503, "gateway_unavailable", None, None, True),
        (503, "gateway_unavailable", None, "false", False),
        (503, "capacity_exhausted", True, None, True),
        (503, "capacity_exhausted", None, None, True),
        (503, "upstream_overloaded", None, None, False),
        (503, None, None, "false", False),
    ],
)
async def test_catalog_failure_never_returns_free_book_and_retries_like_model_calls(
    status, code, retryable, should_retry, retried, capsys, caplog, monkeypatch
):
    from cayu.providers import gateway
    from cayu.providers.base import ModelProviderError
    from cayu.providers.retry_policy import RetryPolicy
    from cayu.runtime import retry_policy

    # A zero initial delay never waits, so the test does not wait out the backoff.
    policy = RetryPolicy(initial_delay_s=0.0)
    monkeypatch.setattr(gateway, "_LOOKUP_RETRY_POLICY", policy)
    decided = []

    def record(**kwargs):
        decided.append(kwargs)
        return original(**kwargs)

    original = retry_policy.retry_decision
    monkeypatch.setattr(retry_policy, "retry_decision", record)

    calls = []
    canary = "private-catalog-response-canary"
    error = {"code": code, "message": canary}
    if retryable is not None:
        error["retryable"] = retryable
    body = json.dumps({"error": error}) if code else canary
    headers = {"retry-after": "0"}
    if should_retry is not None:
        headers["x-should-retry"] = should_retry

    def handle(request):
        calls.append(request)
        return httpx.Response(status, headers=headers, stream=httpx.ByteStream(body.encode()))

    provider = provider_for(handle)
    try:
        with pytest.raises(ModelProviderError) as caught:
            await provider.price_book()
        assert caught.value.status_code == status
        # The Gateway's verdict or code decides; without either the status does, under
        # the retry policy.
        assert caught.value.retryable is (
            None if code is None and should_retry is None else retried
        )
        assert len(calls) == (policy.max_attempts if retried else 1)
        # Each failure reaches the model calls' retry decision with its Retry-After.
        assert [kwargs["retry_after_s"] for kwargs in decided] == [0.0] * len(calls)
        assert all(kwargs["policy"] is policy for kwargs in decided)
        captured = capsys.readouterr()
        assert (
            canary
            not in str(caught.value)
            + repr(caught.value)
            + caplog.text
            + captured.out
            + captured.err
        )
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_a_stalled_error_body_keeps_its_final_status():
    from cayu.providers.base import ModelProviderError

    calls = []

    class StalledBody(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.Event().wait()
            yield b""

    def handle(request):
        calls.append(request)
        return httpx.Response(401, stream=StalledBody())

    provider = provider_for(handle)
    provider.timeout_s = 0.05
    try:
        with pytest.raises(ModelProviderError) as caught:
            await provider.price_book()
        assert caught.value.status_code == 401 and caught.value.retryable is None
        assert len(calls) == 1
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_price_lookup_retries_a_dropped_connection():
    calls = []

    def handle(request):
        calls.append(request)
        if len(calls) == 1:
            raise httpx.ReadError("connection reset", request=request)
        return catalog_response([model()])

    provider = provider_for(handle)
    try:
        assert (await provider.price_book()).prices
        assert len(calls) == 2
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_price_lookup_is_bounded_by_the_retry_time_budget(monkeypatch):
    from cayu.providers import gateway
    from cayu.providers.base import ModelProviderError
    from cayu.providers.retry_policy import RetryPolicy

    calls = []

    async def handle(request):
        calls.append(request)
        await asyncio.Event().wait()

    monkeypatch.setattr(gateway, "_LOOKUP_RETRY_POLICY", RetryPolicy(max_retry_elapsed_s=0.2))
    provider = provider_for(handle)
    try:
        with pytest.raises(ModelProviderError):
            async with asyncio.timeout(5):
                await provider.price_book()
        # A stall is not retried past the budget, whatever the provider's timeout_s.
        assert provider.timeout_s > 5 and len(calls) == 1
    finally:
        await provider.aclose()


async def until(condition):
    async with asyncio.timeout(5):
        while not condition():
            await asyncio.sleep(0)


def gated_catalog(calls, release, responses):
    async def handle(request):
        calls.append(request)
        await release.wait()
        return responses.pop(0) if responses else catalog_response([model()])

    return handle


@pytest.mark.anyio
async def test_concurrent_price_book_calls_share_one_lookup_and_never_reuse_it():
    calls, release = [], asyncio.Event()
    provider = provider_for(gated_catalog(calls, release, []))
    try:
        waiters = [asyncio.ensure_future(provider.price_book()) for _ in range(8)]
        await until(lambda: calls)
        release.set()
        books = await asyncio.gather(*waiters)
        assert len(calls) == 1
        assert all(book == books[0] for book in books)
        await provider.price_book()
        assert len(calls) == 2
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_shared_price_book_failure_reaches_every_waiter_and_next_call_retries():
    from cayu.providers.base import ModelProviderError

    calls, release = [], asyncio.Event()
    provider = provider_for(gated_catalog(calls, release, [httpx.Response(401)]))
    try:
        waiters = [asyncio.ensure_future(provider.price_book()) for _ in range(4)]
        await until(lambda: calls)
        release.set()
        results = await asyncio.gather(*waiters, return_exceptions=True)
        assert len(calls) == 1
        assert all(isinstance(result, ModelProviderError) for result in results)
        assert (await provider.price_book()).prices
        assert len(calls) == 2
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_shared_price_book_lookup_retries_once_for_every_waiter():
    calls, release = [], asyncio.Event()
    unavailable = httpx.Response(503, headers={"retry-after": "0"})
    provider = provider_for(gated_catalog(calls, release, [unavailable]))
    try:
        waiters = [asyncio.ensure_future(provider.price_book()) for _ in range(4)]
        await until(lambda: calls)
        release.set()
        books = await asyncio.gather(*waiters)
        assert len(calls) == 2
        assert all(book == books[0] for book in books) and books[0].prices
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_cancelling_one_price_book_waiter_leaves_the_shared_lookup_running():
    calls, release = [], asyncio.Event()
    provider = provider_for(gated_catalog(calls, release, []))
    try:
        waiters = [asyncio.ensure_future(provider.price_book()) for _ in range(3)]
        await until(lambda: calls)
        waiters[0].cancel()
        with pytest.raises(asyncio.CancelledError):
            await waiters[0]
        release.set()
        books = await asyncio.gather(*waiters[1:])
        assert len(calls) == 1
        assert books[0] == books[1]
        assert books[0].prices
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_price_book_lookups_are_shared_only_within_one_gateway_url_and_key():
    calls, release = [], asyncio.Event()
    handle = gated_catalog(calls, release, [])
    providers = [
        provider_for(handle),
        provider_for(handle, api_key="other-key"),
        provider_for(handle, base_url="https://other-gateway.example/v1"),
    ]
    try:
        waiters = [
            asyncio.ensure_future(provider.price_book()) for provider in providers for _ in range(2)
        ]
        await until(lambda: len(calls) >= 3)
        release.set()
        await asyncio.gather(*waiters)
        assert sorted((str(call.url), call.headers["authorization"]) for call in calls) == [
            ("https://gateway.example/v1/models", "Bearer other-key"),
            ("https://gateway.example/v1/models", "Bearer test-key"),
            ("https://other-gateway.example/v1/models", "Bearer test-key"),
        ]
    finally:
        for provider in providers:
            await provider.aclose()


def sized_model(
    identity="example/model",
    *,
    input_nano=1000,
    output_nano=2000,
    max_input_tokens=128_000,
    max_output_tokens=8_192,
    price_id="price-v1",
    capability_id="cap-v1",
    wire_apis=None,
    extra=(),
):
    row = model(identity, extra=extra)
    metadata = row["cayu"]
    metadata["price_id"] = price_id
    metadata["capability_id"] = capability_id
    metadata["components"][0] = component("input_tokens", input_nano)
    metadata["components"][1] = component("output_tokens", output_nano)
    if max_input_tokens is not None:
        metadata["max_input_tokens"] = max_input_tokens
    if max_output_tokens is not None:
        metadata["max_output_tokens"] = max_output_tokens
    if wire_apis is not None:
        metadata["wire_apis"] = wire_apis
    return row


@pytest.mark.anyio
async def test_read_catalog_returns_matching_fresh_prices_and_limits_without_updating_served_limits():
    from dataclasses import FrozenInstanceError

    from cayu import providers as public_providers

    assert "GatewayCatalog" in public_providers.__all__
    assert public_providers.GatewayCatalog is GatewayCatalog

    responses = [
        catalog_response(
            [
                sized_model(
                    input_nano=1000,
                    output_nano=2000,
                    max_input_tokens=128_000,
                    max_output_tokens=8_192,
                    price_id="price-v1",
                    capability_id="cap-v1",
                )
            ]
        ),
        catalog_response(
            [
                sized_model(
                    input_nano=5000,
                    output_nano=9000,
                    max_input_tokens=256_000,
                    max_output_tokens=16_384,
                    price_id="price-v2",
                    capability_id="cap-v2",
                )
            ]
        ),
    ]
    calls = []

    def handle(request):
        calls.append(request)
        assert request.method == "GET"
        assert request.url.path == "/v1/models"
        return responses.pop(0)

    provider = provider_for(handle)
    try:
        first = await provider.read_catalog()
        assert isinstance(first, GatewayCatalog)
        assert len(calls) == 1
        with pytest.raises(FrozenInstanceError):
            first.limits = None  # type: ignore[misc]

        first_tier = first.prices.prices[0].schedules[0].pricing.base()
        assert first_tier.input_per_million == Decimal("1")
        assert first_tier.output_per_million == Decimal("2")
        assert first.limits is not None
        assert len(first.limits.models) == 1
        assert (
            first.limits.models[0].context_window,
            first.limits.models[0].max_output_tokens,
        ) == (128_000, 8_192)

        second = await provider.read_catalog()
        assert len(calls) == 2
        second_tier = second.prices.prices[0].schedules[0].pricing.base()
        assert second_tier.input_per_million == Decimal("5")
        assert second_tier.output_per_million == Decimal("9")
        assert second.limits is not None
        assert (
            second.limits.models[0].context_window,
            second.limits.models[0].max_output_tokens,
        ) == (256_000, 16_384)
        assert second.prices.price_book_version != first.prices.price_book_version
        assert second.limits.catalog_version != first.limits.catalog_version

        # Context policies rely on the lifetime limits kept from the first read.
        served = await provider.served_model_catalog()
        assert len(calls) == 2
        assert served == first.limits
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_read_catalog_failed_second_read_raises_and_never_falls_back():
    from cayu.providers.base import ModelProviderError

    # A row with valid limits but no usable price must still raise ValueError.
    unpriced_with_limits = sized_model(extra=[component("provider_tool_calls", 1)])
    responses = [
        catalog_response([sized_model()]),
        httpx.Response(401),
        catalog_response([unpriced_with_limits]),
    ]
    calls = []

    def handle(request):
        calls.append(request)
        return responses.pop(0)

    provider = provider_for(handle)
    try:
        first = await provider.read_catalog()
        assert first.limits is not None and len(calls) == 1

        with pytest.raises(ModelProviderError) as caught:
            await provider.read_catalog()
        assert caught.value.status_code == 401
        assert len(calls) == 2

        with pytest.raises(ValueError, match="no supported token prices"):
            await provider.read_catalog()
        assert len(calls) == 3

        # Cached lifetime limits for served_model_catalog() remain intact.
        assert await provider.served_model_catalog() == first.limits
        assert len(calls) == 3
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_read_catalog_omits_partial_rows_and_returns_none_limits_when_absent():
    responses = [
        catalog_response([model("priced-only")]),
        catalog_response(
            [
                sized_model("both"),
                sized_model("price-only", max_output_tokens=None),
                sized_model("limits-only", extra=[component("provider_tool_calls", 1)]),
            ]
        ),
    ]
    provider = provider_for(lambda _: responses.pop(0))
    try:
        no_limits = await provider.read_catalog()
        assert [p.model for p in no_limits.prices.prices] == ["priced-only"]
        assert no_limits.limits is None

        mixed = await provider.read_catalog()
        assert [p.model for p in mixed.prices.prices] == ["both", "price-only"]
        assert mixed.limits is not None
        assert [info.model for info in mixed.limits.models] == ["both", "limits-only"]
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_read_catalog_shares_in_flight_lookup_and_respects_provider_api():
    calls, release = [], asyncio.Event()
    rows = [
        sized_model("both-apis", wire_apis=["chat_completions", "openai_responses"]),
        sized_model("chat-only", wire_apis=["chat_completions"]),
    ]

    async def handle(request):
        calls.append(request)
        await release.wait()
        return catalog_response(rows)

    provider = GatewayProvider(
        base_url="https://gateway.example/v1",
        api_key="test-key",
        api="responses",
        transport=mock_transport(handle),
    )
    try:
        first_waiter = asyncio.ensure_future(provider.read_catalog())
        second_waiter = asyncio.ensure_future(provider.read_catalog())
        book_waiter = asyncio.ensure_future(provider.price_book())
        await until(lambda: calls)
        release.set()
        first, second, book = await asyncio.gather(first_waiter, second_waiter, book_waiter)
        assert len(calls) == 1
        assert first == second
        assert first.prices == book
        assert [p.model for p in first.prices.prices] == ["both-apis"]
        assert first.limits is not None
        assert [info.model for info in first.limits.models] == ["both-apis"]
    finally:
        await provider.aclose()


@pytest.mark.anyio
async def test_read_catalog_retries_and_does_not_overwrite_earlier_served_model_catalog():
    responses = [
        catalog_response([sized_model(input_nano=1000, max_output_tokens=4_096)]),
        httpx.Response(503, headers={"retry-after": "0"}),
        catalog_response([sized_model(input_nano=3000, max_output_tokens=16_384)]),
    ]
    calls = []

    def handle(request):
        calls.append(request)
        return responses.pop(0)

    provider = provider_for(handle)
    try:
        initial_limits = await provider.served_model_catalog()
        assert initial_limits is not None
        assert initial_limits.models[0].max_output_tokens == 4_096
        assert len(calls) == 1

        fresh = await provider.read_catalog()
        assert len(calls) == 3
        assert fresh.prices.prices[0].schedules[0].pricing.base().input_per_million == Decimal("3")
        assert fresh.limits is not None
        assert fresh.limits.models[0].max_output_tokens == 16_384

        # Lifetime limits cached before read_catalog() remain unchanged.
        assert await provider.served_model_catalog() == initial_limits
        assert len(calls) == 3
    finally:
        await provider.aclose()

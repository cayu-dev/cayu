"""Managed spending ceilings on an application that reaches models through a Gateway."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Callable
from datetime import UTC, datetime
from decimal import Decimal
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from tests.core.test_gateway_prices import (
    Clock,
    catalog,
    completion,
    gateway,
    input_rate,
    listed,
)
from tests.core.test_managed_settings_controller import RELEASE, FakeCloud, _controller

import cayu.providers.gateway as gateway_module
from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest, deadlines
from cayu._policy_prices import PolicyPrices
from cayu.budgets import BudgetLimit, BudgetPolicy, BudgetWindow
from cayu.budgets.base import _effective_budget_limits
from cayu.budgets.billing import UNRESOLVED_BILLING_IDENTITY
from cayu.budgets.pricing import PriceBook, SessionCostTotals, default_price_book
from cayu.budgets.run_limits import RunLimits
from cayu.context import CheckpointCompactionContextPolicy, ModelCompactor
from cayu.deadlines import ExecutionDeadline, ExecutionDeadlineExceeded
from cayu.evals import ScriptedModelProvider
from cayu.external_agents.base import ExternalAgentBudgetExceeded, ExternalAgentEvent
from cayu.external_agents.recording import run_external_agent
from cayu.providers import GatewayPrices, ModelStreamEvent
from cayu.providers.retry_policy import RetryPolicy
from cayu.releases import ReleaseIdentity
from cayu.runtime import _elapsed_limit
from cayu.sessions import CompactSessionRequest, InterruptSessionRequest, ModelTarget
from cayu.storage import SQLiteSessionStore
from cayu.storage.migrations import SchemaMode
from cayu.tasks import InMemoryTaskStore, TaskCreate, TaskStatus

MODEL = "example/model"
# 10 input and 2 output tokens at the catalog's 1000 and 2000 nano-USD.
STEP = Decimal("0.000014")
# 10 input tokens at 5000 and 2 output tokens at 2000.
DEARER_STEP = Decimal("0.000054")
OPENAI = ModelTarget(provider_name="openai", model="gpt-6-luna")


class Gateway:
    """A Gateway whose catalog can change, slow down or go away."""

    def __init__(self) -> None:
        self.rows = [listed(MODEL)]
        self.statuses: list[int] = []
        self.status = 200
        # Sent with every failure, such as a Retry-After.
        self.failure_headers: dict[str, str] = {}
        self.stalled: asyncio.Event | None = None
        # Called as a read stalls.
        self.on_stall: Callable[[], None] | None = None
        self.reading = asyncio.Event()
        self.reads = 0
        # The event loop's time at each catalog read.
        self.read_at: list[float] = []
        self.posts = 0
        self.provider = gateway(self._handle)

    async def _handle(self, request: httpx.Request) -> httpx.Response:
        if request.method != "GET":
            self.posts += 1
            return completion(json.loads(request.content)["model"])
        self.reads += 1
        self.read_at.append(asyncio.get_running_loop().time())
        self.reading.set()
        if self.stalled is not None:
            if self.on_stall is not None:
                self.on_stall()
            await self.stalled.wait()
        status = self.statuses.pop(0) if self.statuses else self.status
        if status == 200:
            return catalog(self.rows)
        return httpx.Response(status, headers=self.failure_headers)


@pytest.fixture(autouse=True)
def clock(monkeypatch) -> Clock:
    """The clock ``GatewayPrices`` ages its catalog by, and retries that don't wait."""

    clock = Clock()
    defaults = {**(GatewayPrices.__init__.__kwdefaults__ or {}), "clock": clock}
    monkeypatch.setattr(GatewayPrices.__init__, "__kwdefaults__", defaults)
    monkeypatch.setattr(gateway_module, "_LOOKUP_RETRY_POLICY", RetryPolicy(initial_delay_s=0))
    return clock


def _app(upstream: Gateway | None, *, context_policy: Any = None, **options: Any) -> CayuApp:
    """An app with a managed monthly ceiling, the Gateway, and a provider beside it."""

    cloud = FakeCloud()
    cloud.values = {"budget.ceiling.app-month": 5}
    app = CayuApp(
        enable_logging=False,
        managed_settings=_controller(cloud),
        release_identity=ReleaseIdentity(id=RELEASE),
        **options,
    )
    return register(app, upstream, context_policy=context_policy)


def register(app: CayuApp, upstream: Gateway | None, *, context_policy: Any = None) -> CayuApp:
    """Register the Gateway, a provider beside it and the agent on ``app``."""

    usage = {"input_tokens": 1_000, "output_tokens": 0}
    beside = ScriptedModelProvider(
        response_factory=lambda request: [
            ModelStreamEvent.text_delta("ok"),
            ModelStreamEvent.completed({"finish_reason": "stop", "usage": usage}),
        ],
        name="openai",
    )
    app.register_provider(beside, default=upstream is None)
    if upstream is not None:
        app.register_provider(upstream.provider, default=True)
    app.register_agent(
        AgentSpec(
            name="assistant",
            model=MODEL,
            provider_options={"cayu_gateway": {"max_completion_tokens": 32}},
        ),
        **({} if context_policy is None else {"context_policy": context_policy}),
    )
    return app


async def _run(
    app: CayuApp,
    session_id: str,
    target: ModelTarget | None = None,
    messages: list[Message] | None = None,
) -> list[Any]:
    request = RunRequest(
        session_id=session_id,
        agent_name="assistant",
        messages=messages or [Message.text("user", "Hi")],
        target=target,
    )
    return [event async for event in app.run(request)]


async def _resume(app: CayuApp, session_id: str) -> list[Any]:
    request = ResumeRequest(session_id=session_id, messages=[Message.text("user", "Again")])
    return [event async for event in app.resume(request)]


def _checks(events: list[Any]) -> list[dict[str, Any]]:
    return [event.payload for event in events if event.type is EventType.BUDGET_CHECKED]


def _completed(events: list[Any]) -> bool:
    return events[-1].type is EventType.SESSION_COMPLETED


def _spent(events: list[Any]) -> Decimal:
    return Decimal(_checks(events)[0]["actual"])


def test_a_ceiling_admits_and_counts_gateway_runs() -> None:
    async def scenario() -> None:
        upstream = Gateway()
        app = _app(upstream)
        assert _completed(await _run(app, "s"))
        again = await _resume(app, "s")
        assert _completed(again) and _spent(again) == STEP
        assert upstream.posts == 2 and upstream.reads == 1

    asyncio.run(scenario())


def test_a_ceiling_refuses_the_step_past_it(clock) -> None:
    async def scenario() -> None:
        upstream = Gateway()
        app = _app(upstream)
        assert _completed(await _run(app, "s"))
        # 10 input tokens now cost more than the whole ceiling, and so does the first run.
        upstream.rows = [listed(MODEL, input_nano_usd=1_000_000_000)]
        clock.now += 301
        refused = await _run(app, "t")
        assert refused[-1].type is EventType.SESSION_INTERRUPTED and upstream.posts == 1
        assert _checks(refused)[0]["message"].startswith("Budget reached")

    asyncio.run(scenario())


def test_a_run_on_another_provider_never_waits_for_a_gateway_that_is_down(clock) -> None:
    async def scenario() -> None:
        upstream = Gateway()
        upstream.status = 503
        app = _app(upstream)
        assert _completed(await _run(app, "beside", OPENAI))
        assert upstream.reads == 0

        # Once the process has the price of what the Gateway cost, it counts that alone.
        upstream.status = 200
        assert _completed(await _run(app, "spent"))
        upstream.status, reads = 503, upstream.reads
        clock.now += 301
        after = await _run(app, "after", OPENAI)
        assert _completed(after), after[-1].payload
        assert _spent(after) > STEP and upstream.reads == reads

    asyncio.run(scenario())


def test_spend_another_provider_has_no_price_for_never_asks_the_gateway() -> None:
    async def scenario() -> None:
        # An earlier run on a model no price book lists, outside any ceiling.
        usage = {"input_tokens": 10, "output_tokens": 2}
        earlier = CayuApp(enable_logging=False)
        earlier.register_provider(
            ScriptedModelProvider(
                response_factory=lambda request: [
                    ModelStreamEvent.text_delta("ok"),
                    ModelStreamEvent.completed({"finish_reason": "stop", "usage": usage}),
                ],
                name="unlisted",
            ),
            default=True,
        )
        earlier.register_agent(AgentSpec(name="assistant", model="mystery/model"))
        assert _completed(await _run(earlier, "unpriced"))

        upstream = Gateway()
        upstream.status = 503
        app = _app(upstream, session_store=earlier.session_store, budget_store=earlier.budget_store)
        events = await _run(app, "beside", OPENAI)
        # Only that provider's prices could count it, so the Gateway isn't asked, and the
        # refusal names the step without a price, not the Gateway.
        assert upstream.reads == 0
        [check, *_] = _checks(events)
        assert check["unpriced_model_steps"] == 1 and check["limit_reached"]
        assert "prices could not be read" not in check["message"]

    asyncio.run(scenario())


@pytest.mark.parametrize("status", [200, 503])
def test_a_new_process_reads_the_catalog_once_to_count_gateway_spend(status: int) -> None:
    async def scenario() -> None:
        upstream = Gateway()
        first = _app(upstream)
        assert _completed(await _run(first, "spent"))
        upstream.status, upstream.reads = status, 0
        restarted = _app(
            upstream, session_store=first.session_store, budget_store=first.budget_store
        )
        events = await _run(restarted, "beside", OPENAI)
        [check, *_] = _checks(events)
        assert upstream.reads == 1
        if status == 200:
            assert _completed(events) and _spent(events) == STEP
            return
        # One attempt, then a refusal that says why. The next run asks again.
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        assert check["unpriced_model_steps"] == 1
        assert "prices could not be read: GatewayPricesUnavailable" in check["message"]
        upstream.status = 200
        assert _completed(await _resume(restarted, "beside"))

    asyncio.run(scenario())


def test_a_gateway_run_waits_out_a_retryable_failure_and_is_refused_past_it(clock) -> None:
    async def scenario() -> None:
        upstream = Gateway()
        upstream.statuses = [503, 503]
        app = _app(upstream)
        assert _completed(await _run(app, "s"))
        upstream.status = 403
        clock.now += 301
        refused = await _run(app, "refused")
        assert refused[-1].type is EventType.SESSION_INTERRUPTED and upstream.posts == 1
        assert _checks(refused)[0]["message"] == (
            "Budget cannot be verified because cayu_gateway/example/model: no matching model "
            "pricing (the Gateway's prices could not be read: GatewayPricesUnavailable)."
        )
        upstream.status = 200
        assert _completed(await _resume(app, "refused"))

    asyncio.run(scenario())


def test_a_gateway_run_refused_by_the_catalog_is_not_asked_again() -> None:
    """A final failure, such as 403, refuses the step after one read."""

    async def scenario() -> None:
        upstream = Gateway()
        upstream.statuses = [403]
        refused = await _run(_app(upstream), "s")
        assert refused[-1].type is EventType.SESSION_INTERRUPTED
        assert upstream.reads == 1 and upstream.posts == 0
        assert "prices could not be read" in _checks(refused)[0]["message"]

    asyncio.run(scenario())


def test_a_gateway_run_waits_as_the_gateway_asks_before_reading_again() -> None:
    """A rate limit is retried once, after the wait its Retry-After names."""

    async def scenario() -> None:
        upstream = Gateway()
        upstream.statuses = [429]
        upstream.failure_headers = {"Retry-After": "1"}
        assert _completed(await _run(_app(upstream), "s"))
        assert upstream.reads == 2 and upstream.posts == 1
        first, second = upstream.read_at
        assert second - first >= 1

    asyncio.run(scenario())


def _totals(book: PriceBook) -> SessionCostTotals:
    """One Gateway step's totals, priced if ``book`` has its price."""

    priced = int(input_rate(book, MODEL) is not None)
    return SessionCostTotals(
        session_id="s",
        currency="USD",
        model_steps=1,
        priced_model_steps=priced,
        unpriced_model_steps=1 - priced,
        missing_pricing_model_steps=1 - priced,
        missing_pricing_by_provider={} if priced else {"cayu_gateway": 1},
        total_cost=STEP if priced else Decimal(0),
    )


def test_totals_read_while_another_run_learns_the_prices_are_priced_again() -> None:
    async def scenario() -> None:
        upstream = Gateway()
        prices = PolicyPrices(_app(upstream))
        [limit] = _effective_budget_limits(
            (BudgetLimit.usd(5, scope="app"),), identity_namespace="app_policy"
        )
        prices.cover([limit])
        reading, release = asyncio.Event(), asyncio.Event()

        async def held(book: PriceBook) -> SessionCostTotals:
            if not reading.is_set():
                reading.set()
                await release.wait()
            return _totals(book)

        async def at_once(book: PriceBook) -> SessionCostTotals:
            return _totals(book)

        def cost(read: Any, provider_name: str, model: str) -> Any:
            return prices.cost(
                limit,
                read,
                provider_name=provider_name,
                model=model,
                billing_identity_state=UNRESOLVED_BILLING_IDENTITY,
                effective_at=datetime.now(UTC),
            )

        # A run on another provider totals past Gateway spend before the process has
        # its price; a Gateway run learns the price while that read is in flight.
        beside = asyncio.create_task(cost(held, OPENAI.provider_name, OPENAI.model))
        await reading.wait()
        gateway_run = await cost(at_once, "cayu_gateway", MODEL)
        assert gateway_run.summary.missing_pricing_model_steps == 0
        release.set()
        priced = await beside
        assert priced.summary.missing_pricing_model_steps == 0 and priced.unread is None
        assert upstream.reads == 1

    asyncio.run(asyncio.wait_for(scenario(), 30))


ELAPSED_LIMIT = 3600


def _elapsed_limit_passes_in_a_stalled_read(upstream: Gateway, monkeypatch) -> None:
    """The run's ``ELAPSED_LIMIT`` ends the step in flight once a catalog read stalls, so no
    machine is slow enough to end it earlier."""

    timers: list[asyncio.Timeout] = []

    def timeout(delay: float) -> asyncio.Timeout:
        assert 0 < delay <= ELAPSED_LIMIT
        timers.append(asyncio.timeout(None))
        return timers[-1]

    def pass_now() -> None:
        timers[-1].reschedule(asyncio.get_running_loop().time())

    upstream.on_stall = pass_now
    monkeypatch.setattr(
        _elapsed_limit, "asyncio", SimpleNamespace(**{**vars(asyncio), "timeout": timeout})
    )


def test_a_stalled_catalog_ends_at_the_runs_elapsed_limit(monkeypatch) -> None:
    async def scenario() -> None:
        upstream = Gateway()
        upstream.stalled = asyncio.Event()
        _elapsed_limit_passes_in_a_stalled_read(upstream, monkeypatch)
        app = _app(upstream)
        request = RunRequest(
            session_id="s",
            agent_name="assistant",
            messages=[Message.text("user", "Hi")],
            limits=RunLimits(max_elapsed_seconds=ELAPSED_LIMIT),
        )
        events = [event async for event in app.run(request)]
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        assert "elapsed_seconds" in json.dumps(events[-1].payload)
        assert upstream.reads == 1 and upstream.posts == 0
        upstream.stalled.set()

    asyncio.run(asyncio.wait_for(scenario(), 30))


def test_a_stalled_catalog_after_the_model_call_ends_at_the_runs_elapsed_limit(
    clock, monkeypatch
) -> None:
    """The check after the step is bounded by max_elapsed_seconds too."""

    async def scenario() -> None:
        upstream = Gateway()
        _elapsed_limit_passes_in_a_stalled_read(upstream, monkeypatch)
        app = _app(upstream)
        original = upstream.provider.stream

        def stream(request):
            # The book expires during the call, and the next catalog read stalls.
            clock.now += 301
            upstream.stalled = asyncio.Event()
            return original(request)

        upstream.provider.stream = stream
        request = RunRequest(
            session_id="s",
            agent_name="assistant",
            messages=[Message.text("user", "Hi")],
            limits=RunLimits(max_elapsed_seconds=ELAPSED_LIMIT),
        )
        events = [event async for event in app.run(request)]
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        assert "elapsed_seconds" in json.dumps(events[-1].payload)
        assert upstream.posts == 1 and upstream.reads == 2
        assert upstream.stalled is not None
        upstream.stalled.set()

    asyncio.run(asyncio.wait_for(scenario(), 30))


def test_a_model_that_left_the_catalog_still_counts_but_is_not_admitted(clock) -> None:
    async def scenario() -> None:
        upstream = Gateway()
        app = _app(upstream)
        assert _completed(await _run(app, "spent"))
        upstream.rows = [listed("example/other")]
        clock.now += 301
        refused = await _run(app, "refused")
        assert refused[-1].type is EventType.SESSION_INTERRUPTED
        assert _checks(refused)[0]["message"].endswith("no matching model pricing.")
        beside = await _run(app, "beside", OPENAI)
        assert _completed(beside) and _spent(beside) == STEP

    asyncio.run(scenario())


def test_totals_a_run_has_cached_follow_a_changed_price(clock) -> None:
    async def scenario() -> None:
        upstream = Gateway()
        app = _app(upstream)
        assert _completed(await _run(app, "s"))
        # The run checks its ceiling again after the step, from totals it keeps.
        original = upstream.provider.stream

        def stream(request):
            upstream.rows = [listed(MODEL, input_nano_usd=5000)]
            clock.now += 301
            return original(request)

        upstream.provider.stream = stream
        events = await _resume(app, "s")
        assert _completed(events)
        actual = [Decimal(check["actual"]) for check in _checks(events)]
        assert actual[0] == STEP
        assert actual[-1] in {STEP, 2 * DEARER_STEP}
        assert len({check["budget_limit_id"] for check in _checks(events)}) == 1
        assert _spent(await _resume(app, "s")) == 2 * DEARER_STEP

    asyncio.run(scenario())


def test_the_policy_and_its_identity_stay_as_they_are_without_a_gateway() -> None:
    async def scenario() -> None:
        upstream = Gateway()
        app = _app(upstream)
        month = BudgetWindow.calendar(period="month")
        plain = BudgetLimit.usd(5, scope="app", window=month)
        assert app.budget_policy is None
        ran = await _run(app, "s")
        assert _completed(ran)
        assert app.budget_policy is None
        without = await _run(_app(None), "s", OPENAI)
        assert _checks(ran)[0]["budget_limit_id"] == _checks(without)[0]["budget_limit_id"]

        # Another app with the same amount in its own policy has a
        # plain limit, priced from its own Gateways and never from this app's.
        own = Gateway()
        copied = CayuApp(enable_logging=False, budget_policy=BudgetPolicy(limits=(plain,)))
        copied.register_provider(own.provider, default=True)
        copied.register_agent(AgentSpec(name="assistant", model=MODEL))
        reads = upstream.reads
        assert _completed(await _run(copied, "s"))
        assert upstream.reads == reads and own.reads == 1

    asyncio.run(scenario())


def test_a_code_limit_with_a_book_of_its_own_keeps_it() -> None:
    """A book the code chose isn't extended with the Gateway's prices."""

    async def scenario() -> None:
        upstream = Gateway()
        own = PriceBook.model_validate_json(default_price_book().model_dump_json())
        code = BudgetPolicy(limits=(BudgetLimit.usd(1, scope="app", pricing=own),))
        events = await _run(_app(upstream, budget_policy=code), "s")
        assert events[-1].type is EventType.SESSION_INTERRUPTED and upstream.posts == 0
        assert Decimal(_checks(events)[-1]["maximum"]) == 1

    asyncio.run(scenario())


def test_an_interrupt_ends_a_run_that_is_reading_the_catalog() -> None:
    async def scenario() -> None:
        upstream = Gateway()
        upstream.stalled = asyncio.Event()
        app = _app(upstream)
        running = asyncio.create_task(_run(app, "s"))
        await upstream.reading.wait()
        request = InterruptSessionRequest(session_id="s", reason="stop")
        interrupted = [event async for event in app.interrupt_session(request)]
        assert interrupted[-1].type is EventType.SESSION_INTERRUPTED
        with contextlib.suppress(asyncio.CancelledError):
            await running
        assert upstream.posts == 0
        upstream.stalled.set()
        assert _completed(await _resume(app, "s"))

    asyncio.run(asyncio.wait_for(scenario(), 30))


def _deadline_passes_in_a_stalled_read(upstream: Gateway) -> None:
    """The run's deadline passes once a catalog read stalls, so no machine is slow enough to
    pass it while the run is still being set up."""

    def pass_now() -> None:
        timers = deadlines._TIMERS.get()
        assert timers, "the catalog is read outside the run's deadline"
        for timer, deadline in timers:
            deadline._expired_observed = True
            timer.reschedule(asyncio.get_running_loop().time())

    upstream.on_stall = pass_now


def test_a_stalled_catalog_ends_at_the_runs_deadline() -> None:
    async def scenario() -> None:
        upstream = Gateway()
        upstream.stalled = asyncio.Event()
        _deadline_passes_in_a_stalled_read(upstream)
        request = RunRequest(
            agent_name="assistant",
            messages=[Message.text("user", "Hi")],
            execution_deadline=ExecutionDeadline.after(ELAPSED_LIMIT),
        )
        events = [event async for event in _app(upstream).run(request)]
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        assert events[-1].payload.get("limit") == "execution_deadline"
        assert upstream.reads == 1 and upstream.posts == 0

    asyncio.run(asyncio.wait_for(scenario(), 30))


def _compacting(upstream: Gateway, **options: Any) -> CayuApp:
    # The compactor sets no output cap, so its calls are held at the Gateway's limit.
    upstream.rows[0]["cayu"].update(max_input_tokens=1_000_000, max_output_tokens=1_000)
    policy = CheckpointCompactionContextPolicy(
        compactor=ModelCompactor(provider=upstream.provider, model=MODEL),
        max_user_turns=1,
        **options,
    )
    return _app(upstream, context_policy=policy)


OLDER_TURN = [
    Message.text("user", "old"),
    Message.text("assistant", "old answer"),
    Message.text("user", "current"),
]


def test_automatic_compaction_through_the_gateway_runs_under_a_ceiling() -> None:
    async def scenario() -> None:
        upstream = Gateway()
        app = _compacting(upstream, compact_after_messages=2)
        # The run itself is on another provider; only its compaction uses the Gateway.
        events = await _run(app, "s", OPENAI, OLDER_TURN)
        assert _completed(events), events[-1].payload
        assert EventType.CONTEXT_COMPACTION_COMPLETED in {event.type for event in events}
        assert upstream.posts == 1 and upstream.reads == 1
        assert _spent(await _run(app, "t", OPENAI)) > STEP

    asyncio.run(scenario())


@pytest.mark.parametrize("status", [200, 403])
def test_explicit_compaction_through_the_gateway_is_checked_at_its_prices(status: int) -> None:
    async def scenario() -> None:
        upstream = Gateway()
        app = _compacting(upstream)
        assert _completed(await _run(app, "s", OPENAI, OLDER_TURN))
        upstream.status = status
        session = await app.session_store.load("s")
        assert session is not None
        request = CompactSessionRequest(
            session_id="s",
            idempotency_key="compact",
            expected_run_epoch=session.run_epoch,
            expected_transcript_cursor=len(await app.session_store.load_transcript("s")),
        )
        events = []
        with (
            contextlib.nullcontext()
            if status == 200
            else pytest.raises(RuntimeError, match="could not be read")
        ):
            async for event in app.compact_session(request):
                events.append(event)
        assert upstream.posts == (1 if status == 200 else 0)
        last = EventType.CONTEXT_COMPACTION_FAILED if status != 200 else None
        assert last is None or events[-1].type is last

    asyncio.run(scenario())


class _Adapter:
    name = "adapter"

    def __init__(self, target: ModelTarget) -> None:
        self.provider_name = target.provider_name
        self.model = target.model

    async def stream(self, context):
        usage = {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}
        yield ExternalAgentEvent(id="1", kind="usage", payload=usage)
        yield ExternalAgentEvent(id="2", kind="result", payload={"text": "done"})


@pytest.mark.parametrize("gateway_run", [True, False])
def test_an_external_run_is_checked_at_the_gateways_prices(gateway_run: bool) -> None:
    async def scenario() -> None:
        upstream = Gateway()
        app = _app(upstream, task_store=InMemoryTaskStore())
        assert _completed(await _run(app, "spent"))
        target = ModelTarget(provider_name="cayu_gateway", model=MODEL) if gateway_run else OPENAI

        async def external(deadline: float = 30) -> Any:
            request = RunRequest(
                agent_name="external",
                messages=[Message.text("user", "Hi")],
                execution_deadline=ExecutionDeadline.after(deadline),
            )
            return await run_external_agent(app, request, _Adapter(target), prompt="Hi")

        await external()
        upstream.status = 403
        fresh = _app(
            upstream,
            task_store=InMemoryTaskStore(),
            session_store=app.session_store,
            budget_store=app.budget_store,
        )
        app = fresh
        with pytest.raises(ExternalAgentBudgetExceeded):
            await external()

    asyncio.run(scenario())


def test_a_stalled_catalog_ends_an_external_run_and_its_task() -> None:
    async def scenario() -> None:
        upstream = Gateway()
        upstream.stalled = asyncio.Event()
        _deadline_passes_in_a_stalled_read(upstream)
        tasks = InMemoryTaskStore()
        app = _app(upstream, task_store=tasks)
        await app.create_task(TaskCreate(task_id="t", type="work", input={}))
        request = RunRequest(
            agent_name="external",
            task_id="t",
            messages=[Message.text("user", "Hi")],
            execution_deadline=ExecutionDeadline.after(ELAPSED_LIMIT),
        )
        target = ModelTarget(provider_name="cayu_gateway", model=MODEL)
        with pytest.raises(ExecutionDeadlineExceeded):
            await run_external_agent(app, request, _Adapter(target), prompt="Hi")
        task = await tasks.load_task("t")
        assert task is not None and task.status is TaskStatus.FAILED
        assert task.error is not None and task.error["error"] == "ExecutionDeadlineExceeded"
        assert upstream.reads == 1 and upstream.posts == 0

    asyncio.run(asyncio.wait_for(scenario(), 30))


@pytest.fixture(params=["sqlite", "postgres"])
def open_store(request, tmp_path):
    """Open one database again and again, as each process of a deployment does."""

    if request.param == "sqlite":

        async def opened():
            return SQLiteSessionStore(tmp_path / "shared.sqlite", schema_mode=SchemaMode.CREATE)

        return opened
    dsn = request.getfixturevalue("postgres_test_dsn")

    async def opened_postgres():
        from cayu.storage.postgres import PostgresSessionStore

        store = PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)
        await store.ensure_schema()
        return store

    return opened_postgres


def test_processes_on_one_database_count_each_others_gateway_spend(open_store) -> None:
    async def scenario() -> None:
        upstream, stores = Gateway(), [await open_store(), await open_store()]
        first, second = (_app(upstream, session_store=store) for store in stores)
        try:
            assert _completed(await _run(first, "first"))
            assert upstream.reads == 1
            beside = await _run(second, "beside", OPENAI)
            assert _completed(beside) and _spent(beside) == STEP
            # Each process has its own copy of the catalog.
            assert upstream.reads == 2
            assert _completed(await _run(second, "second"))
            assert upstream.reads == 2
            resumed = await _resume(first, "first")
            assert _completed(resumed) and _spent(resumed) > 2 * STEP

            # Runs at the same time in both, and one that moves between them.
            runs = await asyncio.gather(
                *(_run(app, f"{i}", None) for i, app in enumerate((first, second)))
            )
            assert all(map(_completed, runs))
            moved = await _resume(second, "first")
            assert _completed(moved)
            assert {check["unpriced_model_steps"] for check in _checks(moved)} == {0}
        finally:
            for store in stores:
                await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("agent", ["assistant", "uncapped"])
@pytest.mark.parametrize("repeats", [False, True])
def test_a_fee_per_request_is_held_unless_the_client_may_send_it_again(repeats, agent) -> None:
    """Also for a call that is only checked, since nothing says how much it can use."""

    async def scenario() -> None:
        upstream = Gateway()
        fee = {"schema_version": 1, "dimension": "requests", "nano_usd": 10**9, "per_units": 1}
        upstream.rows[0]["cayu"]["components"].append(fee)
        upstream.provider.may_repeat_requests = repeats
        app = _app(upstream)
        app.register_agent(AgentSpec(name="uncapped", model=MODEL))
        request = RunRequest(
            session_id="s", agent_name=agent, messages=[Message.text("user", "Hi")]
        )
        events = [event async for event in app.run(request)]
        if not repeats and agent == "uncapped":
            assert _completed(events)
            assert not [e for e in events if e.type is EventType.BUDGET_RESERVED]
            return
        if not repeats:
            [held] = [e.payload for e in events if e.type is EventType.BUDGET_RESERVED]
            # The fee is one dollar.
            assert 1 < Decimal(held["requested"]) < Decimal("1.1")
            assert _completed(events)
            return
        [failed] = [e.payload for e in events if e.type is EventType.BUDGET_RESERVATION_FAILED]
        assert "has a fee per request" in failed["message"]
        assert events[-1].type is EventType.SESSION_INTERRUPTED and upstream.posts == 0

    asyncio.run(scenario())


@pytest.mark.parametrize("limit", [None, 64])
def test_output_is_held_at_the_gateways_limit_when_the_request_sets_no_cap(limit, caplog) -> None:
    async def scenario() -> None:
        upstream = Gateway()
        if limit is not None:
            upstream.rows[0]["cayu"].update(max_input_tokens=1_000_000, max_output_tokens=limit)
        app = _app(upstream)
        app.register_agent(AgentSpec(name="uncapped", model=MODEL))
        request = RunRequest(
            session_id="s", agent_name="uncapped", messages=[Message.text("user", "Hi")]
        )
        events = [event async for event in app.run(request)]
        assert _completed(events)
        assert upstream.posts == 1 and upstream.reads == 1
        held = any(e.type is EventType.BUDGET_RESERVED for e in events)
        assert held is (limit is not None)
        # Nothing says how much the call can use: the ceiling is only checked, and the log
        # says for which model, and what gives it a bound.
        assert (f"{MODEL} has no known output limit" in caplog.text) is not held
        assert ("cayu_gateway.max_completion_tokens" in caplog.text) is not held

    asyncio.run(scenario())

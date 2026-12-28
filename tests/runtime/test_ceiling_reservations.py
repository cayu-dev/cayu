"""Every model call holds the most it can cost under a spending ceiling before it is sent."""

from __future__ import annotations

import ast
import asyncio
from collections.abc import Callable
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from tests.runtime.test_live_budget_amount import Channel, Cloud

import cayu
from cayu import (
    AgentSpec,
    CayuApp,
    EventType,
    Message,
    ResumeRequest,
    RunRequest,
    Tool,
    ToolResult,
    ToolSpec,
)
from cayu.budgets import (
    BudgetChargeRefused,
    BudgetCharges,
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    InMemoryBudgetLedger,
    default_price_book,
)
from cayu.context import (
    CheckpointCompactionContextPolicy,
    MessageWindowContextPolicy,
    ModelCompactor,
    RecentTurnsContextPolicy,
)
from cayu.deadlines import ExecutionDeadline
from cayu.evals import ScriptedModelProvider
from cayu.external_agents.base import ExternalAgentBudgetExceeded, ExternalAgentEvent
from cayu.external_agents.recording import run_external_agent
from cayu.managed_settings import ManagedSettings
from cayu.messages import ProviderStatePart
from cayu.providers import (
    ModelContextOverflowError,
    ModelProvider,
    ModelProviderError,
    ModelRequest,
    ModelStreamEvent,
)
from cayu.providers._output_caps import bundled_model_catalog
from cayu.providers.retry_policy import RetryPolicy
from cayu.runtime import _model_step_executor
from cayu.runtime._compaction import automatic, explicit
from cayu.runtime._fork_cap_requests import call_size
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import CompactSessionRequest, ModelFailoverPolicy, ModelTarget
from cayu.storage import (
    PostgresBudgetLedger,
    PostgresSessionStore,
    SQLiteBudgetLedger,
    SQLiteSessionStore,
)
from cayu.storage.migrations import SchemaMode
from cayu.tasks import InMemoryTaskStore
from cayu.tools.inference import AuxiliaryInferencePolicy, InferenceLimits

CEILING = "budget.ceiling.app-month"
MODEL = "gpt-6-luna"
# What the bundled price book asks for a million input and output tokens of MODEL.
INPUT, OUTPUT, CACHE_WRITE = Decimal("0.10"), Decimal("0.50"), Decimal("0.125")
OUTPUT_LIMIT = 128_000
USAGE = {"input_tokens": 1_000, "output_tokens": 1_000}
SPENT = (INPUT + OUTPUT) / 1_000


def answer(text: str = "ok", reason: str = "stop") -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.text_delta(text),
        ModelStreamEvent.completed({"finish_reason": reason, "usage": USAGE}),
    ]


def build(
    cloud: Cloud,
    respond: Callable[[ModelRequest], list[ModelStreamEvent]] = lambda request: answer(),
    *,
    name: str = "openai",
    model: str = MODEL,
    cap: int | None = None,
    tools: tuple[Tool, ...] = (),
    context_policy: Any = None,
    context_overflow_policy: Any = None,
    provider: ModelProvider | None = None,
    metadata: dict[str, Any] | None = None,
    **options: Any,
) -> CayuApp:
    options.setdefault("budget_ledger", InMemoryBudgetLedger())
    app = CayuApp(enable_logging=False, managed_settings=ManagedSettings(Channel(cloud)), **options)
    provider = provider or ScriptedModelProvider(response_factory=respond, name=name)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(
            name="assistant",
            model=model,
            metadata=metadata or {},
            provider_options={} if cap is None else {name: {"max_output_tokens": cap}},
        ),
        tools=list(tools),
        context_overflow_policy=context_overflow_policy,
        **({} if context_policy is None else {"context_policy": context_policy}),
    )
    return app


async def run(app: CayuApp, session_id: str = "s", **options: Any) -> list[Any]:
    options.setdefault("messages", [Message.text("user", "Hi")])
    request = RunRequest(agent_name="assistant", session_id=session_id, **options)
    return [event async for event in app.run(request)]


def of(events: list[Any], event_type: EventType) -> list[dict[str, Any]]:
    return [event.payload for event in events if event.type is event_type]


class Sent:
    """What the ledger held under a ceiling as each model call was sent."""

    def __init__(self, monkeypatch) -> None:
        self.held: list[Decimal] = []
        self.requests: list[Any] = []
        self.ledger: Any = None
        send = ModelProvider.runtime_stream

        def runtime_stream(provider: ModelProvider, request: ModelRequest):
            self.requests.append((provider.name, request.model_dump(mode="json")))
            self.held.append(
                sum(
                    (
                        record.reserved_amount
                        for record in self.ledger._records.values()
                        if record.status == "active"
                    ),
                    Decimal(0),
                )
            )
            return send(provider, request)

        monkeypatch.setattr(ModelProvider, "runtime_stream", runtime_stream)


def busy() -> list[ModelStreamEvent]:
    raise ModelProviderError("busy", provider="openai", status_code=503, retryable=True)


async def step(cloud: Cloud, sent: Sent, **options: Any) -> int:
    app = build(cloud, **options)
    sent.ledger = app.budget_ledger
    await run(app)
    return 1


async def retried_step(cloud: Cloud, sent: Sent, **options: Any) -> int:
    app = build(cloud, lambda request: busy() if len(sent.held) == 1 else answer(), **options)
    sent.ledger = app.budget_ledger
    await run(app, retry_policy=RetryPolicy(max_attempts=2, initial_delay_s=0))
    return 2


async def failed_over_step(cloud: Cloud, sent: Sent, **options: Any) -> int:
    app = build(cloud, lambda request: busy(), **options)
    app.register_provider(
        ScriptedModelProvider(response_factory=lambda request: answer(), name="anthropic")
    )
    sent.ledger = app.budget_ledger
    await run(
        app,
        retry_policy=RetryPolicy(max_attempts=1),
        failover=ModelFailoverPolicy(
            fallbacks=(ModelTarget(provider_name="anthropic", model="claude-opus-5-5"),)
        ),
    )
    return 2


BOUNDS = InferenceLimits(max_input_tokens=1_000, max_output_tokens=1_000, timeout_seconds=30)


class Summarize(Tool):
    """Makes a model call of its own through ``ctx.inference``."""

    spec = ToolSpec(
        name="summarize",
        input_schema={"type": "object"},
        auxiliary_inference=AuxiliaryInferencePolicy(limits=BOUNDS, purposes=("tool.summary",)),
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests.summarize", behavior_version="1", implementation_version="1"
        ),
    )

    async def run(self, ctx, args) -> ToolResult:
        assert ctx.inference is not None
        response = await ctx.inference.invoke(
            ModelRequest(model=MODEL, messages=[Message.text("user", "nested")]),
            purpose="tool.summary",
            limits=BOUNDS,
        )
        return ToolResult(content=response.text)


def summarizing(cloud: Cloud, **options: Any) -> CayuApp:
    calls = iter(
        [
            [
                ModelStreamEvent.tool_call(id="call-1", name="summarize", arguments={}),
                ModelStreamEvent.completed({"finish_reason": "tool_calls", "usage": USAGE}),
            ],
            answer("summary"),
            answer(),
        ]
    )
    return build(cloud, lambda request: next(calls), tools=(Summarize(),), **options)


async def auxiliary_call(cloud: Cloud, sent: Sent, **options: Any) -> int:
    app = summarizing(cloud, **options)
    sent.ledger = app.budget_ledger
    events = await run(app)
    assert of(events, EventType.TOOL_CALL_COMPLETED), [(e.type, e.payload) for e in events][-4:]
    return 3


OLDER_TURN = [
    Message.text("user", "old"),
    Message.text("assistant", "old answer"),
    Message.text("user", "current"),
]


def compacting(
    cloud: Cloud,
    compactor: ModelProvider | None = None,
    *,
    app_options: dict[str, Any] | None = None,
    **options: Any,
) -> CayuApp:
    compactor = compactor or ScriptedModelProvider(
        response_factory=lambda request: answer("short"), name="openai"
    )
    policy = CheckpointCompactionContextPolicy(
        compactor=ModelCompactor(provider=compactor, model=MODEL, max_input_chars=1_000),
        max_user_turns=1,
        **options,
    )
    return build(cloud, context_policy=policy, **(app_options or {}))


async def automatic_compaction(cloud: Cloud, sent: Sent, **options: Any) -> int:
    app = compacting(cloud, compact_after_messages=2, app_options=options)
    sent.ledger = app.budget_ledger
    events = await run(app, messages=OLDER_TURN)
    assert of(events, EventType.CONTEXT_COMPACTION_COMPLETED)
    return 2


async def explicit_compaction(
    cloud: Cloud,
    sent: Sent,
    app: CayuApp | None = None,
    messages: list[Message] = OLDER_TURN,
    **options: Any,
) -> int:
    app = app or compacting(cloud, app_options=options)
    sent.ledger = app.budget_ledger
    await run(app, messages=messages)
    session = await app.session_store.load("s")
    assert session is not None
    request = CompactSessionRequest(
        session_id="s",
        idempotency_key="compact",
        expected_run_epoch=session.run_epoch,
        expected_transcript_cursor=len(await app.session_store.load_transcript("s")),
    )
    events = [event async for event in app.compact_session(request)]
    assert of(events, EventType.CONTEXT_COMPACTION_COMPLETED)
    return 2


@pytest.mark.parametrize(
    "path",
    [
        step,
        retried_step,
        failed_over_step,
        auxiliary_call,
        automatic_compaction,
        explicit_compaction,
    ],
)
def test_no_call_is_sent_before_it_is_held(path, monkeypatch) -> None:
    sent = Sent(monkeypatch)

    async def main() -> None:
        assert await path(Cloud(values={CEILING: 100}), sent) == len(sent.held)
        assert all(sent.held), sent.held
        assert not [r for r in sent.ledger._records.values() if r.status == "active"]

    asyncio.run(main())


def funding(output_tokens: int) -> BudgetPolicy:
    """A budget of the application itself, which funds this much output for a step."""

    limit = BudgetLimit(
        scope="app",
        max_estimated_cost=Decimal(100),
        pricing=default_price_book(),
        reservation=BudgetReservation(max_input_tokens=1, max_output_tokens=output_tokens),
    )
    return BudgetPolicy(limits=(limit,))


async def overflowed_step(cloud: Cloud, sent: Sent, **options: Any) -> int:
    def respond(request: ModelRequest) -> list[ModelStreamEvent]:
        if len(sent.held) == 1:
            raise ModelContextOverflowError("too large", provider="openai", status_code=400)
        return answer()

    policy = RecentTurnsContextPolicy(max_user_turns=1)
    app = build(cloud, respond, context_overflow_policy=policy, **options)
    sent.ledger = app.budget_ledger
    events = await run(app, messages=OLDER_TURN)
    assert events[-1].type is EventType.SESSION_COMPLETED
    return 2


@pytest.mark.parametrize("funded", [False, True])
@pytest.mark.parametrize(
    "path",
    [
        step,
        retried_step,
        failed_over_step,
        overflowed_step,
        automatic_compaction,
        explicit_compaction,
    ],
)
def test_the_request_that_is_sized_is_the_one_that_is_sent(path, funded, monkeypatch) -> None:
    sent = Sent(monkeypatch)
    sized: list[Any] = []

    async def recorded(provider, provider_name, request, counted=None):
        sized.append((provider.name, request.model_dump(mode="json")))
        return await call_size(provider, provider_name, request, counted)

    for module in (_model_step_executor, automatic, explicit):
        monkeypatch.setattr(module, "call_size", recorded)
    options = {"budget_policy": funding(1_000)} if funded else {}
    assert asyncio.run(path(Cloud(values={CEILING: 100}), sent, **options)) == len(sent.held)
    assert sized == sent.requests


@pytest.mark.parametrize("automatic", [True, False])
@pytest.mark.parametrize("amounts", [(None, 100), (100, None)])
def test_each_call_of_a_compaction_is_held_by_the_ceiling_set_then(
    automatic, amounts, monkeypatch
) -> None:
    sent = Sent(monkeypatch)
    before, after = amounts
    cloud = Cloud(values={CEILING: before} if before else {})

    held: list[Decimal] = []

    class ChangedMeanwhile(ScriptedModelProvider):
        async def stream(self, request):
            held.append(sent.held[-1])
            if len(held) == 1:
                cloud.values = {CEILING: after} if after else {}
                cloud.revision += 1
                await app.managed_settings_controller.poll_once()
            for event in answer("short"):
                yield event

    compactor = ChangedMeanwhile(response_factory=lambda request: answer(), name="openai")
    app = compacting(cloud, compactor, **({"compact_after_messages": 2} if automatic else {}))
    # More than one call can summarize.
    messages = [Message.text("user", "old " * 600), *OLDER_TURN]

    async def main() -> None:
        if automatic:
            sent.ledger = app.budget_ledger
            events = await run(app, messages=messages)
            assert of(events, EventType.CONTEXT_COMPACTION_COMPLETED)
        else:
            await explicit_compaction(cloud, sent, app, messages)

    asyncio.run(main())
    assert len(held) > 1
    assert [bool(amount) for amount in held] == [bool(before)] + [bool(after)] * (len(held) - 1)


@pytest.mark.parametrize("left", [Decimal("0.0002"), Decimal("0.0008")])
def test_a_single_call_counts_what_was_spent_before_the_ceiling(left) -> None:
    async def main() -> None:
        cloud = Cloud()
        app = build(cloud, cap=1_000)
        await run(app)
        cloud.values = {CEILING: float(SPENT + left)}
        cloud.revision += 1
        await app.managed_settings_controller.poll_once()
        # The next call may cost a little over 0.0005.
        events = await run(app, "next")
        if left > Decimal("0.0006"):
            assert events[-1].type is EventType.SESSION_COMPLETED
        else:
            assert f"and {SPENT.normalize()} of the spending ceiling" in refused(events)
            assert not of(events, EventType.MODEL_STARTED)

    asyncio.run(main())


# Every place in Cayu that sends a model call, and what holds it under a ceiling.
SENDERS = {
    # Model steps, held by ``reserve_for_model_step``.
    "runtime/_live_model_attempt.py": "held",
    # ``ctx.inference``, held by ``reserve_operation_budgets``.
    "runtime/_auxiliary_inference.py": "held",
    # Both kinds of compaction, held by ``run_automatic_compaction_dispatch`` and
    # ``_reserve_compaction_budget``.
    "context/base.py": "held",
    # Opens the stream for the callers above and below.
    "runtime/_provider_stream.py": "entrance",
    # No budget of the application covers these two: neither runs in a session.
    "runtime/_model_check.py": "outside budgets",
    "verification/_provider_completion_verifier_runtime.py": "outside budgets",
}
# The calls of an external agent are sent by its own CLI, so its ceilings are only checked
# (``external_agents/recording.py``), and nothing there opens a model stream.


def test_a_new_place_that_sends_model_calls_has_to_say_what_holds_them() -> None:
    """Fails when a module starts to send model calls: add it with a case above."""

    root = Path(cayu.__file__).parent
    entrances = {"runtime_stream", "_admitted_model_provider_events"}
    senders = set()
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if not any(name in text for name in entrances):
            continue
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.Call):
                called = getattr(node.func, "attr", getattr(node.func, "id", None))
                if called in entrances:
                    senders.add(path.relative_to(root).as_posix())
    assert senders == set(SENDERS)


def refused(events: list[Any]) -> str:
    [failure] = of(events, EventType.BUDGET_RESERVATION_FAILED)
    assert events[-1].type is EventType.SESSION_INTERRUPTED
    return failure["message"]


def test_a_step_holds_its_output_cap_or_else_the_models_limit(monkeypatch) -> None:
    sent = Sent(monkeypatch)

    async def main() -> None:
        for cap, output in ((None, OUTPUT_LIMIT), (2_000, 2_000)):
            app = build(Cloud(values={CEILING: 100}), cap=cap)
            sent.ledger = app.budget_ledger
            events = await run(app)
            [held] = of(events, EventType.BUDGET_RESERVED)
            most_output = OUTPUT * output / 1_000_000
            # The rest is the request's own size, a few hundred bytes at the dearer rate.
            assert most_output < sent.held[-1] < most_output + CACHE_WRITE * 10_000 / 1_000_000
            assert Decimal(held["requested"]) == sent.held[-1]
            [settled] = of(events, EventType.BUDGET_RECONCILED)
            assert Decimal(settled["actual_amount"]) == SPENT

    asyncio.run(main())


@pytest.mark.parametrize("changed", [False, True])
def test_a_later_step_holds_the_providers_count_of_what_it_already_sent(
    changed, monkeypatch
) -> None:
    sent = Sent(monkeypatch)
    text = "x" * 40_000

    async def main() -> None:
        policy = MessageWindowContextPolicy(max_messages=3) if changed else None
        app = build(Cloud(values={CEILING: 100}), cap=1_000, context_policy=policy)
        sent.ledger = app.budget_ledger
        await run(app, messages=[Message.text("user", "Hi"), Message.text("user", text)])
        again = ResumeRequest(session_id="s", messages=[Message.text("user", "Again")])
        events = [event async for event in app.resume(again)]
        assert events[-1].type is EventType.SESSION_COMPLETED

    asyncio.run(main())
    first, later = ((held - OUTPUT / 1_000) * 1_000_000 / CACHE_WRITE for held in sent.held)
    assert first > len(text)
    # The provider counted 1,000 tokens for the first request and 1,000 for its answer. The rest counts in bytes, and
    # so does everything when the first messages aren't the ones it counted.
    assert later > len(text) if changed else 2_000 < later < 4_000


def test_an_overflow_retry_holds_the_request_it_sends(monkeypatch) -> None:
    sent = Sent(monkeypatch)

    def respond(request: ModelRequest) -> list[ModelStreamEvent]:
        if len(sent.held) == 1:
            raise ModelContextOverflowError("too large", provider="openai", status_code=400)
        return answer()

    async def main() -> None:
        app = build(
            Cloud(values={CEILING: 100}),
            respond,
            cap=1_000,
            context_overflow_policy=RecentTurnsContextPolicy(max_user_turns=1),
        )
        sent.ledger = app.budget_ledger
        long = Message.text("user", "x" * 40_000)
        events = await run(app, messages=[long, Message.text("user", "Hi")])
        assert events[-1].type is EventType.SESSION_COMPLETED

    asyncio.run(main())
    first, second = ((held - OUTPUT / 1_000) * 1_000_000 / CACHE_WRITE for held in sent.held)
    assert first > 40_000 and second < 3_000


def test_an_overflow_retry_holds_the_output_a_code_budget_leaves_it(monkeypatch) -> None:
    sent = Sent(monkeypatch)
    cloud = Cloud(values={CEILING: 100})
    asyncio.run(overflowed_step(cloud, sent, budget_policy=funding(1_000)))
    # The agent sets no cap: the budget's 1,000 tokens are sent, not the model's 128,000.
    # The code budget and the ceiling each hold them.
    assert len(sent.held) == 2
    assert all(2 * OUTPUT / 1_000 < held < 3 * OUTPUT / 1_000 for held in sent.held)


@pytest.mark.parametrize("label", ["prompt", "container"])
def test_an_agents_metadata_does_not_change_what_is_held(label, monkeypatch) -> None:
    sent = Sent(monkeypatch)

    async def main() -> None:
        app = build(Cloud(values={CEILING: 100}), cap=1_000, metadata={label: "v2"})
        sent.ledger = app.budget_ledger
        events = await run(app)
        assert events[-1].type is EventType.SESSION_COMPLETED

    asyncio.run(main())
    assert sent.held[0] < 2 * OUTPUT / 1_000


def test_what_the_provider_keeps_is_not_sized_by_the_requests_bytes() -> None:
    kept = ProviderStatePart(provider="openai", state={"type": "response_ref", "id": "r"})
    messages = [
        Message.text("user", "Hi"),
        Message(role="assistant", content=[kept]),
        Message.text("user", "Again"),
    ]
    provider = ScriptedModelProvider(response_factory=lambda request: answer(), name="openai")
    request = ModelRequest(model=MODEL, messages=messages)
    info = bundled_model_catalog().resolve(provider_name="openai", model=MODEL)

    async def main() -> None:
        size = await call_size(provider, "openai", request)
        assert size.max_input_tokens == info.context_window
        size = await call_size(provider, "openai", request, (50_000, 1))
        assert 50_000 < size.max_input_tokens < 52_000
        # A conversation the request only names can hold anything, whatever was counted.
        named = request.model_copy(update={"options": {"openai": {"conversation": "example"}}})
        size = await call_size(provider, "openai", named, (50_000, 1))
        assert size.max_input_tokens == info.context_window

    asyncio.run(main())


@pytest.mark.parametrize("name", ["openai", "example"])
def test_a_call_without_a_price_stays_refused(name) -> None:
    async def main() -> None:
        app = build(Cloud(values={CEILING: 100}), name=name, model="example-model", cap=100)
        events = await run(app)
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        # The check refuses it, with the same reason as before, and nothing is held.
        [check] = of(events, EventType.BUDGET_CHECKED)
        assert "no matching model pricing" in check["message"]
        assert not of(events, EventType.MODEL_STARTED)

    asyncio.run(main())


def test_a_call_whose_end_is_unknown_counts_at_all_it_held() -> None:
    async def main() -> None:
        def lost() -> list[ModelStreamEvent]:
            raise ModelProviderError("connection lost", provider="openai")

        cloud = Cloud(values={CEILING: 0.0009})
        ledger = InMemoryBudgetLedger()
        await run(build(cloud, lambda request: lost(), cap=1_000, budget_ledger=ledger))
        [record] = ledger._records.values()
        assert record.status == "active" or record.actual_amount == record.reserved_amount
        assert refused(await run(build(cloud, cap=1_000, budget_ledger=ledger), "next"))

    asyncio.run(main())


def test_a_ceiling_applies_to_running_work_when_set_lowered_and_cleared() -> None:
    async def main() -> None:
        cloud = Cloud()
        app = build(cloud, cap=1_000)
        assert app.managed_settings_controller is not None

        async def change(amount: float | None) -> list[Any]:
            cloud.values = {} if amount is None else {CEILING: amount}
            cloud.revision += 1
            await app.managed_settings_controller.poll_once()
            return await run(app, f"s-{cloud.revision}")

        assert of(await change(5), EventType.BUDGET_RESERVED)
        # More is left than was spent, and less than the next call may cost.
        message = refused(await change(0.001))
        assert "0.001" in message
        without = await change(None)
        assert not of(without, EventType.BUDGET_CHECKED)
        assert not of(without, EventType.BUDGET_RESERVED)
        assert without[-1].type is EventType.SESSION_COMPLETED
        assert app.budget_policy is None

    asyncio.run(main())


@pytest.mark.parametrize("amount", [0.001, None])
def test_an_external_run_is_checked_at_the_ceiling_set_now(amount) -> None:
    """What the run reports passes only one of the ceilings, set while it runs or before."""

    async def main() -> None:
        cloud = Cloud(values={CEILING: 100 if amount else 0.001})
        app = build(cloud, task_store=InMemoryTaskStore())

        class Adapter:
            name, provider_name, model = "adapter", "openai", MODEL

            async def stream(self, context):
                cloud.values = {CEILING: amount} if amount else {}
                cloud.revision += 1
                await app.managed_settings_controller.poll_once()
                usage = {"input_tokens": 10_000, "output_tokens": 10_000, "total_tokens": 20_000}
                yield ExternalAgentEvent(id="1", kind="usage", payload=usage)
                yield ExternalAgentEvent(id="2", kind="result", payload={"text": "done"})

        request = RunRequest(
            agent_name="external",
            messages=[Message.text("user", "Hi")],
            execution_deadline=ExecutionDeadline.after(60),
        )
        work = run_external_agent(app, request, Adapter(), prompt="Hi")
        if amount is None:
            await work
        else:
            with pytest.raises(ExternalAgentBudgetExceeded):
                await work

    asyncio.run(main())


@pytest.mark.parametrize("ceiling", [None, 100])
def test_the_ceiling_is_no_part_of_the_budget_policy(ceiling) -> None:
    code = BudgetPolicy(limits=(BudgetLimit.usd(10, scope="app"),))
    cloud = Cloud(values={} if ceiling is None else {CEILING: ceiling})
    assert build(cloud, budget_policy=code).budget_policy == code


def test_a_nested_call_that_does_not_fit_is_refused_and_the_step_stays_settled() -> None:
    async def main() -> None:
        # The step's worst case fits with an output cap; with the nested one it doesn't.
        app = summarizing(Cloud(values={CEILING: 0.0011}), cap=1_000)
        events = await run(app)
        assert of(events, EventType.BUDGET_RESERVATION_FAILED)
        records = app.budget_ledger._records.values()  # type: ignore[attr-defined]
        assert not [record for record in records if record.status == "active"]

    asyncio.run(main())


def test_an_applications_own_charge_is_held() -> None:
    async def main() -> None:
        app = build(Cloud(values={CEILING: 1}), cap=1_000)
        await run(app)
        charges = BudgetCharges(app)
        options = {"provider_name": "openai", "model": MODEL}
        allowance = BudgetReservation(max_input_tokens=0, max_output_tokens=1_500_000)
        charge = await charges.reserve("s", "one", allowance=allowance, **options)
        assert len(charge.reservation_ids) == 1
        with pytest.raises(BudgetChargeRefused):
            await charges.reserve("s", "two", allowance=allowance, **options)

    asyncio.run(main())


@pytest.fixture(params=["sqlite", "postgres"])
def stores(request, tmp_path) -> Callable[[], dict[str, Any]]:
    """Open one shared database again, as each process does."""

    if request.param == "sqlite":
        path = tmp_path / "state.sqlite"
        return lambda: {
            "session_store": SQLiteSessionStore(path),
            "budget_ledger": SQLiteBudgetLedger(path),
        }
    dsn = request.getfixturevalue("postgres_test_dsn")
    return lambda: {
        "session_store": PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE),
        "budget_ledger": PostgresBudgetLedger(dsn, schema_mode=SchemaMode.CREATE),
    }


def test_calls_beside_each_other_never_pass_the_ceiling(stores) -> None:
    """Four processes, and room for the worst case of two calls."""

    async def main() -> None:
        both_wait, release = asyncio.Event(), asyncio.Event()
        waiting = 0

        class Slow(ScriptedModelProvider):
            async def stream(self, request):
                nonlocal waiting
                waiting += 1
                if waiting == 2:
                    both_wait.set()
                await release.wait()
                for event in answer():
                    yield event

        # One call holds a little over 0.05.
        apps = [
            build(
                Cloud(values={CEILING: 0.13}),
                cap=100_000,
                provider=Slow(response_factory=lambda request: answer(), name="openai"),
                **stores(),
            )
            for _ in range(4)
        ]
        try:
            runs = [asyncio.create_task(run(app, f"s-{n}")) for n, app in enumerate(apps)]
            await both_wait.wait()
            stopped, _ = await asyncio.wait(runs, return_when=asyncio.FIRST_COMPLETED)
            while len(stopped) < 2:
                stopped, _ = await asyncio.wait(runs, timeout=0.05)
            assert waiting == 2
            release.set()
            ended = [events[-1].type for events in await asyncio.gather(*runs)]
            assert sorted(ended) == sorted(
                [EventType.SESSION_COMPLETED] * 2 + [EventType.SESSION_INTERRUPTED] * 2
            )
        finally:
            for app in apps:
                await app.aclose()
                await app.budget_ledger.close()  # type: ignore[attr-defined]
                await app.session_store.close()  # type: ignore[attr-defined]

    asyncio.run(asyncio.wait_for(main(), 120))


def test_a_ledger_that_forgets_only_checks_and_warns(tmp_path, caplog) -> None:
    async def main() -> None:
        store = SQLiteSessionStore(tmp_path / "state.sqlite")
        cloud = Cloud(values={CEILING: 5})
        try:
            for n in range(2):
                # A new process: its ledger is empty, and the session is still there.
                app = build(
                    cloud,
                    session_store=store,
                    provider=ScriptedModelProvider([answer(), answer()], name="openai"),
                )
                events = (
                    await run(app)
                    if n == 0
                    else [
                        event
                        async for event in app.resume(
                            ResumeRequest(session_id="s", messages=[Message.text("user", "Again")])
                        )
                    ]
                )
                assert events[-1].type is EventType.SESSION_COMPLETED
                assert of(events, EventType.BUDGET_CHECKED)
                assert not of(events, EventType.BUDGET_RESERVED)
        finally:
            await store.close()
        assert caplog.text.count("spending ceiling is only checked") == 2

    asyncio.run(main())

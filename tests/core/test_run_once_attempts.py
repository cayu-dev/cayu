"""``run_once(..., attempts=N)``: several tries at one named piece of work."""

from __future__ import annotations

import asyncio
from decimal import Decimal

import pytest
from tests.core.test_run_once import _app, _BlockingProvider, _request, _spec, _text_turn

from cayu import (
    AgentSpec,
    CayuApp,
    Message,
    ResumeRequest,
    RunRequest,
    SessionStatus,
    run_to_completion,
)
from cayu.budgets import (
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    InMemoryBudgetLedger,
    ModelPrice,
    PriceBook,
)
from cayu.deadlines import ExecutionDeadline
from cayu.evals import ScriptedModelProvider, scripted_structured_output
from cayu.events import EventType
from cayu.providers import ModelStreamEvent
from cayu.sessions import (
    EventQuery,
    InMemorySessionStore,
    RunOnceMismatch,
    RunOnceSessionNotFinished,
    idempotent_runs,
    run_once,
    run_once_attempt_id,
)
from cayu.storage import SQLiteSessionStore
from cayu.tools import AlwaysRequireApprovalToolPolicy, UserInputTool

BASE = "scan-7-F1-verify-1"
SECOND, THIRD = f"{BASE}~attempt-2", f"{BASE}~attempt-3"
BAD = scripted_structured_output({"wrong": 1})
GOOD = scripted_structured_output({"verdict": "real"})


def _ask(app, attempts: int, **overrides):
    # One step, so an answer that doesn't fit the schema fails the run.
    return run_once(app, _request(max_steps=1, **overrides), attempts=attempts)


async def _statuses(app) -> list[SessionStatus | None]:
    sessions = [await app.session_store.load(name) for name in (BASE, SECOND, THIRD)]
    return [None if session is None else session.status for session in sessions]


def test_the_first_completed_attempt_is_returned_and_read_back() -> None:
    provider = ScriptedModelProvider([BAD, GOOD])
    app = _app(provider)

    async def scenario():
        first = await _ask(app, 3)
        # Neither a repeat nor a higher count runs anything after a success.
        return first, await _ask(app, 3), await _ask(app, 5), await _statuses(app)

    first, again, more, statuses = asyncio.run(scenario())
    assert first.ok and first.session_id == SECOND
    assert first.structured_output.output == {"verdict": "real"}
    assert again.events == more.events == first.events
    assert len(provider.requests) == 2
    assert statuses == [SessionStatus.FAILED, SessionStatus.COMPLETED, None]


def test_the_last_failed_attempt_is_returned_when_none_completed() -> None:
    provider = ScriptedModelProvider([BAD, BAD, GOOD])
    app = _app(provider)

    async def scenario():
        first = await _ask(app, 2)
        again = await _ask(app, 2)
        assert len(provider.requests) == 2  # The attempts are used up over all calls.
        return first, again, await _ask(app, 3)

    first, again, more = asyncio.run(scenario())
    assert first.status is again.status is SessionStatus.FAILED
    assert first.session_id == again.session_id == SECOND
    assert first.error == again.error is not None
    assert more.ok and more.session_id == THIRD


def test_a_session_run_with_the_default_is_the_first_attempt() -> None:
    provider = ScriptedModelProvider([BAD, GOOD])
    app = _app(provider)

    async def scenario():
        await run_once(app, _request(max_steps=1))
        default = await run_once(app, _request(max_steps=1))
        assert default.status is SessionStatus.FAILED and len(provider.requests) == 1
        return await _ask(app, 2)

    assert asyncio.run(scenario()).session_id == SECOND


def test_an_attempt_still_running_is_not_doubled() -> None:
    provider = _BlockingProvider()
    app = _app(provider)
    request = _request(structured_output=None)

    async def scenario():
        running = asyncio.create_task(run_once(app, request, attempts=3))
        await provider.started.wait()
        with pytest.raises(RunOnceSessionNotFinished) as refused:
            await run_once(app, request, attempts=3)
        assert refused.value.session_id == BASE
        provider.release.set()
        return await running, await _statuses(app)

    finished, statuses = asyncio.run(scenario())
    assert finished.ok and provider.calls == 1
    assert statuses == [SessionStatus.COMPLETED, None, None]


@pytest.mark.parametrize("store_kind", ["memory", "sqlite"])
@pytest.mark.parametrize("attempt", [1, 2])
def test_two_callers_at_once_start_one_attempt(store_kind, attempt, tmp_path, monkeypatch) -> None:
    store = SQLiteSessionStore(tmp_path / "sessions.sqlite") if store_kind == "sqlite" else None
    provider = _BlockingProvider()
    app = _app(provider, store=store)
    request = _request(structured_output=None)
    contested = run_once_attempt_id(BASE, attempt)

    async def scenario():
        if attempt == 2:
            failed = asyncio.create_task(run_once(app, request))
            await provider.started.wait()
            failed.cancel()
            await asyncio.gather(failed, return_exceptions=True)
            provider.calls = 0
        arrived, both = 0, asyncio.Event()

        async def run_together(app, named):
            # Both callers saw that the attempt doesn't exist before either creates it.
            nonlocal arrived
            assert named.session_id == contested
            arrived += 1
            if arrived == 2:
                both.set()
            await both.wait()
            return await run_to_completion(app, named)

        monkeypatch.setattr(idempotent_runs, "run_to_completion", run_together)
        callers = [asyncio.create_task(run_once(app, request, attempts=3)) for _ in range(2)]
        done, running = await asyncio.wait(callers, return_when=asyncio.FIRST_COMPLETED)
        provider.release.set()
        [refused] = [caller.exception() for caller in done]
        [winner] = running
        return refused, await winner, await _statuses(app)

    refused, finished, statuses = asyncio.run(asyncio.wait_for(scenario(), 60))
    assert isinstance(refused, RunOnceSessionNotFinished) and refused.session_id == contested
    assert finished.ok and finished.session_id == contested
    assert provider.calls == 1
    assert statuses[attempt:] == [None] * (3 - attempt)


def test_an_attempt_whose_caller_was_cancelled_is_used() -> None:
    provider = _BlockingProvider()
    app = _app(provider)
    request = _request(structured_output=None)

    async def scenario():
        caller = asyncio.create_task(run_once(app, request, attempts=3))
        await provider.started.wait()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        assert await _statuses(app) == [SessionStatus.INTERRUPTED, None, None]
        provider.release.set()
        return await run_once(app, request, attempts=3)

    outcome = asyncio.run(scenario())
    assert outcome.ok and outcome.session_id == SECOND


@pytest.mark.parametrize("status", [SessionStatus.PENDING, SessionStatus.RUNNING])
def test_a_session_without_proof_that_its_worker_is_gone_is_left_alone(status) -> None:
    store = InMemorySessionStore()
    provider = _BlockingProvider()
    request = _request(structured_output=None)

    async def scenario():
        running = asyncio.create_task(run_once(_app(provider, store=store), request))
        await provider.started.wait()
        # Stand in for a run that no worker is recorded as owning.
        del store._execution_owners[BASE]
        store._sessions[BASE] = store._sessions[BASE].model_copy(update={"status": status})
        other = _app(provider, store=store)
        epoch = (await store.load(BASE)).run_epoch
        with pytest.raises(RunOnceSessionNotFinished) as refused:
            await run_once(other, request, attempts=3)
        statuses = await _statuses(other)
        assert (await store.load(BASE)).run_epoch == epoch
        running.cancel()
        await asyncio.gather(running, return_exceptions=True)
        return refused.value, statuses

    refused, statuses = asyncio.run(scenario())
    assert refused.status is status and provider.calls == 1
    assert statuses == [status, None, None]


@pytest.mark.parametrize("wait", ["tool_approval", "user_input"])
def test_a_paused_attempt_is_returned_not_retried(wait) -> None:
    turn = [
        ModelStreamEvent.tool_call(id="ask-1", name="ask_user", arguments={"question": "Which?"}),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]
    provider = ScriptedModelProvider([turn, turn])
    app = _app(provider)
    policy = AlwaysRequireApprovalToolPolicy() if wait == "tool_approval" else None
    app.register_agent(
        AgentSpec(name="asker", model="scripted-model"),
        tools=[UserInputTool()],
        tool_policy=policy,
    )
    request = _request(agent_name="asker", structured_output=None)

    async def scenario():
        first = await run_once(app, request, attempts=3)
        return first, await run_once(app, request, attempts=3), await _statuses(app)

    first, again, statuses = asyncio.run(scenario())
    for outcome in (first, again):
        assert outcome.status is SessionStatus.INTERRUPTED and outcome.session_id == BASE
        assert outcome.interruption is not None and outcome.interruption.kind == wait
    assert statuses == [SessionStatus.INTERRUPTED, None, None]
    assert len(provider.requests) == 1


def test_a_mismatch_is_an_error_and_uses_no_attempt() -> None:
    provider = ScriptedModelProvider([BAD, GOOD])
    app = _app(provider)

    async def scenario():
        await _ask(app, 1)
        for other in ({"agent_name": "fixer"}, {"structured_output": _spec({"type": "object"})}):
            with pytest.raises(RunOnceMismatch) as refused:
                await _ask(app, 3, **other)
            assert refused.value.session_id == BASE
        assert await _statuses(app) == [SessionStatus.FAILED, None, None]
        return await _ask(app, 2)

    assert asyncio.run(scenario()).session_id == SECOND


def test_a_setup_failure_uses_no_attempt() -> None:
    app = _app(ScriptedModelProvider([]))

    async def scenario():
        outcome = await _ask(app, 3, agent_name="missing")
        return outcome, await _statuses(app)

    outcome, statuses = asyncio.run(scenario())
    assert outcome.status is SessionStatus.FAILED and outcome.error_detail is not None
    assert statuses == [None, None, None]


def test_no_attempt_starts_after_the_deadline() -> None:
    provider = ScriptedModelProvider([BAD, GOOD])
    app = _app(provider)

    async def scenario():
        await _ask(app, 1)
        late = await _ask(app, 3, execution_deadline=ExecutionDeadline.after(0))
        return late, await _statuses(app)

    late, statuses = asyncio.run(scenario())
    assert late.status is SessionStatus.FAILED and late.session_id == BASE
    assert statuses == [SessionStatus.FAILED, None, None]


def test_a_resumed_attempt_answers_for_the_work() -> None:
    provider = ScriptedModelProvider([_text_turn("one"), _text_turn("two")])
    app = _app(provider)
    request = _request(structured_output=None)

    async def scenario():
        await run_once(app, request, attempts=2)
        again = ResumeRequest(session_id=BASE, messages=[Message.text("user", "Again.")])
        await run_to_completion(app, again)
        return await run_once(app, request, attempts=2)

    assert asyncio.run(scenario()).final_text == "two"


def test_attempt_ids_and_refused_arguments() -> None:
    assert [run_once_attempt_id(BASE, n) for n in (1, 2, 3)] == [BASE, SECOND, THIRD]
    provider = ScriptedModelProvider([])
    app = _app(provider)
    for attempts in (0, -1, True, 2.0, None):
        with pytest.raises(ValueError, match="at least 1"):
            asyncio.run(_ask(app, attempts))
    with pytest.raises(ValueError, match="task_id"):
        asyncio.run(_ask(app, 2, task_id="task-1"))
    long_id = "x" * 2048
    with pytest.raises(ValueError, match="2048"):
        asyncio.run(_ask(app, 2, session_id=long_id))
    assert RunRequest(agent_name="a", session_id=long_id, messages=[]).session_id == long_id
    assert asyncio.run(_statuses(app)) == [None, None, None]


def _price_book(*, model: str = "scripted-model") -> PriceBook:
    return PriceBook(
        price_book_version="test",
        prices=(
            ModelPrice.fixed(
                provider_name="scripted",
                model=model,
                match="exact",
                input_per_million=Decimal(1),
                output_per_million=Decimal(1),
            ),
        ),
    )


def _metered(
    turn: tuple[ModelStreamEvent, ...] | list[ModelStreamEvent],
    *,
    input_tokens: int = 100,
    output_tokens: int = 50,
) -> list[ModelStreamEvent]:
    usage = {"input_tokens": input_tokens, "output_tokens": output_tokens}
    return [
        ModelStreamEvent.completed({**event.payload, "usage": usage})
        if event.type == "completed"
        else event
        for event in turn
    ]


def _budgeted_app(
    provider: ScriptedModelProvider,
    budget: BudgetLimit,
    *,
    store: InMemorySessionStore | None = None,
    ledger: InMemoryBudgetLedger | None = None,
) -> CayuApp:
    app = CayuApp(
        session_store=store,
        budget_policy=BudgetPolicy(limits=(budget,)),
        budget_ledger=ledger or InMemoryBudgetLedger(),
    )
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="verifier", model="scripted-model"))
    return app


def test_app_budget_refusal_uses_one_attempt_and_later_call_completes() -> None:
    prices = _price_book()
    step = BudgetReservation(max_input_tokens=1_000_000, max_output_tokens=0)
    store = InMemorySessionStore()
    ledger = InMemoryBudgetLedger()
    provider = ScriptedModelProvider([_metered(GOOD)])
    refusing = BudgetLimit.usd("0.50", scope="app", pricing=prices, reservation=step)
    allowing = BudgetLimit.usd("5", scope="app", pricing=prices, reservation=step)
    app = _budgeted_app(provider, refusing, store=store, ledger=ledger)

    async def scenario():
        first = await run_once(app, _request(), attempts=3)
        after_first = await _statuses(app)
        assert len(provider.requests) == 0

        raised = _budgeted_app(provider, allowing, store=store, ledger=ledger)
        second = await run_once(raised, _request(), attempts=3)
        return first, after_first, second, await _statuses(raised)

    first, after_first, second, after_second = asyncio.run(scenario())
    assert first.status is SessionStatus.INTERRUPTED
    assert first.limit_reached == "estimated_cost"
    assert first.session_id == BASE
    assert after_first == [SessionStatus.INTERRUPTED, None, None]
    assert second.ok and second.session_id == SECOND
    assert second.structured_output is not None
    assert second.structured_output.output == {"verdict": "real"}
    assert len(provider.requests) == 1
    assert after_second == [SessionStatus.INTERRUPTED, SessionStatus.COMPLETED, None]


def test_unpriced_model_refusal_uses_one_attempt_per_call() -> None:
    store = InMemorySessionStore()
    ledger = InMemoryBudgetLedger()
    provider = ScriptedModelProvider([_metered(GOOD)])
    unpriced = BudgetLimit.usd("5", scope="app", pricing=_price_book(model="other-model"))
    priced = BudgetLimit.usd("5", scope="app", pricing=_price_book(model="scripted-model"))
    app = _budgeted_app(provider, unpriced, store=store, ledger=ledger)

    async def scenario():
        first = await run_once(app, _request(), attempts=3)
        after_first = await _statuses(app)
        # A second call while the model is still unpriced uses at most one more attempt.
        second = await run_once(app, _request(), attempts=3)
        after_second = await _statuses(app)
        assert len(provider.requests) == 0

        allowed = _budgeted_app(provider, priced, store=store, ledger=ledger)
        third = await run_once(allowed, _request(), attempts=3)
        return first, after_first, second, after_second, third, await _statuses(allowed)

    first, after_first, second, after_second, third, after_third = asyncio.run(scenario())
    assert first.status is SessionStatus.INTERRUPTED
    assert first.limit_reached == "estimated_cost"
    assert first.session_id == BASE
    assert after_first == [SessionStatus.INTERRUPTED, None, None]
    assert second.status is SessionStatus.INTERRUPTED
    assert second.limit_reached == "estimated_cost"
    assert second.session_id == SECOND
    assert after_second == [SessionStatus.INTERRUPTED, SessionStatus.INTERRUPTED, None]
    assert third.ok and third.session_id == THIRD
    assert len(provider.requests) == 1
    assert after_third == [
        SessionStatus.INTERRUPTED,
        SessionStatus.INTERRUPTED,
        SessionStatus.COMPLETED,
    ]


def test_budget_reached_after_model_call_starts_next_attempt_in_same_call() -> None:
    prices = _price_book()
    provider = ScriptedModelProvider(
        [_metered(BAD, input_tokens=1_000_000, output_tokens=0), _metered(GOOD)]
    )
    budget = BudgetLimit.usd("0.50", scope="session", pricing=prices)
    app = _app(provider)

    async def scenario():
        outcome = await run_once(app, _request(budget_limits=(budget,)), attempts=3)
        first_events = await app.session_store.query_events(EventQuery(session_id=BASE))
        return outcome, first_events, await _statuses(app)

    outcome, first_events, statuses = asyncio.run(scenario())
    assert outcome.ok and outcome.session_id == SECOND
    assert len(provider.requests) == 2
    assert statuses == [SessionStatus.INTERRUPTED, SessionStatus.COMPLETED, None]
    assert any(record.event.type is EventType.MODEL_STARTED for record in first_events)
    assert any(
        record.event.type is EventType.SESSION_INTERRUPTED
        and record.event.payload.get("limit") == "estimated_cost"
        for record in first_events
    )


def test_failure_after_model_call_starts_next_attempt_in_same_call() -> None:
    prices = _price_book()
    provider = ScriptedModelProvider([_metered(BAD), _metered(GOOD)])
    budget = BudgetLimit.usd("5", scope="app", pricing=prices)
    app = _budgeted_app(provider, budget)

    async def scenario():
        outcome = await _ask(app, 3)
        return outcome, await _statuses(app)

    outcome, statuses = asyncio.run(scenario())
    assert outcome.ok and outcome.session_id == SECOND
    assert len(provider.requests) == 2
    assert statuses == [SessionStatus.FAILED, SessionStatus.COMPLETED, None]

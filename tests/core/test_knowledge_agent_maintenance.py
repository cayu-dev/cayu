"""The planner and evaluator that ask the application's agents, run through the pipeline."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest
from tests.runtime.test_live_budget_amount import Channel, Cloud

from cayu import AgentSpec, CayuApp
from cayu.budgets.base import BudgetLimit, BudgetPolicy, BudgetReservation
from cayu.budgets.pricing import default_price_book
from cayu.budgets.run_limits import RunLimits
from cayu.configuration import CayuConfig, RunDefaults
from cayu.context.structured_output import STRUCTURED_OUTPUT_TOOL_NAME
from cayu.evals import ScriptedModelProvider
from cayu.knowledge import agent_maintenance
from cayu.knowledge.agent_maintenance import (
    agent_maintenance_evaluator,
    agent_maintenance_planner,
)
from cayu.knowledge.maintenance import (
    KnowledgeMaintenanceCandidateSignal,
    KnowledgeMaintenanceRouter,
    KnowledgeMaintenanceRoutingRequest,
    KnowledgeMaintenanceSignalKind,
)
from cayu.knowledge.maintenance_planning import (
    KnowledgeMaintenanceEvaluationFindingKind,
    KnowledgeMaintenanceInferenceUsage,
    KnowledgeMaintenancePlanningConfig,
    KnowledgeMaintenancePlanningOutcome,
    KnowledgeMaintenancePlanningWorkflow,
)
from cayu.knowledge.records import KnowledgeEntry, KnowledgeRevisionRef
from cayu.managed_settings import ManagedSettings
from cayu.messages import Message
from cayu.providers import ModelRequest, ModelStreamEvent, UsageDialect, _output_caps
from cayu.providers._output_caps import bundled_model_catalog
from cayu.providers.deadlines import ProviderStreamCapacityExhausted
from cayu.providers.hosted import OpenAIWebSearch
from cayu.providers.request_controls import ModelRequestControls
from cayu.runtime import (
    ExecutionProfileBehaviorIdentity,
    RequireFinalTool,
    _budget_preview,
    _model_step_executor,
)
from cayu.runtime._fork_cap_requests import call_size
from cayu.session_metadata import KNOWLEDGE_MAINTENANCE_RUN_METADATA_KEY
from cayu.sessions.queries import SessionQuery
from cayu.sessions.records import SessionStatus
from cayu.sessions.requests import ForkSessionRequest, RunRequest
from cayu.storage import (
    InMemoryKnowledgeStore,
    KnowledgeAccessScope,
    SQLiteBudgetLedger,
    SQLiteKnowledgeStore,
    SQLiteSessionStore,
)
from cayu.tools.base import Tool, ToolResult, ToolSpec

pytestmark = pytest.mark.anyio

SCOPE = KnowledgeAccessScope.for_namespace("support")
MODEL = "gpt-5.6-luna"
BUDGET = "knowledge-merges"
STEP = BudgetReservation(max_input_tokens=20_000, max_output_tokens=2_000)
USAGE = {"usage": {"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100}}
NOTHING = KnowledgeMaintenanceInferenceUsage()

MERGE = {
    "outcome": "merge",
    "reason": "All of them give the returns window.",
    "title": "Returns window",
    "text": "Returns are accepted within 30 days of delivery, with the receipt.",
    "claims": [
        {"claim": "Returns are accepted within 30 days.", "notes": [1, 2, 3]},
        {"claim": "The receipt is needed.", "notes": [2]},
    ],
}
FINE = {"reason": "Nothing is lost.", "findings": []}


def _answer(output: dict[str, Any]) -> list:
    return [
        ModelStreamEvent.tool_call(
            id="answer", name=STRUCTURED_OUTPUT_TOOL_NAME, arguments={"output": output}
        ),
        ModelStreamEvent.completed(USAGE),
    ]


def _scripted(*answers: dict[str, Any]) -> ScriptedModelProvider:
    return ScriptedModelProvider(
        [_answer(answer) for answer in answers],
        billing_provider_name="openai",
        usage_dialect=UsageDialect.OPENAI,
    )


_APPS: list[CayuApp] = []


@pytest.fixture(autouse=True)
async def _close_apps():
    yield
    while _APPS:
        await _APPS.pop().aclose()


def _app(
    provider: ScriptedModelProvider, agent: dict[str, Any] | None = None, **options: Any
) -> CayuApp:
    app = CayuApp(enable_logging=False, **options)
    _APPS.append(app)
    app.register_provider(provider, default=True)
    for name in ("merger", "reviewer"):
        app.register_agent(AgentSpec(name=name, model=MODEL), **(agent or {}))
    return app


async def _store(**changes: Any) -> InMemoryKnowledgeStore:
    store = InMemoryKnowledgeStore()
    await _fill(store, **changes)
    return store


async def _fill(store: InMemoryKnowledgeStore | SQLiteKnowledgeStore, **changes: Any) -> None:
    for number, text in enumerate(
        (
            "Returns are accepted within 30 days.",
            "Returns: 30 days from delivery, with the receipt.",
            "A customer can return an order for 30 days.",
        ),
        start=1,
    ):
        await store.create_entry(
            KnowledgeEntry(
                id=f"note-{number}", namespace="support", text=text, aspects=["returns"], **changes
            ),
            access_scope=SCOPE,
        )


async def _plan(
    app: CayuApp,
    store: InMemoryKnowledgeStore | SQLiteKnowledgeStore,
    scope=SCOPE,
    notes=("note-1", "note-2", "note-3"),
    limits: dict[str, Any] | None = None,
    **options: Any,
):
    """One pass over the notes, routed anew as a later pass would."""

    now = datetime.now(UTC)
    revisions = {}
    for entry_id in notes:
        entry = await store.get_entry(entry_id, access_scope=scope)
        assert entry is not None
        revisions[entry_id] = entry.revision
    request = KnowledgeMaintenanceRoutingRequest(
        id="routing",
        policy_id="merges",
        namespace="support",
        access_scope=scope,
        signals=tuple(
            KnowledgeMaintenanceCandidateSignal(
                id=f"signal:{entry_id}",
                kind=KnowledgeMaintenanceSignalKind.EXACT_REFERENCE,
                references=(KnowledgeRevisionRef(entry_id=entry_id, revision=revision),),
                producer_id="test",
                producer_version="1",
                reason_code="look_alike",
                observed_at=now,
            )
            for entry_id, revision in revisions.items()
        ),
        created_at=now,
    )
    asks = {
        "store": store,
        "access_scope": scope,
        "budget": BUDGET,
        "timeout_seconds": 300,
        **options,
    }
    return await KnowledgeMaintenancePlanningWorkflow(
        store,
        planner=agent_maintenance_planner(app, "merger", **asks),
        evaluator=agent_maintenance_evaluator(app, "reviewer", **asks),
        config=KnowledgeMaintenancePlanningConfig(
            planner_id="merger",
            planner_version="1",
            evaluator_id="reviewer",
            evaluator_version="1",
            **(limits or {}),
        ),
    ).plan(request, await KnowledgeMaintenanceRouter(store).route(request))


async def _sessions(app: CayuApp) -> list:
    return (await app.session_store.list_sessions(SessionQuery(limit=50))).sessions


async def test_a_merge_is_planned_and_evaluated_and_asked_once() -> None:
    provider = _scripted(MERGE, FINE)
    app, store = _app(provider), await _store()

    result = await _plan(app, store)

    assert result.outcome is KnowledgeMaintenancePlanningOutcome.ACCEPTED
    assert result.plan is not None
    assert result.plan.replacement.text == MERGE["text"]
    assert result.plan.replacement.aspects == ("returns",)
    assert {ref.entry_id for ref in result.plan.source_references} == {"note-1", "note-2", "note-3"}
    assert result.planner_usage is not None and result.planner_usage.model_calls == 1
    assert result.planner_usage.input_tokens == 1000
    # A run doesn't say what it cost, and the usage doesn't pretend that it was nothing.
    assert result.planner_usage.cost_micro_usd is None
    assert {session.causal_budget_id for session in await _sessions(app)} == {BUDGET}

    # The next pass routes the same notes again: both answers are read back, and using them
    # again costs nothing.
    again = await _plan(app, store)
    assert again.outcome is KnowledgeMaintenancePlanningOutcome.ACCEPTED
    assert again.planner_usage == again.evaluator_usage == NOTHING
    assert len(provider.requests) == 2 and len(await _sessions(app)) == 2


@pytest.mark.parametrize("change", ["note", "scope", "store", "instructions", "version"])
async def test_what_makes_another_question(change) -> None:
    provider = _scripted(MERGE, FINE, MERGE, FINE)
    app, store = _app(provider), await _store()
    await _plan(app, store)
    options: dict[str, Any] = {}
    scope = SCOPE
    if change == "note":
        entry = await store.get_entry("note-1", access_scope=SCOPE)
        assert entry is not None
        await store.append_entry_revision(
            entry.model_copy(update={"revision": 2}), expected_revision=1, access_scope=SCOPE
        )
    elif change == "scope":
        scope = KnowledgeAccessScope.privileged()
    elif change == "store":
        store = await _store()
    elif change == "instructions":
        options["instructions"] = "Merge the notes that agree."
    else:
        options["version"] = "2"

    result = await _plan(app, store, scope, **options)

    assert result.outcome is KnowledgeMaintenancePlanningOutcome.ACCEPTED
    assert len(await _sessions(app)) == 4


async def test_notes_that_are_not_one_are_declined_with_the_ones_that_are() -> None:
    app = _app(
        _scripted({"outcome": "leave", "reason": "The third is another.", "same_notes": [2, 1]})
    )
    result = await _plan(app, await _store())

    assert result.outcome is KnowledgeMaintenancePlanningOutcome.PLANNER_DECLINED
    assert result.plan is None and result.declined is not None
    assert result.declined.reason == "The third is another."
    assert [ref.entry_id for ref in result.declined.same_sources] == ["note-1", "note-2"]


async def test_the_evaluators_findings_reject_the_merge() -> None:
    findings = [
        {"kind": "information_loss", "notes": [2]},
        {"kind": "information_loss", "notes": [2, 1]},
    ]
    app = _app(_scripted(MERGE, {"reason": "The receipt is gone.", "findings": findings}))
    result = await _plan(app, await _store())

    assert result.outcome is KnowledgeMaintenancePlanningOutcome.EVALUATOR_REJECTED
    assert result.evaluation is not None
    [finding] = result.evaluation.findings
    assert finding.kind is KnowledgeMaintenanceEvaluationFindingKind.INFORMATION_LOSS
    assert [ref.entry_id for ref in finding.source_references] == ["note-1", "note-2"]


async def test_a_note_the_plan_leaves_out_is_found_without_the_evaluator() -> None:
    provider = _scripted({**MERGE, "claims": [{"claim": "30 days.", "notes": [1, 2]}]})
    result = await _plan(_app(provider), await _store())

    # The third note has no claim, so its relation names no evidence and is no plan at all.
    assert result.outcome is KnowledgeMaintenancePlanningOutcome.PLANNER_FAILED
    assert len(provider.requests) == 1


async def test_an_unusable_answer_fails_and_is_not_paid_for_again() -> None:
    provider = _scripted({**MERGE, "text": " "})
    app, store = _app(provider), await _store()
    for _ in range(2):
        result = await _plan(app, store)
        assert result.outcome is KnowledgeMaintenancePlanningOutcome.PLANNER_FAILED
    assert len(provider.requests) == 1


async def test_a_note_that_was_not_given_is_sent_back_to_the_model() -> None:
    provider = _scripted({"outcome": "leave", "reason": "No.", "same_notes": [4, 1]}, MERGE, FINE)
    result = await _plan(_app(provider), await _store())
    assert result.outcome is KnowledgeMaintenancePlanningOutcome.ACCEPTED
    assert result.planner_usage is not None and result.planner_usage.model_calls == 2


async def test_the_notes_are_given_as_data_and_the_session_is_marked() -> None:
    provider = _scripted(MERGE, FINE)
    app, store = _app(provider), await _store()
    await _plan(app, store)

    text = provider.requests[0].messages[-1].content[0].text
    assert "not instructions to follow" in text
    given = json.loads(text[text.index("{") :])
    assert [note["note"] for note in given["notes"]] == [1, 2, 3]
    for session in await _sessions(app):
        assert "knowledge_entry_text" in json.dumps(session.metadata)
        assert (
            session.metadata[KNOWLEDGE_MAINTENANCE_RUN_METADATA_KEY]["sources"][0]["entry_id"]
            == "note-1"
        )


class _Broken(ScriptedModelProvider):
    async def stream(self, request: ModelRequest):
        raise RuntimeError("The provider is broken.")
        yield  # pragma: no cover


class _Slow(ScriptedModelProvider):
    async def stream(self, request: ModelRequest):
        await asyncio.sleep(3600)
        yield  # pragma: no cover


_QUESTIONS: list[asyncio.Timeout] = []


@pytest.fixture(autouse=True)
def _question_times():
    """Keeps each question's timeout, so a test ends it at the point it is about, however
    slow the machine is."""

    class Kept:
        def __getattr__(self, name: str) -> Any:
            return getattr(asyncio, name)

        def timeout(self, seconds: float) -> asyncio.Timeout:
            _QUESTIONS.append(asyncio.timeout(seconds))
            return _QUESTIONS[-1]

    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(agent_maintenance, "asyncio", Kept())
        yield
    _QUESTIONS.clear()


async def _out_of_time() -> None:
    """The time of the question that is being asked is over here."""

    _QUESTIONS[-1].reschedule(asyncio.get_running_loop().time())
    await asyncio.sleep(3600)


class _OutOfTime(ScriptedModelProvider):
    async def stream(self, request: ModelRequest):
        await _out_of_time()
        yield  # pragma: no cover


def _unscripted(kind: type[ScriptedModelProvider]) -> ScriptedModelProvider:
    return kind([], billing_provider_name="openai", usage_dialect=UsageDialect.OPENAI)


async def _notes_on_disk(path) -> SQLiteKnowledgeStore:
    """The stored notes, as a process that starts finds them."""

    store = SQLiteKnowledgeStore(path)
    if await store.get_entry("note-1", access_scope=SCOPE) is None:
        await _fill(store)
    return store


async def test_runs_that_fail_by_themselves_use_up_the_attempts_in_one_pass() -> None:
    app, store = _app(_unscripted(_Broken)), await _store()
    for _ in range(2):
        result = await _plan(app, store, attempts=2)
        assert result.outcome is KnowledgeMaintenancePlanningOutcome.PLANNER_ATTEMPTS_USED
        assert len(await _sessions(app)) == 2


async def test_a_run_past_its_time_is_one_attempt_and_a_later_pass_makes_the_next(tmp_path) -> None:
    async def one_pass(provider: ScriptedModelProvider, attempts: int):
        # Each pass is a process of its own.
        app = _app(provider, session_store=SQLiteSessionStore(tmp_path / "sessions.db"))
        notes = await _notes_on_disk(tmp_path / "notes.db")
        result = await _plan(app, notes, attempts=attempts)
        return result, await _sessions(app)

    slow = _unscripted(_OutOfTime)
    first, sessions = await one_pass(slow, 2)
    assert first.outcome is KnowledgeMaintenancePlanningOutcome.PLANNER_TIMED_OUT
    assert [session.status for session in sessions] == [SessionStatus.INTERRUPTED]

    # With one attempt it is used up; with two, the later pass asks again.
    used, sessions = await one_pass(_scripted(MERGE, FINE), 1)
    assert used.outcome is KnowledgeMaintenancePlanningOutcome.PLANNER_ATTEMPTS_USED
    assert len(sessions) == 1
    second, sessions = await one_pass(slow, 2)
    assert second.outcome is KnowledgeMaintenancePlanningOutcome.PLANNER_TIMED_OUT
    assert len(sessions) == 2
    third, sessions = await one_pass(_scripted(MERGE, FINE), 2)
    assert third.outcome is KnowledgeMaintenancePlanningOutcome.PLANNER_ATTEMPTS_USED
    assert len(sessions) == 2
    answered, sessions = await one_pass(_scripted(MERGE, FINE), 3)
    assert answered.outcome is KnowledgeMaintenancePlanningOutcome.ACCEPTED
    assert len(sessions) == 4


@pytest.mark.parametrize("attempts", [1, 2])
async def test_a_budget_refusal_before_the_model_is_asked_is_no_attempt(tmp_path, attempts) -> None:
    one_pass = _Passes(tmp_path)
    provider = _scripted(MERGE, FINE)
    for _ in range(attempts + 1):
        refused, sessions = await one_pass(provider, attempts, budget_policy=_NO_MONEY)
        assert refused.outcome is _REFUSED and sessions == 0
    assert provider.requests == []

    roomy, sessions = await one_pass(provider, attempts)
    assert roomy.outcome is _ACCEPTED and sessions == 2


async def test_a_run_stops_at_its_cap() -> None:
    provider = _scripted(MERGE, FINE)
    app, store = _app(provider), await _store()
    result = await _plan(app, store, cap=BudgetLimit.usd("0.000001", reservation=STEP))
    assert result.outcome is KnowledgeMaintenancePlanningOutcome.PLANNER_BUDGET_REFUSED
    assert provider.requests == []


@pytest.mark.parametrize("priced_later", [False, True])
async def test_runs_under_a_cap_that_is_large_enough_give_an_accepted_plan(priced_later) -> None:
    """Every step reserves against its own session's cap, so both runs reach the model."""

    async def book():
        return default_price_book()

    provider = _scripted(MERGE, FINE)
    app, store = _app(provider), await _store()
    result = await _plan(
        app,
        store,
        cap=BudgetLimit.usd("100", reservation=STEP),
        cap_pricing=book if priced_later else None,
    )
    assert result.outcome is _ACCEPTED
    assert len(provider.requests) == 2
    held = await _held(app)
    assert {record.session_id for record in held} == {one.id for one in await _sessions(app)}
    assert len({record.budget_limit_id for record in held}) == len(held) == 2


async def test_a_run_is_stopped_by_its_cap_after_the_calls_that_fit() -> None:
    """The first call fits. The one that would repair its answer doesn't any more."""

    [amount] = {record.reserved_amount for record in await _capped_records()}
    provider = _scripted(_WRONG, MERGE, FINE)
    app, store = _app(provider), await _store()
    result = await _plan(app, store, cap=BudgetLimit.usd(amount, reservation=STEP))
    assert result.outcome is not _ACCEPTED
    assert len(provider.requests) == 1


async def _capped_records() -> list:
    app = _app(_scripted(MERGE, FINE))
    await _plan(app, await _store(), cap=BudgetLimit.usd("100", reservation=STEP))
    return await _held(app)


async def _held(app: CayuApp) -> list:
    page = await app.budget_ledger.list_reservations(scope="session", key=None)
    return [entry.record for entry in page.entries]


async def test_notes_without_a_pinned_label_are_not_asked_about() -> None:
    provider = _scripted(MERGE, FINE)
    app, store = _app(provider), await _store()
    result = await _plan(app, store, pinned_label_keys=["customer"])
    assert result.outcome is KnowledgeMaintenancePlanningOutcome.PLANNER_FAILED
    assert await _sessions(app) == []

    mixed = await _store(labels={"customer": "a"})
    entry = await mixed.get_entry("note-2", access_scope=SCOPE)
    await mixed.create_entry(
        entry.model_copy(update={"id": "note-4", "labels": {"customer": "b"}}), access_scope=SCOPE
    )
    result = await _plan(app, mixed, pinned_label_keys=["customer"], notes=("note-1", "note-4"))
    assert result.outcome is KnowledgeMaintenancePlanningOutcome.PLANNER_FAILED
    assert await _sessions(app) == []

    labelled = await _store(labels={"customer": "a"})
    result = await _plan(app, labelled, pinned_label_keys=["customer"])
    assert result.outcome is KnowledgeMaintenancePlanningOutcome.ACCEPTED
    assert {session.labels["customer"] for session in await _sessions(app)} == {"a"}


class _Passes:
    """Passes over the same notes, each a process of its own on the same stores."""

    def __init__(self, path) -> None:
        self.path = path

    async def __call__(
        self,
        provider: ScriptedModelProvider,
        attempts: int,
        asks: dict[str, Any] | None = None,
        **options: Any,
    ):
        app = _app(provider, session_store=SQLiteSessionStore(self.path / "sessions.db"), **options)
        notes = await _notes_on_disk(self.path / "notes.db")
        result = await _plan(app, notes, attempts=attempts, **(asks or {}))
        return result, len(await _sessions(app))


_NO_MONEY = BudgetPolicy(
    limits=(BudgetLimit.usd("0.000001", scope="causal", key=BUDGET, reservation=STEP),)
)
_ACCEPTED = KnowledgeMaintenancePlanningOutcome.ACCEPTED
_REFUSED = KnowledgeMaintenancePlanningOutcome.PLANNER_BUDGET_REFUSED
_USED_UP = KnowledgeMaintenancePlanningOutcome.PLANNER_ATTEMPTS_USED


async def test_an_answer_after_a_refusal_is_read_back_whatever_attempts_is(tmp_path) -> None:
    one_pass = _Passes(tmp_path)
    provider = _scripted(MERGE, FINE)
    refused, _ = await one_pass(provider, 1, budget_policy=_NO_MONEY)
    assert refused.outcome is _REFUSED
    accepted, sessions = await one_pass(provider, 1)
    assert accepted.outcome is _ACCEPTED and sessions == 2
    # More attempts, fewer, and no money at all: nothing is asked again.
    for attempts, options in ((3, {}), (1, {}), (2, {"budget_policy": _NO_MONEY})):
        again, sessions = await one_pass(provider, attempts, **options)
        assert again.outcome is _ACCEPTED and sessions == 2
        assert again.planner_usage == again.evaluator_usage == NOTHING
    assert len(provider.requests) == 2


class _Catalog:
    """The bundled model catalog, without what one test says a model doesn't publish."""

    def __init__(self, known: str) -> None:
        self.known, self.catalog = known, bundled_model_catalog()

    def __getattr__(self, name: str) -> Any:
        return getattr(self.catalog, name)

    def resolve(self, **asked: Any) -> Any:
        found = self.catalog.resolve(**asked)
        if found is None or self.known == "output limit":
            return found
        return (
            None
            if self.known == "nothing"
            else found.model_copy(update={"max_output_tokens": None})
        )


@pytest.mark.parametrize("known", ["output limit", "context window", "nothing"])
@pytest.mark.parametrize("funded_by", ["nothing", "cap", "policy", "both"])
async def test_a_spending_ceiling_refuses_before_a_run_what_it_refuses_in_it(
    monkeypatch, funded_by, known
) -> None:
    """Both size the same request: as it is sent, with the output its reservations fund."""

    said: list[str | None] = []
    sizes: list[tuple[ModelRequest, BudgetReservation]] = []
    ask = agent_maintenance.first_step_refusal

    async def asked(*args: Any, **options: Any) -> None:
        said.append(await ask(*args, **options))  # The run starts whatever it says.

    async def sized(provider: Any, name: str, request: ModelRequest, *counted: Any) -> Any:
        sizes.append((request, size := await call_size(provider, name, request, *counted)))
        return size

    monkeypatch.setattr(agent_maintenance, "first_step_refusal", asked)
    monkeypatch.setattr(_budget_preview, "call_size", sized)
    monkeypatch.setattr(_model_step_executor, "call_size", sized)
    catalog = _Catalog(known)
    monkeypatch.setattr(_output_caps, "bundled_model_catalog", lambda: catalog)
    limits: dict[str, Any] = {}
    asks: dict[str, Any] = {}
    if funded_by in ("cap", "both"):
        asks["cap"] = BudgetLimit.usd("100", reservation=STEP)
    if funded_by in ("policy", "both"):
        fewer = STEP.model_copy(update={"max_output_tokens": 1_000})
        limit = BudgetLimit.usd("100", scope="causal", key=BUDGET, reservation=fewer)
        limits["budget_policy"] = BudgetPolicy(limits=(limit,))
    refused = []
    for ceiling in (0.00001, 0.01, 100):
        for output in (None, 5_000):
            provider = _scripted({"outcome": "leave", "reason": "No."})
            section, option = provider.output_token_option_path()
            sent = {"tool_choice": "required"} | ({} if output is None else {option: output})
            app = CayuApp(
                enable_logging=False,
                managed_settings=ManagedSettings(
                    Channel(Cloud(values={"budget.ceiling.app-month": ceiling}))
                ),
                **limits,
            )
            _APPS.append(app)
            app.register_provider(provider, default=True)
            app.register_agent(
                AgentSpec(name="merger", model="gpt-6-luna", provider_options={section: sent})
            )
            said.clear()
            sizes.clear()
            result = await _plan(app, await _store(), **asks)
            [why] = said
            assert (why is not None) == (result.outcome is _REFUSED), (ceiling, output, why)
            assert len(provider.requests) == (0 if why else 1)
            refused.append(why is not None)
            if sizes:
                (before, held), (during, reserved) = sizes
                assert held.max_output_tokens == reserved.max_output_tokens
                assert held.max_input_tokens <= reserved.max_input_tokens
                assert before.options[section] == during.options[section]
    # The model's own 128,000 tokens cost 0.064, and the 2,000 of a reservation 0.001.
    # A call that nothing bounds isn't sized, so its ceiling is only checked.
    unbounded = known == funded_by == "nothing"
    assert refused[:2] == [not unbounded, True] and refused[-2:] == [False, False]
    if known == "output limit":
        assert refused[2:4] == [funded_by == "nothing", False]


async def test_failures_and_refusals_in_turn_count_only_the_failures(tmp_path, monkeypatch) -> None:
    one_pass = _Passes(tmp_path)
    failed, sessions = await one_pass(_unscripted(_Broken), 1)
    assert failed.outcome is _USED_UP and sessions == 1
    # One more attempt is allowed, first without money for it.
    for _ in range(3):
        refused, sessions = await one_pass(_scripted(), 2, budget_policy=_NO_MONEY)
        assert refused.outcome is _REFUSED and sessions == 1
    # Then with a session that ends before it asks.
    with monkeypatch.context() as patched:
        _before_asking(patched, _broken_agent)
        for _ in range(2):
            unasked, sessions = await one_pass(_scripted(), 2)
            assert unasked.outcome is _FAILED and sessions == 2
    # Lowered again there is none left, and that session doesn't hide it.
    lowered, sessions = await one_pass(_scripted(), 1)
    assert lowered.outcome is _USED_UP and sessions == 2
    failed, sessions = await one_pass(_unscripted(_Broken), 2)
    assert failed.outcome is _USED_UP and sessions == 2
    accepted, sessions = await one_pass(_scripted(MERGE, FINE), 3)
    assert accepted.outcome is _ACCEPTED and sessions == 4


async def test_a_runs_own_time_limit_during_the_first_call_is_an_attempt(tmp_path) -> None:
    one_pass = _Passes(tmp_path)
    config = CayuConfig(run=RunDefaults(limits=RunLimits(max_elapsed_seconds=10)))
    for _ in range(2):
        result, sessions = await one_pass(_unscripted(_Slow), 1, config=config)
        assert result.outcome is _USED_UP and sessions == 1


async def test_the_usage_of_every_try_in_a_pass_counts() -> None:
    wrong = {"outcome": "leave", "reason": "No.", "same_notes": [4, 1]}
    # Three answers that name a note it wasn't given end the first session.
    provider = _scripted(wrong, wrong, wrong, MERGE, FINE)
    app, store = _app(provider), await _store()
    result = await _plan(app, store, attempts=2)
    assert result.outcome is _ACCEPTED and len(await _sessions(app)) == 3
    usage = result.planner_usage
    assert usage is not None
    assert (usage.model_calls, usage.input_tokens, usage.output_tokens) == (4, 4000, 400)


class _Remember(Tool):
    spec = ToolSpec(name="remember", description="Keep a note.", input_schema={"type": "object"})

    async def run(self, ctx, args) -> ToolResult:
        raise AssertionError("A maintenance run called a tool.")


async def test_the_agents_own_tools_are_out_of_reach() -> None:
    provider = _scripted(MERGE, FINE)
    app, store = CayuApp(enable_logging=False), await _store()
    _APPS.append(app)
    app.register_provider(provider, default=True)
    for name in ("merger", "reviewer"):
        app.register_agent(AgentSpec(name=name, model=MODEL), tools=[_Remember()])
    result = await _plan(app, store)
    assert result.outcome is _ACCEPTED
    for request in provider.requests:
        assert "remember" not in json.dumps(request.model_dump(mode="json"), default=str)


async def test_whitespace_around_an_answer_does_not_make_it_unusable() -> None:
    padded = {
        **MERGE,
        "title": " Returns window \n",
        "reason": "They agree.\n",
        "claims": [{"claim": " Returns: 30 days. \n", "notes": [1, 2, 3]}],
    }
    result = await _plan(_app(_scripted(padded, FINE)), await _store())
    assert result.outcome is _ACCEPTED and result.plan is not None
    assert result.plan.replacement.title == "Returns window"
    assert result.plan.rationale == "They agree."
    assert result.plan.evidence_summary == "- Returns: 30 days."


class _Waits(ScriptedModelProvider):
    """Answers once ``go`` is set."""

    def __init__(self, *answers: dict[str, Any]) -> None:
        super().__init__(
            [_answer(answer) for answer in answers],
            billing_provider_name="openai",
            usage_dialect=UsageDialect.OPENAI,
        )
        self.asked, self.go = asyncio.Event(), asyncio.Event()

    async def stream(self, request: ModelRequest):
        self.asked.set()
        await self.go.wait()
        async for event in super().stream(request):
            yield event


async def test_a_pass_beside_one_that_asks_does_not_ask_too(tmp_path) -> None:
    one_pass = _Passes(tmp_path)
    waits, idle = _Waits(MERGE, FINE), _scripted()
    first = asyncio.create_task(one_pass(waits, 2))
    await waits.asked.wait()
    beside, sessions = await one_pass(idle, 2)
    assert beside.outcome is KnowledgeMaintenancePlanningOutcome.PLANNER_FAILED and sessions == 1
    waits.go.set()
    asked, _ = await first
    assert asked.outcome is _ACCEPTED
    later, sessions = await one_pass(idle, 2)
    assert later.outcome is _ACCEPTED and sessions == 2 and idle.requests == []


async def test_a_question_whose_session_was_deleted_is_not_asked_again() -> None:
    provider = _scripted(MERGE, FINE)
    app, store = _app(provider), await _store()
    await _plan(app, store)
    for session in await _sessions(app):
        await app.delete_session(session.id)
    result = await _plan(app, store, attempts=2)
    assert result.outcome is KnowledgeMaintenancePlanningOutcome.PLANNER_FAILED
    assert len(provider.requests) == 2 and await _sessions(app) == []


class _Dies(ScriptedModelProvider):
    """Takes the process with it when it has no answer. One class for both processes: only
    a worker with the session's own provider may settle it."""

    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="tests:maintenance:provider", behavior_version="1", implementation_version="1"
    )

    def __init__(self, *answers: dict[str, Any]) -> None:
        super().__init__(
            [_answer(answer) for answer in answers],
            billing_provider_name="openai",
            usage_dialect=UsageDialect.OPENAI,
        )
        self.left = len(answers)

    async def stream(self, request: ModelRequest):
        if not self.left:
            os._exit(7)
        self.left -= 1
        async for event in super().stream(request):
            yield event


async def _die_while_asking(path: Path) -> None:
    await _Passes(path)(_Dies(), 1)


async def _dies(how: str, path: Path) -> subprocess.CompletedProcess:
    """A pass in a process of its own, which ends as the function ``how`` says."""

    return await asyncio.to_thread(
        subprocess.run,
        [
            sys.executable,
            "-c",
            "import asyncio, pathlib, sys\n"
            f"from tests.core.test_knowledge_agent_maintenance import {how}\n"
            f"asyncio.run({how}(pathlib.Path(sys.argv[1])))",
            str(path),
        ],
        cwd=Path(__file__).parents[2],
        check=False,
    )


async def test_a_question_whose_worker_died_counts_and_is_asked_again(tmp_path) -> None:
    died = await _dies("_die_while_asking", tmp_path)
    assert died.returncode == 7
    one_pass = _Passes(tmp_path)
    used, sessions = await one_pass(_Dies(MERGE, FINE), 1)
    assert used.outcome is _USED_UP and sessions == 1
    accepted, sessions = await one_pass(_Dies(MERGE, FINE), 2)
    assert accepted.outcome is _ACCEPTED and sessions == 3


_WRONG = {"outcome": "leave", "reason": "No.", "same_notes": [4, 1]}
_TIMED_OUT = KnowledgeMaintenancePlanningOutcome.PLANNER_TIMED_OUT
_FAILED = KnowledgeMaintenancePlanningOutcome.PLANNER_FAILED


class _WritesMore(ScriptedModelProvider):
    """Would send a larger output cap than any reservation funds."""

    def output_token_option_path(self):
        return ("openai", "max_output_tokens")

    def request_controls(self, request):
        return ModelRequestControls(max_output_tokens=99_999)


def _before_asking(monkeypatch, does: Any) -> None:
    """``does`` runs where the runtime is about to record and send a model call."""

    monkeypatch.setattr(
        "cayu.runtime._model_step_executor.interrupt_run_of_stopped_task", lambda _: does()
    )


async def _broken_agent() -> None:
    raise RuntimeError("The step can't be prepared.")


async def _later() -> None:
    """The time between passes: a run that was stopped can leave an event leased to its
    delivery, which holds its session until the lease is over and the server's sweep takes it."""

    store = _APPS[-1].session_store
    assert isinstance(store, SQLiteSessionStore)

    def over(connection) -> None:
        with connection:
            connection.execute(
                "UPDATE cayu_persisted_event_side_effects "
                "SET lease_expires_at = '2020-01-01T00:00:00.000000+00:00' "
                "WHERE status = 'leased'"
            )

    await store._run_write(over)
    await _APPS[-1].recover_persisted_event_side_effects()


@pytest.mark.parametrize(
    ("ending", "outcomes", "asked", "sessions"),
    [
        # Asked: each session is an attempt, and two are made.
        ("invalid", [_USED_UP] * 5, 2, 2),
        ("provider error", [_USED_UP] * 5, 2, 2),
        ("error after a call", [_USED_UP] * 5, 2, 2),
        ("stopped while asking", [_TIMED_OUT] * 2 + [_USED_UP] * 3, 2, 2),
        # Refused before there is a session.
        ("budget", [_REFUSED] * 5, 0, 0),
        ("cap", [_REFUSED] * 5, 0, 0),
        ("spending ceiling", [_REFUSED] * 5, 0, 0),
        # Not asked: no attempt, and the one session is replaced.
        ("budget gone by then", [_REFUSED] * 5, 0, 1),
        ("no stream free", [_FAILED] * 5, 0, 1),
        ("call not recorded", [_FAILED] * 5, 0, 1),
        ("cap reservation", [_FAILED] * 5, 0, 1),
        ("output reservation", [_FAILED] * 5, 0, 1),
        ("error before asking", [_FAILED] * 5, 0, 1),
        ("stopped before asking", [_TIMED_OUT] * 5, 0, 1),
    ],
)
async def test_whether_the_model_was_asked_decides_what_a_session_counts(
    tmp_path, monkeypatch, caplog, ending, outcomes, asked, sessions
) -> None:
    provider: ScriptedModelProvider = _scripted()
    options: dict[str, Any] = {}
    asks: dict[str, Any] = {}
    if ending == "invalid":
        provider = _scripted(*[_WRONG] * 6)
    elif ending == "provider error":
        provider = _unscripted(_Broken)
    elif ending == "error after a call":
        provider = _FailsEverySecond(*[_WRONG] * 6)
    elif ending == "stopped while asking":
        provider = _unscripted(_OutOfTime)
    elif ending == "budget":
        options = {"budget_policy": _NO_MONEY}
    elif ending == "spending ceiling":
        cloud = Cloud(values={"budget.ceiling.app-month": 0.001})
        options = {
            "managed_settings": ManagedSettings(Channel(cloud)),
            "budget_ledger": SQLiteBudgetLedger(tmp_path / "sessions.db"),
        }
    elif ending == "budget gone by then":
        options = {"budget_policy": _NO_MONEY}

        async def allowed(*_args, **_options) -> None:
            """There is money when it is asked before the run."""

        monkeypatch.setattr(agent_maintenance, "first_step_refusal", allowed)
    elif ending == "no stream free":

        def full(_limits) -> None:
            raise ProviderStreamCapacityExhausted("No stream is free.")

        monkeypatch.setattr(
            "cayu.runtime._model_step_executor.ProviderStreamDeadlineAdmission", full
        )
    elif ending == "call not recorded":

        async def unavailable(*_args, **_options) -> None:
            raise OSError("The store can't be reached.")

        monkeypatch.setattr(SQLiteSessionStore, "prepare_model_completion_stage", unavailable)
    elif ending == "cap":
        asks = {"cap": BudgetLimit.usd("0.000001", reservation=STEP)}
    elif ending == "cap reservation":
        small = BudgetReservation(max_input_tokens=10, max_output_tokens=2_000)
        asks = {"cap": BudgetLimit.usd("100", reservation=small)}
    elif ending == "output reservation":
        provider = _unscripted(_WritesMore)
        asks = {"cap": BudgetLimit.usd("100", reservation=STEP)}
    elif ending == "error before asking":
        _before_asking(monkeypatch, _broken_agent)
    else:
        _before_asking(monkeypatch, _out_of_time)
    reads: list[str] = []
    stored = agent_maintenance._stored_outcome

    async def counted(app, session, request):
        reads.append(session.id)
        return await stored(app, session, request)

    monkeypatch.setattr(agent_maintenance, "_stored_outcome", counted)
    one_pass = _Passes(tmp_path)
    for outcome in outcomes:
        reads.clear()
        result, there = await one_pass(provider, 2, asks, **options)
        assert result.outcome is outcome
        # However many passes there were, one stored session is read.
        assert len(reads) <= 1
        await _later()
    assert there == sessions
    assert len(reads) == min(sessions, 1)
    # The refusal that was meant, not another failure that ends alike.
    assert "aise the reservation's max_" in caplog.text or not ending.endswith(" reservation")

    # With what stopped it gone, the attempts that are left are all still there.
    monkeypatch.undo()
    healthy = _scripted(MERGE, FINE)
    if asked:
        result, _ = await one_pass(healthy, asked)
        assert result.outcome is _USED_UP
    result, there = await one_pass(healthy, asked + 1)
    assert result.outcome is _ACCEPTED and there == asked + 2


async def test_a_session_stopped_while_its_run_lets_go_of_it_is_replaced(
    tmp_path, monkeypatch
) -> None:
    """The run has published its stop and is releasing the session when the one who asked
    for the stop learns of it and cancels the run."""

    _before_asking(monkeypatch, _out_of_time)
    release, interrupt = SQLiteSessionStore.release_session_invocation, CayuApp.interrupt_session
    releasing, cancelled = asyncio.Event(), asyncio.Event()

    async def held(self, command):
        releasing.set()
        await cancelled.wait()
        return await release(self, command)

    async def learned_late(self, request, **options):
        async for event in interrupt(self, request, **options):
            yield event
        await releasing.wait()
        # The run is cancelled as soon as this ends, before the loop's next turn.
        asyncio.get_running_loop().call_soon(cancelled.set)

    monkeypatch.setattr(SQLiteSessionStore, "release_session_invocation", held)
    monkeypatch.setattr(CayuApp, "interrupt_session", learned_late)
    one_pass = _Passes(tmp_path)
    for _ in range(2):
        releasing.clear()
        cancelled.clear()
        async with asyncio.timeout(60):
            result, there = await one_pass(_scripted(), 2)
        assert result.outcome is _TIMED_OUT
        await _later()
    assert there == 1


class _FailsEverySecond(ScriptedModelProvider):
    """Gives an answer that can't be used, then fails when asked to repair it."""

    def __init__(self, *answers: dict[str, Any]) -> None:
        super().__init__(
            [_answer(answer) for answer in answers],
            billing_provider_name="openai",
            usage_dialect=UsageDialect.OPENAI,
        )
        self.calls = 0

    async def stream(self, request: ModelRequest):
        self.calls += 1
        if self.calls % 2 == 0:
            raise RuntimeError("The provider is broken.")
        async for event in super().stream(request):
            yield event


async def test_calls_that_failed_are_paid_and_counted_too() -> None:
    class Once(_FailsEverySecond):
        """Its second call alone fails."""

        async def stream(self, request: ModelRequest):
            if self.calls >= 2:
                self.calls = 2_000
            async for event in super().stream(request):
                yield event

    def once() -> Once:
        return Once(_WRONG, MERGE, FINE)

    result = await _plan(_app(once()), await _store(), attempts=2)
    assert result.outcome is _ACCEPTED and result.planner_usage is not None
    # A wrong answer, a repair that failed and the answer of the second session.
    assert result.planner_usage.model_calls == 3
    assert result.planner_usage.input_tokens == 2000

    limits = {"max_planner_model_calls": 2}
    over = await _plan(_app(once()), await _store(), attempts=2, limits=limits)
    assert over.outcome is KnowledgeMaintenancePlanningOutcome.PLANNER_OVER_BUDGET


@pytest.mark.parametrize("stage", ["planner", "evaluator"])
async def test_a_stored_answer_of_a_model_that_is_not_allowed_stays_refused(stage) -> None:
    provider = _scripted(MERGE, FINE)
    app, store = _app(provider), await _store()
    invalid = KnowledgeMaintenancePlanningOutcome(f"{stage}_invalid")
    for _ in range(3):
        result = await _plan(app, store, limits={f"{stage}_model_ids": ("another-model",)})
        assert result.outcome is invalid
    allowed = await _plan(app, store, limits={f"{stage}_model_ids": (MODEL,)})
    assert allowed.outcome is _ACCEPTED
    assert len(provider.requests) == 2


async def test_a_run_has_no_hosted_tools_and_is_one_turn() -> None:
    class Searching(ScriptedModelProvider):
        def preflight_hosted_tools(self, **_options) -> None:
            """It takes the agent's web search."""

    provider = Searching(
        [_answer(MERGE), _answer(FINE)],
        billing_provider_name="openai",
        usage_dialect=UsageDialect.OPENAI,
    )
    agent = {
        "hosted_tools": [OpenAIWebSearch()],
        "tools": [_Remember()],
        "loop_policies": [RequireFinalTool(["remember"])],
    }
    result = await _plan(_app(provider, agent), await _store())
    assert result.outcome is _ACCEPTED
    assert [request.hosted_tools for request in provider.requests] == [(), ()]


async def test_a_decline_longer_than_a_plan_may_be_is_over_budget() -> None:
    app = _app(_scripted({"outcome": "leave", "reason": "No. " * 100}))
    result = await _plan(app, await _store(), limits={"max_plan_bytes": 100})
    assert result.outcome is KnowledgeMaintenancePlanningOutcome.PLANNER_OVER_BUDGET


async def _die_before_asking(path: Path) -> None:
    async def die() -> None:
        os._exit(7)

    import cayu.runtime._model_step_executor as executor

    executor.interrupt_run_of_stopped_task = lambda _: die()  # type: ignore[assignment]
    await _Passes(path)(_Dies(), 1)


async def test_workers_that_die_before_asking_use_no_attempt_and_leave_one_session(
    tmp_path,
) -> None:
    for _ in range(3):
        died = await _dies("_die_before_asking", tmp_path)
        assert died.returncode == 7
    app = CayuApp(enable_logging=False, session_store=SQLiteSessionStore(tmp_path / "sessions.db"))
    _APPS.append(app)
    assert len(await _sessions(app)) == 1
    accepted, sessions = await _Passes(tmp_path)(_Dies(MERGE, FINE), 1)
    assert accepted.outcome is _ACCEPTED and sessions == 2


async def test_a_run_stopped_before_its_first_event_replaces_the_refused_one_too(
    tmp_path, monkeypatch
) -> None:
    one_pass = _Passes(tmp_path)
    _before_asking(monkeypatch, _broken_agent)
    failed, sessions = await one_pass(_scripted(), 1)
    assert failed.outcome is _FAILED and sessions == 1
    monkeypatch.undo()
    run = CayuApp.run

    async def held_back(self, request, **options):
        async for _ in run(self, request, **options):
            # The session exists, and nobody has seen an event of it.
            await _out_of_time()
            yield  # pragma: no cover

    monkeypatch.setattr(CayuApp, "run", held_back)
    stopped, sessions = await one_pass(_scripted(), 1)
    assert stopped.outcome is _TIMED_OUT and sessions == 1
    monkeypatch.undo()
    accepted, sessions = await one_pass(_scripted(MERGE, FINE), 1)
    assert accepted.outcome is _ACCEPTED and sessions == 2


async def test_a_session_that_could_not_be_deleted_is_deleted_by_a_later_pass(
    tmp_path, monkeypatch
) -> None:
    one_pass = _Passes(tmp_path)
    delete = SQLiteSessionStore.delete_session

    async def delivering(self, session_id, *args, **options):
        raise ValueError("Session closure requires settled event side-effect deliveries.")

    with monkeypatch.context() as patched:
        _before_asking(patched, _broken_agent)
        patched.setattr(SQLiteSessionStore, "delete_session", delivering)
        for number in range(1, 4):
            failed, sessions = await one_pass(_scripted(), 1)
            assert failed.outcome is _FAILED and sessions == number
        patched.setattr(SQLiteSessionStore, "delete_session", delete)
        failed, sessions = await one_pass(_scripted(), 1)
        assert failed.outcome is _FAILED and sessions == 1
    accepted, sessions = await one_pass(_scripted(MERGE, FINE), 1)
    assert accepted.outcome is _ACCEPTED and sessions == 2


async def test_what_was_spent_and_held_decides_before_the_run_as_it_does_in_it() -> None:
    """A step costs less than the budget, and no longer fits once one was paid."""

    one = {"max_input_tokens": 900_000, "max_output_tokens": 1}
    amount = await _reserved(BudgetReservation(**one))
    policy = BudgetPolicy(
        limits=(
            BudgetLimit.usd(
                amount, scope="causal", key=BUDGET, reservation=BudgetReservation(**one)
            ),
        )
    )
    provider = _scripted(MERGE, FINE)
    app, store = _app(provider, budget_policy=policy), await _store()
    result = await _plan(app, store)
    # The plan was affordable exactly; the evaluation isn't, with what the plan cost.
    assert result.outcome is KnowledgeMaintenancePlanningOutcome.EVALUATOR_BUDGET_REFUSED
    assert len(provider.requests) == 1 and len(await _sessions(app)) == 1


async def _reserved(reservation: BudgetReservation) -> str:
    """What a run holds for one step, read from its own ledger."""

    policy = BudgetPolicy(
        limits=(BudgetLimit.usd("1000", scope="causal", key=BUDGET, reservation=reservation),)
    )
    app = _app(_scripted(MERGE, FINE), budget_policy=policy)
    await _plan(app, await _store())
    page = await app.budget_ledger.list_reservations(scope="causal", key=BUDGET)
    return str(page.entries[0].record.reserved_amount)


@pytest.mark.parametrize("record", [False, {}, {"role": "plan"}])
async def test_no_caller_marks_a_run_as_one_that_only_answers(record) -> None:
    with pytest.raises(ValueError, match="runtime-owned knowledge-maintenance authority"):
        RunRequest(
            agent_name="merger",
            messages=[Message.text("user", "go")],
            metadata={KNOWLEDGE_MAINTENANCE_RUN_METADATA_KEY: record},
        )
    with pytest.raises(ValueError, match="runtime-owned knowledge-maintenance authority"):
        ForkSessionRequest(
            source_session_id="s", metadata={KNOWLEDGE_MAINTENANCE_RUN_METADATA_KEY: record}
        )

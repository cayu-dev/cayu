"""An agent recheck at use: who pays, the hard cap, waiting, sharing and no nesting."""

from __future__ import annotations

import asyncio
import contextlib
import re
import time
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from tests.core.test_knowledge_agent_checks import (
    AGENT,
    BUDGET,
    MODEL,
    NAMESPACE,
    SCOPE,
    STEP,
    USAGE,
    USAGE_COST,
    ReadFile,
    SlowProvider,
    _answer,
    _check,
    _entry,
    _read_file_call,
    _recheck_sessions,
    _scripted,
    step_reservation,
)

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.budgets import BudgetLimit, default_price_book
from cayu.budgets.base import InMemoryBudgetLedger, session_budget_inspection
from cayu.context.base import ContextPolicy, ContextRequest
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider, model_facing_text
from cayu.events import EventType
from cayu.knowledge._flag_settlement import revise_knowledge_entry
from cayu.knowledge.at_use import KNOWLEDGE_UNCHECKED_LINE, knowledge_use_notes
from cayu.knowledge.checks import (
    MAX_KNOWLEDGE_CHECK_AT_USE_WAIT_SECONDS,
    UNTIL_CHANGED,
    KnowledgeCheck,
    KnowledgeCheckBinding,
    KnowledgeChecks,
    KnowledgeCheckVerdict,
    KnowledgeReader,
    current_knowledge_reader,
    knowledge_reader_scope,
    scoped_knowledge_reader,
)
from cayu.knowledge.flags import list_knowledge_flags
from cayu.knowledge.records import KnowledgeRevisionRef
from cayu.messages import Message
from cayu.notices import InMemoryNoticeStore
from cayu.providers import ModelRequest, ModelStreamEvent, UsageDialect
from cayu.sessions.outcomes import run_to_completion
from cayu.sessions.records import SessionStatus
from cayu.sessions.requests import RunRequest
from cayu.storage import InMemoryKnowledgeStore
from cayu.storage import migrations as schema
from cayu.storage.budget_ledger import SQLiteBudgetLedger
from cayu.storage.budget_postgres import PostgresBudgetLedger
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec
from cayu.tools.knowledge import SearchKnowledgeTool

pytestmark = pytest.mark.anyio

REF = KnowledgeRevisionRef(entry_id="parse-note", revision=1)
READER_BUDGET = "reader-budget"
# The longest a result here waits for the agent check at use.
WAIT = 30.0
_APPS: list[CayuApp] = []


@pytest.fixture(autouse=True)
async def _close_own_apps():
    yield
    while _APPS:
        await _APPS.pop().aclose()


class GatedProvider(ScriptedModelProvider):
    """A model that answers only once the test lets it."""

    def __init__(self, *batches: list) -> None:
        super().__init__(
            list(batches), billing_provider_name="openai", usage_dialect=UsageDialect.OPENAI
        )
        self.started = asyncio.Event()
        self.go = asyncio.Event()

    async def stream(self, request: ModelRequest):
        self.started.set()
        await self.go.wait()
        async for event in super().stream(request):
            yield event


def _app(provider: ScriptedModelProvider, *, tool: Tool | None = None, **options: Any) -> CayuApp:
    app = CayuApp(enable_logging=False, **options)
    _APPS.append(app)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name=AGENT, model=MODEL), tools=[] if tool is None else [tool])
    return app


def _reader(*limits: BudgetLimit, session_id: str = "reader", rechecking: bool = False):
    return KnowledgeReader(
        session_id=session_id,
        causal_budget_id=READER_BUDGET,
        budget_limits=limits,
        rechecking=rechecking,
    )


async def _use(
    checks: KnowledgeChecks,
    knowledge,
    reader: KnowledgeReader | None = None,
    ref: KnowledgeRevisionRef = REF,
):
    """What a session is told about the entry it is about to be shown."""

    with knowledge_reader_scope(reader):
        return await knowledge_use_notes(
            [ref],
            flags=None,
            knowledge=scoped_knowledge_reader(knowledge, SCOPE),
            session_id=None if reader is None else reader.session_id,
            checks=KnowledgeCheckBinding(checks),
        )


async def _knowledge() -> InMemoryKnowledgeStore:
    knowledge = InMemoryKnowledgeStore()
    await knowledge.create_entry(_entry(), access_scope=SCOPE)
    return knowledge


async def _settled(checks: KnowledgeChecks) -> None:
    for _ in range(200):
        if checks.health().running == 0:
            return
        await asyncio.sleep(0.05)
    raise AssertionError("A check still holds its slot.")


async def _no_reservation_left(app: CayuApp, session_id: str) -> None:
    events = await app.session_store.load_events(session_id)
    inspection = session_budget_inspection(events)
    assert inspection.pending_reservation_count == 0


async def test_charged_to_the_named_budget_at_use_when_the_check_says_so() -> None:
    knowledge = await _knowledge()
    provider = _scripted(_answer("still_correct"))
    app = _app(provider)
    check = _check(app, at_use="budget", at_use_wait_seconds=WAIT)
    notes = await _use(KnowledgeChecks([check]), knowledge, _reader())

    assert not notes.unchecked
    assert await knowledge.read_confirmation("parse-note", access_scope=SCOPE) is not None
    [session] = await _recheck_sessions(app)
    assert session.causal_budget_id == BUDGET
    assert session.metadata["knowledge_recheck"]["trigger"] == "at_use"
    assert "reading_session_id" not in session.metadata["knowledge_recheck"]


async def test_charged_to_the_reading_session_as_its_subagents_are() -> None:
    knowledge = await _knowledge()
    app = _app(_scripted(_answer("still_correct")))
    checks = KnowledgeChecks([_check(app, at_use="session", at_use_wait_seconds=WAIT)])
    reader_limit = BudgetLimit.usd(10, scope="causal", key=READER_BUDGET, reservation=STEP)
    notes = await _use(checks, knowledge, _reader(reader_limit))

    assert not notes.unchecked
    [session] = await _recheck_sessions(app)
    assert session.causal_budget_id == READER_BUDGET
    assert session.metadata["knowledge_recheck"]["reading_session_id"] == "reader"
    charged = await app.get_causal_budget_cost(READER_BUDGET, default_price_book())
    spent = await app.get_session_cost(session.id, default_price_book())
    assert charged.total_cost == spent.total_cost > 0
    # The step reserved against the reading session's causal limit and the cap.
    events = await app.session_store.load_events(session.id)
    assert session_budget_inspection(events).reservation_count == 2

    # With no session reading it there is nobody to charge: not checked, no run.
    other = await _knowledge()
    provider = _scripted(_answer("still_correct"))
    alone = _app(provider)
    checks = KnowledgeChecks([_check(alone, at_use="session", at_use_wait_seconds=WAIT)])
    assert (await _use(checks, other)).unchecked
    assert provider.requests == []


async def test_a_reading_session_without_enough_budget_left_cannot_tell() -> None:
    knowledge = await _knowledge()
    provider = _scripted(_answer("still_correct"))
    app = _app(provider)
    checks = KnowledgeChecks([_check(app, at_use="session", at_use_wait_seconds=WAIT)])
    # Less left than one step reserves: refused before the model is called, and the
    # caller is told the entry wasn't checked rather than failing.
    tight = BudgetLimit.usd(
        step_reservation() / 2, scope="causal", key=READER_BUDGET, reservation=STEP
    )
    notes = await _use(checks, knowledge, _reader(tight))

    assert notes.unchecked
    assert provider.requests == []
    [session] = await _recheck_sessions(app)
    assert session.status is SessionStatus.INTERRUPTED
    await _no_reservation_left(app, session.id)


@pytest.fixture(params=["memory", "sqlite", "postgres"])
async def ledger(request, tmp_path):
    if request.param == "memory":
        made: Any = InMemoryBudgetLedger()
    elif request.param == "sqlite":
        made = SQLiteBudgetLedger(tmp_path / "budget.sqlite")
    else:
        made = PostgresBudgetLedger(
            request.getfixturevalue("postgres_test_dsn"), schema_mode=schema.SchemaMode.CREATE
        )
    yield made
    close = getattr(made, "close", None)
    if close is not None:
        await close()


async def test_a_step_that_would_pass_the_cap_is_refused_before_it_is_sent(ledger) -> None:
    knowledge = await _knowledge()
    provider = _scripted(_read_file_call(), _answer("still_correct"))
    app = _app(provider, tool=ReadFile(), budget_ledger=ledger)
    # Less than one step reserves: nothing is sent.
    cap = BudgetLimit.usd(step_reservation() / 2, reservation=STEP)
    check = _check(app, cap=cap, at_use="budget", at_use_wait_seconds=WAIT)
    notes = await _use(KnowledgeChecks([check]), knowledge, _reader())

    assert notes.unchecked
    assert provider.requests == []
    [session] = await _recheck_sessions(app)
    events = await app.session_store.load_events(session.id)
    [failed] = [event for event in events if event.type == EventType.BUDGET_RESERVATION_FAILED]
    assert failed.payload["scope"] == "session"
    await _no_reservation_left(app, session.id)


async def test_the_step_in_flight_never_takes_a_recheck_past_its_cap(ledger) -> None:
    knowledge = await _knowledge()
    provider = _scripted(_read_file_call(), _answer("still_correct"))
    app = _app(provider, tool=ReadFile(), budget_ledger=ledger)
    # One step's reservation fits; a second on top of what the first spent doesn't.
    cap = BudgetLimit.usd(step_reservation() + USAGE_COST / 2, reservation=STEP)
    check = _check(app, cap=cap, at_use="budget", at_use_wait_seconds=WAIT)
    notes = await _use(KnowledgeChecks([check]), knowledge, _reader())

    assert notes.unchecked
    assert len(provider.requests) == 1
    [session] = await _recheck_sessions(app)
    spent = await app.get_session_cost(session.id, default_price_book())
    assert spent.total_cost <= cap.max_estimated_cost
    await _no_reservation_left(app, session.id)


async def test_readers_of_one_revision_share_one_run_paid_by_the_first() -> None:
    knowledge = await _knowledge()
    provider = GatedProvider(_answer("still_correct"))
    app = _app(provider)
    checks = KnowledgeChecks([_check(app, at_use="session", at_use_wait_seconds=WAIT)])
    first = asyncio.create_task(_use(checks, knowledge, _reader(session_id="first")))
    await asyncio.wait_for(provider.started.wait(), timeout=30)
    second = asyncio.create_task(_use(checks, knowledge, _reader(session_id="second")))
    await asyncio.sleep(0.2)
    provider.go.set()
    notes = await asyncio.gather(first, second)

    assert [bool(found.unchecked) for found in notes] == [False, False]
    assert len(provider.requests) == 1
    [session] = await _recheck_sessions(app)
    assert session.metadata["knowledge_recheck"]["reading_session_id"] == "first"


async def test_a_run_stops_only_when_nobody_waits_for_it_and_leaves_no_reservation() -> None:
    knowledge = await _knowledge()
    provider = GatedProvider(_answer("still_correct"))
    app = _app(provider)
    checks = KnowledgeChecks([_check(app, at_use="budget", at_use_wait_seconds=WAIT)])
    first = asyncio.create_task(_use(checks, knowledge, _reader(session_id="first")))
    await asyncio.wait_for(provider.started.wait(), timeout=30)
    second = asyncio.create_task(_use(checks, knowledge, _reader(session_id="second")))
    await asyncio.sleep(0.2)
    # The session that started it goes away: the other still waits, so the run goes on.
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    [session] = await _recheck_sessions(app)
    assert session.status is SessionStatus.RUNNING
    provider.go.set()
    assert not (await second).unchecked

    # The only reader goes away: the run is interrupted and its reservation released.
    knowledge = await _knowledge()
    provider = SlowProvider()
    app = _app(provider)
    checks = KnowledgeChecks([_check(app, at_use="budget", at_use_wait_seconds=WAIT)])
    alone = asyncio.create_task(_use(checks, knowledge, _reader()))
    await asyncio.wait_for(provider.started.wait(), timeout=30)
    alone.cancel()
    with pytest.raises(asyncio.CancelledError):
        await alone
    await _settled(checks)
    [session] = await _recheck_sessions(app)
    assert session.status is SessionStatus.INTERRUPTED
    await _no_reservation_left(app, session.id)


async def test_the_wait_at_use_is_the_checks_own_and_bounded() -> None:
    knowledge = await _knowledge()
    provider = SlowProvider()
    app = _app(provider)
    checks = KnowledgeChecks([_check(app, at_use="budget", at_use_wait_seconds=5)])
    started = time.monotonic()
    notes = await _use(checks, knowledge, _reader())
    elapsed = time.monotonic() - started

    assert provider.started.is_set()
    assert notes.unchecked
    assert 4 <= elapsed < 20  # its own five seconds, not the registry's deadline
    await _settled(checks)
    [session] = await _recheck_sessions(app)
    assert session.status is SessionStatus.INTERRUPTED
    await _no_reservation_left(app, session.id)


async def test_without_a_wait_of_its_own_the_registry_deadline_bounds_it() -> None:
    knowledge = await _knowledge()
    app = _app(SlowProvider())
    checks = KnowledgeChecks([_check(app, at_use="budget")], deadline_seconds=0.5)
    started = time.monotonic()
    assert (await _use(checks, knowledge, _reader())).unchecked
    assert time.monotonic() - started < 10
    await _settled(checks)


async def test_agent_rechecks_at_use_never_take_the_slots_plain_checks_need() -> None:
    knowledge = InMemoryKnowledgeStore()
    for entry_id, kind in (("plain-note", "note"), ("long-note", "long"), ("short-note", "short")):
        entry = _entry(entry_id).model_copy(update={"kind": kind})
        await knowledge.create_entry(entry, access_scope=SCOPE)
    provider = SlowProvider()
    app = _app(provider)
    plain_calls: list[str] = []

    async def plain(subject):
        plain_calls.append(subject.entry.id)
        return KnowledgeCheckVerdict.still_correct()

    checks = KnowledgeChecks(
        [
            _check(app, at_use="budget", at_use_wait_seconds=WAIT, entry_kinds={"long"}),
            _check(
                app,
                id="short-notes",
                reason="short_changed",
                at_use="budget",
                at_use_wait_seconds=1,
                entry_kinds={"short"},
            ),
            KnowledgeCheck(
                id="plain", reasons=frozenset({"plain_changed"}), run=plain, entry_kinds={"note"}
            ),
        ],
        # Two slots: one is the scheduled share, which agent rechecks at use take.
        max_concurrency=2,
    )

    async def use(entry_id: str):
        with knowledge_reader_scope(_reader()):
            return await knowledge_use_notes(
                [KnowledgeRevisionRef(entry_id=entry_id, revision=1)],
                flags=None,
                knowledge=scoped_knowledge_reader(knowledge, SCOPE),
                session_id="reader",
                checks=KnowledgeCheckBinding(checks),
            )

    holding = asyncio.create_task(use("long-note"))
    await asyncio.wait_for(provider.started.wait(), timeout=30)
    assert checks.health().scheduled_running == 1
    # A plain check at use still finds a slot at once.
    started = time.monotonic()
    assert not (await use("plain-note")).unchecked
    assert time.monotonic() - started < 5
    assert plain_calls == ["plain-note"]
    # Another agent recheck finds the share held: it waits only its own second for a
    # slot, isn't started and counts as not checked.
    assert (await use("short-note")).unchecked
    assert len(await _recheck_sessions(app)) == 1
    holding.cancel()
    with pytest.raises(asyncio.CancelledError):
        await holding
    await _settled(checks)


async def test_a_recheck_session_starts_no_recheck_of_its_own() -> None:
    knowledge = await _knowledge()
    provider = _scripted(_answer("still_correct"))
    app = _app(provider)
    checks = KnowledgeChecks([_check(app, at_use="session", at_use_wait_seconds=WAIT)])
    # Knowledge shown inside a recheck session: its tools or its automatic recall.
    notes = await _use(checks, knowledge, _reader(rechecking=True))
    assert notes.unchecked
    assert provider.requests == []
    assert await _recheck_sessions(app) == []


async def test_an_entry_edited_while_its_recheck_runs_is_judged_only_as_it_was() -> None:
    knowledge = await _knowledge()
    notices = InMemoryNoticeStore()
    tool = ReadFile()

    async def edit() -> None:
        current = await knowledge.get_entry("parse-note", access_scope=SCOPE)
        await knowledge.append_entry_revision(
            current.model_copy(
                update={"revision": 2, "text": "parse_order() fills in a guest id."}
            ),
            expected_revision=1,
            access_scope=SCOPE,
        )

    tool.during = edit
    app = _app(_scripted(_read_file_call(), _answer("wrong")), tool=tool)
    checks = KnowledgeChecks([_check(app, at_use="budget", at_use_wait_seconds=WAIT)])
    with knowledge_reader_scope(_reader()):
        await knowledge_use_notes(
            [REF],
            flags=notices,
            knowledge=scoped_knowledge_reader(knowledge, SCOPE),
            session_id="reader",
            checks=KnowledgeCheckBinding(checks, notices=notices),
        )
    # The flag is on the revision the agent was given, never on the one written since.
    [flag] = await list_knowledge_flags(notices)
    assert flag.ref == REF
    assert await knowledge.read_confirmation("parse-note", access_scope=SCOPE) is None


async def test_a_recheck_session_this_process_did_not_start_does_not_run() -> None:
    # As after a restart: the session says it is a recheck, but nothing here waits for it.
    provider = _scripted(_answer("still_correct"))
    app = _app(provider)
    request = RunRequest(
        agent_name=AGENT,
        session_id="knowledge-recheck-orphan",
        messages=[Message.text("user", "Check it.")],
        metadata={"knowledge_recheck": {"check_id": "file-notes"}},
    )
    outcome = await run_to_completion(app, request)
    assert outcome.status is SessionStatus.FAILED, outcome
    assert "wasn't started by this process" in (outcome.error or "")
    assert provider.requests == []


class SeesReader(ContextPolicy):
    """Notes the reader bound while context is built, as automatic recall would see it."""

    def __init__(self) -> None:
        self.seen: list[KnowledgeReader | None] = []

    async def build(self, request: ContextRequest) -> list:
        self.seen.append(current_knowledge_reader())
        return list(request.messages)


async def test_a_session_using_a_knowledge_tool_pays_for_its_recheck() -> None:
    knowledge = InMemoryKnowledgeStore(access_scope=SCOPE)
    await knowledge.create_entry(_entry())
    sees = SeesReader()
    reading = ScriptedModelProvider(
        [
            [
                ModelStreamEvent.tool_call(
                    id="search",
                    name="search_knowledge",
                    arguments={"query": "parse_order customer", "namespace": NAMESPACE},
                ),
                ModelStreamEvent.completed(USAGE),
            ],
            [ModelStreamEvent.text_delta("It still holds."), ModelStreamEvent.completed(USAGE)],
        ],
        name="reading",
        billing_provider_name="openai",
        usage_dialect=UsageDialect.OPENAI,
    )
    rechecking = _scripted(_answer("still_correct"))
    app = CayuApp(enable_logging=False, knowledge_store=knowledge)
    _APPS.append(app)
    app.register_provider(rechecking, default=True)
    app.register_provider(reading)
    app.register_environment(
        Environment(EnvironmentSpec(name="local"), knowledge_store=knowledge), default=True
    )
    app.register_agent(AgentSpec(name=AGENT, model=MODEL), context_policy=sees)
    app.register_agent(
        AgentSpec(name="reader", model=MODEL, provider_name="reading"),
        tools=[SearchKnowledgeTool()],
        context_policy=sees,
    )
    app.knowledge_checks.register(_check(app, at_use="session", at_use_wait_seconds=WAIT))
    outcome = await run_to_completion(
        app,
        RunRequest(
            agent_name="reader",
            session_id="reading-session",
            messages=[Message.text("user", "What does parse_order do?")],
        ),
    )

    assert outcome.status is SessionStatus.COMPLETED
    [session] = await _recheck_sessions(app)
    assert session.causal_budget_id == "reading-session"
    assert session.metadata["knowledge_recheck"]["reading_session_id"] == "reading-session"
    assert await knowledge.read_confirmation("parse-note", access_scope=SCOPE) is not None
    tool_text = "\n".join(
        str(event.payload)
        for event in await app.session_store.load_events("reading-session")
        if event.type == EventType.TOOL_CALL_COMPLETED
    )
    assert "parse_order() in example/orders.py" in tool_text
    assert KNOWLEDGE_UNCHECKED_LINE not in tool_text
    # Context building in each session carries that session as the reader; the recheck's
    # own one is marked as a recheck, so its recall starts no recheck.
    readers = {(seen.session_id, seen.rechecking) for seen in sees.seen if seen is not None}
    assert readers == {("reading-session", False), (session.id, True)}
    assert all(seen is not None for seen in sees.seen)


async def test_at_use_settings_are_checked() -> None:
    app = _app(_scripted(_answer("still_correct")))
    with pytest.raises(ValueError, match="at_use must be"):
        _check(app, at_use="reader")
    with pytest.raises(ValueError, match="needs at_use"):
        _check(app, at_use_wait_seconds=WAIT)
    with pytest.raises(ValueError, match="at most"):
        _check(
            app, at_use="budget", at_use_wait_seconds=MAX_KNOWLEDGE_CHECK_AT_USE_WAIT_SECONDS + 1
        )
    with pytest.raises(TypeError, match="knowledge_recheck_caps"):

        class Bare:
            async def run(self, request): ...

            async def interrupt_session(self, request): ...

            async def close_session(self, session_id, *, reason): ...

        _check(Bare())


async def test_a_shared_run_keeps_its_own_timeout_whoever_joins_it() -> None:
    knowledge = await _knowledge()
    provider = SlowProvider()
    app = _app(provider)
    checks = KnowledgeChecks(
        [_check(app, timeout_seconds=3, at_use="budget", at_use_wait_seconds=WAIT)]
    )
    started = time.monotonic()
    first = asyncio.create_task(_use(checks, knowledge, _reader(session_id="first")))
    await asyncio.wait_for(provider.started.wait(), timeout=30)
    await asyncio.sleep(max(0.0, 2 - (time.monotonic() - started)))
    # Joins late: it gets what is left of the run's three seconds, never more.
    second = await _use(checks, knowledge, _reader(session_id="second"))
    joined_at_most = time.monotonic() - started
    assert second.unchecked and (await first).unchecked
    # The run's own three seconds plus the interrupt's cleanup, far below the wait.
    assert joined_at_most < 15
    await _settled(checks)
    [session] = await _recheck_sessions(app)
    assert session.status is SessionStatus.INTERRUPTED
    await _no_reservation_left(app, session.id)


async def test_long_checks_never_use_up_a_results_turns_for_plain_checks() -> None:
    knowledge = InMemoryKnowledgeStore()
    agent_refs = []
    for index in range(4):
        entry = _entry(f"long-note-{index}").model_copy(update={"kind": "long"})
        await knowledge.create_entry(entry, access_scope=SCOPE)
        agent_refs.append(KnowledgeRevisionRef(entry_id=entry.id, revision=1))
    plain_entry = _entry("plain-note").model_copy(update={"kind": "note"})
    await knowledge.create_entry(plain_entry, access_scope=SCOPE)
    plain_ref = KnowledgeRevisionRef(entry_id="plain-note", revision=1)
    app = _app(SlowProvider())
    called: list[float] = []

    async def plain(subject):
        called.append(time.monotonic())
        return KnowledgeCheckVerdict.still_correct()

    checks = KnowledgeChecks(
        [
            _check(app, at_use="budget", at_use_wait_seconds=4, entry_kinds={"long"}),
            KnowledgeCheck(
                id="plain", reasons=frozenset({"plain_changed"}), run=plain, entry_kinds={"note"}
            ),
        ],
        # Two turns per result, fewer than the agent-checked entries in it.
        max_concurrency=2,
    )
    started = time.monotonic()
    with knowledge_reader_scope(_reader()):
        notes = await knowledge_use_notes(
            [*agent_refs, plain_ref],
            flags=None,
            knowledge=scoped_knowledge_reader(knowledge, SCOPE),
            session_id="reader",
            checks=KnowledgeCheckBinding(checks),
        )
    # The plain check ran within the registry's own deadline and its entry is checked.
    assert called and called[0] - started < checks.deadline_seconds
    assert plain_ref not in notes.unchecked
    assert set(agent_refs) <= notes.unchecked
    await _settled(checks)


class WhichOrganization(Tool):
    """A recheck agent's tool: says which organization its session is pinned to."""

    spec = ToolSpec(
        name="which_organization",
        input_schema={"type": "object", "properties": {}},
        effect=ToolEffect.NONE,
        max_terminal_payload_bytes=1024,
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        return ToolResult(content=f"organization={ctx.session_labels.get('organization')}")


class PerOrganization(ScriptedModelProvider):
    """Holds each run's first step until two runs are in flight, then answers from the
    organization the run's tool reported: still correct for acme, wrong for globex."""

    def __init__(self) -> None:
        super().__init__([], billing_provider_name="openai", usage_dialect=UsageDialect.OPENAI)
        self.first_steps = 0
        self.both = asyncio.Event()

    async def stream(self, request: ModelRequest):
        found = re.search(r"organization=(\w+)", model_facing_text(request))
        if found is None:
            self.first_steps += 1
            if self.first_steps == 2:
                self.both.set()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.both.wait(), timeout=10)
            events = [
                ModelStreamEvent.tool_call(id="which", name="which_organization", arguments={}),
                ModelStreamEvent.completed(USAGE),
            ]
        elif found.group(1) == "acme":
            events = _answer("still_correct")
        else:
            events = _answer("wrong", reason="It changed.", evidence="Read in globex only.")
        for event in events:
            yield event


async def test_tenants_with_the_same_entry_id_never_share_a_recheck() -> None:
    stores = {"acme": InMemoryKnowledgeStore(), "globex": InMemoryKnowledgeStore()}
    notices = {"acme": InMemoryNoticeStore(), "globex": InMemoryNoticeStore()}
    for organization, store in stores.items():
        # The same id, revision and text; only the organization it belongs to differs.
        entry = _entry().model_copy(update={"labels": {"organization": organization}})
        await store.create_entry(entry, access_scope=SCOPE)
    provider = PerOrganization()
    app = _app(provider, tool=WhichOrganization())
    check = _check(
        app, at_use="budget", at_use_wait_seconds=WAIT, pinned_label_keys=["organization"]
    )
    checks = KnowledgeChecks([check])

    async def use(organization: str):
        with knowledge_reader_scope(_reader(session_id=f"{organization}-reader")):
            return await knowledge_use_notes(
                [REF],
                flags=notices[organization],
                knowledge=scoped_knowledge_reader(stores[organization], SCOPE),
                session_id=f"{organization}-reader",
                checks=KnowledgeCheckBinding(checks, notices=notices[organization]),
            )

    acme, globex = await asyncio.gather(use("acme"), use("globex"))

    sessions = await _recheck_sessions(app)
    assert sorted(session.labels["organization"] for session in sessions) == ["acme", "globex"]
    # Each verdict, and its evidence, only in its own result and its own store.
    assert not acme.unchecked and not acme.flags
    assert [flag.text for flag in globex.flags[REF]] == [
        "Contradicted by rechecker: It changed. Read in globex only."
    ]
    assert await list_knowledge_flags(notices["acme"]) == []
    assert len(await list_knowledge_flags(notices["globex"])) == 1
    assert await stores["acme"].read_confirmation("parse-note", access_scope=SCOPE) is not None
    assert await stores["globex"].read_confirmation("parse-note", access_scope=SCOPE) is None


@pytest.mark.parametrize("wrong", ["propose", "correct"])
async def test_a_correction_from_a_shared_run_is_written_once(wrong) -> None:
    from tests.core.test_knowledge_agent_checks import _CORRECTED, _wrong_with

    from cayu.knowledge.corrections import knowledge_correction_id

    knowledge = await _knowledge()
    provider = GatedProvider(_wrong_with(_CORRECTED))
    app = _app(provider)
    check = _check(
        app, at_use="session", at_use_wait_seconds=WAIT, correct_directly=wrong == "correct"
    )
    checks = KnowledgeChecks([check], wrong=wrong)
    first = asyncio.create_task(_use(checks, knowledge, _reader(session_id="first")))
    await asyncio.wait_for(provider.started.wait(), timeout=30)
    second = asyncio.create_task(_use(checks, knowledge, _reader(session_id="second")))
    await asyncio.sleep(0.2)
    provider.go.set()
    notes = await asyncio.gather(first, second)

    # One run, and each reader settles the same correction through its own reader: one
    # proposal (its id is per entry, revision and reason), or one revision.
    assert len(provider.requests) == 1
    current = await knowledge.get_entry("parse-note", access_scope=SCOPE)
    proposal = await knowledge.get_entry(
        knowledge_correction_id(REF, "function_changed"), access_scope=SCOPE
    )
    if wrong == "propose":
        assert current.revision == 1 and proposal.text == _CORRECTED
    else:
        assert (current.revision, current.text) == (2, _CORRECTED) and proposal is None
    for found in notes:
        assert found.wrong[REF].correction == _CORRECTED


async def test_an_agent_check_off_at_use_is_not_left_running_in_the_background() -> None:
    app = _app(_scripted())
    off = _check(app)
    on = _check(app, id="file-notes-at-use", reason="function_changed_now", at_use="budget")
    checks = KnowledgeChecks([off, on], while_rechecking="proceed")
    # Off at use it answers "can't tell" at once: the use takes that answer, so its entry
    # is "Not checked", not "Being rechecked" with nothing running.
    assert not checks._proceeds(off)
    assert checks._proceeds(on)


async def test_a_run_that_couldnt_tell_is_not_paid_for_again_by_the_next_session() -> None:
    knowledge = await _knowledge()
    provider = _scripted(_answer("cannot_tell"), _answer("cannot_tell"))
    app = _app(provider)
    checks = KnowledgeChecks([_check(app, at_use="budget", at_use_wait_seconds=WAIT)])
    assert (await _use(checks, knowledge, _reader(session_id="first"))).unchecked
    assert len(provider.requests) == 1
    # Another session within recheck_floor: shown as not checked, with no second run.
    assert (await _use(checks, knowledge, _reader(session_id="second"))).unchecked
    assert len(provider.requests) == 1
    assert len(await _recheck_sessions(app)) == 1


async def test_a_recheck_refused_before_its_run_began_holds_nothing() -> None:
    knowledge = await _knowledge()
    provider = _scripted(_answer("still_correct"))
    app = _app(provider)
    checks = KnowledgeChecks([_check(app, at_use="session", at_use_wait_seconds=WAIT)])
    # No session is reading it to charge: refused before any run, so nothing is held.
    assert (await _use(checks, knowledge)).unchecked
    assert provider.requests == [] and not checks._inconclusive
    reader_limit = BudgetLimit.usd(10, scope="causal", key=READER_BUDGET, reservation=STEP)
    assert not (await _use(checks, knowledge, _reader(reader_limit))).unchecked
    assert len(provider.requests) == 1


async def test_every_reader_waiting_on_a_shared_run_that_couldnt_tell_is_held() -> None:
    # Two stores with the same entry: one run serves both, and each is held after it.
    one, other = await _knowledge(), await _knowledge()
    provider = GatedProvider(_answer("cannot_tell"))
    app = _app(provider)
    checks = KnowledgeChecks([_check(app, at_use="budget", at_use_wait_seconds=WAIT)])
    first = asyncio.create_task(_use(checks, one, _reader(session_id="first")))
    await asyncio.wait_for(provider.started.wait(), timeout=30)
    second = asyncio.create_task(_use(checks, other, _reader(session_id="second")))
    await asyncio.sleep(0.2)
    provider.go.set()
    notes = await asyncio.gather(first, second)
    assert all(found.unchecked for found in notes)
    assert len(provider.requests) == 1 and len(checks._inconclusive) == 2
    for store in (one, other):
        assert (await _use(checks, store, _reader(session_id="third"))).unchecked
    assert len(provider.requests) == 1


async def test_a_session_refused_for_budget_holds_nothing_for_one_that_can_pay() -> None:
    knowledge = await _knowledge()
    provider = _scripted(_answer("still_correct"))
    app = _app(provider)
    checks = KnowledgeChecks([_check(app, at_use="session", at_use_wait_seconds=WAIT)])
    short = BudgetLimit.usd(
        step_reservation() / 2, scope="causal", key=READER_BUDGET, reservation=STEP
    )
    # Its run is refused at its first step's reservation: the model never answers it.
    assert (await _use(checks, knowledge, _reader(short, session_id="short"))).unchecked
    assert provider.requests == [] and not checks._inconclusive
    funded = BudgetLimit.usd(10, scope="causal", key=READER_BUDGET, reservation=STEP)
    assert not (await _use(checks, knowledge, _reader(funded, session_id="funded"))).unchecked
    assert len(provider.requests) == 1


async def test_a_run_refused_for_provider_stream_capacity_holds_nothing() -> None:
    from cayu.providers.deadlines import ProviderStreamDeadlineAdmission, ProviderStreamDeadlines

    class OneStream(ScriptedModelProvider):
        @property
        def stream_deadlines(self) -> ProviderStreamDeadlines:
            return ProviderStreamDeadlines(max_concurrent_streams=1)

    knowledge = await _knowledge()
    provider = OneStream(
        [_answer("still_correct")],
        billing_provider_name="openai",
        usage_dialect=UsageDialect.OPENAI,
    )
    app = _app(provider)
    checks = KnowledgeChecks([_check(app, at_use="budget", at_use_wait_seconds=WAIT)])
    held = ProviderStreamDeadlineAdmission(ProviderStreamDeadlines(max_concurrent_streams=1))
    try:
        # Every stream is taken: the run is refused before the provider answers anything.
        assert (await _use(checks, knowledge, _reader(session_id="first"))).unchecked
    finally:
        held.close()
    assert provider.requests == [] and not checks._inconclusive
    assert not (await _use(checks, knowledge, _reader(session_id="second"))).unchecked
    assert len(provider.requests) == 1


@pytest.mark.parametrize("confirmed", [True, False], ids=["confirmed", "never confirmed"])
@pytest.mark.parametrize(
    "change", [{"remove_valid_until": True}, {"title": "Order parsing"}], ids=["date", "title"]
)
async def test_the_agent_looks_once_at_the_revision_an_edit_makes(change, confirmed) -> None:
    knowledge = InMemoryKnowledgeStore()
    until = datetime.now(UTC) + timedelta(days=30)
    entry = _entry().model_copy(update={"valid_until": until})
    await knowledge.create_entry(entry, access_scope=SCOPE)
    provider = _scripted(_answer("still_correct"), _answer("still_correct"))
    app = _app(provider)
    checks = KnowledgeChecks([_check(app, at_use="budget", at_use_wait_seconds=WAIT)])
    if confirmed:
        assert not (await _use(checks, knowledge, _reader(session_id="first"))).unchecked
    before = len(provider.requests)
    assert before == (1 if confirmed else 0)

    await revise_knowledge_entry(
        knowledge, entry, expected_revision=1, by="ada", access_scope=SCOPE, **change
    )
    edited = KnowledgeRevisionRef(entry_id=entry.id, revision=2)
    await _use(checks, knowledge, _reader(session_id="second"), edited)
    assert len(provider.requests) - before == 1


async def test_multi_check_until_changed_group_does_not_head_of_line_block_smaller_group() -> None:
    """With ``max_concurrency=4`` (``max_scheduled=2``), a 2-check ``UNTIL_CHANGED`` group
    waiting for 2 scheduled slots must not block a 1-check group with a shorter
    ``at_use_wait_seconds`` from taking the 1 free slot left by an earlier group's fast
    check finishing."""

    knowledge = InMemoryKnowledgeStore()
    group1_entry = _entry("group-1").model_copy(update={"kind": "g1"})
    group2_entry = _entry("group-2").model_copy(update={"kind": "g2"})
    group3_entry = _entry("group-3").model_copy(update={"kind": "g3"})
    for entry in (group1_entry, group2_entry, group3_entry):
        await knowledge.create_entry(entry, access_scope=SCOPE)
    ref1 = KnowledgeRevisionRef(entry_id=group1_entry.id, revision=1)
    ref2 = KnowledgeRevisionRef(entry_id=group2_entry.id, revision=1)
    ref3 = KnowledgeRevisionRef(entry_id=group3_entry.id, revision=1)

    g1_slow_started = asyncio.Event()
    g1_fast_release = asyncio.Event()
    g1_slow_release = asyncio.Event()
    g3_ran = asyncio.Event()

    async def g1_fast(_subject: Any) -> KnowledgeCheckVerdict:
        await g1_fast_release.wait()
        return KnowledgeCheckVerdict.still_correct()

    async def g1_slow(_subject: Any) -> KnowledgeCheckVerdict:
        g1_slow_started.set()
        await g1_slow_release.wait()
        return KnowledgeCheckVerdict.still_correct()

    async def g2_check(_subject: Any) -> KnowledgeCheckVerdict:
        return KnowledgeCheckVerdict.still_correct()

    async def g3_check(_subject: Any) -> KnowledgeCheckVerdict:
        g3_ran.set()
        return KnowledgeCheckVerdict.still_correct()

    checks = KnowledgeChecks(
        [
            KnowledgeCheck(
                id="g1-fast",
                reasons=frozenset({"g1_fast"}),
                run=g1_fast,
                entry_kinds=frozenset({"g1"}),
                fresh_for=UNTIL_CHANGED,
                timeout_seconds=5.0,
                at_use_wait_seconds=5.0,
            ),
            KnowledgeCheck(
                id="g1-slow",
                reasons=frozenset({"g1_slow"}),
                run=g1_slow,
                entry_kinds=frozenset({"g1"}),
                fresh_for=UNTIL_CHANGED,
                timeout_seconds=5.0,
                at_use_wait_seconds=5.0,
            ),
            KnowledgeCheck(
                id="g2-a",
                reasons=frozenset({"g2_a"}),
                run=g2_check,
                entry_kinds=frozenset({"g2"}),
                fresh_for=UNTIL_CHANGED,
                timeout_seconds=5.0,
                at_use_wait_seconds=5.0,
            ),
            KnowledgeCheck(
                id="g2-b",
                reasons=frozenset({"g2_b"}),
                run=g2_check,
                entry_kinds=frozenset({"g2"}),
                fresh_for=UNTIL_CHANGED,
                timeout_seconds=5.0,
                at_use_wait_seconds=5.0,
            ),
            KnowledgeCheck(
                id="g3-only",
                reasons=frozenset({"g3_only"}),
                run=g3_check,
                entry_kinds=frozenset({"g3"}),
                timeout_seconds=5.0,
                at_use_wait_seconds=0.5,
            ),
        ],
        max_concurrency=4,
    )
    assert checks._scheduled_slots.limit == 2

    task = asyncio.create_task(
        knowledge_use_notes(
            [ref1, ref2, ref3],
            flags=None,
            knowledge=scoped_knowledge_reader(knowledge, SCOPE),
            session_id="no-hol-blocking",
            checks=KnowledgeCheckBinding(checks),
        )
    )
    await g1_slow_started.wait()
    # Let group-2 and group-3 both queue on the scheduled slots while group-1 holds both.
    for _ in range(10):
        await asyncio.sleep(0.01)
    # Release group-1's fast check so 1 scheduled slot becomes free while g1-slow holds the other.
    g1_fast_release.set()
    # Group-3 (needs 1 slot) must run immediately rather than waiting behind group-2 (needs 2).
    try:
        await asyncio.wait_for(g3_ran.wait(), timeout=1.0)
    finally:
        g1_slow_release.set()
    notes = await task
    assert notes.unchecked == frozenset()


async def test_short_at_use_wait_seconds_leaves_slot_wait_at_its_deadline() -> None:
    """A check whose ``at_use_wait_seconds`` expires while waiting on scheduled slots
    leaves the wait at its own deadline and never runs once the earlier check finishes."""

    knowledge = InMemoryKnowledgeStore()
    slow_entry = _entry("slow-first").model_copy(update={"kind": "slow"})
    short_entry = _entry("short-wait").model_copy(update={"kind": "short"})
    after_entry = _entry("long-after").model_copy(update={"kind": "after"})
    for entry in (slow_entry, short_entry, after_entry):
        await knowledge.create_entry(entry, access_scope=SCOPE)
    slow_ref = KnowledgeRevisionRef(entry_id=slow_entry.id, revision=1)
    short_ref = KnowledgeRevisionRef(entry_id=short_entry.id, revision=1)
    after_ref = KnowledgeRevisionRef(entry_id=after_entry.id, revision=1)

    slow_started = asyncio.Event()
    slow_release = asyncio.Event()
    ran: list[str] = []

    async def run_slow(subject: Any) -> KnowledgeCheckVerdict:
        ran.append(subject.entry.id)
        slow_started.set()
        await slow_release.wait()
        return KnowledgeCheckVerdict.still_correct()

    async def run_fast(subject: Any) -> KnowledgeCheckVerdict:
        ran.append(subject.entry.id)
        return KnowledgeCheckVerdict.still_correct()

    checks = KnowledgeChecks(
        [
            KnowledgeCheck(
                id="slow-first",
                reasons=frozenset({"slow_changed"}),
                run=run_slow,
                entry_kinds=frozenset({"slow"}),
                timeout_seconds=5.0,
                at_use_wait_seconds=5.0,
            ),
            KnowledgeCheck(
                id="short-wait",
                reasons=frozenset({"short_changed"}),
                run=run_fast,
                entry_kinds=frozenset({"short"}),
                timeout_seconds=5.0,
                at_use_wait_seconds=0.15,
            ),
            KnowledgeCheck(
                id="long-after",
                reasons=frozenset({"after_changed"}),
                run=run_fast,
                entry_kinds=frozenset({"after"}),
                timeout_seconds=5.0,
                at_use_wait_seconds=5.0,
            ),
        ],
        max_concurrency=2,
    )

    task = asyncio.create_task(
        knowledge_use_notes(
            [slow_ref, short_ref, after_ref],
            flags=None,
            knowledge=scoped_knowledge_reader(knowledge, SCOPE),
            session_id="mixed-waits",
            checks=KnowledgeCheckBinding(checks),
        )
    )
    await slow_started.wait()
    # Wait past short-wait's 0.15s deadline while slow-first still holds the sole turn.
    await asyncio.sleep(0.25)
    slow_release.set()
    notes = await task

    assert slow_ref not in notes.unchecked
    assert after_ref not in notes.unchecked
    assert short_ref in notes.unchecked
    assert "short-wait" not in ran
    assert set(ran) == {"slow-first", "long-after"}

"""Work a person rejected flags the exact knowledge revisions it relied on."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from uuid import uuid4

import pytest

from cayu import AgentSpec, CayuApp, Event, EventType, Message, RunRequest
from cayu.context.footprints import RequestFootprintConfig
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.knowledge.checks import (
    KnowledgeCheck,
    KnowledgeCheckBinding,
    KnowledgeChecks,
    KnowledgeCheckSubject,
    KnowledgeCheckVerdict,
    KnowledgeCorrection,
    knowledge_checks_scope,
)
from cayu.knowledge.corrections import knowledge_correction_id
from cayu.knowledge.flag_maintenance import KnowledgeFlagMaintenance
from cayu.knowledge.flags import list_knowledge_flags
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.outcomes import (
    RejectedWorkFlags,
    knowledge_outcomes,
    knowledge_shown_in_session,
    report_knowledge_outcome,
)
from cayu.knowledge.records import KnowledgeBasisItem, KnowledgeEntry, KnowledgeRevisionRef
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.knowledge.usage import knowledge_lookup_scope
from cayu.memory.base import AutomaticRecallPolicy
from cayu.memory.context import AutomaticRecallContextPolicy, AutomaticRecallSourceConfig
from cayu.memory.recall import (
    KNOWLEDGE_LEXICAL_CHANNEL,
    KNOWLEDGE_SEMANTIC_CHANNEL,
    TRANSCRIPT_LEXICAL_CHANNEL,
)
from cayu.memory.retrieval import (
    WEIGHTED_RECIPROCAL_RANK_FUSION_VERSION,
    WeightedReciprocalRankFusionConfig,
)
from cayu.messages import MessageRole
from cayu.notices import InMemoryNoticeStore
from cayu.providers import ModelStreamEvent
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
from cayu.storage.migrations import SchemaMode
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.base import ToolContext
from cayu.tools.knowledge import ListKnowledgeTool, ReadKnowledgeTool, SearchKnowledgeTool
from cayu.tools.knowledge_lookup import FindKnowledgeTool

SCOPE = KnowledgeAccessScope.privileged()
GUIDANCE = KnowledgeRevisionRef(entry_id="discount-guidance", revision=1)
NOTE = KnowledgeRevisionRef(entry_id="rounding-note", revision=1)


def _respond(request):
    if any(message.role == MessageRole.TOOL for message in request.messages):
        return [ModelStreamEvent.completed({"finish_reason": "stop"})]
    return [
        ModelStreamEvent.tool_call(
            id="search", name="search_knowledge", arguments={"query": "discount"}
        ),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


async def _app() -> tuple[CayuApp, InMemoryKnowledgeStore, InMemoryNoticeStore]:
    store = InMemoryKnowledgeStore(access_scope=SCOPE)
    await store.create_entry(
        KnowledgeEntry(id="discount-guidance", text="Offer returning customers a 10% discount.")
    )
    await store.create_entry(
        KnowledgeEntry(id="rounding-note", text="Totals off by one cent are not a bug.")
    )
    notices = InMemoryNoticeStore()
    app = CayuApp(enable_logging=False, notice_store=notices)
    app.register_provider(ScriptedModelProvider(response_factory=_respond), default=True)
    app.register_environment(
        Environment(
            EnvironmentSpec(name="local"), knowledge_store=store, knowledge_access_scope=SCOPE
        ),
        default=True,
    )
    app.register_agent(AgentSpec(name="pricing", model="model"), tools=[SearchKnowledgeTool()])
    return app, store, notices


async def _recommend(app: CayuApp, session_id: str) -> None:
    request = RunRequest(
        agent_name="pricing", session_id=session_id, messages=[Message.text("user", "Price it")]
    )
    _ = [event async for event in app.run(request)]


def _rule(app, store, notices, **options) -> RejectedWorkFlags:
    return RejectedWorkFlags(
        store, app.session_store, notices, namespace="default", access_scope=SCOPE, **options
    )


def test_guidance_is_flagged_once_reviewers_overrode_it_on_two_transactions() -> None:
    async def scenario():
        app, store, notices = await _app()
        overrides = _rule(
            app, store, notices, outcomes=2, kinds={"overridden"}, reason="overridden"
        )
        for session in ("order-1", "order-2", "order-3"):
            await _recommend(app, session)
        assert GUIDANCE in await knowledge_shown_in_session(app.session_store, "order-1")

        async def override(session: str, key: str, evidence: str) -> tuple:
            outcome = await report_knowledge_outcome(
                app, session_id=session, key=key, kind="overridden", evidence=evidence
            )
            return await overrides.flag(outcome.refs)

        assert await override("order-1", "order-1", "Reviewer removed the discount.") == ()
        # The same order rejected again is still one outcome.
        assert await override("order-1", "order-1", "Removed it again.") == ()
        flagged = await override("order-2", "order-2", "Reviewer lowered it to 5%.")
        # Only what the sessions were shown: the search never returned the rounding note.
        [flag] = flagged
        assert (flag.ref, flag.reason) == (GUIDANCE, "overridden")
        assert flag.status == "open" and "2 separate outcomes" in flag.title
        assert "order-2" in (flag.text or "") and "lowered it to 5%" in (flag.text or "")

        # "Still correct" keeps these outcomes from raising it again.
        await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="ada")
        [again] = [f for f in await overrides.flag([GUIDANCE])]
        assert again.status == "acknowledged"
        # One later outcome is added to the evidence; two open it again.
        await override("order-3", "order-3", "Reviewer removed the discount.")
        [still] = await list_knowledge_flags(
            notices, entry_ids=[GUIDANCE.entry_id], statuses=("acknowledged",)
        )
        assert "order-3" in (still.text or "")
        outcome = await report_knowledge_outcome(
            app, session_id="order-3", key="order-4", kind="overridden", refs=[GUIDANCE]
        )
        [reopened] = await overrides.flag(outcome.refs)
        assert (reopened.status, reopened.notice.occurrence) == ("open", 2)
        assert "4 separate outcomes" in reopened.title

        # A new revision starts clean, and the pass resolves the old revision's flag.
        current = await store.get_entry(GUIDANCE.entry_id, access_scope=SCOPE)
        assert current is not None
        await store.append_entry_revision(
            current.model_copy(update={"revision": 2, "text": "Offer 5%."}),
            expected_revision=1,
            access_scope=SCOPE,
        )
        maintenance = KnowledgeFlagMaintenance(
            store,
            notices,
            namespace="default",
            access_scope=SCOPE,
            producers=[overrides.producer()],
        )
        result = await maintenance.run()
        assert [flag.ref for flag in result.resolved] == [GUIDANCE]
        assert result.raised == ()
        assert [
            o.key for o in await knowledge_outcomes(app.session_store, entry_id=GUIDANCE.entry_id)
        ] == [
            "order-1",
            "order-1",
            "order-2",
            "order-3",
            "order-4",
        ]
        await app.aclose()

    asyncio.run(scenario())


def test_a_suppression_note_is_flagged_once_a_confirmed_finding_contradicts_it() -> None:
    async def scenario():
        app, store, notices = await _app()
        await _recommend(app, "triage")
        contradicted = _rule(
            app, store, notices, outcomes=1, kinds={"contradicted"}, reason="contradicted"
        )
        overrides = _rule(
            app, store, notices, outcomes=1, kinds={"overridden"}, reason="overridden"
        )
        # The application knows which note the finding contradicts, so it names it.
        outcome = await report_knowledge_outcome(
            app,
            session_id="triage",
            key="finding-7",
            kind="contradicted",
            refs=[NOTE],
            evidence="A failing test confirmed the one-cent difference is a defect.",
        )
        assert outcome.refs == (NOTE,)
        [flag] = await contradicted.flag(outcome.refs)
        assert (flag.ref, flag.reason) == (NOTE, "contradicted")
        # Another rule's kinds don't count it.
        assert await overrides.flag() == ()
        await app.aclose()

    asyncio.run(scenario())


def test_a_session_that_showed_no_knowledge_names_nothing_and_flags_nothing() -> None:
    async def scenario():
        app, store, notices = await _app()
        app.register_agent(AgentSpec(name="plain", model="model"))
        request = RunRequest(
            agent_name="plain", session_id="quiet", messages=[Message.text("user", "Hi")]
        )
        _ = [event async for event in app.run(request)]
        outcome = await report_knowledge_outcome(app, session_id="quiet", key="order-9")
        assert outcome.refs == ()
        assert await _rule(app, store, notices, outcomes=1).flag(outcome.refs) == ()
        with pytest.raises(KeyError):
            await report_knowledge_outcome(app, session_id="missing", key="order-9")
        with pytest.raises(ValueError):
            _rule(app, store, notices, outcomes=0)
        await app.aclose()

    asyncio.run(scenario())


def test_two_reports_at_once_flag_the_revision() -> None:
    async def scenario():
        app, store, notices = await _app()
        rule = _rule(app, store, notices, outcomes=2)
        await _recommend(app, "a")
        await _recommend(app, "b")

        async def report(session: str) -> tuple:
            outcome = await report_knowledge_outcome(app, session_id=session, key=session)
            return await rule.flag(outcome.refs)

        results = await asyncio.gather(report("a"), report("b"))
        assert any(GUIDANCE in {flag.ref for flag in result} for result in results)
        flags = await list_knowledge_flags(notices, entry_ids=[GUIDANCE.entry_id])
        assert [(flag.ref, flag.notice.occurrence) for flag in flags] == [(GUIDANCE, 1)]
        await app.aclose()

    asyncio.run(scenario())


class _Together:
    """A notice writer that holds each reopening raise until both callers reach it, so two
    callers decide to ask again from the same acknowledged occurrence."""

    def __init__(self, notices: InMemoryNoticeStore) -> None:
        self.notices = notices
        self.barrier = asyncio.Barrier(2)

    async def raise_notice(self, key, title, *, text=None, severity="warning", reopen=None):
        if reopen is not None:
            await self.barrier.wait()
        return await self.notices.raise_notice(
            key, title, text=text, severity=severity, reopen=reopen
        )

    async def resolve_notice(self, key, *, seen=None):
        return await self.notices.resolve_notice(key, seen=seen)


def test_two_callers_asking_again_at_once_open_one_occurrence() -> None:
    async def scenario():
        app, store, notices = await _app()
        await _recommend(app, "order-1")
        writer = _Together(notices)
        rule = _rule(app, store, notices, outcomes=1, writer=writer)
        first = await report_knowledge_outcome(app, session_id="order-1", key="order-1")
        [flag] = await rule.flag(first.refs)
        await notices.acknowledge_notice(flag.notice.key, flag.notice.occurrence, by="ada")
        await report_knowledge_outcome(app, session_id="order-1", key="order-2", refs=[GUIDANCE])

        results = await asyncio.gather(rule.flag([GUIDANCE]), rule.flag([GUIDANCE]))
        assert [r.notice.occurrence for (r,) in results] == [2, 2]
        assert all(r.status == "open" for (r,) in results)
        # The pass, deciding from the same occurrence, opens nothing more.
        maintenance = KnowledgeFlagMaintenance(
            store, notices, namespace="default", access_scope=SCOPE, producers=[rule.producer()]
        )
        [raised] = (await maintenance.run()).raised
        assert (raised.status, raised.notice.occurrence) == ("open", 2)
        await app.aclose()

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# What each path showed, and what an outcome counts against
# ---------------------------------------------------------------------------

CURRENT = KnowledgeRevisionRef(entry_id="discount-guidance", revision=2)


class _Backend:
    """A session store on memory, SQLite or PostgreSQL, closed by the test."""

    def __init__(self, name: str, tmp_path, request) -> None:
        self.name = name
        self.path = tmp_path / "sessions.sqlite"
        self.dsn = request.getfixturevalue("postgres_dsn") if name == "postgres" else None

    async def open(self):
        if self.name == "memory":
            return InMemorySessionStore()
        if self.name == "sqlite":
            return SQLiteSessionStore(self.path)
        from cayu.storage.postgres import PostgresSessionStore

        store = PostgresSessionStore(self.dsn, schema_mode=SchemaMode.CREATE)
        await store.ensure_schema()
        return store


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def backend(request, tmp_path) -> _Backend:
    return _Backend(request.param, tmp_path, request)


async def _close(store) -> None:
    close = getattr(store, "close", None)
    if close is not None:
        await close()


def _scripted(calls: list[tuple[str, dict]]):
    """Make each tool call in turn, one per model step, then stop."""

    def respond(request):
        done = sum(message.role == MessageRole.TOOL for message in request.messages)
        if done >= len(calls):
            return [ModelStreamEvent.completed({"finish_reason": "stop"})]
        name, arguments = calls[done]
        return [
            ModelStreamEvent.tool_call(id=f"call-{done}", name=name, arguments=arguments),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    return respond


def test_each_tool_path_counts_exactly_the_revisions_it_showed(backend) -> None:
    async def scenario():
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        await store.create_entry(
            KnowledgeEntry(
                id="discount-guidance",
                title="Returning customer discount",
                text="Offer returning customers a 10% discount.",
            )
        )
        first = await store.get_entry("discount-guidance", access_scope=SCOPE)
        assert first is not None
        await store.append_entry_revision(
            first.model_copy(
                update={"revision": 2, "text": "Offer returning customers a 5% discount."}
            ),
            expected_revision=1,
            access_scope=SCOPE,
        )
        await store.create_entry(
            KnowledgeEntry(id="rounding-note", text="Totals off by one cent are not a bug.")
        )
        sessions = await backend.open()
        script: list[tuple[str, dict]] = []
        app = CayuApp(session_store=sessions, enable_logging=False)
        app.register_provider(
            ScriptedModelProvider(response_factory=_scripted(script)), default=True
        )
        app.register_environment(
            Environment(
                EnvironmentSpec(name="local"), knowledge_store=store, knowledge_access_scope=SCOPE
            ),
            default=True,
        )
        app.register_agent(
            AgentSpec(name="pricing", model="model"),
            tools=[
                SearchKnowledgeTool(),
                ReadKnowledgeTool(),
                ListKnowledgeTool(),
                FindKnowledgeTool(),
            ],
        )
        run = uuid4().hex

        async def work(session: str, calls: list[tuple[str, dict]]) -> str:
            script[:] = calls
            session_id = f"{session}-{run}"
            await _recommend(app, session_id)
            return session_id

        try:
            reads = await work(
                "reads",
                [
                    ("read_knowledge", {"entry_id": "discount-guidance"}),
                    ("read_knowledge", {"entry_id": "discount-guidance", "revision": 1}),
                ],
            )
            lists = await work("lists", [("list_knowledge", {})])
            finds = await work(
                "finds", [("find_knowledge", {"text": "Offer returning customers a discount."})]
            )
            searches = await work("searches", [("search_knowledge", {"query": "discount"})])

            # A read shows the text of the exact revision it returned, an older one included.
            outcome = await report_knowledge_outcome(app, session_id=reads, key=reads)
            assert outcome.refs == (CURRENT, GUIDANCE)
            assert await knowledge_shown_in_session(sessions, reads, shown={"listed"}) == ()
            # A search shows previews of what it returned.
            outcome = await report_knowledge_outcome(app, session_id=searches, key=searches)
            assert outcome.refs == (CURRENT,)
            # A listing shows a preview of each entry's text, so it counts like a search.
            outcome = await report_knowledge_outcome(app, session_id=lists, key=lists)
            assert set(outcome.refs) == {CURRENT, NOTE}
            # A comparison shows titles only: it counts when the application asks for it.
            outcome = await report_knowledge_outcome(app, session_id=finds, key=finds)
            assert outcome.refs == ()
            listed = await report_knowledge_outcome(
                app, session_id=finds, key=f"{finds}-listed", shown={"listed"}
            )
            assert CURRENT in listed.refs and GUIDANCE not in listed.refs
            with pytest.raises(ValueError, match="refs or shown"):
                await report_knowledge_outcome(
                    app, session_id=lists, key="both", refs=[NOTE], shown={"listed"}
                )
            with pytest.raises(ValueError, match="text, preview or listed"):
                await report_knowledge_outcome(app, session_id=lists, key="bad", shown={"seen"})

            # Reads and listings return no search result, so lookup counts see only the
            # one search, as before.
            totals, _ = await sessions.knowledge_lookup_totals(
                [("default", "discount-guidance"), ("default", "rounding-note")]
            )
            assert totals[("default", "discount-guidance")][0] == 1
            assert totals.get(("default", "rounding-note"), (0, None))[0] == 0
            lookups = await sessions.query_events(
                EventQuery(session_id=reads, event_type=EventType.KNOWLEDGE_LOOKUP)
            )
            identity = await store.read_store_identity()
            assert [record.event.payload for record in lookups] == [
                {
                    "entry_ids": [],
                    "shown_ids": ["discount-guidance"],
                    "shown_revisions": [revision],
                    "shown_as": ["text"],
                    "store_id": identity,
                }
                for revision in (2, 1)
            ]
        finally:
            await app.aclose()
            await _close(sessions)

    asyncio.run(scenario())


def test_an_entry_a_check_withheld_was_not_shown_on_any_path() -> None:
    async def scenario():
        store = InMemoryKnowledgeStore(access_scope=SCOPE)
        await store.create_entry(
            KnowledgeEntry(
                id="returns",
                title="Returns window",
                text="Returns of an item take 30 days.",
                basis=[
                    KnowledgeBasisItem(
                        kind="catalog_row",
                        reference="products/1",
                        fingerprint="v1",
                        observed_at=datetime.now(UTC),
                    )
                ],
            )
        )
        await store.create_entry(KnowledgeEntry(id="shipping", text="Returns ship back free."))

        async def cannot_tell(subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
            return KnowledgeCheckVerdict.cannot_tell()

        checks = KnowledgeChecks(
            [
                KnowledgeCheck(
                    id="catalog-rows",
                    reasons=frozenset({"catalog_row_removed"}),
                    run=cannot_tell,
                    basis_kinds=frozenset({"catalog_row"}),
                )
            ],
            unchecked="withhold",
        )
        observed: list[dict] = []

        async def observe(payload: dict) -> None:
            observed.append(payload)

        ctx = ToolContext(session_id="s", knowledge_store=store, knowledge_access_scope=SCOPE)
        with knowledge_lookup_scope(observe), knowledge_checks_scope(checks):
            await SearchKnowledgeTool().run(ctx, {"query": "returns"})
            await ReadKnowledgeTool().run(ctx, {"entry_id": "returns"})
            await ReadKnowledgeTool().run(ctx, {"entry_id": "shipping"})
            await ListKnowledgeTool().run(ctx, {})
            # Only the withheld entry is like this one, so the comparison shows nothing.
            await FindKnowledgeTool().run(ctx, {"text": "Returns of an item take 30 days."})
            await FindKnowledgeTool().run(ctx, {"text": "Returns ship back free."})
        search, read, listed, found = observed
        # The search still returned it, and lookup counts count it as they always have.
        assert set(search["entry_ids"]) == {"returns", "shipping"}
        assert (search["shown_ids"], search["shown_as"]) == (["shipping"], ["preview"])
        # Reading the withheld entry showed nothing, so it records no lookup at all.
        assert read == {
            "entry_ids": [],
            "shown_ids": ["shipping"],
            "shown_revisions": [1],
            "shown_as": ["text"],
            "store_id": await store.read_store_identity(),
        }
        assert (listed["shown_ids"], listed["shown_as"]) == (["shipping"], ["preview"])
        assert (found["shown_ids"], found["shown_as"]) == (["shipping"], ["listed"])
        assert listed["entry_ids"] == found["entry_ids"] == []

    asyncio.run(scenario())


def test_a_lookup_recorded_before_lookups_said_what_they_showed_counts_as_a_preview() -> None:
    async def scenario():
        app, _, _ = await _app()
        try:
            await _recommend(app, "older")
            await app.emit_event(
                Event(
                    type=EventType.KNOWLEDGE_LOOKUP,
                    session_id="older",
                    payload={
                        "namespace": "default",
                        "entry_ids": ["rounding-note"],
                        "revisions": [1],
                    },
                )
            )
            assert await knowledge_shown_in_session(app.session_store, "older") == (
                GUIDANCE,
                NOTE,
            )
            assert (
                await knowledge_shown_in_session(app.session_store, "older", shown={"text"}) == ()
            )
        finally:
            await app.aclose()

    asyncio.run(scenario())


def _recall_policy(**admission) -> AutomaticRecallContextPolicy:
    version = "knowledge-outcomes-recall-v1"
    return AutomaticRecallContextPolicy(
        admission_policy=AutomaticRecallPolicy(
            calibration_version=version,
            fusion_strategy_version=WEIGHTED_RECIPROCAL_RANK_FUSION_VERSION,
            fusion_configuration_version=version,
            minimum_inject_score=0.01,
            minimum_offer_score=0.005,
            **admission,
        ),
        fusion_config=WeightedReciprocalRankFusionConfig(
            configuration_version=version,
            channel_weights={
                channel: 1.0
                for channel in (
                    KNOWLEDGE_LEXICAL_CHANNEL,
                    KNOWLEDGE_SEMANTIC_CHANNEL,
                    TRANSCRIPT_LEXICAL_CHANNEL,
                )
            },
            max_candidates_per_channel=20,
            fused_head_limit=20,
        ),
        sources=AutomaticRecallSourceConfig(knowledge_namespace="catalog"),
    )


def test_automatic_recall_counts_what_it_admitted_not_every_candidate(backend) -> None:
    async def scenario():
        scope = KnowledgeAccessScope.for_namespace("catalog")
        store = InMemoryKnowledgeStore(access_scope=scope)
        for entry_id, text in (
            ("returns-window", "Returns ship back within 30 days."),
            ("returns-label", "Returns ship back with a prepaid label."),
            ("returns-fee", "Returns ship back free for members."),
        ):
            await store.create_entry(KnowledgeEntry(id=entry_id, namespace="catalog", text=text))
        sessions = await backend.open()
        app = CayuApp(
            session_store=sessions,
            request_footprint=RequestFootprintConfig(
                fingerprint_key_id="test-memory-key",
                fingerprint_key="knowledge-outcomes-test-key-material",
            ),
            enable_logging=False,
        )
        app.register_provider(ScriptedModelProvider(response_factory=_scripted([])), default=True)
        app.register_environment(
            Environment(EnvironmentSpec(name="local"), knowledge_store=store), default=True
        )
        # One item in focus and one offered: the third candidate stays silent.
        app.register_agent(
            AgentSpec(name="support", model="model"),
            context_policy=_recall_policy(max_injected_items=1, max_offered_items=1),
        )
        session_id = f"recall-{uuid4().hex}"
        try:
            request = RunRequest(
                agent_name="support",
                session_id=session_id,
                messages=[Message.text("user", "How do returns ship back?")],
            )
            _ = [event async for event in app.run(request)]
            lookups = [
                record.event.payload
                for record in await sessions.query_events(
                    EventQuery(session_id=session_id, event_type=EventType.KNOWLEDGE_LOOKUP)
                )
            ]
            returned = {i for payload in lookups for i in payload["entry_ids"]}
            assert returned == {"returns-window", "returns-label", "returns-fee"}
            [admitted] = [payload for payload in lookups if payload["shown_ids"]]
            assert admitted["entry_ids"] == [] and admitted["namespace"] == "catalog"
            assert sorted(admitted["shown_as"]) == ["preview", "text"]
            shown = dict(zip(admitted["shown_ids"], admitted["shown_as"], strict=True))
            [focused] = [entry_id for entry_id, way in shown.items() if way == "text"]

            outcome = await report_knowledge_outcome(app, session_id=session_id, key="ticket-1")
            assert {ref.entry_id for ref in outcome.refs} == set(shown)
            assert all(ref.revision == 1 for ref in outcome.refs)
            only_read = await knowledge_shown_in_session(sessions, session_id, shown={"text"})
            assert [ref.entry_id for ref in only_read] == [focused]
            # Lookup counts still count every candidate a recall search returned.
            totals, _ = await sessions.knowledge_lookup_totals(
                [("catalog", entry_id) for entry_id in returned]
            )
            assert all(totals[("catalog", entry_id)][0] >= 1 for entry_id in returned)
        finally:
            await app.aclose()
            await _close(sessions)

    asyncio.run(scenario())


_STALE = "Refunds are computed by compute_refund in the billing module."
_FIXED = "Refunds are computed by calculate_refund in the billing module."
REFUNDS = KnowledgeRevisionRef(entry_id="refunds", revision=1)
_OBSERVED = datetime(2026, 1, 1, tzinfo=UTC)


def _renamed() -> KnowledgeCheck:
    """A check that finds the function renamed and knows the fix."""

    async def run(subject: KnowledgeCheckSubject) -> KnowledgeCheckVerdict:
        return KnowledgeCheckVerdict.wrong(
            "function_renamed",
            KnowledgeContradictionEvidence(source="code-index", summary="It was renamed."),
            title="Names a function that was renamed",
            correction=KnowledgeCorrection(text=_FIXED),
        )

    return KnowledgeCheck(id="function-names", reasons=frozenset({"function_renamed"}), run=run)


async def _refunds_store() -> InMemoryKnowledgeStore:
    store = InMemoryKnowledgeStore(access_scope=SCOPE)
    basis = KnowledgeBasisItem(
        kind="function", reference="compute_refund", fingerprint="d1", observed_at=_OBSERVED
    )
    await store.create_entry(
        KnowledgeEntry(id="refunds", title="Refund computation", text=_STALE, basis=[basis])
    )
    return store


@pytest.mark.parametrize("wrong", ["propose", "withhold"])
def test_a_revision_found_wrong_is_not_shown_and_its_correction_is(wrong) -> None:
    async def scenario():
        store = await _refunds_store()
        notices = InMemoryNoticeStore()
        binding = KnowledgeCheckBinding(KnowledgeChecks([_renamed()], wrong=wrong), notices=notices)
        observed: list[dict] = []

        async def observe(payload: dict) -> None:
            observed.append(payload)

        ctx = ToolContext(session_id="s", knowledge_store=store, knowledge_access_scope=SCOPE)
        with knowledge_lookup_scope(observe), knowledge_checks_scope(binding):
            await SearchKnowledgeTool().run(ctx, {"query": "refunds"})
            await ReadKnowledgeTool().run(ctx, {"entry_id": "refunds"})
            await ListKnowledgeTool().run(ctx, {})
            await FindKnowledgeTool().run(ctx, {"text": _STALE})
        return observed

    observed = asyncio.run(scenario())
    proposal = knowledge_correction_id(REFUNDS, "function_renamed")
    # The search returned the wrong revision either way; lookup counts count it.
    assert observed[0]["entry_ids"] == ["refunds"]
    if wrong == "withhold":
        # Nothing stood in for it, so nothing was shown on any path.
        assert [payload["shown_ids"] for payload in observed] == [[]]
        return
    # The model read the proposed correction in its place, on every path. A comparison
    # lists titles only, but the correction's line carries its text, so it is a preview.
    assert [(p["shown_ids"], p["shown_revisions"], p["shown_as"]) for p in observed] == [
        ([proposal], [1], [way]) for way in ("preview", "text", "preview", "preview")
    ]


def test_rejected_work_that_used_a_correction_counts_against_the_proposal() -> None:
    async def scenario():
        notices = InMemoryNoticeStore()
        app = CayuApp(enable_logging=False, notice_store=notices)
        store = await _refunds_store()
        app.register_environment(
            Environment(
                EnvironmentSpec(name="code"), knowledge_store=store, knowledge_access_scope=SCOPE
            ),
            default=True,
        )
        app.knowledge_checks.register(_renamed())
        script = [("read_knowledge", {"entry_id": "refunds"})]
        app.register_provider(
            ScriptedModelProvider(response_factory=_scripted(script)), default=True
        )
        app.register_agent(AgentSpec(name="refunds", model="model"), tools=[ReadKnowledgeTool()])
        try:
            request = RunRequest(
                agent_name="refunds", session_id="refund-1", messages=[Message.text("user", "?")]
            )
            _ = [event async for event in app.run(request)]
            proposal = KnowledgeRevisionRef(
                entry_id=knowledge_correction_id(REFUNDS, "function_renamed"), revision=1
            )
            outcome = await report_knowledge_outcome(app, session_id="refund-1", key="refund-1")
            assert outcome.refs == (proposal,)
            # A proposal is pending, not current kept knowledge, so no rule flags it; the
            # outcome stays with it as evidence for whoever reviews the correction.
            rule = RejectedWorkFlags(
                store,
                app.session_store,
                notices,
                outcomes=1,
                namespace="default",
                access_scope=SCOPE,
            )
            assert await rule.flag(outcome.refs) == ()
            listed = await knowledge_outcomes(app.session_store, entry_id=proposal.entry_id)
            assert [o.key for o in listed] == ["refund-1"]
            assert await knowledge_outcomes(app.session_store, entry_id="refunds") == []
        finally:
            await app.aclose()

    asyncio.run(scenario())

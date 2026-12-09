"""Work a person rejected flags the exact knowledge revisions it relied on."""

from __future__ import annotations

import asyncio

import pytest

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.knowledge.flag_maintenance import KnowledgeFlagMaintenance
from cayu.knowledge.flags import list_knowledge_flags
from cayu.knowledge.outcomes import (
    RejectedWorkFlags,
    knowledge_outcomes,
    knowledge_shown_in_session,
    report_knowledge_outcome,
)
from cayu.knowledge.records import KnowledgeEntry, KnowledgeRevisionRef
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.messages import MessageRole
from cayu.notices import InMemoryNoticeStore
from cayu.providers import ModelStreamEvent
from cayu.storage.knowledge_memory import InMemoryKnowledgeStore
from cayu.tools.knowledge import SearchKnowledgeTool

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

    async def resolve_notice(self, key):
        return await self.notices.resolve_notice(key)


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

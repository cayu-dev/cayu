"""At use, a model is shown a flag's evidence, and a proposed correction's text, only when
its own knowledge scope covers the audience recorded with them."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from tests.core.test_knowledge_agent_checks import (
    AGENT,
    MODEL,
    NAMESPACE,
    USAGE,
    _check,
    _entry,
    _recheck_sessions,
    _wrong_with,
    stores,  # noqa: F401 - the memory, SQLite and PostgreSQL stores fixture
)
from tests.core.test_knowledge_agent_checks_at_use import WAIT

from cayu._resource_access_binding import ResourceExecutionBinding
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.evals.testing import ScriptedModelProvider, model_facing_text
from cayu.knowledge.access import (
    agent_knowledge_scope,
    recording_knowledge_reads,
    session_knowledge_labels,
)
from cayu.knowledge.at_use import knowledge_use_notes
from cayu.knowledge.checks import (
    KnowledgeCheck,
    KnowledgeCheckBinding,
    KnowledgeChecks,
    scoped_knowledge_reader,
)
from cayu.knowledge.flags import knowledge_evidence_audience, raise_knowledge_flag
from cayu.knowledge.records import KnowledgeRevisionRef, KnowledgeVisibility
from cayu.knowledge.scopes import AgentKnowledgeScope
from cayu.notices import InMemoryNoticeStore
from cayu.providers import ModelRequest, ModelStreamEvent, UsageDialect
from cayu.resource_access import ResourceAccessPolicy, encode_scope, execution_access
from cayu.sessions._access_rules import SessionAccessRule, SessionAccessScope, SessionAccessSelector
from cayu.storage import InMemoryKnowledgeStore, KnowledgeAccessScope, KnowledgeStatus
from cayu.tools.base import Tool, ToolContext, ToolEffect, ToolResult, ToolSpec

pytestmark = pytest.mark.anyio

ALL = KnowledgeAccessScope.privileged()
REF = KnowledgeRevisionRef(entry_id="parse-note", revision=1)
REASON = "function_changed"
EVIDENCE = "Contradicted by rechecker: the other note says otherwise."


def _predicate(org: str) -> str:
    rule = SessionAccessRule(selectors=(SessionAccessSelector(key="org", values=(org,)),))
    return encode_scope(SessionAccessScope(read=(rule,)))


# A reader held on every field; the run that found the evidence read as it did, or wider
# on one field.
READER = KnowledgeAccessScope(
    allowed_namespaces=[NAMESPACE],
    required_labels={"team": "blue"},
    allowed_visibilities=[KnowledgeVisibility.GLOBAL],
    allowed_statuses=[KnowledgeStatus.ACTIVE],
    allowed_source_types=["repository"],
    allowed_source_ids=["orders"],
    include_expired=False,
    resource_constraints=(_predicate("acme"),),
)
WIDER_ON: dict[str, dict[str, Any]] = {
    "namespaces": {"allowed_namespaces": [NAMESPACE, "elsewhere"]},
    "required_labels": {"required_labels": {}},
    "visibilities": {"allowed_visibilities": ["global", "project"]},
    "statuses": {"allowed_statuses": ["active", "pending"]},
    "source_types": {"allowed_source_types": ["repository", "tracker"]},
    "source_ids": {"allowed_source_ids": None},
    "expired": {"include_expired": True},
    "resource_constraints": {"resource_constraints": ()},
}


async def _flagged(notices: Any, audience: str | None, reason: str = REASON) -> None:
    await raise_knowledge_flag(
        notices, REF, reason, "Out of date", text=EVIDENCE, audience=audience
    )


async def _texts(store: Any, notices: Any, scope: KnowledgeAccessScope, **options: Any):
    notes = await knowledge_use_notes(
        [REF], flags=notices, knowledge=scoped_knowledge_reader(store, scope), **options
    )
    return {flag.reason: (flag.title, flag.text) for flag in notes.flags[REF]}


@pytest.mark.parametrize("wider", [None, *WIDER_ON, "unknown", "unparsable"])
async def test_a_reader_sees_evidence_only_when_its_scope_covers_the_audience(
    stores,  # noqa: F811
    wider,
) -> None:
    store, notices = stores
    await store.create_entry(_entry(), access_scope=ALL)
    found = KnowledgeAccessScope(**{**READER.model_dump(), **WIDER_ON.get(wider or "", {})})
    audience = knowledge_evidence_audience(None if wider == "unknown" else [found])
    if wider == "unparsable":
        audience = "not an audience"
    await _flagged(notices, audience)

    narrow = await _texts(store, notices, READER)
    whole = await _texts(store, notices, ALL)

    # The flag, its title and reason always show; the text only to a reader it is for.
    assert narrow == {REASON: ("Out of date", EVIDENCE if wider is None else None)}
    # A reader of all knowledge covers every audience; one that can't be read, nobody.
    assert whole == {REASON: ("Out of date", None if wider == "unparsable" else EVIDENCE)}


class Policy(ResourceAccessPolicy):
    authority = "evidence-test"

    def __init__(self, org: str) -> None:
        self.scope = SessionAccessScope(
            read=(SessionAccessRule(selectors=(SessionAccessSelector(key="org", values=(org,)),)),),
            execute=(SessionAccessRule(allow_all=True),),
        )

    async def resolve(self, subject: str) -> SessionAccessScope:
        return self.scope


def _member(org: str) -> tuple[ResourceExecutionBinding, Policy]:
    policy = Policy(org)
    binding = ResourceExecutionBinding(
        authority=policy.authority,
        subject=f"{org}-member",
        admitted_json=encode_scope(policy.scope),
    )
    return binding, policy


async def test_predicates_compare_by_digest_under_a_real_member_binding(stores) -> None:  # noqa: F811
    store, notices = stores
    await store.create_entry(
        _entry().model_copy(update={"labels": {"org": "acme"}}), access_scope=ALL
    )
    binding, policy = _member("acme")
    # What a run under the member's binding records as it reads.
    with recording_knowledge_reads() as reads:
        async with execution_access(binding, policy, {"org": "acme"}):
            await store.get_entry(REF.entry_id, access_scope=ALL)
    await _flagged(notices, knowledge_evidence_audience(list(reads.values())))

    async def under(member: tuple[ResourceExecutionBinding, Policy], org: str):
        async with execution_access(member[0], member[1], {"org": org}):
            return await knowledge_use_notes([REF], flags=notices, reader_scope=ALL)

    same = await under((binding, policy), "acme")
    other = await under(_member("globex"), "globex")
    assert same.flags[REF][0].text == EVIDENCE
    assert other.flags[REF][0].text is None and other.flags[REF][0].title == "Out of date"


async def test_a_reader_narrowed_by_its_agents_and_its_session_labels() -> None:
    notices = InMemoryNoticeStore()
    elsewhere = KnowledgeAccessScope.for_namespace("elsewhere")
    await _flagged(notices, knowledge_evidence_audience([elsewhere]))

    async def text(scope: KnowledgeAccessScope) -> str | None:
        notes = await knowledge_use_notes([REF], flags=notices, reader_scope=scope)
        return notes.flags[REF][0].text

    assert await text(ALL) == EVIDENCE
    # A subagent whose lineage reads only its own namespace.
    with agent_knowledge_scope(AgentKnowledgeScope(namespace=NAMESPACE)):
        assert await text(ALL) is None
    # A session pinned to one organization reads only its entries.
    pinned = ALL.model_copy(update={"session_label_keys": ("org",)})
    await _flagged(notices, knowledge_evidence_audience([ALL]))
    with session_knowledge_labels({"org": "acme"}):
        assert await text(pinned) is None
    await _flagged(
        notices,
        knowledge_evidence_audience([ALL.model_copy(update={"required_labels": {"org": "acme"}})]),
    )
    with session_knowledge_labels({"org": "acme"}):
        assert await text(pinned) == EVIDENCE


async def _never(subject: Any) -> Any:
    raise AssertionError("A check with an open flag of its own isn't run again.")


async def test_a_flag_without_an_audience_hides_text_only_for_an_agents_recheck() -> None:
    store = InMemoryKnowledgeStore()
    await store.create_entry(_entry(), access_scope=ALL)
    notices = InMemoryNoticeStore()
    app = CayuApp(enable_logging=False)
    try:
        plain = KnowledgeCheck(id="plain", reasons=frozenset({"plain_reason"}), run=_never)
        checks = KnowledgeChecks([_check(app), plain])
        for reason in (REASON, "plain_reason"):
            await _flagged(notices, None, reason)
        binding = KnowledgeCheckBinding(checks, notices=notices)
        narrow = await _texts(store, notices, READER, checks=binding)
        whole = await _texts(store, notices, ALL, checks=binding)
    finally:
        await app.aclose()
    assert {reason: text for reason, (_, text) in narrow.items()} == {
        REASON: None,
        "plain_reason": EVIDENCE,
    }
    assert {reason: text for reason, (_, text) in whole.items()} == {
        REASON: EVIDENCE,
        "plain_reason": EVIDENCE,
    }


@pytest.mark.parametrize("how", ["raises", "blocks"])
async def test_a_reader_scope_that_cant_be_worked_out_gets_titles(monkeypatch, how) -> None:
    notices = InMemoryNoticeStore()
    await _flagged(notices, knowledge_evidence_audience([READER]))
    never = asyncio.Event()

    async def resolve(scope: Any) -> Any:
        if how == "raises":
            raise RuntimeError("The policy is unavailable.")
        await never.wait()

    monkeypatch.setattr("cayu.knowledge.access.resolve_read_scope", resolve)
    async with asyncio.timeout(10):
        notes = await knowledge_use_notes(
            [REF], flags=notices, reader_scope=ALL, timeout_seconds=0.2
        )
    assert notes.flags[REF][0].text is None


class ReadOther(Tool):
    """The recheck agent's tool: reads another note with all knowledge in view."""

    spec = ToolSpec(
        name="read_other",
        input_schema={"type": "object", "properties": {}},
        effect=ToolEffect.NONE,
        max_terminal_payload_bytes=1024,
    )

    def __init__(self, store: Any) -> None:
        self.store = store

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        await self.store.get_entry("other-note", access_scope=ALL)
        return ToolResult(content="other=read")


class Gated(ScriptedModelProvider):
    """Holds the run's first step until the test lets it go, reads the other note, then
    answers wrong with a corrected entry."""

    def __init__(self) -> None:
        super().__init__([], billing_provider_name="openai", usage_dialect=UsageDialect.OPENAI)
        self.go = asyncio.Event()

    async def stream(self, request: ModelRequest):
        if "other=" not in model_facing_text(request):
            await self.go.wait()
            events = [
                ModelStreamEvent.tool_call(id="read", name="read_other", arguments={}),
                ModelStreamEvent.completed(USAGE),
            ]
        else:
            events = _wrong_with("Quoted from the other note.")
        for event in events:
            yield event


@pytest.mark.parametrize("notice_store", [True, False])
async def test_two_readers_share_one_run_and_only_the_covered_one_sees_its_text(
    notice_store: bool,
) -> None:
    store = InMemoryKnowledgeStore()
    await store.create_entry(_entry(), access_scope=ALL)
    await store.create_entry(
        _entry("other-note").model_copy(update={"namespace": "elsewhere", "basis": []}),
        access_scope=ALL,
    )
    notices = InMemoryNoticeStore() if notice_store else None
    provider = Gated()
    app = CayuApp(enable_logging=False)
    try:
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name=AGENT, model=MODEL), tools=[ReadOther(store)])
        check = _check(app, at_use="budget", at_use_wait_seconds=WAIT)
        checks = KnowledgeChecks([check])
        # Reads pending entries too, so it would see the proposal, but one namespace only.
        narrow = KnowledgeAccessScope(
            allowed_namespaces=[NAMESPACE], allowed_statuses=list(KnowledgeStatus)
        )

        async def use(scope: KnowledgeAccessScope):
            return await knowledge_use_notes(
                [REF],
                flags=None,
                knowledge=scoped_knowledge_reader(store, scope),
                checks=KnowledgeCheckBinding(checks, notices=notices),
            )

        both = asyncio.gather(use(ALL), use(narrow))
        # Both readers wait on one run before the model answers it. No public view counts
        # a shared run's waiters, so this reads the check's own table, within the wait a
        # use is given.
        async with asyncio.timeout(WAIT):
            while not any(shared.waiting == 2 for shared in check.run._running.values()):
                await asyncio.sleep(0)
        provider.go.set()
        wide, narrowed = await both
        sessions = await _recheck_sessions(app)
    finally:
        await app.aclose()

    assert len(sessions) == 1
    [seen], [titled] = wide.flags[REF], narrowed.flags[REF]
    assert seen.text == "Contradicted by rechecker: parse_order() now accepts an order " + (
        "without a customer id. example/orders.py fills in a guest id instead of rejecting."
    )
    assert titled.title == seen.title and titled.text is None
    # The proposal's own audience decides who reads it in place of the revision.
    assert wide.wrong[REF].correction == "Quoted from the other note."
    assert narrowed.wrong[REF].correction is None and narrowed.wrong[REF].title == seen.title


NARROW_STORE = KnowledgeAccessScope.for_namespace(NAMESPACE)


@pytest.mark.parametrize("checks", [True, False])
async def test_a_knowledge_tool_shows_the_evidence_only_to_a_covered_model(checks) -> None:
    from cayu.knowledge.at_use import knowledge_flags_scope
    from cayu.tools.base import ToolContext
    from cayu.tools.knowledge import ReadKnowledgeTool

    store = InMemoryKnowledgeStore(access_scope=NARROW_STORE)
    await store.create_entry(_entry())
    texts = {}
    for name, found in (("covered", NARROW_STORE), ("uncovered", ALL)):
        notices = InMemoryNoticeStore()
        await _flagged(notices, knowledge_evidence_audience([found]))
        with knowledge_flags_scope(notices):
            result = await ReadKnowledgeTool(checks=checks).run(
                ToolContext(session_id="session_1", knowledge_store=store),
                {"entry_id": REF.entry_id},
            )
        texts[name] = result.content
    assert "May be out of date: Out of date " + EVIDENCE in texts["covered"]
    assert "May be out of date: Out of date" in texts["uncovered"]
    assert EVIDENCE not in texts["uncovered"]


async def test_automatic_recall_shows_the_evidence_only_to_a_covered_model() -> None:
    from tests.core.test_automatic_recall_context import (
        MemoryEvidenceKey,
        _manifest,
        _recall_manifest,
        memory_evidence_key_scope,
    )

    ref = KnowledgeRevisionRef(entry_id="atlas-release", revision=1)
    manifests = {}
    for name, found in (
        ("covered", KnowledgeAccessScope.for_namespace("project:cayu")),
        ("uncovered", ALL),
    ):
        notices = InMemoryNoticeStore()
        await raise_knowledge_flag(
            notices,
            ref,
            "date_moved",
            "Release date moved",
            text="The plan now says Monday.",
            audience=knowledge_evidence_audience([found]),
        )
        # As the recall tests run it, with a key for the evidence it records.
        with memory_evidence_key_scope(MemoryEvidenceKey(key_id="test-key", key=b"m" * 32)):
            manifests[name] = _manifest(await _recall_manifest(notices))
    assert (
        "May be out of date: Release date moved The plan now says Monday." in manifests["covered"]
    )
    assert "May be out of date: Release date moved" in manifests["uncovered"]
    assert "The plan now says Monday." not in manifests["uncovered"]

"""What knowledge rests on: the model, the library write path and the knowledge tools."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta, timezone

import pytest

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.approvals.user_input import UserInputResponse
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.events import EventType
from cayu.knowledge.publication_contracts import prepare_knowledge_publication
from cayu.knowledge.records import (
    KNOWLEDGE_BASIS_REQUIRED_NOTE,
    MAX_KNOWLEDGE_BASIS_ITEMS,
    KnowledgeActorType,
    KnowledgeBasisItem,
    KnowledgeChunk,
    KnowledgeConfirmer,
    KnowledgeEntry,
    KnowledgeStatus,
    current_knowledge_validity,
    knowledge_entry_payload_bytes,
)
from cayu.knowledge.search import KnowledgeListQuery
from cayu.messages import Message, ToolResultPart
from cayu.providers import ModelStreamEvent
from cayu.sessions.outcomes import run_to_completion
from cayu.sessions.records import SessionStatus
from cayu.sessions.requests import RunRequest
from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest
from cayu.storage.memory import InMemoryKnowledgeStore, KnowledgeAccessScope
from cayu.tools.base import ToolContext, ToolSpec
from cayu.tools.knowledge import (
    KNOWLEDGE_UNRECHECKABLE_NOTE,
    ReadKnowledgeTool,
    RememberKnowledgePolicy,
    RememberKnowledgeTool,
    SearchKnowledgeTool,
)
from cayu.tools.policy import (
    EveryCallRule,
    ParameterConstrainedToolPolicy,
    ToolPolicyDecision,
)
from cayu.tools.user_input import UserInputTool

_SCOPE = KnowledgeAccessScope.privileged()
_AT = datetime(2026, 3, 1, tzinfo=UTC)


def _context(store: InMemoryKnowledgeStore) -> ToolContext:
    return ToolContext(
        session_id="session_1",
        agent_name="assistant",
        environment_name="local",
        workspace_id="workspace_1",
        knowledge_store=store,
    )


def test_unset_validity_fields_leave_serialized_entries_unchanged() -> None:
    entry = KnowledgeEntry(id="entry", text="Text.", created_at=_AT, updated_at=_AT)
    dumped = entry.model_dump(mode="json")
    assert not {"basis", "valid_until", "last_confirmed_at"} & set(dumped)
    with_basis = entry.model_copy(
        update={
            "basis": [KnowledgeBasisItem(kind="file", reference="a.py", observed_at=_AT)],
            "valid_until": _AT,
        }
    )
    # The payload size leaves them out, so a read limit means the same in every binary.
    assert knowledge_entry_payload_bytes(with_basis) == knowledge_entry_payload_bytes(entry)
    # Digests over the entry (publication requests among them) see the fields only when set.
    *_, without = prepare_knowledge_publication(
        entry, [_chunk(entry)], operation_id="operation", expected_revision=None
    )
    *_, with_fields = prepare_knowledge_publication(
        with_basis, [_chunk(with_basis)], operation_id="operation", expected_revision=None
    )
    assert without != with_fields


def _chunk(entry: KnowledgeEntry) -> KnowledgeChunk:
    return KnowledgeChunk(
        id=f"{entry.id}:r1:0", entry_id=entry.id, entry_revision=1, chunk_index=0, text=entry.text
    )


def test_basis_is_bounded_and_unique() -> None:
    item = {"kind": "file", "reference": "a.py", "observed_at": _AT}
    with pytest.raises(ValueError, match="more than once"):
        KnowledgeEntry(id="e", text="t", basis=[item, item])
    with pytest.raises(ValueError, match="at most"):
        KnowledgeEntry(
            id="e",
            text="t",
            basis=[
                {"kind": "file", "reference": f"{index}.py", "observed_at": _AT}
                for index in range(MAX_KNOWLEDGE_BASIS_ITEMS + 1)
            ],
        )
    with pytest.raises(ValueError, match="timezone-aware"):
        KnowledgeEntry(id="e", text="t", valid_until=datetime(2026, 1, 1))
    with pytest.raises(ValueError):
        KnowledgeBasisItem(kind="file", reference="x" * 3000, observed_at=_AT)


def test_index_request_writes_basis_and_dates() -> None:
    async def run():
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        result = await KnowledgeIndexer(store).index_text(
            KnowledgeIndexRequest(
                entry_id="rule",
                text="Orders over 500 ship free on the standard plan.",
                basis=[
                    {"kind": "reference_row", "reference": "plans/standard", "observed_at": _AT}
                ],
                valid_until=_AT + timedelta(days=30),
                last_confirmed_at=_AT,
            )
        )
        return result, await store.get_entry("rule")

    result, stored = asyncio.run(run())
    assert result.written
    assert stored is not None
    assert [item.reference for item in stored.basis] == ["plans/standard"]
    assert stored.valid_until == _AT + timedelta(days=30)
    assert stored.last_confirmed_at == _AT
    assert current_knowledge_validity(stored).recheckable


def test_remember_knowledge_records_basis_and_valid_until() -> None:
    async def run():
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        result = await RememberKnowledgeTool().run(
            _context(store),
            {
                "text": "Invoices are finalized once, by finalize_invoice.",
                "basis": [
                    {
                        "kind": "file",
                        "reference": "src/billing/invoice.py",
                        "fingerprint": "3f2a9c1d",
                    },
                    {"kind": "symbol", "reference": "src/billing/invoice.py::finalize_invoice"},
                ],
                "valid_until": "2026-12-31T00:00:00+00:00",
            },
        )
        assert result.structured is not None, result.content
        entry_id = result.structured["entry"]["entry_id"]
        return await store.get_entry(entry_id)

    entry = asyncio.run(run())
    assert entry is not None
    assert [(item.kind, item.fingerprint) for item in entry.basis] == [
        ("file", "3f2a9c1d"),
        ("symbol", None),
    ]
    # The tool dates every item itself: when the note was written.
    assert [item.observed_at for item in entry.basis] == [entry.updated_at] * 2
    assert entry.valid_until == datetime(2026, 12, 31, tzinfo=UTC)


@pytest.mark.parametrize("field", ["expires_at", "valid_until", "last_confirmed_at"])
def test_a_date_past_the_calendar_in_utc_is_refused(field) -> None:
    hours = timedelta(hours=5)
    for edge in (
        datetime(9999, 12, 31, 23, 59, 59, tzinfo=timezone(-hours)),
        datetime(1, 1, 1, tzinfo=timezone(hours)),
    ):
        with pytest.raises(ValueError, match=f"`{field}` is out of range"):
            KnowledgeIndexRequest(text="t", **{field: edge})
        with pytest.raises(ValueError, match=f"`{field}` is out of range"):
            KnowledgeEntry(id="e", text="t", **{field: edge})


def _remember_until(until: object):
    """The result of remembering a fact with that end date, and the dates then stored."""

    async def run():
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        result = await RememberKnowledgeTool().run(
            _context(store), {"text": "Overflow fact.", "valid_until": until}
        )
        listed = await store.list_entries(KnowledgeListQuery(statuses=list(KnowledgeStatus)))
        return result, [item.entry.valid_until for item in listed.entries]

    return asyncio.run(run())


@pytest.mark.parametrize(
    "until",
    ["9999-12-31T23:59:59-05:00", "0001-01-01T00:00:00+05:00"],
    ids=["last", "first"],
)
def test_remember_knowledge_refuses_a_date_past_the_calendar(until) -> None:
    refused, held = _remember_until(until)
    assert (refused.is_error, held) == (True, [])
    assert "Tool argument `valid_until` is out of range" in refused.content


@pytest.mark.parametrize(
    "until",
    [
        "20260630120000Z",
        "20260630101500Z",
        "202606301200Z",
        "20260630120000+0000",
        "2026-06-30120000Z",
        "2026-06-30T00:00:00Z\x00junk",
        "20260630T13000Z",
        "20260630T100Z",
        "20260630T1015305Z",
    ],
    ids=["seconds", "quarter", "minutes", "offset", "extended", "nul", "five", "three", "seven"],
)
def test_remember_knowledge_refuses_a_date_it_would_misread(until) -> None:
    refused, held = _remember_until(until)
    assert (refused.is_error, held) == (True, [])
    assert "Tool argument `valid_until` must be an ISO 8601 date-time." in refused.content


def test_remember_knowledge_still_reads_every_other_date_as_before() -> None:
    for until, stored in {
        "20270630T130000Z": datetime(2027, 6, 30, 13, tzinfo=UTC),
        "20270630T1300Z": datetime(2027, 6, 30, 13, tzinfo=UTC),
        "20270630T130000125Z": datetime(2027, 6, 30, 13, 0, 0, 125000, tzinfo=UTC),
        "2027-06-30T12:00:00+02": datetime(2027, 6, 30, 10, tzinfo=UTC),
    }.items():
        result, held = _remember_until(until)
        assert not result.is_error, result.content
        assert held == [stored]
    for until, said in (
        ("20270630", "must include a timezone"),
        (20270630, "must be a date-time string"),
    ):
        refused, held = _remember_until(until)
        assert (refused.is_error, held) == (True, [])
        assert f"Tool argument `valid_until` {said}" in refused.content


def test_remember_knowledge_can_require_a_basis() -> None:
    async def run():
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        tool = RememberKnowledgeTool(policy=RememberKnowledgePolicy(require_basis=True))
        refused = await tool.run(_context(store), {"text": "A fact with nothing behind it."})
        accepted = await tool.run(
            _context(store),
            {
                "text": "A fact checked against a document.",
                "basis": [{"kind": "document", "reference": "https://example.com/terms"}],
            },
        )
        return refused, accepted

    refused, accepted = asyncio.run(run())
    assert refused.is_error and KNOWLEDGE_BASIS_REQUIRED_NOTE in refused.content
    assert not accepted.is_error
    assert RememberKnowledgePolicy().require_basis is False


def test_remember_knowledge_refuses_basis_with_same_as() -> None:
    async def run():
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        return await RememberKnowledgeTool().run(
            _context(store),
            {
                "text": "Same.",
                "same_as": "other",
                "basis": [{"kind": "file", "reference": "a.py"}],
            },
        )

    result = asyncio.run(run())
    assert result.is_error and "same_as" in result.content


async def _store_with_two_entries() -> InMemoryKnowledgeStore:
    store = InMemoryKnowledgeStore(access_scope=_SCOPE)
    indexer = KnowledgeIndexer(store)
    await indexer.index_text(
        KnowledgeIndexRequest(
            entry_id="checked",
            text="Refunds settle in five business days.",
            basis=[
                {
                    "kind": "api_record",
                    "reference": "payments/refund-policy",
                    "fingerprint": "etag-7",
                    "observed_at": _AT,
                }
            ],
            valid_until=_AT + timedelta(days=90),
        )
    )
    await indexer.index_text(
        KnowledgeIndexRequest(entry_id="unchecked", text="Refunds need a receipt.")
    )
    return store


def test_read_knowledge_shows_basis_and_latest_confirmation() -> None:
    async def run():
        store = await _store_with_two_entries()
        confirmed = _AT + timedelta(days=1)
        await store.confirm_entry(
            "checked",
            expected_revision=1,
            confirmed_at=confirmed,
            confirmed_by=KnowledgeConfirmer(
                type=KnowledgeActorType.USER, identity="local:catalog-owner"
            ),
            basis=[
                KnowledgeBasisItem(
                    kind="api_record",
                    reference="payments/refund-policy",
                    fingerprint="etag-8",
                    observed_at=confirmed,
                )
            ],
        )
        checked = await ReadKnowledgeTool().run(_context(store), {"entry_id": "checked"})
        plain = await ReadKnowledgeTool().run(_context(store), {"entry_id": "unchecked"})
        marked = await ReadKnowledgeTool(mark_unrecheckable=True).run(
            _context(store), {"entry_id": "unchecked"}
        )
        return checked, plain, marked

    checked, plain, marked = asyncio.run(run())
    assert checked.structured is not None
    validity = checked.structured["validity"]
    assert validity["recheckable"] is True
    assert validity["basis"][0]["fingerprint"] == "etag-8"
    assert validity["last_confirmed_at"] == (_AT + timedelta(days=1)).isoformat()
    assert "Rests on:" in checked.content and "api_record payments/refund-policy" in checked.content
    # The model is told when it was confirmed, never by whom.
    assert "Last confirmed" in checked.content
    assert "last_confirmed_by" not in validity
    assert "catalog-owner" not in checked.content and "catalog-owner" not in str(checked.structured)
    # Off by default: an entry without a basis reads as before.
    assert plain.structured is not None and "validity" not in plain.structured
    assert KNOWLEDGE_UNRECHECKABLE_NOTE not in plain.content
    assert marked.structured is not None
    assert marked.structured["validity"]["recheckable"] is False
    assert KNOWLEDGE_UNRECHECKABLE_NOTE in marked.content


def test_search_knowledge_marks_unrecheckable_hits_when_asked() -> None:
    async def run():
        store = await _store_with_two_entries()
        plain = await SearchKnowledgeTool().run(_context(store), {"query": "refunds"})
        marked = await SearchKnowledgeTool(mark_unrecheckable=True).run(
            _context(store), {"query": "refunds"}
        )
        return plain, marked

    plain, marked = asyncio.run(run())
    assert plain.structured is not None
    assert all("recheckable" not in hit for hit in plain.structured["hits"])
    assert KNOWLEDGE_UNRECHECKABLE_NOTE not in plain.content
    assert marked.structured is not None
    assert {hit["entry_id"]: hit["recheckable"] for hit in marked.structured["hits"]} == {
        "checked": True,
        "unchecked": False,
    }
    assert KNOWLEDGE_UNRECHECKABLE_NOTE in marked.content and "unchecked" in marked.content


def test_reindexing_the_same_sources_confirms_instead_of_revising() -> None:
    def request(observed_at: datetime, fingerprint: str = "v1") -> KnowledgeIndexRequest:
        return KnowledgeIndexRequest(
            entry_id="terms",
            text="Refunds are accepted within 30 days.",
            basis=[
                {
                    "kind": "document",
                    "reference": "https://example.com/terms",
                    "fingerprint": fingerprint,
                    "observed_at": observed_at,
                }
            ],
            valid_until=_AT + timedelta(days=90),
        )

    async def run():
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        indexer = KnowledgeIndexer(store)
        await indexer.index_text(request(_AT))
        # The same document read again a day later: no new revision, a confirmation.
        unchanged = await indexer.index_text(request(_AT + timedelta(days=1)))
        # A retry of that run is unchanged too, and leaves the confirmation as it was.
        retried = await indexer.index_text(request(_AT + timedelta(days=1)))
        assert retried.unchanged and retried.entry.revision == 1
        confirmation = await store.read_confirmation("terms")
        # Another version of the document is a change.
        changed = await indexer.index_text(request(_AT + timedelta(days=2), "v2"))
        return unchanged, confirmation, changed, await store.get_entry("terms")

    unchanged, confirmation, changed, entry = asyncio.run(run())
    assert unchanged.unchanged and not unchanged.written
    assert unchanged.entry.revision == 1
    assert confirmation is not None
    assert confirmation.basis[0].observed_at == _AT + timedelta(days=1)
    # A re-index names no one unless the application says who.
    assert confirmation.confirmed_by is None
    assert changed.written
    assert entry is not None and entry.revision == 2
    assert entry.basis[0].fingerprint == "v2"


def test_a_flagged_entry_with_a_basis_shows_both() -> None:
    from cayu.knowledge.flags import raise_knowledge_flag
    from cayu.knowledge.records import KnowledgeRevisionRef
    from cayu.notices import InMemoryNoticeStore

    async def run():
        store = await _store_with_two_entries()
        notices = InMemoryNoticeStore()
        await raise_knowledge_flag(
            notices,
            KnowledgeRevisionRef(entry_id="checked", revision=1),
            "policy_changed",
            "The refund policy changed",
            text="The payments API reports another refund policy.",
        )
        searched = await SearchKnowledgeTool(flags=notices, mark_unrecheckable=True).run(
            _context(store), {"query": "refunds"}
        )
        read = await ReadKnowledgeTool(flags=notices, mark_unrecheckable=True).run(
            _context(store), {"entry_id": "checked"}
        )
        return searched, read

    searched, read = asyncio.run(run())
    hits = {hit["entry_id"]: hit for hit in searched.structured["hits"]}
    assert [flag["reason"] for flag in hits["checked"]["flags"]] == ["policy_changed"]
    assert hits["checked"]["recheckable"] is True
    assert hits["unchecked"]["recheckable"] is False
    assert "May be out of date: The refund policy changed" in searched.content
    assert KNOWLEDGE_UNRECHECKABLE_NOTE in searched.content

    assert [flag["reason"] for flag in read.structured["flags"]] == ["policy_changed"]
    assert read.structured["validity"]["recheckable"] is True
    assert read.structured["validity"]["basis"][0]["reference"] == "payments/refund-policy"
    assert "Rests on:" in read.content
    assert "May be out of date: The refund policy changed" in read.content


def test_remember_knowledge_takes_no_observation_time_from_the_model() -> None:
    """A model-chosen time, such as one in the future, would outrank every real recheck."""

    async def run():
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        return await RememberKnowledgeTool().run(
            _context(store),
            {
                "text": "Invoices are finalized once.",
                "basis": [
                    {
                        "kind": "file",
                        "reference": "src/billing/invoice.py",
                        "fingerprint": "planted",
                        "observed_at": "9999-01-01T00:00:00Z",
                    }
                ],
            },
        )

    result = asyncio.run(run())
    assert result.is_error and "observed_at" in result.content
    schema = RememberKnowledgeTool().spec.input_schema
    assert "observed_at" not in schema["properties"]["basis"]["items"]["properties"]


def test_a_planted_future_observation_cannot_pin_a_fingerprint() -> None:
    """The reproduction: a future observation would outrank every later real recheck."""

    async def run():
        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        entry = KnowledgeEntry(
            id="pinned",
            text="Invoices are finalized once.",
            basis=[{"kind": "file", "reference": "a.py", "fingerprint": "v1", "observed_at": _AT}],
        )
        await store.create_entry(entry, chunks=[_chunk(entry)])
        with pytest.raises(ValueError, match="future"):
            await store.confirm_entry(
                "pinned",
                expected_revision=1,
                basis=[
                    KnowledgeBasisItem(
                        kind="file",
                        reference="a.py",
                        fingerprint="v2-planted",
                        observed_at=datetime(9999, 1, 1, tzinfo=UTC),
                    )
                ],
            )
        real = await store.confirm_entry(
            "pinned",
            expected_revision=1,
            basis=[
                KnowledgeBasisItem(
                    kind="file",
                    reference="a.py",
                    fingerprint="v3-real",
                    observed_at=datetime.now(UTC),
                )
            ],
        )
        return real

    real = asyncio.run(run())
    assert [item.fingerprint for item in real.basis] == ["v3-real"]


def test_the_indexer_refuses_times_from_the_future() -> None:
    future = datetime.now(UTC) + timedelta(days=1)
    item = {"kind": "document", "reference": "https://example.com/terms", "observed_at": future}
    with pytest.raises(ValueError, match="future"):
        KnowledgeIndexRequest(entry_id="terms", text="Refunds within 30 days.", basis=[item])
    with pytest.raises(ValueError, match="future"):
        KnowledgeIndexRequest(
            entry_id="terms", text="Refunds within 30 days.", last_confirmed_at=future
        )
    # `valid_until` is the one that may be ahead.
    KnowledgeIndexRequest(entry_id="terms", text="Refunds within 30 days.", valid_until=future)


@pytest.mark.parametrize(
    ("arguments", "asks"),
    [
        ({"text": "Refunds settle in five days."}, False),
        ({"text": "Refunds settle in five days.", "basis": []}, False),
        (
            {
                "text": "Refunds settle in five days.",
                "basis": [{"kind": "document", "reference": "https://example.com/terms"}],
            },
            True,
        ),
        # Corroboration writes no new note, so it needs no basis and is asked about as usual.
        ({"text": "Refunds settle in five days.", "same_as": "refunds"}, True),
    ],
)
def test_a_note_without_its_required_basis_is_refused_before_anyone_is_asked(
    arguments: dict, asks: bool
) -> None:
    async def run():
        app = CayuApp(enable_logging=False)
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(
                        id="note", name="remember_knowledge", arguments=arguments
                    ),
                    ModelStreamEvent.completed(),
                ],
                [ModelStreamEvent.text_delta("Done."), ModelStreamEvent.completed()],
            ]
        )
        app.register_provider(provider, default=True)
        app.register_environment(
            Environment(
                EnvironmentSpec(name="local"),
                knowledge_store=InMemoryKnowledgeStore(access_scope=_SCOPE),
            ),
            default=True,
        )
        app.register_agent(
            AgentSpec(name="assistant", model="model"),
            tools=[RememberKnowledgeTool(policy=RememberKnowledgePolicy(require_basis=True))],
            tool_policy=ParameterConstrainedToolPolicy(
                {"remember_knowledge": (EveryCallRule(),)},
                decision=ToolPolicyDecision.REQUIRE_APPROVAL,
            ),
        )
        outcome = await run_to_completion(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="noting",
                messages=[Message.text("user", "Remember it.")],
            ),
        )
        events = await app.session_store.load_events("noting")
        await app.aclose()
        return outcome, events, provider.requests

    outcome, events, requests = asyncio.run(run())
    asked = [event for event in events if event.type == EventType.TOOL_CALL_APPROVAL_REQUESTED]
    if asks:
        assert outcome.status is SessionStatus.INTERRUPTED
        assert len(asked) == 1 and len(requests) == 1
        return
    # The model sees what is missing on its next step; nobody was asked and nothing ran.
    assert outcome.status is SessionStatus.COMPLETED
    assert asked == [] and len(requests) == 2
    assert EventType.TOOL_CALL_STARTED not in {event.type for event in events}
    [answered] = [
        part
        for message in requests[1].messages
        for part in message.content
        if isinstance(part, ToolResultPart)
    ]
    assert answered.is_error
    assert "`basis` is missing" in answered.content
    assert KNOWLEDGE_BASIS_REQUIRED_NOTE in answered.content


@pytest.mark.parametrize("pause", ["approval", "question"])
def test_a_note_refused_beside_a_paused_call_still_says_what_is_missing(pause: str) -> None:
    valid = {"text": "A.", "basis": [{"kind": "document", "reference": "terms"}]}
    paused = (
        ModelStreamEvent.tool_call(id="pauses", name="remember_knowledge", arguments=valid)
        if pause == "approval"
        else ModelStreamEvent.tool_call(id="pauses", name="ask_user", arguments={"question": "?"})
    )

    async def run():
        app = CayuApp(enable_logging=False)
        provider = ScriptedModelProvider(
            [
                [
                    paused,
                    ModelStreamEvent.tool_call(
                        id="refused", name="remember_knowledge", arguments={"text": "B."}
                    ),
                    ModelStreamEvent.completed(),
                ],
                [ModelStreamEvent.text_delta("Done."), ModelStreamEvent.completed()],
            ]
        )
        app.register_provider(provider, default=True)
        app.register_environment(
            Environment(
                EnvironmentSpec(name="local"),
                knowledge_store=InMemoryKnowledgeStore(access_scope=_SCOPE),
            ),
            default=True,
        )
        app.register_agent(
            AgentSpec(name="assistant", model="model"),
            tools=[
                RememberKnowledgeTool(policy=RememberKnowledgePolicy(require_basis=True)),
                UserInputTool(),
            ],
            tool_policy=ParameterConstrainedToolPolicy(
                {"remember_knowledge": (EveryCallRule(),)},
                decision=ToolPolicyDecision.REQUIRE_APPROVAL,
            ),
        )
        await run_to_completion(
            app,
            RunRequest(
                agent_name="assistant",
                session_id="noting",
                messages=[Message.text("user", "Remember both.")],
            ),
        )
        events = await app.session_store.load_events("noting")
        if pause == "approval":
            [asked] = [e for e in events if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED]
            resumed = app.resolve_tool_approval(
                ToolApprovalRequest(
                    session_id="noting",
                    approval_id=asked.payload["approval_id"],
                    tool_round_id=asked.payload["tool_round_id"],
                    tool_call_id="pauses",
                    decision=ToolApprovalDecision.APPROVE,
                )
            )
        else:
            [asked] = [e for e in events if e.type == EventType.SESSION_AWAITING_USER_INPUT]
            resumed = app.resolve_user_input(
                UserInputResponse(
                    session_id="noting", input_id=asked.payload["input_id"], answer="Yes."
                )
            )
        async for _event in resumed:
            pass
        await app.aclose()
        return provider.requests

    requests = asyncio.run(run())
    assert len(requests) == 2
    answers = {
        part.tool_call_id: part
        for message in requests[1].messages
        for part in message.content
        if isinstance(part, ToolResultPart)
    }
    assert not answers["pauses"].is_error
    assert answers["refused"].is_error
    assert "`basis` is missing" in answers["refused"].content


def test_a_schema_of_the_applications_own_may_leave_the_basis_out() -> None:
    spec = RememberKnowledgeTool.spec.model_dump()
    del spec["input_schema"]["properties"]["basis"]
    tool = RememberKnowledgeTool(
        spec=ToolSpec(**spec), policy=RememberKnowledgePolicy(require_basis=True)
    )
    assert "basis" not in tool.schema["properties"]
    assert tool._argument_error({"text": "A fact.", "same_as": "entry"}) is None


def test_only_a_tool_that_requires_a_basis_says_so_in_its_schema() -> None:
    def described(**policy) -> str:
        tool = RememberKnowledgeTool(policy=RememberKnowledgePolicy(**policy))
        return tool.schema["properties"]["basis"]["description"]

    assert "Required for new knowledge" in described(require_basis=True)
    assert "Required" not in described()
    assert RememberKnowledgeTool()._argument_error({"text": "A fact."}) is None

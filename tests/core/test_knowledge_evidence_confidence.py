"""``remember_knowledge`` records what a note's evidence is and how sure it lets a model be."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from tests.core.test_knowledge_activation_validity import (
    knowledge,  # noqa: F401 - the three stores
)

from cayu.cli import main
from cayu.knowledge._flag_settlement import revise_knowledge_entry
from cayu.knowledge.activation_contracts import (
    KnowledgeActivationDecision,
    KnowledgeActivationRequest,
    KnowledgeGovernanceConfig,
    KnowledgeGovernanceMode,
)
from cayu.knowledge.evidence_confidence import EvidenceConfidence, requested_confidence
from cayu.knowledge.records import KnowledgeEntry, KnowledgeStatus
from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest
from cayu.storage.knowledge_review import KnowledgeReviewWorkflow
from cayu.storage.knowledge_sqlite import SQLiteKnowledgeStore
from cayu.storage.memory import InMemoryKnowledgeStore, KnowledgeAccessScope
from cayu.tools.base import ToolContext
from cayu.tools.knowledge import ReadKnowledgeTool, RememberKnowledgePolicy, RememberKnowledgeTool

pytestmark = pytest.mark.anyio

_SCOPE = KnowledgeAccessScope.privileged()
_RULE = EvidenceConfidence(levels=(0.3, 0.6, 0.9), contradicted=0.5)
_PAGE = {"kind": "page", "reference": "returns.md", "fingerprint": "v1"}


def _tool(**options: Any) -> RememberKnowledgeTool:
    policy = RememberKnowledgePolicy(evidence_confidence=_RULE, **options.pop("policy", {}))
    return RememberKnowledgeTool(policy=policy, **options)


def _context(store: Any, *, scope: KnowledgeAccessScope = _SCOPE, key: str | None = None):
    return ToolContext(
        session_id="session",
        agent_name="assistant",
        knowledge_store=store,
        knowledge_access_scope=scope,
        idempotency_key=key,
    )


async def _remember(store: Any, tool: Any, text: str = "A lesson.", **options: Any) -> Any:
    context = {name: options.pop(name) for name in ("scope", "key") if name in options}
    return await tool.run(_context(store, **context), {"text": text, **options})


async def _kept(store: Any, *ids: str, **fields: Any) -> None:
    for entry_id in ids:
        await store.create_entry(
            KnowledgeEntry(id=entry_id, text=f"Seen in {entry_id}.", **fields),
            access_scope=_SCOPE,
        )


def _entry(entry_id: str, revision: int = 1) -> dict[str, Any]:
    return {"entry_id": entry_id, "revision": revision}


async def _stored(store: Any, result: Any) -> tuple[KnowledgeEntry, list[tuple[Any, ...]]]:
    assert result.structured["written"] is True, result.structured
    entry = await store.get_entry(result.structured["entry"]["entry_id"], access_scope=_SCOPE)
    found = await store.read_evidence(
        entry.id, revision=entry.revision, access_scope=_SCOPE, max_records=100, max_bytes=100_000
    )
    records = [
        (item.role.value, item.source_type, item.source_id or item.source_uri, item.source_revision)
        for item in found.evidence
    ]
    return entry, sorted(records)


@pytest.mark.store_semantics
async def test_a_confidence_is_lowered_to_what_its_evidence_supports(knowledge) -> None:  # noqa: F811
    await _kept(knowledge, "one", "two", "three")
    await _kept(knowledge, "waiting", status=KnowledgeStatus.PENDING)
    cases: list[tuple[dict[str, Any], float]] = [
        ({}, 0.3),
        ({"supporting": [_entry("one")]}, 0.6),
        ({"supporting": [_entry("one"), _entry("two")]}, 0.9),
        ({"supporting": [_entry("one"), _entry("two"), _entry("three")]}, 0.9),
        ({"supporting": [_entry("one"), _entry("two")], "contradicting": [_PAGE]}, 0.5),
        ({"contradicting": [_entry("one")]}, 0.3),
        # What nobody kept, and what the model only names, support nothing.
        ({"supporting": [_entry("waiting"), _PAGE]}, 0.3),
    ]
    records: list[tuple[Any, ...]] = []
    for index, (cited, highest) in enumerate(cases):
        result = await _remember(knowledge, _tool(), f"Lesson {index}.", confidence=0.95, **cited)
        entry, records = await _stored(knowledge, result)
        assert entry.confidence == highest, cited
        assert requested_confidence(entry) == 0.95
        assert f"recorded as {highest:g}, not 0.95" in result.content
        assert result.structured["confidence"]["requested"] == 0.95
        assert len(records) == sum(len(side) for side in cited.values())
    assert records == [
        ("supporting", "knowledge_revision", "waiting", "1"),
        ("supporting", "page", "returns.md", "v1"),
    ]
    # One that its evidence supports is stored as it was given.
    result = await _remember(knowledge, _tool(), "Modest.", confidence=0.2)
    entry, _ = await _stored(knowledge, result)
    assert entry.confidence == requested_confidence(entry) == 0.2
    assert "confidence" not in result.structured


async def test_without_the_option_a_model_gives_no_confidence() -> None:
    store = InMemoryKnowledgeStore()
    await _kept(store, "one")
    tool = RememberKnowledgeTool()
    assert "confidence" not in tool.spec.input_schema["properties"]
    assert "confidence" in _tool().spec.input_schema["properties"]
    result = await _remember(store, tool, confidence=1, contradicting=[_entry("one")])
    entry, records = await _stored(store, result)
    assert entry.confidence is None and "cayu:confidence" not in entry.metadata
    assert records == [("contradicting", "knowledge_revision", "one", "1")]


async def test_an_entry_supports_a_note_only_at_its_current_revision() -> None:
    store = InMemoryKnowledgeStore()
    await _kept(store, "one")
    current = await store.get_entry("one", access_scope=_SCOPE)
    await store.append_entry_revision(
        current.model_copy(update={"text": "Seen otherwise.", "revision": 2}),
        expected_revision=1,
        access_scope=_SCOPE,
    )
    old = await _remember(store, _tool(), "Old.", confidence=1, supporting=[_entry("one", 1)])
    new = await _remember(store, _tool(), "New.", confidence=1, supporting=[_entry("one", 2)])
    assert (await _stored(store, old))[0].confidence == 0.3
    assert (await _stored(store, new))[0].confidence == 0.6


async def test_the_application_says_which_entries_count() -> None:
    store = InMemoryKnowledgeStore()
    await _kept(store, "one", metadata={"confirmed": True})
    await _kept(store, "two")
    asked: list[str] = []

    async def confirmed(entry: KnowledgeEntry) -> bool:
        asked.append(entry.id)
        return entry.metadata.get("confirmed") is True

    both = [_entry("one"), _entry("two")]
    result = await _remember(
        store, _tool(counts_as_evidence=confirmed), confidence=1, supporting=both
    )
    assert (await _stored(store, result))[0].confidence == 0.6
    assert asked == ["one", "two"]
    unweighed = await _remember(store, _tool(counts_as_evidence=confirmed), "No.", supporting=both)
    assert (await _stored(store, unweighed))[0].confidence is None and len(asked) == 2

    for broken in (lambda entry: 1 / 0, lambda entry: "yes"):
        failed = await _remember(
            store, _tool(counts_as_evidence=broken), "Other.", confidence=1, supporting=both
        )
        assert failed.is_error and failed.structured["outcome"] == "cited_evidence_check_failed"
    with pytest.raises(ValueError, match="evidence_confidence"):
        RememberKnowledgeTool(counts_as_evidence=confirmed)


async def test_an_entry_revised_while_the_application_decides_does_not_count() -> None:
    store = InMemoryKnowledgeStore()
    await _kept(store, "one", "two", "three")

    async def meanwhile(entry: KnowledgeEntry) -> bool:
        # The entry asked about before this one changes while the test runs.
        if entry.id == "two":
            one = await store.get_entry("one", access_scope=_SCOPE)
            await store.append_entry_revision(
                one.model_copy(update={"text": "Seen otherwise.", "revision": 2}),
                expected_revision=1,
                access_scope=_SCOPE,
            )
        if entry.id == "three":
            await _to(store, entry, KnowledgeStatus.ARCHIVED)
        return True

    tool = _tool(counts_as_evidence=meanwhile)
    cited = [_entry("one"), _entry("two"), _entry("three")]
    entry, records = await _stored(
        store, await _remember(store, tool, confidence=1, supporting=cited)
    )
    assert entry.confidence == 0.6
    assert entry.metadata["cayu:confidence"]["supporting"] == 1
    assert len(records) == 3


async def _to(store: Any, entry: KnowledgeEntry, status: KnowledgeStatus) -> None:
    await store.transition_entry_status(
        entry.id,
        expected_revision=entry.revision,
        from_status=entry.status,
        to_status=status,
        access_scope=_SCOPE,
    )


async def _archive_and_restore(store: Any, entry: KnowledgeEntry) -> None:
    await _to(store, entry, KnowledgeStatus.ARCHIVED)
    archived = await store.get_entry(entry.id, access_scope=_SCOPE)
    await _to(store, archived, KnowledgeStatus.ACTIVE)


async def _another_session(store: Any, entry: KnowledgeEntry) -> None:
    context = ToolContext(
        session_id="other",
        agent_name="assistant",
        knowledge_store=store,
        knowledge_access_scope=_SCOPE,
    )
    tool = _tool(policy={"corroborate_kept": True})
    result = await tool.run(context, {"text": entry.text, "same_as": entry.id})
    assert not result.is_error, result.structured


async def _index_again(store: Any, entry: KnowledgeEntry) -> None:
    indexer = KnowledgeIndexer(store, access_scope=_SCOPE)
    await indexer.index_text(KnowledgeIndexRequest(text="Rebuilt.", entry_id=entry.id))


def _revise(**edit: Any) -> Any:
    async def revise(store: Any, entry: KnowledgeEntry) -> None:
        await revise_knowledge_entry(
            store, entry, expected_revision=entry.revision, by="ada", access_scope=_SCOPE, **edit
        )

    return revise


@pytest.mark.store_semantics
@pytest.mark.parametrize(
    ("change", "kept"),
    [
        # The text is rebuilt, and has none of the evidence.
        pytest.param(_revise(text="The opposite."), False, id="new text"),
        pytest.param(
            _revise(text="The opposite.", correction={"entry_id": "p"}), False, id="correction"
        ),
        pytest.param(
            _revise(text="A lesson.", title="Named", correction={"entry_id": "p"}),
            False,
            id="correction of the title",
        ),
        pytest.param(_index_again, False, id="indexed again"),
        # The text stands, and its evidence with it.
        pytest.param(_revise(title="Named"), True, id="new title"),
        pytest.param(_revise(text="A lesson.", title="Named"), True, id="same text, new title"),
        pytest.param(_archive_and_restore, True, id="archived and restored"),
        pytest.param(_another_session, True, id="another session says it too"),
    ],
)
async def test_a_confidence_goes_with_its_evidence(knowledge, change, kept) -> None:  # noqa: F811
    await _kept(knowledge, "one")
    written, _ = await _stored(
        knowledge,
        await _remember(knowledge, _tool(), confidence=0.95, supporting=[_entry("one")]),
    )
    await KnowledgeReviewWorkflow(knowledge, access_scope=_SCOPE).approve(
        written.id, operation_id="keep", reviewer_identity="ada", reviewer_version="1"
    )
    before = await knowledge.get_entry(written.id, access_scope=_SCOPE)
    # Keeping it changes neither.
    assert (before.revision, before.confidence) == (2, 0.6)

    await change(knowledge, before)
    after = await knowledge.get_entry(written.id, access_scope=_SCOPE)
    assert after.revision > before.revision
    found = await knowledge.read_evidence(
        after.id, revision=after.revision, access_scope=_SCOPE, max_records=100, max_bytes=100_000
    )
    cited = [item for item in found.evidence if item.source_id == "one"]
    recorded = after.metadata.get("cayu:confidence")
    if kept:
        assert after.confidence == 0.6 and len(cited) == 1
        assert recorded == before.metadata["cayu:confidence"]
    else:
        assert after.confidence is None and recorded is None and cited == []
        assert requested_confidence(after) is None


async def test_a_dropped_note_keeps_its_confidence() -> None:
    store = InMemoryKnowledgeStore()
    written, _ = await _stored(store, await _remember(store, _tool(), confidence=0.95))
    await KnowledgeReviewWorkflow(store, access_scope=_SCOPE).reject(
        written.id,
        expected_revision=1,
        operation_id="drop",
        reviewer_identity="ada",
        reviewer_version="1",
    )
    dropped = await store.get_entry(written.id, access_scope=_SCOPE)
    assert dropped.status is KnowledgeStatus.ARCHIVED
    assert (dropped.confidence, requested_confidence(dropped)) == (0.3, 0.95)


async def test_a_confidence_that_the_application_set_carries_over_to_new_text() -> None:
    store = InMemoryKnowledgeStore()
    await _kept(store, "one", confidence=0.7)
    entry = await store.get_entry("one", access_scope=_SCOPE)
    await _revise(text="Seen otherwise.")(store, entry)
    assert (await store.get_entry("one", access_scope=_SCOPE)).confidence == 0.7


async def test_an_entry_that_the_session_cannot_read_is_not_told_from_none() -> None:
    store = InMemoryKnowledgeStore()
    await _kept(store, "hidden", namespace="private")
    scope = KnowledgeAccessScope(allowed_namespaces=["global"])
    answers: list[str] = []
    for side in ("supporting", "contradicting"):
        for cited in (_entry("hidden"), _entry("absent")):
            result = await _remember(store, _tool(), scope=scope, confidence=1, **{side: [cited]})
            assert result.structured["refused"] == "cited_entry"
            assert result.structured["written"] is False
            answers.append(result.content.replace(cited["entry_id"], "ID"))
    assert answers == answers[:1] * 4


@pytest.mark.store_semantics
async def test_a_repeated_call_is_the_same_note_whatever_changed_since(knowledge) -> None:  # noqa: F811
    await _kept(knowledge, "one")
    call = {"confidence": 0.95, "supporting": [_entry("one")], "contradicting": [_PAGE]}
    first = await _remember(knowledge, _tool(), key="call", **call)
    entry, records = await _stored(knowledge, first)
    assert entry.confidence == 0.5 and len(records) == 2
    cited = await knowledge.get_entry("one", access_scope=_SCOPE)
    await knowledge.append_entry_revision(
        cited.model_copy(update={"text": "Seen otherwise.", "revision": 2}),
        expected_revision=1,
        access_scope=_SCOPE,
    )
    # Another process, where the application has other numbers too.
    other = RememberKnowledgeTool(
        policy=RememberKnowledgePolicy(
            evidence_confidence=EvidenceConfidence(levels=(0.1,), contradicted=0.1)
        )
    )
    again = await _remember(knowledge, other, key="call", **call)
    assert again.structured.get("publication_replayed") is True, again.structured
    assert again.structured["entry"]["entry_id"] == entry.id
    # The first answer may have been lost, so this one says what was lowered too.
    assert "recorded as 0.5, not 0.95" in first.content
    assert "recorded as 0.5, not 0.95" in again.content
    assert again.structured["confidence"] == first.structured["confidence"]
    for changed in ({"confidence": 0.9}, {"contradicting": []}):
        conflict = await _remember(knowledge, _tool(), key="call", **{**call, **changed})
        assert conflict.is_error, conflict.structured


async def test_known_text_never_loses_or_gains_evidence_by_being_repeated() -> None:
    store = InMemoryKnowledgeStore()
    await _kept(store, "one")
    call = {"confidence": 0.95, "contradicting": [_entry("one")]}
    entry, _ = await _stored(store, await _remember(store, _tool(), **call))

    same = await _remember(store, _tool(), **call)
    assert same.structured["already_known"] and "evidence_recorded" not in same.structured
    for other in ({"confidence": 1}, {"supporting": [_PAGE]}):
        told = await _remember(store, _tool(), **other)
        assert told.structured["evidence_recorded"] is False
        assert "NOT recorded" in told.content and "WARNING" not in told.content
    # A new basis would be a new revision, which would leave the evidence behind.
    rests = await _remember(store, _tool(), basis=[{"kind": "page", "reference": "a.md"}])
    assert rests.structured["basis_recorded"] is False
    current = await store.get_entry(entry.id, access_scope=_SCOPE)
    assert current.revision == 1

    # Repeated in full, with the basis it already has: a confirmation, as without evidence.
    basis = [{"kind": "page", "reference": "a.md"}]
    await _stored(store, await _remember(store, _tool(), "Based.", basis=basis, **call))
    again = await _remember(store, _tool(), "Based.", basis=basis, **call)
    assert again.structured["confirmed"] is True, again.structured
    # So is one that leaves the confidence out: it has none to lose.
    without = await _remember(
        store, _tool(), "Based.", basis=basis, contradicting=call["contradicting"]
    )
    assert without.structured["confirmed"] is True, without.structured
    assert "NOT recorded" not in without.content


async def test_a_contradiction_that_is_not_recorded_is_said_loudly() -> None:
    store = InMemoryKnowledgeStore()
    pending, _ = await _stored(store, await _remember(store, _tool(), contradicting=[_PAGE]))
    other = {**_PAGE, "reference": "terms.md"}
    # Only what the entry doesn't have yet is named, by its place in the call.
    told = await _remember(
        store, _tool(), contradicting=[_PAGE, other], supporting=[{**_PAGE, "reference": "b.md"}]
    )
    assert told.structured["contradiction_not_recorded"] == ["contradicting[1]"]
    assert f"speaks against {pending.id} at revision 1" in told.content
    assert "NOTHING of that was recorded" in told.content
    assert "waits for a person's review" in told.content
    assert "flag_knowledge" not in told.content and "terms.md" not in told.content

    await store.transition_entry_status(
        pending.id,
        expected_revision=1,
        from_status=KnowledgeStatus.PENDING,
        to_status=KnowledgeStatus.ACTIVE,
        access_scope=_SCOPE,
    )
    kept = await _remember(store, _tool(), contradicting=[other])
    assert f"speaks against {pending.id} at revision 2" in kept.content
    assert "`flag_knowledge` if you aren't sure" in kept.content


async def test_a_contradiction_is_not_lost_when_another_session_stores_the_note_first() -> None:
    class Raced(InMemoryKnowledgeStore):
        raced = False

        async def publish_entry_revision(self, entry, chunks, **options):
            if not self.raced:
                self.raced = True
                first = await RememberKnowledgeTool().run(
                    ToolContext(
                        session_id="other",
                        agent_name="assistant",
                        knowledge_store=self,
                        knowledge_access_scope=_SCOPE,
                    ),
                    {"text": entry.text},
                )
                assert first.structured["written"] is True
            return await super().publish_entry_revision(entry, chunks, **options)

    result = await _remember(Raced(), _tool(), contradicting=[_PAGE])
    assert result.structured["already_known"] is True, result.structured
    assert result.structured["contradiction_not_recorded"] == ["contradicting[0]"]


async def test_a_reviewer_reads_the_confidence_that_was_asked_for(tmp_path, capsys) -> None:
    path = tmp_path / "cayu.sqlite"
    store = SQLiteKnowledgeStore(path)
    await _kept(store, "one")
    entry, _ = await _stored(
        store,
        await _remember(
            store, _tool(), confidence=0.95, supporting=[_entry("one")], contradicting=[_PAGE]
        ),
    )
    await store.close()
    command = ["knowledge", "show", entry.id, "--sqlite", str(path)]
    assert await asyncio.to_thread(main, command) == 0
    shown = " ".join(capsys.readouterr().out.split())
    assert "confidence 0.5" in shown
    assert "confidence_asked_for 0.95 (at most 0.5 when it was written" in shown
    assert "1 for, 1 against" in shown


async def test_a_note_cannot_cite_itself() -> None:
    store = InMemoryKnowledgeStore()
    entry, _ = await _stored(store, await _remember(store, _tool()))
    await store.transition_entry_status(
        entry.id,
        expected_revision=1,
        from_status=KnowledgeStatus.PENDING,
        to_status=KnowledgeStatus.ARCHIVED,
        access_scope=_SCOPE,
    )
    result = await _remember(store, _tool(), supporting=[_entry(entry.id)])
    assert result.structured["refused"] == "cited_itself"


async def test_the_activation_policy_sees_both_sides_and_the_lowered_confidence() -> None:
    seen: list[KnowledgeActivationRequest] = []

    class Policy:
        async def decide_activation(self, request):
            seen.append(request)
            return KnowledgeActivationDecision(
                request_sha256=request.fingerprint,
                disposition="route_to_review" if request.candidate_contradicting else "activate",
                policy_identity="lessons",
                policy_version="1",
                code="checked",
            )

    governance = KnowledgeGovernanceConfig(
        mode=KnowledgeGovernanceMode.POLICY_AUTOMATIC,
        policy_identity="lessons",
        policy_version="1",
    )
    store = InMemoryKnowledgeStore()
    await _kept(store, "one")
    tool = _tool(policy={"governance": governance}, activation_policy=Policy())
    kept = await _remember(store, tool, "Kept.", confidence=1, supporting=[_entry("one")])
    held = await _remember(
        store, tool, "Held.", confidence=1, supporting=[_entry("one")], contradicting=[_PAGE]
    )
    assert (kept.structured["status"], held.structured["status"]) == ("active", "pending")
    assert [request.candidate_entry.confidence for request in seen] == [0.6, 0.5]
    assert [[item.source_id for item in request.evidence] for request in seen] == [["one"]] * 2
    [against] = seen[1].candidate_contradicting or ()
    assert against.source_uri == "returns.md"
    receipt = await store.load_activation_receipt(seen[1].operation_id, access_scope=_SCOPE)
    assert receipt is not None
    assert receipt.authority.request.candidate_contradicting is None
    assert "candidate_contradicting" not in receipt.authority.request.model_dump()
    entry, _ = await _stored(store, held)
    read = await ReadKnowledgeTool().run(_context(store), {"entry_id": entry.id})
    assert [item["role"] for item in read.structured["evidence"]] == [
        "contradicting",
        "supporting",
    ]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"supporting": [_entry("one")], "contradicting": [_entry("one", 2)]}, "can't both"),
        ({"supporting": [_PAGE, {**_PAGE, "fingerprint": "v2"}]}, "same source again"),
        ({"supporting": [{"entry_id": "one"}]}, "must have `entry_id` and `revision`"),
        ({"supporting": [{**_PAGE, **_entry("one")}]}, "and nothing else"),
        ({"supporting": [{"kind": "page", "reference": "a.md"}]}, "`fingerprint`"),
        ({"contradicting": [{**_PAGE, "kind": "artifact"}]}, "Cayu's own records"),
        ({"contradicting": [{**_PAGE, "reference": "cayu://sessions/x"}]}, "Cayu's own records"),
        ({"confidence": 1.5}, "between 0.0 and 1.0"),
        ({"confidence": True}, "must be a number"),
        ({"same_as": "one", "supporting": [_PAGE]}, "leave them out with `same_as`"),
        ({"same_as": "one", "confidence": 0.5}, "leave them out with `same_as`"),
    ],
)
async def test_arguments_that_mean_nothing_are_refused(arguments, message) -> None:
    store = InMemoryKnowledgeStore()
    await _kept(store, "one")
    result = await _remember(store, _tool(), **arguments)
    assert result.is_error and message in result.content
    if message in {"can't both", "same source again", "Cayu's own records"}:
        # Also before anybody is asked to approve the call.
        assert message in (_tool()._argument_error({"text": "A lesson.", **arguments}) or "")


@pytest.mark.parametrize(
    "rule",
    [
        {"levels": [], "contradicted": 0.1},
        {"levels": [0.5, 0.4], "contradicted": 0.1},
        {"levels": [1.1], "contradicted": 0.1},
        {"levels": [0.5], "contradicted": -0.1},
        {"levels": [0.5]},
    ],
)
async def test_a_rule_states_every_number_itself(rule) -> None:
    with pytest.raises(ValueError):
        EvidenceConfidence(**rule)

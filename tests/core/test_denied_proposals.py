"""A denied proposal is remembered, and found again before proposing the same thing."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta

import pytest

from cayu.approvals import (
    DenialMemory,
    ProposalDenial,
    ResolutionActor,
    ResolutionActorSource,
    ToolCallProposalOutcome,
    ToolCallProposalStatus,
)
from cayu.knowledge.access import agent_knowledge_scope
from cayu.knowledge.records import KnowledgeBasisItem, KnowledgeStatus
from cayu.knowledge.scopes import (
    AgentKnowledgeScope,
    KnowledgeAccessDenied,
    KnowledgeAccessScope,
)
from cayu.storage import InMemoryKnowledgeStore, SQLiteKnowledgeStore

NOW = datetime(2026, 3, 1, 12, tzinfo=UTC)
SCOPE = KnowledgeAccessScope.for_namespace("denials")
ADA = ResolutionActor(subject="ada", source=ResolutionActorSource.HTTP_AUTH)


@pytest.fixture(params=["memory", "sqlite"])
def store_kind(request) -> str:
    return request.param


def _store(kind: str, tmp_path, scope: KnowledgeAccessScope | None):
    if kind == "memory":
        return InMemoryKnowledgeStore(access_scope=scope)
    return SQLiteKnowledgeStore(tmp_path / "knowledge.sqlite", access_scope=scope)


@pytest.fixture
def store(store_kind, tmp_path):
    return _store(store_kind, tmp_path, SCOPE)


def _memory(store, **fields) -> DenialMemory:
    values = {
        "namespace": "denials",
        "kinds": ["duplicate", "fixed", "won't track"],
        "default_kind": "not a bug",
        **fields,
    }
    return DenialMemory(store, **values)


def _denied(session_id: str = "proposal-1", reason: str | None = "No.", **fields):
    values = {
        "session_id": session_id,
        "status": ToolCallProposalStatus.DENIED,
        "tool_name": "file_issue",
        "reason": reason,
        "decided_by": ADA,
        "decided_at": NOW,
        **fields,
    }
    return ToolCallProposalOutcome(**values)


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("duplicate: #12", ("duplicate", "#12")),
        ("Won\N{RIGHT SINGLE QUOTATION MARK}t  Track: noise", ("won't track", "noise")),
        ("Works as designed.", ("not a bug", "Works as designed.")),
        ("see: the docs", ("not a bug", "see: the docs")),
        ("fixed", ("not a bug", "fixed")),
        (None, ("not a bug", "")),
    ],
)
def test_reason_prefix_gives_the_kind(reason, expected) -> None:
    assert _memory(InMemoryKnowledgeStore(access_scope=SCOPE)).read_reason(reason) == expected


def test_denial_is_recorded_once_and_holds_for_the_same_fingerprint(store) -> None:
    async def scenario():
        memory = _memory(store)
        outcome = _denied(reason="duplicate: #12")
        source = KnowledgeBasisItem(kind="file", reference="src/app.py", observed_at=NOW)
        first = await memory.record(
            outcome, subject="app: crash on empty input", fingerprint="sha-1", basis=[source]
        )
        # A redelivered event, or a worker that died before it noted the first write.
        again = await memory.record(
            outcome, subject="app: crash on empty input", fingerprint="sha-1", basis=[source]
        )
        assert first is not None and again == first
        assert await memory.denials_for("app: crash on empty input") == (first,)
        entry = await store.get_entry(first.entry_id)

        same = await memory.standing("app: crash on empty input", fingerprint="sha-1")
        changed = await memory.standing("app: crash on empty input", fingerprint="sha-2")
        other = await memory.standing("app: another crash", fingerprint="sha-1")
        return first, entry, same, changed, other

    first, entry, same, changed, other = asyncio.run(scenario())
    assert (first.kind, first.detail, first.denied_by) == ("duplicate", "#12", ADA)
    assert [item.kind for item in entry.basis] == ["denied_subject", "file"]
    assert same is not None and same.denial == first
    assert same.why == "Denied by ada on 2026-03-01: duplicate: #12"
    assert changed is None and other is None


@pytest.mark.parametrize(
    "fields",
    [
        {"status": ToolCallProposalStatus.CLOSED, "decided_by": None, "decided_at": None},
        {"status": ToolCallProposalStatus.EXPIRED},
        {"status": ToolCallProposalStatus.COMPLETED},
        {"decided_by": ResolutionActor(subject="job", source=ResolutionActorSource.SYSTEM)},
    ],
)
def test_only_a_persons_denial_is_remembered(fields) -> None:
    async def scenario():
        memory = _memory(InMemoryKnowledgeStore(access_scope=SCOPE))
        assert await memory.record(_denied(**fields), subject="crash") is None
        assert await memory.denials_for("crash") == ()

    asyncio.run(scenario())


def test_every_page_is_read_newest_first(store) -> None:
    async def scenario():
        memory = _memory(store)
        for index in range(25):  # More than two of the store's default pages.
            await memory.record(
                _denied(f"proposal-{index}", decided_at=NOW + timedelta(hours=index)),
                subject="crash",
                fingerprint=f"sha-{index}",
            )
        found = await memory.denials_for("crash")
        oldest = await memory.standing("crash", fingerprint="sha-0")
        return found, oldest

    found, oldest = asyncio.run(scenario())
    assert [denial.session_id for denial in found] == [f"proposal-{i}" for i in range(24, -1, -1)]
    assert oldest is not None and oldest.denial.session_id == "proposal-0"


def test_application_rule_replaces_the_fingerprint(store) -> None:
    asked: list[str] = []

    async def costs_about_the_same(denial: ProposalDenial) -> str | None:
        asked.append(denial.session_id)
        return f"Already decided in {denial.detail}" if denial.kind == "duplicate" else None

    async def scenario():
        memory = _memory(store)
        await memory.record(_denied("a", "duplicate: #12"), subject="crash", fingerprint="1")
        await memory.record(
            _denied("b", decided_at=NOW + timedelta(hours=1)), subject="crash", fingerprint="2"
        )
        return (
            await memory.standing("crash", fingerprint="3", still_holds=costs_about_the_same),
            await memory.standing("crash", fingerprint="1", still_holds=lambda denial: None),
        )

    standing, none = asyncio.run(scenario())
    assert asked == ["b", "a"]
    assert standing is not None and standing.why == "Already decided in #12"
    assert none is None


@pytest.mark.parametrize("hard", [None, False, True], ids=["archived", "deleted", "erased"])
def test_person_can_retire_a_denial_and_a_retry_does_not_bring_it_back(
    tmp_path, store_kind, hard
) -> None:
    """Under an ordinary scope, which sees neither archived nor deleted entries."""

    async def scenario():
        store = _store(store_kind, tmp_path, None)
        memory = _memory(store, access_scope=KnowledgeAccessScope.for_namespace("denials"))
        denial = await memory.record(_denied(), subject="crash")
        assert denial is not None
        person = KnowledgeAccessScope.privileged()
        if hard is None:
            await store.transition_entry_status(
                denial.entry_id,
                expected_revision=1,
                from_status=KnowledgeStatus.ACTIVE,
                to_status=KnowledgeStatus.ARCHIVED,
                access_scope=person,
            )
        else:
            await store.delete_entry(
                denial.entry_id, expected_revision=1, hard=hard, access_scope=person
            )
        assert await memory.standing("crash") is None
        assert await memory.record(_denied(), subject="crash") == denial
        # Only erasing it leaves nothing to tell that it was recorded.
        assert (await memory.standing("crash") is not None) is bool(hard)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "scope",
    [
        KnowledgeAccessScope.for_namespace("another"),
        KnowledgeAccessScope(allowed_namespaces=["denials"], required_labels={"team": "acme"}),
        KnowledgeAccessScope(allowed_namespaces=["denials"], session_label_keys=("team",)),
    ],
)
def test_scope_that_does_not_allow_the_denial_is_refused(tmp_path, store_kind, scope) -> None:
    async def scenario():
        memory = _memory(_store(store_kind, tmp_path, None), access_scope=scope)
        with pytest.raises(KnowledgeAccessDenied):
            await memory.record(_denied(), subject="crash")

    asyncio.run(scenario())


def test_agent_that_only_reads_the_namespace_is_refused(tmp_path, store_kind) -> None:
    """Also for the first denial, which would otherwise look recorded and be forgotten."""

    reader = AgentKnowledgeScope(namespace="invoices", read_namespaces=["denials"])
    writer = AgentKnowledgeScope(namespace="denials")
    app_scope = KnowledgeAccessScope(allowed_namespaces=["invoices", "denials"])

    async def scenario():
        store = _store(store_kind, tmp_path, None)
        memory = _memory(store, access_scope=app_scope)
        with agent_knowledge_scope(reader), pytest.raises(KnowledgeAccessDenied):
            await memory.record(_denied(), subject="crash")
        with agent_knowledge_scope(writer):
            denial = await memory.record(_denied(), subject="crash")
        assert denial is not None
        with agent_knowledge_scope(reader):
            assert await memory.standing("crash") is not None
        await store.transition_entry_status(
            denial.entry_id,
            expected_revision=1,
            from_status=KnowledgeStatus.ACTIVE,
            to_status=KnowledgeStatus.ARCHIVED,
            access_scope=KnowledgeAccessScope.privileged(),
        )
        with agent_knowledge_scope(writer):
            assert await memory.record(_denied(), subject="crash") == denial
        with agent_knowledge_scope(reader), pytest.raises(KnowledgeAccessDenied):
            await memory.record(_denied(), subject="crash")

    asyncio.run(scenario())


def test_denials_stay_in_their_own_scope(store) -> None:
    async def scenario():
        acme = _memory(store, labels={"team": "acme"})
        other = _memory(store, labels={"team": "other"})
        await acme.record(_denied(), subject="crash")
        assert await other.standing("crash") is None
        # Two session stores can each have a session with this id.
        assert await other.record(_denied(), subject="crash") is not None
        assert len(await other.denials_for("crash")) == len(await acme.denials_for("crash")) == 1

    asyncio.run(scenario())

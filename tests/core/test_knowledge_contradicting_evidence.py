"""Evidence that contradicts a knowledge revision: kept apart, carried on, read by role."""

from __future__ import annotations

import asyncio
import sqlite3
from typing import Any

import pytest
from tests.core.test_knowledge_store_shared_conformance import (
    _close_store,
    _reset_case,
    knowledge_store_case,  # noqa: F401 - the memory, SQLite and PostgreSQL stores fixture
)

from cayu.artifacts.base import ArtifactMetadata
from cayu.knowledge.activation_contracts import (
    KnowledgeActivationAuthority,
    KnowledgeActivationDecision,
    KnowledgeActivationDisposition,
    KnowledgeActivationReceipt,
    KnowledgeActivationSource,
    KnowledgeGovernanceMode,
    prepare_knowledge_activation_request,
)
from cayu.knowledge.curator import LearningSourceReference
from cayu.knowledge.publication_contracts import KnowledgePublicationConflict
from cayu.knowledge.records import (
    KnowledgeChunk,
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeEvidenceConflict,
    KnowledgeStatus,
)
from cayu.knowledge.scopes import KnowledgeAccessScope
from cayu.storage import KnowledgeReviewWorkflow, SQLiteKnowledgeStore
from cayu.storage._artifact_retention import _protections, _ThreadedSqlite
from cayu.storage._knowledge_closure import KnowledgeClosureQuery
from cayu.storage._knowledge_evidence_schema import (
    CONTRADICTING_EVIDENCE_REVISION,
    EVIDENCE_TABLES,
    evidence_by_table,
)
from cayu.storage._session_retention import RetentionProtection
from cayu.storage.migrations import SchemaMode, SchemaTooOld
from cayu.storage.migrations import revision as schema_revision
from cayu.tools.base import ToolContext
from cayu.tools.knowledge import ReadKnowledgeTool

_SCOPE = KnowledgeAccessScope.privileged()
_REVIEWER = {"reviewer_identity": "ana", "reviewer_version": "1"}


def _entry(entry_id: str, **fields: Any) -> KnowledgeEntry:
    return KnowledgeEntry(id=entry_id, text=f"What {entry_id} says.", **fields)


def _evidence(entry_id: str, evidence_id: str, role: str, **fields: Any) -> KnowledgeEvidence:
    values = {"source_type": "file", "source_id": f"src/{evidence_id}.py", "source_revision": "7"}
    return KnowledgeEvidence(id=evidence_id, entry_id=entry_id, role=role, **{**values, **fields})


def _names(entry_id: str, evidence_id: str, named: str, role: str = "contradicting"):
    return _evidence(
        entry_id,
        evidence_id,
        role,
        source_type="knowledge_revision",
        source_id=named,
        source_revision="1",
    )


@pytest.fixture
def with_store(knowledge_store_case):  # noqa: F811
    """Runs a scenario on a fresh store of each backend."""

    def run(scenario, scope: KnowledgeAccessScope | None = _SCOPE) -> None:
        async def main() -> None:
            await _reset_case(knowledge_store_case)
            store = await knowledge_store_case.open(access_scope=scope, clock=None)
            try:
                await scenario(store)
            finally:
                await _close_store(store)
                await _reset_case(knowledge_store_case)

        asyncio.run(main())

    return run


async def _roles(store: Any, entry_id: str, revision: int | None = None) -> list[str]:
    result = await store.read_evidence(entry_id, revision=revision)
    assert result.total_evidence_known == len(result.evidence) and not result.truncated
    return sorted(item.role.value for item in result.evidence)


async def _read(store: Any, entry_id: str, scope: KnowledgeAccessScope = _SCOPE, **args: Any):
    return await ReadKnowledgeTool().run(
        ToolContext(
            session_id="reader",
            agent_name="assistant",
            environment_name="local",
            knowledge_store=store,
            knowledge_access_scope=scope,
        ),
        {"entry_id": entry_id, **args},
    )


async def _create(store: Any, entry_id: str = "rule", **fields: Any) -> None:
    await store.create_entry(
        _entry(entry_id, **fields),
        evidence=[
            _evidence(entry_id, f"{entry_id}-{role}", role)
            for role in ("origin", "supporting", "contradicting")
        ],
    )


def test_every_role_is_stored_read_carried_on_and_removed_with_the_entry(with_store) -> None:
    async def scenario(store: Any) -> None:
        await _create(store)
        everything = ["contradicting", "origin", "supporting"]
        assert await _roles(store, "rule") == everything
        cut = await store.read_evidence("rule", max_records=1)
        assert cut.truncated and cut.total_evidence_known == 3

        # An id is one record's, whichever role it has.
        await store.create_entry(_entry("other"))
        for role in ("origin", "contradicting"):
            for taken in ("rule-origin", "rule-contradicting"):
                with pytest.raises(KnowledgeEvidenceConflict):
                    await store.create_entry(
                        _entry("third"), evidence=[_evidence("third", taken, role)]
                    )

        archived = await store.transition_entry_status(
            "rule",
            expected_revision=1,
            from_status=KnowledgeStatus.ACTIVE,
            to_status=KnowledgeStatus.ARCHIVED,
        )
        assert await _roles(store, "rule", archived.revision) == everything
        assert await _roles(store, "rule", 1) == everything

        await store.delete_entry("rule", expected_revision=archived.revision, hard=True)
        # Its records are gone, so their ids are free again.
        await _create(store)
        assert await _roles(store, "rule") == everything

    with_store(scenario)


def test_a_source_closure_finds_what_contradicts_an_entry(with_store) -> None:
    async def scenario(store: Any) -> None:
        await _create(store)
        found = await store.inspect_closure_sources(
            KnowledgeClosureQuery(sources=(("file", "src/rule-contradicting.py"),))
        )
        assert found["counts"]["knowledge_evidence"] == 1

    with_store(scenario)


def test_an_approval_keeps_the_contradiction_and_its_receipt_leaves_it_out(with_store) -> None:
    async def scenario(store: Any) -> None:
        await _create(store, status=KnowledgeStatus.PENDING)
        workflow = KnowledgeReviewWorkflow(store)
        for _ in range(2):  # approved, then replayed from the receipt
            approved = await workflow.approve(
                "rule",
                operation_id="approve-rule",
                reviewer_identity="reviewer",
                reviewer_version="1",
            )
            assert approved.entry.status is KnowledgeStatus.ACTIVE
            assert await _roles(store, "rule") == ["contradicting", "origin", "supporting"]
            kept = approved.receipt.authority.request.evidence
            assert sorted(item.role.value for item in kept) == ["origin", "supporting"]
        assert "contradicting" not in approved.receipt.model_dump_json()

    with_store(scenario)


def test_a_governed_publication_binds_the_contradiction_outside_its_receipt(with_store) -> None:
    async def scenario(store: Any) -> None:
        entry = _entry("rule", status=KnowledgeStatus.PENDING)
        chunks = [KnowledgeChunk(id="rule-chunk", entry_id="rule", chunk_index=0, text=entry.text)]
        evidence = [
            _evidence("rule", "for", "supporting"),
            _evidence("rule", "against", "contradicting", chunk_id="rule-chunk"),
        ]
        request = prepare_knowledge_activation_request(
            entry,
            chunks,
            evidence=evidence,
            access_scope=_SCOPE,
            operation_id="publish-rule",
            governance_mode=KnowledgeGovernanceMode.POLICY_AUTOMATIC,
            source=KnowledgeActivationSource.MODEL_TOOL,
        )
        assert [item.id for item in request.evidence] == ["for"]
        authority = KnowledgeActivationAuthority(
            request=request,
            decision=KnowledgeActivationDecision(
                request_sha256=request.fingerprint,
                disposition=KnowledgeActivationDisposition.ACTIVATE,
                policy_identity="policy",
                policy_version="1",
                code="ok",
            ),
        )

        async def publish(items: list[KnowledgeEvidence]):
            return await store.publish_entry_revision(
                entry.model_copy(update={"status": KnowledgeStatus.ACTIVE}),
                chunks,
                evidence=items,
                operation_id="publish-rule",
                activation_authority=authority,
            )

        assert not (await publish(evidence)).replayed
        assert (await publish(evidence)).replayed
        assert await _roles(store, "rule") == ["contradicting", "supporting"]
        receipt = await store.load_activation_receipt("publish-rule")
        assert type(receipt) is KnowledgeActivationReceipt
        assert "contradicting" not in receipt.model_dump_json()
        # The publication digest does bind it: the same operation without it is another one.
        with pytest.raises(KnowledgePublicationConflict):
            await publish(evidence[:1])

    with_store(scenario)


def test_more_evidence_than_a_reviewer_can_decide_on_is_not_routed_to_review(with_store) -> None:
    async def scenario(store: Any) -> None:
        async def publish(entry_id: str, excerpt: int) -> None:
            entry = _entry(entry_id, status=KnowledgeStatus.PENDING)
            chunks = [
                KnowledgeChunk(
                    id=f"{entry_id}-chunk", entry_id=entry_id, chunk_index=0, text=entry.text
                )
            ]
            evidence = [
                _evidence(
                    entry_id,
                    f"{entry_id}-{number}",
                    "contradicting",
                    metadata={"excerpt": "x" * excerpt},
                )
                for number in range(100)
            ]
            request = prepare_knowledge_activation_request(
                entry,
                chunks,
                evidence=evidence,
                access_scope=_SCOPE,
                operation_id=f"publish-{entry_id}",
                governance_mode=KnowledgeGovernanceMode.POLICY_AUTOMATIC,
                source=KnowledgeActivationSource.MODEL_TOOL,
            )
            decision = KnowledgeActivationDecision(
                request_sha256=request.fingerprint,
                disposition=KnowledgeActivationDisposition.ROUTE_TO_REVIEW,
                policy_identity="policy",
                policy_version="1",
                code="look",
            )
            await store.publish_entry_revision(
                entry,
                chunks,
                evidence=evidence,
                operation_id=f"publish-{entry_id}",
                activation_authority=KnowledgeActivationAuthority(
                    request=request, decision=decision
                ),
            )

        with pytest.raises(ValueError, match="reviewed decision reads"):
            await publish("large", 11 * 1024)
        assert await store.get_entry("large") is None
        workflow = KnowledgeReviewWorkflow(store, access_scope=_SCOPE)
        for entry_id in ("kept", "dropped"):
            await publish(entry_id, 9 * 1024)
        await workflow.approve("kept", operation_id="keep", **_REVIEWER)
        await workflow.reject_reviewed(
            "dropped", expected_revision=1, operation_id="drop", **_REVIEWER
        )
        kept = await store.read_evidence("kept", max_records=100, max_bytes=1024 * 1024)
        assert (kept.entry_revision, len(kept.evidence)) == (2, 100)

    with_store(scenario)


@pytest.mark.parametrize("decision", ["drop", "archive"])
def test_a_decision_an_earlier_release_recorded_is_still_verified(with_store, decision) -> None:
    async def scenario(store: Any) -> None:
        status = KnowledgeStatus.PENDING if decision == "drop" else KnowledgeStatus.ACTIVE
        await _create(store, status=status)
        read = store.read_evidence

        async def as_an_earlier_release(*args: Any, **options: Any) -> Any:
            result = await read(*args, **options)
            others = [item for item in result.evidence if item.role.value != "contradicting"]
            return result.model_copy(
                update={"evidence": others, "total_evidence_known": len(others)}
            )

        workflow = KnowledgeReviewWorkflow(store, access_scope=_SCOPE)
        decide = workflow.reject_reviewed if decision == "drop" else workflow.archive_reviewed
        store.read_evidence = as_an_earlier_release
        given = {"expected_revision": 1, "operation_id": "decide", **_REVIEWER}
        await decide("rule", **given)
        store.read_evidence = read

        assert await _roles(store, "rule", 1) == ["contradicting", "origin", "supporting"]
        assert await _roles(store, "rule", 2) == ["origin", "supporting"]
        again = await decide("rule", **given)
        assert again.receipt.replayed
        found = await workflow.archived_decision(again.entry)
        assert (found["decision"], found["decided_by"]) == (decision, "ana")

    with_store(scenario)


def test_evidence_is_written_in_the_order_retention_locks_its_tables() -> None:
    origin, against = _evidence("rule", "a", "origin"), _evidence("rule", "b", "contradicting")
    for items in ([origin, against], [against, origin]):
        assert [table for table, _ in evidence_by_table(items)] == sorted(EVIDENCE_TABLES)


def test_read_knowledge_lists_evidence_by_role_with_the_contradiction_first(with_store) -> None:
    async def scenario(store: Any) -> None:
        await _create(store)
        read = await _read(store, "rule")
        assert [item["role"] for item in read.structured["evidence"]] == [
            "contradicting",
            "supporting",
            "origin",
        ]
        text = read.content
        assert "Evidence against it:\n- file src/rule-contradicting.py at 7 (recorded " in text
        assert text.index("against it") < text.index("Evidence for it") < text.index("Comes from")
        # As many bytes of evidence as of text, and what didn't fit is counted.
        cut = await _read(store, "rule", max_bytes=300)
        assert [item["role"] for item in cut.structured["evidence"]] == ["contradicting"]
        assert cut.structured["evidence_truncated"] is True
        assert "2 more evidence records not shown." in cut.content

        await store.create_entry(_entry("bare"))
        bare = await _read(store, "bare")
        assert bare.structured["evidence"] == []
        assert "vidence" not in bare.content

    with_store(scenario)


def test_evidence_naming_an_entry_outside_the_scope_shows_nothing(with_store) -> None:
    async def scenario(store: Any) -> None:
        for named, labels in (
            ("mine", {"team": "a"}),
            ("secret", {"team": "b"}),
            ("retired", {"team": "a"}),
            ("deleted", {"team": "a"}),
        ):
            await store.create_entry(_entry(named, labels=labels), access_scope=_SCOPE)
        await store.create_entry(
            _entry("rule", labels={"team": "a"}),
            evidence=[
                _names("rule", f"against-{named}", named)
                for named in ("mine", "secret", "retired", "deleted", "never-was")
            ]
            + [
                _evidence(
                    "rule",
                    "unclear",
                    "contradicting",
                    source_type="knowledge_revision",
                    source_id="mine",
                    source_revision="latest",
                )
            ],
            access_scope=_SCOPE,
        )
        await store.transition_entry_status(
            "retired",
            expected_revision=1,
            from_status=KnowledgeStatus.ACTIVE,
            to_status=KnowledgeStatus.ARCHIVED,
            access_scope=_SCOPE,
        )
        await store.delete_entry("deleted", expected_revision=1, hard=True, access_scope=_SCOPE)
        scope = KnowledgeAccessScope(
            allow_all_namespaces=True,
            allowed_statuses=[KnowledgeStatus.ACTIVE],
            required_labels={"team": "a"},
        )
        read = await _read(store, "rule", scope)
        assert [item["source_id"] for item in read.structured["evidence"]] == ["mine"]
        assert "evidence_truncated" not in read.structured
        told = str(read.structured) + read.content
        for hidden in ("secret", "retired", "deleted", "never-was", "latest", "more evidence"):
            assert hidden not in told

    # Not bound to one scope: each call brings its own, as a tool's context does.
    with_store(scenario, scope=None)


def test_read_knowledge_never_says_which_session_evidence_comes_from() -> None:
    async def run():
        from cayu.storage.memory import InMemoryKnowledgeStore

        store = InMemoryKnowledgeStore(access_scope=_SCOPE)
        await store.create_entry(
            _entry("rule"),
            evidence=[
                _evidence("rule", "a", "supporting", source_type="tool", source_id="sess-private"),
                _evidence("rule", "b", "supporting", source_uri="cayu://sessions/sess-private"),
            ],
        )
        read = await _read(store, "rule")

        async def broken(*_args: Any, **_kwargs: Any):
            raise NotImplementedError

        store.read_evidence = broken  # type: ignore[method-assign]
        return read, await _read(store, "rule")

    read, untold = asyncio.run(run())
    assert [item["source_id"] for item in read.structured["evidence"]] == [None, None]
    assert "sess-private" not in str(read.structured) + read.content
    # A store that can't say: the read stands and claims nothing about evidence.
    assert untold.structured["chunks"] and "evidence" not in untold.structured


def test_a_learning_source_cannot_be_evidence_against_what_was_learned() -> None:
    values = {"source_type": "file", "source_id": "a.py", "source_revision": "1"}
    assert LearningSourceReference(**values, role="supporting").role.value == "supporting"
    with pytest.raises(ValueError):
        LearningSourceReference(**values, role="contradicting")


def test_the_revision_is_additive_and_an_older_database_migrates(tmp_path) -> None:
    added = schema_revision(CONTRADICTING_EVIDENCE_REVISION)
    assert added.kind == "additive"
    assert added.compatible_from == schema_revision(added.revision - 1).compatible_from
    path = tmp_path / "knowledge.sqlite"

    async def run() -> None:
        store = SQLiteKnowledgeStore(path, access_scope=_SCOPE)
        await store.create_entry(_entry("rule"), evidence=[_evidence("rule", "o", "origin")])
        await store.close()
        with sqlite3.connect(path) as connection:
            connection.execute(f"DROP TABLE {EVIDENCE_TABLES[1]}")
            connection.execute(
                f"DELETE FROM cayu_schema_migrations WHERE revision >= {added.revision}"
            )
        with pytest.raises(SchemaTooOld):
            SQLiteKnowledgeStore(path, access_scope=_SCOPE, schema_mode=SchemaMode.VALIDATE)
        store = SQLiteKnowledgeStore(path, access_scope=_SCOPE, schema_mode=SchemaMode.MIGRATE)
        try:
            assert await _roles(store, "rule") == ["origin"]
            await _create(store, "later")
            assert "contradicting" in await _roles(store, "later")
        finally:
            await store.close()

    asyncio.run(run())


def test_an_artifact_only_a_contradiction_names_is_protected(tmp_path) -> None:
    path = tmp_path / "knowledge.sqlite"

    async def run() -> set[RetentionProtection]:
        store = SQLiteKnowledgeStore(path, access_scope=_SCOPE)
        await store.create_entry(
            _entry("rule"),
            evidence=[
                _evidence(
                    "rule", "a", "contradicting", source_type="artifact", source_id="artifact-1"
                )
            ],
        )
        await store.close()
        connection = sqlite3.connect(path, check_same_thread=False)
        try:
            sql = _ThreadedSqlite(connection)
            present = await sql.existing_tables(EVIDENCE_TABLES)
            metadata = ArtifactMetadata.model_construct(id="artifact-1", session_id=None)
            return await _protections(sql, present, metadata)
        finally:
            connection.close()

    assert RetentionProtection.KNOWLEDGE_EVIDENCE in asyncio.run(run())

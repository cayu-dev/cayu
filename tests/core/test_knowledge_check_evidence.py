"""What contradicts a kept entry stays with the text a check corrects it to."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from tests.core.test_knowledge_agent_checks import (
    NAMESPACE,
    SCOPE,
    _app,
    _check,
    _pass,
    _scripted,
    _wrong_with,
    stores,
)
from tests.core.test_knowledge_change_evidence import _App
from tests.core.test_knowledge_change_tools import Policy

from cayu.cli.knowledge import _applied_correction_rows, _correction_rows
from cayu.knowledge._change_evidence import evidence_of
from cayu.knowledge.activation_contracts import (
    KnowledgeActivationDisposition,
    KnowledgeGovernanceConfig,
    KnowledgeGovernanceMode,
)
from cayu.knowledge.at_use import knowledge_use_notes
from cayu.knowledge.checks import (
    KnowledgeBasisRefresh,
    KnowledgeCheck,
    KnowledgeCheckBinding,
    KnowledgeChecks,
    KnowledgeCheckVerdict,
    KnowledgeCorrection,
    scoped_knowledge_reader,
)
from cayu.knowledge.corrections import knowledge_correction_id
from cayu.knowledge.evidence_confidence import (
    KNOWLEDGE_CONFIDENCE_METADATA_KEY,
    capped_confidence_metadata,
)
from cayu.knowledge.flags import list_knowledge_flags
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.records import (
    KnowledgeBasisItem,
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeEvidenceRole,
    KnowledgeRevisionRef,
    KnowledgeStatus,
)
from cayu.server._inbox_routes import _knowledge_item
from cayu.storage.knowledge_review import KnowledgeReviewWorkflow

__all__ = ["stores"]

pytestmark = [pytest.mark.anyio, pytest.mark.store_semantics]

_REF = KnowledgeRevisionRef(entry_id="window", revision=1)
_REASON = "function_changed"
_PROPOSAL = knowledge_correction_id(_REF, _REASON)
_OLD = "Returns window for boots is 90 days."
_NEW = "Returns window for boots is 45 days."
_SEEN = datetime.now(UTC) - timedelta(days=3)
_LIMITED = {
    KNOWLEDGE_CONFIDENCE_METADATA_KEY: capped_confidence_metadata(
        0.9, highest=0.2, supporting=0, contradicting=1
    )
}
_AGAINST = [("contradicting", "mail")]


def _source(reference: str, role: str = "contradicting", kind: str = "document") -> Any:
    return KnowledgeEvidence(
        id=f"{role}-{reference}",
        entry_id=_REF.entry_id,
        entry_revision=1,
        role=KnowledgeEvidenceRole(role),
        source_type=kind,
        source_id=reference,
        source_revision="v1",
    )


async def _remembered(
    knowledge: Any, *sources: KnowledgeEvidence, confidence: float = 0.2, limited: bool = True
) -> None:
    """The note, resting on ``page``, asked for at 0.9 and limited to 0.2."""

    await knowledge.create_entry(
        KnowledgeEntry(
            id=_REF.entry_id,
            namespace=NAMESPACE,
            text=_OLD,
            confidence=confidence,
            metadata=_LIMITED if limited else {},
            basis=[
                KnowledgeBasisItem(
                    kind="document", reference="page", fingerprint="v1", observed_at=_SEEN
                )
            ],
        ),
        evidence=list(sources),
        access_scope=SCOPE,
    )


def _finds(*names: str, source: str = "catalog", basis: bool = True) -> Any:
    """A check that corrects the note, resting its text on the documents ``names``."""

    async def run(subject: Any) -> KnowledgeCheckVerdict:
        if subject.entry.text == _NEW:
            return KnowledgeCheckVerdict.still_correct()
        return KnowledgeCheckVerdict.wrong(
            _REASON,
            KnowledgeContradictionEvidence(source=source, summary="It says 45 days."),
            correction=KnowledgeCorrection(
                text=_NEW,
                basis=tuple(
                    KnowledgeBasisRefresh(kind="document", reference=name, fingerprint="v2")
                    for name in names
                )
                if basis
                else None,
            ),
        )

    return KnowledgeCheck(id="windows", reasons=frozenset({_REASON}), run=run)


def _ruled(check: KnowledgeCheck, rule: Policy) -> KnowledgeChecks:
    return KnowledgeChecks(
        [check],
        governance=KnowledgeGovernanceConfig(
            mode=KnowledgeGovernanceMode.POLICY_AUTOMATIC,
            policy_identity="example-policy",
            policy_version="1",
        ),
        activation_policy=rule,
    )


async def _keep(knowledge: Any) -> None:
    await KnowledgeReviewWorkflow(knowledge, access_scope=SCOPE).keep(
        _PROPOSAL, operation_id="keep-1", reviewer_identity="reviewer", reviewer_version="1"
    )


async def _corrected(stores: Any, way: str, check: KnowledgeCheck) -> KnowledgeEntry:
    """The next revision, published the ``way`` it can be."""

    knowledge, notices = stores
    if way in ("rule", "at use"):
        checks = _ruled(check, Policy())
    else:
        checks = KnowledgeChecks([check], wrong="correct" if way == "correct" else "propose")
    if way == "at use":
        await knowledge_use_notes(
            [_REF],
            flags=notices,
            knowledge=scoped_knowledge_reader(knowledge, SCOPE),
            session_id="s1",
            checks=KnowledgeCheckBinding(checks, notices=notices),
        )
    else:
        await _pass(knowledge, notices, checks).run()
    if way == "kept":
        await _keep(knowledge)
    current = await knowledge.get_entry(_REF.entry_id, access_scope=SCOPE)
    assert (current.revision, current.text) == (2, _NEW)
    return current


async def _evidence(knowledge: Any, entry: KnowledgeEntry) -> list[tuple[str, str]]:
    rows = await evidence_of(knowledge, entry, access_scope=SCOPE)
    return sorted((row.role.value, row.source_id or "") for row in rows)


@pytest.mark.parametrize("way", ["rule", "correct", "at use", "kept"])
async def test_a_contradiction_stays_with_a_checks_corrected_text(stores, way) -> None:
    knowledge, _ = stores
    await _remembered(knowledge, _source("mail"), _source("page", "supporting"))
    current = await _corrected(stores, way, _finds("page"))
    # The support was for the old text; the source against it was never looked at.
    assert await _evidence(knowledge, current) == _AGAINST
    assert current.confidence == 0.2
    assert current.metadata[KNOWLEDGE_CONFIDENCE_METADATA_KEY]["requested"] == 0.9


@pytest.mark.parametrize("way", ["rule", "kept"])
async def test_a_contradiction_stays_with_an_agents_corrected_text(stores, way) -> None:
    knowledge, _ = stores
    await _remembered(knowledge, _source("mail"))
    basis = [{"kind": "document", "reference": "page"}]
    app = _app(_scripted(_wrong_with(_NEW, basis)))
    try:
        check = _check(app, correct_directly=way == "rule", basis_kinds={"document"})
        current = await _corrected(stores, way, check)
        assert await _evidence(knowledge, current) == _AGAINST
        assert current.confidence == 0.2
    finally:
        await app.aclose()


@pytest.mark.parametrize("way", ["rule", "kept"])
@pytest.mark.parametrize(
    ("check", "stays"),
    [
        (_finds("mail"), []),
        (_finds("page", source="mail"), []),
        # Only what the check itself names; without a basis it names none.
        (_finds(basis=False), _AGAINST),
        (_finds("other"), _AGAINST),
    ],
    ids=["basis", "evidence", "no-basis", "other"],
)
async def test_a_check_that_names_the_source_has_settled_it(stores, way, check, stays) -> None:
    knowledge, _ = stores
    await _remembered(knowledge, _source("mail"))
    current = await _corrected(stores, way, check)
    assert await _evidence(knowledge, current) == stays
    # Nothing limits the text any more, and nobody rated it.
    assert current.confidence == (0.2 if stays else None)
    assert (KNOWLEDGE_CONFIDENCE_METADATA_KEY in current.metadata) is bool(stays)


@pytest.mark.parametrize("way", ["rule", "kept"])
async def test_one_source_settled_leaves_the_other(stores, way) -> None:
    knowledge, _ = stores
    await _remembered(knowledge, _source("mail"), _source("chat"))
    current = await _corrected(stores, way, _finds("chat"))
    assert await _evidence(knowledge, current) == _AGAINST
    assert current.confidence == 0.2


async def test_a_basis_of_another_kind_names_another_source(stores) -> None:
    knowledge, _ = stores
    await _remembered(knowledge, _source("mail", kind="api_record"))
    current = await _corrected(stores, "rule", _finds("mail"))
    assert await _evidence(knowledge, current) == _AGAINST


@pytest.mark.parametrize("way", ["rule", "kept"])
async def test_a_confidence_the_application_set_stays(stores, way) -> None:
    knowledge, _ = stores
    await _remembered(knowledge, _source("mail"), confidence=0.7, limited=False)
    current = await _corrected(stores, way, _finds("mail"))
    assert (await _evidence(knowledge, current), current.confidence) == ([], 0.7)


async def test_the_reviewer_and_the_rule_read_it(stores) -> None:
    knowledge, notices = stores
    await _remembered(knowledge, _source("mail"), _source("page", "supporting"))
    rule = Policy(KnowledgeActivationDisposition.ROUTE_TO_REVIEW)
    await _pass(knowledge, notices, _ruled(_finds("page"), rule)).run()
    [request] = rule.requests
    assert request.candidate_entry.confidence == 0.2
    assert [item.source_id for item in request.candidate_contradicting] == ["mail"]
    proposal = await knowledge.get_entry(_PROPOSAL, access_scope=SCOPE)
    assert (proposal.status, proposal.confidence) == (KnowledgeStatus.PENDING, 0.2)
    assert await _evidence(knowledge, proposal) == _AGAINST
    note = (
        "The old text had 1 source for it and 1 source against it (confidence 0.2); the new "
        "text has 1 source against it (confidence 0.2). What the change didn't answer still "
        "speaks against it: 1 source against the old text."
    )
    rows = {row["field"]: row["value"] for row in _correction_rows(proposal.metadata)}
    assert rows["evidence_change"] == note
    assert note in str(_knowledge_item(proposal, _App()).detail)


async def test_two_records_of_one_document_are_told_as_one_source(stores) -> None:
    knowledge, _ = stores
    earlier = _source("mail").model_copy(update={"id": "earlier", "source_revision": "v0"})
    await _remembered(knowledge, _source("mail"), earlier)
    current = await _corrected(stores, "rule", _finds("page"))
    assert await _evidence(knowledge, current) == _AGAINST * 2
    rows = _applied_correction_rows(current.metadata, current.revision)
    assert {row["field"]: row["value"] for row in rows}["evidence_change"] == (
        "The old text had 1 source against it (confidence 0.2); the new text has 1 source "
        "against it (confidence 0.2). What the change didn't answer still speaks against it: "
        "1 source against the old text."
    )


async def test_a_settled_contradiction_is_told_too(stores) -> None:
    knowledge, _ = stores
    await _remembered(knowledge, _source("mail"))
    current = await _corrected(stores, "rule", _finds("mail"))
    rows = _applied_correction_rows(current.metadata, current.revision)
    assert {row["field"]: row["value"] for row in rows}["evidence_change"] == (
        "The old text had 1 source against it (confidence 0.2); the new text has none."
    )


async def test_evidence_that_cant_be_read_leaves_the_flag_alone(stores, monkeypatch) -> None:
    knowledge, notices = stores
    await _remembered(knowledge, _source("mail"))

    async def fails(*_: Any, **__: Any) -> Any:
        raise RuntimeError("unavailable")

    monkeypatch.setattr(knowledge, "read_evidence", fails)
    await _pass(knowledge, notices, _ruled(_finds("page"), Policy())).run()
    assert (await knowledge.get_entry(_REF.entry_id, access_scope=SCOPE)).revision == 1
    assert await knowledge.get_entry(_PROPOSAL, access_scope=SCOPE) is None
    [flag] = await list_knowledge_flags(notices)
    assert flag.ref == _REF

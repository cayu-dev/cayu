"""A model's request to take a kept entry out of use: proposed for review, or made at once.

A kind of its own beside a correction (``cayu.knowledge.corrections``): there is no new text.
The application's rule is shown the entry as it stands, and what a person reviews carries
the entry's own text only so that they read what would go
(``cayu.storage._knowledge_retirement`` keeps it).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any

from cayu.knowledge._change_evidence import ChangeEvidence, beside
from cayu.knowledge._revision_rules import (
    _complete_revision_material,
    _copy_chunks_for_revision,
    _copy_evidence_for_revision,
)
from cayu.knowledge.activation_contracts import (
    MAX_KNOWLEDGE_ACTIVATION_CHUNKS,
    MAX_KNOWLEDGE_ACTIVATION_EVIDENCE_RECORDS,
    MAX_KNOWLEDGE_ACTIVATION_REQUEST_BYTES,
    KnowledgeActivationDisposition,
    KnowledgeRetirementAsked,
)
from cayu.knowledge.corrections import (
    KNOWLEDGE_RETIREMENT,
    KnowledgeCorrectionAuthor,
    ModelCorrectionOutcome,
    _ask_rule,
    _Decided,
    _propose,
    _require_author,
    _RuleCandidate,
    knowledge_correction_proposed,
)
from cayu.knowledge.maintenance import KnowledgeContradictionEvidence
from cayu.knowledge.records import KnowledgeEntry, KnowledgeEvidence, KnowledgeRevisionRef

if TYPE_CHECKING:
    from cayu.knowledge.activation_contracts import KnowledgeGovernanceConfig
    from cayu.knowledge.governance import KnowledgeActivationPolicy


async def settle_model_knowledge_retirement(
    knowledge: Any,
    entry: KnowledgeEntry,
    *,
    tool: str,
    evidence: KnowledgeContradictionEvidence,
    at: datetime,
    author: KnowledgeCorrectionAuthor,
    retire: Callable[[dict[str, Any]], Awaitable[bool]],
    session_id: str | None = None,
    governance: KnowledgeGovernanceConfig | None = None,
    activation_policy: KnowledgeActivationPolicy | None = None,
    may_retire: Callable[[], Awaitable[bool]] | None = None,
    support: ChangeEvidence | None = None,
) -> ModelCorrectionOutcome:
    """Propose to retire ``entry``'s revision, or retire it with ``retire``.

    ``retire`` is called, with what the rule decided, only when ``governance`` and
    ``activation_policy`` are given, no retirement of the revision was proposed before, the
    rule agrees, and ``may_retire``, asked just before, still does. Otherwise it is proposed
    for review, or nothing is written when the rule rejects it. ``evidence`` holds why,
    and ``support`` the sources cited against the entry.
    """

    from cayu.knowledge.checks import KnowledgeCorrection

    author = _require_author(author)
    ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
    proposed = await knowledge_correction_proposed(knowledge, ref, KNOWLEDGE_RETIREMENT)
    if proposed is True:
        # One was proposed for this revision before: it waits, or a person decided it.
        return "already_proposed"
    if governance is not None and proposed is False:
        decided = await _decide(
            knowledge,
            entry,
            tool=tool,
            asked=KnowledgeRetirementAsked(
                reason=evidence.summary, requested_by=author.name, session_id=session_id
            ),
            governance=governance,
            activation_policy=activation_policy,
            cited=() if support is None else support.rows,
        )
        if decided is not None:
            disposition, activation = decided
            if disposition is KnowledgeActivationDisposition.REJECT:
                return "rejected"
            if disposition is KnowledgeActivationDisposition.ACTIVATE and (
                may_retire is None or await may_retire()
            ):
                return "applied" if await retire(activation) else "not_written"
    written = await _propose(
        knowledge,
        entry,
        KnowledgeCorrection(text=entry.text, session_id=session_id),
        reason=KNOWLEDGE_RETIREMENT,
        check_id=tool,
        evidence=evidence,
        at=at,
        author=author,
        change=KNOWLEDGE_RETIREMENT,
        support=support,
    )
    return "proposed" if written else "not_written"


async def _decide(
    knowledge: Any,
    entry: KnowledgeEntry,
    *,
    tool: str,
    asked: KnowledgeRetirementAsked,
    governance: KnowledgeGovernanceConfig,
    activation_policy: KnowledgeActivationPolicy | None,
    cited: Sequence[KnowledgeEvidence] = (),
) -> _Decided | None:
    """What the application's rule says to retiring ``entry``. It is shown the entry whole,
    with its own author, confidence, metadata, chunks and evidence, ``cited`` beside it,
    numbered as the revision after it; ``None`` when that can't be read whole or the rule
    couldn't answer."""

    async def candidate() -> _RuleCandidate:
        store, scope = knowledge.knowledge_check_identity()
        material = _complete_revision_material(
            entry,
            await store.read_chunks(
                entry.id,
                revision=entry.revision,
                access_scope=scope,
                max_chunks=MAX_KNOWLEDGE_ACTIVATION_CHUNKS,
                max_bytes=MAX_KNOWLEDGE_ACTIVATION_REQUEST_BYTES,
            ),
            await store.read_evidence(
                entry.id,
                revision=entry.revision,
                access_scope=scope,
                max_records=MAX_KNOWLEDGE_ACTIVATION_EVIDENCE_RECORDS,
                max_bytes=MAX_KNOWLEDGE_ACTIVATION_REQUEST_BYTES,
            ),
        )
        if material is None:
            raise ValueError("The entry is too large to show the rule whole.")
        chunks, evidence = material
        shown = entry.model_copy(update={"revision": entry.revision + 1})
        copied = _copy_chunks_for_revision(chunks, shown)
        return _RuleCandidate(
            shown,
            copied,
            _copy_evidence_for_revision(
                beside(evidence, cited), entry=shown, previous_chunks=chunks, chunks=copied
            ),
            asked,
        )

    return await _ask_rule(
        knowledge,
        entry,
        candidate,
        reason=KNOWLEDGE_RETIREMENT,
        check_id=tool,
        session_id=asked.session_id,
        governance=governance,
        activation_policy=activation_policy,
    )

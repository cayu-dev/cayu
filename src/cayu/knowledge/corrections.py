"""Corrections a check proposes for a revision it found wrong.

A check that finds a revision wrong often knows the fix as well: the function was renamed,
the budget code replaced. Its verdict then carries a ``KnowledgeCorrection``
(``cayu.knowledge.checks``), and with ``KnowledgeChecks(wrong="propose")``, the default,
the runner writes it as a proposal: a pending entry, in the wrong revision's namespace and
labels, that waits for review where the application's other proposals do (the inbox,
``cayu knowledge list --status pending``, ``cayu knowledge keep|drop``).

A proposal is one entry per flagged revision and reason: its id comes from the entry,
the revision and the reason (:func:`knowledge_correction_id`). When the same check finds
the same revision wrong for the same reason again with the same text, title and basis,
nothing more is written. When its correction has another text, title or basis while its
proposal still waits, the newer wording is written as the next ``pending`` revision of that
same entry, so the reviewer reads the current wording and keeping an older revision is
refused. After a person drops a wording, that wording stays dropped (its digest is kept in
:data:`KNOWLEDGE_CORRECTION_METADATA_KEY`), while a different wording from the same check
is proposed as the next ``pending`` revision of the same entry. A proposal written by a
person, a model (including an agent recheck) or application code is never replaced by a
check. An entry created again
under the ID of one that was deleted for good is asked about on its own
(:func:`find_knowledge_correction`). Its metadata
(:data:`KNOWLEDGE_CORRECTION_METADATA_KEY`) says which revision it corrects, for which
reason, which check proposed it and the check's evidence.

A model proposes the same way (``cayu.tools.knowledge_flagging`` with a flag,
``cayu.tools.knowledge_changes`` without one), and may propose to retire an entry
(:func:`proposes_retirement`): keeping that archives the entry instead.

Keeping it (``KnowledgeReviewWorkflow.approve``) is an edit of the entry it corrects: the
corrected text and basis become that entry's next revision, through the same code as
``cayu knowledge edit``, so the entry keeps its id, labels, visibility, sources, retention
and history, and the flag on the old revision is settled. The proposal is then archived
as applied (:data:`KNOWLEDGE_CORRECTION_APPLIED_ANNOTATION`). While it waits it has the
same audience and retention as the revision it corrects. A proposal is written and read
through the access scope of whoever found the revision wrong: a reader whose scope admits
no pending entries can't write one or see it.

The knowledge store keeps the proposal and what became of it, until the entry is
deleted: ``KnowledgeReviewWorkflow.kept_correction`` reads who kept it, when and why,
and ``KnowledgeReviewWorkflow.archived_decision`` who dropped it with
``reject`` and why. An application needs no table of suggested fixes or of the
decisions on them.

With ``KnowledgeChecks(wrong="correct")``, or where the application's rule for new
knowledge keeps it without review, the correction skips the proposal: it is published at
once as the entry's next revision, the same edit a keep makes, in the check's name
(:func:`apply_knowledge_correction`), through the same scope. The edit records what it
corrected (:func:`knowledge_correction_applied`). A check doesn't publish over its own
published correction with nothing it rests on changed (:func:`repeats_own_correction`);
that goes to review as a proposal for the new revision.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import TYPE_CHECKING, Any, Literal

from cayu.knowledge.records import (
    KnowledgeActorType,
    KnowledgeBasisItem,
    KnowledgeChunk,
    KnowledgeEntry,
    KnowledgeEvidence,
    KnowledgeRevisionConflict,
    KnowledgeRevisionRef,
    KnowledgeStatus,
    knowledge_revision_sha256,
    validity_for_new_text,
)

if TYPE_CHECKING:
    from cayu.knowledge._change_evidence import ChangeEvidence
    from cayu.knowledge.activation_contracts import (
        KnowledgeActivationDisposition,
        KnowledgeGovernanceConfig,
        KnowledgeRetirementAsked,
    )
    from cayu.knowledge.checks import KnowledgeBasisRefresh, KnowledgeCorrection
    from cayu.knowledge.governance import KnowledgeActivationPolicy
    from cayu.knowledge.maintenance import KnowledgeContradictionEvidence

#: Where a proposed correction records what it corrects.
KNOWLEDGE_CORRECTION_METADATA_KEY = "cayu:correction"
#: Where that record keeps the digest of the revision it was made for.
_REVISION_SHA256 = "revision_sha256"
#: Where that record keeps the content digests of wordings a person dropped before.
_DROPPED_CONTENT_SHA256S = "dropped_content_sha256s"
#: The annotation on the archive of a kept correction naming the entry it was applied to.
KNOWLEDGE_CORRECTION_APPLIED_ANNOTATION = "applied_to"
#: What a model's proposal asks for when it came with no flag, in its record's ``change``:
#: another text, or to archive the revision. A retirement's text is the revision's own, so a
#: reviewer reads what would go.
KNOWLEDGE_REVISION = "revise"
KNOWLEDGE_RETIREMENT = "retire"
#: Who a proposed correction is created by: this, then the id of the check that proposed it.
KNOWLEDGE_CORRECTION_AUTHOR_PREFIX = "knowledge-check:"
#: What wrote a correction: a check, or a model through a tool that names itself where a
#: check gives its id.
KnowledgeCorrector = Literal["check", "model"]

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class KnowledgeCorrectionAuthor:
    """Who wrote a correction: a check, by default, or a model through a tool.

    ``actor_type`` is who a proposal is created by; ``applied_by`` is what the proposal and
    a published edit record; ``name`` is who the application's rule for new knowledge is
    shown as the author of a model's replacement, never the revision's own author.
    """

    actor_type: KnowledgeActorType = KnowledgeActorType.APP
    applied_by: KnowledgeCorrector = "check"
    name: str | None = None

    def __post_init__(self) -> None:
        if type(self.actor_type) is not KnowledgeActorType:
            raise TypeError("actor_type must be a KnowledgeActorType.")
        if self.applied_by not in ("check", "model"):
            raise ValueError("applied_by must be 'check' or 'model'.")
        if self.name is not None and (type(self.name) is not str or not self.name.strip()):
            raise ValueError("name must be nonblank text or None.")


#: A check's correction, as every public function here writes one.
CHECK_CORRECTION_AUTHOR = KnowledgeCorrectionAuthor()


def model_correction_author(name: str) -> KnowledgeCorrectionAuthor:
    """A model's correction, written through a tool, by the agent ``name``."""

    return KnowledgeCorrectionAuthor(
        actor_type=KnowledgeActorType.MODEL, applied_by="model", name=name
    )


def _require_author(author: object) -> KnowledgeCorrectionAuthor:
    # Checked before any store call, so a programming error never reads as a refusal.
    if type(author) is not KnowledgeCorrectionAuthor:
        raise TypeError("author must be a KnowledgeCorrectionAuthor.")
    return author


def _sources(basis: Sequence[KnowledgeBasisItem]) -> set[tuple[str, str, str | None]]:
    return {(item.kind, item.reference, item.fingerprint) for item in basis}


def rests_on_what_was_given(
    written: KnowledgeEntry,
    corrected: KnowledgeEntry,
    basis: Sequence[KnowledgeBasisRefresh] | None,
) -> bool:
    """Whether ``written``, a proposal or the next revision of ``corrected``, rests on what a
    call giving ``basis`` would have it rest on: those sources in any order, whenever they
    were observed, or ``corrected``'s own when the call gives none."""

    if basis is not None:
        return _sources(written.basis) == {
            (item.kind, item.reference, item.fingerprint) for item in basis
        }
    own = [_sources(validity_for_new_text(corrected)["basis"])]
    if (written.id, written.text) == (corrected.id, corrected.text):
        own.append(_sources(corrected.basis))
    return _sources(written.basis) in own


def _proposal_id(kind: str, ref: KnowledgeRevisionRef, what: str) -> str:
    material = json.dumps(
        [kind, ref.entry_id, ref.revision, what], ensure_ascii=False, separators=(",", ":")
    )
    return f"knowledge_{hashlib.sha256(material.encode('utf-8')).hexdigest()[:32]}"


def knowledge_correction_id(ref: KnowledgeRevisionRef, reason: str) -> str:
    """The id of the correction proposed for ``ref`` for ``reason``: one per revision and
    reason, whoever finds it. The hash is cut as the store's other derived entry ids are.

    An entry created again under the ID of one that was deleted for good has the same
    revisions. When this id holds a proposal for the earlier entry, the new one's is written
    under an id of its own, so look a proposal up with :func:`find_knowledge_correction`."""

    return _proposal_id("correction", ref, reason)


def _recreated_correction_id(ref: KnowledgeRevisionRef, reason: str, revision_sha256: str) -> str:
    """The id of the same correction where the usual one holds an earlier entry's."""

    material = json.dumps([reason, revision_sha256], ensure_ascii=False, separators=(",", ":"))
    return _proposal_id("correction of an entry created again", ref, material)


def recreated_correction_id(entry: KnowledgeEntry, reason: str) -> str:
    """The other id that a correction of ``entry``'s revision may have
    (:func:`find_knowledge_correction`)."""

    ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
    return _recreated_correction_id(ref, reason, knowledge_revision_sha256(entry))


def _made_for(proposal: object, entry: KnowledgeEntry) -> bool | None:
    """Whether ``proposal`` was made for ``entry``'s very revision; ``False`` for one of
    another entry that had its ID and revision number before, and for no proposal of it.
    ``None`` for one without the digest, which doesn't tell."""

    target = knowledge_correction_target(proposal) if isinstance(proposal, KnowledgeEntry) else None
    if target is None or target[0] != KnowledgeRevisionRef(
        entry_id=entry.id, revision=entry.revision
    ):
        return False
    assert isinstance(proposal, KnowledgeEntry)
    digest = proposed_revision_sha256(proposal)
    return None if digest is None else digest == knowledge_revision_sha256(entry)


def correction_among(
    entries: Mapping[str, KnowledgeEntry | None], ref: KnowledgeRevisionRef, reason: str
) -> tuple[KnowledgeEntry | None, str | None]:
    """The correction of ``ref`` for ``reason`` in ``entries``, read before and by ID, and
    the id still to be read before that is settled, if there is one. Where they don't have
    ``ref``'s own entry, nothing tells a correction of an earlier one from its own."""

    usual, entry = entries.get(knowledge_correction_id(ref, reason)), entries.get(ref.entry_id)
    if entry is None or entry.revision != ref.revision:
        return usual, None
    made = _made_for(usual, entry)
    if made:
        return usual, None
    own_id = recreated_correction_id(entry, reason)
    own = entries.get(own_id)
    if own is None and made is None:
        own = usual
    return own, None if own_id in entries else own_id


async def find_knowledge_correction(
    read: Callable[[str], Awaitable[Any]], entry: KnowledgeEntry, reason: str
) -> tuple[str, KnowledgeEntry | None]:
    """The correction proposed for ``entry``'s revision for ``reason``, as ``read`` finds it,
    and its id; without one, the id to propose it under.

    It is under the usual id (:func:`knowledge_correction_id`), or, if that one held a
    proposal of an earlier entry with the same ID when it was written, under one that also
    names the entry's digest. Both are looked at, whatever became of the earlier entry's
    proposal since: a second read, unless the usual id holds ``entry``'s own."""

    ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
    usual_id = knowledge_correction_id(ref, reason)
    usual = await read(usual_id)
    made = _made_for(usual, entry)
    if made:
        return usual_id, usual
    own_id = recreated_correction_id(entry, reason)
    own = await read(own_id)
    if isinstance(own, KnowledgeEntry):
        return own_id, own
    if made is None:
        return usual_id, usual
    return (own_id if isinstance(usual, KnowledgeEntry) else usual_id), None


def proposed_edit_id(ref: KnowledgeRevisionRef, edit_sha256: str) -> str:
    """The id of an edit application code proposes for ``ref`` (``cayu.knowledge.edits``):
    one per revision and exact edit, never the id of a correction for a flag."""

    return _proposal_id("edit", ref, edit_sha256)


def proposed_edit_record(entry: KnowledgeEntry) -> dict[str, Any] | None:
    """What an edit application code proposed records (``cayu.knowledge.edits``): its
    ``proposer``, ``reason`` and the ``metadata`` the edited revision takes. ``None`` for
    any other entry, a check's or a model's correction among them."""

    if knowledge_correction_target(entry) is None:
        return None
    recorded = entry.metadata[KNOWLEDGE_CORRECTION_METADATA_KEY]
    if (
        recorded.get("proposed_by") != "application"
        or type(recorded.get("proposer")) is not str
        or not isinstance(recorded.get("metadata"), dict)
    ):
        return None
    return recorded


def knowledge_correction_target(entry: KnowledgeEntry) -> tuple[KnowledgeRevisionRef, str] | None:
    """The revision ``entry`` proposes to correct and the flag's reason, or ``None`` when
    it is no proposed correction (or one whose id doesn't match what it says it corrects).
    For an edit application code proposed, the reason is the proposer's own words."""

    recorded = entry.metadata.get(KNOWLEDGE_CORRECTION_METADATA_KEY)
    if not isinstance(recorded, dict):
        return None
    entry_id, revision, reason = (
        recorded.get("entry_id"),
        recorded.get("revision"),
        recorded.get("reason"),
    )
    if type(entry_id) is not str or type(revision) is not int or type(reason) is not str:
        return None
    try:
        ref = KnowledgeRevisionRef(entry_id=entry_id, revision=revision)
    except ValueError:
        return None
    if recorded.get("proposed_by") == "application":
        expected = {proposed_edit_id(ref, str(recorded.get("edit_sha256")))}
    else:
        digest = str(recorded.get(_REVISION_SHA256))
        expected = {
            knowledge_correction_id(ref, reason),
            _recreated_correction_id(ref, reason, digest),
        }
    if entry.id not in expected:
        return None
    return ref, reason


def proposed_revision_sha256(proposal: KnowledgeEntry) -> str | None:
    """The digest of the revision that ``proposal``, a proposed change, was made for;
    ``None`` for one written before proposals recorded it."""

    recorded = proposal.metadata.get(KNOWLEDGE_CORRECTION_METADATA_KEY)
    digest = recorded.get(_REVISION_SHA256) if isinstance(recorded, dict) else None
    return digest if type(digest) is str else None


def still_proposed_revision(proposal: KnowledgeEntry, current: KnowledgeEntry) -> bool:
    """Whether ``current`` is the kept revision that ``proposal`` asks to change, and not
    another entry's, created under the same ID after that one was deleted for good. A
    proposal without the digest is held to the ID and the revision number alone."""

    target = knowledge_correction_target(proposal)
    return (
        target is not None
        and (current.id, current.revision) == (target[0].entry_id, target[0].revision)
        and current.status is KnowledgeStatus.ACTIVE
        and proposed_revision_sha256(proposal) in (None, knowledge_revision_sha256(current))
    )


def proposes_retirement(entry: KnowledgeEntry) -> bool:
    """Whether keeping ``entry``, a proposed change, archives the revision it names."""

    return (
        knowledge_correction_target(entry) is not None
        and entry.metadata[KNOWLEDGE_CORRECTION_METADATA_KEY].get("change") == KNOWLEDGE_RETIREMENT
    )


def proposed_change_reason(entry: KnowledgeEntry) -> str | None:
    """Why a model proposed to revise or retire a kept entry, in its words, redacted; ``None``
    for any other entry. A correction that came with a flag has none here: its reason is for
    ``cayu knowledge show``, not the inbox."""

    if knowledge_correction_target(entry) is None:
        return None
    recorded = entry.metadata[KNOWLEDGE_CORRECTION_METADATA_KEY]
    evidence = recorded.get("evidence")
    if recorded.get("proposed_by") != "model" or "change" not in recorded:
        return None
    summary = evidence.get("summary") if isinstance(evidence, dict) else None
    return summary if type(summary) is str else None


def _dated_basis(correction: KnowledgeCorrection, at: datetime) -> list[KnowledgeBasisItem] | None:
    """The correction's basis dated ``at``, or ``None`` when the check gave none."""

    if correction.basis is None:
        return None
    # Dated by the runner, as a confirmation's refreshed items are; the check never says when.
    return [
        KnowledgeBasisItem(
            kind=item.kind,
            reference=item.reference,
            fingerprint=item.fingerprint,
            observed_at=at,
        )
        for item in correction.basis
    ]


def build_knowledge_correction(
    entry: KnowledgeEntry,
    correction: KnowledgeCorrection,
    *,
    reason: str,
    check_id: str,
    evidence: KnowledgeContradictionEvidence,
    at: datetime,
) -> tuple[KnowledgeEntry, list[KnowledgeChunk]]:
    """The pending entry that proposes ``correction`` for ``entry``'s revision, and its
    chunks. Raises ``ValueError`` when the corrected text doesn't fit one entry."""

    return _build(
        entry,
        correction,
        reason=reason,
        check_id=check_id,
        evidence=evidence,
        at=at,
        author=CHECK_CORRECTION_AUTHOR,
    )


def _correction_content_sha256(proposal: KnowledgeEntry) -> str:
    """Digest of what ``proposal`` would publish: its text, title and basis sources with
    their fingerprints (ignoring when each source was observed)."""

    from cayu._validation import canonical_durable_json_bytes

    basis = sorted(
        {(item.kind, item.reference, item.fingerprint) for item in proposal.basis},
        key=lambda item: (item[0], item[1], item[2] is not None, item[2] or ""),
    )
    return hashlib.sha256(
        canonical_durable_json_bytes(
            {
                "text": proposal.text,
                "title": proposal.title,
                "basis": [list(item) for item in basis],
            },
            "knowledge_correction_content",
        )
    ).hexdigest()


def _recorded_dropped_digests(proposal: KnowledgeEntry) -> frozenset[str]:
    """Content digests of wordings a person dropped earlier for this proposal."""

    recorded = proposal.metadata.get(KNOWLEDGE_CORRECTION_METADATA_KEY)
    if not isinstance(recorded, dict):
        return frozenset()
    values = recorded.get(_DROPPED_CONTENT_SHA256S)
    if not isinstance(values, list):
        return frozenset()
    return frozenset(item for item in values if type(item) is str and item)


def _check_correction_owner(proposal: KnowledgeEntry) -> str | None:
    """The check id that wrote ``proposal`` when a check wrote it; ``None`` for a proposal
    from a person, a model or application code."""

    if proposal.created_by_type is not KnowledgeActorType.APP:
        return None
    recorded = proposal.metadata.get(KNOWLEDGE_CORRECTION_METADATA_KEY)
    if not isinstance(recorded, dict):
        return None
    if "proposed_by" in recorded or "change" in recorded:
        return None
    check_id = recorded.get("check_id")
    if type(check_id) is not str or not check_id:
        return None
    if proposal.created_by != f"{KNOWLEDGE_CORRECTION_AUTHOR_PREFIX}{check_id}":
        return None
    return check_id


def _is_model_written_correction(proposal: KnowledgeEntry) -> bool:
    """Whether ``proposal`` was written by a model in a recheck session (``session_id``)."""

    recorded = proposal.metadata.get(KNOWLEDGE_CORRECTION_METADATA_KEY)
    return isinstance(recorded, dict) and bool(recorded.get("session_id"))


def _is_dropped_proposal(proposal: KnowledgeEntry) -> bool:
    """Whether ``proposal`` was archived by a reviewer's drop (never by keeping/applying)."""

    from cayu.knowledge._revision_rules import ARCHIVE_METADATA_KEY, REJECTION_METADATA_KEY

    return (
        proposal.status is KnowledgeStatus.ARCHIVED
        and REJECTION_METADATA_KEY in proposal.metadata
        and ARCHIVE_METADATA_KEY not in proposal.metadata
    )


def _is_reproposing_dropped_check_correction(
    current: KnowledgeEntry, successor: KnowledgeEntry
) -> bool:
    """Whether ``successor`` is a pending check correction replacing its own dropped
    revision ``current`` with a wording that wasn't dropped before."""

    if not _is_dropped_proposal(current) or successor.status is not KnowledgeStatus.PENDING:
        return False
    if _is_model_written_correction(current) or _is_model_written_correction(successor):
        return False
    target = knowledge_correction_target(current)
    if target is None or knowledge_correction_target(successor) != target:
        return False
    check_id = _check_correction_owner(current)
    if check_id is None or _check_correction_owner(successor) != check_id:
        return False
    current_sha = proposed_revision_sha256(current)
    if current_sha is not None and proposed_revision_sha256(successor) != current_sha:
        return False
    required_dropped = _recorded_dropped_digests(current) | {_correction_content_sha256(current)}
    recorded = _recorded_dropped_digests(successor)
    return (
        required_dropped.issubset(recorded)
        and _correction_content_sha256(successor) not in recorded
    )


def _build(
    entry: KnowledgeEntry,
    correction: KnowledgeCorrection,
    *,
    reason: str,
    check_id: str,
    evidence: KnowledgeContradictionEvidence,
    at: datetime,
    author: KnowledgeCorrectionAuthor,
    audience: str | None = None,
    change: str | None = None,
    support: ChangeEvidence | None = None,
    proposal_id: str | None = None,
    dropped: Collection[str] = (),
    previous: KnowledgeEntry | None = None,
) -> tuple[KnowledgeEntry, list[KnowledgeChunk]]:
    from cayu.knowledge._change_evidence import with_rating
    from cayu.knowledge._revision_rules import _copy_chunks_for_revision

    ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
    proposal, chunks = build_revision_proposal(
        entry,
        correction,
        proposal_id=proposal_id or knowledge_correction_id(ref, reason),
        created_by=f"{KNOWLEDGE_CORRECTION_AUTHOR_PREFIX}{check_id}",
        created_by_type=author.actor_type,
        reason=reason,
        record={
            "check_id": check_id,
            "evidence": evidence.model_dump(mode="json"),
            **_written_in(correction),
            **({} if author.applied_by == "check" else {"proposed_by": author.applied_by}),
            **({} if change is None else {"change": change}),
            **({} if support is None else support.record()),
            **({} if not dropped else {_DROPPED_CONTENT_SHA256S: sorted(set(dropped))}),
        },
        at=at,
    )
    if support is not None:
        proposal = with_rating(proposal, support.rated)
    if audience is not None:
        proposal = _with_audience(proposal, audience)
    if previous is not None:
        proposal = proposal.model_copy(
            update={
                "revision": previous.revision + 1,
                "created_at": previous.created_at,
                "updated_at": max(proposal.updated_at, previous.updated_at),
            }
        )
        chunks = _copy_chunks_for_revision(chunks, proposal)
    return proposal, chunks


def build_revision_proposal(
    entry: KnowledgeEntry,
    correction: KnowledgeCorrection,
    *,
    proposal_id: str,
    created_by: str,
    created_by_type: KnowledgeActorType,
    reason: str,
    record: dict[str, Any],
    at: datetime,
) -> tuple[KnowledgeEntry, list[KnowledgeChunk]]:
    """The pending entry that proposes ``correction`` as ``entry``'s next revision, and its
    chunks: a check's or a model's correction, or an edit application code proposes."""

    from cayu.storage.knowledge_indexer import KnowledgeIndexer, KnowledgeIndexRequest

    basis = _dated_basis(correction, at)
    if basis is None:
        basis = list(validity_for_new_text(entry)["basis"])
    built = KnowledgeIndexer().build(
        KnowledgeIndexRequest(
            text=correction.text,
            entry_id=proposal_id,
            namespace=entry.namespace,
            labels=dict(entry.labels),
            kind=entry.kind,
            visibility=entry.visibility,
            status=KnowledgeStatus.PENDING,
            created_by_type=created_by_type,
            created_by=created_by,
            # Who may see an entry, and until when it is kept, decide who may see the
            # proposal too.
            source_type=entry.source_type,
            source_uri=entry.source_uri,
            source_id=entry.source_id,
            expires_at=entry.expires_at,
            title=entry.title if correction.title is None else correction.title,
            metadata={
                KNOWLEDGE_CORRECTION_METADATA_KEY: {
                    "entry_id": entry.id,
                    "revision": entry.revision,
                    _REVISION_SHA256: knowledge_revision_sha256(entry),
                    "reason": reason,
                    "proposed_at": at.isoformat(),
                    **record,
                }
            },
            basis=basis,
            valid_until=entry.valid_until,
        )
    )
    if built.truncated or built.entry_text_truncated:
        raise ValueError("The corrected text is too long for one knowledge entry.")
    return built.entry, list(built.chunks)


def kept_revision(
    proposal: KnowledgeEntry,
    *,
    operation_id: str,
    reviewer_version: str,
    annotations: dict[str, object] | None,
) -> dict[str, Any]:
    """What keeping ``proposal`` publishes as the next revision of the entry it corrects:
    the arguments of ``revise_knowledge_entry``, with what the revision records of the keep.
    An application's edit adds its metadata, its proposer and its reason."""

    from cayu.knowledge._change_evidence import carries_evidence, rating_of

    edit = proposed_edit_record(proposal)
    record: dict[str, Any] = {
        "entry_id": proposal.id,
        "operation_id": operation_id,
        "reviewer_version": reviewer_version,
        "annotations": dict(annotations or {}),
    }
    if edit is not None:
        record |= {"proposer": edit["proposer"], "proposed_reason": edit["reason"]}
    return {
        "text": proposal.text,
        "title": proposal.title,
        "basis": list(proposal.basis),
        "metadata": None if edit is None else edit["metadata"],
        "correction": record,
        # As the reviewer was shown it.
        "rated": rating_of(proposal) if carries_evidence(proposal) else None,
    }


def require_publishable(entry: KnowledgeEntry, revision: dict[str, Any], *, by: str) -> None:
    """Raise ``ValueError`` when ``revision`` (:func:`kept_revision`) can't be the next one
    of ``entry``: its metadata past the bound with what the keep records, say."""

    from pydantic import ValidationError

    from cayu.knowledge._flag_settlement import (
        KnowledgeSettlementRefused,
        _metadata_patch,
        _text_successor,
    )

    try:
        _text_successor(
            entry,
            revision["text"],
            revision["title"],
            by,
            basis=revision["basis"],
            correction=revision["correction"],
            patch=_metadata_patch(revision["metadata"]),
            rated=revision["rated"],
        )
    except ValidationError as exc:
        raise ValueError(exc.errors()[0]["msg"]) from None
    except KnowledgeSettlementRefused as exc:
        raise ValueError(str(exc)) from None


async def write_revision_proposal(
    knowledge: Any,
    entry: KnowledgeEntry,
    proposal: KnowledgeEntry,
    chunks: list[KnowledgeChunk],
    evidence: Sequence[KnowledgeEvidence] = (),
    *,
    expected_revision: int | None = None,
    expected_sha256: str | None = None,
) -> bool:
    """Write ``proposal`` of ``entry``'s revision through ``knowledge`` (a store bound to the
    proposer's scope): ``False`` when another write raced ahead of it (or, for a new
    proposal, one with its id was written before). With ``expected_revision``, appends
    ``proposal`` as the next revision via ``append_entry_revision``. Raises ``ValueError``
    for one nobody could keep or drop, and what the store refuses."""

    from cayu.knowledge._change_evidence import evidence_for
    from cayu.knowledge._proposal_review import LONGEST_REVIEW_OPERATION_ID, require_reviewable
    from cayu.knowledge.publication_contracts import KnowledgePublicationConflict
    from cayu.knowledge.scopes import KnowledgeAccessScope

    bound = getattr(knowledge, "bound_access_scope", None)
    scope = bound() if callable(bound) else None
    written = evidence_for(proposal, evidence)
    require_reviewable(
        proposal,
        chunks,
        scope if isinstance(scope, KnowledgeAccessScope) else KnowledgeAccessScope.privileged(),
        evidence=written,
    )
    # Keeping a retirement publishes no text, only the entry's own archive.
    if not proposes_retirement(proposal):
        require_publishable(
            entry,
            kept_revision(
                proposal,
                operation_id=LONGEST_REVIEW_OPERATION_ID,
                reviewer_version="1",
                annotations=None,
            ),
            by=proposal.created_by,
        )
    try:
        if expected_revision is None:
            await (
                knowledge.create_entry(proposal, chunks, evidence=written)
                if written
                else knowledge.create_entry(proposal, chunks)
            )
        else:
            extra: dict[str, Any] = {}
            if written:
                extra["evidence"] = written
            if expected_sha256 is not None:
                extra["expected_sha256"] = expected_sha256
            await knowledge.append_entry_revision(
                proposal, chunks, expected_revision=expected_revision, **extra
            )
    except (KnowledgeRevisionConflict, KnowledgePublicationConflict):
        return False
    return True


def _with_audience(proposal: KnowledgeEntry, audience: str) -> KnowledgeEntry:
    """``proposal`` recording who its text may be shown to, bound to that text as stored
    (``knowledge_correction_audience``)."""

    from cayu._validation import DURABLE_METADATA_LIMITS, json_utf8_size_within_limit
    from cayu.knowledge.flags import _shareable_audience, knowledge_evidence_audience
    from cayu.notices import bound_text_audience

    def recorded(audience: str) -> dict[str, Any]:
        written = {
            **proposal.metadata[KNOWLEDGE_CORRECTION_METADATA_KEY],
            "audience": bound_text_audience(audience, proposal.text),
        }
        return {**proposal.metadata, KNOWLEDGE_CORRECTION_METADATA_KEY: written}

    # Readable with the proposal, so no predicate digests (``_shareable_audience``).
    metadata = recorded(_shareable_audience(audience))
    if not json_utf8_size_within_limit(metadata, DURABLE_METADATA_LIMITS.max_bytes):
        # Metadata is stored as compact JSON within DURABLE_METADATA_LIMITS; an audience
        # that would take it past that is replaced by the marker, so the proposal is kept.
        metadata = recorded(knowledge_evidence_audience(None))
    return KnowledgeEntry.model_validate({**proposal.model_dump(), "metadata": metadata})


def knowledge_correction_audience(proposal: KnowledgeEntry) -> str | None:
    """Who a proposed correction's text may be shown to (``knowledge_evidence_audience``),
    as the run that wrote it recorded it: ``None`` for one a plain check or a person
    proposed, and the audience of what can't be told for one an agent's recheck wrote
    without an audience, or whose text was changed after it was written.

    The proposal's own metadata keeps it, readable by whoever can read the proposal, so it
    holds only the shapes of the scopes the run read with. A run under resource predicates
    records the audience of what can't be told here; their digests stay with the flag."""

    from cayu.knowledge.flags import knowledge_evidence_audience
    from cayu.notices import NOTICE_TEXT_AUDIENCE_UNKNOWN, audience_of_text

    recorded = proposal.metadata.get(KNOWLEDGE_CORRECTION_METADATA_KEY)
    if not isinstance(recorded, dict):
        return None
    bound = recorded.get("audience")
    if bound is None:
        # A check's recheck run wrote it (a session, and no other proposer named) before
        # audiences were recorded: what it read can't be told.
        written_by_recheck = "session_id" in recorded and "proposed_by" not in recorded
        return knowledge_evidence_audience(None) if written_by_recheck else None
    audience = audience_of_text(bound if isinstance(bound, str) else "", proposal.text)
    if audience == NOTICE_TEXT_AUDIENCE_UNKNOWN:
        return knowledge_evidence_audience(None)
    return audience


async def propose_knowledge_correction(
    knowledge: Any,
    entry: KnowledgeEntry,
    correction: KnowledgeCorrection,
    *,
    reason: str,
    check_id: str,
    evidence: KnowledgeContradictionEvidence,
    at: datetime,
    audience: str | None = None,
    support: ChangeEvidence | None = None,
) -> bool:
    """Write ``correction`` of ``entry``'s revision as a proposal, through ``knowledge``
    (a store bound to the finder's scope). True when it is there now: written, or already
    proposed for this revision and reason, waiting, kept or dropped. Never raises but for
    cancellation: a proposal that can't be written is logged and the flag stands alone.
    ``audience`` is who its text may be shown to: the run's that wrote it
    (:func:`knowledge_correction_audience`). ``support`` is what
    :func:`check_correction_support` found, read here when it isn't given.
    """

    support = support or await check_correction_support(
        knowledge, entry, correction, check_id=check_id, evidence=evidence
    )
    if support is None:
        return False
    return await _propose(
        knowledge,
        entry,
        correction,
        reason=reason,
        check_id=check_id,
        evidence=evidence,
        at=at,
        author=CHECK_CORRECTION_AUTHOR,
        audience=audience,
        support=support,
    )


async def check_correction_support(
    knowledge: Any,
    entry: KnowledgeEntry,
    correction: KnowledgeCorrection,
    *,
    check_id: str,
    evidence: KnowledgeContradictionEvidence,
) -> ChangeEvidence | None:
    """The sources that contradict ``entry`` and stay with a check's ``correction``, and its
    confidence: all but those the check's ``evidence`` or the correction's own basis names.
    ``None`` when they can't be read: the correction isn't written then, since nobody would
    learn what it left out."""

    from cayu.knowledge._change_evidence import check_correction_evidence

    try:
        return await check_correction_evidence(
            knowledge,
            entry,
            named=evidence.source,
            basis=[(item.kind, item.reference) for item in correction.basis or ()],
        )
    except Exception as error:
        _LOG.info(
            "Knowledge check %r couldn't read the evidence of %s@%d, so its correction isn't "
            "written: %s",
            check_id,
            entry.id,
            entry.revision,
            type(error).__name__,
        )
        return None


async def _propose(
    knowledge: Any,
    entry: KnowledgeEntry,
    correction: KnowledgeCorrection,
    *,
    reason: str,
    check_id: str,
    evidence: KnowledgeContradictionEvidence,
    at: datetime,
    author: KnowledgeCorrectionAuthor,
    audience: str | None = None,
    change: str | None = None,
    support: ChangeEvidence | None = None,
) -> bool:
    ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
    rows = () if support is None else support.rows

    def build(
        proposal_id: str,
        *,
        dropped: Collection[str] = (),
        previous: KnowledgeEntry | None = None,
    ) -> tuple[KnowledgeEntry, list[KnowledgeChunk]]:
        return _build(
            entry,
            correction,
            reason=reason,
            check_id=check_id,
            evidence=evidence,
            at=at,
            author=author,
            audience=audience,
            change=change,
            support=support,
            proposal_id=proposal_id,
            dropped=dropped,
            previous=previous,
        )

    async def write(
        proposal_id: str,
        *,
        dropped: Collection[str] = (),
        previous: KnowledgeEntry | None = None,
    ) -> bool:
        proposal, chunks = build(proposal_id, dropped=dropped, previous=previous)
        return await write_revision_proposal(
            knowledge,
            entry,
            proposal,
            chunks,
            rows,
            expected_revision=None if previous is None else previous.revision,
            expected_sha256=None if previous is None else knowledge_revision_sha256(previous),
        )

    async def look() -> tuple[str, KnowledgeEntry | None]:
        if (read := _reviewer_read(knowledge)) is not None:
            try:
                return await find_knowledge_correction(read, entry, reason)
            except Exception as error:
                _unknown_proposal(ref, error)
        return knowledge_correction_id(ref, reason), None

    try:
        new_digest: str | None = None
        seen: set[tuple[str, int | None, str | None]] = set()
        while True:
            # Looked up first: an archived proposal is out of the finder's own scope, which
            # refuses a write over it without saying whose it is.
            proposal_id, found = await look()
            state = (
                proposal_id,
                None if found is None else found.revision,
                None if found is None else knowledge_revision_sha256(found),
            )
            if state in seen:
                break
            seen.add(state)
            if found is None:
                if await write(proposal_id):
                    break
                continue
            # Only a deterministic check may replace or re-propose its own correction: never
            # one from a person, a model (including an agent recheck, which carries a
            # ``session_id``), application code or another check.
            if (
                author.applied_by != "check"
                or correction.session_id is not None
                or _is_model_written_correction(found)
                or _check_correction_owner(found) != check_id
                or knowledge_correction_target(found) != (ref, reason)
                or _made_for(found, entry) is False
            ):
                break
            if new_digest is None:
                new_digest = _correction_content_sha256(build(proposal_id)[0])
            if found.status is KnowledgeStatus.PENDING:
                dropped = _recorded_dropped_digests(found)
                if new_digest in dropped or new_digest == _correction_content_sha256(found):
                    break
                if await write(proposal_id, dropped=dropped, previous=found):
                    break
                continue
            if _is_dropped_proposal(found):
                dropped = _recorded_dropped_digests(found) | {_correction_content_sha256(found)}
                if new_digest in dropped:
                    break
                if await write(proposal_id, dropped=dropped, previous=found):
                    break
                continue
            break
    except Exception as error:
        # Out of the finder's scope (one that admits no pending entries), a store that
        # requires a basis the correction and the revision lack, a text too long for an
        # entry or its review, or a store that writes no entries: the flag is raised all the
        # same.
        _LOG.info(
            "Knowledge check %r found %s@%d wrong with a correction it couldn't propose: %s",
            check_id,
            entry.id,
            entry.revision,
            type(error).__name__,
        )
        return False
    return True


def _written_in(correction: KnowledgeCorrection) -> dict[str, Any]:
    """The recheck session whose model wrote the correction, when one did."""

    return {} if correction.session_id is None else {"session_id": correction.session_id}


async def apply_knowledge_correction(
    knowledge: Any,
    entry: KnowledgeEntry,
    correction: KnowledgeCorrection,
    *,
    reason: str,
    check_id: str,
    evidence: KnowledgeContradictionEvidence,
    at: datetime,
    activation: dict[str, Any] | None = None,
    title: str | None = None,
    support: ChangeEvidence | None = None,
) -> bool:
    """Publish ``correction`` as ``entry``'s next revision at once, through ``knowledge``
    (a store bound to the finder's scope), as the check that found it: the same edit a
    person's keep of a proposal makes (``revise_knowledge_entry``), fenced to the revision
    the check judged, with the check's basis dated ``at``. The edit records what it
    corrected (:func:`knowledge_correction_applied` reads it), the title of the check's
    flag (``title``) and, when the application's rule for new knowledge decided it, that
    decision (``activation``).

    True when it was published. Never raises but for cancellation: an edit that is refused
    (the entry changed or was archived meanwhile, a scope that can't write it, a basis the
    store requires and neither the correction nor the revision gives, a text too long) is
    logged, and the flag stands alone. ``support`` is as for
    :func:`propose_knowledge_correction`.
    """

    support = support or await check_correction_support(
        knowledge, entry, correction, check_id=check_id, evidence=evidence
    )
    if support is None:
        return False
    return await _apply(
        knowledge,
        entry,
        correction,
        reason=reason,
        check_id=check_id,
        evidence=evidence,
        at=at,
        activation=activation,
        title=title,
        author=CHECK_CORRECTION_AUTHOR,
        support=support,
    )


async def _apply(
    knowledge: Any,
    entry: KnowledgeEntry,
    correction: KnowledgeCorrection,
    *,
    reason: str,
    check_id: str,
    evidence: KnowledgeContradictionEvidence,
    at: datetime,
    activation: dict[str, Any] | None,
    title: str | None,
    author: KnowledgeCorrectionAuthor,
    support: ChangeEvidence | None = None,
) -> bool:
    from cayu.knowledge._cannot_tell_flags import cannot_tell_settlement
    from cayu.knowledge._flag_settlement import KnowledgeSettlementRefused, revise_knowledge_entry
    from cayu.knowledge.checks import current_knowledge_checks

    # Where the checks bound here ask people (at use, and the knowledge tools): the
    # question about the revision this replaces is resolved there. Unbound (a scheduled
    # pass), that pass settles it.
    bound = current_knowledge_checks()
    record = _applied_record(
        entry,
        correction,
        reason,
        check_id,
        evidence,
        at,
        activation,
        title=title,
        applied_by=author.applied_by,
        support=support,
    )
    try:
        await revise_knowledge_entry(
            knowledge,
            entry,
            text=correction.text,
            title=correction.title,
            expected_revision=entry.revision,
            by=f"{KNOWLEDGE_CORRECTION_AUTHOR_PREFIX}{check_id}",
            basis=_dated_basis(correction, at),
            correction=record,
            evidence=() if support is None else support.rows,
            rated=None if support is None else support.rated,
            settle=None
            if bound is None
            else cannot_tell_settlement(bound.notices, bound.writer, bound.checks),
        )
    except KnowledgeSettlementRefused as refused:
        _LOG.info(
            "Knowledge check %r found %s@%d wrong but couldn't publish its correction (%s): %s",
            check_id,
            entry.id,
            entry.revision,
            refused.kind,
            str(refused).splitlines()[0],
        )
        return False
    except Exception as error:
        # A store or scope that refuses the write some other way: the flag stands alone.
        _LOG.info(
            "Knowledge check %r found %s@%d wrong but couldn't publish its correction: %s",
            check_id,
            entry.id,
            entry.revision,
            type(error).__name__,
        )
        return False
    return True


def _applied_record(
    entry: KnowledgeEntry,
    correction: KnowledgeCorrection,
    reason: str,
    check_id: str,
    evidence: KnowledgeContradictionEvidence,
    at: datetime,
    activation: dict[str, Any] | None = None,
    title: str | None = None,
    *,
    applied_by: KnowledgeCorrector = "check",
    support: ChangeEvidence | None = None,
) -> dict[str, Any]:
    """What the edit a check's correction makes records beside who edited."""

    record: dict[str, Any] = {
        "applied_by": applied_by,
        "check_id": check_id,
        "revision": entry.revision,
        "reason": reason,
        "evidence": evidence.model_dump(mode="json"),
        "found_at": at.isoformat(),
        **_written_in(correction),
        **({} if support is None else support.record()),
    }
    if title is not None:
        # The flag's title, so the corrected revision can say why after the flag settles.
        record["title"] = title
    if activation is not None:
        record["activation"] = activation
    return record


async def decide_knowledge_correction(
    knowledge: Any,
    entry: KnowledgeEntry,
    correction: KnowledgeCorrection,
    *,
    reason: str,
    check_id: str,
    evidence: KnowledgeContradictionEvidence,
    at: datetime,
    governance: KnowledgeGovernanceConfig,
    activation_policy: KnowledgeActivationPolicy | None,
    support: ChangeEvidence | None = None,
) -> tuple[KnowledgeActivationDisposition, dict[str, Any]] | None:
    """Ask the application's rule for new knowledge (``governance`` and its
    ``activation_policy``, as its knowledge tools are given them) whether ``correction``
    of ``entry`` may be published without review.

    The policy is shown the exact revision the correction would become, as a pending
    candidate, from the source a model's note has when a model wrote the correction
    (``KnowledgeCorrection.session_id``) and the curator's otherwise: a check is the
    application's own code. Its scope is the finder's. Returns the disposition and what
    the edit records of it, or ``None`` when the rule couldn't be asked or failed: the
    finder's scope isn't known, the candidate can't be built, or the policy failed,
    timed out or answered out of turn. Then the correction is proposed. ``support`` is as
    for :func:`propose_knowledge_correction`.
    """

    support = support or await check_correction_support(
        knowledge, entry, correction, check_id=check_id, evidence=evidence
    )
    if support is None:
        return None
    return await _decide(
        knowledge,
        entry,
        correction,
        reason=reason,
        check_id=check_id,
        evidence=evidence,
        at=at,
        governance=governance,
        activation_policy=activation_policy,
        author=CHECK_CORRECTION_AUTHOR,
        support=support,
    )


@dataclass(frozen=True, slots=True)
class _RuleCandidate:
    """What the application's rule is shown: the revision that would follow, or the entry a
    model asks to retire, with that request."""

    entry: KnowledgeEntry
    chunks: list[KnowledgeChunk]
    evidence: list[KnowledgeEvidence]
    retirement: KnowledgeRetirementAsked | None = None


#: What the rule said, and what a change it agrees to records of it.
_Decided = tuple["KnowledgeActivationDisposition", dict[str, Any]]


async def _decide(
    knowledge: Any,
    entry: KnowledgeEntry,
    correction: KnowledgeCorrection,
    *,
    reason: str,
    check_id: str,
    evidence: KnowledgeContradictionEvidence,
    at: datetime,
    governance: KnowledgeGovernanceConfig,
    activation_policy: KnowledgeActivationPolicy | None,
    author: KnowledgeCorrectionAuthor,
    support: ChangeEvidence | None = None,
) -> _Decided | None:
    """``decide_knowledge_correction`` for ``author``. A model's replacement is shown to
    the rule as the model wrote it (``author.actor_type`` and ``author.name``), not as the
    revision's own author: a rule that trusts what a person wrote must not pass a model's
    rewrite of it."""

    async def candidate() -> _RuleCandidate:
        from cayu.knowledge._change_evidence import evidence_for
        from cayu.knowledge._flag_settlement import _text_successor

        successor, chunks = _text_successor(
            entry,
            correction.text,
            correction.title,
            f"{KNOWLEDGE_CORRECTION_AUTHOR_PREFIX}{check_id}",
            basis=_dated_basis(correction, at),
            correction=_applied_record(
                entry,
                correction,
                reason,
                check_id,
                evidence,
                at,
                applied_by=author.applied_by,
                support=support,
            ),
            rated=None if support is None else support.rated,
        )
        if author.applied_by != "check":
            successor = successor.model_copy(
                update={
                    "created_by_type": author.actor_type,
                    "created_by": author.name or f"{KNOWLEDGE_CORRECTION_AUTHOR_PREFIX}{check_id}",
                }
            )
        return _RuleCandidate(
            successor, chunks, evidence_for(successor, () if support is None else support.rows)
        )

    return await _ask_rule(
        knowledge,
        entry,
        candidate,
        reason=reason,
        check_id=check_id,
        session_id=correction.session_id,
        governance=governance,
        activation_policy=activation_policy,
    )


async def _ask_rule(
    knowledge: Any,
    entry: KnowledgeEntry,
    candidate: Callable[[], Awaitable[_RuleCandidate]],
    *,
    reason: str,
    check_id: str,
    session_id: str | None,
    governance: KnowledgeGovernanceConfig,
    activation_policy: KnowledgeActivationPolicy | None,
) -> _Decided | None:
    """What the application's rule for new knowledge says to changing ``entry``, shown
    ``candidate()``; ``None`` when it couldn't be asked or failed."""

    from cayu.knowledge.activation_contracts import (
        KnowledgeActivationSource,
        prepare_knowledge_activation_request,
    )
    from cayu.knowledge.governance import decide_knowledge_activation
    from cayu.knowledge.scopes import KnowledgeAccessScope

    bound = getattr(knowledge, "bound_access_scope", None)
    scope = bound() if callable(bound) else None
    if not isinstance(scope, KnowledgeAccessScope):
        return None
    ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
    asked = False
    try:
        shown = await candidate()
        request = prepare_knowledge_activation_request(
            shown.entry,
            shown.chunks,
            evidence=shown.evidence,
            access_scope=scope,
            operation_id=f"knowledge-correction:{knowledge_correction_id(ref, reason)}",
            governance_mode=governance.mode,
            source=(
                KnowledgeActivationSource.CURATOR
                if session_id is None
                else KnowledgeActivationSource.MODEL_TOOL
            ),
            expected_revision=entry.revision,
            retirement=shown.retirement,
        )
        asked = True
        authority = await decide_knowledge_activation(
            request, config=governance, policy=activation_policy
        )
    except asyncio.CancelledError:
        raise
    except Exception as error:
        # A proposal that waits because of this looks like one the rule left to a person.
        _LOG.warning(
            "The rule for new knowledge %s %r's change of %s@%d, so it is proposed: %s",
            "couldn't decide" if asked else "wasn't asked about",
            check_id,
            entry.id,
            entry.revision,
            getattr(error, "code", type(error).__name__),
        )
        return None
    decision = authority.decision
    return decision.disposition, {
        "policy_identity": decision.policy_identity,
        "policy_version": decision.policy_version,
        "code": decision.code,
    }


@dataclass(frozen=True)
class KnowledgeCorrectionApplied:
    """What a revision a check published without review corrected: the revision it
    replaced, the flag's reason and the check."""

    corrected: KnowledgeRevisionRef
    reason: str
    check_id: str
    #: The title of the flag the check raised, when the record has it.
    title: str | None = None
    #: What wrote it: a check, or a model through a tool named by ``check_id``.
    applied_by: KnowledgeCorrector = "check"


def knowledge_correction_applied(entry: KnowledgeEntry) -> KnowledgeCorrectionApplied | None:
    """What ``entry``'s revision corrected, when a check's correction published it
    without review (:func:`apply_knowledge_correction`); ``None`` for any other revision,
    a person's keep of a proposal among them. Read from the revision's own edit record,
    which a later revision carries over, so only the revision right after the one it
    corrected counts."""

    from cayu.knowledge._flag_settlement import KNOWLEDGE_EDIT_METADATA_KEY

    edit = entry.metadata.get(KNOWLEDGE_EDIT_METADATA_KEY)
    record = edit.get("correction") if isinstance(edit, dict) else None
    if not isinstance(edit, dict) or not isinstance(record, dict):
        return None
    check_id, revision, reason = (
        record.get("check_id"),
        record.get("revision"),
        record.get("reason"),
    )
    applied_by = record.get("applied_by")
    if (
        (applied_by != "check" and applied_by != "model")
        or type(check_id) is not str
        or type(revision) is not int
        or type(reason) is not str
        or revision != entry.revision - 1
        or edit.get("previous_revision") != revision
        or edit.get("edited_by") != f"{KNOWLEDGE_CORRECTION_AUTHOR_PREFIX}{check_id}"
    ):
        return None
    title = record.get("title")
    return KnowledgeCorrectionApplied(
        corrected=KnowledgeRevisionRef(entry_id=entry.id, revision=revision),
        reason=reason,
        check_id=check_id,
        title=title if isinstance(title, str) else None,
        applied_by=applied_by,
    )


def repeats_own_correction(
    entry: KnowledgeEntry, check_id: str, correction: KnowledgeCorrection
) -> bool:
    """Whether publishing ``correction`` of ``entry`` would replace a revision this same
    check's correction published without showing that what it rests on changed since.
    Such a correction is proposed for review instead, so a check that flips between two
    answers writes no revision on every run.

    A revision no check's correction published, or another check's, never counts. For the
    check's own, a change is shown only by a source both name (the same kind and
    reference) with a fingerprint on each side, and the two differ: the source the
    revision was written from has changed. Anything else counts as nothing changed: no
    basis in the correction, no fingerprints on either side, the same fingerprints, or
    other sources named (a list of sources that changes proves nothing about them).
    """

    applied = knowledge_correction_applied(entry)
    if applied is None or applied.check_id != check_id:
        return False
    written = {(item.kind, item.reference): item.fingerprint for item in entry.basis}
    for item in correction.basis or ():
        before = written.get((item.kind, item.reference))
        if before is not None and item.fingerprint is not None and before != item.fingerprint:
            return False
    return True


async def applied_knowledge_correction(
    knowledge: Any, ref: KnowledgeRevisionRef, reason: str
) -> KnowledgeEntry | None:
    """The revision a check's correction of ``ref`` for ``reason`` became, while it is the
    entry's current, kept revision, read through ``knowledge`` in the reader's scope;
    ``None`` otherwise."""

    found = await knowledge.get_entry(ref.entry_id)
    if not isinstance(found, KnowledgeEntry) or found.status is not KnowledgeStatus.ACTIVE:
        return None
    applied = knowledge_correction_applied(found)
    if applied is None or (applied.corrected, applied.reason) != (ref, reason):
        return None
    return found


async def knowledge_correction_proposed(
    knowledge: Any, entry: KnowledgeEntry, reason: str
) -> bool | None:
    """Whether a correction of ``entry``'s revision was proposed for ``reason``, whatever
    became of it (waiting, kept or dropped), read as a reviewer of the finder's scope reads
    it: that scope plus its archived entries (``knowledge_review_scope``), so a person's
    drop is seen by a finder whose own scope admits no archived entries.

    ``None`` when that can't be told: ``knowledge`` has no review read, the review scope
    admits no pending entries (a waiting proposal would be out of sight), or the read
    failed. A caller then treats the correction as one a person may have.
    """

    read = _reviewer_read(knowledge)
    if read is None:
        return None
    ref = KnowledgeRevisionRef(entry_id=entry.id, revision=entry.revision)
    try:
        _, found = await find_knowledge_correction(read, entry, reason)
    except Exception as error:
        return _unknown_proposal(ref, error)
    return _proposes(found, ref)


def _reviewer_read(knowledge: Any) -> Callable[[str], Awaitable[Any]] | None:
    """How a reviewer of ``knowledge``'s scope reads an entry, archived ones too; ``None``
    when it has no such read or the scope admits no pending entries."""

    from cayu.knowledge.base import KnowledgeStore
    from cayu.knowledge.scopes import KnowledgeAccessScope, knowledge_review_scope

    bound = getattr(knowledge, "bound_access_scope", None)
    scope = bound() if callable(bound) else None
    if not isinstance(scope, KnowledgeAccessScope):
        return None
    review_scope = knowledge_review_scope(scope)
    if KnowledgeStatus.PENDING not in review_scope.allowed_statuses:
        return None
    can_read = getattr(knowledge, "_can_review_read", None)
    if callable(can_read) and not can_read():
        return None
    read = getattr(knowledge, "get_review_entry", None)
    if callable(read):
        return read
    if isinstance(knowledge, KnowledgeStore):

        async def read_entry(entry_id: str) -> Any:
            return await knowledge.get_entry(entry_id, access_scope=review_scope)

        return read_entry
    return None


def _unknown_proposal(ref: KnowledgeRevisionRef, error: Exception) -> None:
    _LOG.info(
        "What was proposed for %s@%d couldn't be read: %s",
        ref.entry_id,
        ref.revision,
        type(error).__name__,
    )


def _proposes(found: Any, ref: KnowledgeRevisionRef) -> bool:
    target = knowledge_correction_target(found) if isinstance(found, KnowledgeEntry) else None
    return target is not None and target[0] == ref


async def revision_proposed(
    knowledge: Any, proposal_id: str, ref: KnowledgeRevisionRef
) -> bool | None:
    """:func:`knowledge_correction_proposed` for the edit ``proposal_id`` of ``ref``."""

    read = _reviewer_read(knowledge)
    if read is None:
        return None
    try:
        return _proposes(await read(proposal_id), ref)
    except Exception as error:
        return _unknown_proposal(ref, error)


async def reviewed_entry(knowledge: Any, entry_id: str) -> KnowledgeEntry | None:
    """``entry_id`` as a reviewer of this scope reads it, archived too, or ``None`` when it
    can't be read. Then a change is only proposed: ``settle_model_knowledge_correction``
    makes none at once unless it can tell that nobody decided on it before."""

    try:
        found = await knowledge.get_review_entry(entry_id)
    except Exception as error:
        _LOG.info("%r couldn't be read as its reviewer: %s", entry_id, type(error).__name__)
        return None
    return found if isinstance(found, KnowledgeEntry) else None


def pending_knowledge_correction(
    found: Any, ref: KnowledgeRevisionRef, reason: str
) -> KnowledgeEntry | None:
    """``found``, the correction the reader's scope has (:func:`correction_among`), if it
    waits for review; ``None`` when there is none, it was kept or dropped, or the reader
    can't see it."""

    if not isinstance(found, KnowledgeEntry) or found.status is not KnowledgeStatus.PENDING:
        return None
    if knowledge_correction_target(found) != (ref, reason):
        return None
    return found


ModelCorrectionOutcome = Literal[
    "proposed", "already_proposed", "applied", "rejected", "unchanged", "not_written"
]


async def settle_model_knowledge_correction(
    knowledge: Any,
    entry: KnowledgeEntry,
    correction: KnowledgeCorrection,
    *,
    reason: str,
    tool: str,
    evidence: KnowledgeContradictionEvidence,
    at: datetime,
    author: KnowledgeCorrectionAuthor,
    title: str,
    governance: KnowledgeGovernanceConfig | None = None,
    activation_policy: KnowledgeActivationPolicy | None = None,
    may_publish: Callable[[], Awaitable[bool]] | None = None,
    change: str | None = None,
    support: ChangeEvidence | None = None,
) -> ModelCorrectionOutcome:
    """Propose a model's ``correction`` of ``entry``'s revision, or publish it.

    ``tool`` names the tool, recorded where a check gives its id. It is published as the
    entry's next revision only when ``governance`` and ``activation_policy`` are given, no
    correction was proposed for the revision and reason before, the rule activates the
    model's replacement (shown as ``author`` wrote it), and ``may_publish``, asked just
    before the write, still agrees. Otherwise it is proposed for review, or written not at
    all when the rule rejects it or it says what the revision already says.

    ``change`` is :data:`KNOWLEDGE_REVISION` when the model asked for it without a flag. A
    model that asks to retire the entry has ``cayu.knowledge._model_retirements``.

    ``support`` is what the new text rests on (``cayu.knowledge._change_evidence``). Without
    it the text cites nothing, and what is on record against the old one stays.
    """

    from cayu.knowledge._change_evidence import change_evidence, rated_confidence
    from cayu.knowledge.activation_contracts import KnowledgeActivationDisposition

    author = _require_author(author)
    if author.applied_by == "check":
        raise ValueError("A model's correction needs a model's author.")
    if correction.text == entry.text and correction.title in (None, entry.title):
        return "unchanged"
    found: dict[str, Any] = {"reason": reason, "check_id": tool, "evidence": evidence, "at": at}
    proposed = await knowledge_correction_proposed(knowledge, entry, reason)
    if proposed is True:
        # One was proposed for this revision before: it waits, or a person decided it.
        return "already_proposed"
    if support is None:
        try:
            support = await change_evidence(knowledge, entry)
            support = replace(support, rated=rated_confidence(entry, support))
        except Exception as error:
            _LOG.info(
                "%r couldn't read the evidence of %s@%d, so its change isn't written: %s",
                tool,
                entry.id,
                entry.revision,
                type(error).__name__,
            )
            return "not_written"
    found["support"] = support
    if governance is not None and proposed is False:
        decided = await _decide(
            knowledge,
            entry,
            correction,
            governance=governance,
            activation_policy=activation_policy,
            author=author,
            **found,
        )
        if decided is not None:
            disposition, activation = decided
            if disposition is KnowledgeActivationDisposition.REJECT:
                return "rejected"
            if disposition is KnowledgeActivationDisposition.ACTIVATE and (
                may_publish is None or await may_publish()
            ):
                published = await _apply(
                    knowledge,
                    entry,
                    correction,
                    activation=activation,
                    title=title,
                    author=author,
                    **found,
                )
                return "applied" if published else "not_written"
    written = await _propose(knowledge, entry, correction, author=author, change=change, **found)
    return "proposed" if written else "not_written"


__all__ = [
    "CHECK_CORRECTION_AUTHOR",
    "KNOWLEDGE_CORRECTION_APPLIED_ANNOTATION",
    "KNOWLEDGE_CORRECTION_AUTHOR_PREFIX",
    "KNOWLEDGE_CORRECTION_METADATA_KEY",
    "KNOWLEDGE_RETIREMENT",
    "KNOWLEDGE_REVISION",
    "KnowledgeCorrectionApplied",
    "KnowledgeCorrectionAuthor",
    "KnowledgeCorrector",
    "ModelCorrectionOutcome",
    "applied_knowledge_correction",
    "apply_knowledge_correction",
    "build_knowledge_correction",
    "decide_knowledge_correction",
    "find_knowledge_correction",
    "knowledge_correction_applied",
    "knowledge_correction_audience",
    "knowledge_correction_id",
    "knowledge_correction_proposed",
    "knowledge_correction_target",
    "model_correction_author",
    "pending_knowledge_correction",
    "propose_knowledge_correction",
    "proposed_change_reason",
    "proposed_edit_id",
    "proposed_edit_record",
    "proposes_retirement",
    "repeats_own_correction",
    "settle_model_knowledge_correction",
]

"""Edits application code proposes for kept knowledge, for a person to keep or drop.

An application that keeps reviewed knowledge in step with a source of its own (a file
people edit, a table, a document) proposes the source's new wording here. The edit waits
with the application's other proposals (the inbox, ``cayu knowledge list --status
pending``), and the entry stays as it is until a person keeps it::

    from cayu.knowledge.edits import propose_knowledge_edit

    entry = await store.get_entry("refund-window")
    if entry.metadata.get("facts_sha256") != fact.sha256:
        await propose_knowledge_edit(
            store,
            entry,
            text=fact.text,
            proposer="facts-file",
            reason="facts.md now says ten days.",
            metadata={"facts_sha256": fact.sha256},
        )

An edit changes the text: that is what a person is asked to judge. With it may come a title,
what the text rests on and metadata. A change of those alone isn't proposed.

Keeping it publishes ``text``, ``title`` and ``basis`` as the entry's next revision in the
reviewer's name, as keeping a check's correction does (``cayu.knowledge.corrections``), and
that revision takes ``metadata`` and records the proposer and the reason. So the kept
revision itself says which source wording it came from, and the application needs no record
of its own to tell whether a wording is new.

An edit is proposed once: its id comes from the revision, the proposer, the reason and
everything else the edit would write, so proposing it again, after a crash or on the next
pass, writes nothing, whether the first one waits, was kept or was dropped. A different
wording or reason, or the same edit of a later revision, is a new proposal, so leave out of
the reason what changes on every pass, such as the time. So is the same edit of an entry
created again under the ID of one that was deleted for good. When the entry changes while an
edit waits, the edit can only be dropped, as any correction of a replaced revision.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, Literal

from cayu._validation import canonical_durable_json_bytes
from cayu._validation import require_durable_clean_nonblank as require_clean_nonblank
from cayu.knowledge._revision_rules import _require_expected_digest
from cayu.knowledge.corrections import (
    build_revision_proposal,
    proposed_edit_id,
    revision_proposed,
    write_revision_proposal,
)
from cayu.knowledge.records import (
    KnowledgeActorType,
    KnowledgeEntry,
    KnowledgeRevisionConflict,
    KnowledgeRevisionRef,
    KnowledgeStatus,
    knowledge_revision_sha256,
)

if TYPE_CHECKING:
    from cayu.knowledge.base import KnowledgeStore
    from cayu.knowledge.checks import KnowledgeBasisRefresh
    from cayu.knowledge.scopes import KnowledgeAccessScope

KnowledgeEditOutcome = Literal["proposed", "already_proposed", "unchanged"]


@dataclass(frozen=True)
class KnowledgeEditProposal:
    """What :func:`propose_knowledge_edit` did.

    ``proposed``: the edit waits for review as the entry ``proposal_id``.
    ``already_proposed``: this very edit of this revision was proposed before, under the
    same id; it waits, was kept or was dropped. ``unchanged``: the revision already has this
    text, so there is nothing to review and nothing was written.
    """

    outcome: KnowledgeEditOutcome
    proposal_id: str | None = None


async def propose_knowledge_edit(
    store: KnowledgeStore,
    entry: KnowledgeEntry,
    *,
    text: str,
    proposer: str,
    reason: str,
    title: str | None = None,
    basis: Iterable[KnowledgeBasisRefresh] | None = None,
    metadata: Mapping[str, Any] | None = None,
    access_scope: KnowledgeAccessScope | None = None,
) -> KnowledgeEditProposal:
    """Propose ``text`` (and ``title``) as the next revision of kept ``entry``.

    ``entry`` is the revision the edit was written for, exactly as read. It must still be the
    entry's current, kept revision in this scope, and the edit is kept only while it is.
    ``proposer`` names the part of the application that proposes, and ``reason`` tells the
    reviewer why, in words; the proposer can't be the person who keeps it. ``basis`` is what
    the new text rests on (``None`` keeps the revision's sources without their fingerprints,
    as any edit of the text does). ``metadata`` sets the keys it names on the revision the
    edit becomes, and removes those it gives ``None``; keys Cayu writes are refused.

    Raises ``KnowledgeRevisionConflict`` when the entry changed since it was read, or was
    deleted and created again (``recreated``), or when ``entry`` isn't as it was read,
    ``ValueError`` for an entry that isn't kept, or isn't there, and for an edit that can't be
    one revision of it or that a review couldn't keep or drop, and what the store raises for a
    write it refuses (``PermissionError`` for a scope that admits no pending entries,
    ``KnowledgeBasisRequired``).
    """

    from cayu.knowledge._flag_settlement import (
        KnowledgeSettlementRefused,
        _holds_text,
        _metadata_patch,
    )
    from cayu.knowledge.checks import KnowledgeCorrection, scoped_knowledge_reader
    from cayu.storage.knowledge_indexer import knowledge_source_hash

    proposer = require_clean_nonblank(proposer, "proposer")
    reason = require_clean_nonblank(reason, "reason")
    # The same bounds on text, title and basis as a check's correction.
    edit = KnowledgeCorrection(
        text=text, title=title, basis=None if basis is None else tuple(basis)
    )
    try:
        patch = _metadata_patch(metadata) or {}
    except KnowledgeSettlementRefused as refused:
        raise ValueError(str(refused)) from None
    # Everything below reads and writes in the proposer's scope, and builds on the revision
    # as the store has it, never on the caller's copy of it.
    knowledge = scoped_knowledge_reader(store, access_scope)
    current = await knowledge.get_entry(entry.id)
    if not isinstance(current, KnowledgeEntry):
        raise ValueError(f"Knowledge entry {entry.id!r} isn't there in this scope.")
    if current.revision != entry.revision:
        raise KnowledgeRevisionConflict(
            entry.id, expected_revision=entry.revision, actual_revision=current.revision
        )
    if current.status is not KnowledgeStatus.ACTIVE:
        raise ValueError(
            f"Knowledge entry {entry.id!r} is {current.status.value}; only a kept entry is edited."
        )
    # An ID and a revision number also name an entry created again after a hard delete, and
    # only the whole revision tells the two apart.
    revision_sha256 = knowledge_revision_sha256(entry)
    _require_expected_digest(current, revision_sha256)
    if _holds_text(current, edit.text, knowledge_source_hash(edit.text)):
        return KnowledgeEditProposal("unchanged")
    ref = KnowledgeRevisionRef(entry_id=current.id, revision=current.revision)
    digest = hashlib.sha256(
        canonical_durable_json_bytes(
            {
                "proposer": proposer,
                "reason": reason,
                "edit": edit.model_dump(mode="json"),
                "metadata": patch,
                # Another entry created under the same ID is asked about on its own.
                "revision_sha256": revision_sha256,
            },
            "knowledge_edit",
        )
    ).hexdigest()
    proposal_id = proposed_edit_id(ref, digest)
    if await revision_proposed(knowledge, proposal_id, ref):
        return KnowledgeEditProposal("already_proposed", proposal_id)
    proposal, chunks = build_revision_proposal(
        current,
        edit,
        proposal_id=proposal_id,
        created_by=proposer,
        created_by_type=KnowledgeActorType.APP,
        reason=reason,
        record={
            "proposed_by": "application",
            "proposer": proposer,
            "edit_sha256": digest,
            "metadata": patch,
        },
        at=datetime.now(UTC),
    )
    written = await write_revision_proposal(knowledge, current, proposal, chunks)
    return KnowledgeEditProposal("proposed" if written else "already_proposed", proposal_id)


__all__ = ["KnowledgeEditOutcome", "KnowledgeEditProposal", "propose_knowledge_edit"]

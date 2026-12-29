"""Reading what a SQL knowledge store holds about one entry before it is erased.

A proposed change names the entry it changes in its metadata, and the revision that keeping it
published names the proposal. No index covers either, so finding them reads the metadata of
every revision; that happens only when somebody asks what an erasure would do.

An entry that was pruned as expired is gone, but the receipt of its activation keeps it whole,
so pruned entries are found by what their receipts say.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

from cayu.knowledge._access_rules import (
    _knowledge_scope_allows_maintenance_access_snapshot,
    _parse_knowledge_maintenance_access_snapshot_json,
)
from cayu.knowledge.changes import KnowledgeErasureFootprint
from cayu.knowledge.maintenance_erasure import LatestRemoval
from cayu.knowledge.records import KnowledgeEntry, KnowledgeEvidence, copy_knowledge_entry
from cayu.knowledge.scopes import KnowledgeAccessScope

_METADATA = {
    "changes": ("cayu:correction", "entry_id"),
    "kept": ("cayu:revision_edit", "correction", "entry_id"),
    "change_session": ("cayu:correction", "session_id"),
    "session": ("session_id",),
}
_PRUNED = (
    "FROM cayu_knowledge_activation_receipts AS receipt "
    "JOIN cayu_knowledge_activation_retirements AS pruned ON pruned.entry_id = receipt.entry_id"
)
_RELATIONS = "FROM cayu_knowledge_relations WHERE subject_entry_id = {id} OR object_entry_id = {id}"
#: What a store holds about one entry, by name. ``{id}`` is the entry's id, ``{source}``
#: whether a proposal names it as a source, ``{access}`` who may see that proposal,
#: ``{replacement}`` the entry that proposal makes, ``{pruned_changes}`` and ``{pruned_cites}``
#: what a pruned entry's receipt says it changed and whether it cited the entry, and the
#: others are texts in a revision's metadata.
_QUERIES = {
    "revisions": "SELECT COUNT(*) FROM cayu_knowledge_revisions WHERE entry_id = {id}",
    "chunks": "SELECT COUNT(*) FROM cayu_knowledge_chunks WHERE entry_id = {id}",
    "evidence": "SELECT (SELECT COUNT(*) FROM cayu_knowledge_evidence WHERE entry_id = {id}) + "
    "(SELECT COUNT(*) FROM cayu_knowledge_contradicting_evidence WHERE entry_id = {id})",
    "relations": f"SELECT COUNT(*) {_RELATIONS}",
    "activation_receipts": "SELECT COUNT(*) FROM cayu_knowledge_activation_receipts "
    "WHERE entry_id = {id}",
    "linked_entry_ids": "SELECT object_entry_id FROM cayu_knowledge_relations "
    "WHERE subject_entry_id = {id} UNION "
    "SELECT subject_entry_id FROM cayu_knowledge_relations WHERE object_entry_id = {id}",
    "change_entry_ids": "SELECT entry_id FROM cayu_knowledge_revisions AS revision "
    "WHERE {changes} = {id} OR {kept} = {id} "
    "UNION SELECT {changes} FROM cayu_knowledge_revisions AS revision WHERE entry_id = {id} "
    "UNION SELECT {kept} FROM cayu_knowledge_revisions AS revision WHERE entry_id = {id} "
    f"UNION SELECT receipt.entry_id {_PRUNED} WHERE {{pruned_changes}} = {{id}} "
    f"UNION SELECT {{pruned_changes}} {_PRUNED} WHERE receipt.entry_id = {{id}}",
    "derived_entry_ids": "SELECT entry_id FROM cayu_knowledge_evidence "
    "WHERE source_type = 'knowledge_revision' AND source_id = {id} "
    "UNION SELECT entry_id FROM cayu_knowledge_contradicting_evidence "
    "WHERE source_type = 'knowledge_revision' AND source_id = {id} "
    f"UNION SELECT receipt.entry_id {_PRUNED} WHERE {{pruned_cites}} "
    "UNION SELECT {replacement} FROM cayu_knowledge_maintenance_proposals AS proposal "
    "WHERE {source} "
    "UNION SELECT {replacement} FROM cayu_knowledge_maintenance_decisions AS proposal "
    "WHERE {source}",
    "source_session_ids": "SELECT source_id FROM cayu_knowledge_revisions "
    "WHERE entry_id = {id} AND source_type = 'tool' "
    "UNION SELECT source_id FROM cayu_knowledge_evidence "
    "WHERE entry_id = {id} AND source_type = 'tool' "
    "UNION SELECT source_id FROM cayu_knowledge_contradicting_evidence "
    "WHERE entry_id = {id} AND source_type = 'tool' "
    "UNION SELECT {session} FROM cayu_knowledge_revisions AS revision WHERE entry_id = {id} "
    "UNION SELECT {change_session} FROM cayu_knowledge_revisions AS revision "
    "WHERE entry_id = {id}",
    "source_of": "SELECT proposal_id, {access} FROM cayu_knowledge_maintenance_proposals AS proposal "
    "WHERE {source} UNION "
    "SELECT proposal_id, {access} FROM cayu_knowledge_maintenance_decisions AS proposal "
    "WHERE {source}",
}
_COUNTS = ("revisions", "chunks", "evidence", "relations", "activation_receipts")
#: The queries that name other entries, of which only those the scope can see are told.
ENTRY_IDS = ("linked_entry_ids", "change_entry_ids", "derived_entry_ids")


def revision_metadata(metadata: Mapping[str, Any]) -> dict[str, str | None]:
    """The texts under those names in one revision's metadata."""

    found: dict[str, str | None] = {}
    for name, path in _METADATA.items():
        value: Any = metadata
        for part in path:
            value = value.get(part) if isinstance(value, Mapping) else None
        found[name] = value if isinstance(value, str) else None
    return found


def cites_entry(evidence: KnowledgeEvidence, entry_id: str) -> bool:
    return evidence.source_type == "knowledge_revision" and evidence.source_id == entry_id


_ENTRY = ("authority", "request", "candidate_entry", "metadata")


def _sqlite_text(document: str, path: tuple[str, ...]) -> str:
    keys = "".join(f'."{part}"' for part in path)
    # Only a text: an application may keep anything under these names.
    return (
        f"CASE json_type({document}, '${keys}') WHEN 'text' "
        f"THEN json_extract({document}, '${keys}') END"
    )


def _postgres_text(document: str, path: tuple[str, ...]) -> str:
    keys = f"'{{{','.join(path)}}}'"
    return f"CASE jsonb_typeof({document} #> {keys}) WHEN 'string' THEN {document} #>> {keys} END"


def _built(
    mark: str,
    text: Callable[[str, tuple[str, ...]], str],
    *,
    metadata: str,
    receipt: str,
    **parts: str,
) -> dict[str, str]:
    parts |= {name: text(metadata, path) for name, path in _METADATA.items()}
    parts["pruned_changes"] = text(receipt, (*_ENTRY, *_METADATA["changes"]))
    return {name: sql.format(id=mark, **parts) for name, sql in _QUERIES.items()}


#: Every parameter of these is the entry's id.
SQLITE_FOOTPRINT_SQL = _built(
    "?",
    _sqlite_text,
    metadata="revision.metadata_json",
    receipt="receipt.receipt_json",
    access="access_snapshot_json",
    source="EXISTS (SELECT 1 FROM json_each(proposal.proposal_json, '$.sources') AS source "
    "WHERE json_extract(source.value, '$.entry_id') = ?)",
    replacement="json_extract(proposal.proposal_json, '$.replacement.entry_id')",
    pruned_cites="EXISTS (SELECT 1 FROM "
    "json_each(receipt.receipt_json, '$.authority.request.evidence') AS cited "
    "WHERE json_extract(cited.value, '$.source_type') = 'knowledge_revision' "
    "AND json_extract(cited.value, '$.source_id') = ?)",
)
POSTGRES_FOOTPRINT_SQL = _built(
    "%s",
    _postgres_text,
    metadata="revision.metadata",
    receipt="receipt.receipt_json::jsonb",
    access="access_snapshot::text",
    source="proposal.proposal -> 'sources' "
    "@> jsonb_build_array(jsonb_build_object('entry_id', %s::text))",
    replacement="proposal.proposal #>> '{replacement,entry_id}'",
    pruned_cites="receipt.receipt_json::jsonb #> '{authority,request,evidence}' "
    "@> jsonb_build_array(jsonb_build_object("
    "'source_type', 'knowledge_revision', 'source_id', %s::text))",
)


def erasure_footprint(
    entry_id: str,
    entry: KnowledgeEntry | None,
    read: Mapping[str, Sequence[Sequence[Any]]],
    visible: Iterable[str],
    *,
    scope: KnowledgeAccessScope,
    removed: LatestRemoval | None,
) -> KnowledgeErasureFootprint:
    """The footprint from the rows the queries read and the other entries the scope can see."""

    counts = {name: int(read[name][0][0]) for name in _COUNTS}
    shown = set(visible) - {entry_id}
    others = {name: sorted(shown.intersection(row[0] for row in read[name])) for name in ENTRY_IDS}
    # One that was published and decided has a snapshot from each.
    hidden = {
        proposal_id
        for proposal_id, access in read["source_of"]
        if not _knowledge_scope_allows_maintenance_access_snapshot(
            scope, _parse_knowledge_maintenance_access_snapshot_json(access)
        )
    }
    return KnowledgeErasureFootprint(
        entry=None if entry is None else copy_knowledge_entry(entry),
        removal_sequence=None if removed is None else removed.sequence,
        revisions=counts["revisions"],
        chunks=counts["chunks"],
        evidence=counts["evidence"],
        relations=counts["relations"],
        activation_receipts=counts["activation_receipts"],
        linked_entry_ids=others["linked_entry_ids"],
        change_entry_ids=others["change_entry_ids"],
        derived_entry_ids=others["derived_entry_ids"],
        source_session_ids=sorted({row[0] for row in read["source_session_ids"] if row[0]}),
        source_of=sorted({row[0] for row in read["source_of"]} - hidden),
    )


__all__ = [
    "ENTRY_IDS",
    "POSTGRES_FOOTPRINT_SQL",
    "SQLITE_FOOTPRINT_SQL",
    "cites_entry",
    "erasure_footprint",
    "revision_metadata",
]

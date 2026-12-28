"""The entries a knowledge note rule reads, and which entries are rejected proposals, as SQL both
durable stores share."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from cayu.knowledge._revision_rules import (
    KNOWLEDGE_MERGE_METADATA_KEY,
    KNOWLEDGE_MERGE_SOURCE_TYPE,
    MERGE_DECISION_ANNOTATION,
    REJECTION_METADATA_KEY,
)
from cayu.knowledge.corrections import KNOWLEDGE_CORRECTION_METADATA_KEY, KNOWLEDGE_RETIREMENT
from cayu.knowledge.note_rules import _NoteCheck
from cayu.knowledge.scopes import KnowledgeAccessScope


def rejected_sql(*, postgres: bool) -> str:
    """Whether current entry ``e`` is a proposal a reviewer turned down.

    Its metadata may be a copy of an earlier decision, so the revision must also have been
    published, as a reviewed decision is, over a pending one. Archiving by revision alone
    leaves no publication receipt.
    """

    recorded = (
        f"COALESCE(e.metadata -> '{REJECTION_METADATA_KEY}', 'null'::jsonb) <> 'null'::jsonb"
        if postgres
        else f"""json_extract(e.metadata_json, '$."{REJECTION_METADATA_KEY}"') IS NOT NULL"""
    )
    return f"""(
        e.status = 'archived' AND {recorded}
        AND EXISTS (
            SELECT 1 FROM cayu_knowledge_revisions AS proposed
            WHERE proposed.entry_id = e.id
              AND proposed.revision = e.revision - 1
              AND proposed.status = 'pending'
        )
        AND EXISTS (
            SELECT 1 FROM cayu_knowledge_publication_receipts AS published
            WHERE published.entry_id = e.id
              AND published.entry_revision = e.revision
              AND published.entry_created_at = e.created_at
              AND published.entry_updated_at = e.updated_at
        )
    )"""


def dropped_sql(*, postgres: bool) -> str:
    """``rejected_sql``, or current entry ``e`` is a merge a maintenance decision dropped.

    The decision that the entry's own revision names is the proof, as the receipt is for a
    proposal: later revisions copy the name, but follow no pending one.
    """

    operation = (
        f"e.metadata -> '{REJECTION_METADATA_KEY}' -> 'annotations' "
        f"->> '{MERGE_DECISION_ANNOTATION}'"
        if postgres
        else f'json_extract(e.metadata_json, \'$."{REJECTION_METADATA_KEY}".'
        f"annotations.{MERGE_DECISION_ANNOTATION}')"
    )
    return f"""({rejected_sql(postgres=postgres)} OR (
        e.status = 'archived' AND e.source_type = '{KNOWLEDGE_MERGE_SOURCE_TYPE}'
        AND EXISTS (
            SELECT 1 FROM cayu_knowledge_maintenance_proposals AS proposed_merge
            JOIN cayu_knowledge_maintenance_decisions AS dropped
              ON dropped.proposal_id = proposed_merge.proposal_id
            WHERE proposed_merge.replacement_entry_id = e.id
              AND proposed_merge.replacement_revision = e.revision - 1
              AND dropped.operation_id = {operation}
        )
    ))"""


def _retirement_sql(*, postgres: bool) -> str:
    """Whether entry ``e`` proposes to retire a kept entry (``proposes_retirement``)."""

    change = (
        f"e.metadata -> '{KNOWLEDGE_CORRECTION_METADATA_KEY}' ->> 'change'"
        if postgres
        else f"""json_extract(e.metadata_json, '$."{KNOWLEDGE_CORRECTION_METADATA_KEY}".change')"""
    )
    return f"COALESCE({change}, '') = '{KNOWLEDGE_RETIREMENT}'"


def _merge_sql(*, postgres: bool) -> str:
    """Whether a maintenance proposal made entry ``e`` out of others (``merges_entries``)."""

    proposal = (
        f"e.metadata -> '{KNOWLEDGE_MERGE_METADATA_KEY}' ->> 'proposal_id'"
        if postgres
        else f"json_extract(e.metadata_json, '$.{KNOWLEDGE_MERGE_METADATA_KEY}.proposal_id')"
    )
    return (
        f"COALESCE(e.source_type = '{KNOWLEDGE_MERGE_SOURCE_TYPE}' "
        f"AND {proposal} = e.source_id, FALSE)"
    )


def note_check_sql(
    check: _NoteCheck,
    scope: KnowledgeAccessScope,
    *,
    metadata_filter: Callable[..., tuple[str, list[Any]]],
    access_filter: Callable[[KnowledgeAccessScope], tuple[str, list[Any]]],
    postgres: bool,
) -> tuple[str, list[Any]]:
    """Read what ``check`` decides on among the current entries ``scope`` may read, with
    the store's own filters.

    The rule's labels, through their index, narrow the read to entries that ever carried
    them; without one the status index does. ``CROSS JOIN`` keeps SQLite reading in that
    order. A cap reads one number, counted no further than the entry that fills it.
    """

    placeholder = "%s" if postgres else "?"
    where_sql, params = metadata_filter(
        namespace=check.note.namespace,
        labels=check.present_labels,
        kinds=check.kinds,
        statuses=list(check.statuses),
        visibilities=check.visibilities,
        aspects=[],
        aspect_groups=[],
        impact_targets=[],
        source_type=None,
        source_id=None,
        include_expired=False,
    )
    access_sql, access_params = access_filter(check.reads_through(scope))
    narrowed: list[Any] = []
    if check.present_labels:
        by_label = f"""
            SELECT DISTINCT entry_id FROM cayu_knowledge_labels
            WHERE key = {placeholder} AND value = {placeholder}
        """
        ids_sql = " INTERSECT ".join(by_label for _ in check.present_labels)
        for key, value in check.present_labels.items():
            narrowed.extend([key, value])
    else:
        ids_sql = f"""
            SELECT entry_id FROM cayu_knowledge_entry_order
            WHERE status IN ({", ".join(placeholder for _ in check.statuses)})
              AND namespace = {placeholder}
        """
        narrowed.extend([*(str(status) for status in check.statuses), check.note.namespace])
    absent_sql = "".join(
        f"""
            AND NOT EXISTS (
                SELECT 1
                FROM cayu_knowledge_labels AS absent_label
                WHERE absent_label.entry_id = e.id
                  AND absent_label.entry_revision = e.revision
                  AND absent_label.key = {placeholder}
            )
        """
        for _ in check.absent_labels
    )
    own_sql, own = ("", []) if check.own_entry else (f"AND e.id <> {placeholder}", [check.note.id])
    rejected = ""
    if check.rejected:
        # A dropped retirement or merge holds the text of entries it left in use, so nobody
        # turned that text down.
        turned_down = (
            f"{rejected_sql(postgres=postgres)} AND NOT {_retirement_sql(postgres=postgres)} "
            f"AND NOT {_merge_sql(postgres=postgres)}"
        )
        rejected = f"AND (e.status <> 'archived' OR ({turned_down}))"
    from_sql = f"""
        FROM ({ids_sql}) AS candidate
        CROSS JOIN cayu_knowledge_current_entries AS e
        WHERE e.id = candidate.entry_id {own_sql}
        {where_sql} {access_sql} {absent_sql} {rejected}
    """
    values = [*narrowed, *own, *params, *access_params, *check.absent_labels]
    if check.cap is None:
        return f"SELECT e.id, e.status, e.title, e.text {from_sql}", values
    return (
        f"SELECT COUNT(*) FROM (SELECT 1 {from_sql} LIMIT {placeholder}) AS waiting",
        [*values, check.cap.most],
    )

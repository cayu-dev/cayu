"""The entries a knowledge note rule reads, as SQL both durable stores share."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from cayu.knowledge.note_rules import _NoteCheck
from cayu.knowledge.scopes import KnowledgeAccessScope


def note_check_sql(
    check: _NoteCheck,
    scope: KnowledgeAccessScope,
    *,
    metadata_filter: Callable[..., tuple[str, list[Any]]],
    access_filter: Callable[[KnowledgeAccessScope], tuple[str, list[Any]]],
    placeholder: str,
) -> tuple[str, list[Any]]:
    """Read what ``check`` decides on among the current entries ``scope`` may read, with
    the store's own filters.

    The rule's labels, through their index, narrow the read to entries that ever carried
    them; without one the status index does. ``CROSS JOIN`` keeps SQLite reading in that
    order. A cap reads one number, counted no further than the entry that fills it.
    """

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
    access_sql, access_params = access_filter(scope)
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
    from_sql = f"""
        FROM ({ids_sql}) AS candidate
        CROSS JOIN cayu_knowledge_current_entries AS e
        WHERE e.id = candidate.entry_id AND e.id <> {placeholder}
        {where_sql} {access_sql} {absent_sql}
    """
    values = [*narrowed, check.note.id, *params, *access_params, *check.absent_labels]
    if check.cap is None:
        return f"SELECT e.id, e.status, e.title, e.text {from_sql}", values
    return (
        f"SELECT COUNT(*) FROM (SELECT 1 {from_sql} LIMIT {placeholder}) AS waiting",
        [*values, check.cap.most],
    )

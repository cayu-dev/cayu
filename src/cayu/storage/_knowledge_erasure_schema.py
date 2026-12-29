"""Schema for who erased a knowledge entry for good, and why.

A row belongs to the entry's ``hard_deleted`` (or ``expired``) line in
``cayu_knowledge_changes``, whose ``sequence`` it is keyed by. It is a table of its own
because binaries from before this revision check that table's exact shape on open, and
because the change feed goes to every reader whose scope could see the entry, who need not
learn who erased it.
"""

from __future__ import annotations

#: The storage revision that adds the table. Knowledge stores require it.
KNOWLEDGE_ERASURE_REVISION = 180


def _ddl(sequence: str) -> str:
    return f"""CREATE TABLE IF NOT EXISTS cayu_knowledge_erasures (
        change_sequence {sequence} PRIMARY KEY,
        erased_by TEXT,
        reason TEXT,
        CHECK (erased_by IS NOT NULL OR reason IS NOT NULL)
    )"""


SQLITE_KNOWLEDGE_ERASURE_DDL = _ddl("INTEGER") + ";"
POSTGRES_KNOWLEDGE_ERASURE_DDL = (_ddl("BIGINT"),)

#: An entry's removals with who and why, up to the conditions on ``change_record``.
REMOVALS_SQL = (
    "SELECT change_record.entry_id, change_record.entry_revision, change_record.kind, "
    "change_record.committed_at, erasure.erased_by, erasure.reason "
    "FROM cayu_knowledge_changes AS change_record "
    "LEFT JOIN cayu_knowledge_erasures AS erasure "
    "ON erasure.change_sequence = change_record.sequence "
    "WHERE change_record.kind IN ('hard_deleted', 'expired') AND"
)

#: An entry's latest removal, whoever may see it, up to the condition on ``entry_id``.
LATEST_REMOVAL_SQL = (
    "SELECT sequence, entry_revision, kind FROM cayu_knowledge_changes "
    "WHERE kind IN ('hard_deleted', 'expired') AND"
)

__all__ = [
    "KNOWLEDGE_ERASURE_REVISION",
    "LATEST_REMOVAL_SQL",
    "POSTGRES_KNOWLEDGE_ERASURE_DDL",
    "REMOVALS_SQL",
    "SQLITE_KNOWLEDGE_ERASURE_DDL",
]

"""Schema for evidence that contradicts a knowledge revision, and the read of all evidence.

``cayu_knowledge_contradicting_evidence`` holds what ``cayu_knowledge_evidence`` holds,
for the ``contradicting`` role alone. That table takes only the roles it was made with,
and binaries from before this revision check its exact shape on open, so the new role
has a table of its own, which they ignore. Both are keyed and removed with the revision.
"""

from __future__ import annotations

from collections.abc import Iterable

from cayu.knowledge.records import KnowledgeEvidence, KnowledgeEvidenceRole

#: The storage revision that adds the table. Knowledge stores require it.
CONTRADICTING_EVIDENCE_REVISION = 177

#: Every table that holds knowledge evidence.
EVIDENCE_TABLES = ("cayu_knowledge_evidence", "cayu_knowledge_contradicting_evidence")


def _ddl(*, json: str, suffix: str, time: str, collation: str) -> tuple[str, ...]:
    table = EVIDENCE_TABLES[1]
    return (
        f"""CREATE TABLE IF NOT EXISTS {table} (
        id TEXT PRIMARY KEY,
        entry_id TEXT NOT NULL,
        entry_revision INTEGER NOT NULL
            CHECK (entry_revision > 0 AND entry_revision <= 2147483647),
        chunk_id TEXT,
        role TEXT NOT NULL CHECK (role = 'contradicting'),
        source_type TEXT NOT NULL,
        source_id TEXT,
        source_uri TEXT,
        source_revision TEXT,
        source_hash TEXT,
        locator{suffix} {json} NOT NULL,
        disposition TEXT NOT NULL
            CHECK (disposition IN ('live', 'detached', 'retained')),
        created_at {time} NOT NULL,
        metadata{suffix} {json} NOT NULL,
        CHECK (source_id IS NOT NULL OR source_uri IS NOT NULL),
        CHECK (source_revision IS NOT NULL OR source_hash IS NOT NULL),
        FOREIGN KEY (entry_id, entry_revision)
            REFERENCES cayu_knowledge_revisions(entry_id, revision) ON DELETE CASCADE,
        FOREIGN KEY (chunk_id, entry_id, entry_revision)
            REFERENCES cayu_knowledge_chunks(id, entry_id, entry_revision)
            ON DELETE CASCADE
    )""",
        "CREATE INDEX IF NOT EXISTS idx_cayu_knowledge_contradicting_entry_revision "
        f"ON {table}(entry_id, entry_revision, id COLLATE {collation})",
        "CREATE INDEX IF NOT EXISTS idx_cayu_knowledge_contradicting_source "
        f"ON {table}(source_type, source_id, entry_id, entry_revision)",
    )


SQLITE_CONTRADICTING_EVIDENCE_DDL = (
    ";\n".join(_ddl(json="TEXT", suffix="_json", time="TEXT", collation="BINARY")) + ";"
)
POSTGRES_CONTRADICTING_EVIDENCE_DDL = _ddl(
    json="JSONB", suffix="", time="TIMESTAMPTZ", collation='"C"'
)


def _all_evidence(suffix: str) -> str:
    columns = (
        "id, entry_id, entry_revision, chunk_id, role, source_type, source_id, source_uri, "
        f"source_revision, source_hash, locator{suffix}, disposition, created_at, "
        f"metadata{suffix}"
    )
    return "(" + " UNION ALL ".join(f"SELECT {columns} FROM {t}" for t in EVIDENCE_TABLES) + ")"


#: The rows of both tables, to select from in place of one table.
SQLITE_ALL_EVIDENCE = _all_evidence("_json")
POSTGRES_ALL_EVIDENCE = _all_evidence("")


def evidence_by_table(
    evidence: Iterable[KnowledgeEvidence],
) -> list[tuple[str, list[KnowledgeEvidence]]]:
    """The tables ``evidence`` is written to, each with its items; none that gets nothing.

    In name order, the order retention locks them in."""

    split: dict[str, list[KnowledgeEvidence]] = {}
    for item in evidence:
        contradicting = item.role is KnowledgeEvidenceRole.CONTRADICTING
        split.setdefault(EVIDENCE_TABLES[contradicting], []).append(item)
    return sorted(split.items())

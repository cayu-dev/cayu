"""Schema for what knowledge revisions rest on and their confirmations.

``cayu_knowledge_revision_validity`` holds, for a revision written with any of them,
its basis, ``valid_until`` and the ``last_confirmed_at`` written with it. It is written
with the revision and never changed, like the revision's labels.

``cayu_knowledge_confirmations`` holds the latest confirmation of a revision: when it
was confirmed and its basis as of then. Confirming replaces the row; it never writes a
revision, so flags, chunks and evidence on that revision stay where they are.

Both are tables of their own, keyed by entry and revision and removed with the
revision, so binaries from before this revision, which check the knowledge tables'
exact shape, still open the database and ignore them.
"""

from __future__ import annotations

#: The storage revision that adds these tables. Knowledge stores require it.
KNOWLEDGE_VALIDITY_REVISION = 166

SQLITE_KNOWLEDGE_VALIDITY_DDL = """
    CREATE TABLE IF NOT EXISTS cayu_knowledge_revision_validity (
        entry_id TEXT NOT NULL,
        entry_revision INTEGER NOT NULL,
        basis_json TEXT NOT NULL CHECK (json_valid(basis_json)),
        valid_until TEXT,
        last_confirmed_at TEXT,
        PRIMARY KEY (entry_id, entry_revision),
        FOREIGN KEY (entry_id, entry_revision)
            REFERENCES cayu_knowledge_revisions(entry_id, revision) ON DELETE CASCADE
    );
    CREATE TABLE IF NOT EXISTS cayu_knowledge_confirmations (
        entry_id TEXT NOT NULL,
        entry_revision INTEGER NOT NULL,
        confirmed_at TEXT NOT NULL,
        basis_json TEXT NOT NULL CHECK (json_valid(basis_json)),
        PRIMARY KEY (entry_id, entry_revision),
        FOREIGN KEY (entry_id, entry_revision)
            REFERENCES cayu_knowledge_revisions(entry_id, revision) ON DELETE CASCADE
    );
"""

POSTGRES_KNOWLEDGE_VALIDITY_DDL: tuple[str, ...] = (
    """CREATE TABLE IF NOT EXISTS cayu_knowledge_revision_validity (
        entry_id TEXT NOT NULL,
        entry_revision INTEGER NOT NULL,
        basis_json JSONB NOT NULL,
        valid_until TIMESTAMPTZ,
        last_confirmed_at TIMESTAMPTZ,
        PRIMARY KEY (entry_id, entry_revision),
        FOREIGN KEY (entry_id, entry_revision)
            REFERENCES cayu_knowledge_revisions(entry_id, revision) ON DELETE CASCADE
    )""",
    """CREATE TABLE IF NOT EXISTS cayu_knowledge_confirmations (
        entry_id TEXT NOT NULL,
        entry_revision INTEGER NOT NULL,
        confirmed_at TIMESTAMPTZ NOT NULL,
        basis_json JSONB NOT NULL,
        PRIMARY KEY (entry_id, entry_revision),
        FOREIGN KEY (entry_id, entry_revision)
            REFERENCES cayu_knowledge_revisions(entry_id, revision) ON DELETE CASCADE
    )""",
)


__all__ = [
    "KNOWLEDGE_VALIDITY_REVISION",
    "POSTGRES_KNOWLEDGE_VALIDITY_DDL",
    "SQLITE_KNOWLEDGE_VALIDITY_DDL",
]

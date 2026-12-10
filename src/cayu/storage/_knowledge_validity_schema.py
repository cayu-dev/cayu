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

#: The storage revision that records who or what made a confirmation, as a JSON
#: ``KnowledgeConfirmer`` in ``cayu_knowledge_confirmations.confirmed_by_json``; NULL
#: when the confirmation names no one, as every one recorded before it does.
KNOWLEDGE_CONFIRMER_REVISION = 167

SQLITE_KNOWLEDGE_CONFIRMER_ADDED_COLUMNS: tuple[tuple[str, str, str], ...] = (
    (
        "cayu_knowledge_confirmations",
        "confirmed_by_json",
        "TEXT CHECK (confirmed_by_json IS NULL OR json_valid(confirmed_by_json))",
    ),
)

POSTGRES_KNOWLEDGE_CONFIRMER_DDL: tuple[str, ...] = (
    "ALTER TABLE cayu_knowledge_confirmations ADD COLUMN IF NOT EXISTS confirmed_by_json JSONB",
)

#: The storage revision that adds ``cayu_knowledge_check_renewals``: by revision, when each
#: registered check last found it still correct on its own, a JSON object of check id to
#: time. A renewal is no confirmation, so it lives in a table of its own and never sets a
#: confirmation's time.
KNOWLEDGE_CHECK_RENEWALS_REVISION = 168

SQLITE_KNOWLEDGE_CHECK_RENEWALS_DDL = """
    CREATE TABLE IF NOT EXISTS cayu_knowledge_check_renewals (
        entry_id TEXT NOT NULL,
        entry_revision INTEGER NOT NULL,
        renewed_json TEXT NOT NULL CHECK (json_valid(renewed_json)),
        PRIMARY KEY (entry_id, entry_revision),
        FOREIGN KEY (entry_id, entry_revision)
            REFERENCES cayu_knowledge_revisions(entry_id, revision) ON DELETE CASCADE
    );
"""

POSTGRES_KNOWLEDGE_CHECK_RENEWALS_DDL: tuple[str, ...] = (
    """CREATE TABLE IF NOT EXISTS cayu_knowledge_check_renewals (
        entry_id TEXT NOT NULL,
        entry_revision INTEGER NOT NULL,
        renewed_json JSONB NOT NULL,
        PRIMARY KEY (entry_id, entry_revision),
        FOREIGN KEY (entry_id, entry_revision)
            REFERENCES cayu_knowledge_revisions(entry_id, revision) ON DELETE CASCADE
    )""",
)


__all__ = [
    "KNOWLEDGE_CHECK_RENEWALS_REVISION",
    "KNOWLEDGE_CONFIRMER_REVISION",
    "KNOWLEDGE_VALIDITY_REVISION",
    "POSTGRES_KNOWLEDGE_CHECK_RENEWALS_DDL",
    "POSTGRES_KNOWLEDGE_CONFIRMER_DDL",
    "POSTGRES_KNOWLEDGE_VALIDITY_DDL",
    "SQLITE_KNOWLEDGE_CHECK_RENEWALS_DDL",
    "SQLITE_KNOWLEDGE_CONFIRMER_ADDED_COLUMNS",
    "SQLITE_KNOWLEDGE_VALIDITY_DDL",
]

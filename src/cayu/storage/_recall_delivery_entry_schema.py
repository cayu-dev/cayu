"""How a staged recall delivery is found by the knowledge entries whose text it repeats.

The text is inside ``delivery_json``, which can be large, so an erasure must not read every
delivery to find the entry's. PostgreSQL indexes the list of entry ids in the document. SQLite
can't index the items of a list, so a trigger keeps them in a table; being the database's own
work, it also covers what an older Cayu stages. The other indexes are for foreign keys: without
them the database reads a whole table for each delivery that is deleted.
"""

from __future__ import annotations

#: The storage revision that adds these. Work-context stores require it.
RECALL_DELIVERY_ENTRY_REVISION = 189

DELIVERY_ENTRIES_INDEX = "idx_cayu_agent_recall_delivery_entries"

#: The columns that name a delivery, a wake or a claim in another table and had no index, by
#: the name of the index they get.
RECALL_DELIVERY_REFERENCES = {
    # Of the six columns that repeat the checkpoint's key, enough to find a row.
    "idx_cayu_agent_recall_delivery_states_checkpoint": (
        "cayu_agent_recall_delivery_states",
        ("task_id", "checkpoint_revision"),
    ),
    "idx_cayu_agent_recall_wake_states_claim": (
        "cayu_agent_recall_subscription_wake_states",
        ("claim_id",),
    ),
    "idx_cayu_agent_recall_delivery_releases_delivery": (
        "cayu_agent_recall_delivery_releases",
        ("delivery_id",),
    ),
    "idx_cayu_agent_recall_delivery_releases_claim": (
        "cayu_agent_recall_delivery_releases",
        ("claim_id",),
    ),
    "idx_cayu_agent_recall_wake_claims_delivery": (
        "cayu_agent_recall_subscription_wake_claims",
        ("delivery_id",),
    ),
    "idx_cayu_agent_recall_wake_releases_wake": (
        "cayu_agent_recall_subscription_wake_releases",
        ("wake_id",),
    ),
    "idx_cayu_agent_recall_wake_releases_claim": (
        "cayu_agent_recall_subscription_wake_releases",
        ("claim_id",),
    ),
}


def _sqlite_entries(delivery: str) -> str:
    entry = "json_extract(candidate.value, '$.record.locator.entry_id')"
    return (
        "INSERT OR IGNORE INTO cayu_agent_recall_delivery_entries (entry_id, delivery_id) "
        f"SELECT {entry}, {delivery}.delivery_id FROM {{source}}"
        f"json_each({delivery}.delivery_json, '$.processing_result.recall.candidates') "
        f"AS candidate WHERE typeof({entry}) = 'text'"
    )


_REFERENCE_DDL = "".join(
    f"CREATE INDEX IF NOT EXISTS {name} ON {table}({', '.join(columns)});\n"
    for name, (table, columns) in RECALL_DELIVERY_REFERENCES.items()
)
SQLITE_RECALL_DELIVERY_ENTRY_DDL = f"""
CREATE TABLE IF NOT EXISTS cayu_agent_recall_delivery_entries (
    entry_id TEXT COLLATE BINARY NOT NULL,
    delivery_id TEXT COLLATE BINARY NOT NULL,
    PRIMARY KEY (entry_id, delivery_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS {DELIVERY_ENTRIES_INDEX}
    ON cayu_agent_recall_delivery_entries(delivery_id);
CREATE TRIGGER IF NOT EXISTS cayu_agent_recall_delivery_entries_insert
AFTER INSERT ON cayu_agent_recall_deliveries
FOR EACH ROW
BEGIN
    {_sqlite_entries("NEW").format(source="")};
END;
CREATE TRIGGER IF NOT EXISTS cayu_agent_recall_delivery_entries_delete
AFTER DELETE ON cayu_agent_recall_deliveries
FOR EACH ROW
BEGIN
    DELETE FROM cayu_agent_recall_delivery_entries WHERE delivery_id = OLD.delivery_id;
END;
{_sqlite_entries("delivery").format(source="cayu_agent_recall_deliveries AS delivery, ")};
{_REFERENCE_DDL}"""

#: A query uses the index only when it repeats this expression as written.
POSTGRES_DELIVERY_ENTRIES = (
    "jsonb_path_query_array(delivery_json, "
    "'$.processing_result.recall.candidates[*].record.locator.entry_id')"
)
POSTGRES_DELIVERY_ENTRIES_DDL = (
    f"CREATE INDEX CONCURRENTLY IF NOT EXISTS {DELIVERY_ENTRIES_INDEX} "
    f"ON cayu_agent_recall_deliveries USING gin (({POSTGRES_DELIVERY_ENTRIES}) jsonb_path_ops)"
)

#: The deliveries that repeat an entry, up to the order. The id is given once; on PostgreSQL
#: as a JSON list. Without its index PostgreSQL gives the same answer, reading everything.
SQLITE_DELIVERIES_WITH_ENTRY = (
    "SELECT delivery_id FROM cayu_agent_recall_delivery_entries WHERE entry_id = ?"
)
POSTGRES_DELIVERIES_WITH_ENTRY = (
    f"SELECT delivery_id FROM cayu_agent_recall_deliveries "
    f"WHERE {POSTGRES_DELIVERY_ENTRIES} @> %s::jsonb"
)


def delivery_references_sql(found: str) -> str:
    """What the erasure and its preview read of the deliveries ``found`` selects: no text."""

    return (
        "SELECT delivery.delivery_id, delivery.agent_id, delivery.task_id, "
        "delivery.knowledge_namespace, delivery.access_policy_sha256, "
        "delivery.checkpoint_stream_id, state.state, delivery.staged_at, {entries} "
        "FROM cayu_agent_recall_deliveries AS delivery "
        "JOIN cayu_agent_recall_delivery_states AS state "
        "ON state.delivery_id = delivery.delivery_id "
        f"WHERE delivery.delivery_id IN ({found}) "
        "ORDER BY delivery.staged_at, delivery.delivery_id"
    )


SQLITE_DELIVERY_REFERENCES = delivery_references_sql(SQLITE_DELIVERIES_WITH_ENTRY).format(
    entries="(SELECT json_group_array(entry.entry_id) FROM cayu_agent_recall_delivery_entries "
    "AS entry WHERE entry.delivery_id = delivery.delivery_id)"
)
POSTGRES_DELIVERY_REFERENCES = delivery_references_sql(POSTGRES_DELIVERIES_WITH_ENTRY).format(
    entries=POSTGRES_DELIVERY_ENTRIES.replace("delivery_json", "delivery.delivery_json") + "::text"
)

_WAKES = (
    "SELECT evaluation_id FROM cayu_agent_recall_subscription_evaluations WHERE delivery_id = {id}"
)
#: Deletes one delivery, in the order its foreign keys ask for, with its claims and releases
#: and the subscription wake that was to announce it. ``{id}`` is the delivery's id. Its
#: checkpoint stays, so the same work can't be staged again.
_ERASE_DELIVERY = (
    "DELETE FROM cayu_agent_recall_subscription_wake_states WHERE delivery_id = {id}",
    f"DELETE FROM cayu_agent_recall_subscription_wake_releases WHERE wake_id IN ({_WAKES})",
    "DELETE FROM cayu_agent_recall_subscription_wake_claims WHERE delivery_id = {id}",
    "DELETE FROM cayu_agent_recall_subscription_evaluations WHERE delivery_id = {id}",
    "DELETE FROM cayu_agent_recall_delivery_states WHERE delivery_id = {id}",
    "DELETE FROM cayu_agent_recall_delivery_releases WHERE delivery_id = {id}",
    "DELETE FROM cayu_agent_recall_delivery_claims WHERE delivery_id = {id}",
    "DELETE FROM cayu_agent_recall_deliveries WHERE delivery_id = {id}",
)
SQLITE_ERASE_DELIVERY = tuple(sql.format(id="?") for sql in _ERASE_DELIVERY)
POSTGRES_ERASE_DELIVERY = tuple(sql.format(id="%s") for sql in _ERASE_DELIVERY)

__all__ = [
    "DELIVERY_ENTRIES_INDEX",
    "POSTGRES_DELIVERIES_WITH_ENTRY",
    "POSTGRES_DELIVERY_ENTRIES_DDL",
    "POSTGRES_DELIVERY_REFERENCES",
    "POSTGRES_ERASE_DELIVERY",
    "RECALL_DELIVERY_ENTRY_REVISION",
    "RECALL_DELIVERY_REFERENCES",
    "SQLITE_DELIVERY_REFERENCES",
    "SQLITE_ERASE_DELIVERY",
    "SQLITE_RECALL_DELIVERY_ENTRY_DDL",
]

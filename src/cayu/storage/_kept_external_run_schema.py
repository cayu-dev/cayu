"""Additive storage schema for durable kept external-agent runs.

A kept external-agent run started inside a sandbox outlives the controller
container that launched it. Storing its locator, signing key, settings digest,
and monotonic controller epoch in the session store lets a replacement
controller on another container find, fence, verify, rejoin, or clean up the
sandbox without sharing a local filesystem.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from cayu._validation import require_durable_clean_nonblank as require_clean_nonblank

#: The storage revision that adds ``cayu_kept_external_runs``. Session stores require it.
KEPT_EXTERNAL_RUNS_REVISION = 194


def _ddl(int_type: str, timestamp_type: str) -> str:
    return f"""CREATE TABLE IF NOT EXISTS cayu_kept_external_runs (
        session_id TEXT PRIMARY KEY,
        instance_id TEXT NOT NULL,
        backend TEXT NOT NULL,
        locator_json TEXT NOT NULL,
        record_json TEXT NOT NULL,
        controller_epoch {int_type} NOT NULL DEFAULT 0,
        owner_token TEXT,
        created_at {timestamp_type} NOT NULL,
        expires_at {timestamp_type} NOT NULL
    )"""


SQLITE_KEPT_EXTERNAL_RUNS_DDL = _ddl("INTEGER", "TEXT") + ";"
POSTGRES_KEPT_EXTERNAL_RUNS_DDL: tuple[str, ...] = (_ddl("BIGINT", "TIMESTAMPTZ"),)


@dataclass(frozen=True)
class StoredKeptExternalRun:
    """Durable record for one sandbox-kept external-agent run.

    ``record`` carries private verification material (including ``mac_key`` and
    ``nonce``) and must never be logged or exposed on public endpoints.
    """

    session_id: str
    instance_id: str
    backend: str
    locator: dict[str, Any]
    record: dict[str, Any]
    controller_epoch: int
    owner_token: str | None
    created_at: datetime
    expires_at: datetime

    def __post_init__(self) -> None:
        require_clean_nonblank(self.session_id, "session_id")
        require_clean_nonblank(self.instance_id, "instance_id")
        require_clean_nonblank(self.backend, "backend")
        if not isinstance(self.locator, dict):
            raise TypeError("locator must be a dict.")
        if not isinstance(self.record, dict):
            raise TypeError("record must be a dict.")
        if type(self.controller_epoch) is not int or self.controller_epoch < 0:
            raise ValueError("controller_epoch must be a non-negative integer.")
        if self.owner_token is not None:
            require_clean_nonblank(self.owner_token, "owner_token")
        if self.created_at.tzinfo is None or self.created_at.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware.")
        if self.expires_at.tzinfo is None or self.expires_at.utcoffset() is None:
            raise ValueError("expires_at must be timezone-aware.")

    def __repr__(self) -> str:
        return (
            "StoredKeptExternalRun("
            f"session_id={self.session_id!r}, "
            f"instance_id={self.instance_id!r}, "
            f"backend={self.backend!r}, "
            f"controller_epoch={self.controller_epoch!r}, "
            f"expires_at={self.expires_at.isoformat()!r})"
        )


def format_kept_timestamp_sqlite(value: datetime) -> str:
    """Format a UTC timestamp at fixed width so SQLite text order matches time order."""
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Kept external run timestamp must be timezone-aware.")
    return value.astimezone(UTC).isoformat(timespec="microseconds")


def parse_kept_timestamp(raw: Any) -> datetime:
    """Parse a stored UTC timestamp from SQLite text or PostgreSQL TIMESTAMPTZ."""
    if isinstance(raw, datetime):
        if raw.tzinfo is None or raw.utcoffset() is None:
            raise ValueError("Stored kept external run timestamp is naive.")
        return raw.astimezone(UTC)
    if type(raw) is str:
        parsed = datetime.fromisoformat(raw)
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            raise ValueError("Stored kept external run timestamp is naive.")
        return parsed.astimezone(UTC)
    raise ValueError("Stored kept external run timestamp has unsupported type.")


def encode_json_object(value: Mapping[str, Any], name: str) -> str:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    return json.dumps(dict(value), sort_keys=True)


def decode_json_object(raw: Any, name: str) -> dict[str, Any]:
    if type(raw) is not str:
        raise ValueError(f"Stored {name} must be JSON text.")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"Stored {name} must be a JSON object.")
    return parsed


def row_to_kept_external_run(row: tuple[Any, ...]) -> StoredKeptExternalRun:
    return StoredKeptExternalRun(
        session_id=row[0],
        instance_id=row[1],
        backend=row[2],
        locator=decode_json_object(row[3], "locator_json"),
        record=decode_json_object(row[4], "record_json"),
        controller_epoch=int(row[5]),
        owner_token=row[6],
        created_at=parse_kept_timestamp(row[7]),
        expires_at=parse_kept_timestamp(row[8]),
    )


__all__ = [
    "KEPT_EXTERNAL_RUNS_REVISION",
    "POSTGRES_KEPT_EXTERNAL_RUNS_DDL",
    "SQLITE_KEPT_EXTERNAL_RUNS_DDL",
    "StoredKeptExternalRun",
    "decode_json_object",
    "encode_json_object",
    "format_kept_timestamp_sqlite",
    "parse_kept_timestamp",
    "row_to_kept_external_run",
]

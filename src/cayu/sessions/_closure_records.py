"""Bounded closure records, replay validation and exact recursive lineage ownership.

Store implementations feed records while holding their read snapshot. Conversion
walks the owned fields without first calling a model serializer or allocating an
unbounded intermediate representation.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import fields, is_dataclass
from datetime import datetime
from enum import Enum
from hashlib import sha256
from typing import Any, cast

from pydantic import BaseModel

from cayu._validation import FrozenJsonDict, FrozenJsonList, canonical_durable_json_bytes
from cayu.messages import _ValidatedContent

SESSION_CLOSURE_NATIVE_CLASSES = (
    "session",
    "labels",
    "metadata",
    "events",
    "transcript",
    "checkpoint",
    "queued_messages",
    "session_operations",
    "event_side_effect_deliveries",
    "queue_deliveries",
    "deferred_interaction_inputs",
    "targeted_tool_grants",
    "targeted_tool_grant_uses",
    "recall_receipts",
    "context_exposures",
    "recall_item_exposures",
    "external_contents",
)


def require_terminal_protected_effect(
    session_id: str, instance_id: str, key: str, raw: object
) -> None:
    """Require positive settled evidence, not merely a terminal session status."""
    from cayu._validation import copy_durable_record
    from cayu.runtime._tool_effect_state import ToolEffectRecord, effect_storage_key

    try:
        value = copy_durable_record(raw, "closure protected effect")
        record = ToolEffectRecord.model_validate(value)
        if (
            record.intent.session_id != session_id
            or record.intent.session_instance_id != instance_id
            or effect_storage_key(record.intent) != key
            # ToolEffectRecord requires terminal material exactly for settled states.
            or record.terminal is None
        ):
            raise ValueError
    except (TypeError, ValueError):
        raise ValueError("Session closure requires settled protected tool effects.") from None


def validate_closure_records(raw: object, *, max_records: int, max_bytes: int) -> dict[str, Any]:
    """Authenticate bounded native enumeration, including every declared class."""
    if type(raw) is not dict:
        raise ValueError("Invalid session closure record inventory.")
    value = cast("dict[str, Any]", raw)
    if (
        set(value) != {"schema_version", "records", "counts", "record_bytes"}
        or type(value["schema_version"]) is not int
        or value["schema_version"] != 1
        or any(type(value[key]) is not dict for key in ("records", "counts", "record_bytes"))
        or any(
            set(value[key]) != set(SESSION_CLOSURE_NATIVE_CLASSES)
            for key in ("records", "counts", "record_bytes")
        )
    ):
        raise ValueError("Invalid session closure record inventory.")
    builder = ClosureRecordsBuilder(max_records=max_records, max_bytes=max_bytes)
    for name in SESSION_CLOSURE_NATIVE_CLASSES:
        rows = value["records"][name]
        if type(rows) is not list:
            raise ValueError("Session closure records must be a list.")
        builder.add_class(name, rows)
        if (
            type(value["counts"][name]) is not int
            or value["counts"][name] != len(rows)
            or type(value["record_bytes"][name]) is not int
            or value["record_bytes"][name] != builder.class_bytes[name]
        ):
            raise ValueError("Session closure record counts or bytes conflict.")
    return builder.finish()


class ClosureRecordsTooLarge(ValueError):
    def __init__(self) -> None:
        super().__init__("Session closure record enumeration exceeds its bounds.")


class ClosureRecordsBuilder:
    """Own one bounded, detached collection; never return a partial source row."""

    def __init__(self, *, max_records: int, max_bytes: int) -> None:
        if type(max_records) is not int or not 0 < max_records <= 100_000:
            raise ValueError("Invalid closure record limit.")
        if type(max_bytes) is not int or not 0 < max_bytes <= 256 * 1024 * 1024:
            raise ValueError("Invalid closure byte limit.")
        self.max_records = max_records
        self.max_bytes = max_bytes
        self.count = 0
        self.size = 0
        self.records: dict[str, list[Any]] = {}
        self.class_bytes: dict[str, int] = {}
        self._active_ids: set[int] = set()
        self._nodes = 0
        self._failed = False

    def _charge(self, size: int) -> None:
        if self.size + size > self.max_bytes:
            raise ClosureRecordsTooLarge()
        self.size += size

    def _copy(self, value: object, depth: int = 0) -> Any:
        self._nodes += 1
        if self._nodes > 1_000_000:
            raise ClosureRecordsTooLarge()
        if depth > 64:
            raise ValueError("Session closure record nesting exceeds its bound.")
        if isinstance(value, Enum):
            value = value.value
        elif type(value) is datetime:
            value = value.isoformat()
        if value is None or type(value) in (bool, int, float, str):
            encoded = canonical_durable_json_bytes(
                value,
                "session_closure.record",
                max_bytes=self.max_bytes - self.size,
                max_nodes=1_000_000,
            )
            self._charge(len(encoded))
            return value
        if id(value) in self._active_ids:
            raise ValueError("Session closure record contains a cycle.")
        self._active_ids.add(id(value))
        try:
            if isinstance(value, BaseModel):
                entries: Iterable[tuple[str, object]] = (
                    (field.serialization_alias or field.alias or name, getattr(value, name))
                    for name, field in type(value).model_fields.items()
                    if field.exclude is not True
                )
            elif is_dataclass(value) and not isinstance(value, type):
                entries = ((field.name, getattr(value, field.name)) for field in fields(value))
            elif type(value) in (dict, FrozenJsonDict):
                entries = cast("Mapping[str, object]", value).items()
            elif type(value) in (list, tuple, FrozenJsonList, _ValidatedContent):
                self._charge(2)
                result = []
                for index, item in enumerate(cast("Iterable[object]", value)):
                    if index:
                        self._charge(1)
                    result.append(self._copy(item, depth + 1))
                return result
            else:
                raise TypeError("Session closure record contains an unsupported value.")
            self._charge(2)
            copied: dict[str, Any] = {}
            for index, (key, item) in enumerate(entries):
                if type(key) is not str:
                    raise TypeError("Session closure record keys must be strings.")
                if key in copied:
                    raise ValueError("Session closure record has conflicting field aliases.")
                if index:
                    self._charge(1)
                self._copy(key, depth + 1)
                self._charge(1)
                copied[key] = self._copy(item, depth + 1)
            return copied
        finally:
            self._active_ids.remove(id(value))

    def add_class(self, record_class: str, values: Iterable[object]) -> None:
        if self._failed:
            raise ValueError("Session closure record collection has already failed.")
        if record_class in self.records:
            raise ValueError("Duplicate closure record class.")
        rows: list[Any] = []
        self.records[record_class] = rows
        self.class_bytes[record_class] = 0
        try:
            for value in values:
                self.add_record(record_class, value)
        except BaseException:
            self._failed = True
            raise

    def add_record(self, record_class: str, value: object) -> None:
        if self._failed:
            raise ValueError("Session closure record collection has already failed.")
        try:
            if self.count == self.max_records:
                raise ClosureRecordsTooLarge()
            previous_size = self.size
            row = self._copy(value)
            self.records[record_class].append(row)
            self.count += 1
            self.class_bytes[record_class] += self.size - previous_size
        except BaseException:
            self._failed = True
            raise

    def finish(self) -> dict[str, Any]:
        if self._failed:
            raise ValueError("Session closure record collection has already failed.")
        document = {
            "schema_version": 1,
            "records": self.records,
            "counts": {name: len(rows) for name, rows in self.records.items()},
            "record_bytes": self.class_bytes,
        }
        canonical_durable_json_bytes(
            document,
            "session_closure.records",
            max_bytes=self.max_bytes,
            max_nodes=1_000_000,
        )
        return document


#: The part of a closure inventory a caller keeps when it reads many sessions at once.
CLOSURE_INVENTORY_SUMMARY = ("counts", "record_bytes")


def closure_record_result(results: Mapping[str, Any], session_id: str) -> dict[str, Any]:
    """One session's inventory from a set read, raising what its read raised."""

    result = results[session_id]
    if isinstance(result, Exception):
        raise result
    return result


def closure_size_chunks(
    sizes: Iterable[tuple[str, int, int]], *, max_records: int, max_bytes: int
) -> tuple[dict[str, Any], list[list[str]]]:
    """Refuse each session over its bounds, and group the rest for reading.

    ``sizes`` are ``(session_id, count, stored bytes)`` from ``closure_sizes_statement``.
    A group holds no more stored bytes than one session's inventory may, which a
    single read already holds at once.
    """

    refused: dict[str, Any] = {}
    chunks: list[list[str]] = []
    held = 0
    for session_id, count, size in sizes:
        if count > max_records or size > max_bytes:
            refused[session_id] = ClosureRecordsTooLarge()
            continue
        if not chunks or held + size > max_bytes:
            chunks.append([])
            held = 0
        chunks[-1].append(session_id)
        held += size
    return refused, chunks


def ranked_closure_statement(columns: str, source: str, session_column: str, order: str) -> str:
    """One record class's rows for a set of sessions, at most a bound per session.

    Rows are ``(session_id, *columns, rank)`` in each session's ``order``; the
    parameters are the sessions as a list, then the bound.
    """

    return (
        f"SELECT * FROM (SELECT {session_column} AS closure_session, {columns}, "
        f"ROW_NUMBER() OVER (PARTITION BY {session_column} ORDER BY {order}) AS closure_rank "
        f"FROM {source} WHERE {session_column} = ANY(%s::text[])) AS ranked "
        "WHERE closure_rank <= %s ORDER BY closure_session, closure_rank"
    )


def session_closure_target_plan_id(root_plan_id: str, target_session_id: str) -> str:
    """Derive a stable per-descendant receipt identity from the root plan."""

    return sha256(
        canonical_durable_json_bytes(
            {"root_plan_id": root_plan_id, "target_session_id": target_session_id},
            "session_closure.target_plan",
        )
    ).hexdigest()


def _validate_session_closure_detach_replay(
    tombstones: tuple[dict[str, Any], ...],
    *,
    root_id: str,
    plan_id: str,
    parent_session_id: str,
    child_session_ids: tuple[str, ...],
) -> None:
    if (
        len(tombstones) != len(child_session_ids)
        or {item.get("child_session_id") for item in tombstones} != set(child_session_ids)
        or any(
            item.get("root_session_id") != root_id
            or item.get("plan_id") != plan_id
            or item.get("original_parent_session_id") != parent_session_id
            for item in tombstones
        )
    ):
        raise ValueError("Closure detachment replay identity conflict.")


def _closure_progress_targets(progress: dict[str, Any]) -> set[str]:
    return {progress["root_session_id"], *(item["session_id"] for item in progress["descendants"])}


def _closure_owners_of(
    owners: Iterable[dict[str, Any]], session_ids: Iterable[str]
) -> tuple[dict[str, Any], ...]:
    """The closures among ``owners`` that claim any of ``session_ids``, as the store reads them."""

    wanted = set(session_ids)
    return tuple(owner for owner in owners if wanted & _closure_progress_targets(owner))


def _disjoint_closure_targets(progresses: Iterable[dict[str, Any]]) -> set[str]:
    """Every target of ``progresses``, which must not share one."""

    targets: set[str] = set()
    for progress in progresses:
        claimed = _closure_progress_targets(progress)
        if targets & claimed:
            raise ValueError("Closures claimed together must not share a session.")
        targets |= claimed
    return targets


class ClosureProgressIndex(dict[tuple[str, str], dict[str, Any]]):
    """Closure progress keyed by ``(root_session_id, plan_id)`` and indexed by target.

    A progress record's targets (its root and planned descendants) never change
    for one key, so lookups by session cost the number of owners of that session
    rather than the number of closures the store has seen.
    """

    def __init__(self) -> None:
        super().__init__()
        self._keys_by_target: dict[str, set[tuple[str, str]]] = {}
        self._order: dict[tuple[str, str], int] = {}
        self._next_order = 0

    def __setitem__(self, key: tuple[str, str], value: dict[str, Any]) -> None:
        if key in self:
            self._unindex(key, self[key])
        super().__setitem__(key, value)
        self._order[key] = self._next_order
        self._next_order += 1
        for target in _closure_progress_targets(value):
            self._keys_by_target.setdefault(target, set()).add(key)

    def __delitem__(self, key: tuple[str, str]) -> None:
        self._unindex(key, self[key])
        super().__delitem__(key)

    def pop(self, key: tuple[str, str], *default: Any) -> Any:
        if key in self:
            self._unindex(key, self[key])
        return super().pop(key, *default)

    def _unindex(self, key: tuple[str, str], value: dict[str, Any]) -> None:
        self._order.pop(key, None)
        for target in _closure_progress_targets(value):
            keys = self._keys_by_target.get(target)
            if keys is None:
                continue
            keys.discard(key)
            if not keys:
                del self._keys_by_target[target]

    def owners(self, session_ids: Iterable[str]) -> tuple[dict[str, Any], ...]:
        """Return progress records that claim any of ``session_ids``, oldest first."""
        keys: set[tuple[str, str]] = set()
        for session_id in session_ids:
            keys.update(self._keys_by_target.get(session_id, ()))
        return tuple(self[key] for key in sorted(keys, key=self._order.__getitem__))

    def owns(self, session_id: str) -> bool:
        return session_id in self._keys_by_target

    def targets(self) -> frozenset[str]:
        return frozenset(self._keys_by_target)


def _check_closure_lineage_owner(
    progress: dict[str, Any], session_ids: Iterable[str], receipt: dict[str, Any] | None = None
) -> None:
    """Only the exact recursive owner may delete a claimed session."""
    for session_id in set(session_ids) & _closure_progress_targets(progress):
        root_id, plan_id = progress["root_session_id"], progress["plan_id"]
        expected_plan = (
            plan_id
            if session_id == root_id
            else session_closure_target_plan_id(plan_id, session_id)
        )
        if receipt is None or receipt.get("plan_id") != expected_plan:
            raise ValueError("Session lineage is owned by an unfinished recursive closure.")
        if session_id != root_id and (
            receipt.get("root_session_id") != root_id
            or receipt.get("target_session_id") != session_id
            or receipt.get("operation") != "recursive"
        ):
            raise ValueError("Recursive closure deletion owner conflicts.")


def _require_releasable_closure_progress(
    progress: dict[str, Any], parents: Mapping[str, str | None]
) -> None:
    """Only a closure that erased no descendant may give up its lineage claim.

    ``parents`` maps each planned descendant that still exists to its current
    parent, read in the release transaction. ``completed`` is saved after each
    descendant's deletion commits, so it can lag; a missing or reparented
    descendant is the evidence that the closure already erased it.
    """
    completed = progress.get("completed")
    if (
        type(completed) is not list
        or completed
        or any(
            parents.get(item["session_id"], _MISSING) != item["parent_session_id"]
            for item in progress.get("descendants", ())
        )
    ):
        raise ValueError(
            "Closure progress already erased descendants; retry the same deletion to finish it."
        )


_MISSING = object()


def _validate_closure_progress_update(existing: dict[str, Any], proposed: dict[str, Any]) -> None:
    for key in (
        "schema_version",
        "root_session_id",
        "plan_id",
        "policy_digest",
        "max_records",
        "max_bytes",
        "phase",
        "descendants",
    ):
        if existing.get(key) != proposed.get(key):
            raise ValueError("Closure progress identity conflict.")
    if not set(existing["completed"]) <= set(proposed["completed"]):
        raise ValueError("Closure progress cannot forget completed descendants.")

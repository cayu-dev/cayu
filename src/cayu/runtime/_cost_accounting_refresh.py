"""Refresh exact totals by repricing only changed attempt groups, with fixed state."""

from __future__ import annotations

import contextlib
import contextvars
import hmac
import json
import secrets
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from datetime import datetime
from hashlib import sha256
from itertools import pairwise
from typing import TYPE_CHECKING, Any

from cayu._validation import (
    MAX_DURABLE_JSON_INTEGER,
    canonical_durable_json_bytes,
    require_clean_nonblank,
    revalidate_model_input,
)
from cayu.budgets.pricing import PriceBook, SessionCostTotals, add_cost_amounts, copy_price_book
from cayu.events import Event
from cayu.runtime._cost_accounting import (
    COST_EVENT_TYPES,
    CostAccountingCursor,
    CostAccountingReducer,
    CostAccountingSnapshot,
    CostGroupKey,
    cost_group_key,
)
from cayu.storage._cost_checkpoint_schema import (
    COST_CHECKPOINT_VERSION,
    CorruptCostCheckpoint,
    PendingCostCheckpointWrite,
    StoredCostCheckpoint,
    parse_checkpoint_timestamp,
)

if TYPE_CHECKING:
    from cayu.sessions.event_queries import EventQuery
    from cayu.sessions.records import EventRecord


_COST_CHECKPOINT_WINDOW: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "cayu_cost_checkpoint_window",
    default=None,
)


@contextlib.contextmanager
def cost_checkpoint_window(window_key: str | None) -> Iterator[None]:
    """Tag a budget cost read with its window storage key without changing SessionStore APIs."""
    token = _COST_CHECKPOINT_WINDOW.set(window_key)
    try:
        yield
    finally:
        _COST_CHECKPOINT_WINDOW.reset(token)


budget_cost_window = cost_checkpoint_window


def window_changes(
    read: CostAccountingRead,
) -> tuple[tuple[datetime | None, datetime | None], ...]:
    """Return disjoint time intervals whose membership differs between old and new queries."""
    old, new = read.old_query, read.query
    endpoints = sorted(
        {value for value in (old.since, old.until, new.since, new.until) if value is not None}
    )
    boundaries = [None, *endpoints, None]
    intervals = []

    def included(
        since: datetime | None,
        until: datetime | None,
        lower: datetime | None,
        upper: datetime | None,
    ) -> bool:
        return (since is None or (lower is not None and lower >= since)) and (
            until is None or (upper is not None and upper <= until)
        )

    for lower, upper in pairwise(boundaries):
        if included(old.since, old.until, lower, upper) != included(
            new.since, new.until, lower, upper
        ):
            intervals.append((lower, upper))
    return tuple(intervals)


def window_reusable(
    old_since: datetime | None,
    old_until: datetime | None,
    new_since: datetime | None,
    new_until: datetime | None,
) -> bool:
    """Return whether refreshing from ``[old_since, old_until)`` beats a cold read."""
    if old_since == new_since and old_until == new_until:
        return True
    if (old_since is None) != (new_since is None) or (old_until is None) != (new_until is None):
        return False
    if old_until is not None and new_since is not None and old_until <= new_since:
        return False
    if new_until is not None and old_since is not None and new_until <= old_since:
        return False
    if (
        old_since is not None
        and old_until is not None
        and new_since is not None
        and new_until is not None
    ):
        overlap_start = max(old_since, new_since)
        overlap_end = min(old_until, new_until)
        overlap = overlap_end - overlap_start
        expired = (old_until - old_since) - overlap
        entered = (new_until - new_since) - overlap
        if expired >= overlap or entered >= overlap:
            return False
    return True


def serialize_cost_totals(totals: SessionCostTotals) -> str:
    """Serialize ``SessionCostTotals`` including excluded enforcement fields and exact Decimal."""
    payload = totals.model_dump(mode="json")
    payload["total_cost"] = str(totals.total_cost)
    payload["missing_pricing_by_provider"] = dict(totals.missing_pricing_by_provider)
    payload["interrupted_model_steps"] = totals.interrupted_model_steps
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def deserialize_cost_totals(raw: str) -> SessionCostTotals:
    """Strictly parse and validate serialized checkpoint totals."""
    data = json.loads(raw)
    if type(data) is not dict:
        raise ValueError("Stored cost checkpoint totals must be a JSON object.")
    if type(data.get("total_cost")) is not str:
        raise ValueError("Stored cost checkpoint total_cost must be a decimal string.")
    return SessionCostTotals.model_validate(data)


def cost_checkpoint_scope_eligible(
    query: EventQuery,
    *,
    details: bool,
    by_session: bool,
    filtered: bool,
) -> bool:
    """Return whether a cost read may consult and update shared store checkpoints."""
    from cayu.sessions._access_rules import _query_bounds

    if details or by_session or filtered:
        return False
    if _query_bounds.get() is not None:
        return False
    if (
        query.session_id is not None
        or query.session_ids
        or query.event_id is not None
        or query.interaction_id is not None
        or query.budget_limit_id is not None
        or query.model_step_id is not None
        or query.parent_model_step_id is not None
        or query.operation_attempt_id is not None
        or query.event_type is not None
        or query.exclude_event_types
        or query.environment_name is not None
        or query.workflow_name is not None
        or query.workflow_attempt_id is not None
        or query.workflow_step_id is not None
        or query.workflow_attempt_fenced
        or query.tool_name is not None
        or query.task_id is not None
        or query.labels
        or (query.after_sequence is not None and query.after_sequence > 0)
        or query.before_sequence is not None
    ):
        return False
    return not (query.causal_budget_id is not None and query.agent_name is not None)


def cost_checkpoint_persist_window_key(
    query: EventQuery,
    *,
    window_key: str | None = None,
) -> str | None:
    """Resolve the persistable checkpoint window key, or ``None`` for ad-hoc ranges."""
    effective = _COST_CHECKPOINT_WINDOW.get() if window_key is None else window_key
    if effective is None:
        return "all_time" if query.since is None and query.until is None else None
    if effective == "all_time":
        return "all_time" if query.since is None and query.until is None else None
    if query.since is not None and query.until is not None:
        return effective
    return None


def checkpoint_strictly_advances(
    existing: StoredCostCheckpoint | None,
    candidate: StoredCostCheckpoint,
) -> bool:
    """Return whether ``candidate`` strictly supersedes ``existing`` for the same primary key."""
    if existing is None:
        return True
    if existing.checkpoint_version != candidate.checkpoint_version:
        return True
    if candidate.generation != existing.generation:
        return candidate.generation > existing.generation
    if candidate.window_since is None and candidate.window_until is None:
        if existing.window_since is not None or existing.window_until is not None:
            return True
        return candidate.through_sequence > existing.through_sequence
    if candidate.window_since is not None and candidate.window_until is not None:
        if existing.window_since is None or existing.window_until is None:
            return True
        return (
            candidate.window_since,
            candidate.window_until,
            candidate.through_sequence,
        ) > (
            existing.window_since,
            existing.window_until,
            existing.through_sequence,
        )
    return False


@dataclass(frozen=True)
class LoadedCostCheckpoints:
    """Validated checkpoints read from durable storage plus any corrupt target row to repair."""

    valid: tuple[StoredCostCheckpoint, ...]
    existing_target: StoredCostCheckpoint | None
    repair: CorruptCostCheckpoint | None


def parse_stored_cost_checkpoint_rows(
    rows: Iterable[tuple[Any, Any, Any, Any, Any, Any, Any]],
    *,
    scope_digest: str,
    pricing_digest: str,
    generation: int,
    currency: str,
    expected_session_id: str,
    persist_window_key: str | None,
) -> LoadedCostCheckpoints:
    """Validate raw database checkpoint rows, isolating corrupt target rows for self-healing."""
    valid: list[StoredCostCheckpoint] = []
    existing_target: StoredCostCheckpoint | None = None
    repair: CorruptCostCheckpoint | None = None
    for (
        window_key,
        checkpoint_version,
        row_generation,
        window_since_raw,
        window_until_raw,
        through_sequence_raw,
        totals_json_raw,
    ) in rows:
        if type(window_key) is not str or not window_key:
            continue
        if checkpoint_version != COST_CHECKPOINT_VERSION or row_generation != generation:
            continue
        try:
            window_since = parse_checkpoint_timestamp(window_since_raw)
            window_until = parse_checkpoint_timestamp(window_until_raw)
            if (window_since is None) != (window_until is None):
                raise ValueError("Checkpoint window bounds must both be null or both set.")
            if (window_key == "all_time") != (window_since is None):
                raise ValueError("Checkpoint window_key does not match bound nullability.")
            if (
                window_since is not None
                and window_until is not None
                and window_since >= window_until
            ):
                raise ValueError("Checkpoint window_since must precede window_until.")
            if (
                type(through_sequence_raw) is not int
                or through_sequence_raw < 0
                or through_sequence_raw > MAX_DURABLE_JSON_INTEGER
            ):
                raise ValueError("Checkpoint through_sequence is out of range.")
            if type(totals_json_raw) is not str:
                raise ValueError("Checkpoint totals_json must be text.")
            totals = deserialize_cost_totals(totals_json_raw)
            if totals.currency != currency:
                raise ValueError("Checkpoint totals currency mismatch.")
            if totals.session_id != expected_session_id:
                raise ValueError("Checkpoint totals session_id mismatch.")
        except (TypeError, ValueError):
            if window_key == persist_window_key:
                repair = CorruptCostCheckpoint(
                    window_since_raw=window_since_raw,
                    window_until_raw=window_until_raw,
                    through_sequence_raw=through_sequence_raw,
                    totals_json_raw=totals_json_raw,
                )
            continue
        cp = StoredCostCheckpoint(
            scope_digest=scope_digest,
            pricing_digest=pricing_digest,
            window_key=window_key,
            checkpoint_version=COST_CHECKPOINT_VERSION,
            generation=generation,
            window_since=window_since,
            window_until=window_until,
            through_sequence=through_sequence_raw,
            totals=totals,
        )
        valid.append(cp)
        if window_key == persist_window_key:
            existing_target = cp
    return LoadedCostCheckpoints(
        valid=tuple(valid),
        existing_target=existing_target,
        repair=repair,
    )


def _baseline_rank(
    query: EventQuery,
    since: datetime | None,
    until: datetime | None,
    through_sequence: int,
) -> tuple[int, float, int]:
    if since == query.since and until == query.until:
        return (1, 0.0, through_sequence)
    if (
        since is not None
        and until is not None
        and query.since is not None
        and query.until is not None
    ):
        overlap = min(until, query.until) - max(since, query.since)
        changed = ((until - since) - overlap) + ((query.until - query.since) - overlap)
        return (0, -changed.total_seconds(), through_sequence)
    return (0, float("-inf"), through_sequence)


def select_cost_checkpoint_baseline(
    query: EventQuery,
    *,
    cursor: CostAccountingCursor,
    authority: CostAccountingAuthority,
    caller_previous: CostAccountingSnapshot | None,
    checkpoints: Iterable[StoredCostCheckpoint],
) -> CostAccountingSnapshot | None:
    """Pick the cheapest valid baseline among caller ``previous`` and stored checkpoints."""
    best: CostAccountingSnapshot | None = None
    best_rank: tuple[int, float, int] | None = None

    if caller_previous is not None and caller_previous.cursor is not None:
        prev_cursor = caller_previous.cursor
        if (
            prev_cursor.scope_digest == cursor.scope_digest
            and prev_cursor.pricing_digest == cursor.pricing_digest
            and caller_previous.durable_totals is not None
            and prev_cursor.generation == cursor.generation
            and window_reusable(prev_cursor.since, prev_cursor.until, query.since, query.until)
            and authority.verify(caller_previous)
        ):
            best = caller_previous
            best_rank = _baseline_rank(
                query,
                prev_cursor.since,
                prev_cursor.until,
                caller_previous.through_sequence,
            )

    for cp in checkpoints:
        if cp.generation != cursor.generation:
            continue
        if not window_reusable(cp.window_since, cp.window_until, query.since, query.until):
            continue
        rank = _baseline_rank(query, cp.window_since, cp.window_until, cp.through_sequence)
        if best_rank is None or rank > best_rank:
            snapshot_cursor = CostAccountingCursor(
                scope_digest=cp.scope_digest,
                pricing_digest=cp.pricing_digest,
                generation=cp.generation,
                since=cp.window_since,
                until=cp.window_until,
            )
            copied_totals = cp.totals.model_copy(deep=True)
            best = authority.authorize(
                CostAccountingSnapshot(
                    through_sequence=cp.through_sequence,
                    totals=copied_totals,
                    durable_totals=copied_totals.model_copy(deep=True),
                    cursor=snapshot_cursor,
                )
            )
            best_rank = rank

    return best


def build_pending_checkpoint_write(
    snapshot: CostAccountingSnapshot,
    *,
    persist_window_key: str | None,
    existing_target: StoredCostCheckpoint | None,
    repair: CorruptCostCheckpoint | None = None,
) -> PendingCostCheckpointWrite | None:
    """Construct a conditional write-back iff the durable checkpoint strictly advanced."""
    if persist_window_key is None or snapshot.cursor is None or snapshot.durable_totals is None:
        return None
    candidate = StoredCostCheckpoint(
        scope_digest=snapshot.cursor.scope_digest,
        pricing_digest=snapshot.cursor.pricing_digest,
        window_key=persist_window_key,
        checkpoint_version=COST_CHECKPOINT_VERSION,
        generation=snapshot.cursor.generation,
        window_since=snapshot.cursor.since,
        window_until=snapshot.cursor.until,
        through_sequence=snapshot.through_sequence,
        totals=snapshot.durable_totals.model_copy(deep=True),
    )
    if repair is None and not checkpoint_strictly_advances(existing_target, candidate):
        return None
    return PendingCostCheckpointWrite(
        checkpoint=candidate,
        totals_json=serialize_cost_totals(candidate.totals),
        repair=repair,
    )


class CostCheckpointMemoryCache:
    """Store-owned in-memory mirror of ``cayu_cost_checkpoints`` for memory backends."""

    def __init__(self) -> None:
        self._generation = 0
        self._by_scope_pricing: dict[tuple[str, str], dict[str, StoredCostCheckpoint]] = {}

    def invalidate(self, generation: int) -> None:
        if generation != self._generation:
            self._by_scope_pricing.clear()
            self._generation = generation

    def load(
        self, scope_digest: str, pricing_digest: str, generation: int
    ) -> tuple[StoredCostCheckpoint, ...]:
        if generation != self._generation:
            self._by_scope_pricing.clear()
            self._generation = generation
            return ()
        bucket = self._by_scope_pricing.get((scope_digest, pricing_digest))
        if not bucket:
            return ()
        return tuple(replace(cp, totals=cp.totals.model_copy(deep=True)) for cp in bucket.values())

    def target(
        self, scope_digest: str, pricing_digest: str, window_key: str, generation: int
    ) -> StoredCostCheckpoint | None:
        if generation != self._generation:
            self._by_scope_pricing.clear()
            self._generation = generation
            return None
        bucket = self._by_scope_pricing.get((scope_digest, pricing_digest))
        cp = None if bucket is None else bucket.get(window_key)
        return None if cp is None else replace(cp, totals=cp.totals.model_copy(deep=True))

    def store(self, checkpoint: StoredCostCheckpoint) -> None:
        if checkpoint.generation < self._generation:
            return
        if checkpoint.generation > self._generation:
            self._by_scope_pricing.clear()
            self._generation = checkpoint.generation
        bucket = self._by_scope_pricing.setdefault(
            (checkpoint.scope_digest, checkpoint.pricing_digest), {}
        )
        existing = bucket.get(checkpoint.window_key)
        if checkpoint_strictly_advances(existing, checkpoint):
            bucket[checkpoint.window_key] = replace(
                checkpoint, totals=checkpoint.totals.model_copy(deep=True)
            )

    def select(
        self,
        query: EventQuery,
        *,
        cursor: CostAccountingCursor,
        authority: CostAccountingAuthority,
        caller_previous: CostAccountingSnapshot | None,
    ) -> CostAccountingSnapshot | None:
        cached = self.load(cursor.scope_digest, cursor.pricing_digest, cursor.generation)
        return select_cost_checkpoint_baseline(
            query,
            cursor=cursor,
            authority=authority,
            caller_previous=caller_previous,
            checkpoints=cached,
        )

    def remember(self, snapshot: CostAccountingSnapshot, *, window_key: str) -> None:
        if snapshot.cursor is None:
            return
        existing = self.target(
            snapshot.cursor.scope_digest,
            snapshot.cursor.pricing_digest,
            window_key,
            snapshot.cursor.generation,
        )
        pending = build_pending_checkpoint_write(
            snapshot,
            persist_window_key=window_key,
            existing_target=existing,
        )
        if pending is not None:
            self.store(pending.checkpoint)


CostBaselineCache = CostCheckpointMemoryCache


def cost_accounting_cursor(
    query: EventQuery,
    pricing: PriceBook,
    currency: str,
    reported_charges: bool,
    *,
    generation: int = 0,
) -> tuple[PriceBook, str, CostAccountingCursor]:
    """Snapshot pricing, normalize currency, and derive the scope/pricing digests."""
    pricing_snapshot = copy_price_book(pricing)
    normalized_currency = require_clean_nonblank(currency, "currency").upper()
    cursor = _cursor(query, pricing_snapshot, normalized_currency, reported_charges).model_copy(
        update={"generation": generation}
    )
    return pricing_snapshot, normalized_currency, cursor


class CostAccountingAuthority:
    """Authenticate ephemeral cursor totals to one store instance and deletion revision."""

    def __init__(self) -> None:
        self._key = secrets.token_bytes(32)

    def _signature(self, snapshot: CostAccountingSnapshot) -> str:
        if snapshot.cursor is None or snapshot.durable_totals is None:
            raise ValueError("Incremental cost cursor is incomplete.")
        message = {
            "cursor": snapshot.cursor.model_dump(mode="json", exclude={"signature"}),
            "through_sequence": snapshot.through_sequence,
            "durable_totals": snapshot.durable_totals.model_dump(mode="json"),
            # Left out of a dump, so bound here.
            "missing_pricing_by_provider": snapshot.durable_totals.missing_pricing_by_provider,
            "interrupted_model_steps": snapshot.durable_totals.interrupted_model_steps,
        }
        return hmac.new(
            self._key, canonical_durable_json_bytes(message, "cost cursor"), sha256
        ).hexdigest()

    def verify(self, snapshot: CostAccountingSnapshot) -> bool:
        if snapshot.cursor is None:
            return False
        try:
            return hmac.compare_digest(snapshot.cursor.signature, self._signature(snapshot))
        except (TypeError, ValueError):
            return False

    def authorize(self, snapshot: CostAccountingSnapshot) -> CostAccountingSnapshot:
        assert snapshot.cursor is not None
        cursor = snapshot.cursor.model_copy(update={"signature": self._signature(snapshot)})
        return snapshot.model_copy(update={"cursor": cursor})


def _cursor(
    query: EventQuery, pricing: PriceBook, currency: str, reported_charges: bool
) -> CostAccountingCursor:
    scope = query.model_dump(mode="json", exclude={"since", "until", "limit", "order_by"})
    prices: dict[str, Any] = {
        "currency": currency.upper(),
        "pricing": pricing.model_dump(mode="json"),
    }
    if reported_charges:
        prices["reported_charges"] = True
    return CostAccountingCursor(
        scope_digest=sha256(canonical_durable_json_bytes(scope, "cost scope")).hexdigest(),
        pricing_digest=sha256(canonical_durable_json_bytes(prices, "cost pricing")).hexdigest(),
        since=query.since,
        until=query.until,
    )


def _apply_delta(
    total: SessionCostTotals,
    new: SessionCostTotals,
    old: SessionCostTotals,
) -> SessionCostTotals:
    return SessionCostTotals(
        session_id=total.session_id,
        currency=total.currency,
        model_steps=total.model_steps + new.model_steps - old.model_steps,
        priced_model_steps=total.priced_model_steps
        + new.priced_model_steps
        - old.priced_model_steps,
        unpriced_model_steps=total.unpriced_model_steps
        + new.unpriced_model_steps
        - old.unpriced_model_steps,
        auxiliary_attempts=total.auxiliary_attempts
        + new.auxiliary_attempts
        - old.auxiliary_attempts,
        unpriced_auxiliary_attempts=total.unpriced_auxiliary_attempts
        + new.unpriced_auxiliary_attempts
        - old.unpriced_auxiliary_attempts,
        interrupted_model_steps=total.interrupted_model_steps
        + new.interrupted_model_steps
        - old.interrupted_model_steps,
        missing_usage_model_steps=total.missing_usage_model_steps
        + new.missing_usage_model_steps
        - old.missing_usage_model_steps,
        missing_pricing_model_steps=total.missing_pricing_model_steps
        + new.missing_pricing_model_steps
        - old.missing_pricing_model_steps,
        unsupported_pricing_model_steps=total.unsupported_pricing_model_steps
        + new.unsupported_pricing_model_steps
        - old.unsupported_pricing_model_steps,
        missing_pricing_by_provider=_count_delta(
            total.missing_pricing_by_provider,
            new.missing_pricing_by_provider,
            old.missing_pricing_by_provider,
        ),
        total_cost=add_cost_amounts(total.total_cost, new.total_cost, old.total_cost.copy_negate()),
    )


def _count_delta(total: dict[str, int], new: dict[str, int], old: dict[str, int]) -> dict[str, int]:
    counts = {
        key: total.get(key, 0) + new.get(key, 0) - old.get(key, 0) for key in {*total, *new, *old}
    }
    # A provider whose last gap was repriced leaves the count; a negative one is refused
    # by the totals' own validation.
    return {key: count for key, count in counts.items() if count != 0}


class CostAccountingRead:
    """Cold stream or prior totals plus exact old/new contributions of changed groups.

    The store supplies each changed group's complete evidence in one snapshot,
    hosted rows before completions. No historical contributions are cached here.
    A pending tail affects only the returned effective totals, never the durable
    baseline retained for the next refresh.
    """

    def __init__(
        self,
        query: EventQuery,
        pricing: PriceBook,
        *,
        currency: str,
        details: bool = False,
        by_session: bool = False,
        additional_events: tuple[Event, ...] = (),
        max_detail_bytes: int | None = None,
        previous: CostAccountingSnapshot | None = None,
        generation: int = 0,
        through_sequence: int = 0,
        durable_through_sequence: int | None = None,
        authority: CostAccountingAuthority | None = None,
        reported_charges: bool = False,
        _pricing_is_snapshot: bool = False,
    ) -> None:
        from cayu.sessions.event_queries import copy_event_query

        if type(details) is not bool or type(by_session) is not bool:
            raise TypeError("Cost accounting output flags must be bools.")
        if max_detail_bytes is not None and (
            type(max_detail_bytes) is not int or max_detail_bytes < 1
        ):
            raise ValueError("max_detail_bytes must be a positive integer.")
        if durable_through_sequence is not None and (
            type(durable_through_sequence) is not int or durable_through_sequence < 0
        ):
            raise ValueError("durable_through_sequence must be a non-negative integer.")
        self.query = query
        self._pricing = pricing if _pricing_is_snapshot else copy_price_book(pricing)
        self._currency = require_clean_nonblank(currency, "currency").upper()
        self._authority = authority or CostAccountingAuthority()
        self._reported_charges = reported_charges
        self._cursor = _cursor(query, self._pricing, self._currency, reported_charges).model_copy(
            update={"generation": generation}
        )
        if previous is not None and type(previous) is not CostAccountingSnapshot:
            raise TypeError("previous must be a CostAccountingSnapshot.")
        self.previous = None
        if previous is not None and not details and not by_session:
            if type(previous) is not CostAccountingSnapshot:
                raise TypeError("previous must be a CostAccountingSnapshot.")
            cursor = previous.cursor
            if cursor is not None and (
                cursor.scope_digest == self._cursor.scope_digest
                and cursor.pricing_digest == self._cursor.pricing_digest
                and previous.durable_totals is not None
                and cursor.generation == generation
                and window_reusable(cursor.since, cursor.until, query.since, query.until)
                and self._authority.verify(previous)
            ):
                self.previous = previous
        self.incremental = self.previous is not None
        self._cold: CostAccountingReducer | None = None
        self._cold_durable: CostAccountingReducer | None = None
        self._pending: dict[CostGroupKey, tuple[Event, ...]] = {}
        for event in additional_events:
            key = cost_group_key(event)
            self._pending[key] = (*self._pending.get(key, ()), event)
        self._key: CostGroupKey | None = None
        self._old: CostAccountingReducer | None = None
        self._new: CostAccountingReducer | None = None
        self._new_durable: CostAccountingReducer | None = None
        self._through = max(query.after_sequence or 0, through_sequence)
        self._durable_through: int | None = None
        self._split_durable = False
        self.old_query = query
        self.source_query = query
        self._total: SessionCostTotals | None = None
        self._durable_total: SessionCostTotals | None = None
        if self.previous is None:
            if durable_through_sequence is not None:
                self._durable_through = max(query.after_sequence or 0, durable_through_sequence)
                self._split_durable = self._through > self._durable_through
            self._cold = CostAccountingReducer(
                query,
                self._pricing,
                currency=currency,
                details=details,
                by_session=by_session,
                additional_events=additional_events,
                max_detail_bytes=max_detail_bytes,
                reported_charges=reported_charges,
                _pricing_is_snapshot=True,
            )
            if additional_events or self._split_durable:
                self._cold_durable = self._reducer(query)
        else:
            assert self.previous.cursor is not None
            assert self.previous.durable_totals is not None
            # Revalidated with its excluded fields, which a plain dump leaves out.
            self._total = revalidate_model_input(self.previous.durable_totals, SessionCostTotals)
            self._durable_total = self._total
            self._through = max(self.previous.through_sequence, through_sequence)
            if durable_through_sequence is not None:
                self._durable_through = max(
                    self.previous.through_sequence, durable_through_sequence
                )
                self._split_durable = self._through > self._durable_through
            self.old_query = copy_event_query(
                query,
                update={
                    "since": self.previous.cursor.since,
                    "until": self.previous.cursor.until,
                },
            )
            since = (
                None
                if query.since is None or self.old_query.since is None
                else min(query.since, self.old_query.since)
            )
            until = (
                None
                if query.until is None or self.old_query.until is None
                else max(query.until, self.old_query.until)
            )
            self.source_query = copy_event_query(query, update={"since": since, "until": until})

    def _reducer(self, query: EventQuery, pending: tuple[Event, ...] = ()) -> CostAccountingReducer:
        return CostAccountingReducer(
            query,
            self._pricing,
            currency=self._currency,
            additional_events=pending,
            reported_charges=self._reported_charges,
            _pricing_is_snapshot=True,
        )

    def _matches(self, record: EventRecord, query: EventQuery) -> bool:
        from cayu.sessions.event_queries import _event_record_matches

        return _event_record_matches(
            record, query, frozenset(str(kind) for kind in COST_EVENT_TYPES), frozenset()
        )

    @property
    def remaining_pending_keys(self) -> tuple[CostGroupKey, ...]:
        """At most the explicit 256-event tail, for store lookups before finishing."""
        return tuple(self._pending)

    def add(self, sequence: int, event: Event) -> None:
        from cayu.sessions.records import EventRecord

        if self._cold is not None:
            self._cold.add(sequence, event)
            if self._cold_durable is not None and (
                self._durable_through is None or sequence <= self._durable_through
            ):
                self._cold_durable.add(sequence, event)
            return
        key = cost_group_key(event)
        if key != self._key:
            self._finish_group()
            self._start_group(key)
        record = EventRecord(sequence=sequence, event=event)
        assert self.previous is not None
        assert self._new is not None and self._old is not None
        if sequence <= self.previous.through_sequence and self._matches(record, self.old_query):
            self._old.add(sequence, event)
        if self._matches(record, self.query):
            self._new.add(sequence, event)
            if self._new_durable is not None and (
                self._durable_through is None or sequence <= self._durable_through
            ):
                self._new_durable.add(sequence, event)
            if self._durable_through is None:
                self._through = max(self._through, sequence)

    def _start_group(self, key: CostGroupKey) -> None:
        self._key = key
        pending = self._pending.pop(key, ())
        self._old = self._reducer(self.old_query)
        self._new = self._reducer(self.query, pending)
        self._new_durable = self._reducer(self.query) if (pending or self._split_durable) else None

    def _finish_group(self) -> None:
        if self._key is None:
            return
        assert self._new is not None and self._old is not None
        assert self._total is not None and self._durable_total is not None
        new = self._new.snapshot().totals
        old = self._old.snapshot().totals
        durable = self._new_durable.snapshot().totals if self._new_durable is not None else new
        self._total = _apply_delta(self._total, new, old)
        self._durable_total = _apply_delta(self._durable_total, durable, old)
        self._key = None

    def snapshot(self) -> CostAccountingSnapshot:
        if self._cold is not None:
            result = self._cold.snapshot()
            durable = (
                self._cold_durable.snapshot().totals
                if self._cold_durable is not None
                else result.totals.model_copy(deep=True)
            )
            through = (
                self._durable_through
                if self._durable_through is not None
                else max(result.through_sequence, self._through)
            )
            return self._authority.authorize(
                result.model_copy(
                    update={
                        "durable_totals": durable,
                        "cursor": self._cursor,
                        "through_sequence": through,
                    }
                )
            )
        self._finish_group()
        while self._pending:
            self._start_group(next(iter(self._pending)))
            self._finish_group()
        assert self._total is not None and self._durable_total is not None
        through = self._durable_through if self._durable_through is not None else self._through
        durable_totals = (
            self._durable_total.model_copy(deep=True)
            if self._durable_total is self._total
            else self._durable_total
        )
        return self._authority.authorize(
            CostAccountingSnapshot(
                through_sequence=through,
                totals=self._total,
                durable_totals=durable_totals,
                cursor=self._cursor,
            )
        )

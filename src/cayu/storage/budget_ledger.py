from __future__ import annotations

import json
import sqlite3
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from decimal import MAX_PREC, Decimal, localcontext
from pathlib import Path
from typing import Any, Literal

from cayu._clock import utc_clock, utc_duration_cutoff
from cayu._validation import (
    require_durable_clean_nonblank as require_clean_nonblank,
)
from cayu._validation import (
    require_nonblank,
)
from cayu.budgets._batch import (
    BudgetBatchResult,
    batch_failure,
    prepare_batch,
    replay_batch,
    stamp_batch,
)
from cayu.budgets._managed_amounts import ManagedAmountAnswer, kept_answers
from cayu.budgets._opening_spend import opening_spend_record, validate_existing_opening_spend
from cayu.budgets._pending_charges import ChargeOutcome, PendingCharge, correction
from cayu.budgets.amounts import StoredSetAmount
from cayu.budgets.base import (
    DEFAULT_RESERVATION_TTL_SECONDS,
    BudgetBindingAllowanceExhausted,
    BudgetBindingRegistrationConflict,
    BudgetLedger,
    BudgetLimit,
    BudgetReconciliation,
    BudgetReconciliationPricing,
    BudgetReservationIdentityConflict,
    BudgetReservationRecord,
    BudgetReservationResult,
    BudgetScope,
    BudgetSettlementCursor,
    BudgetSettlementFallback,
    BudgetSettlementRecord,
    BudgetWindow,
    _budget_reservation_amount,
    _budget_settlement_record,
    _copy_budget_settlement_cursor,
    _CountedReservations,
    _EffectiveBudgetLimit,
    _ensure_effective_budget_limit,
    _exact_sum,
    _expired_before,
    _expired_reservation_reason,
    _limit_at_set_amount,
    _limit_at_stored_amount,
    _reconciled_record,
    _reconciliation_from_record,
    _released_record,
    _require_limit_identities,
    _reservation_is_expired,
    _reservation_result,
    _utc_datetime,
    _validate_amount,
    _validate_reservation_id_batch,
    _validate_reservation_ttl,
    _validate_settlement_page_limit,
    copy_budget_settlement_fallback,
    copy_budget_window,
    new_budget_reservation_id,
)
from cayu.budgets.billing import BillingIdentity, copy_billing_identity
from cayu.budgets.request_charge_reads import (
    LateChargeQuery,
    LateChargeRow,
    LateChargeRows,
    RequestChargeSettlement,
)
from cayu.budgets.reservation_reads import ReservationListQuery, ReservationRows
from cayu.execution_units import (
    ModelAttemptIdentity,
    copy_model_attempt_identity,
)
from cayu.storage._budget_amount_schema import (
    DELETE_SQL,
    INSERT_SQL,
    READ_SQL,
    stored_answer,
)
from cayu.storage._budget_set_amount_schema import (
    INSERT_SET_AMOUNT_SQL,
    READ_SET_AMOUNT_SQL,
    SET_BUDGET_AMOUNT_REVISION,
    UPDATE_SET_AMOUNT_SQL,
    stored_set_amount,
)
from cayu.storage._phase_timing import TimedStoreLock
from cayu.storage._request_charge_schema import (
    CHARGES_SQL,
    ESTIMATED_SQL,
    KEEP_SQL,
    LATE_CHARGE_COLUMNS,
    LATE_CHARGE_OPEN_SQL,
    LATE_CHARGES_SQL,
    OLDEST_FIRST_SQL,
    PENDING_SQL,
    SETTLE_BY_HAND_SQL,
    SETTLE_SQL,
    STANDING_SQL,
)
from cayu.storage.targets import require_sqlite_store_allowed

from . import _sqlite_connection as sqlite_connection
from . import _sqlite_records as sqlite_records
from . import _sqlite_support as sqlite_support
from . import migrations as schema

#: The bounds of a limit's window on when a call was settled.
_WINDOW_SQL = (
    "AND (? IS NULL OR reservation.updated_at >= ?) AND (? IS NULL OR reservation.updated_at < ?)"
)
_SQLITE_MIN_REQUIRED_REVISION = SET_BUDGET_AMOUNT_REVISION
_RECORD_COLUMNS = """
    reservation_id, budget_limit_id, model_step_id, model_attempt_id,
    scope, budget_key, budget_window, currency, session_id,
    agent_name, environment_name, provider_name, model,
    billing_identity_json, settlement_event_payload_json, settlement_fallback_json,
    dispatch_id, dispatched_at, reserved_amount, actual_amount,
    status, reason, created_at, updated_at
"""


def _key_filter(scope: BudgetScope, key: str | None) -> tuple[str, list[str]]:
    if key is None:
        return "scope = ? AND budget_key IS NULL", [scope]
    return "scope = ? AND budget_key = ?", [scope, key]


class SQLiteBudgetLedger(BudgetLedger):
    """SQLite-backed atomic budget reservation ledger.

    The ``cayu_budget_reservations`` table is owned by the shared migration
    machinery (revision 8), not created ad hoc by this class.
    """

    _producer_budget_readback_version = 1
    _reads_managed_amounts = True
    _records_opening_spend = True
    _keeps_pending_charges = True

    def __init__(
        self,
        path: str | Path,
        *,
        clock: Callable[[], datetime] | None = None,
        reservation_ttl_seconds: int | None = DEFAULT_RESERVATION_TTL_SECONDS,
        schema_mode: schema.SchemaMode = schema.SchemaMode.CREATE,
        read_only: bool = False,
    ) -> None:
        """Open the ledger at ``path``.

        ``read_only=True`` reads a ledger another process writes. It never creates or
        migrates the file, requires ``schema_mode=SchemaMode.VALIDATE``, and its writes
        fail. While the file has no ledger table and no recorded schema revision, its
        reads answer as an empty ledger does. A missing file is an error, since the path
        may be wrong, and so are ledger tables without a recorded revision. Pass the writer's
        ``reservation_ttl_seconds``, which decides which holds count as expired.
        """

        require_sqlite_store_allowed("SQLiteBudgetLedger")
        if isinstance(path, Path):
            db_path = path
        elif type(path) is str:
            db_path = Path(require_nonblank(path, "path"))
        else:
            raise TypeError("SQLiteBudgetLedger path must be a string or Path.")
        if not isinstance(schema_mode, schema.SchemaMode):
            raise TypeError("schema_mode must be a SchemaMode.")
        if type(read_only) is not bool:
            raise TypeError("read_only must be a bool.")
        if read_only and schema_mode is not schema.SchemaMode.VALIDATE:
            raise ValueError("read_only SQLite stores require schema_mode=validate.")

        self.path = db_path
        self._lock = TimedStoreLock()
        self._clock = utc_clock(clock)
        self._reservation_ttl_seconds = _validate_reservation_ttl(reservation_ttl_seconds)
        self._awaiting_schema = read_only
        if read_only:
            self._connection = (
                sqlite_connection.connect(db_path, read_only=True)
                if sqlite_support.current_diagnostic_store_inspection() is None
                else sqlite_connection.connect_read_only_inspection(db_path)
            )
            try:
                self._has_no_tables_unlocked()
            except BaseException:
                self._connection.close()
                raise
            return
        self._connection = sqlite_connection.connect(db_path)
        self._connection.row_factory = sqlite3.Row
        sqlite_support.reconcile_schema(
            self._connection,
            schema_mode,
            app_min_supported=_SQLITE_MIN_REQUIRED_REVISION,
        )

    def _has_no_tables_unlocked(self) -> bool:
        """Whether a read-only ledger's file still waits for its writer to create tables.

        Only a file without any ledger table proves that nothing was reserved. Both checks
        read one snapshot, so a writer creating the tables between them can't look like a
        ledger that lost its schema record.
        """

        if not self._awaiting_schema:
            return False
        with sqlite_connection._transaction(self._connection, begin_immediate=False):
            try:
                sqlite_support.reconcile_schema(
                    self._connection,
                    schema.SchemaMode.VALIDATE,
                    app_min_supported=_SQLITE_MIN_REQUIRED_REVISION,
                )
            except schema.SchemaUninitialized as error:
                table = self._connection.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' "
                    "AND (name GLOB 'cayu_budget_*' OR name = 'budget_reservations') LIMIT 1"
                ).fetchone()
                if table is None:
                    return True
                raise schema.SchemaUninitialized(
                    f"Budget ledger table {table[0]} exists, but the file has no record of its "
                    "Cayu schema revision, so its reservations cannot be read. Restore a copy "
                    "that has its cayu_schema_migrations rows. For a ledger from before "
                    "revisions were recorded, back up the file and run `cayu storage migrate`."
                ) from error
        self._awaiting_schema = False
        return False

    def _pin_snapshot_unlocked(self) -> datetime:
        """Fix what the open read transaction sees, and return the time it is judged at."""

        self._connection.execute("SELECT 1 FROM cayu_budget_reservations LIMIT 1").fetchone()
        return self._clock()

    @property
    def reservation_ttl_seconds(self) -> int | None:
        return self._reservation_ttl_seconds

    def durable_state_paths(self) -> tuple[Path, ...]:
        """Return the primary SQLite database file."""

        if self.path == Path(":memory:"):
            return ()
        return (self.path.resolve(),)

    async def register_budget_binding(
        self,
        *,
        binding_id: str,
        authority_digest: str,
        allowance: int,
    ) -> None:
        binding_id = require_clean_nonblank(binding_id, "binding_id")
        authority_digest = require_clean_nonblank(authority_digest, "authority_digest")
        async with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                self._connection.execute(
                    """
                    INSERT OR IGNORE INTO cayu_budget_bindings
                        (binding_id, authority_digest, allowance, registered_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (binding_id, authority_digest, allowance, self._clock().isoformat()),
                )
                row = self._connection.execute(
                    "SELECT authority_digest, allowance "
                    "FROM cayu_budget_bindings WHERE binding_id = ?",
                    (binding_id,),
                ).fetchone()
                if row is None:
                    raise RuntimeError("Budget binding registration disappeared during conflict.")
                if (row[0], row[1]) != (authority_digest, allowance):
                    raise BudgetBindingRegistrationConflict(
                        "Budget binding id is already registered with different authority."
                    )
                self._connection.commit()
            except BaseException:
                self._connection.rollback()
                raise

    async def _require_registered_budget_binding(
        self, *, binding_id: str, authority_digest: str, allowance: int
    ) -> None:
        from cayu.budgets._reservation_scan import (
            binding_read_expectation,
            require_binding_readback,
        )

        binding_id, digest, allowance = binding_read_expectation(
            binding_id, authority_digest, allowance
        )
        async with self._lock:
            row = self._connection.execute(
                "SELECT authority_digest, allowance FROM cayu_budget_bindings WHERE binding_id = ?",
                (binding_id,),
            ).fetchone()
            require_binding_readback(row, (digest, allowance))

    async def reserve_batch(
        self,
        *,
        members,
        binding_id=None,
        binding_authority_digest=None,
        binding_allowance=None,
        binding_consumption_id=None,
    ) -> BudgetBatchResult:
        """Reserve all ceilings in one SQLite write transaction."""
        members = prepare_batch(members)
        async with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                existing = tuple(
                    self._load_record_unlocked(m.record.reservation_id)
                    if self._record_exists_unlocked(m.record.reservation_id)
                    else None
                    for m in members
                )
                replay = replay_batch(members, existing)
                if replay is not None:
                    self._connection.commit()
                    return replay
                now = self._clock()
                projected_usage: list[Decimal] = []
                members = tuple(
                    replace(member, limit=self._at_stored_amount_unlocked(member.limit, now))
                    for member in members
                )
                for member in members:
                    self._reap_expired_unlocked(now, limit=member.limit)
                    used = self._used_amount_unlocked(member.limit, now=now)
                    failure = batch_failure(
                        member,
                        used,
                    )
                    if failure is not None:
                        self._connection.commit()
                        return BudgetBatchResult((), failure=failure)
                    projected_usage.append(used + member.record.reserved_amount)
                if binding_id is not None:
                    if not all(
                        v is not None
                        for v in (
                            binding_authority_digest,
                            binding_allowance,
                            binding_consumption_id,
                        )
                    ):
                        raise ValueError("Complete binding consumption identity is required.")
                    binding = self._connection.execute(
                        "SELECT authority_digest, allowance "
                        "FROM cayu_budget_bindings WHERE binding_id = ?",
                        (binding_id,),
                    ).fetchone()
                    if binding is None or (binding[0], binding[1]) != (
                        binding_authority_digest,
                        binding_allowance,
                    ):
                        raise BudgetBindingRegistrationConflict(
                            "Budget binding is not registered exactly."
                        )
                    inserted = self._connection.execute(
                        """
                        INSERT OR IGNORE INTO cayu_budget_binding_consumptions
                            (binding_id, consumption_id, consumed_at)
                        VALUES (?, ?, ?)
                        """,
                        (binding_id, binding_consumption_id, self._clock().isoformat()),
                    ).rowcount
                    if inserted:
                        count = self._connection.execute(
                            "SELECT COUNT(*) FROM cayu_budget_binding_consumptions WHERE binding_id = ?",
                            (binding_id,),
                        ).fetchone()[0]
                        if count > binding_allowance:
                            raise BudgetBindingAllowanceExhausted(
                                "Budget binding allowance is exhausted."
                            )
                result = stamp_batch(members, now, tuple(projected_usage))
                for record in result.records:
                    self._insert_record_unlocked(record)
                self._connection.commit()
                return result
            except BaseException:
                self._connection.rollback()
                raise

    async def _learn_managed_amounts(self, limits: tuple[_EffectiveBudgetLimit, ...]) -> None:
        async with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                now = self._clock()
                for limit in limits:
                    managed = limit.managed_amount
                    if managed is None or managed.answer is None:
                        continue
                    key = (managed.application_id, limit.budget_limit_id)
                    stored = self._stored_amounts_unlocked(key)
                    kept = kept_answers(stored, managed.answer, now=now)
                    if kept == stored:
                        continue
                    self._connection.execute(DELETE_SQL, key)
                    for answer in kept:
                        amount = None if answer.amount is None else str(answer.amount)
                        self._connection.execute(
                            INSERT_SQL,
                            (*key, amount, answer.revision, answer.valid_until.isoformat()),
                        )
                self._connection.commit()
            except BaseException:
                self._connection.rollback()
                raise

    async def _record_opening_spend(
        self, *, limit: _EffectiveBudgetLimit, window_start: datetime, amount: Decimal
    ) -> Decimal:
        record = opening_spend_record(limit, window_start=window_start, amount=amount)
        async with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                row = self._connection.execute(
                    f"SELECT {_RECORD_COLUMNS} FROM cayu_budget_reservations WHERE reservation_id = ?",
                    (record.reservation_id,),
                ).fetchone()
                if row is None:
                    self._insert_record_unlocked(record)
                    standing = record.reserved_amount
                else:
                    standing = validate_existing_opening_spend(self._record_from_row(row), record)
                    if record.reserved_amount > standing:
                        amount_text = str(record.reserved_amount)
                        self._connection.execute(
                            "UPDATE cayu_budget_reservations "
                            "SET reserved_amount = ?, actual_amount = ? WHERE reservation_id = ?",
                            (amount_text, amount_text, record.reservation_id),
                        )
                        standing = record.reserved_amount
                self._connection.commit()
                return standing
            except BaseException:
                self._connection.rollback()
                raise

    async def _completed_settled_amount(
        self, *, limit: _EffectiveBudgetLimit, since: datetime | None, until: datetime | None
    ) -> Decimal:
        cutoff = sqlite_records.format_optional_datetime(
            None if since is None else _utc_datetime(since, "since")
        )
        upper = sqlite_records.format_optional_datetime(
            None if until is None else _utc_datetime(until, "until")
        )
        async with self._lock:
            if self._has_no_tables_unlocked():
                return Decimal("0")
            rows = self._connection.execute(
                """
                SELECT r.actual_amount
                FROM cayu_budget_reservations AS r
                LEFT JOIN cayu_budget_settlements AS s ON s.reservation_id = r.reservation_id
                WHERE r.budget_limit_id = ? AND r.status = 'reconciled'
                  AND (? IS NULL OR r.updated_at >= ?) AND (? IS NULL OR r.updated_at < ?)
                  AND COALESCE(json_extract(s.settlement_json, '$.settlement_kind'), '') != 'conservative'
                """,
                (limit.budget_limit_id, cutoff, cutoff, upper, upper),
            ).fetchall()
        with localcontext(prec=MAX_PREC):
            return sum((Decimal(row[0] or "0") for row in rows), Decimal("0"))

    def _stored_amounts_unlocked(self, key: tuple[str, str]) -> tuple[ManagedAmountAnswer, ...]:
        rows = self._connection.execute(READ_SQL, key).fetchall()
        return tuple(stored_answer(row) for row in rows)

    def _read_set_amount_unlocked(self, key: tuple[str, str]) -> StoredSetAmount | None:
        row = self._connection.execute(READ_SET_AMOUNT_SQL, key).fetchone()
        return None if row is None else stored_set_amount(row)

    async def _read_set_amount(
        self, application_name: str, limit_name: str
    ) -> StoredSetAmount | None:
        async with self._lock:
            if self._has_no_tables_unlocked():
                return None
            return self._read_set_amount_unlocked((application_name, limit_name))

    async def _write_set_amount(
        self,
        application_name: str,
        limit_name: str,
        amount: Decimal | None,
        *,
        expected_revision: int,
        set_by: str,
    ) -> tuple[bool, StoredSetAmount | None]:
        key = (application_name, limit_name)
        async with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                current = self._read_set_amount_unlocked(key)
                current_revision = 0 if current is None else current.revision
                if current_revision != expected_revision:
                    self._connection.rollback()
                    return False, current
                now = self._clock()
                new_revision = current_revision + 1
                amount_text = None if amount is None else str(amount)
                if current is None:
                    self._connection.execute(
                        INSERT_SET_AMOUNT_SQL,
                        (*key, amount_text, new_revision, set_by, now.isoformat()),
                    )
                else:
                    cursor = self._connection.execute(
                        UPDATE_SET_AMOUNT_SQL,
                        (
                            amount_text,
                            new_revision,
                            set_by,
                            now.isoformat(),
                            *key,
                            current_revision,
                        ),
                    )
                    if cursor.rowcount != 1:
                        raise RuntimeError("Budget set amount row changed during write.")
                self._connection.commit()
                return True, StoredSetAmount(
                    amount=amount,
                    revision=new_revision,
                    set_by=set_by,
                    set_at=now,
                )
            except BaseException:
                self._connection.rollback()
                raise

    def _at_stored_amount_unlocked(
        self, limit: _EffectiveBudgetLimit, now: datetime
    ) -> _EffectiveBudgetLimit:
        managed = limit.managed_amount
        if managed is None:
            return limit
        if managed.limit_name is not None:
            return _limit_at_set_amount(
                limit,
                self._read_set_amount_unlocked((managed.application_id, managed.limit_name)),
            )
        key = (managed.application_id, limit.budget_limit_id)
        return _limit_at_stored_amount(limit, self._stored_amounts_unlocked(key), now=now)

    def _record_exists_unlocked(self, reservation_id: str) -> bool:
        return (
            self._connection.execute(
                "SELECT 1 FROM cayu_budget_reservations WHERE reservation_id = ?", (reservation_id,)
            ).fetchone()
            is not None
        )

    async def claim_reservation_identity(
        self,
        *,
        reservation_id: str,
        publication_session_id: str,
        publication_id: str,
    ) -> None:
        reservation_id = require_clean_nonblank(reservation_id, "reservation_id")
        publication_session_id = require_clean_nonblank(
            publication_session_id,
            "publication_session_id",
        )
        publication_id = require_clean_nonblank(publication_id, "publication_id")
        async with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                inserted = self._connection.execute(
                    """
                    INSERT OR IGNORE INTO cayu_budget_reservation_identities (
                        reservation_id,
                        publication_session_id,
                        publication_id,
                        published
                    )
                    VALUES (?, ?, ?, 0)
                    """,
                    (reservation_id, publication_session_id, publication_id),
                )
                if inserted.rowcount != 1:
                    existing = self._connection.execute(
                        """
                        SELECT publication_session_id, publication_id
                        FROM cayu_budget_reservation_identities
                        WHERE reservation_id = ?
                        """,
                        (reservation_id,),
                    ).fetchone()
                    if existing is None:
                        raise RuntimeError(
                            "Budget reservation identity claim disappeared during conflict."
                        )
                    if (
                        existing["publication_session_id"],
                        existing["publication_id"],
                    ) != (publication_session_id, publication_id):
                        raise BudgetReservationIdentityConflict(
                            "Budget ledger reused a reservation identity."
                        )
                self._connection.commit()
            except BaseException:
                self._connection.rollback()
                raise

    async def reserve(
        self,
        *,
        reservation_id: str | None = None,
        limit: BudgetLimit,
        session_id: str,
        agent_name: str,
        provider_name: str,
        model: str,
        model_attempt_identity: ModelAttemptIdentity,
        environment_name: str | None = None,
        settlement_event_payload: dict[str, Any] | None = None,
        settlement_fallback: BudgetSettlementFallback | None = None,
        requested_amount: Decimal | None = None,
        billing_identity: BillingIdentity | None = None,
        effective_at: datetime | None = None,
    ) -> BudgetReservationResult:
        reservation_id = (
            new_budget_reservation_id()
            if reservation_id is None
            else require_clean_nonblank(reservation_id, "reservation_id")
        )
        limit = _ensure_effective_budget_limit(
            limit,
            identity_namespace="app_policy",
        )
        session_id = require_clean_nonblank(session_id, "session_id")
        agent_name = require_clean_nonblank(agent_name, "agent_name")
        provider_name = require_clean_nonblank(provider_name, "provider_name")
        model = require_clean_nonblank(model, "model")
        model_attempt_identity = copy_model_attempt_identity(model_attempt_identity)
        durable_billing_identity = copy_billing_identity(billing_identity)
        async with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                now = self._clock()
                durable_settlement_fallback = (
                    BudgetSettlementFallback(
                        settled_at=now,
                        expiration_reason=(
                            None
                            if self._reservation_ttl_seconds is None
                            else _expired_reservation_reason(self._reservation_ttl_seconds)
                        ),
                    )
                    if settlement_fallback is None
                    else copy_budget_settlement_fallback(settlement_fallback)
                )
                pricing_effective_at = (
                    now if effective_at is None else _utc_datetime(effective_at, "effective_at")
                )
                requested = (
                    _budget_reservation_amount(
                        limit=limit,
                        provider_name=provider_name,
                        model=model,
                        effective_at=pricing_effective_at,
                        billing_identity=durable_billing_identity,
                    )
                    if requested_amount is None
                    else _validate_amount(requested_amount, "requested_amount")
                )
                self._reap_expired_unlocked(now, limit=limit)
                current = self._used_amount_unlocked(limit, now=now)
                projected = current + requested
                limit = self._at_stored_amount_unlocked(limit, now)
                if projected > limit.max_estimated_cost:
                    # Reaping is an independent terminal transition with its
                    # own outbox evidence. Preserve it even when the new
                    # reservation is rejected.
                    self._connection.commit()
                    return _reservation_result(
                        limit=limit,
                        model_attempt_identity=model_attempt_identity,
                        accepted=False,
                        requested=requested,
                        actual=projected,
                        message=(
                            "Budget reservation failed: "
                            f"{projected} > {limit.max_estimated_cost} {limit.currency}."
                        ),
                    )

                record = BudgetReservationRecord(
                    reservation_id=reservation_id,
                    budget_limit_id=limit.budget_limit_id,
                    model_step_id=model_attempt_identity.model_step_id,
                    model_attempt_id=model_attempt_identity.model_attempt_id,
                    scope=limit.scope,
                    key=limit.key,
                    window=limit.window,
                    currency=limit.currency,
                    session_id=session_id,
                    agent_name=agent_name,
                    environment_name=environment_name,
                    provider_name=provider_name,
                    model=model,
                    billing_identity=durable_billing_identity,
                    settlement_event_payload=settlement_event_payload or {},
                    settlement_fallback=durable_settlement_fallback,
                    reserved_amount=requested,
                    created_at=now,
                    updated_at=now,
                )
                try:
                    self._insert_record_unlocked(record)
                except sqlite3.IntegrityError as exc:
                    if "cayu_budget_reservations.reservation_id" in str(exc):
                        raise BudgetReservationIdentityConflict(
                            "Budget ledger reused a reservation identity."
                        ) from exc
                    raise
                self._connection.commit()
                return _reservation_result(
                    limit=limit,
                    model_attempt_identity=model_attempt_identity,
                    accepted=True,
                    requested=requested,
                    actual=projected,
                    message=(
                        "Budget reserved: "
                        f"{requested} {limit.currency} for {provider_name}/{model}."
                    ),
                    record=record,
                )
            except Exception:
                self._connection.rollback()
                raise

    async def mark_dispatched(
        self,
        *,
        reservation_ids: tuple[str, ...],
        dispatch_id: str,
        dispatched_at: datetime | None = None,
    ) -> tuple[BudgetReservationRecord, ...]:
        reservation_ids = _validate_reservation_id_batch(reservation_ids)
        dispatch_id = require_clean_nonblank(dispatch_id, "dispatch_id")
        supplied_dispatched_at = (
            sqlite_records.parse_datetime(sqlite_records.format_datetime(dispatched_at))
            if dispatched_at is not None
            else None
        )
        async with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                now = self._clock()
                marked_at = now if supplied_dispatched_at is None else supplied_dispatched_at
                records = tuple(
                    self._load_record_unlocked(reservation_id) for reservation_id in reservation_ids
                )
                for record in records:
                    if record.dispatch_id is not None and record.dispatch_id != dispatch_id:
                        raise ValueError(
                            "Budget reservation has a conflicting dispatch: "
                            f"{record.reservation_id}"
                        )
                    if record.dispatch_id is None and record.status != "active":
                        raise ValueError(
                            f"Budget reservation is not active: {record.reservation_id}"
                        )
                    if record.dispatch_id is None and _reservation_is_expired(
                        record,
                        now=now,
                        ttl_seconds=self._reservation_ttl_seconds,
                    ):
                        raise ValueError(f"Budget reservation has expired: {record.reservation_id}")
                dispatched_records = tuple(
                    (
                        record
                        if record.dispatch_id is not None
                        else record.model_copy(
                            update={"dispatch_id": dispatch_id, "dispatched_at": marked_at},
                            deep=True,
                        )
                    )
                    for record in records
                )
                for record in dispatched_records:
                    self._update_record_unlocked(record)
                self._connection.commit()
                return dispatched_records
            except BaseException:
                self._connection.rollback()
                raise

    async def release_pre_provider_dispatch(
        self,
        *,
        reservation_ids: tuple[str, ...],
        dispatch_id: str,
        reason: str,
        occurred_at: datetime | None = None,
    ) -> tuple[BudgetReconciliation, ...]:
        reservation_ids = _validate_reservation_id_batch(reservation_ids)
        dispatch_id = require_clean_nonblank(dispatch_id, "dispatch_id")
        reason = require_clean_nonblank(reason, "reason")
        released_at = (
            _utc_datetime(occurred_at, "occurred_at") if occurred_at is not None else self._clock()
        )
        async with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                records = tuple(
                    self._load_record_unlocked(reservation_id) for reservation_id in reservation_ids
                )
                for record in records:
                    if record.dispatch_id not in {None, dispatch_id}:
                        raise ValueError(
                            "Budget reservation has a conflicting dispatch: "
                            f"{record.reservation_id}"
                        )
                    if record.status not in {"active", "released"}:
                        raise ValueError(
                            f"Budget reservation is not active: {record.reservation_id}"
                        )
                released_records = tuple(
                    _released_record(record, reason=reason, updated_at=released_at)
                    for record in records
                )
                reconciliations = tuple(
                    _reconciliation_from_record(record, settlement_kind="released")
                    for record in released_records
                )
                for original, released, reconciliation in zip(
                    records,
                    released_records,
                    reconciliations,
                    strict=True,
                ):
                    self._insert_or_validate_settlement_unlocked(
                        _budget_settlement_record(original, reconciliation)
                    )
                    self._update_record_unlocked(released)
                self._connection.commit()
                return reconciliations
            except BaseException:
                self._connection.rollback()
                raise

    async def heartbeat(self, *, reservation_id: str) -> bool:
        reservation_id = require_clean_nonblank(reservation_id, "reservation_id")
        async with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                record = self._load_record_unlocked(reservation_id)
                now = self._clock()
                if record.status != "active" or _reservation_is_expired(
                    record,
                    now=now,
                    ttl_seconds=self._reservation_ttl_seconds,
                ):
                    self._connection.commit()
                    return False
                renewed = record.model_copy(update={"updated_at": now}, deep=True)
                self._update_record_unlocked(renewed)
                self._connection.commit()
                return True
            except Exception:
                self._connection.rollback()
                raise

    async def reconcile(
        self,
        *,
        reservation_id: str,
        actual_amount: Decimal,
        settlement_kind: Literal["completed", "conservative"] = "completed",
        reason: str | None = None,
        occurred_at: datetime | None = None,
        billing_identity: BillingIdentity | None = None,
        pricing: BudgetReconciliationPricing | None = None,
    ) -> BudgetReconciliation:
        reservation_id = require_clean_nonblank(reservation_id, "reservation_id")
        actual_amount = _validate_amount(actual_amount, "actual_amount")
        reconciled_at = (
            sqlite_records.parse_datetime(sqlite_records.format_datetime(occurred_at))
            if occurred_at is not None
            else self._clock()
        )
        async with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                record = self._reconcilable_record_unlocked(reservation_id)
                reconciled = _reconciled_record(
                    record,
                    actual_amount=actual_amount,
                    reason=reason,
                    updated_at=reconciled_at,
                    billing_identity=billing_identity,
                )
                reconciliation = _reconciliation_from_record(
                    reconciled,
                    settlement_kind=settlement_kind,
                    pricing=pricing,
                )
                settlement = _budget_settlement_record(record, reconciliation)
                self._insert_or_validate_settlement_unlocked(settlement)
                self._update_record_unlocked(reconciled)
                self._connection.commit()
                return reconciliation
            except Exception:
                self._connection.rollback()
                raise

    async def release(
        self,
        *,
        reservation_id: str,
        reason: str,
        occurred_at: datetime | None = None,
    ) -> BudgetReconciliation:
        reservation_id = require_clean_nonblank(reservation_id, "reservation_id")
        reason = require_clean_nonblank(reason, "reason")
        released_at = (
            _utc_datetime(occurred_at, "occurred_at") if occurred_at is not None else self._clock()
        )
        async with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                record = self._releasable_record_unlocked(reservation_id)
                released = _released_record(
                    record,
                    reason=reason,
                    updated_at=released_at,
                )
                reconciliation = _reconciliation_from_record(
                    released,
                    settlement_kind="released",
                )
                settlement = _budget_settlement_record(record, reconciliation)
                self._insert_or_validate_settlement_unlocked(settlement)
                self._update_record_unlocked(released)
                self._connection.commit()
                return reconciliation
            except Exception:
                self._connection.rollback()
                raise

    async def _keep_pending_charge(
        self,
        *,
        reservation_id: str,
        request_id: str,
        provider_name: str,
        counted_amount: Decimal,
        estimated_amount: Decimal | None,
    ) -> None:
        async with self._lock:
            with sqlite_connection._transaction(self._connection):
                self._connection.execute(
                    KEEP_SQL,
                    (
                        request_id,
                        provider_name,
                        str(counted_amount),
                        None if estimated_amount is None else str(estimated_amount),
                        reservation_id,
                    ),
                )

    async def _charges_in_window(
        self, limit: _EffectiveBudgetLimit, select: str, order: str = ""
    ) -> list[sqlite3.Row]:
        async with self._lock:
            since, until = limit.window.bounds(now=self._clock())
            cutoff = sqlite_records.format_optional_datetime(since)
            upper_cutoff = sqlite_records.format_optional_datetime(until)
            return self._connection.execute(
                f"{select} {_WINDOW_SQL} {order}",
                (limit.budget_limit_id, cutoff, cutoff, upper_cutoff, upper_cutoff),
            ).fetchall()

    async def _pending_charges(self, limit: _EffectiveBudgetLimit) -> tuple[PendingCharge, ...]:
        rows = await self._charges_in_window(limit, PENDING_SQL, OLDEST_FIRST_SQL)
        return tuple(PendingCharge(row[0], row[1], row[2], Decimal(row[3])) for row in rows)

    async def _estimate_correction(self, limit: _EffectiveBudgetLimit) -> Decimal:
        rows = await self._charges_in_window(limit, ESTIMATED_SQL)
        return correction((Decimal(row[0]), Decimal(row[1])) for row in rows)

    async def _settle_pending_charge(
        self, *, reservation_id: str, request_id: str, amount: Decimal, outcome: ChargeOutcome
    ) -> RequestChargeSettlement:
        async with self._lock:
            read_at = sqlite_records.format_datetime(self._clock())
            return self._settle_charge_unlocked(
                SETTLE_SQL, (str(amount), outcome, read_at), reservation_id, request_id
            )

    async def _settle_by_hand(
        self,
        *,
        reservation_id: str,
        request_id: str,
        amount: Decimal | None,
        settled_by: str,
        reason: str,
    ) -> RequestChargeSettlement:
        async with self._lock:
            read_at = sqlite_records.format_datetime(self._clock())
            charged = None if amount is None else str(amount)
            return self._settle_charge_unlocked(
                SETTLE_BY_HAND_SQL,
                (charged, read_at, settled_by, reason),
                reservation_id,
                request_id,
            )

    def _settle_charge_unlocked(
        self, sql: str, values: tuple[object, ...], reservation_id: str, request_id: str
    ) -> RequestChargeSettlement:
        """Write unless an amount stands already, and return the one that does."""

        named = (reservation_id, request_id)
        with sqlite_connection._transaction(self._connection):
            changed = self._connection.execute(sql, (*values, *named)).rowcount == 1
            row = self._connection.execute(STANDING_SQL, named).fetchone()
        if row is None:
            raise KeyError(request_id)
        return RequestChargeSettlement(
            changed=changed,
            amount=Decimal(row[0]),
            outcome=row[1],
            settled_by=row[2],
            reason=row[3],
        )

    async def _read_late_charges(self, query: LateChargeQuery) -> LateChargeRows:
        where, parameters = _key_filter(query.scope, query.key)
        if query.provider_name is not None:
            where += " AND late_provider_name = ?"
            parameters.append(query.provider_name)
        if query.request_id is not None:
            where += " AND late_request_id = ?"
            parameters.append(query.request_id)
        if not query.include_settled:
            where += LATE_CHARGE_OPEN_SQL
        if query.after is not None:
            where += " AND (created_at, reservation_id, late_request_id) > (?, ?, ?)"
            parameters.append(sqlite_records.format_datetime(query.after.created_at))
            parameters += [query.after.reservation_id, query.after.request_id]

        def read(connection: sqlite3.Connection) -> LateChargeRows:
            if self._has_no_tables_unlocked():
                return LateChargeRows((), self._clock())
            with sqlite_connection._transaction(connection, begin_immediate=False):
                now = self._pin_snapshot_unlocked()
                rows = connection.execute(
                    f"SELECT {_RECORD_COLUMNS}, {LATE_CHARGE_COLUMNS} {LATE_CHARGES_SQL} "
                    f"AND {where} ORDER BY created_at, reservation_id, late_request_id LIMIT ?",
                    (*parameters, query.limit + 1),
                ).fetchall()
            return LateChargeRows(
                [
                    LateChargeRow(
                        self._record_from_row(row),
                        row["late_request_id"],
                        row["late_provider_name"],
                        Decimal(row["late_held"]),
                        None if row["late_charged"] is None else Decimal(row["late_charged"]),
                        row["late_outcome"],
                        row["late_settled_by"],
                        row["late_reason"],
                    )
                    for row in rows
                ],
                now,
            )

        return await sqlite_connection._run_off_thread_with_connection_ownership(
            self._lock, self._connection, read, interrupt_on_cancellation=True
        )

    async def load_settlement(self, settlement_id: str) -> BudgetSettlementRecord | None:
        settlement_id = require_clean_nonblank(settlement_id, "settlement_id")
        async with self._lock:
            if self._has_no_tables_unlocked():
                return None
            row = self._connection.execute(
                """
                SELECT settlement_json, event_published
                FROM cayu_budget_settlements
                WHERE settlement_id = ?
                """,
                (settlement_id,),
            ).fetchone()
            return None if row is None else self._settlement_from_row(row)

    async def load_reservation(
        self,
        reservation_id: str,
    ) -> BudgetReservationRecord | None:
        reservation_id = require_clean_nonblank(reservation_id, "reservation_id")
        async with self._lock:
            if self._has_no_tables_unlocked():
                return None
            try:
                record = self._load_record_unlocked(reservation_id)
            except KeyError:
                return None
            return record.model_copy(deep=True)

    async def _scan_reservation_records(
        self, *, session_id: str, after: str | None = None, limit: int = 128
    ) -> tuple[BudgetReservationRecord, ...]:
        from cayu.budgets._reservation_scan import reservation_scan_bounds

        session_id = require_clean_nonblank(session_id, "session_id")
        after, limit = reservation_scan_bounds(after, limit)
        async with self._lock:
            with self._connection:
                self._connection.execute("BEGIN")
                rows = self._connection.execute(
                    "SELECT reservation_id FROM cayu_budget_reservations "
                    "WHERE session_id = ? AND reservation_id > ? ORDER BY reservation_id LIMIT ?",
                    (session_id, after or "", limit),
                ).fetchall()
                return tuple(self._load_record_unlocked(row[0]) for row in rows)

    async def _count_key_reservations(
        self, scope: BudgetScope, key: str | None
    ) -> dict[tuple[str, str, str], _CountedReservations]:
        where, parameters = _key_filter(scope, key)

        def count(
            connection: sqlite3.Connection,
        ) -> dict[tuple[str, str, str], _CountedReservations]:
            if self._has_no_tables_unlocked():
                return {}
            with sqlite_connection._transaction(connection, begin_immediate=False):
                now = self._pin_snapshot_unlocked()
                limits = connection.execute(
                    "SELECT DISTINCT budget_limit_id, budget_window, currency, "
                    "budget_limit_id IS NULL AND status IN ('active', 'reconciled') "
                    f"FROM cayu_budget_reservations WHERE {where}",
                    parameters,
                ).fetchall()
                _require_limit_identities(any(row[3] for row in limits))
                return {
                    (limit_id, window, currency): self._counted_reservations_unlocked(
                        limit_id,
                        copy_budget_window(window),
                        now=now,
                        expired_before=_expired_before(now, self._reservation_ttl_seconds),
                        recorded_as=(window, currency),
                    )
                    for limit_id, window, currency, _ in limits
                    if limit_id is not None
                }

        return await sqlite_connection._run_off_thread_with_connection_ownership(
            self._lock, self._connection, count, interrupt_on_cancellation=True
        )

    async def _read_key_reservations(self, query: ReservationListQuery) -> ReservationRows:
        where, parameters = _key_filter(query.scope, query.key)
        if query.agent_name is not None:
            where += " AND agent_name = ?"
            parameters.append(query.agent_name)
        if query.status is not None:
            where += " AND status = ?"
            parameters.append(query.status)
        if query.after is not None:
            where += " AND (created_at, reservation_id) > (?, ?)"
            parameters.append(sqlite_records.format_datetime(query.after.created_at))
            parameters.append(query.after.reservation_id)

        def read(connection: sqlite3.Connection) -> ReservationRows:
            if self._has_no_tables_unlocked():
                return ReservationRows((), accounting_now=self._clock(), lease_now=self._clock())
            with sqlite_connection._transaction(connection, begin_immediate=False):
                now = self._pin_snapshot_unlocked()
                rows = connection.execute(
                    f"""
                    SELECT {_RECORD_COLUMNS},
                           (SELECT json_extract(settlement_json, '$.settlement_kind')
                            FROM cayu_budget_settlements
                            WHERE cayu_budget_settlements.reservation_id
                                  = cayu_budget_reservations.reservation_id) AS settlement_kind
                    FROM cayu_budget_reservations
                    WHERE reservation_id IN (
                        SELECT reservation_id FROM cayu_budget_reservations
                        WHERE {where} ORDER BY created_at, reservation_id LIMIT ?
                    )
                    ORDER BY created_at, reservation_id
                    """,
                    (*parameters, query.limit + 1),
                ).fetchall()
                charges: dict[str, list[tuple[Decimal, Decimal]]] = {}
                for reservation_id, held, charged in connection.execute(
                    f"""
                    SELECT reservation_id, counted_amount, charged_amount
                    FROM cayu_budget_request_charges
                    WHERE charged_amount IS NOT NULL
                      AND reservation_id IN ({", ".join("?" * len(rows))})
                    """,
                    [row["reservation_id"] for row in rows],
                ):
                    amounts = (Decimal(held), Decimal(charged))
                    charges.setdefault(reservation_id, []).append(amounts)
            return ReservationRows(
                [
                    (
                        self._record_from_row(row),
                        row["settlement_kind"],
                        correction(charges.get(row["reservation_id"], ())),
                    )
                    for row in rows
                ],
                accounting_now=now,
                lease_now=now,
            )

        return await sqlite_connection._run_off_thread_with_connection_ownership(
            self._lock, self._connection, read, interrupt_on_cancellation=True
        )

    async def list_pending_settlements(
        self,
        *,
        session_id: str | None = None,
        after: BudgetSettlementCursor | None = None,
        limit: int = 100,
    ) -> list[BudgetSettlementRecord]:
        if session_id is not None:
            session_id = require_clean_nonblank(session_id, "session_id")
        after = _copy_budget_settlement_cursor(after)
        limit = _validate_settlement_page_limit(limit)
        async with self._lock:
            if self._has_no_tables_unlocked():
                return []
            filters = ["event_published = 0"]
            parameters: list[object] = []
            if session_id is not None:
                filters.append("session_id = ?")
                parameters.append(session_id)
            if after is not None:
                formatted_settled_at = sqlite_records.format_datetime(after.settled_at)
                filters.append("(settled_at > ? OR (settled_at = ? AND settlement_id > ?))")
                parameters.extend(
                    [
                        formatted_settled_at,
                        formatted_settled_at,
                        after.settlement_id,
                    ]
                )
            parameters.append(limit)
            rows = self._connection.execute(
                """
                SELECT settlement_json, event_published
                FROM cayu_budget_settlements
                WHERE """
                + " AND ".join(filters)
                + """
                ORDER BY settled_at, settlement_id
                LIMIT ?
                """,
                parameters,
            ).fetchall()
            return [self._settlement_from_row(row) for row in rows]

    async def mark_settlement_event_published(
        self,
        *,
        settlement_id: str,
        event_id: str,
    ) -> BudgetSettlementRecord:
        settlement_id = require_clean_nonblank(settlement_id, "settlement_id")
        event_id = require_clean_nonblank(event_id, "event_id")
        async with self._lock:
            try:
                self._connection.execute("BEGIN IMMEDIATE")
                row = self._connection.execute(
                    """
                    SELECT settlement_json, event_published
                    FROM cayu_budget_settlements
                    WHERE settlement_id = ?
                    """,
                    (settlement_id,),
                ).fetchone()
                if row is None:
                    raise KeyError(f"Budget settlement not found: {settlement_id}")
                settlement = self._settlement_from_row(row)
                if settlement.event.id != event_id:
                    raise ValueError(
                        "Budget settlement event acknowledgement has conflicting identity."
                    )
                if not settlement.event_published:
                    self._connection.execute(
                        """
                        UPDATE cayu_budget_settlements
                        SET event_published = 1
                        WHERE settlement_id = ?
                        """,
                        (settlement_id,),
                    )
                    settlement = settlement.model_copy(
                        update={"event_published": True},
                        deep=True,
                    )
                self._connection.commit()
                return settlement
            except Exception:
                self._connection.rollback()
                raise

    async def close(self) -> None:
        async with self._lock:
            self._connection.close()

    def _used_amount_unlocked(
        self,
        limit: _EffectiveBudgetLimit,
        *,
        now: datetime,
    ) -> Decimal:
        since, until = limit.window.bounds(now=now)
        cutoff = None if since is None else sqlite_records.format_datetime(since)
        upper_cutoff = None if until is None else sqlite_records.format_datetime(until)
        legacy = self._connection.execute(
            """
            SELECT 1
            FROM cayu_budget_reservations
            WHERE budget_limit_id IS NULL
              AND scope = ?
              AND budget_key IS ?
              AND budget_window = ?
              AND currency = ?
              AND status IN ('active', 'reconciled')
              AND (
                    status = 'active'
                    OR (
                        status = 'reconciled'
                        AND (? IS NULL OR updated_at >= ?)
                        AND (? IS NULL OR updated_at < ?)
                    )
              )
            LIMIT 1
            """,
            (
                limit.scope,
                limit.key,
                limit.window.storage_key,
                limit.currency.upper(),
                cutoff,
                cutoff,
                upper_cutoff,
                upper_cutoff,
            ),
        ).fetchone()
        if legacy is not None:
            raise RuntimeError(
                "Budget ledger contains pre-identity reservations for this limit; "
                "exact capacity cannot be verified."
            )
        return self._counted_reservations_unlocked(
            limit.budget_limit_id, limit.window, now=now
        ).used

    def _counted_reservations_unlocked(
        self,
        budget_limit_id: str,
        window: BudgetWindow,
        *,
        now: datetime,
        expired_before: datetime | None = None,
        recorded_as: tuple[str, str] | None = None,
    ) -> _CountedReservations:
        """Apply ``_reservation_share`` to one limit's rows without holding them all.

        ``recorded_as`` keeps to the rows recorded with that window and currency.
        """

        since, until = window.bounds(now=now)
        cutoff = sqlite_records.format_optional_datetime(since)
        upper_cutoff = sqlite_records.format_optional_datetime(until)
        lease_cutoff = sqlite_records.format_optional_datetime(expired_before)
        recorded_window, recorded_currency = recorded_as or (None, None)
        rows = self._connection.execute(
            """
            SELECT reserved_amount, actual_amount, status,
                   dispatch_id IS NULL AND updated_at <= ? AS expired
            FROM cayu_budget_reservations
            WHERE budget_limit_id = ?
              AND status IN ('active', 'reconciled')
              AND (
                    status = 'active'
                    OR (
                        status = 'reconciled'
                        AND (? IS NULL OR updated_at >= ?)
                        AND (? IS NULL OR updated_at < ?)
                    )
              )
              AND (? IS NULL OR (budget_window = ? AND currency = ?))
            """,
            (
                lease_cutoff,
                budget_limit_id,
                cutoff,
                cutoff,
                upper_cutoff,
                upper_cutoff,
                recorded_window,
                recorded_window,
                recorded_currency,
            ),
        )
        settled = reserved = expired = Decimal("0")
        with localcontext(prec=MAX_PREC):
            for row in rows:
                if row["status"] == "reconciled":
                    settled += Decimal(row["actual_amount"] or "0")
                elif row["expired"]:
                    expired += Decimal(row["reserved_amount"])
                else:
                    reserved += Decimal(row["reserved_amount"])
            charges = self._connection.execute(
                f"""
                SELECT charge.counted_amount, charge.charged_amount {CHARGES_SQL}
                  AND charge.charged_amount IS NOT NULL
                  {_WINDOW_SQL}
                  AND (? IS NULL OR (reservation.budget_window = ? AND reservation.currency = ?))
                """,
                (
                    budget_limit_id,
                    cutoff,
                    cutoff,
                    upper_cutoff,
                    upper_cutoff,
                    recorded_window,
                    recorded_window,
                    recorded_currency,
                ),
            )
            settled = _exact_sum(
                (settled, correction((Decimal(row[0]), Decimal(row[1])) for row in charges))
            )
        return _CountedReservations(settled=settled, reserved=reserved, expired=expired)

    def _reap_expired_unlocked(
        self,
        now: datetime,
        *,
        limit: _EffectiveBudgetLimit,
    ) -> None:
        if self._reservation_ttl_seconds is None:
            return
        cutoff = utc_duration_cutoff(now, self._reservation_ttl_seconds)
        if cutoff is None:
            return
        rows = self._connection.execute(
            """
            SELECT reservation_id
            FROM cayu_budget_reservations
            WHERE status = 'active'
              AND dispatch_id IS NULL
              AND updated_at <= ?
              AND budget_limit_id = ?
            ORDER BY reservation_id
            """,
            (
                sqlite_records.format_datetime(cutoff),
                limit.budget_limit_id,
            ),
        ).fetchall()
        for row in rows:
            record = self._load_record_unlocked(row["reservation_id"])
            released = _released_record(
                record,
                reason=(
                    record.settlement_fallback.expiration_reason
                    or _expired_reservation_reason(self._reservation_ttl_seconds)
                ),
                updated_at=now,
            )
            reconciliation = _reconciliation_from_record(
                released,
                settlement_kind="released",
            )
            self._insert_or_validate_settlement_unlocked(
                _budget_settlement_record(record, reconciliation)
            )
            self._update_record_unlocked(released)

    def _insert_record_unlocked(self, record: BudgetReservationRecord) -> None:
        now = sqlite_records.format_datetime(record.created_at)
        updated_at = sqlite_records.format_datetime(record.updated_at)
        self._connection.execute(
            """
            INSERT INTO cayu_budget_reservations (
                reservation_id,
                budget_limit_id,
                model_step_id,
                model_attempt_id,
                scope,
                budget_key,
                budget_window,
                currency,
                session_id,
                agent_name,
                environment_name,
                provider_name,
                model,
                billing_identity_json,
                settlement_event_payload_json,
                settlement_fallback_json,
                dispatch_id,
                dispatched_at,
                reserved_amount,
                actual_amount,
                status,
                reason,
                created_at,
                updated_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.reservation_id,
                record.budget_limit_id,
                record.model_step_id,
                record.model_attempt_id,
                record.scope,
                record.key,
                record.window.storage_key,
                record.currency,
                record.session_id,
                record.agent_name,
                record.environment_name,
                record.provider_name,
                record.model,
                (
                    None
                    if record.billing_identity is None
                    else record.billing_identity.model_dump_json()
                ),
                sqlite_records.json_dumps(record.settlement_event_payload),
                record.settlement_fallback.model_dump_json(),
                record.dispatch_id,
                (
                    None
                    if record.dispatched_at is None
                    else sqlite_records.format_datetime(record.dispatched_at)
                ),
                str(record.reserved_amount),
                None if record.actual_amount is None else str(record.actual_amount),
                record.status,
                record.reason,
                now,
                updated_at,
            ),
        )

    def _update_record_unlocked(self, record: BudgetReservationRecord) -> None:
        updated_at = sqlite_records.format_datetime(record.updated_at)
        cursor = self._connection.execute(
            """
            UPDATE cayu_budget_reservations
            SET actual_amount = ?,
                billing_identity_json = ?,
                dispatch_id = ?,
                dispatched_at = ?,
                status = ?,
                reason = ?,
                updated_at = ?
            WHERE reservation_id = ?
            """,
            (
                None if record.actual_amount is None else str(record.actual_amount),
                (
                    None
                    if record.billing_identity is None
                    else record.billing_identity.model_dump_json()
                ),
                record.dispatch_id,
                (
                    None
                    if record.dispatched_at is None
                    else sqlite_records.format_datetime(record.dispatched_at)
                ),
                record.status,
                record.reason,
                updated_at,
                record.reservation_id,
            ),
        )
        if cursor.rowcount != 1:
            raise KeyError(f"Budget reservation not found: {record.reservation_id}")

    def _load_record_unlocked(self, reservation_id: str) -> BudgetReservationRecord:
        row = self._connection.execute(
            f"""
            SELECT {_RECORD_COLUMNS}
            FROM cayu_budget_reservations
            WHERE reservation_id = ?
            """,
            (reservation_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"Budget reservation not found: {reservation_id}")
        return self._record_from_row(row)

    @staticmethod
    def _record_from_row(row: sqlite3.Row) -> BudgetReservationRecord:
        if row["budget_limit_id"] is None:
            raise RuntimeError(
                "Budget reservation predates durable budget-limit identity and "
                "cannot be reconciled safely."
            )
        if row["model_step_id"] is None or row["model_attempt_id"] is None:
            raise RuntimeError(
                "Budget reservation predates durable model-attempt identity and "
                "cannot be reconciled safely."
            )
        return BudgetReservationRecord(
            reservation_id=row["reservation_id"],
            budget_limit_id=row["budget_limit_id"],
            model_step_id=row["model_step_id"],
            model_attempt_id=row["model_attempt_id"],
            scope=row["scope"],
            key=row["budget_key"],
            window=row["budget_window"],
            currency=row["currency"],
            session_id=row["session_id"],
            agent_name=row["agent_name"],
            environment_name=row["environment_name"],
            provider_name=row["provider_name"],
            model=row["model"],
            billing_identity=(
                None
                if row["billing_identity_json"] is None
                else BillingIdentity.model_validate(json.loads(row["billing_identity_json"]))
            ),
            settlement_event_payload=json.loads(row["settlement_event_payload_json"]),
            settlement_fallback=BudgetSettlementFallback.model_validate_json(
                row["settlement_fallback_json"]
            ),
            dispatch_id=row["dispatch_id"],
            dispatched_at=(
                None
                if row["dispatched_at"] is None
                else sqlite_records.parse_datetime(row["dispatched_at"])
            ),
            reserved_amount=Decimal(row["reserved_amount"]),
            actual_amount=(None if row["actual_amount"] is None else Decimal(row["actual_amount"])),
            status=row["status"],
            reason=row["reason"],
            created_at=sqlite_records.parse_datetime(row["created_at"]),
            updated_at=sqlite_records.parse_datetime(row["updated_at"]),
        )

    def _insert_or_validate_settlement_unlocked(
        self,
        settlement: BudgetSettlementRecord,
    ) -> None:
        stored = settlement.model_copy(update={"event_published": False}, deep=True)
        payload = stored.model_dump_json()
        inserted = self._connection.execute(
            """
            INSERT OR IGNORE INTO cayu_budget_settlements (
                settlement_id,
                reservation_id,
                session_id,
                settled_at,
                settlement_json,
                event_published
            )
            VALUES (?, ?, ?, ?, ?, 0)
            """,
            (
                stored.settlement_id,
                stored.reservation_id,
                stored.session_id,
                sqlite_records.format_datetime(stored.reconciliation.settled_at),
                payload,
            ),
        )
        if inserted.rowcount == 1:
            return
        row = self._connection.execute(
            """
            SELECT settlement_json, event_published
            FROM cayu_budget_settlements
            WHERE settlement_id = ?
            """,
            (stored.settlement_id,),
        ).fetchone()
        if row is None:
            raise RuntimeError("Budget settlement disappeared during conflict.")
        existing = self._settlement_from_row(row).model_copy(
            update={"event_published": False},
            deep=True,
        )
        if existing != stored:
            raise ValueError(
                f"Budget reservation has a conflicting settlement: {stored.reservation_id}"
            )

    @staticmethod
    def _settlement_from_row(row: sqlite3.Row) -> BudgetSettlementRecord:
        value = BudgetSettlementRecord.model_validate_json(row["settlement_json"])
        return value.model_copy(
            update={"event_published": bool(row["event_published"])},
            deep=True,
        )

    def _active_record_unlocked(self, reservation_id: str) -> BudgetReservationRecord:
        record = self._load_record_unlocked(reservation_id)
        if record.status != "active":
            raise ValueError(f"Budget reservation is not active: {reservation_id}")
        return record

    def _releasable_record_unlocked(self, reservation_id: str) -> BudgetReservationRecord:
        record = self._load_record_unlocked(reservation_id)
        if record.status == "active" and record.dispatch_id is not None:
            raise ValueError(f"Dispatched budget reservation cannot be released: {reservation_id}")
        if record.status in {"active", "released"}:
            return record
        raise ValueError(f"Budget reservation is not active: {reservation_id}")

    def _reconcilable_record_unlocked(self, reservation_id: str) -> BudgetReservationRecord:
        record = self._load_record_unlocked(reservation_id)
        if record.status in {"active", "reconciled"}:
            return record
        raise ValueError(f"Budget reservation is not active: {reservation_id}")

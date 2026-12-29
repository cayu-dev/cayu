"""PostgreSQL budget reservations, billing identities and settlement receipts."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import replace
from datetime import datetime
from decimal import Decimal
from hashlib import sha256
from typing import Any, Literal, LiteralString, cast

from cayu.storage._phase_timing import PostgresTimingScope

try:
    from psycopg.errors import UniqueViolation
    from psycopg_pool import (
        AsyncConnectionPool,  # noqa: TC002 - Preserve runtime constructor annotations.
    )
except ModuleNotFoundError as exc:
    raise RuntimeError(
        'Cayu\'s Postgres stores require the optional psycopg packages. Install them with `pip install "cayu[postgres]"`.'
    ) from exc
from cayu._clock import utc_clock, utc_duration_cutoff
from cayu._validation import require_durable_clean_nonblank as require_clean_nonblank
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
from cayu.execution_units import ModelAttemptIdentity, copy_model_attempt_identity
from cayu.storage import _postgres_base as postgres_base
from cayu.storage import _postgres_support as pg_support
from cayu.storage import migrations as schema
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
from cayu.storage._request_charge_schema import (
    CHARGES_SQL,
    CORRECTION_SQL,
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

_READ_AMOUNTS_SQL = READ_SQL.replace("?", "%s")
_DELETE_AMOUNTS_SQL = DELETE_SQL.replace("?", "%s")
_INSERT_AMOUNT_SQL = INSERT_SQL.replace("?", "%s")
_READ_SET_AMOUNT_SQL = READ_SET_AMOUNT_SQL.replace("?", "%s")
_INSERT_SET_AMOUNT_SQL = INSERT_SET_AMOUNT_SQL.replace("?", "%s")
_UPDATE_SET_AMOUNT_SQL = UPDATE_SET_AMOUNT_SQL.replace("?", "%s")

_RECORD_COLUMNS = """
    reservation_id, budget_limit_id, model_step_id, model_attempt_id,
    scope, budget_key, budget_window, currency, session_id,
    agent_name, environment_name, provider_name, model,
    billing_identity, settlement_event_payload, settlement_fallback,
    dispatch_id, dispatched_at, reserved_amount, actual_amount,
    status, reason, created_at, updated_at
"""


def _key_filter(scope: BudgetScope, key: str | None) -> tuple[str, list[object]]:
    # IS NOT DISTINCT FROM would cover both, but it can't use the scope index.
    if key is None:
        return "scope = %s AND budget_key IS NULL", [scope]
    return "scope = %s AND budget_key = %s", [scope, key]


def _budget_advisory_lock_key(limit: _EffectiveBudgetLimit) -> int:
    """Stable 63-bit advisory-lock key for one effective budget limit."""

    material = f"cayu_budget_reservations|{limit.budget_limit_id}"
    digest = sha256(material.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFF_FFFF_FFFF_FFFF


def _set_amount_advisory_lock_key(application_name: str, limit_name: str) -> int:
    """Stable 63-bit advisory-lock key for one self-hosted budget amount row."""

    material = f"cayu_budget_set_amounts|{len(application_name)}:{application_name}|{limit_name}"
    digest = sha256(material.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") & 0x7FFF_FFFF_FFFF_FFFF


def _set_amount_lock_targets(
    limits: Iterable[_EffectiveBudgetLimit],
) -> tuple[tuple[str, str], ...]:
    """Distinct ``(application_name, limit_name)`` targets in deterministic sorted order."""

    return tuple(
        sorted(
            {
                (managed.application_id, managed.limit_name)
                for limit in limits
                if (managed := limit.managed_amount) is not None and managed.limit_name is not None
            }
        )
    )


_CHARGES_SQL = CHARGES_SQL.replace("?", "%s")
_ESTIMATED_SQL = ESTIMATED_SQL.replace("?", "%s")
_PENDING_CHARGES_SQL = PENDING_SQL.replace("?", "%s")
_KEEP_CHARGE_SQL = KEEP_SQL.replace("?", "%s")
_SETTLE_CHARGE_SQL = SETTLE_SQL.replace("?", "%s")
_SETTLE_BY_HAND_SQL = cast("LiteralString", SETTLE_BY_HAND_SQL.replace("?", "%s"))
_STANDING_SQL = STANDING_SQL.replace("?", "%s")


def _window_sql(since: datetime | None, until: datetime | None) -> tuple[str, list[object]]:
    """The bounds of a limit's window on when a call was settled."""

    sql, params = "", []
    if since is not None:
        sql += " AND reservation.updated_at >= %s"
        params.append(pg_support.to_utc(since))
    if until is not None:
        sql += " AND reservation.updated_at < %s"
        params.append(pg_support.to_utc(until))
    return sql, params


class PostgresBudgetLedger(postgres_base._PostgresStoreBase, BudgetLedger):
    """Postgres-backed atomic budget reservation ledger for multi-worker apps.

    ``reserve`` serializes per budget (scope/key/window/currency) under a
    transaction-scoped advisory lock, so concurrent workers on separate
    connections cannot jointly overshoot ``max_estimated_cost``; ``reconcile``
    and ``release`` row-lock the reservation with ``SELECT ... FOR UPDATE``.
    The ``cayu_budget_reservations`` table is owned by the shared migration
    machinery (revision 8).
    """

    _min_required_revision = SET_BUDGET_AMOUNT_REVISION
    _producer_budget_readback_version = 1
    _keeps_pending_charges = True
    _reads_managed_amounts = True
    _records_opening_spend = True

    def __init__(
        self,
        conninfo: str | None = None,
        *,
        pool: AsyncConnectionPool | None = None,
        min_size: int = 1,
        max_size: int = 8,
        schema_mode: schema.SchemaMode = schema.SchemaMode.VALIDATE,
        clock: Callable[[], datetime] | None = None,
        reservation_ttl_seconds: int | None = DEFAULT_RESERVATION_TTL_SECONDS,
    ) -> None:
        super().__init__(
            conninfo,
            pool=pool,
            min_size=min_size,
            max_size=max_size,
            schema_mode=schema_mode,
        )
        self._clock = utc_clock(clock)
        self._clock_is_injected = clock is not None
        self._reservation_ttl_seconds = _validate_reservation_ttl(reservation_ttl_seconds)

    @property
    def reservation_ttl_seconds(self) -> int | None:
        return self._reservation_ttl_seconds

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
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            await cur.execute(
                "SELECT authority_digest, allowance FROM cayu_budget_bindings WHERE binding_id = %s",
                (binding_id,),
            )
            require_binding_readback(await cur.fetchone(), (digest, allowance))

    async def register_budget_binding(
        self,
        *,
        binding_id: str,
        authority_digest: str,
        allowance: int,
    ) -> None:
        binding_id = require_clean_nonblank(binding_id, "binding_id")
        authority_digest = require_clean_nonblank(authority_digest, "authority_digest")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn:
            try:
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO cayu_budget_bindings
                            (binding_id, authority_digest, allowance, registered_at)
                        VALUES (%s, %s, %s, clock_timestamp())
                        ON CONFLICT (binding_id) DO NOTHING
                        """,
                        (binding_id, authority_digest, allowance),
                    )
                    await cur.execute(
                        "SELECT authority_digest, allowance "
                        "FROM cayu_budget_bindings WHERE binding_id = %s",
                        (binding_id,),
                    )
                    row = await cur.fetchone()
                    if row is None:
                        raise RuntimeError(
                            "Budget binding registration disappeared during conflict."
                        )
                    if (row[0], row[1]) != (authority_digest, allowance):
                        raise BudgetBindingRegistrationConflict(
                            "Budget binding id is already registered with different authority."
                        )
                await conn.commit()
            except BaseException:
                await conn.rollback()
                raise

    @staticmethod
    async def _budget_database_now(cur: Any) -> datetime:
        await cur.execute("SELECT clock_timestamp()")
        row = await cur.fetchone()
        if row is None:
            raise RuntimeError("PostgreSQL did not return authoritative budget time.")
        return pg_support.to_utc(row[0])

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
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn:
            try:
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        INSERT INTO cayu_budget_reservation_identities (
                            reservation_id,
                            publication_session_id,
                            publication_id,
                            published
                        )
                        VALUES (%s, %s, %s, FALSE)
                        ON CONFLICT (reservation_id) DO NOTHING
                        RETURNING reservation_id
                        """,
                        (reservation_id, publication_session_id, publication_id),
                    )
                    inserted = await cur.fetchone()
                    if inserted is None:
                        await cur.execute(
                            """
                            SELECT publication_session_id, publication_id
                            FROM cayu_budget_reservation_identities
                            WHERE reservation_id = %s
                            """,
                            (reservation_id,),
                        )
                        existing = await cur.fetchone()
                        if existing is None:
                            raise RuntimeError(
                                "Budget reservation identity claim disappeared during conflict."
                            )
                        if (existing[0], existing[1]) != (
                            publication_session_id,
                            publication_id,
                        ):
                            raise BudgetReservationIdentityConflict(
                                "Budget ledger reused a reservation identity."
                            )
                await conn.commit()
            except BaseException:
                await conn.rollback()
                raise

    async def reserve_batch(
        self,
        *,
        members,
        binding_id=None,
        binding_authority_digest=None,
        binding_allowance=None,
        binding_consumption_id=None,
    ) -> BudgetBatchResult:
        """Reserve all ceilings in one PostgreSQL transaction."""
        members = prepare_batch(members)
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn:
            try:
                async with conn.cursor() as cur:
                    # Global lock order: set-amount locks first (sorted), then budget-limit
                    # locks (sorted by budget_limit_id). Amount writers acquire only a single
                    # set-amount lock, so deadlocks between writers and reservations are impossible.
                    for app_name, limit_name in _set_amount_lock_targets(
                        member.limit for member in members
                    ):
                        await cur.execute(
                            "SELECT pg_advisory_xact_lock(%s)",
                            (_set_amount_advisory_lock_key(app_name, limit_name),),
                        )
                    for member in sorted(members, key=lambda item: item.limit.budget_limit_id):
                        await cur.execute(
                            "SELECT pg_advisory_xact_lock(%s)",
                            (_budget_advisory_lock_key(member.limit),),
                        )
                    existing = []
                    for member in members:
                        try:
                            existing.append(
                                await self._load_record(cur, member.record.reservation_id)
                            )
                        except KeyError:
                            existing.append(None)
                    replay = replay_batch(members, tuple(existing))
                    if replay is not None:
                        await conn.commit()
                        return replay
                    now = await self._budget_database_now(cur)
                    projected_usage = []
                    limits = [await self._at_stored_amount(cur, m.limit, now) for m in members]
                    members = tuple(
                        replace(member, limit=limit)
                        for member, limit in zip(members, limits, strict=True)
                    )
                    for member in members:
                        await self._reap_expired(cur, now, limit=member.limit)
                        used = await self._used_amount(cur, member.limit, now=now)
                        failure = batch_failure(member, used)
                        if failure is not None:
                            await conn.commit()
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
                        await cur.execute(
                            "SELECT authority_digest, allowance "
                            "FROM cayu_budget_bindings WHERE binding_id = %s FOR UPDATE",
                            (binding_id,),
                        )
                        binding = await cur.fetchone()
                        if binding is None:
                            raise BudgetBindingRegistrationConflict(
                                "Budget binding is not registered exactly."
                            )
                        if (binding[0], binding[1]) != (
                            binding_authority_digest,
                            binding_allowance,
                        ):
                            raise BudgetBindingRegistrationConflict(
                                "Budget binding is not registered exactly."
                            )
                        await cur.execute(
                            """
                            INSERT INTO cayu_budget_binding_consumptions
                                (binding_id, consumption_id, consumed_at)
                            VALUES (%s, %s, clock_timestamp())
                            ON CONFLICT DO NOTHING
                            """,
                            (binding_id, binding_consumption_id),
                        )
                        await cur.execute(
                            "SELECT COUNT(*) FROM cayu_budget_binding_consumptions "
                            "WHERE binding_id = %s",
                            (binding_id,),
                        )
                        count_row = await cur.fetchone()
                        assert count_row is not None
                        assert type(binding_allowance) is int
                        if count_row[0] > binding_allowance:
                            raise BudgetBindingAllowanceExhausted(
                                "Budget binding allowance is exhausted."
                            )
                    result = stamp_batch(members, now, tuple(projected_usage))
                    for record in result.records:
                        await self._insert_record(cur, record)
                await conn.commit()
                return result
            except BaseException:
                await conn.rollback()
                raise

    async def _learn_managed_amounts(self, limits: tuple[_EffectiveBudgetLimit, ...]) -> None:
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn:
            try:
                async with conn.cursor() as cur:
                    # The locks of ``reserve_batch``, in its order, so the two can't deadlock.
                    ordered = sorted(limits, key=lambda limit: limit.budget_limit_id)
                    for limit in ordered:
                        await cur.execute(
                            "SELECT pg_advisory_xact_lock(%s)", (_budget_advisory_lock_key(limit),)
                        )
                    now = await self._budget_database_now(cur)
                    for limit in ordered:
                        managed = limit.managed_amount
                        if managed is None or managed.answer is None:
                            continue
                        key = (managed.application_id, limit.budget_limit_id)
                        stored = await self._stored_amounts(cur, key)
                        kept = kept_answers(stored, managed.answer, now=now)
                        if kept == stored:
                            continue
                        await cur.execute(_DELETE_AMOUNTS_SQL, key)
                        for answer in kept:
                            amount = None if answer.amount is None else str(answer.amount)
                            await cur.execute(
                                _INSERT_AMOUNT_SQL,
                                (*key, amount, answer.revision, answer.valid_until),
                            )
                await conn.commit()
            except BaseException:
                await conn.rollback()
                raise

    async def _record_opening_spend(
        self, *, limit: _EffectiveBudgetLimit, window_start: datetime, amount: Decimal
    ) -> Decimal:
        record = opening_spend_record(limit, window_start=window_start, amount=amount)
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn:
            try:
                async with conn.cursor() as cur:
                    await cur.execute(
                        "SELECT pg_advisory_xact_lock(%s)", (_budget_advisory_lock_key(limit),)
                    )
                    await cur.execute(
                        cast(
                            "LiteralString",
                            f"SELECT {_RECORD_COLUMNS} FROM cayu_budget_reservations "
                            "WHERE reservation_id = %s FOR UPDATE",
                        ),
                        (record.reservation_id,),
                    )
                    row = await cur.fetchone()
                    if row is None:
                        await self._insert_record(cur, record)
                        standing = record.reserved_amount
                    else:
                        standing = validate_existing_opening_spend(
                            self._record_from_row(row), record
                        )
                        if record.reserved_amount > standing:
                            await cur.execute(
                                "UPDATE cayu_budget_reservations "
                                "SET reserved_amount = %s, actual_amount = %s "
                                "WHERE reservation_id = %s",
                                (
                                    record.reserved_amount,
                                    record.reserved_amount,
                                    record.reservation_id,
                                ),
                            )
                            standing = record.reserved_amount
                await conn.commit()
                return standing
            except BaseException:
                await conn.rollback()
                raise

    async def _completed_settled_amount(
        self, *, limit: _EffectiveBudgetLimit, since: datetime | None, until: datetime | None
    ) -> Decimal:
        await self._ensure_ready()
        bound_sql = ""
        params: list[object] = [limit.budget_limit_id]
        if since is not None:
            bound_sql += " AND r.updated_at >= %s"
            params.append(pg_support.to_utc(_utc_datetime(since, "since")))
        if until is not None:
            bound_sql += " AND r.updated_at < %s"
            params.append(pg_support.to_utc(_utc_datetime(until, "until")))
        query = (
            "SELECT COALESCE(SUM(r.actual_amount), 0) "
            "FROM cayu_budget_reservations AS r "
            "LEFT JOIN cayu_budget_settlements AS s ON s.reservation_id = r.reservation_id "
            f"WHERE r.budget_limit_id = %s AND r.status = 'reconciled' {bound_sql} "
            "AND COALESCE(s.settlement_json->>'settlement_kind', '') != 'conservative'"
        )
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            await cur.execute(query, params)
            row = await cur.fetchone()
            return Decimal("0") if row is None or row[0] is None else Decimal(row[0])

    async def _stored_amounts(
        self, cur: Any, key: tuple[str, str]
    ) -> tuple[ManagedAmountAnswer, ...]:
        await cur.execute(_READ_AMOUNTS_SQL, key)
        return tuple(stored_answer(row) for row in await cur.fetchall())

    async def _read_set_amount_in_cursor(
        self, cur: Any, key: tuple[str, str]
    ) -> StoredSetAmount | None:
        await cur.execute(_READ_SET_AMOUNT_SQL, key)
        row = await cur.fetchone()
        return None if row is None else stored_set_amount(row)

    async def _read_set_amount(
        self, application_name: str, limit_name: str
    ) -> StoredSetAmount | None:
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            return await self._read_set_amount_in_cursor(cur, (application_name, limit_name))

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
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn:
            try:
                async with conn.cursor() as cur:
                    await cur.execute(
                        "SELECT pg_advisory_xact_lock(%s)",
                        (_set_amount_advisory_lock_key(application_name, limit_name),),
                    )
                    current = await self._read_set_amount_in_cursor(cur, key)
                    current_revision = 0 if current is None else current.revision
                    if current_revision != expected_revision:
                        await conn.rollback()
                        return False, current
                    now = (
                        self._clock()
                        if self._clock_is_injected
                        else await self._budget_database_now(cur)
                    )
                    new_revision = current_revision + 1
                    amount_text = None if amount is None else str(amount)
                    if current is None:
                        await cur.execute(
                            _INSERT_SET_AMOUNT_SQL,
                            (*key, amount_text, new_revision, set_by, pg_support.to_utc(now)),
                        )
                    else:
                        await cur.execute(
                            _UPDATE_SET_AMOUNT_SQL,
                            (
                                amount_text,
                                new_revision,
                                set_by,
                                pg_support.to_utc(now),
                                *key,
                                current_revision,
                            ),
                        )
                        if cur.rowcount != 1:
                            raise RuntimeError("Budget set amount row changed during write.")
                await conn.commit()
                return True, StoredSetAmount(
                    amount=amount,
                    revision=new_revision,
                    set_by=set_by,
                    set_at=pg_support.to_utc(now),
                )
            except BaseException:
                await conn.rollback()
                raise

    async def _at_stored_amount(
        self, cur: Any, limit: _EffectiveBudgetLimit, now: datetime
    ) -> _EffectiveBudgetLimit:
        managed = limit.managed_amount
        if managed is None:
            return limit
        if managed.limit_name is not None:
            stored = await self._read_set_amount_in_cursor(
                cur, (managed.application_id, managed.limit_name)
            )
            return _limit_at_set_amount(limit, stored)
        key = (managed.application_id, limit.budget_limit_id)
        return _limit_at_stored_amount(limit, await self._stored_amounts(cur, key), now=now)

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
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn:
            try:
                async with conn.cursor() as cur:
                    for app_name, limit_name in _set_amount_lock_targets((limit,)):
                        await cur.execute(
                            "SELECT pg_advisory_xact_lock(%s)",
                            (_set_amount_advisory_lock_key(app_name, limit_name),),
                        )
                    await cur.execute(
                        "SELECT pg_advisory_xact_lock(%s)",
                        (_budget_advisory_lock_key(limit),),
                    )
                    reap_now = await self._budget_database_now(cur)
                    await self._reap_expired(cur, reap_now, limit=limit)
                    # Reaping can wait behind a heartbeat or settlement that owns
                    # an existing reservation row.  Stamp the replacement from a
                    # fresh database observation after that wait so a newly
                    # accepted reservation receives its full configured TTL.
                    now = await self._budget_database_now(cur)
                    accounting_now = self._clock() if self._clock_is_injected else now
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
                        accounting_now
                        if effective_at is None
                        else _utc_datetime(effective_at, "effective_at")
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
                    current = await self._used_amount(cur, limit, now=accounting_now)
                    projected = current + requested
                    limit = await self._at_stored_amount(cur, limit, now)
                    if projected > limit.max_estimated_cost:
                        # Reaping is an independent terminal transition with
                        # its own outbox evidence. Preserve it even when the
                        # new reservation is rejected.
                        await conn.commit()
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
                        await self._insert_record(cur, record)
                    except UniqueViolation as exc:
                        if (
                            getattr(exc.diag, "constraint_name", None)
                            == "cayu_budget_reservations_pkey"
                        ):
                            raise BudgetReservationIdentityConflict(
                                "Budget ledger reused a reservation identity."
                            ) from exc
                        raise
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise
        return _reservation_result(
            limit=limit,
            model_attempt_identity=model_attempt_identity,
            accepted=True,
            requested=requested,
            actual=projected,
            message=(f"Budget reserved: {requested} {limit.currency} for {provider_name}/{model}."),
            record=record,
        )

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
            pg_support.to_utc(dispatched_at) if dispatched_at is not None else None
        )
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn:
            try:
                async with conn.cursor() as cur:
                    records_by_id = {
                        reservation_id: await self._load_record(
                            cur,
                            reservation_id,
                        )
                        for reservation_id in sorted(reservation_ids)
                    }
                    records = tuple(
                        records_by_id[reservation_id] for reservation_id in reservation_ids
                    )
                    now = await self._budget_database_now(cur)
                    marked_at = now if supplied_dispatched_at is None else supplied_dispatched_at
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
                            raise ValueError(
                                f"Budget reservation has expired: {record.reservation_id}"
                            )
                    dispatched_records = tuple(
                        (
                            record
                            if record.dispatch_id is not None
                            else record.model_copy(
                                update={
                                    "dispatch_id": dispatch_id,
                                    "dispatched_at": marked_at,
                                },
                                deep=True,
                            )
                        )
                        for record in records
                    )
                    for record in dispatched_records:
                        await self._update_record(cur, record)
                await conn.commit()
            except BaseException:
                await conn.rollback()
                raise
        return dispatched_records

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
        released_at = pg_support.to_utc(occurred_at) if occurred_at is not None else self._clock()
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn:
            try:
                async with conn.cursor() as cur:
                    records_by_id = {
                        reservation_id: await self._load_record(cur, reservation_id)
                        for reservation_id in sorted(reservation_ids)
                    }
                    records = tuple(
                        records_by_id[reservation_id] for reservation_id in reservation_ids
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
                        await self._insert_or_validate_settlement(
                            cur,
                            _budget_settlement_record(original, reconciliation),
                        )
                        await self._update_record(cur, released)
                await conn.commit()
            except BaseException:
                await conn.rollback()
                raise
        return reconciliations

    async def heartbeat(self, *, reservation_id: str) -> bool:
        reservation_id = require_clean_nonblank(reservation_id, "reservation_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn:
            try:
                async with conn.cursor() as cur:
                    record = await self._load_record(cur, reservation_id)
                    now = await self._budget_database_now(cur)
                    if record.status != "active" or _reservation_is_expired(
                        record,
                        now=now,
                        ttl_seconds=self._reservation_ttl_seconds,
                    ):
                        await conn.commit()
                        return False
                    renewed = record.model_copy(update={"updated_at": now}, deep=True)
                    await self._update_record(cur, renewed)
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise
        return True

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
        reconciled_at = pg_support.to_utc(occurred_at) if occurred_at is not None else self._clock()
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn:
            try:
                async with conn.cursor() as cur:
                    record = await self._reconcilable_record_for_update(cur, reservation_id)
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
                    await self._insert_or_validate_settlement(
                        cur,
                        _budget_settlement_record(record, reconciliation),
                    )
                    await self._update_record(cur, reconciled)
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise
        return reconciliation

    async def release(
        self,
        *,
        reservation_id: str,
        reason: str,
        occurred_at: datetime | None = None,
    ) -> BudgetReconciliation:
        reservation_id = require_clean_nonblank(reservation_id, "reservation_id")
        reason = require_clean_nonblank(reason, "reason")
        released_at = pg_support.to_utc(occurred_at) if occurred_at is not None else self._clock()
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn:
            try:
                async with conn.cursor() as cur:
                    record = await self._releasable_record_for_update(cur, reservation_id)
                    released = _released_record(
                        record,
                        reason=reason,
                        updated_at=released_at,
                    )
                    reconciliation = _reconciliation_from_record(
                        released,
                        settlement_kind="released",
                    )
                    await self._insert_or_validate_settlement(
                        cur,
                        _budget_settlement_record(record, reconciliation),
                    )
                    await self._update_record(cur, released)
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise
        return reconciliation

    async def _keep_pending_charge(
        self,
        *,
        reservation_id: str,
        request_id: str,
        provider_name: str,
        counted_amount: Decimal,
        estimated_amount: Decimal | None,
    ) -> None:
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            await cur.execute(
                _KEEP_CHARGE_SQL,
                (request_id, provider_name, counted_amount, estimated_amount, reservation_id),
            )

    async def _charges_in_window(
        self, limit: _EffectiveBudgetLimit, select: str, order: str = ""
    ) -> list[Any]:
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            now = self._clock() if self._clock_is_injected else await self._budget_database_now(cur)
            window_sql, params = _window_sql(*limit.window.bounds(now=now))
            await cur.execute(f"{select} {window_sql} {order}", [limit.budget_limit_id, *params])
            return await cur.fetchall()

    async def _pending_charges(self, limit: _EffectiveBudgetLimit) -> tuple[PendingCharge, ...]:
        rows = await self._charges_in_window(limit, _PENDING_CHARGES_SQL, OLDEST_FIRST_SQL)
        return tuple(PendingCharge(*row) for row in rows)

    async def _estimate_correction(self, limit: _EffectiveBudgetLimit) -> Decimal:
        rows = await self._charges_in_window(limit, _ESTIMATED_SQL)
        return correction((row[0], row[1]) for row in rows)

    async def _settle_pending_charge(
        self, *, reservation_id: str, request_id: str, amount: Decimal, outcome: ChargeOutcome
    ) -> RequestChargeSettlement:
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            read_at = await self._budget_database_now(cur)
            return await self._settle_charge(
                cur, _SETTLE_CHARGE_SQL, (amount, outcome, read_at), reservation_id, request_id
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
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            read_at = await self._budget_database_now(cur)
            values = (amount, read_at, settled_by, reason)
            return await self._settle_charge(
                cur, _SETTLE_BY_HAND_SQL, values, reservation_id, request_id
            )

    @staticmethod
    async def _settle_charge(
        cur: Any,
        sql: LiteralString,
        values: tuple[object, ...],
        reservation_id: str,
        request_id: str,
    ) -> RequestChargeSettlement:
        """Write unless an amount stands already, and return the one that does.

        A writer that waited for another's row lock reads the row again, so of two at once
        only the first changes it.
        """

        named = (reservation_id, request_id)
        await cur.execute(sql, (*values, *named))
        changed = cur.rowcount == 1
        await cur.execute(_STANDING_SQL, named)
        row = await cur.fetchone()
        if row is None:
            raise KeyError(request_id)
        return RequestChargeSettlement(
            changed=changed, amount=row[0], outcome=row[1], settled_by=row[2], reason=row[3]
        )

    async def _read_late_charges(self, query: LateChargeQuery) -> LateChargeRows:
        where, parameters = _key_filter(query.scope, query.key)
        if query.provider_name is not None:
            where += " AND late_provider_name = %s"
            parameters.append(query.provider_name)
        if query.request_id is not None:
            where += " AND late_request_id = %s"
            parameters.append(query.request_id)
        if not query.include_settled:
            where += LATE_CHARGE_OPEN_SQL
        position = 'created_at, reservation_id COLLATE "C", late_request_id COLLATE "C"'
        if query.after is not None:
            where += f" AND ({position}) > (%s, %s, %s)"
            parameters.append(pg_support.to_utc(query.after.created_at))
            parameters += [query.after.reservation_id, query.after.request_id]
        page = (
            f"SELECT {_RECORD_COLUMNS}, {LATE_CHARGE_COLUMNS} {LATE_CHARGES_SQL} "
            f"AND {where} ORDER BY {position} LIMIT %s"
        )
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            await cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            now = await self._budget_database_now(cur)
            await cur.execute(cast("LiteralString", page), [*parameters, query.limit + 1])
            rows = await cur.fetchall()
        return LateChargeRows(
            [LateChargeRow(self._record_from_row(row), *row[-7:]) for row in rows],
            self._clock() if self._clock_is_injected else now,
        )

    async def load_settlement(self, settlement_id: str) -> BudgetSettlementRecord | None:
        settlement_id = require_clean_nonblank(settlement_id, "settlement_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            await cur.execute(
                """
                SELECT settlement_json, event_published
                FROM cayu_budget_settlements
                WHERE settlement_id = %s
                """,
                (settlement_id,),
            )
            row = await cur.fetchone()
            return None if row is None else self._settlement_from_row(row)

    async def load_reservation(
        self,
        reservation_id: str,
    ) -> BudgetReservationRecord | None:
        reservation_id = require_clean_nonblank(reservation_id, "reservation_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            try:
                record = await self._load_record(cur, reservation_id, for_update=False)
            except KeyError:
                return None
            return record.model_copy(deep=True)

    async def _scan_reservation_records(
        self, *, session_id: str, after: str | None = None, limit: int = 128
    ) -> tuple[BudgetReservationRecord, ...]:
        from cayu.budgets._reservation_scan import reservation_scan_bounds

        session_id = require_clean_nonblank(session_id, "session_id")
        after, limit = reservation_scan_bounds(after, limit)
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            await cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            await cur.execute(
                "SELECT reservation_id FROM cayu_budget_reservations "
                "WHERE session_id = %s AND reservation_id > %s ORDER BY reservation_id LIMIT %s",
                (session_id, after or "", limit),
            )
            rows = await cur.fetchall()
            return tuple([await self._load_record(cur, row[0], for_update=False) for row in rows])

    async def _count_key_reservations(
        self, scope: BudgetScope, key: str | None
    ) -> dict[tuple[str, str, str], _CountedReservations]:
        where, parameters = _key_filter(scope, key)
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            await cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            # The first query pins the snapshot, so it and the time belong together.
            now = await self._budget_database_now(cur)
            accounting_now = self._clock() if self._clock_is_injected else now
            query = (
                "SELECT DISTINCT budget_limit_id, budget_window, currency, "
                "budget_limit_id IS NULL AND status IN ('active', 'reconciled') "
                f"FROM cayu_budget_reservations WHERE {where}"
            )
            await cur.execute(cast("LiteralString", query), parameters)
            limits = await cur.fetchall()
            _require_limit_identities(any(row[3] for row in limits))
            return {
                (limit_id, window, currency): await self._counted_reservations(
                    cur,
                    limit_id,
                    copy_budget_window(window),
                    now=accounting_now,
                    expired_before=_expired_before(now, self._reservation_ttl_seconds),
                    recorded_as=(window, currency),
                )
                for limit_id, window, currency, _ in limits
                if limit_id is not None
            }

    async def _read_key_reservations(self, query: ReservationListQuery) -> ReservationRows:
        where, parameters = _key_filter(query.scope, query.key)
        if query.agent_name is not None:
            where += " AND agent_name = %s"
            parameters.append(query.agent_name)
        if query.status is not None:
            where += " AND status = %s"
            parameters.append(query.status)
        if query.after is not None:
            where += ' AND (created_at, reservation_id COLLATE "C") > (%s, %s)'
            parameters.append(pg_support.to_utc(query.after.created_at))
            parameters.append(query.after.reservation_id)
        page = f"""
            SELECT {_RECORD_COLUMNS},
                   (SELECT settlement_json->>'settlement_kind'
                    FROM cayu_budget_settlements
                    WHERE cayu_budget_settlements.reservation_id
                          = cayu_budget_reservations.reservation_id),
                   (SELECT {CORRECTION_SQL}
                    FROM cayu_budget_request_charges AS charge
                    WHERE charge.reservation_id = cayu_budget_reservations.reservation_id)
            FROM cayu_budget_reservations
            WHERE reservation_id IN (
                SELECT reservation_id FROM cayu_budget_reservations
                WHERE {where} ORDER BY created_at, reservation_id COLLATE "C" LIMIT %s
            )
            ORDER BY created_at, reservation_id COLLATE "C"
            """
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            await cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            # The first query pins the snapshot, so it and the time belong together.
            now = await self._budget_database_now(cur)
            accounting_now = self._clock() if self._clock_is_injected else now
            await cur.execute(cast("LiteralString", page), [*parameters, query.limit + 1])
            rows = await cur.fetchall()
        return ReservationRows(
            [(self._record_from_row(row), row[-2], row[-1]) for row in rows],
            accounting_now=accounting_now,
            lease_now=now,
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
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn, conn.cursor() as cur:
            filters = ["NOT event_published"]
            parameters: list[object] = []
            if session_id is not None:
                filters.append("session_id = %s")
                parameters.append(session_id)
            if after is not None:
                filters.append("(settled_at > %s OR (settled_at = %s AND settlement_id > %s))")
                parameters.extend(
                    [
                        pg_support.to_utc(after.settled_at),
                        pg_support.to_utc(after.settled_at),
                        after.settlement_id,
                    ]
                )
            parameters.append(limit)
            query = (
                """
                SELECT settlement_json, event_published
                FROM cayu_budget_settlements
                WHERE """
                + " AND ".join(filters)
                + """
                ORDER BY settled_at, settlement_id
                LIMIT %s
                """
            )
            await cur.execute(
                cast("LiteralString", query),
                parameters,
            )
            return [self._settlement_from_row(row) for row in await cur.fetchall()]

    async def mark_settlement_event_published(
        self,
        *,
        settlement_id: str,
        event_id: str,
    ) -> BudgetSettlementRecord:
        settlement_id = require_clean_nonblank(settlement_id, "settlement_id")
        event_id = require_clean_nonblank(event_id, "event_id")
        await self._ensure_ready()
        async with PostgresTimingScope(self._pool.connection()) as conn:
            try:
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        SELECT settlement_json, event_published
                        FROM cayu_budget_settlements
                        WHERE settlement_id = %s
                        FOR UPDATE
                        """,
                        (settlement_id,),
                    )
                    row = await cur.fetchone()
                    if row is None:
                        raise KeyError(f"Budget settlement not found: {settlement_id}")
                    settlement = self._settlement_from_row(row)
                    if settlement.event.id != event_id:
                        raise ValueError(
                            "Budget settlement event acknowledgement has conflicting identity."
                        )
                    if not settlement.event_published:
                        await cur.execute(
                            """
                            UPDATE cayu_budget_settlements
                            SET event_published = TRUE
                            WHERE settlement_id = %s
                            """,
                            (settlement_id,),
                        )
                        settlement = settlement.model_copy(
                            update={"event_published": True},
                            deep=True,
                        )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise
        return settlement

    async def _reap_expired(
        self,
        cur: Any,
        now: datetime,
        *,
        limit: _EffectiveBudgetLimit,
    ) -> None:
        if self._reservation_ttl_seconds is None:
            return
        cutoff = utc_duration_cutoff(now, self._reservation_ttl_seconds)
        if cutoff is None:
            return
        await cur.execute(
            """
            SELECT reservation_id
            FROM cayu_budget_reservations
            WHERE status = 'active'
              AND dispatch_id IS NULL
              AND updated_at <= %s
              AND budget_limit_id = %s
            ORDER BY reservation_id
            FOR UPDATE
            """,
            (
                pg_support.to_utc(cutoff),
                limit.budget_limit_id,
            ),
        )
        for row in await cur.fetchall():
            record = await self._load_record(cur, row[0])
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
            await self._insert_or_validate_settlement(
                cur,
                _budget_settlement_record(record, reconciliation),
            )
            await self._update_record(cur, released)

    async def _used_amount(
        self,
        cur: Any,
        limit: _EffectiveBudgetLimit,
        *,
        now: datetime,
    ) -> Decimal:
        since, until = limit.window.bounds(now=now)
        legacy_params: list[object] = [
            limit.scope,
            limit.key,
            limit.window.storage_key,
            limit.currency.upper(),
        ]
        legacy_bound_sql = ""
        if since is not None:
            legacy_bound_sql += " AND updated_at >= %s"
            legacy_params.append(pg_support.to_utc(since))
        if until is not None:
            legacy_bound_sql += " AND updated_at < %s"
            legacy_params.append(pg_support.to_utc(until))
        await cur.execute(
            f"""
            SELECT 1
            FROM cayu_budget_reservations
            WHERE budget_limit_id IS NULL
              AND scope = %s
              AND budget_key IS NOT DISTINCT FROM %s
              AND budget_window = %s
              AND currency = %s
              AND status IN ('active', 'reconciled')
              AND (
                    status = 'active'
                    OR (status = 'reconciled' {legacy_bound_sql})
              )
            LIMIT 1
            """,
            legacy_params,
        )
        if await cur.fetchone() is not None:
            raise RuntimeError(
                "Budget ledger contains pre-identity reservations for this limit; "
                "exact capacity cannot be verified."
            )
        counted = await self._counted_reservations(
            cur, limit.budget_limit_id, limit.window, now=now
        )
        return counted.used

    async def _counted_reservations(
        self,
        cur: Any,
        budget_limit_id: str,
        window: BudgetWindow,
        *,
        now: datetime,
        expired_before: datetime | None = None,
        recorded_as: tuple[str, str] | None = None,
    ) -> _CountedReservations:
        """Apply ``_reservation_share`` to one limit's rows. NUMERIC sums are exact.

        ``recorded_as`` keeps to the rows recorded with that window and currency.
        """

        since, until = window.bounds(now=now)
        expired_sql = "FALSE"
        params: list[object] = []
        if expired_before is not None:
            expired_sql = "status = 'active' AND dispatch_id IS NULL AND updated_at <= %s"
            params.append(pg_support.to_utc(expired_before))
        params.append(budget_limit_id)
        reconciled_bound_sql = ""
        if since is not None:
            reconciled_bound_sql += " AND updated_at >= %s"
            params.append(pg_support.to_utc(since))
        if until is not None:
            reconciled_bound_sql += " AND updated_at < %s"
            params.append(pg_support.to_utc(until))
        recorded_sql = ""
        if recorded_as is not None:
            recorded_sql = "AND budget_window = %s AND currency = %s"
            params.extend(recorded_as)
        await cur.execute(
            f"""
            SELECT status, {expired_sql}, SUM(reserved_amount), SUM(actual_amount)
            FROM cayu_budget_reservations
            WHERE budget_limit_id = %s
              AND status IN ('active', 'reconciled')
              AND (
                    status = 'active'
                    OR (status = 'reconciled' {reconciled_bound_sql})
              )
              {recorded_sql}
            GROUP BY 1, 2
            """,
            params,
        )
        settled = reserved = expired = Decimal("0")
        for status, is_expired, reserved_sum, actual_sum in await cur.fetchall():
            if status == "reconciled":
                settled = Decimal("0") if actual_sum is None else actual_sum
            elif is_expired:
                expired = reserved_sum
            else:
                reserved = reserved_sum
        window_sql, window_params = _window_sql(since, until)
        if recorded_as is not None:
            window_sql += " AND reservation.budget_window = %s AND reservation.currency = %s"
            window_params.extend(recorded_as)
        await cur.execute(
            f"SELECT {CORRECTION_SQL} {_CHARGES_SQL} {window_sql}",
            [budget_limit_id, *window_params],
        )
        settled = _exact_sum((settled, (await cur.fetchone())[0]))
        return _CountedReservations(settled=settled, reserved=reserved, expired=expired)

    async def _insert_record(self, cur: Any, record: BudgetReservationRecord) -> None:
        await cur.execute(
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
                billing_identity,
                settlement_event_payload,
                settlement_fallback,
                dispatch_id,
                dispatched_at,
                reserved_amount,
                actual_amount,
                status,
                reason,
                created_at,
                updated_at
            )
            VALUES (
                %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s, %s, %s, %s,
                %s, %s, %s, %s, %s, %s
            )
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
                    else pg_support._dumps(record.billing_identity.model_dump(mode="json"))
                ),
                pg_support._dumps(record.settlement_event_payload),
                pg_support._dumps(record.settlement_fallback.model_dump(mode="json")),
                record.dispatch_id,
                pg_support.to_utc_optional(record.dispatched_at),
                record.reserved_amount,
                record.actual_amount,
                record.status,
                record.reason,
                pg_support.to_utc(record.created_at),
                pg_support.to_utc(record.updated_at),
            ),
        )

    async def _update_record(self, cur: Any, record: BudgetReservationRecord) -> None:
        await cur.execute(
            """
            UPDATE cayu_budget_reservations
            SET actual_amount = %s,
                billing_identity = %s,
                dispatch_id = %s,
                dispatched_at = %s,
                status = %s,
                reason = %s,
                updated_at = %s
            WHERE reservation_id = %s
            """,
            (
                record.actual_amount,
                (
                    None
                    if record.billing_identity is None
                    else pg_support._dumps(record.billing_identity.model_dump(mode="json"))
                ),
                record.dispatch_id,
                pg_support.to_utc_optional(record.dispatched_at),
                record.status,
                record.reason,
                pg_support.to_utc(record.updated_at),
                record.reservation_id,
            ),
        )
        if cur.rowcount != 1:
            raise KeyError(f"Budget reservation not found: {record.reservation_id}")

    async def _load_record(
        self,
        cur: Any,
        reservation_id: str,
        *,
        for_update: bool = True,
    ) -> BudgetReservationRecord:
        query = f"""
            SELECT {_RECORD_COLUMNS}
            FROM cayu_budget_reservations
            WHERE reservation_id = %s
            """
        if for_update:
            query += " FOR UPDATE"
        await cur.execute(query, (reservation_id,))
        row = await cur.fetchone()
        if row is None:
            raise KeyError(f"Budget reservation not found: {reservation_id}")
        return self._record_from_row(row)

    @staticmethod
    def _record_from_row(row: Any) -> BudgetReservationRecord:
        if row[1] is None:
            raise RuntimeError(
                "Budget reservation predates durable budget-limit identity and "
                "cannot be reconciled safely."
            )
        if row[2] is None or row[3] is None:
            raise RuntimeError(
                "Budget reservation predates durable model-attempt identity and "
                "cannot be reconciled safely."
            )
        return BudgetReservationRecord(
            reservation_id=row[0],
            budget_limit_id=row[1],
            model_step_id=row[2],
            model_attempt_id=row[3],
            scope=row[4],
            key=row[5],
            window=row[6],
            currency=row[7],
            session_id=row[8],
            agent_name=row[9],
            environment_name=row[10],
            provider_name=row[11],
            model=row[12],
            billing_identity=(
                None
                if row[13] is None
                else BillingIdentity.model_validate(pg_support._json_obj(row[13]))
            ),
            settlement_event_payload=pg_support._json_obj(row[14]),
            settlement_fallback=BudgetSettlementFallback.model_validate(
                pg_support._json_obj(row[15])
            ),
            dispatch_id=row[16],
            dispatched_at=pg_support.to_utc_optional(row[17]),
            reserved_amount=row[18],
            actual_amount=row[19],
            status=row[20],
            reason=row[21],
            created_at=pg_support.to_utc(row[22]),
            updated_at=pg_support.to_utc(row[23]),
        )

    async def _insert_or_validate_settlement(
        self,
        cur: Any,
        settlement: BudgetSettlementRecord,
    ) -> None:
        stored = settlement.model_copy(update={"event_published": False}, deep=True)
        await cur.execute(
            """
            INSERT INTO cayu_budget_settlements (
                settlement_id,
                reservation_id,
                session_id,
                settled_at,
                settlement_json,
                event_published
            )
            VALUES (%s, %s, %s, %s, %s, FALSE)
            ON CONFLICT (settlement_id) DO NOTHING
            RETURNING settlement_id
            """,
            (
                stored.settlement_id,
                stored.reservation_id,
                stored.session_id,
                pg_support.to_utc(stored.reconciliation.settled_at),
                pg_support._dumps(stored.model_dump(mode="json")),
            ),
        )
        if await cur.fetchone() is not None:
            return
        await cur.execute(
            """
            SELECT settlement_json, event_published
            FROM cayu_budget_settlements
            WHERE settlement_id = %s
            """,
            (stored.settlement_id,),
        )
        row = await cur.fetchone()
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
    def _settlement_from_row(row: Any) -> BudgetSettlementRecord:
        settlement = BudgetSettlementRecord.model_validate(pg_support._json_obj(row[0]))
        return settlement.model_copy(
            update={"event_published": bool(row[1])},
            deep=True,
        )

    async def _active_record_for_update(
        self,
        cur: Any,
        reservation_id: str,
    ) -> BudgetReservationRecord:
        record = await self._load_record(cur, reservation_id)
        if record.status != "active":
            raise ValueError(f"Budget reservation is not active: {reservation_id}")
        return record

    async def _releasable_record_for_update(
        self,
        cur: Any,
        reservation_id: str,
    ) -> BudgetReservationRecord:
        record = await self._load_record(cur, reservation_id)
        if record.status == "active" and record.dispatch_id is not None:
            raise ValueError(f"Dispatched budget reservation cannot be released: {reservation_id}")
        if record.status in {"active", "released"}:
            return record
        raise ValueError(f"Budget reservation is not active: {reservation_id}")

    async def _reconcilable_record_for_update(
        self,
        cur: Any,
        reservation_id: str,
    ) -> BudgetReservationRecord:
        record = await self._load_record(cur, reservation_id)
        if record.status in {"active", "reconciled"}:
            return record
        raise ValueError(f"Budget reservation is not active: {reservation_id}")

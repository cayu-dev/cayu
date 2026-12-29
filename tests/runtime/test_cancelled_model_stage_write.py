"""A session resumes after a cancellation cuts its model step's stage write.

A host can cancel the task running a session while its model step writes its
stage, between the budget reservation and the provider call. The write may
commit although the step sees the cancellation (SQLite's writer thread runs to
its end; a PostgreSQL COMMIT completes after the caller stops waiting), and a
connection error after COMMIT leaves the outcome unknown. The step then releases
its reservation under its own reason. Recovery later finds the written stage and
must take that release as its own: one release, nothing charged, and a session
that resumes instead of failing on every resume.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from types import SimpleNamespace

import pytest
from tests.core.test_provider_operation_offline_recovery import (
    _OfflineOperationProvider,
    _prepare_explicit_fallback_resolution,
)
from tests.runtime.test_orphaned_session_reconciliation import database_url as database_url

from cayu import EventType, Message, ResumeRequest, RunRequest
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.budgets.base import (
    BudgetLimit,
    BudgetPolicy,
    BudgetReservation,
    BudgetReservationRecord,
    InMemoryBudgetLedger,
    budget_settlement_id,
)
from cayu.budgets.pricing import ModelPrice, PriceBook
from cayu.execution_units import new_model_step_identity
from cayu.providers.base import ModelProvider, ModelRequest, ModelStreamEvent
from cayu.providers.operations import ProviderOperationStatus
from cayu.runtime._run_limits import PRE_PROVIDER_DISPATCH_BUDGET_RELEASE_REASON
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions.authority import SessionRunFenced
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest
from cayu.storage import open_application_stores

pytestmark = pytest.mark.store_semantics

_SESSION = "cut-stage-write"
_RESERVED = Decimal("0.001")  # 1,000 input tokens at 1 per million
_TRUE_USAGE = Decimal("0.000037")  # 7 input at 1 and 3 output at 10 per million
_STEP_CANCEL_REASON = "model step cancelled before provider dispatch"


class _Provider(ModelProvider):
    name = "fake"

    def __init__(self) -> None:
        self.calls = 0

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:cut_model_stage_write",
            behavior_version="one",
            implementation_version="one",
        )

    async def stream(self, request: ModelRequest) -> AsyncIterator[ModelStreamEvent]:
        self.calls += 1
        yield ModelStreamEvent.text_delta("answer")
        yield ModelStreamEvent.completed(
            {"usage": {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}}
        )


def _limit(scope: str) -> BudgetLimit:
    return BudgetLimit(
        scope=scope,
        key=None if scope == "app" else "assistant",
        max_estimated_cost=Decimal("1"),
        pricing=PriceBook(
            prices=(
                ModelPrice.fixed(
                    provider_name="fake",
                    model="fake-model",
                    input_per_million=Decimal("1"),
                    output_per_million=Decimal("10"),
                ),
            )
        ),
        reservation=BudgetReservation(max_input_tokens=1_000, max_output_tokens=0),
    )


def _app(
    stores,
    provider: _Provider,
    *,
    scopes: tuple[str, ...] = ("app",),
    budget_ledger: InMemoryBudgetLedger | None = None,
) -> CayuApp:
    app = CayuApp(
        session_store=stores.session_store,
        budget_policy=BudgetPolicy(limits=tuple(_limit(scope) for scope in scopes)),
        enable_logging=False,
        **({} if budget_ledger is None else {"budget_ledger": budget_ledger}),
    )
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"))
    return app


def _stores(tmp_path, database_url):
    return open_application_stores(
        database_url, sqlite_path=tmp_path / "cayu.db", tasks=False, event_watchers=False
    )


class _CutStageWrite:
    """Cut the step's first stage preparation inside the real store.

    ``cancel_before_write``: the host's cancellation lands before the write starts.
    ``cancel_after_commit``: the write commits, and the cancellation lands while
    the store still holds it (SQLite's writer thread; after PostgreSQL's COMMIT).
    ``error_after_commit``: the write commits, then the store raises a connection error.
    """

    def __init__(self, store, cut: str) -> None:
        self.cut = cut
        self.reached = asyncio.Event()
        self.gate = threading.Event()
        self.preparations = 0
        self._armed = False
        self._loop = asyncio.get_running_loop()
        prepare = store._prepare_model_completion_stage_atomic

        async def cut_prepare(prepared):
            self.preparations += 1
            if self.preparations > 1:
                return await prepare(prepared)
            if cut == "cancel_before_write":
                self.reached.set()
                await asyncio.Event().wait()
            self._armed = True
            try:
                return await prepare(prepared)
            finally:
                self._armed = False

        store._prepare_model_completion_stage_atomic = cut_prepare
        if hasattr(store, "_run_write"):
            run_write = store._run_write

            async def cut_run_write(statement):
                if not self._armed:
                    return await run_write(statement)

                def committed_then_cut(connection):
                    result = statement(connection)
                    self._loop.call_soon_threadsafe(self.reached.set)
                    if cut == "error_after_commit":
                        raise sqlite3.OperationalError("disk I/O error")
                    # The writer thread holds the committed write until the
                    # step's task has been cancelled.
                    self.gate.wait(10)
                    return result

                return await run_write(committed_then_cut)

            store._run_write = cut_run_write
        else:
            checked_connection = store._checked_connection

            @asynccontextmanager
            async def cut_connection():
                async with checked_connection() as conn:
                    yield _CommitThenCut(conn, self) if self._armed else conn

            store._checked_connection = cut_connection

    async def after_postgres_commit(self) -> None:
        import psycopg

        self.reached.set()
        if self.cut == "error_after_commit":
            raise psycopg.OperationalError("server closed the connection unexpectedly")
        while not self.gate.is_set():
            await asyncio.sleep(0.01)


class _CommitThenCut:
    def __init__(self, conn, cut: _CutStageWrite) -> None:
        self._conn = conn
        self._cut = cut

    def __getattr__(self, name):
        return getattr(self._conn, name)

    async def commit(self) -> None:
        await self._conn.commit()
        await self._cut.after_postgres_commit()


def _keep_stages_in_flight(stores):
    """Fail the ledger reads and releases that clearing a pre-dispatch stage needs.

    This leaves what a Runtime without this change left behind: its own
    clearing of the cut step's stage failed (on the conflicting release), so
    the stage stays in flight. The step's own release does not use these.
    Returns a callable that restores the ledger.
    """

    ledger = stores.budget_ledger
    originals = {
        name: getattr(ledger, name)
        for name in ("load_reservation", "release_pre_provider_dispatch")
    }

    async def unavailable(*args, **kwargs):
        raise ConnectionError("ledger unavailable")

    for name in originals:
        setattr(ledger, name, unavailable)

    def restore() -> None:
        for name, original in originals.items():
            setattr(ledger, name, original)

    return restore


async def _run(app: CayuApp, text: str) -> None:
    async for _ in app.run(
        RunRequest(
            agent_name="assistant", session_id=_SESSION, messages=[Message.text("user", text)]
        )
    ):
        pass


async def _resume(app: CayuApp, text: str) -> None:
    async for _ in app.resume(
        ResumeRequest(session_id=_SESSION, messages=[Message.text("user", text)])
    ):
        pass


async def _cut_first_step(app: CayuApp, stores, cut: str) -> None:
    """Run one step, cut its stage write, and return once the step has ended."""

    hold = _CutStageWrite(stores.session_store, cut)
    run = asyncio.create_task(_run(app, "answer once"))
    await asyncio.wait_for(hold.reached.wait(), 10)
    if cut != "error_after_commit":
        run.cancel()
    hold.gate.set()
    # The cut run ends cancelled, or (after a connection error) fails; what it
    # raises is not under test, what it leaves behind is.
    await asyncio.wait({run}, timeout=30)
    assert run.done()
    if not run.cancelled():
        run.exception()


async def _first_turn_reservations(stores) -> list[BudgetReservationRecord]:
    records = await stores.budget_ledger._scan_reservation_records(session_id=_SESSION)
    first = min(records, key=lambda record: record.created_at).model_step_id
    return [record for record in records if record.model_step_id == first]


async def _assert_released_once(stores, *, reason: str | None = None) -> None:
    """Each of the cut step's reservations: one release, nothing charged, one event."""

    events = await stores.session_store.load_events(_SESSION)
    for record in await _first_turn_reservations(stores):
        assert record.status == "released"
        assert record.actual_amount is None
        assert record.dispatch_id is None
        if reason is not None:
            assert record.reason == reason
        settlement = await stores.budget_ledger.load_settlement(
            budget_settlement_id(record.reservation_id)
        )
        assert settlement.reconciliation.settlement_kind == "released"
        assert settlement.reconciliation.released_amount == record.reserved_amount == _RESERVED
        settled = [
            event.id
            for event in events
            if event.payload.get("reservation_id") == record.reservation_id
            and event.type in {EventType.BUDGET_RESERVATION_RELEASED, EventType.BUDGET_RECONCILED}
        ]
        assert settled == [settlement.event.id]


async def _assert_resumes(
    stores,
    provider: _Provider,
    *,
    scopes: tuple[str, ...] = ("app",),
    budget_ledger: InMemoryBudgetLedger | None = None,
) -> None:
    """Two recoveries and two resumed turns, each turn charged its true usage."""

    calls = provider.calls
    before = {
        record.reservation_id
        for record in await stores.budget_ledger._scan_reservation_records(session_id=_SESSION)
    }
    app = _app(stores, provider, scopes=scopes, budget_ledger=budget_ledger)
    try:
        for _ in range(2):
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=_SESSION)
            )
        assert await stores.session_store.load_active_model_completion_stage(_SESSION) is None
        await _resume(app, "go on")
        await _resume(app, "and once more")
    finally:
        await app.aclose()
    assert provider.calls == calls + 2
    assert (await stores.session_store.load(_SESSION)).status is SessionStatus.COMPLETED
    records = await stores.budget_ledger._scan_reservation_records(session_id=_SESSION)
    resumed = [record for record in records if record.reservation_id not in before]
    assert len(resumed) == 2 * len(scopes)
    for record in resumed:
        assert record.status == "reconciled"
        assert record.actual_amount == _TRUE_USAGE


@pytest.mark.parametrize(
    "cut", ["cancel_after_commit", "error_after_commit", "cancel_before_write"]
)
def test_a_step_cut_around_its_stage_write_is_released_once_and_the_session_resumes(
    tmp_path, database_url, cut
):
    async def scenario():
        stores = _stores(tmp_path, database_url)
        provider = _Provider()
        app = _app(stores, provider)
        try:
            await _cut_first_step(app, stores, cut)
        finally:
            await app.aclose()
        try:
            assert provider.calls == 0
            await _assert_released_once(stores)
            await _assert_resumes(stores, provider)
            await _assert_released_once(stores)
        finally:
            await stores.close()

    asyncio.run(scenario())


def test_a_step_cancelled_after_model_started_is_released_once_and_the_session_resumes(
    tmp_path, database_url
):
    async def scenario():
        stores = _stores(tmp_path, database_url)
        provider = _Provider()
        app = _app(stores, provider)
        started = asyncio.Event()

        async def run_until_cancelled() -> None:
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id=_SESSION,
                    messages=[Message.text("user", "answer once")],
                )
            ):
                if event.type is EventType.MODEL_STARTED:
                    started.set()
                    await asyncio.Event().wait()

        try:
            run = asyncio.create_task(run_until_cancelled())
            await asyncio.wait_for(started.wait(), 10)
            run.cancel()
            await asyncio.wait({run}, timeout=30)
            assert run.cancelled()
        finally:
            await app.aclose()
        try:
            assert provider.calls == 0
            await _assert_released_once(stores)
            await _assert_resumes(stores, provider)
            await _assert_released_once(stores)
        finally:
            await stores.close()

    asyncio.run(scenario())


def test_a_session_left_with_a_written_stage_and_a_released_reservation_resumes(
    tmp_path, database_url
):
    """The state a Runtime without this change leaves when it cannot clear the stage.

    The cut step released its reservation under its own reason, and the stage it
    wrote is still in flight. Before this change every resume failed with a
    conflicting release.
    """

    async def scenario():
        stores = _stores(tmp_path, database_url)
        provider = _Provider()
        app = _app(stores, provider)
        restore = _keep_stages_in_flight(stores)
        try:
            await _cut_first_step(app, stores, "cancel_after_commit")
        finally:
            await app.aclose()
            restore()
        try:
            active = await stores.session_store.load_active_model_completion_stage(_SESSION)
            assert active is not None and active.stage.state == "in_flight"
            await _assert_released_once(stores, reason=_STEP_CANCEL_REASON)
            await _assert_resumes(stores, provider)
            await _assert_released_once(stores, reason=_STEP_CANCEL_REASON)
        finally:
            await stores.close()

    asyncio.run(scenario())


def test_a_step_that_released_one_of_two_reservations_is_settled_by_recovery(
    tmp_path, database_url
):
    """Two limits: the cut step released the first, its release of the second failed."""

    async def scenario():
        stores = _stores(tmp_path, database_url)
        provider = _Provider()
        scopes = ("app", "agent")
        app = _app(stores, provider, scopes=scopes)
        ledger = stores.budget_ledger
        release = ledger.release
        releases: list[str] = []

        async def first_release_only(**kwargs):
            releases.append(kwargs["reservation_id"])
            if len(releases) > 1:
                raise ConnectionError("ledger connection lost")
            return await release(**kwargs)

        ledger.release = first_release_only
        restore = _keep_stages_in_flight(stores)
        try:
            await _cut_first_step(app, stores, "cancel_after_commit")
        finally:
            await app.aclose()
            ledger.release = release
            restore()
        try:
            statuses = sorted(record.status for record in await _first_turn_reservations(stores))
            assert statuses == ["active", "released"]
            await _assert_resumes(stores, provider, scopes=scopes)
            await _assert_released_once(stores)
            reasons = sorted(record.reason for record in await _first_turn_reservations(stores))
            assert reasons == sorted(
                [_STEP_CANCEL_REASON, PRE_PROVIDER_DISPATCH_BUDGET_RELEASE_REASON]
            )
        finally:
            await stores.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("first", ["cut_step", "another_application"])
def test_the_cut_step_and_another_application_release_the_reservation_once(
    tmp_path, database_url, first
):
    """The host cancels, then at once resumes the session in another process."""

    async def scenario():
        stores = _stores(tmp_path, database_url)
        provider = _Provider()
        app = _app(stores, provider)
        other = _app(stores, provider)
        ledger = stores.budget_ledger
        release = ledger.release
        release_entered = asyncio.Event()
        release_gate = asyncio.Event()

        async def gated_release(**kwargs):
            # Hold the cut step's own release until the other application
            # has recovered the session.
            release_entered.set()
            await release_gate.wait()
            return await release(**kwargs)

        if first == "another_application":
            ledger.release = gated_release
        try:
            hold = _CutStageWrite(stores.session_store, "cancel_after_commit")
            run = asyncio.create_task(_run(app, "answer once"))
            await asyncio.wait_for(hold.reached.wait(), 10)
            run.cancel()
            hold.gate.set()
            if first == "another_application":
                await asyncio.wait_for(release_entered.wait(), 10)
                await other.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(session_id=_SESSION)
                )
                assert not run.done()
                release_gate.set()
            await asyncio.wait({run}, timeout=30)
            if first == "cut_step":
                assert run.cancelled()
            else:
                # The other application ended the cancelled run's invocation
                # first, so the run ends fenced, as it does without this change.
                assert run.cancelled() or isinstance(run.exception(), SessionRunFenced)
            if first == "cut_step":
                await other.recover_incomplete_session(
                    IncompleteSessionRecoveryRequest(session_id=_SESSION)
                )
        finally:
            ledger.release = release
            await other.aclose()
            await app.aclose()
        try:
            assert provider.calls == 0
            await _assert_released_once(stores)
            await _assert_resumes(stores, provider)
            await _assert_released_once(stores)
        finally:
            await stores.close()

    asyncio.run(scenario())


def test_a_step_release_landing_after_recovery_loaded_the_reservation_is_kept(
    tmp_path, database_url
):
    """The cut step's release commits between recovery's load and its ledger call.

    Recovery runs in another application with its own store connections. Its
    first release attempt meets the step's release as a conflict; its one replay
    reloads the reservation, keeps that release, and clears the stage.
    """

    async def scenario():
        stores, other_stores = _stores(tmp_path, database_url), _stores(tmp_path, database_url)
        provider = _Provider()
        app, other = _app(stores, provider), _app(other_stores, provider)
        release = stores.budget_ledger.release
        release_entered, release_gate, released = asyncio.Event(), asyncio.Event(), asyncio.Event()
        other_ledger = other_stores.budget_ledger
        release_before_dispatch = other_ledger.release_pre_provider_dispatch
        ledger_calls = 0

        async def gated_release(**kwargs):
            release_entered.set()
            await release_gate.wait()
            try:
                return await release(**kwargs)
            finally:
                released.set()

        async def after_the_step_released(**kwargs):
            nonlocal ledger_calls
            ledger_calls += 1
            if ledger_calls == 1:
                # Recovery has loaded the reservation as active.
                release_gate.set()
                await asyncio.wait_for(released.wait(), 10)
            return await release_before_dispatch(**kwargs)

        stores.budget_ledger.release = gated_release
        other_ledger.release_pre_provider_dispatch = after_the_step_released
        try:
            hold = _CutStageWrite(stores.session_store, "cancel_after_commit")
            run = asyncio.create_task(_run(app, "answer once"))
            await asyncio.wait_for(hold.reached.wait(), 10)
            run.cancel()
            hold.gate.set()
            await asyncio.wait_for(release_entered.wait(), 10)
            await other.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=_SESSION)
            )
            assert ledger_calls == 1
            await asyncio.wait({run}, timeout=30)
            assert run.done()
        finally:
            stores.budget_ledger.release = release
            other_ledger.release_pre_provider_dispatch = release_before_dispatch
            await other.aclose()
            await app.aclose()
        try:
            assert (
                await other_stores.session_store.load_active_model_completion_stage(_SESSION)
                is None
            )
            assert provider.calls == 0
            await _assert_released_once(other_stores, reason=_STEP_CANCEL_REASON)
            await _assert_resumes(other_stores, provider)
            await _assert_released_once(other_stores, reason=_STEP_CANCEL_REASON)
        finally:
            await stores.close()
            await other_stores.close()

    asyncio.run(scenario())


def _delete_settlement(tmp_path, database_url, settlement_id: str) -> None:
    """Lose a settlement row, as a damaged or legacy ledger might."""

    if database_url.startswith("sqlite"):
        conn = sqlite3.connect(tmp_path / "cayu.db")
        try:
            with conn:
                conn.execute(
                    "DELETE FROM cayu_budget_settlements WHERE settlement_id = ?", (settlement_id,)
                )
        finally:
            conn.close()
    else:
        import psycopg

        with psycopg.connect(database_url) as conn:
            conn.execute(
                "DELETE FROM cayu_budget_settlements WHERE settlement_id = %s", (settlement_id,)
            )


async def _expire_by_ttl(stores) -> None:
    """Age the ledger past its reservation TTL and let a new reservation reap."""

    ledger = stores.budget_ledger
    shift = timedelta(hours=2)
    clock = ledger._clock
    ledger._clock = lambda: clock() + shift
    if hasattr(ledger, "_budget_database_now"):
        database_now = ledger._budget_database_now

        async def shifted(cur):
            return (await database_now(cur)) + shift

        ledger._budget_database_now = shifted
    try:
        await ledger.reserve(
            limit=_limit("app"),
            session_id="another-session",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
            model_attempt_identity=new_model_step_identity().new_attempt(),
        )
    finally:
        ledger._clock = clock
        vars(ledger).pop("_budget_database_now", None)


@pytest.mark.parametrize("release", ["shared_reason", "expired"])
def test_a_release_the_ledger_replays_restores_a_missing_settlement(
    tmp_path, database_url, release
):
    """A release recovery's own ledger call replays stays on that call.

    The ledger's replay writes, so it restores a lost settlement row; keeping
    the release without that call would only read, and refuse.
    """

    async def scenario():
        stores = _stores(tmp_path, database_url)
        provider = _Provider()
        app = _app(stores, provider)
        ledger = stores.budget_ledger
        step_release = ledger.release

        async def unavailable(**kwargs):
            raise ConnectionError("ledger unavailable")

        # Neither the step nor its finalization reaches the ledger.
        ledger.release = unavailable
        restore = _keep_stages_in_flight(stores)
        try:
            await _cut_first_step(app, stores, "cancel_after_commit")
        finally:
            await app.aclose()
            ledger.release = step_release
            restore()
        try:
            active = await stores.session_store.load_active_model_completion_stage(_SESSION)
            (record,) = await _first_turn_reservations(stores)
            assert record.status == "active"
            if release == "shared_reason":
                # An earlier recovery released it and stopped before it
                # abandoned the stage.
                await ledger.release_pre_provider_dispatch(
                    reservation_ids=(record.reservation_id,),
                    dispatch_id=active.stage.stage_id,
                    reason=PRE_PROVIDER_DISPATCH_BUDGET_RELEASE_REASON,
                )
            else:
                await _expire_by_ttl(stores)
            (record,) = await _first_turn_reservations(stores)
            assert record.status == "released" and record.dispatch_id is None
            settlement_id = budget_settlement_id(record.reservation_id)
            _delete_settlement(tmp_path, database_url, settlement_id)
            assert await ledger.load_settlement(settlement_id) is None
            await _assert_resumes(stores, provider)
            await _assert_released_once(stores, reason=record.reason)
        finally:
            await stores.close()

    asyncio.run(scenario())


def _ledger_state(state: str):
    """Rewrite what recovery reads of the cut step's reservation."""

    def rewrite(record: BudgetReservationRecord, stage_id: str) -> BudgetReservationRecord:
        dispatched = {"dispatch_id": stage_id, "dispatched_at": datetime.now(UTC)}
        if state == "not_this_stages_reservation":
            # Any change to its request authority makes it another reservation.
            return record.model_copy(
                update={"created_at": record.created_at - timedelta(seconds=1)}
            )
        if state == "released_with_a_charge":
            return record.model_copy(update={"actual_amount": Decimal("0.0005")})
        if state == "charged":
            return record.model_copy(
                update={"status": "reconciled", "actual_amount": Decimal("0.0005")}
            )
        if state == "released_after_this_stage_dispatched":
            return record.model_copy(update=dispatched)
        if state == "released_after_another_stage_dispatched":
            return record.model_copy(update={**dispatched, "dispatch_id": "mstep_other:dispatch:0"})
        raise AssertionError(state)

    return rewrite


_ANOTHER_AUTHORITY = (RuntimeError, "Budget ledger changed its reservation authority")
_CONFLICTING_RELEASE = (ValueError, "Budget reservation has a conflicting release")


@pytest.mark.parametrize(
    ("state", "refusal"),
    [
        ("not_this_stages_reservation", _ANOTHER_AUTHORITY),
        (
            "charged",
            (RuntimeError, "Budget ledger pre-provider release changed its reservation authority"),
        ),
        ("released_with_a_charge", _CONFLICTING_RELEASE),
        ("released_after_this_stage_dispatched", _CONFLICTING_RELEASE),
        ("released_after_another_stage_dispatched", _ANOTHER_AUTHORITY),
    ],
)
def test_recovery_takes_no_other_prior_settlement_as_its_release(
    tmp_path, database_url, state, refusal
):
    """Only a reservation released, charging nothing, before any dispatch fence."""

    async def scenario():
        stores = _stores(tmp_path, database_url)
        provider = _Provider()
        app = _app(stores, provider)
        restore = _keep_stages_in_flight(stores)
        try:
            await _cut_first_step(app, stores, "cancel_after_commit")
        finally:
            await app.aclose()
            restore()
        try:
            active = await stores.session_store.load_active_model_completion_stage(_SESSION)
            ledger = stores.budget_ledger
            load_reservation = ledger.load_reservation
            rewrite = _ledger_state(state)

            async def rewritten(reservation_id):
                record = await load_reservation(reservation_id)
                return rewrite(record, active.stage.stage_id)

            ledger.load_reservation = rewritten
            other = _app(stores, provider)
            try:
                from cayu.runtime._run_limits import ModelCompletionBudgetSettlementPending

                error, message = refusal
                with pytest.raises(ModelCompletionBudgetSettlementPending) as blocked:
                    await other.recover_incomplete_session(
                        IncompleteSessionRecoveryRequest(session_id=_SESSION)
                    )
                assert blocked.value.reason == "ledger_error"
                assert isinstance(blocked.value.__cause__, error)
                assert message in str(blocked.value.__cause__)
            finally:
                ledger.load_reservation = load_reservation
                await other.aclose()
            # Nothing was taken as settled: the stage is still in flight, and
            # the step's own release is the reservation's only settlement.
            assert await stores.session_store.load_active_model_completion_stage(_SESSION)
            await _assert_released_once(stores, reason=_STEP_CANCEL_REASON)
            assert provider.calls == 0
        finally:
            await stores.close()

    asyncio.run(scenario())


def test_a_written_stage_whose_reservation_expired_is_released_once_and_resumes():
    """The TTL reaper released the cut step's reservation before recovery ran.

    An expired release is the ledger's own replayable release; recovery takes it
    as before this change.
    """

    async def scenario():
        now = [datetime.now(UTC)]
        ledger = InMemoryBudgetLedger(clock=lambda: now[0], reservation_ttl_seconds=3600)
        stores = SimpleNamespace(session_store=InMemorySessionStore(), budget_ledger=ledger)
        provider = _Provider()
        app = _app(stores, provider, budget_ledger=ledger)
        store = stores.session_store
        prepare = store._prepare_model_completion_stage_atomic
        written = asyncio.Event()

        async def commit_then_cut(prepared):
            if written.is_set():
                return await prepare(prepared)
            result = await prepare(prepared)
            written.set()
            await asyncio.Event().wait()
            return result

        store._prepare_model_completion_stage_atomic = commit_then_cut
        release = ledger.release

        async def unavailable(**kwargs):
            raise ConnectionError("ledger unavailable")

        # Neither the step nor its finalization reaches the ledger.
        ledger.release = unavailable
        restore = _keep_stages_in_flight(stores)
        try:
            run = asyncio.create_task(_run(app, "answer once"))
            await asyncio.wait_for(written.wait(), 10)
            run.cancel()
            await asyncio.wait({run}, timeout=30)
        finally:
            await app.aclose()
            ledger.release = release
            restore()
        (record,) = await _first_turn_reservations(stores)
        assert record.status == "active"
        assert await store.load_active_model_completion_stage(_SESSION) is not None
        # Past the TTL, the next reservation on the limit reaps it.
        now[0] += timedelta(hours=2)
        await ledger.reserve(
            limit=_limit("app"),
            session_id="another-session",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
            model_attempt_identity=new_model_step_identity().new_attempt(),
        )
        (record,) = await _first_turn_reservations(stores)
        assert record.status == "released"
        assert record.reason.startswith("Reservation expired")
        await _assert_resumes(stores, provider, budget_ledger=ledger)
        await _assert_released_once(stores, reason=record.reason)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("cut", "outcome"),
    [("before_write", SessionStatus.COMPLETED), ("after_commit", SessionStatus.INTERRUPTED)],
)
def test_a_fallback_retry_cut_around_its_stage_write_recovers(cut, outcome):
    async def scenario():
        store = InMemorySessionStore()
        session_id = f"fallback-cut-{cut}"
        provider = _OfflineOperationProvider(ProviderOperationStatus.UNAVAILABLE)
        app, request = await _prepare_explicit_fallback_resolution(
            store,
            session_id=session_id,
            provider=provider,
            recovery_context={"max_steps": 2},
        )
        provider.adapter.start_events = (
            ModelStreamEvent.text_delta("recovered"),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        )
        prepare = store._prepare_model_completion_stage_atomic
        reached = asyncio.Event()
        preparations = 0

        async def cut_prepare(prepared):
            nonlocal preparations
            preparations += 1
            if preparations > 1:
                return await prepare(prepared)
            if cut == "after_commit":
                await prepare(prepared)
            reached.set()
            await asyncio.Event().wait()

        store._prepare_model_completion_stage_atomic = cut_prepare

        async def drain() -> None:
            async for _ in app.resolve_provider_operation(request):
                pass

        resolution = asyncio.create_task(drain())
        await asyncio.wait_for(reached.wait(), 10)
        resolution.cancel()
        await asyncio.wait({resolution}, timeout=30)
        assert resolution.cancelled()
        for _ in range(2):
            await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=session_id, inactive_for_seconds=0)
            )
        assert (await store.load(session_id)).status is outcome
        assert await store.load_active_model_completion_stage(session_id) is None
        assert provider.adapter.start_calls == (1 if outcome is SessionStatus.COMPLETED else 0)

    asyncio.run(scenario())


def test_an_uncut_step_writes_and_charges_what_it_did_before(tmp_path, database_url):
    async def scenario():
        stores = _stores(tmp_path, database_url)
        provider = _Provider()
        app = _app(stores, provider)
        prepared: list[str] = []
        prepare = stores.session_store._prepare_model_completion_stage_atomic

        async def counted_prepare(request):
            prepared.append(request.request.stage_id)
            return await prepare(request)

        async def no_abandonment(request):
            raise AssertionError("An uncut step abandons nothing.")

        stores.session_store._prepare_model_completion_stage_atomic = counted_prepare
        stores.session_store._abandon_model_completion_stage_atomic = no_abandonment
        try:
            await _run(app, "answer once")
            assert provider.calls == 1
            assert len(prepared) == 1
            (record,) = await stores.budget_ledger._scan_reservation_records(session_id=_SESSION)
            assert record.status == "reconciled"
            assert record.actual_amount == _TRUE_USAGE
            assert record.dispatch_id == prepared[0]
            events = await stores.session_store.load_events(_SESSION)
            assert [event.type for event in events] == _UNCUT_EVENT_TYPES
        finally:
            await app.aclose()
            await stores.close()

    asyncio.run(scenario())


_UNCUT_EVENT_TYPES = [
    EventType.INTERACTION_STARTED,
    EventType.SESSION_STARTED,
    EventType.BUDGET_CHECKED,
    EventType.TOOL_EXPOSURE_RECORDED,
    EventType.BUDGET_RESERVED,
    EventType.REQUEST_FOOTPRINT_RECORDED,
    EventType.MODEL_STARTED,
    EventType.MODEL_TEXT_DELTA,
    EventType.MODEL_COMPLETED,
    EventType.BUDGET_RECONCILED,
    EventType.BUDGET_CHECKED,
    EventType.INTERACTION_COMPLETED,
    EventType.TURN_COMPLETED,
    EventType.SESSION_COMPLETED,
]

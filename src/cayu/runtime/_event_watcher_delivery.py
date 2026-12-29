"""Watcher batch dispatch, renewable delivery supervision and retained cleanup."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, TypeVar

from cayu._task_wait import LateFailures, await_shielded_task_outcome, wait_until_idle
from cayu.observability.watchers import (
    EVENT_WATCHER_QUERY_PAGE_LIMIT,
    SETTLED_DELIVERY_STATUSES,
    EventWatcher,
    EventWatcherClaim,
    EventWatcherContext,
    EventWatcherDelivery,
    EventWatcherDeliveryStatus,
    EventWatcherLeaseLost,
    EventWatcherRunResult,
    EventWatcherSettleReason,
    EventWatcherState,
    EventWatcherStore,
    copy_event_watcher_claim,
    copy_event_watcher_delivery,
    event_query_after_cursor,
    event_watcher_error_payload,
    event_watcher_query,
    run_event_watcher_handler,
    with_event_watcher_query,
)
from cayu.resource_access import current_data_bounds
from cayu.runtime._durable_worker_loop import run_durable_lease_heartbeat
from cayu.runtime._event_projection import public_event_id
from cayu.runtime.application_lifecycle import ApplicationAdmission, _retain_release_for_cleanup
from cayu.sessions._access_rules import _query_bounds
from cayu.sessions.event_queries import EventOrder, EventQuery, copy_event_query
from cayu.sessions.records import EventRecord
from cayu.sessions.store import SessionStore
from cayu.vaults import SecretRedactor

_T = TypeVar("_T")

# A delivery that ended so could not record its outcome durably.
_UNSETTLED_DELIVERY = frozenset(
    {EventWatcherDeliveryStatus.PUBLICATION_FAILED, EventWatcherDeliveryStatus.LEASE_LOST}
)


class EventWatcherSupervisor:
    """Retain handler ownership even when the caller stops waiting for cleanup."""

    def __init__(self, admission: ApplicationAdmission | None = None) -> None:
        self._admission = admission
        self._active: dict[str, asyncio.Task[None]] = {}
        self._store_tasks: set[asyncio.Future[Any]] = set()
        self._late_failures = LateFailures("An event watcher delivery")

    def active(self, watcher_name: str) -> bool:
        task = self._active.get(watcher_name)
        return task is not None and not task.done()

    def _running(self) -> set[asyncio.Future[Any]]:
        return {
            *(task for task in self._active.values() if not task.done()),
            *(task for task in self._store_tasks if not task.done()),
        }

    @property
    def pending(self) -> bool:
        """Whether delivery work still runs, or failed without being reported."""

        return self._late_failures.pending or bool(self._running())

    def record_undelivered(self, deliveries: Iterable[EventWatcherDelivery]) -> None:
        """Record outcomes a cancelled caller collected but never received."""

        for delivery in deliveries:
            if delivery.status in _UNSETTLED_DELIVERY:
                self._late_failures.record(delivery.status.value)

    def _record_unobserved_outcome(self, done: asyncio.Future[EventWatcherDelivery]) -> None:
        # Its caller left, so nobody else sees whether the delivery settled.
        if done.cancelled():
            return
        error = done.exception()
        if error is not None:
            self._late_failures.record(type(error).__qualname__)
        elif done.result().status in _UNSETTLED_DELIVERY:
            self._late_failures.record(done.result().status.value)

    async def drain(self, *, timeout_s: float) -> bool:
        """Wait up to ``timeout_s`` for deliveries to finish, without cancelling them.

        A delivery whose caller was cancelled keeps renewing its lease until its
        handler settles, then publishes its outcome; a synchronous handler runs
        until it returns. Returns False if any work is still running, and raises,
        once, for a delivery whose caller left and whose outcome was not recorded.
        """

        idle = await wait_until_idle(self._running, timeout_s=timeout_s)
        self._late_failures.raise_once()
        return idle

    async def store_call(self, work: Awaitable[_T]) -> _T:
        # Discovery/admission may initialize a database connection before any
        # lease exists. In-lease renewal/publication use the tighter deadline.
        return await self._bounded(work, timeout_s=30.0)

    async def _bounded(self, work: Awaitable[_T], *, timeout_s: float) -> _T:
        task = asyncio.ensure_future(work)
        self._store_tasks.add(task)

        def finished(done: asyncio.Future[Any]) -> None:
            self._store_tasks.discard(done)
            if not done.cancelled():
                done.exception()

        task.add_done_callback(finished)
        try:
            done, _ = await asyncio.wait({task}, timeout=max(0, timeout_s))
            if task not in done:
                task.cancel()
                raise TimeoutError(
                    "Event watcher store operation exceeded its lease-safe deadline."
                )
            try:
                return task.result()
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is None or not current.cancelling():
                    raise RuntimeError("Event watcher store operation cancelled itself.") from None
                raise
        except BaseException:
            if not task.done():
                task.cancel()
                self._retain_until_settled(task)
            raise

    def _retain_until_settled(self, task: asyncio.Future[Any]) -> None:
        # Timing out ends the caller's wait. A store may still commit
        # after cancellation, so keep its ticket through actual completion.
        if self._admission is None or self._admission.release_admission is None:
            return

        async def settle() -> None:
            await asyncio.wait({task})

        retained = asyncio.create_task(_retain_release_for_cleanup(self, settle()))
        self._store_tasks.add(retained)
        retained.add_done_callback(self._consume_retained)

    async def run(
        self,
        *,
        watcher: EventWatcher,
        store: EventWatcherStore,
        claim: EventWatcherClaim,
        context: EventWatcherContext,
        cursor_sequence: int,
        redactor: SecretRedactor,
    ) -> EventWatcherDelivery:
        if self.active(watcher.name):
            raise EventWatcherLeaseLost("A previous watcher handler has not finished cleanup.")
        result: asyncio.Future[EventWatcherDelivery] = asyncio.get_running_loop().create_future()
        cancel = asyncio.Event()
        # The caller may leave before a synchronous watcher settles. Keep
        # its release ticket through the last heartbeat and publication.
        worker = asyncio.create_task(
            _retain_release_for_cleanup(
                self,
                self._drive(
                    watcher=watcher,
                    store=store,
                    claim=claim,
                    context=context,
                    cursor_sequence=cursor_sequence,
                    redactor=redactor,
                    result=result,
                    cancel=cancel,
                ),
            )
        )
        self._active[watcher.name] = worker

        def finished(task: asyncio.Task[None]) -> None:
            if self._active.get(watcher.name) is task:
                del self._active[watcher.name]
            if not task.cancelled():
                error = task.exception()
                if error is not None and not result.done():
                    result.set_exception(error)
            elif not result.done():
                result.cancel()

        worker.add_done_callback(finished)
        try:
            return await asyncio.shield(result)
        except asyncio.CancelledError:
            cancel.set()
            # The worker retains renewal until cooperative cancellation or a
            # synchronous callback actually settles. No caller wait is unbounded.
            result.add_done_callback(self._record_unobserved_outcome)
            raise

    async def _drive(
        self,
        *,
        watcher: EventWatcher,
        store: EventWatcherStore,
        claim: EventWatcherClaim,
        context: EventWatcherContext,
        cursor_sequence: int,
        redactor: SecretRedactor,
        result: asyncio.Future[EventWatcherDelivery],
        cancel: asyncio.Event,
    ) -> None:
        loop = asyncio.get_running_loop()
        operation_timeout = min(30.0, watcher.lease_seconds / 3)
        deadline = loop.time() + watcher.lease_seconds
        stop = asyncio.Event()
        handler: asyncio.Task[None] | None = None
        heartbeat: asyncio.Task[None] | None = None
        cancellation: asyncio.Task[bool] | None = None

        def fail(error: Exception, status: EventWatcherDeliveryStatus) -> None:
            if not result.done():
                result.set_result(
                    EventWatcherDelivery(
                        watcher_name=claim.watcher_name,
                        event_id=claim.event_id,
                        event_sequence=claim.event_sequence,
                        attempt=claim.attempt,
                        status=status,
                        cursor_sequence=cursor_sequence,
                        error=redactor.redact_text_bounded(
                            event_watcher_error_payload(error, redactor=redactor), max_bytes=4096
                        ),
                    )
                )

        async def renew() -> None:
            nonlocal claim, deadline
            started = loop.time()
            try:
                renewed = copy_event_watcher_claim(
                    await self._bounded(
                        store.renew_claim(claim, lease_seconds=watcher.lease_seconds),
                        timeout_s=min(operation_timeout, max(0, deadline - started)),
                    )
                )
            except Exception as error:
                raise EventWatcherLeaseLost(
                    "Event watcher lease renewal could not prove ownership."
                ) from error
            if renewed.model_dump(exclude={"lease_expires_at"}) != claim.model_dump(
                exclude={"lease_expires_at"}
            ):
                raise EventWatcherLeaseLost("Event watcher renewal returned another claim.")
            claim = renewed
            deadline = started + watcher.lease_seconds

        try:
            # Required even for custom stores, before invoking trusted callbacks.
            await renew()
            if cancel.is_set():
                result.cancel()
                return
            heartbeat = asyncio.create_task(
                run_durable_lease_heartbeat(
                    renew,
                    lease_seconds=watcher.lease_seconds,
                    stop=stop,
                    stopped_outcome=None,
                    lease_deadline=lambda: deadline,
                    deadline_failure=lambda: EventWatcherLeaseLost(
                        "Event watcher lease renewal expired."
                    ),
                    clock=loop.time,
                )
            )
            handler = asyncio.create_task(run_event_watcher_handler(watcher, context))
            cancellation = asyncio.create_task(cancel.wait())
            waiting: set[asyncio.Task[Any]] = {handler, heartbeat, cancellation}
            while not handler.done():
                done, _ = await asyncio.wait(waiting, return_when=asyncio.FIRST_COMPLETED)
                if cancellation in done:
                    handler.cancel()
                    waiting.discard(cancellation)
                if heartbeat in done:
                    try:
                        heartbeat.result()
                    except asyncio.CancelledError:
                        raise EventWatcherLeaseLost(
                            "Event watcher heartbeat cancelled itself."
                        ) from None
                    raise EventWatcherLeaseLost(
                        "Event watcher heartbeat stopped before handler settlement."
                    )
            # A concurrent renewal failure is authoritative even if the handler
            # completed at the same scheduler boundary.
            stop.set()
            await self._bounded(heartbeat, timeout_s=operation_timeout)
            handler_error: str | None = None
            try:
                handler.result()
            except asyncio.CancelledError:
                handler_error = "Event watcher handler was cancelled."
            except Exception as error:
                handler_error = redactor.redact_text_bounded(
                    event_watcher_error_payload(error, redactor=redactor), max_bytes=4096
                )
            if cancel.is_set():
                handler_error = "Event watcher caller cancelled delivery."
            await renew()
            # Publish under a freshly proven lease. Exact receipts make a single
            # retry safe when the first acknowledgement was lost after commit.
            for attempt in range(2):
                try:
                    publication = (
                        store.mark_success(claim)
                        if handler_error is None
                        else store.mark_failure(
                            claim, error=handler_error, max_attempts=watcher.max_attempts
                        )
                    )
                    delivery = copy_event_watcher_delivery(
                        await self._bounded(
                            publication,
                            timeout_s=min(operation_timeout, max(0, deadline - loop.time())),
                        )
                    )
                    if (
                        delivery.watcher_name,
                        delivery.event_id,
                        delivery.event_sequence,
                        delivery.attempt,
                    ) != (claim.watcher_name, claim.event_id, claim.event_sequence, claim.attempt):
                        raise ValueError("Event watcher publication returned another delivery.")
                    terminal = delivery.status in SETTLED_DELIVERY_STATUSES
                    if (
                        not (terminal or delivery.status is EventWatcherDeliveryStatus.FAILED)
                        or (terminal and delivery.cursor_sequence != claim.event_sequence)
                        or (not terminal and delivery.cursor_sequence != cursor_sequence)
                    ):
                        raise ValueError(
                            "Event watcher publication returned an invalid settlement."
                        )
                    if not result.done():
                        result.set_result(delivery)
                    return
                except EventWatcherLeaseLost:
                    raise
                except Exception:
                    if attempt or loop.time() >= deadline:
                        raise
        except EventWatcherLeaseLost as error:
            fail(error, EventWatcherDeliveryStatus.LEASE_LOST)
        except Exception as error:
            fail(error, EventWatcherDeliveryStatus.PUBLICATION_FAILED)
        finally:
            stop.set()
            if cancellation is not None:
                cancellation.cancel()
            if heartbeat is not None and not heartbeat.done():
                heartbeat.cancel()
                self._store_tasks.add(heartbeat)
                heartbeat.add_done_callback(self._consume_retained)
                self._retain_until_settled(heartbeat)
            if handler is not None and not handler.done():
                handler.cancel()
                # This worker stays registered while cancellation-opaque app code
                # drains, fencing another local invocation of the same watcher.
                await await_shielded_task_outcome(handler)

    def _consume_retained(self, task: asyncio.Future[Any]) -> None:
        self._store_tasks.discard(task)
        if not task.cancelled():
            task.exception()


async def dispatch_event_watchers(
    watchers: Iterable[EventWatcher],
    *,
    limit: int,
    get_session_store: Callable[[], SessionStore],
    get_watcher_store: Callable[[], EventWatcherStore],
    supervisor: EventWatcherSupervisor,
    redactor: SecretRedactor,
    project_record: Callable[[EventRecord], EventRecord],
) -> list[EventWatcherRunResult]:
    """Deliver an ordered batch through the existing renewable-lease supervisor.

    Store resolvers retain lookup timing across awaits. Projection changes only
    the handler's view; durable claims retain the original event identity.
    The supplied supervisor retains cancelled work for its caller to drain.
    """
    watcher_list = validate_event_watchers(watchers, redactor=redactor)
    if type(limit) is not int or limit < 1:
        raise ValueError("limit must be an integer greater than or equal to 1.")
    undelivered: list[EventWatcherDelivery] = []
    try:
        remaining = limit
        results: list[EventWatcherRunResult] = []
        # All of them before the first event, also those that ``limit`` leaves out, so that
        # retention keeps their events. A watcher that failed here reads no events.
        known: dict[str, EventWatcherState | Exception] = {}
        # Also one that another call here is delivering for: every pass registers its query.
        for watcher in watcher_list:
            try:
                known[watcher.name] = await _registered_state(
                    watcher, store=get_watcher_store(), supervisor=supervisor
                )
            except Exception as error:
                known[watcher.name] = error
        for watcher in watcher_list:
            deliveries: list[EventWatcherDelivery] = []
            blocked_by_active_lease = False
            watcher_error: str | None = None
            try:
                while remaining > 0 and len(deliveries) < watcher.batch_size:
                    if supervisor.active(watcher.name):
                        blocked_by_active_lease = True
                        break
                    page_limit = min(
                        remaining,
                        watcher.batch_size - len(deliveries),
                        EVENT_WATCHER_QUERY_PAGE_LIMIT,
                    )
                    first = known.pop(watcher.name, None)
                    if isinstance(first, Exception):
                        raise first
                    if first is not None and not undelivered:
                        state = first
                    else:  # A handler may have run for long since the first read.
                        state = await _registered_state(
                            watcher, store=get_watcher_store(), supervisor=supervisor
                        )
                    records, stranded, releases = await _read_waiting_events(
                        watcher,
                        state,
                        limit=page_limit,
                        get_session_store=get_session_store,
                        supervisor=supervisor,
                    )
                    if stranded is not None:
                        # It can't be delivered here, and no later event could go before it.
                        move_cursor = stranded.reason == "query changed" and (
                            await _nothing_waits_before(
                                watcher,
                                state.cursor_sequence,
                                stranded.sequence,
                                get_session_store(),
                                supervisor,
                            )
                        )
                        settled = await supervisor.store_call(
                            get_watcher_store().settle_pending_event(
                                watcher.name,
                                event_id=stranded.event_id,
                                event_sequence=stranded.sequence,
                                reason=stranded.reason,
                                move_cursor=move_cursor,
                                untouched_seconds=watcher.lease_seconds
                                if stranded.wanted_elsewhere
                                else 0,
                            ),
                        )
                        if settled is None:
                            refreshed = await supervisor.store_call(
                                get_watcher_store().load_state(watcher.name),
                            )
                            if refreshed.pending_event_sequence != stranded.sequence:
                                continue
                            blocked_by_active_lease = True
                            break
                        _require_dead_letter(
                            settled,
                            watcher.name,
                            stranded.event_id,
                            stranded.sequence,
                        )
                        deliveries.append(_public_delivery(settled))
                        undelivered.append(deliveries[-1])
                        remaining -= 1
                        continue
                    if not records:
                        break
                    stop_watcher = forgotten = False
                    for record in records:
                        outcome = await supervisor.store_call(
                            get_watcher_store().claim_event(
                                watcher_name=watcher.name,
                                record=record,
                                lease_seconds=watcher.lease_seconds,
                                max_attempts=watcher.max_attempts,
                                read_after=state.cursor_sequence,
                                releases=releases,
                            ),
                        )
                        if outcome is None:
                            refreshed = await supervisor.store_call(
                                get_watcher_store().load_state(watcher.name),
                            )
                            if refreshed.cursor_sequence >= record.sequence:
                                state = refreshed
                                continue
                            if refreshed.cursor_sequence < state.cursor_sequence:
                                # Forgotten since the events were read: from the first again.
                                forgotten = True
                                break
                            blocked_by_active_lease = True
                            stop_watcher = True
                            break
                        if (
                            outcome.watcher_name != watcher.name
                            or outcome.event_id != record.event.id
                            or outcome.event_sequence != record.sequence
                        ):
                            raise ValueError("Watcher store returned authority for another event.")
                        if isinstance(outcome, EventWatcherDelivery):
                            _require_dead_letter(
                                outcome,
                                watcher.name,
                                record.event.id,
                                record.sequence,
                                cursor=record.sequence,
                            )
                            delivery = outcome
                        elif isinstance(outcome, EventWatcherClaim):
                            if outcome.attempt > watcher.max_attempts:
                                raise ValueError(
                                    "Watcher claim exceeds the configured attempt limit."
                                )
                            delivery = await supervisor.run(
                                watcher=watcher,
                                store=get_watcher_store(),
                                claim=outcome,
                                context=EventWatcherContext(
                                    watcher_name=watcher.name,
                                    record=project_record(record),
                                    attempt=outcome.attempt,
                                ),
                                cursor_sequence=state.cursor_sequence,
                                redactor=redactor,
                            )
                        else:
                            raise TypeError("Watcher store returned an invalid claim result.")
                        deliveries.append(_public_delivery(delivery))
                        undelivered.append(deliveries[-1])
                        remaining -= 1
                        if delivery.status not in SETTLED_DELIVERY_STATUSES:
                            stop_watcher = True
                            break
                        state = state.model_copy(
                            update={"cursor_sequence": delivery.cursor_sequence}
                        )
                        if remaining <= 0 or len(deliveries) >= watcher.batch_size:
                            stop_watcher = True
                            break
                    if forgotten:
                        continue
                    if stop_watcher or len(records) < page_limit:
                        break
            except Exception as error:
                watcher_error = redactor.redact_text_bounded(
                    event_watcher_error_payload(error, redactor=redactor),
                    max_bytes=4096,
                )
            results.append(
                EventWatcherRunResult(
                    watcher_name=watcher.name,
                    deliveries=deliveries,
                    blocked_by_active_lease=blocked_by_active_lease,
                    error=watcher_error,
                )
            )
        return results
    except BaseException:
        # The caller never receives these results, so shutdown must report
        # any whose outcome could not be recorded. The delivery running
        # when this call ended is not among them; it reports itself.
        supervisor.record_undelivered(undelivered)
        raise


async def _registered_state(
    watcher: EventWatcher, *, store: EventWatcherStore, supervisor: EventWatcherSupervisor
) -> EventWatcherState:
    """The watcher's state, once storage retention in any process knows what it waits for.

    Reading events comes after this. The state says whether the store knows the query, so
    it is written only when it isn't there: at the first pass, or after a person dropped it.
    """
    state = await supervisor.store_call(store.load_state(watcher.name))
    now = datetime.now(UTC)
    if with_event_watcher_query(state.queries, watcher.query, now=now) is not None:
        await supervisor.store_call(store.register_watcher(watcher.name, watcher.query))
    return state


def _public_delivery(delivery: EventWatcherDelivery) -> EventWatcherDelivery:
    return delivery.model_copy(
        update={"event_id": public_event_id(delivery.event_sequence)}, deep=True
    )


def _require_dead_letter(
    delivery: EventWatcherDelivery,
    watcher_name: str,
    event_id: str,
    sequence: int,
    *,
    cursor: int | None = None,
) -> None:
    if (
        delivery.watcher_name != watcher_name
        or delivery.event_id != event_id
        or delivery.event_sequence != sequence
        or delivery.status is not EventWatcherDeliveryStatus.DEAD_LETTERED
        or (cursor is not None and delivery.cursor_sequence != cursor)
    ):
        raise ValueError("Watcher claim returned a non-dead-letter delivery.")


@dataclass(frozen=True)
class _StrandedEvent:
    """A pending event that this watcher can't deliver any more."""

    event_id: str
    sequence: int
    reason: EventWatcherSettleReason
    #: Another version's registered query matches it, so that version may be retrying it.
    wanted_elsewhere: bool = False


async def _read_waiting_events(
    watcher: EventWatcher,
    state: EventWatcherState,
    *,
    limit: int,
    get_session_store: Callable[[], SessionStore],
    supervisor: EventWatcherSupervisor,
) -> tuple[list[EventRecord], _StrandedEvent | None, int | None]:
    """The watcher's first matching events after the cursor, its pending event when that
    can't be delivered any more, and the pending event's sequence when it can, but not before
    the first event found.

    Only a pending event that isn't the first one found costs reads of its own.
    """
    before = watcher.query.before_sequence
    if before is not None and state.cursor_sequence >= before:
        return [], None, None
    query = event_query_after_cursor(watcher.query, state.cursor_sequence, limit=limit)
    records = await supervisor.store_call(get_session_store().query_events(query))
    event_id, sequence = state.pending_event_id, state.pending_event_sequence
    if (
        event_id is None
        or sequence is None
        # A pass that ends before the event leaves it to one that reaches it.
        or (before is not None and sequence >= before)
        or (records and (records[0].event.id, records[0].sequence) == (event_id, sequence))
        # This caller can't see every session, so an event it doesn't find may well exist.
        or _query_bounds.get() is not None
        or await current_data_bounds() is not None
    ):
        return records, None, None

    async def could_read(query: EventQuery) -> bool:
        return await _could_read(query, sequence, get_session_store(), supervisor)

    try:
        # Sequences are never used twice, so one that isn't there was deleted.
        if not await could_read(EventQuery()):
            return records, _StrandedEvent(event_id, sequence, "deleted"), None
        # This call's window is a question of its own: an event outside of it waits for a
        # call that looks further, whatever the query matches.
        until = watcher.query.until
        if until is not None and not await could_read(EventQuery(until=until)):
            return records, None, None
        if await could_read(watcher.query):
            return records, None, sequence
        # One marked to be forgotten counts too: its version may still run.
        wanted = state.queries is None
        for known in state.queries or ():
            if wanted:
                break
            registered = event_watcher_query(known)
            wanted = registered is None or await could_read(registered)
    except NotImplementedError:  # Optional in a custom store: whether it exists isn't known.
        return records, None, None
    return records, _StrandedEvent(event_id, sequence, "query changed", wanted), None


async def _could_read(
    query: EventQuery,
    sequence: int,
    store: SessionStore,
    supervisor: EventWatcherSupervisor,
) -> bool:
    """Whether this query, with every bound it has, matches the event ``sequence``."""
    after, before = query.after_sequence, query.before_sequence
    if (after is not None and sequence <= after) or (before is not None and sequence >= before):
        return False
    # ``query_events`` could miss the event: across sessions it holds back what comes
    # after a write that is still open, and a watcher of one session reads past that.
    exact = copy_event_query(
        query,
        update={"after_sequence": sequence - 1, "before_sequence": sequence + 1, "limit": 1},
    )
    return await supervisor.store_call(store.event_exists(exact))


async def _nothing_waits_before(
    watcher: EventWatcher,
    cursor: int,
    sequence: int,
    store: SessionStore,
    supervisor: EventWatcherSupervisor,
) -> bool:
    """Whether the watcher can't miss an event when its cursor moves to ``sequence``."""
    # Read across sessions, the event is held back while a write before it is still open.
    # Asked first, so that such a write can't end between the two reads.
    exact = EventQuery(after_sequence=sequence - 1, before_sequence=sequence + 1, limit=1)
    if not await supervisor.store_call(store.query_events(exact)):
        return False
    earlier = copy_event_query(
        watcher.query,
        update={
            "after_sequence": cursor,
            "before_sequence": sequence,
            "until": None,
            "limit": 1,
        },
    )
    return not await supervisor.store_call(store.query_events(earlier))


async def register_event_watchers(
    watchers: Iterable[EventWatcher],
    *,
    store: EventWatcherStore,
    supervisor: EventWatcherSupervisor,
    redactor: SecretRedactor,
) -> None:
    """Register the watchers whose query the store doesn't know, without running them."""
    for watcher in validate_event_watchers(watchers, redactor=redactor):
        await _registered_state(watcher, store=store, supervisor=supervisor)


async def next_event_watcher_sequence(
    watcher: EventWatcher,
    *,
    get_session_store: Callable[[], SessionStore],
    get_watcher_store: Callable[[], EventWatcherStore],
    supervisor: EventWatcherSupervisor,
) -> int | None:
    """The first event after the watcher's cursor, or None when a read found none.

    It can be one that a live claim holds, or a pending one that can't be delivered
    any more: only a delivery pass tells.
    """
    state = await _registered_state(watcher, store=get_watcher_store(), supervisor=supervisor)
    records, stranded, _ = await _read_waiting_events(
        watcher, state, limit=1, get_session_store=get_session_store, supervisor=supervisor
    )
    if stranded is not None:
        return stranded.sequence
    return records[0].sequence if records else None


async def newest_event_sequence(
    get_session_store: Callable[[], SessionStore], supervisor: EventWatcherSupervisor
) -> int:
    records = await supervisor.store_call(
        get_session_store().query_events(EventQuery(limit=1, order_by=EventOrder.SEQUENCE_DESC))
    )
    return records[0].sequence if records else 0


def validate_event_watchers(
    watchers: Iterable[EventWatcher], *, redactor: SecretRedactor
) -> tuple[EventWatcher, ...]:
    if isinstance(watchers, str | bytes):
        raise TypeError("watchers must be an iterable of EventWatcher instances.")
    try:
        watcher_list = list(watchers)
    except TypeError as exc:
        raise TypeError("watchers must be an iterable of EventWatcher instances.") from exc
    names: set[str] = set()
    for watcher in watcher_list:
        if type(watcher) is not EventWatcher:
            raise TypeError("watchers must contain EventWatcher instances.")
        if watcher.name in names:
            raise ValueError("Duplicate event watcher name.")
        names.add(watcher.name)
    for watcher in watcher_list:
        if redactor.redact_text(watcher.name) != watcher.name:
            raise ValueError(
                "Event watcher name contains a workload secret and cannot be used as durable watcher authority."
            )
        query = watcher.query.model_dump(mode="json")
        if redactor.redact_json(query) != query:
            raise ValueError(
                "Event watcher query contains a workload secret and cannot be stored with the watcher."
            )
    return tuple(watcher_list)

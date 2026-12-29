"""Keep the cancellations that a handler's owners send from getting lost in a run.

An owner (a task worker, a handler time limit) cancels a handler's task once. Its request
stays open until one of these settles it:

- the run it arrived in raises it, into the handler;
- the time limit that sent it takes it back, as its block ends.

A run that ends without raising it gives it back: the task is cancelled again. That is a
new delivery of the same request, so the runs that saw the earlier one leave it alone, and
a run around the one that ended can lose it, and give it back, in turn.

Each open request also counts once in ``Task.cancelling()``. An enclosing
``asyncio.timeout`` takes its own away and decides by the rest whether someone else asked
too. Several requests given back together still raise only one ``CancelledError``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from functools import wraps
from types import TracebackType
from typing import Any
from weakref import WeakKeyDictionary, ref

from cayu._exception_groups import exception_group_children, exception_tree_contains


class OwnerRequest:
    """One owner's cancellation of a task."""

    __slots__ = ("taken_back",)

    def __init__(self) -> None:
        self.taken_back = False


class _Delivery:
    """One arrival of a request in its task."""

    __slots__ = ("given_back", "request")

    def __init__(self, request: OwnerRequest) -> None:
        self.request = request
        self.given_back = False

    @property
    def open(self) -> bool:
        return not self.given_back and not self.request.taken_back


_DELIVERIES: WeakKeyDictionary[asyncio.Future[Any], tuple[_Delivery, ...]] = WeakKeyDictionary()


def _deliveries(task: asyncio.Future[Any] | None) -> tuple[_Delivery, ...]:
    return () if task is None else _DELIVERIES.get(task, ())


def _deliver(task: asyncio.Future[Any], *requests: OwnerRequest) -> None:
    earlier = (delivery for delivery in _deliveries(task) if delivery.open)
    _DELIVERIES[task] = (*earlier, *map(_Delivery, requests))


def note_owner_cancellation(task: asyncio.Future[Any]) -> OwnerRequest:
    """Note that its owner cancels ``task``, in the same turn as the cancellation."""

    request = OwnerRequest()
    _deliver(task, request)
    return request


def cancel_owned_task(task: asyncio.Future[Any]) -> bool:
    """Cancel a handler's ``task`` as its owner, which does so only once."""

    if not task.cancel():
        return False
    note_owner_cancellation(task)
    return True


_UNSET: Any = object()


@dataclass(slots=True)
class _StopCancel:
    active: bool = True
    consumed: bool = False


@dataclass(slots=True)
class _TaskCancelState:
    delta: int = 0
    active_signed: int = 0
    stop_cancels: list[_StopCancel] = field(default_factory=list)
    consumed_stop_cancels: list[_StopCancel] = field(default_factory=list)
    cross_task_seq: int = 0
    cancel_interaction_seq: int = 0
    has_cancel_msg: bool = False
    cancel_msg: Any = None


_TASK_STATES: WeakKeyDictionary[asyncio.Future[Any], _TaskCancelState] = WeakKeyDictionary()


def _state(task: asyncio.Future[Any]) -> _TaskCancelState:
    state = _TASK_STATES.get(task)
    if state is None:
        state = _TaskCancelState()
        _TASK_STATES[task] = state
    return state


def _prune(task: asyncio.Future[Any], state: _TaskCancelState) -> None:
    if state.delta - state.active_signed >= 0 and state.has_cancel_msg:
        state.has_cancel_msg = False
        state.cancel_msg = None
    if (
        state.delta == 0
        and state.active_signed == 0
        and not state.stop_cancels
        and not state.consumed_stop_cancels
        and state.cross_task_seq == 0
        and state.cancel_interaction_seq == 0
    ):
        _TASK_STATES.pop(task, None)


def _cross_task_seq(task: asyncio.Future[Any] | None) -> int:
    state = None if task is None else _TASK_STATES.get(task)
    return 0 if state is None else state.cross_task_seq


def _cancel_interaction_seq(task: asyncio.Future[Any] | None) -> int:
    state = None if task is None else _TASK_STATES.get(task)
    return 0 if state is None else state.cancel_interaction_seq


def _has_pending_cancel(task: asyncio.Future[Any]) -> bool:
    return getattr(task, "_must_cancel", False) is True


def has_pending_external_cancel(
    task: asyncio.Task[Any] | None,
    *,
    stale_at: int | None = None,
) -> bool:
    """Return whether ``task`` has an undelivered non-stop, non-signed, non-stale cancel."""

    if task is None or active_signed_count(task) > 0 or effective_cancelling(task) <= 0:
        return False
    if not _has_pending_cancel(task):
        return False
    return stale_at is None or task.cancelling() != stale_at


def cancellation_delta(task: asyncio.Future[Any] | None) -> int:
    state = None if task is None else _TASK_STATES.get(task)
    return 0 if state is None else state.delta


def active_signed_count(task: asyncio.Future[Any] | None) -> int:
    state = None if task is None else _TASK_STATES.get(task)
    return 0 if state is None else state.active_signed


def effective_cancelling(task: asyncio.Task[Any] | None) -> int:
    if task is None:
        return 0
    state = _TASK_STATES.get(task)
    return task.cancelling() - (0 if state is None else len(state.stop_cancels))


def adjust_active_signed(task: asyncio.Future[Any], change: int) -> None:
    state = _state(task) if change > 0 else _TASK_STATES.get(task)
    if state is not None:
        state.active_signed = max(state.active_signed + change, 0)
        _prune(task, state)


def internal_cancel(
    task: asyncio.Future[Any],
    msg: Any = _UNSET,
    *,
    signed: bool = False,
) -> bool:
    """Cancel ``task`` on behalf of internal accounting and update its orthogonal bucket."""

    cancelled = task.cancel() if msg is _UNSET else task.cancel(msg)
    if cancelled:
        state = _state(task)
        if signed:
            state.delta += 1
            state.active_signed += 1
        elif state.delta - state.active_signed < 0:
            state.delta += 1
        elif state.consumed_stop_cancels:
            token = state.consumed_stop_cancels.pop()
            token.consumed = False
            state.stop_cancels.append(token)
        else:
            state.delta += 1
        _prune(task, state)
    return cancelled


def internal_uncancel(
    task: asyncio.Task[Any],
    *,
    cancellation: asyncio.CancelledError | None = None,
    signed: bool = False,
    consume_stop: bool = True,
) -> int:
    """Uncancel ``task`` once on behalf of internal accounting without mixing stop cancels into ``delta``."""

    before = task.cancelling()
    actual = before - task.uncancel()
    if actual > 0:
        state = _state(task)
        if signed:
            state.delta -= actual
            state.active_signed = max(state.active_signed - 1, 0)
        elif consume_stop and state.stop_cancels:
            token = state.stop_cancels.pop()
            token.consumed = True
            state.consumed_stop_cancels.append(token)
        else:
            state.delta -= actual
            state.cancel_interaction_seq += 1
            if cancellation is not None and not state.has_cancel_msg:
                args = BaseException.__dict__["args"].__get__(cancellation, BaseException)
                if type(args) is tuple and len(args) == 1:
                    state.has_cancel_msg = True
                    state.cancel_msg = args[0]
        _prune(task, state)
    elif signed:
        adjust_active_signed(task, -1)
    return actual


def note_run_stop_cancel(task: asyncio.Future[Any]) -> _StopCancel | None:
    """Cancel ``task`` for an in-process session stop without touching ``delta``."""

    if not task.cancel():
        return None
    token = _StopCancel()
    _state(task).stop_cancels.append(token)
    return token


def clear_run_stop_cancels(task: asyncio.Task[Any], *, token: _StopCancel | None = None) -> int:
    """Remove live or shield-consumed in-process stop requests without touching ``c_0`` or ``delta``."""

    state = _TASK_STATES.get(task)
    if state is None or (not state.stop_cancels and not state.consumed_stop_cancels):
        if token is None and task.cancelling() > 0:
            _state(task).cancel_interaction_seq += 1
        return 0
    if token is not None:
        if not token.active:
            return 0
        token.active = False
        if token.consumed:
            token.consumed = False
            with suppress(ValueError):
                state.consumed_stop_cancels.remove(token)
            state.cancel_interaction_seq += 1
            _prune(task, state)
            return 1
        with suppress(ValueError):
            state.stop_cancels.remove(token)
        to_uncancel = 1
        consumed_cleared = 0
    else:
        to_uncancel = len(state.stop_cancels)
        for item in state.stop_cancels:
            item.active = False
        state.stop_cancels.clear()
        consumed_cleared = len(state.consumed_stop_cancels)
        for item in state.consumed_stop_cancels:
            item.active = False
            item.consumed = False
        state.consumed_stop_cancels.clear()
    taken = 0
    while taken < to_uncancel and task.cancelling() > 0:
        before = task.cancelling()
        actual = before - task.uncancel()
        if actual <= 0:
            break
        taken += actual
    cleared = taken + consumed_cleared
    if cleared > 0 or (token is None and task.cancelling() > 0):
        state.cancel_interaction_seq += 1
    _prune(task, state)
    return cleared


async def absorb_stale_must_cancel(task: asyncio.Task[Any]) -> None:
    if asyncio.current_task() is not task or not _has_pending_cancel(task):
        return
    count_before = task.cancelling()
    try:
        await asyncio.sleep(0)
    except asyncio.CancelledError:
        if task.cancelling() > count_before:
            raise


class SignedTimeout:
    """Drop-in ``asyncio.Timeout`` for run-owned timers with signed cancellation accounting."""

    def __init__(self, when: float | None) -> None:
        self._state = "created"
        self._timeout_handler: asyncio.Handle | None = None
        self._task: asyncio.Task[Any] | None = None
        self._when = when
        self._entry_eff = 0
        self._entry_delta = 0
        self._entry_balance = 0
        self._entry_pending_cancel = False
        self._fired_cancel = False
        self._owns_cancellation = False
        self._raised_timeout = False

    def when(self) -> float | None:
        return self._when

    def reschedule(self, when: float | None) -> None:
        if self._state != "active":
            if self._state == "created":
                raise RuntimeError("Timeout has not been entered")
            raise RuntimeError(f"Cannot change state of {self._state} Timeout")
        self._when = when
        if self._timeout_handler is not None:
            self._timeout_handler.cancel()
        if when is None:
            self._timeout_handler = None
            return
        loop = asyncio.get_running_loop()
        self._timeout_handler = (
            loop.call_soon(self._on_timeout)
            if when <= loop.time()
            else loop.call_at(when, self._on_timeout)
        )

    def expired(self) -> bool:
        return self._state in ("expiring", "expired")

    @property
    def owns_cancellation(self) -> bool:
        return self._owns_cancellation

    @property
    def raised_timeout(self) -> bool:
        return self._raised_timeout

    async def __aenter__(self) -> SignedTimeout:
        if self._state != "created":
            raise RuntimeError("Timeout has already been entered")
        task = asyncio.current_task()
        if task is None:
            raise RuntimeError("Timeout should be used inside a task")
        self._state = "active"
        self._task = task
        self._entry_eff = effective_cancelling(task)
        self._entry_delta = cancellation_delta(task)
        self._entry_balance = self._entry_delta - active_signed_count(task)
        self._entry_pending_cancel = has_pending_external_cancel(task)
        self.reschedule(self._when)
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        assert self._state in ("active", "expiring")
        if self._timeout_handler is not None:
            self._timeout_handler.cancel()
            self._timeout_handler = None
        if self._state == "expiring":
            self._state = "expired"
            assert self._task is not None
            task = self._task
            delta_out = cancellation_delta(task)
            active_out = active_signed_count(task)
            delta_change = delta_out - self._entry_delta
            balance_out = delta_out - active_out
            restored_pre_entry = max(min(balance_out, 0) - min(self._entry_balance, 0), 0)
            signed_delta_change = delta_change - restored_pre_entry
            external = (
                (effective_cancelling(task) - self._entry_eff)
                - signed_delta_change
                + int(self._entry_pending_cancel)
            )
            other_signed = active_out - int(self._fired_cancel)
            if self._fired_cancel:
                if signed_delta_change > 0 and task.cancelling() > 0:
                    internal_uncancel(task, signed=True)
                else:
                    adjust_active_signed(task, -1)
            self._owns_cancellation = external <= 0 and other_signed <= 0
            if self._owns_cancellation:
                try:
                    await absorb_stale_must_cancel(task)
                except asyncio.CancelledError:
                    self._owns_cancellation = False
                    raise
                if exc_type is not None:
                    if issubclass(exc_type, asyncio.CancelledError):
                        self._raised_timeout = True
                        raise TimeoutError from exc_val
                    if exc_val is not None:
                        self._insert_timeout_error(exc_val)
                        if isinstance(exc_val, ExceptionGroup):
                            for exc in exc_val.exceptions:
                                self._insert_timeout_error(exc)
        elif self._state == "active":
            self._state = "finished"
        return None

    def _on_timeout(self) -> None:
        assert self._state == "active" and self._task is not None
        self._state = "expiring"
        self._timeout_handler = None
        if internal_cancel(self._task, signed=True):
            self._fired_cancel = True

    @staticmethod
    def _insert_timeout_error(exc_val: BaseException) -> None:
        while exc_val.__context__ is not None:
            if isinstance(exc_val.__context__, asyncio.CancelledError):
                timeout_error = TimeoutError()
                timeout_error.__context__ = timeout_error.__cause__ = exc_val.__context__
                exc_val.__context__ = timeout_error
                break
            exc_val = exc_val.__context__


def signed_timeout(delay: float | None) -> SignedTimeout:
    loop = asyncio.get_running_loop()
    return SignedTimeout(loop.time() + delay if delay is not None else None)


def _is_all_cancelled_group(failure: BaseException | None) -> bool:
    if not isinstance(failure, BaseExceptionGroup):
        return False
    pending: list[BaseException] = [failure]
    saw_leaf = False
    while pending:
        current = pending.pop()
        if isinstance(current, BaseExceptionGroup):
            children = exception_group_children(current)
            if not children:
                return False
            pending.extend(children)
        elif isinstance(current, asyncio.CancelledError):
            saw_leaf = True
        else:
            return False
    return saw_leaf


def _contains_process_control(failure: BaseException | None) -> bool:
    if failure is None:
        return False
    return (
        exception_tree_contains(failure, SystemExit)
        or exception_tree_contains(failure, KeyboardInterrupt)
        or exception_tree_contains(failure, GeneratorExit)
    )


def _cancel_message_from(
    failure: BaseException | None, task: asyncio.Task[Any]
) -> tuple[bool, Any]:
    if isinstance(failure, asyncio.CancelledError):
        args = BaseException.__dict__["args"].__get__(failure, BaseException)
        return (True, args[0]) if type(args) is tuple and len(args) == 1 else (False, None)
    state = _TASK_STATES.get(task)
    if state is not None and state.has_cancel_msg:
        return True, state.cancel_msg
    retained = getattr(task, "_cancel_message", None)
    return (True, retained) if retained is not None else (False, None)


def _has_undelivered_external_cancel(task: asyncio.Task[Any]) -> bool:
    if has_pending_external_cancel(task):
        return True
    if active_signed_count(task) > 0:
        return False
    waiter = getattr(task, "_fut_waiter", None)
    return waiter is not None and waiter.cancelled()


def _reconcile_external(
    task: asyncio.Task[Any],
    entry: _TaskBoundary,
    *,
    exclude_undelivered: bool = False,
) -> None:
    recorded = entry.total_external + entry.uninteracted_external
    if recorded <= 0 or entry.external_baseline is None:
        return
    active = active_signed_count(task)
    live = max(effective_cancelling(task) - active, 0)
    shield_debt = max(-(cancellation_delta(task) - active), 0)
    accounted = live + shield_debt
    if (
        exclude_undelivered
        and not entry.external_had_pending
        and _has_undelivered_external_cancel(task)
    ):
        accounted = max(accounted - 1, 0)
    remaining = max(accounted - entry.external_baseline, 0)
    if remaining < recorded:
        drop = recorded - remaining
        drop_uninteracted = min(entry.uninteracted_external, drop)
        entry.uninteracted_external -= drop_uninteracted
        entry.total_external = max(entry.total_external - (drop - drop_uninteracted), 0)
        if entry.total_external == 0 and entry.uninteracted_external == 0:
            entry.external_baseline = None
            entry.external_had_pending = False


@dataclass(slots=True)
class _TaskBoundary:
    delivery_counted: int | None = None
    cross_task_seq: int = 0
    deliveries: list[_Delivery] = field(default_factory=list)
    total_balance: int = 0
    total_external: int = 0
    uninteracted_external: int = 0
    external_baseline: int | None = None
    external_had_pending: bool = False
    withdraw_check: asyncio.Handle | None = None
    pending_undelivered: bool = False
    outer_signed_arrived: bool = False
    stale_must_cancel_at: int | None = None


class OwnerCancellation:
    """Give back the requests that arrived in a run which then ends without raising them.

    A run that is cancelled while it commits its ending takes the cancellation, publishes
    its events and raises it afterwards. If its deadline passes or its consumer closes it
    first, the run ends with that instead, and a handler that goes on after a failed run
    would never stop: its owner can't tell this from a slow cleanup, so it doesn't ask
    again. The run can: it was being awaited when the owner cancelled its task. A
    cancellation that reached the handler's own code is never given back.
    """

    def __init__(self) -> None:
        self._tasks: dict[asyncio.Task[Any], _TaskBoundary] = {}

    @contextmanager
    def step(self) -> Iterator[None]:
        """Watch one advance of the run. Each may happen in another task."""

        task = asyncio.current_task()
        before = _deliveries(task)
        eff_in = effective_cancelling(task)
        delta_in = cancellation_delta(task)
        active_in = active_signed_count(task)
        counted = max(eff_in - active_in, 0)
        balance_in = delta_in - active_in
        accounted_in = counted + max(-balance_in, 0)
        interaction_in = _cancel_interaction_seq(task)
        signed_pending_in = task is not None and active_in > 0 and _has_pending_cancel(task)
        existing = None if task is None else self._tasks.get(task)
        if task is not None and existing is not None:
            if existing.withdraw_check is not None:
                existing.withdraw_check.cancel()
                existing.withdraw_check = None
            _reconcile_external(task, existing, exclude_undelivered=True)
        stale_at = None if existing is None else existing.stale_must_cancel_at
        if (
            task is not None
            and existing is not None
            and stale_at is not None
            and (not _has_pending_cancel(task) or task.cancelling() != stale_at)
        ):
            existing.stale_must_cancel_at = None
            stale_at = None
        pending_in = has_pending_external_cancel(task, stale_at=stale_at)
        try:
            yield
        finally:
            if task is not None:
                now = _deliveries(task)
                delta_out = cancellation_delta(task)
                active_out = active_signed_count(task)
                step_delta = delta_out - delta_in
                step_balance = (delta_out - active_out) - balance_in
                step_external = (effective_cancelling(task) - eff_in) - step_delta
                step_interacted = _cancel_interaction_seq(task) != interaction_in
                has_pending_out = _has_pending_cancel(task)
                delivered_pending = pending_in and not has_pending_out
                step_signed_arrived = (active_out > active_in) or signed_pending_in
                step_held_external = (
                    step_external
                    if step_external > 0
                    and (step_interacted or step_balance < 0 or has_pending_out)
                    else min(step_external, 0)
                )
                step_uninteracted_external = (
                    step_external
                    if step_external > 0 and step_held_external == 0
                    else min(step_external, 0)
                )
                added_held = step_held_external + (1 if delivered_pending else 0)
                has_new = now is not before
                if (
                    has_new
                    or step_balance
                    or step_external
                    or delivered_pending
                    or pending_in
                    or step_signed_arrived
                    or has_pending_out
                    or task in self._tasks
                ):
                    entry = self._tasks.setdefault(
                        task, _TaskBoundary(cross_task_seq=_cross_task_seq(task))
                    )
                    if has_new:
                        if entry.delivery_counted is None:
                            entry.delivery_counted = counted
                        entry.deliveries.extend(d for d in now if d not in before)
                    entry.total_balance += step_balance
                    if (
                        added_held > 0 or step_uninteracted_external > 0
                    ) and entry.external_baseline is None:
                        entry.external_baseline = (
                            max(accounted_in - 1, 0) if delivered_pending else accounted_in
                        )
                    entry.total_external = max(entry.total_external + added_held, 0)
                    entry.uninteracted_external = max(
                        entry.uninteracted_external + step_uninteracted_external, 0
                    )
                    if entry.total_external == 0 and entry.uninteracted_external == 0:
                        entry.external_baseline = None
                        entry.external_had_pending = False
                        if entry.withdraw_check is not None:
                            entry.withdraw_check.cancel()
                            entry.withdraw_check = None
                    else:
                        entry.external_had_pending = has_pending_out
                        if entry.withdraw_check is not None:
                            entry.withdraw_check.cancel()
                        task_ref = ref(task)

                        def _check_withdrawn(
                            task_ref: ref[asyncio.Task[Any]] = task_ref,
                            bound: _TaskBoundary = entry,
                        ) -> None:
                            bound.withdraw_check = None
                            live_task = task_ref()
                            if live_task is not None and not live_task.done():
                                _reconcile_external(live_task, bound, exclude_undelivered=True)

                        entry.withdraw_check = asyncio.get_running_loop().call_soon(
                            _check_withdrawn
                        )
                    entry.pending_undelivered = pending_in and has_pending_out
                    entry.outer_signed_arrived = entry.outer_signed_arrived or step_signed_arrived
                    if (
                        not pending_in
                        and has_pending_out
                        and step_external <= 0
                        and active_out == 0
                    ):
                        entry.stale_must_cancel_at = task.cancelling()
                    elif not has_pending_out or step_external > 0 or active_out > 0:
                        entry.stale_must_cancel_at = None
                    if (
                        has_new
                        or step_external > 0
                        or delivered_pending
                        or (pending_in and has_pending_out)
                    ):
                        entry.cross_task_seq = _cross_task_seq(task)

    async def settle(
        self,
        failure: BaseException | None,
        *,
        closed_at_yield: bool = False,
    ) -> None:
        """End the run, which leaves with ``failure`` or, without one, normally."""

        tasks, self._tasks = self._tasks, {}
        current = asyncio.current_task()
        grouped_cancel_only = _is_all_cancelled_group(failure)
        raised = failure is not None and exception_tree_contains(failure, asyncio.CancelledError)
        ending_normally = failure is None or (
            closed_at_yield and isinstance(failure, GeneratorExit)
        )
        process_control = not ending_normally and _contains_process_control(failure)
        current_action: str | None = None
        for task, entry in tasks.items():
            if entry.withdraw_check is not None:
                entry.withdraw_check.cancel()
                entry.withdraw_check = None
            if task.done():
                continue
            # Closed from another task, nothing that the run raises reaches this one.
            raises = raised and task is current
            lost = [delivery for delivery in entry.deliveries if delivery.open]
            live_active_signed = active_signed_count(task)
            live_balance = cancellation_delta(task) - live_active_signed
            restore_delta = min(max(-entry.total_balance, 0), max(-live_balance, 0))
            for _ in range(min(max(entry.total_balance, 0), max(live_balance, 0))):
                if task.cancelling() <= 0:
                    break
                internal_uncancel(task, consume_stop=False)
            _reconcile_external(task, entry)
            external_live = max(effective_cancelling(task) - live_active_signed, 0)
            delivery_counted = 0 if entry.delivery_counted is None else entry.delivery_counted
            need_for_deliveries = (
                max(delivery_counted + len(lost) - external_live, 0) if lost else 0
            )
            restore_raw = max(need_for_deliveries - restore_delta, 0)
            has_msg, msg = _cancel_message_from(failure if task is current else None, task)
            pending_before_restore = _has_pending_cancel(task)
            for _ in range(restore_delta):
                internal_cancel(task, msg) if has_msg else internal_cancel(task)
            for _ in range(restore_raw):
                task.cancel(msg) if has_msg else task.cancel()
            restored = restore_delta + restore_raw
            already_redelivered = (
                task is not current and _cross_task_seq(task) != entry.cross_task_seq
            )
            had_external = bool(lost) or (
                not already_redelivered
                and (
                    entry.total_external > 0
                    or (closed_at_yield and entry.uninteracted_external > 0)
                )
            )
            outer_signed_live = live_active_signed > 0
            outer_signed_must_deliver = (
                outer_signed_live and entry.outer_signed_arrived and ending_normally
            )
            external_pending_live = (
                entry.pending_undelivered
                and pending_before_restore
                and effective_cancelling(task) > live_active_signed
            )
            allow_delivery = (
                task is not current
                or ending_normally
                or isinstance(failure, TimeoutError)
                or (bool(lost) and not process_control)
            )
            must_deliver = allow_delivery and (
                had_external or outer_signed_must_deliver or external_pending_live
            )
            need_delivery = False
            if not raises:
                if lost and allow_delivery:
                    for delivery in lost:
                        delivery.given_back = True
                    _deliver(task, *(delivery.request for delivery in lost))
                if must_deliver:
                    if restored > 0 or _has_pending_cancel(task):
                        need_delivery = True
                    elif task.cancelling() > 0:
                        # Every request is still counted. Replace one, to be cancelled again.
                        task.uncancel()
                        task.cancel(msg) if has_msg else task.cancel()
                        need_delivery = True
                if task is not current and need_delivery:
                    _state(task).cross_task_seq += 1
            if task is current:
                if not raises:
                    if need_delivery:
                        current_action = "deliver"
                    elif (
                        not outer_signed_live
                        and _has_pending_cancel(task)
                        and not external_pending_live
                    ):
                        current_action = "absorb_stale"
                elif restored > 0 or _has_pending_cancel(task):
                    current_action = "absorb_stale"
        if current is not None:
            if current_action == "deliver":
                await asyncio.sleep(0)
            elif current_action == "absorb_stale":
                await absorb_stale_must_cancel(current)
        if grouped_cancel_only:
            assert failure is not None
            raise asyncio.CancelledError() from failure


def keeps_owner_cancellation(operation: Callable[..., Any]) -> Callable[..., Any]:
    """Watch every run of a streaming ``operation`` with an :class:`OwnerCancellation`."""

    @wraps(operation)
    async def stream(*args: Any, **kwargs: Any) -> Any:
        iterator = operation(*args, **kwargs)
        cancellation = OwnerCancellation()
        failure: BaseException | None = None
        closed_at_yield = False
        try:
            while True:
                try:
                    with cancellation.step():
                        event = await anext(iterator)
                except StopAsyncIteration:
                    return
                try:
                    yield event
                except GeneratorExit:
                    closed_at_yield = True
                    raise
        except BaseException as error:
            failure = error
            raise
        finally:
            try:
                with cancellation.step():
                    await iterator.aclose()
            except BaseException as error:
                failure = error
                raise
            finally:
                try:
                    await cancellation.settle(failure, closed_at_yield=closed_at_yield)
                finally:
                    failure = None

    return stream

"""Live external-run authority shared by the gateway and native tool bridge."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Coroutine, Iterable
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, TypeVar, cast
from weakref import WeakKeyDictionary

from cayu._task_wait import await_shielded_task_outcome
from cayu.budgets.base import BudgetLimit
from cayu.deadlines import deadline_owned_through
from cayu.external_agents.base import ExternalAgentContext, ExternalAgentError
from cayu.tasks._process_stop import HandlerCut, handler_cut

_T = TypeVar("_T")


@dataclass
class ExternalRunAuthority:
    context: ExternalAgentContext
    instance_id: str
    run_epoch: int
    budget_limits: tuple[BudgetLimit, ...]
    quiesced: asyncio.Event = field(default_factory=asyncio.Event)


@dataclass
class RunTask:
    """Who asked the task of one external run to stop.

    A run has a task of its own, so its own stops never reach the task that called it: what
    arrives there is the caller's.
    """

    #: The first stop that the run sent itself or its operator sent, by its message.
    own_stop: str | None = None
    caller_cancelled: bool = False
    #: The task worker's handler this run was called in directly, if it was.
    handler: HandlerCut | None = None
    #: The run writes down how it ended. A stop is noted, and no longer interrupts it.
    ending: bool = False
    #: Whether any teardown step in this run observed a closing-loop cancellation.
    closing_loop: bool = False

    @property
    def process_ends(self) -> bool:
        """Whether nothing stopped the run but the end of its worker's process, by its word."""

        return (
            self.caller_cancelled
            and self.own_stop is None
            and self.handler is not None
            and self.handler.only_the_process_ends
        )

    async def whole(self, work: Awaitable[_T]) -> _T:
        """Do all of ``work``. A stop that comes meanwhile waits for ``heed``."""

        self.ending = True
        try:
            return await work
        finally:
            self.ending = False

    def heed(self) -> None:
        if self.own_stop is not None or self.caller_cancelled:
            raise asyncio.CancelledError(self.own_stop)


_runs: WeakKeyDictionary = WeakKeyDictionary()
_own_tasks: WeakKeyDictionary[asyncio.Task, RunTask] = WeakKeyDictionary()
_current_run: ContextVar[RunTask | None] = ContextVar("_current_external_run", default=None)


def note_closing_loop() -> None:
    """Record that the current external run observed a closing-loop cancellation."""

    run = _current_run.get()
    if run is not None:
        run.closing_loop = True


def closing_loop_noted() -> bool:
    """Whether the current external run already observed a closing-loop cancellation."""

    run = _current_run.get()
    return run is not None and run.closing_loop


def cancel_run_once(
    targets: Iterable[asyncio.Task], *, message: str, stopped_too: bool = False
) -> None:
    """Stop external runs by their own tasks; only the first stop of a run is noted.

    A run that already stops isn't cancelled again, which would cut its adapter's cleanup
    short. With ``stopped_too`` it is, for a caller that knows its process is gone: the
    cleanup may wait for that process. The first stop stays the reason it ended.
    """

    for target in targets:
        run = _own_tasks.get(target)
        if run is None or (run.own_stop is not None and not stopped_too):
            continue
        run.own_stop = run.own_stop or message
        if not run.ending and (stopped_too or not run.caller_cancelled):
            target.cancel(message)


async def in_a_task_of_its_own(operation: Callable[[RunTask], Coroutine[Any, Any, _T]]) -> _T:
    """Run one external run to its end, and raise the caller's cancellation after it.

    Whatever the run made of the cancellation, a failed cleanup included, the caller gets it
    back once. Nothing else that stops the run cancels the caller.
    """

    async def owned(run: RunTask) -> _T:
        token = _current_run.set(run)
        try:
            with deadline_owned_through(caller):
                return await operation(run)
        finally:
            _current_run.reset(token)

    run = RunTask()
    caller = asyncio.current_task()
    cut = handler_cut()
    if cut is not None and cut.handler is caller:
        run.handler = cut
    task = asyncio.create_task(owned(run))
    _own_tasks[task] = run
    cancellation: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError as exc:
            cancellation = cancellation or exc
            run.caller_cancelled = True
            if not run.ending:
                task.cancel()  # Each time: a cleanup that hangs may need the second one.
    if cancellation is not None:
        if not task.cancelled():
            task.exception()  # The run stored it; the caller asked to leave.
        raise cancellation
    if task.cancelled():
        raise ExternalAgentError("External run was cancelled, and not by its caller.")
    return task.result()


async def despite_a_closing_loop(
    work: Callable[[], Coroutine[Any, Any, _T]],
    *,
    on_cancelled: Callable[[], None] | None = None,
) -> _T:
    """Do ``work`` for a run that is ending, which only an event loop that closes interrupts.

    That cancels every task once, this one and the one that does the work.
    """

    outcome = await await_shielded_task_outcome(asyncio.create_task(work()))
    if outcome.cancellation is not None or isinstance(outcome.error, asyncio.CancelledError):
        note_closing_loop()
        if on_cancelled is not None:
            on_cancelled()
    if isinstance(outcome.error, asyncio.CancelledError):
        outcome = await await_shielded_task_outcome(asyncio.create_task(work()))
        if outcome.cancellation is not None:
            note_closing_loop()
            if on_cancelled is not None:
                on_cancelled()
    if isinstance(outcome.error, asyncio.CancelledError):
        raise ExternalAgentError("The end of an external run was interrupted twice.")
    if outcome.error is not None:
        raise outcome.error
    return cast("_T", outcome.result)


def register_run(app, session, context, budget_limits) -> ExternalRunAuthority:
    authority = ExternalRunAuthority(context, session.instance_id, session.run_epoch, budget_limits)
    _runs.setdefault(app, {})[session.id] = authority
    return authority


def release_run(app, session_id) -> None:
    _runs.get(app, {}).pop(session_id, None)


def run_authority(app, session_id) -> ExternalRunAuthority:
    authority = _runs.get(app, {}).get(session_id)
    if authority is None:
        raise ExternalAgentError("External caller is no longer active.")
    return authority


def confirm_quiescence(app, session) -> None:
    authority = _runs.get(app, {}).get(session.id)
    if authority is not None and (authority.instance_id, authority.run_epoch) == (
        session.instance_id,
        session.run_epoch,
    ):
        authority.quiesced.set()

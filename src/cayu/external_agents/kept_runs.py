"""Go on with the kept runs of task workers that are gone."""

from __future__ import annotations

import asyncio
import logging
import os
from collections.abc import Coroutine
from pathlib import Path
from typing import TYPE_CHECKING, Any

from cayu.events import EventType
from cayu.external_agents._kept import (
    _ENDED,
    RunClaim,
    RunHeld,
    RunRecord,
    discard_kept_run,
    ended,
    in_hand,
    kept_run_wait,
    read_run,
    stop_kept_run,
)
from cayu.external_agents.base import ExternalAgentError
from cayu.external_agents.environment import join_cleanup
from cayu.external_agents.recovery import (
    _TERMINAL_EVENTS,
    _publish_missing_interrupted_events,
    lease_left,
    recover_external_agent_run,
)
from cayu.runtime.application_lifecycle import _admitted_entrance
from cayu.sessions._process_liveness import current_process_identity
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.records import Session, SessionStatus
from cayu.tasks import (
    Task,
    TaskHandlerOutcome,
    TaskInterruptedHandoffConflict,
    TaskQuery,
)
from cayu.tasks._cancellation import _task_cancellation_requested
from cayu.tasks._process_stop import HandlerCut, process_stop_event, process_stopping
from cayu.tasks.handoff import interrupted_task_handoff_request
from cayu.tasks.parked_continuation import (
    TERMINAL_TASK_STATUSES,
    declares_parked_handoffs,
    run_under_parked_claim,
)

if TYPE_CHECKING:
    from cayu.applications import CayuApp
    from cayu.tasks.worker import RecoveredInterruptedTaskHandler

_LOGGER = logging.getLogger(__name__)
_NOT_TRIED = object()
_WAY_OUT = (
    "start a worker with continue_kept_runs again, or settle the run with "
    "recover_external_agent_run(app, session_id, keep_in=..., evidence_id=...)"
)
_WAY_OUT_ELSEWHERE = (
    "settle the run with recover_external_agent_run(app, session_id, quiesce=..., "
    "evidence_id=...) and delete its directory"
)


class _Stopping(Exception):
    """The worker is asked to stop while a run waits."""


class _Left(Exception):
    """The run stays as it is, for the reason given."""

    def __init__(self, why: str, way_out: str = _WAY_OUT) -> None:
        super().__init__(why)
        self.way_out = way_out


@_admitted_entrance
async def continue_kept_runs(
    app: CayuApp,
    handler: RecoveredInterruptedTaskHandler,
    *,
    keep_in: str | os.PathLike[str],
    worker_id: str,
    lease_seconds: int = 300,
    stop: asyncio.Event | None = None,
) -> None:
    """Go on with the runs that a worker which is gone left in ``keep_in``, on the same host.

    Run it beside ``run_task_worker`` when a worker starts. It looks into ``keep_in`` once. For
    each run it finds it waits until the process that had it has ended and the lease of its
    worker has expired, takes the task over, and calls ``handler(app, task, worker_id)``, which
    calls ``rejoin_external_agent_run`` with ``task_worker_id`` and ``task_lease_expires_at``.
    It returns when none of these runs is left to wait for.

    A run whose task was cancelled meanwhile is settled instead. A run that can't be taken over
    or rejoined is left as it is, and named in the log.

    ``stop`` ends the waiting. A run that was taken over goes on to its end, as the work of
    ``run_task_worker`` does. See ``cayu guide external-agents``.
    """
    if app.task_store is None:
        raise ValueError("Going on with kept runs requires their task store.")
    if not declares_parked_handoffs(app.task_store):
        raise ValueError("Going on with kept runs requires a task store with parked handoffs.")
    root = Path(keep_in).resolve()
    if not root.exists():
        return
    runs = [
        _KeptWork(app, directory, handler, worker_id, lease_seconds, stop)
        for directory in sorted(root.iterdir())
        if directory.is_dir() and not directory.name.startswith("state-")
    ]
    await asyncio.gather(*(run.go_on() for run in runs))


class _KeptWork:
    """One run found in ``keep_in``."""

    def __init__(
        self,
        app: CayuApp,
        directory: Path,
        handler: RecoveredInterruptedTaskHandler,
        worker_id: str,
        lease_seconds: int,
        stop: asyncio.Event | None,
    ) -> None:
        assert app.task_store is not None
        self.app = app
        self.task_store = app.task_store
        self.directory = directory
        self.handler = handler
        self.worker_id = worker_id
        self.lease_seconds = lease_seconds
        self.stop = stop
        self.claim: RunClaim | None = None
        self.tried = False

    async def go_on(self) -> None:
        try:
            # Each step reads everything again: others may act on the session and the task.
            while await self._step():
                pass
        except _Stopping:
            pass
        except _Left as left:
            self._log(str(left), left.way_out)
        except ValueError as refused:
            self._log(str(self.app.redact_json(str(refused))).removesuffix("."))
        except Exception as error:
            # One run mustn't cost the others, and the message may hold guest text.
            self._log(f"going on with it failed ({type(error).__name__})")
        finally:
            if self.claim is not None:
                self.claim.release()

    def _log(self, why: str, way_out: str = _WAY_OUT) -> None:
        _LOGGER.warning(
            "A kept run is left as it is: %s. To get it out, %s: session_id=%s",
            why,
            way_out,
            self.app.redact_json(self.directory.name),
        )

    async def _until_stop(self, waiting: Coroutine[Any, Any, None]) -> None:
        events = [event for event in (self.stop, process_stop_event()) if event is not None]
        wait = asyncio.create_task(waiting)
        stops = [asyncio.create_task(event.wait()) for event in events]
        try:
            await asyncio.wait((wait, *stops), return_when=asyncio.FIRST_COMPLETED)
            if any(event.is_set() for event in events):
                raise _Stopping
            wait.result()
        finally:
            for task in (wait, *stops):
                task.cancel()
            await asyncio.gather(wait, *stops, return_exceptions=True)

    async def _claim(self) -> bool:
        """Have the run to ourselves. False if there is nothing to do for it."""

        if self.claim is not None and self.claim.held:
            return self.directory.exists()
        waited_for: object = _NOT_TRIED
        while True:
            try:
                self.claim = RunClaim(self.directory)
                return True
            except RunHeld as held:
                if held.holder is not None and held.holder == current_process_identity():
                    return False  # A run of this very process.
                if held.holder == waited_for:
                    raise _Left(
                        f"{str(held).removesuffix('.')}, and it can't be watched from here. It "
                        "may be in another container"
                    ) from None
                waited_for = held.holder
                await self._until_stop(ended(held.holder))
            except ValueError:
                return False  # The run was settled, and its files are gone.

    async def _step(self) -> bool:
        """Do the next thing for the run. False when there is nothing left to do."""

        if not await self._claim():
            return False
        session, task = await self._found()
        over = task.status in TERMINAL_TASK_STATUSES
        cancelled = not over and _task_cancellation_requested(task)
        interrupted = session.status is SessionStatus.INTERRUPTED and not cancelled
        if interrupted and not over and await self._handoff(session, task) is not None:
            # A recovery stopped between ending the session and settling its task, which
            # waits for this run and which no other worker claims.
            await self._settle(session)
            return False
        if over and session.status in _ENDED:
            if not await self.app.session_store.event_exists(
                EventQuery(
                    session_id=session.id,
                    event_type=_TERMINAL_EVENTS[session.status],
                    limit=1,
                )
            ):
                await self._settle(session)
                return False
            record = self._record(session)
            await join_cleanup(discard_kept_run(self.app.session_store, session, record))
            return False
        if interrupted:
            # Only its files (and any missing terminal event) are left. The task of an
            # interrupted session is requeued or continued as after any lost worker.
            record = self._record(session)
            if not await self.app.session_store.event_exists(
                EventQuery(
                    session_id=session.id,
                    event_type=EventType.SESSION_INTERRUPTED,
                    limit=1,
                )
            ):
                await join_cleanup(stop_kept_run(record, session.run_epoch))
                await _publish_missing_interrupted_events(self.app, session)
            await join_cleanup(discard_kept_run(self.app.session_store, session, record))
            return False
        if task.worker_id is not None:
            left = await lease_left(self.task_store, task)
            if left > 0:
                await self._until_stop(asyncio.sleep(left))
                return True
        if over or cancelled or session.status is not SessionStatus.RUNNING:
            await self._settle(session)
            return False
        if task.worker_id is not None:
            await self._take_from_its_worker(session, task)
            return True
        if self.tried:
            if process_stopping():
                raise _Stopping  # It was left to the next process.
            raise _Left("it wasn't rejoined")
        await self._rejoin(session, task)
        return True

    async def _found(self) -> tuple[Session, Task]:
        session = await self.app.session_store.load(self.directory.name)
        if session is None or session.runtime_name != "external_agent":
            raise _Left("the session store doesn't know its session")
        tasks = await self.task_store.list_tasks(TaskQuery(session_id=session.id))
        if len(tasks) != 1 or tasks[0].session_instance_id != session.instance_id:
            raise _Left("the task store doesn't know its task")
        task = tasks[0]
        if task.claim_generation == 0:
            raise _Left("no worker had it, so rejoin_external_agent_run goes on with it")
        return session, task

    def _record(self, session: Session) -> RunRecord:
        try:
            return read_run(self.directory.parent, session)
        except ValueError as elsewhere:
            # Its keeper can't be reached from here, so its files say nothing about the CLI.
            raise _Left(str(elsewhere).removesuffix("."), _WAY_OUT_ELSEWHERE) from None

    async def _handoff(self, session: Session, task: Task) -> str | None:
        """The handoff that parked the task on this run, if no worker has the task."""

        if task.worker_id is not None or task.interrupted_handoff_id is None:
            return None
        receipt = await self.task_store.load_interrupted_task_handoff_receipt(
            task.id, task.interrupted_handoff_id
        )
        if receipt is None or receipt.request.parked != kept_run_wait(session):
            return None
        return receipt.request.handoff_id

    async def _settle(self, session: Session) -> None:
        assert self.claim is not None
        self._record(session)
        with in_hand(self.claim):
            await recover_external_agent_run(
                self.app,
                session.id,
                keep_in=self.directory.parent,
                evidence_id=f"kept-run:{session.instance_id}:{session.run_epoch}",
            )

    async def _take_from_its_worker(self, session: Session, task: Task) -> None:
        """Park the task on this run. No worker but the one that has its files claims it then."""

        from cayu.tasks.worker import _settle_interrupted_task_handoff_with_retry

        try:
            await _settle_interrupted_task_handoff_with_retry(
                self.app,
                self.task_store,
                interrupted_task_handoff_request(
                    task, session_run_epoch=session.run_epoch, parked=kept_run_wait(session)
                ),
                recover_expired=True,
            )
        except TaskInterruptedHandoffConflict:
            now = await self.task_store.load_task(task.id)
            if now is None or _task_cancellation_requested(now):
                return
            if (now.claim_generation, now.lease_expires_at, now.status) == (
                task.claim_generation,
                task.lease_expires_at,
                task.status,
            ):
                raise _Left("the task store says that its worker's lease hasn't expired") from None
            # Its worker, or a person, came first.

    async def _handle(self, app: CayuApp, owned: Task, worker_id: str) -> TaskHandlerOutcome | None:
        """Call the handler. If its process is asked to stop, it can leave the run once more."""

        stop = process_stop_event()
        if stop is None or not owned.restartable:
            return await self.handler(app, owned, worker_id)
        me = asyncio.current_task()
        assert me is not None
        cut = HandlerCut(owned.id, me)

        async def watch() -> None:
            # In either order: the stop can come while the run is still being taken over.
            await stop.wait()
            await cut.can_leave.wait()
            cut.cancel()

        watching = asyncio.create_task(watch())
        try:
            with cut.bind():
                return await self.handler(app, owned, worker_id)
        except asyncio.CancelledError:
            if not cut.only_the_process_ends:
                raise
            me.uncancel()
            if cut.left is None:
                raise ExternalAgentError("The run ended as its worker's process stopped.") from None
            return TaskHandlerOutcome.SESSION_INTERRUPTED
        finally:
            watching.cancel()

    async def _rejoin(self, session: Session, task: Task) -> None:
        from cayu.tasks.worker import _worker_should_stop

        if _worker_should_stop(self.app, self.stop):
            raise _Stopping
        assert self.claim is not None
        claim = self.claim
        handoff_id = await self._handoff(session, task)
        if handoff_id is None:
            raise _Left("its task waits for something else")
        self._record(session)

        async def rejoins() -> bool:
            """Whether the run is still there to rejoin."""

            now = await self.app.session_store.load(session.id)
            return (
                now is not None
                and now.instance_id == session.instance_id
                and now.status is SessionStatus.RUNNING
            )

        async def step(app: CayuApp, owned: Task, worker_id: str) -> TaskHandlerOutcome | None:
            try:
                with in_hand(claim):
                    outcome = await self._handle(app, owned, worker_id)
            except Exception as error:
                if not await rejoins():
                    raise
                _LOGGER.warning(
                    "The handler didn't rejoin a kept run (%s: %s): session_id=%s",
                    type(error).__name__,
                    app.redact_json(str(error)),
                    app.redact_json(session.id),
                )
                return TaskHandlerOutcome.SESSION_INTERRUPTED
            # The CLI goes on, so the task isn't done, whatever the handler returned.
            return TaskHandlerOutcome.SESSION_INTERRUPTED if await rejoins() else outcome

        self.tried = True
        if not await run_under_parked_claim(
            self.app,
            task_id=task.id,
            session_id=session.id,
            session_instance_id=session.instance_id,
            handoff_id=handoff_id,
            parked=kept_run_wait(session),
            operation=f"cayu.kept-run.v1:{handoff_id}",
            worker_id=self.worker_id,
            lease_seconds=self.lease_seconds,
            step=step,
        ):
            now = await self.task_store.load_task(task.id)
            if now is None or now.status in TERMINAL_TASK_STATUSES:
                return  # Cancelled in this moment. The next step stops the CLI.
            raise _Left(
                "its task can't be claimed now, for example because another task with the same "
                "concurrency key runs"
            )

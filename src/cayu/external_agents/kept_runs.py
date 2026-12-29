"""Go on with the kept runs of task workers that are gone."""

from __future__ import annotations

import asyncio
import errno
import json
import logging
import math
import os
import re
import secrets
import shutil
import socket
import stat
import sys
import time
from collections.abc import Coroutine
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from cayu._validation import require_clean_nonblank, require_unicode_scalar_text
from cayu.deadlines import ExecutionDeadline
from cayu.events import EventType
from cayu.external_agents._kept import (
    _ENDED,
    RunClaim,
    RunHeld,
    RunRecord,
    _identity,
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
from cayu.sessions._process_liveness import current_process_identity, process_liveness
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.store import SessionStore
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
    from cayu.runners.base import Runner
    from cayu.sandbox_broker.client import SandboxBrokerClient
    from cayu.storage._kept_external_run_schema import StoredKeptExternalRun
    from cayu.tasks.store import TaskStore
    from cayu.tasks.worker import RecoveredInterruptedTaskHandler
    from cayu.tools.base import RunnerHandle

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
    keep_in: str | os.PathLike[str] | None = None,
    worker_id: str,
    lease_seconds: int = 300,
    stop: asyncio.Event | None = None,
    sandbox_broker: SandboxBrokerClient | None = None,
    runner: Runner | RunnerHandle | None = None,
    docker_path: str | None = None,
) -> None:
    """Go on with the runs that a worker which is gone left kept.

    Pass ``keep_in`` to scan a local directory on the same host, or omit
    ``keep_in`` (``None``) to continue durable sandbox-kept runs recorded in
    ``app.session_store``.

    Run it beside ``run_task_worker`` when a worker starts. It looks once for
    kept runs. For each run it finds it waits until the process that had it has
    ended and the lease of its worker has expired, takes the task over, and
    calls ``handler(app, task, worker_id)``, which calls
    ``rejoin_external_agent_run`` with ``task_worker_id`` and
    ``task_lease_expires_at``. It returns when none of these runs is left to
    wait for.

    A run whose task was cancelled meanwhile is settled instead. A run that can't be taken over
    or rejoined is left as it is, and named in the log.

    ``stop`` ends the waiting. A run that was taken over goes on to its end, as the work of
    ``run_task_worker`` does. See ``cayu guide external-agents``.
    """
    if app.task_store is None:
        raise ValueError("Going on with kept runs requires their task store.")
    if not declares_parked_handoffs(app.task_store):
        raise ValueError("Going on with kept runs requires a task store with parked handoffs.")
    if keep_in is None:
        stored_runs = await app.session_store.list_kept_external_runs()
        durable_runs = [
            _DurableKeptWork(
                app,
                stored,
                handler,
                worker_id,
                lease_seconds,
                stop,
                sandbox_broker=sandbox_broker,
                runner=runner,
                docker_path=docker_path,
            )
            for stored in stored_runs
        ]
        await asyncio.gather(*(run.go_on() for run in durable_runs))
        return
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


class _DurableKeptWork:
    """One durable sandbox-kept run loaded from ``app.session_store``."""

    def __init__(
        self,
        app: CayuApp,
        stored: StoredKeptExternalRun,
        handler: RecoveredInterruptedTaskHandler,
        worker_id: str,
        lease_seconds: int,
        stop: asyncio.Event | None,
        *,
        sandbox_broker: SandboxBrokerClient | None = None,
        runner: Runner | RunnerHandle | None = None,
        docker_path: str | None = None,
    ) -> None:
        assert app.task_store is not None
        self.app = app
        self.task_store = app.task_store
        self.session_id = stored.session_id
        self.handler = handler
        self.worker_id = worker_id
        self.lease_seconds = lease_seconds
        self.stop = stop
        self.sandbox_broker = sandbox_broker
        self.runner = runner
        self.docker_path = docker_path
        self.tried = False

    async def go_on(self) -> None:
        try:
            while await self._step():
                pass
        except _Stopping:
            pass
        except _Left as left:
            self._log(str(left), left.way_out)
        except ValueError as refused:
            self._log(str(self.app.redact_json(str(refused))).removesuffix("."))
        except Exception as error:
            self._log(f"going on with it failed ({type(error).__name__})")

    def _log(self, why: str, way_out: str = _WAY_OUT) -> None:
        _LOGGER.warning(
            "A kept run is left as it is: %s. To get it out, %s: session_id=%s",
            why,
            way_out,
            self.app.redact_json(self.session_id),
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

    async def _step(self) -> bool:
        from cayu.external_agents._sandbox_kept import (
            discard_durable_kept_run,
            parse_stored_sandbox_run,
            stop_durable_sandbox_run,
        )

        if self.app._session_control._active_control_tasks.get(self.session_id):
            return False
        stored = await self.app.session_store.load_kept_external_run(self.session_id)
        if stored is None:
            return False
        session = await self.app.session_store.load(self.session_id)
        if session is None or session.runtime_name != "external_agent":
            raise _Left("the session store doesn't know its session")
        tasks = await self.task_store.list_tasks(TaskQuery(session_id=session.id))
        if len(tasks) != 1 or tasks[0].session_instance_id != session.instance_id:
            raise _Left("the task store doesn't know its task")
        task = tasks[0]
        if task.claim_generation == 0:
            raise _Left("no worker had it, so rejoin_external_agent_run goes on with it")
        over = task.status in TERMINAL_TASK_STATUSES
        cancelled = not over and _task_cancellation_requested(task)
        interrupted = session.status is SessionStatus.INTERRUPTED and not cancelled
        if interrupted and not over and await self._handoff(session, task) is not None:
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
            record = parse_stored_sandbox_run(stored, session)
            await join_cleanup(
                discard_durable_kept_run(
                    self.app.session_store,
                    session,
                    record,
                    docker_path=self.docker_path,
                    sandbox_broker=self.sandbox_broker,
                    runner=self.runner,
                )
            )
            return False
        if interrupted:
            record = parse_stored_sandbox_run(stored, session)
            if not await self.app.session_store.event_exists(
                EventQuery(
                    session_id=session.id,
                    event_type=EventType.SESSION_INTERRUPTED,
                    limit=1,
                )
            ):
                rc = await join_cleanup(
                    stop_durable_sandbox_run(
                        record,
                        record.controller_epoch,
                        docker_path=self.docker_path,
                        sandbox_broker=self.sandbox_broker,
                        runner=self.runner,
                    )
                )
                if rc != 0:
                    raise ExternalAgentError("The kept CLI was not confirmed stopped.")
                await _publish_missing_interrupted_events(self.app, session)
            await join_cleanup(
                discard_durable_kept_run(
                    self.app.session_store,
                    session,
                    record,
                    docker_path=self.docker_path,
                    sandbox_broker=self.sandbox_broker,
                    runner=self.runner,
                )
            )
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
                raise _Stopping
            raise _Left("it wasn't rejoined")
        await self._rejoin(session, task)
        return True

    async def _handoff(self, session: Session, task: Task) -> str | None:
        if task.worker_id is not None or task.interrupted_handoff_id is None:
            return None
        receipt = await self.task_store.load_interrupted_task_handoff_receipt(
            task.id, task.interrupted_handoff_id
        )
        if receipt is None or receipt.request.parked != kept_run_wait(session):
            return None
        return receipt.request.handoff_id

    async def _settle(self, session: Session) -> None:
        await recover_external_agent_run(
            self.app,
            session.id,
            evidence_id=f"kept-run:{session.instance_id}:{session.run_epoch}",
            sandbox_broker=self.sandbox_broker,
            runner=self.runner,
            docker_path=self.docker_path,
        )

    async def _take_from_its_worker(self, session: Session, task: Task) -> None:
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

    async def _handle(self, app: CayuApp, owned: Task, worker_id: str) -> TaskHandlerOutcome | None:
        stop = process_stop_event()
        if stop is None or not owned.restartable:
            return await self.handler(app, owned, worker_id)
        me = asyncio.current_task()
        assert me is not None
        cut = HandlerCut(owned.id, me)

        async def watch() -> None:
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
        handoff_id = await self._handoff(session, task)
        if handoff_id is None:
            raise _Left("its task waits for something else")

        async def rejoins() -> bool:
            now = await self.app.session_store.load(session.id)
            return (
                now is not None
                and now.instance_id == session.instance_id
                and now.status is SessionStatus.RUNNING
            )

        async def step(app: CayuApp, owned: Task, worker_id: str) -> TaskHandlerOutcome | None:
            try:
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
                return
            raise _Left(
                "its task can't be claimed now, for example because another task with the same "
                "concurrency key runs"
            )


@dataclass(frozen=True)
class KeptRunInfo:
    """What is known about one kept run (local ``keep_in`` directory or durable sandbox record).

    Never exposes prompts, tool outputs, log contents, signing keys, or the keeper's control nonce.
    """

    session_id: str
    instance_id: str | None
    directory: Path | None
    state_directory: Path | None
    age_seconds: float
    created_at: datetime
    expires_at: datetime | None
    deadline_passed: bool | None
    same_host: bool | None
    cli_running: bool | None
    controller_pid: int | None
    controller_alive: bool | None
    session_exists: bool | None
    session_status: SessionStatus | None
    session_matches_instance: bool | None
    corrupt: bool
    can_drop: bool
    drop_refusal: str | None
    backend: str = "local"
    container_id: str | None = None
    sandbox_id: str | None = None
    keeper_command_id: str | None = None


# Derived from the keeper's 20ms lock-wait step (_keeper.py); long enough to outlast a
# single synchronous LOCK_SH probe from concurrent list_kept_runs without delaying a real
# keeper/guard refusal.
_LOCK_PROBE_RETRY_S = 0.2
_LOCK_PROBE_STEP_S = 0.01
_KEEPER_RUNNING_REFUSAL = (
    "The kept run's CLI keeper or guard is still running; use "
    "rejoin_external_agent_run or recover_external_agent_run, or wait for its deadline."
)
_KEPT_RUN_EXACT_MARKERS = frozenset({"run.json", "run.new", "controller", "lock", "log", "control"})
_KEPT_RUN_PREFIX_MARKER = re.compile(r"^(?:cli|joined|read)-[0-9]+\Z")


@dataclass(frozen=True)
class _ScannedKeptRun:
    session_id: str
    instance_id: str | None
    directory: Path
    state_directory: Path | None
    age_seconds: float
    created_at: datetime
    expires_at: datetime | None
    deadline_passed: bool | None
    same_host: bool | None
    cli_running: bool | None
    controller_pid: int | None
    controller_alive: bool | None
    corrupt: bool
    unsafe_reason: str | None


def _require_posix() -> None:
    if os.name != "posix":
        raise ExternalAgentError("keep_in is POSIX only.")


def _open_keep_in_root(keep_in: str | os.PathLike[str]) -> tuple[int, Path] | None:
    """Open ``keep_in`` without following a leaf symlink and verify ownership and mode.

    Returns ``None`` when ``keep_in`` does not exist.
    """

    _require_posix()
    raw = os.fspath(keep_in)
    if not raw or "\x00" in raw:
        raise ValueError("keep_in must be a non-empty path.")
    trimmed = raw.rstrip("/") or "/"
    try:
        root_fd = os.open(trimmed, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            raise ValueError("keep_in must be a directory, not a symbolic link.") from None
        raise
    try:
        found = os.fstat(root_fd)
        if found.st_uid != os.geteuid() or found.st_mode & 0o022:
            raise ExternalAgentError(
                "keep_in must be a directory that only the current user can write."
            )
        root = Path(raw).resolve(strict=True)
        if not os.path.samestat(found, os.lstat(root)):
            raise ValueError("keep_in changed while it was being opened.")
    except BaseException:
        os.close(root_fd)
        raise
    return root_fd, root


def _validate_session_dir_name(session_id: str) -> str:
    if (
        not isinstance(session_id, str)
        or not session_id
        or session_id in {".", ".."}
        or "/" in session_id
        or "\\" in session_id
        or "\x00" in session_id
        or session_id.startswith("state-")
    ):
        raise ValueError("session_id must be a single kept run directory name.")
    return session_id


def _has_kept_run_marker(run_fd: int) -> bool:
    """Whether ``run_fd`` contains at least one non-directory kept-run file."""

    try:
        entries = os.listdir(run_fd)
    except OSError:
        return False
    for entry in entries:
        if entry in _KEPT_RUN_EXACT_MARKERS or _KEPT_RUN_PREFIX_MARKER.match(entry):
            try:
                found = os.lstat(entry, dir_fd=run_fd)
            except OSError:
                continue
            if not stat.S_ISDIR(found.st_mode):
                return True
    return False


def _companion_state_names(run_data: dict[str, Any] | None) -> tuple[str, ...]:
    """Extract safe sibling ``state-*`` basenames from ``run.json['directories']``."""

    if run_data is None:
        return ()
    raw_dirs = run_data.get("directories")
    if not isinstance(raw_dirs, list):
        return ()
    names: list[str] = []
    seen: set[str] = set()
    for entry in raw_dirs:
        if not isinstance(entry, str) or not entry or "\\" in entry or "\x00" in entry:
            continue
        parsed = PurePosixPath(entry)
        if ".." in parsed.parts:
            continue
        name = parsed.name
        if (
            not name.startswith("state-")
            or len(name) <= len("state-")
            or "/" in name
            or name in {".", ".."}
            or name in seen
        ):
            continue
        seen.add(name)
        names.append(name)
    return tuple(names)


def _resolve_companion_state_dir(
    root_fd: int, root: Path, name: str, *, strict_symlink: bool
) -> Path | None:
    """Verify ``root / name`` is a direct non-symlink directory owned by this user."""

    try:
        state_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
    except FileNotFoundError:
        return None
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR):
            if strict_symlink:
                raise ValueError(
                    f"Companion state entry {name!r} is a symbolic link or not a directory."
                ) from None
            return None
        raise
    try:
        found = os.fstat(state_fd)
        if found.st_uid != os.geteuid() or found.st_mode & 0o022:
            if strict_symlink:
                raise ValueError(
                    f"Companion state directory {name!r} must belong to this user and not be "
                    "writable by others."
                )
            return None
        candidate = root / name
        if not os.path.samestat(found, os.lstat(candidate)):
            if strict_symlink:
                raise ValueError(f"Companion state directory {name!r} changed while verified.")
            return None
        return candidate
    finally:
        os.close(state_fd)


def _read_run_json(run_fd: int) -> tuple[dict[str, Any] | None, float | None, bool]:
    """Read ``run.json`` via ``O_NOFOLLOW``. Returns ``(data, mtime, corrupt)``."""

    try:
        fd = os.open("run.json", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=run_fd)
    except FileNotFoundError:
        return None, None, True
    except OSError:
        return None, None, True
    try:
        mtime = os.fstat(fd).st_mtime
        with os.fdopen(fd, "rb") as file:
            raw = file.read()
    except OSError:
        return None, None, True
    try:
        parsed = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None, mtime, True
    if not isinstance(parsed, dict):
        return None, mtime, True
    corrupt = not (
        isinstance(parsed.get("instance_id"), str)
        and isinstance(parsed.get("host"), str)
        and isinstance(parsed.get("nonce"), str)
    )
    return parsed, mtime, corrupt


def _parse_timestamp(value: Any) -> datetime | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(value):
        try:
            return datetime.fromtimestamp(float(value), tz=UTC)
        except (OSError, OverflowError, ValueError):
            return None
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
        return parsed.replace(tzinfo=UTC) if parsed.tzinfo is None else parsed.astimezone(UTC)
    return None


def _parse_expires_at(run_data: dict[str, Any] | None) -> datetime | None:
    if run_data is None:
        return None
    parsed = _parse_timestamp(run_data.get("expires_at"))
    if parsed is not None:
        return parsed
    raw_deadline = run_data.get("deadline")
    if isinstance(raw_deadline, dict):
        try:
            deadline = ExecutionDeadline.model_validate(raw_deadline)
        except ValueError:
            return None
        return deadline.expires_at
    return None


def _read_controller_state(
    run_fd: int, current_host: str | None
) -> tuple[int | None, bool | None, bool, str | None]:
    """Inspect ``controller`` without taking ``flock`` so ``RunClaim`` never contends."""

    try:
        fd = os.open("controller", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=run_fd)
    except FileNotFoundError:
        return None, False, False, None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return None, None, True, "The run's controller file is a symbolic link."
        return None, None, True, None
    try:
        data = os.pread(fd, 4096, 0)
    except OSError:
        return None, None, True, None
    finally:
        os.close(fd)
    if not data:
        return None, False, False, None
    holder = _identity(data)
    if holder is None:
        return None, None, True, None
    if current_host is None or holder.host_boot_id != current_host:
        return holder.pid, None, False, None
    liveness = process_liveness(holder)
    if liveness == "alive":
        return holder.pid, True, False, None
    if liveness == "dead":
        return holder.pid, False, False, None
    return holder.pid, None, False, None


def _inspect_log(run_fd: int) -> tuple[bool, bool, bool]:
    """Inspect ``log`` frames without exposing content. Returns ``(exists, has_end, corrupt)``."""

    from cayu.external_agents import _keeper

    try:
        fd = os.open("log", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=run_fd)
    except FileNotFoundError:
        return False, False, False
    except OSError:
        return False, False, True
    try:
        with os.fdopen(fd, "rb") as log_file:
            for kind, _ in _keeper.frames(log_file):
                if kind == _keeper.END:
                    return True, True, False
            return True, False, False
    except _keeper.UnreadableRun:
        return True, False, True
    except OSError:
        return True, False, True


def _probe_control_socket(run_fd: int, directory: Path, nonce: str) -> bool:
    """Connect to the keeper's ``control`` socket, verify ``nonce``, and close immediately."""

    if sys.platform == "linux":
        target = f"/proc/self/fd/{run_fd}/control"
    else:
        candidate = str(directory / "control")
        if len(os.fsencode(candidate)) >= 104:
            return False
        target = candidate
    nonce_bytes = nonce.encode("utf-8")
    if not nonce_bytes:
        return False
    connection = socket.socket(socket.AF_UNIX)
    connection.settimeout(0.5)
    try:
        connection.connect(target)
        greeting = b""
        while len(greeting) < len(nonce_bytes):
            piece = connection.recv(len(nonce_bytes) - len(greeting))
            if not piece:
                break
            greeting += piece
        return greeting == nonce_bytes
    except OSError:
        return False
    finally:
        connection.close()


def _lock_entry_unsafe_reason(run_fd: int) -> str | None:
    """Check whether ``lock`` is a symbolic link without taking any lock."""

    try:
        found = os.lstat("lock", dir_fd=run_fd)
    except FileNotFoundError:
        return None
    except OSError:
        return None
    if stat.S_ISLNK(found.st_mode):
        return "The run's lock file is a symbolic link."
    return None


def _probe_lock_held(run_fd: int) -> bool:
    """Check whether a keeper or guard currently holds ``lock`` on this kernel."""

    import fcntl

    try:
        fd = os.open("lock", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=run_fd)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    except OSError:
        return False
    finally:
        os.close(fd)
    return False


def _scan_kept_runs_sync(keep_in: str | os.PathLike[str]) -> list[_ScannedKeptRun]:
    opened = _open_keep_in_root(keep_in)
    if opened is None:
        return []
    root_fd, root = opened
    now = datetime.now(UTC)
    current_identity = current_process_identity()
    current_host = None if current_identity is None else current_identity.host_boot_id
    results: list[_ScannedKeptRun] = []
    try:
        entries = sorted(os.listdir(root_fd))
        for name in entries:
            if name.startswith("state-"):
                continue
            try:
                entry_stat = os.lstat(name, dir_fd=root_fd)
            except OSError:
                continue
            if stat.S_ISLNK(entry_stat.st_mode) or not stat.S_ISDIR(entry_stat.st_mode):
                continue
            try:
                run_fd = os.open(name, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd)
            except OSError:
                continue
            try:
                if not _has_kept_run_marker(run_fd):
                    continue
                run_stat = os.fstat(run_fd)
                directory = root / name
                dir_mtime = datetime.fromtimestamp(run_stat.st_mtime, tz=UTC)
                if run_stat.st_uid != os.geteuid() or run_stat.st_mode & 0o022:
                    results.append(
                        _ScannedKeptRun(
                            session_id=name,
                            instance_id=None,
                            directory=directory,
                            state_directory=None,
                            age_seconds=max(0.0, (now - dir_mtime).total_seconds()),
                            created_at=dir_mtime,
                            expires_at=None,
                            deadline_passed=None,
                            same_host=None,
                            cli_running=None,
                            controller_pid=None,
                            controller_alive=None,
                            corrupt=True,
                            unsafe_reason=(
                                "The run directory must belong to this user and not be "
                                "writable by others."
                            ),
                        )
                    )
                    continue

                run_data, run_mtime, run_corrupt = _read_run_json(run_fd)
                instance_id = (
                    run_data["instance_id"]
                    if run_data is not None and isinstance(run_data.get("instance_id"), str)
                    else None
                )
                run_host = (
                    run_data["host"]
                    if run_data is not None and isinstance(run_data.get("host"), str)
                    else None
                )
                nonce = (
                    run_data["nonce"]
                    if run_data is not None and isinstance(run_data.get("nonce"), str)
                    else None
                )
                same_host = (
                    None if run_host is None or current_host is None else (run_host == current_host)
                )

                created_at = (
                    _parse_timestamp(run_data.get("created_at")) if run_data is not None else None
                )
                if created_at is None:
                    created_at = (
                        datetime.fromtimestamp(run_mtime, tz=UTC)
                        if run_mtime is not None
                        else dir_mtime
                    )
                age_seconds = max(0.0, (now - created_at).total_seconds())
                expires_at = _parse_expires_at(run_data)
                deadline_passed = None if expires_at is None else (now >= expires_at)

                state_directory: Path | None = None
                unsafe_reason: str | None = None
                state_corrupt = False
                for state_name in _companion_state_names(run_data):
                    try:
                        found_state = _resolve_companion_state_dir(
                            root_fd, root, state_name, strict_symlink=True
                        )
                    except ValueError as exc:
                        state_corrupt = True
                        if unsafe_reason is None:
                            unsafe_reason = str(exc)
                        continue
                    if found_state is not None and state_directory is None:
                        state_directory = found_state

                (
                    controller_pid,
                    controller_alive,
                    controller_corrupt,
                    controller_unsafe,
                ) = _read_controller_state(run_fd, current_host)
                lock_unsafe = _lock_entry_unsafe_reason(run_fd)
                if unsafe_reason is None:
                    unsafe_reason = controller_unsafe or lock_unsafe
                log_exists, has_end, log_corrupt = _inspect_log(run_fd)
                if has_end:
                    cli_running: bool | None = False
                elif (
                    same_host is True and nonce and _probe_control_socket(run_fd, directory, nonce)
                ) or (log_exists and _probe_lock_held(run_fd)):
                    cli_running = True
                elif same_host is True:
                    cli_running = False
                else:
                    cli_running = None

                results.append(
                    _ScannedKeptRun(
                        session_id=name,
                        instance_id=instance_id,
                        directory=directory,
                        state_directory=state_directory,
                        age_seconds=age_seconds,
                        created_at=created_at,
                        expires_at=expires_at,
                        deadline_passed=deadline_passed,
                        same_host=same_host,
                        cli_running=cli_running,
                        controller_pid=controller_pid,
                        controller_alive=controller_alive,
                        corrupt=(
                            run_corrupt
                            or controller_corrupt
                            or log_corrupt
                            or state_corrupt
                            or unsafe_reason is not None
                        ),
                        unsafe_reason=unsafe_reason,
                    )
                )
            finally:
                os.close(run_fd)
    finally:
        os.close(root_fd)
    return results


def _drop_assessment(
    scanned: _ScannedKeptRun,
    *,
    session_store_checked: bool,
    session_exists: bool | None,
    session_status: SessionStatus | None,
    session_matches_instance: bool | None,
    task_refusal: str | None = None,
) -> tuple[bool, str | None]:
    if scanned.unsafe_reason is not None:
        return False, scanned.unsafe_reason
    if scanned.controller_alive is True:
        named = "" if scanned.controller_pid is None else f" (process {scanned.controller_pid})"
        return False, f"controller is still running{named}"
    if scanned.cli_running is True:
        return (
            False,
            "CLI keeper or guard is still running; use rejoin_external_agent_run or "
            "recover_external_agent_run, or wait for its deadline",
        )
    if (
        session_exists is True
        and session_matches_instance is not False
        and session_status is not None
        and session_status not in _ENDED
    ):
        return (
            False,
            f"session is still {session_status.value}; use rejoin_external_agent_run or "
            "recover_external_agent_run",
        )
    if task_refusal is not None:
        return False, task_refusal
    if not session_store_checked:
        return (
            False,
            "no session store was checked; supply session_store or allow_without_session_store=True",
        )
    return True, None


async def _load_session_for_kept_run(
    session_store: SessionStore, session_id: str
) -> Session | None:
    """Load ``session_id`` from ``session_store``, failing closed on store errors."""

    try:
        require_clean_nonblank(session_id, "session_id")
        require_unicode_scalar_text(session_id, "session_id")
    except ValueError:
        return None
    return await session_store.load(session_id)


async def _missing_terminal_event_refusal(
    session_store: SessionStore,
    session: Session | None,
    *,
    run_instance_id: str | None,
) -> str | None:
    """Return a refusal reason when a matching ended session lacks its terminal event."""

    if session is None:
        return None
    if run_instance_id is not None and session.instance_id != run_instance_id:
        return None
    terminal_event = _TERMINAL_EVENTS.get(session.status)
    if terminal_event is None:
        return None
    if await session_store.event_exists(
        EventQuery(session_id=session.id, event_type=terminal_event, limit=1)
    ):
        return None
    return (
        f"session {session.id!r} is {session.status.value} but is missing its "
        f"{terminal_event.value} event; use continue_kept_runs or "
        "recover_external_agent_run to repair it"
    )


async def _unsettled_task_refusal(
    task_store: TaskStore,
    session_id: str,
    *,
    session: Session | None,
    run_instance_id: str | None,
) -> str | None:
    """Return a refusal reason when an unsettled worker task still needs this kept run."""

    if session is None:
        return None
    if run_instance_id is not None and session.instance_id != run_instance_id:
        return None
    try:
        require_clean_nonblank(session_id, "session_id")
        require_unicode_scalar_text(session_id, "session_id")
    except ValueError:
        return None
    tasks = await task_store.list_tasks(TaskQuery(session_id=session_id))
    for task in tasks:
        if task.session_instance_id is not None and task.session_instance_id != session.instance_id:
            continue
        if task.status in TERMINAL_TASK_STATUSES:
            continue
        if session.status is not SessionStatus.INTERRUPTED or task.worker_id is not None:
            return (
                f"task {task.id!r} for this session is still {task.status.value}; use "
                "continue_kept_runs or recover_external_agent_run to settle it"
            )
        if task.interrupted_handoff_id is not None:
            if not declares_parked_handoffs(task_store):
                return (
                    f"task {task.id!r} for this session has an unsettled handoff; use "
                    "continue_kept_runs or recover_external_agent_run to settle it"
                )
            receipt = await task_store.load_interrupted_task_handoff_receipt(
                task.id, task.interrupted_handoff_id
            )
            if receipt is not None and receipt.request.parked == kept_run_wait(session):
                return (
                    f"task {task.id!r} is still parked on this kept run; use "
                    "continue_kept_runs or recover_external_agent_run to settle it"
                )
    return None


async def _probe_durable_cli_running(
    stored: StoredKeptExternalRun,
    *,
    docker_path: str | None,
    sandbox_broker: SandboxBrokerClient | None,
    runner: Runner | RunnerHandle | None = None,
) -> bool | None:
    from cayu.external_agents._sandbox_kept import (
        BROKERED_SANDBOX_BACKEND,
        DOCKER_BACKEND,
        SIDECAR_RUNNER_BACKEND,
        docker_find_kept_run,
        parse_stored_sandbox_run,
        runner_find_kept_run,
        unwrap_runner,
    )

    if stored.backend == DOCKER_BACKEND:
        docker = docker_path or shutil.which("docker")
        if docker is None:
            return None
        try:
            record = parse_stored_sandbox_run(stored)
            alive, _ = await docker_find_kept_run(docker, record)
            return alive
        except Exception:
            return None
    if stored.backend == BROKERED_SANDBOX_BACKEND:
        sandbox_id = stored.locator.get("sandbox_id")
        if not isinstance(sandbox_id, str) or not sandbox_id:
            return None
        broker = sandbox_broker
        if runner is not None:
            from cayu.sandbox_broker.runner import BrokeredSandboxRunner

            inner = unwrap_runner(runner)
            if isinstance(inner, BrokeredSandboxRunner) and inner.sandbox_id == sandbox_id:
                broker = inner.broker
        if broker is None:
            return None
        from cayu.sandbox_broker.client import SandboxBrokerError, SandboxNotFoundError

        try:
            sandbox = await broker.get(sandbox_id)
        except SandboxNotFoundError:
            return False
        except Exception:
            return None
        if sandbox.status != "ready":
            return False
        keeper_cmd = stored.locator.get("keeper_command_id")
        if isinstance(keeper_cmd, str) and keeper_cmd:
            try:
                cmd = await broker.get_command(sandbox_id, keeper_cmd, wait_seconds=0)
                return not cmd.finished
            except SandboxBrokerError as error:
                if error.status == 404 or error.code == "command_not_found":
                    return False
                return None
            except Exception:
                return None
        return None
    if runner is not None:
        if stored.backend == SIDECAR_RUNNER_BACKEND:
            from cayu.runners._sidecar_runner import SidecarProtocolRunner

            inner = unwrap_runner(runner)
            if not isinstance(inner, SidecarProtocolRunner):
                return None
            expected_resource = stored.locator.get("resource_id")
            if expected_resource and getattr(inner, "_resource_id", None) != expected_resource:
                return None
            keeper_cmd = stored.locator.get("keeper_command_id")
            if not getattr(inner, "_owner_claimed", False) and (
                not isinstance(keeper_cmd, str)
                or keeper_cmd not in getattr(inner, "_carry_requested", ())
            ):
                # Probing through an unclaimed sidecar without carry_commands would claim
                # the sidecar and cancel a still-running keeper; refuse to assume it stopped.
                return None
        discover = getattr(runner, "interactive_process_capability", None)
        capability = None if discover is None else discover()
        if capability is None:
            return None
        try:
            record = parse_stored_sandbox_run(stored)
            alive, _ = await runner_find_kept_run(capability, record)
            return alive
        except Exception:
            return None
    return None


async def _list_durable_kept_runs(
    session_store: SessionStore,
    *,
    task_store: TaskStore | None = None,
    sandbox_broker: SandboxBrokerClient | None = None,
    runner: Runner | RunnerHandle | None = None,
    docker_path: str | None = None,
) -> list[KeptRunInfo]:
    stored_runs = await session_store.list_kept_external_runs()
    now = datetime.now(UTC)
    infos: list[KeptRunInfo] = []
    for stored in stored_runs:
        current = await _load_session_for_kept_run(session_store, stored.session_id)
        if current is None:
            session_exists = False
            session_status = None
            session_matches_instance: bool | None = None
        else:
            session_exists = True
            session_status = current.status
            session_matches_instance = current.instance_id == stored.instance_id
        settlement_refusal: str | None = None
        if current is not None:
            settlement_refusal = await _missing_terminal_event_refusal(
                session_store, current, run_instance_id=stored.instance_id
            )
        if settlement_refusal is None and task_store is not None and current is not None:
            settlement_refusal = await _unsettled_task_refusal(
                task_store,
                stored.session_id,
                session=current,
                run_instance_id=stored.instance_id,
            )
        cli_running = await _probe_durable_cli_running(
            stored,
            docker_path=docker_path,
            sandbox_broker=sandbox_broker,
            runner=runner,
        )
        deadline_passed = now >= stored.expires_at
        can_drop = True
        drop_refusal: str | None = None
        if cli_running is True:
            can_drop = False
            drop_refusal = (
                "CLI keeper or guard is still running; use rejoin_external_agent_run or "
                "recover_external_agent_run, or wait for its deadline"
            )
        elif cli_running is None:
            can_drop = False
            drop_refusal = (
                "CLI liveness could not be verified; pass the run's sandbox_broker, runner, "
                "or docker_path so its state can be checked before dropping"
            )
        elif (
            session_exists
            and session_matches_instance is not False
            and session_status is not None
            and session_status not in _ENDED
        ):
            can_drop = False
            drop_refusal = (
                f"session is still {session_status.value}; use rejoin_external_agent_run or "
                "recover_external_agent_run"
            )
        elif settlement_refusal is not None:
            can_drop = False
            drop_refusal = settlement_refusal
        loc = stored.locator
        container_id = loc.get("container_id") if isinstance(loc.get("container_id"), str) else None
        sandbox_id = loc.get("sandbox_id") if isinstance(loc.get("sandbox_id"), str) else None
        keeper_command_id = (
            loc.get("keeper_command_id") if isinstance(loc.get("keeper_command_id"), str) else None
        )
        infos.append(
            KeptRunInfo(
                session_id=stored.session_id,
                instance_id=stored.instance_id,
                directory=None,
                state_directory=None,
                age_seconds=max(0.0, (now - stored.created_at).total_seconds()),
                created_at=stored.created_at,
                expires_at=stored.expires_at,
                deadline_passed=deadline_passed,
                same_host=None,
                cli_running=cli_running,
                controller_pid=None,
                controller_alive=None,
                session_exists=session_exists,
                session_status=session_status,
                session_matches_instance=session_matches_instance,
                corrupt=False,
                can_drop=can_drop,
                drop_refusal=drop_refusal,
                backend=stored.backend,
                container_id=container_id,
                sandbox_id=sandbox_id,
                keeper_command_id=keeper_command_id,
            )
        )
    return infos


async def list_kept_runs(
    keep_in: str | os.PathLike[str] | None = None,
    *,
    session_store: SessionStore | None = None,
    task_store: TaskStore | None = None,
    sandbox_broker: SandboxBrokerClient | None = None,
    runner: Runner | RunnerHandle | None = None,
    docker_path: str | None = None,
) -> list[KeptRunInfo]:
    """List kept runs in ``keep_in`` (local disk) or ``session_store`` (durable sandbox runs).

    Pass ``keep_in`` to inspect a local directory, or omit ``keep_in`` (``None``)
    with ``session_store`` to list durable sandbox-kept runs. Never exposes
    prompts, tool outputs, log contents, signing keys, or control nonces.
    """

    if keep_in is None:
        if session_store is None:
            raise ValueError("list_kept_runs requires either keep_in or session_store.")
        return await _list_durable_kept_runs(
            session_store,
            task_store=task_store,
            sandbox_broker=sandbox_broker,
            runner=runner,
            docker_path=docker_path,
        )
    scanned_runs = await asyncio.to_thread(_scan_kept_runs_sync, keep_in)
    infos: list[KeptRunInfo] = []
    for scanned in scanned_runs:
        session_exists: bool | None = None
        session_status: SessionStatus | None = None
        session_matches_instance: bool | None = None
        current: Session | None = None
        if session_store is not None:
            current = await _load_session_for_kept_run(session_store, scanned.session_id)
            if current is None:
                session_exists = False
            else:
                session_exists = True
                session_status = current.status
                session_matches_instance = (
                    None
                    if scanned.instance_id is None
                    else (current.instance_id == scanned.instance_id)
                )
        settlement_refusal: str | None = None
        if session_store is not None and current is not None:
            settlement_refusal = await _missing_terminal_event_refusal(
                session_store,
                current,
                run_instance_id=scanned.instance_id,
            )
        if settlement_refusal is None and task_store is not None and current is not None:
            settlement_refusal = await _unsettled_task_refusal(
                task_store,
                scanned.session_id,
                session=current,
                run_instance_id=scanned.instance_id,
            )
        can_drop, drop_refusal = _drop_assessment(
            scanned,
            session_store_checked=session_store is not None,
            session_exists=session_exists,
            session_status=session_status,
            session_matches_instance=session_matches_instance,
            task_refusal=settlement_refusal,
        )
        infos.append(
            KeptRunInfo(
                session_id=scanned.session_id,
                instance_id=scanned.instance_id,
                directory=scanned.directory,
                state_directory=scanned.state_directory,
                age_seconds=scanned.age_seconds,
                created_at=scanned.created_at,
                expires_at=scanned.expires_at,
                deadline_passed=scanned.deadline_passed,
                same_host=scanned.same_host,
                cli_running=scanned.cli_running,
                controller_pid=scanned.controller_pid,
                controller_alive=scanned.controller_alive,
                session_exists=session_exists,
                session_status=session_status,
                session_matches_instance=session_matches_instance,
                corrupt=scanned.corrupt,
                can_drop=can_drop,
                drop_refusal=drop_refusal,
            )
        )
    return infos


def _remove_tree(path: Path) -> None:
    if path.is_symlink():
        raise ValueError("Refusing to remove a symbolic link.")
    with suppress(FileNotFoundError):
        shutil.rmtree(path)


async def _drop_durable_kept_run(
    session_id: str,
    *,
    session_store: SessionStore,
    task_store: TaskStore | None = None,
    sandbox_broker: SandboxBrokerClient | None = None,
    runner: Runner | RunnerHandle | None = None,
    docker_path: str | None = None,
) -> bool:
    from cayu.external_agents._sandbox_kept import (
        parse_stored_sandbox_run,
        stop_durable_sandbox_run,
    )

    stored = await session_store.load_kept_external_run(session_id)
    if stored is None:
        return False
    current = await _load_session_for_kept_run(session_store, session_id)
    if (
        current is not None
        and current.status not in _ENDED
        and current.instance_id == stored.instance_id
    ):
        raise ValueError(
            f"Session {session_id!r} is still {current.status.value}; use "
            "rejoin_external_agent_run or recover_external_agent_run instead of "
            "dropping its kept run."
        )
    if current is not None:
        missing_event_refusal = await _missing_terminal_event_refusal(
            session_store, current, run_instance_id=stored.instance_id
        )
        if missing_event_refusal is not None:
            raise ValueError(missing_event_refusal)
    if task_store is not None and current is not None:
        task_refusal = await _unsettled_task_refusal(
            task_store, session_id, session=current, run_instance_id=stored.instance_id
        )
        if task_refusal is not None:
            raise ValueError(task_refusal)
    cli_running = await _probe_durable_cli_running(
        stored,
        docker_path=docker_path,
        sandbox_broker=sandbox_broker,
        runner=runner,
    )
    if cli_running is True:
        raise ValueError(_KEEPER_RUNNING_REFUSAL)
    if cli_running is None:
        raise ValueError(
            "CLI liveness could not be verified; pass the run's sandbox_broker, runner, "
            "or docker_path before dropping."
        )
    claimed_row = await session_store.claim_kept_external_run(
        session_id,
        instance_id=stored.instance_id,
        expected_epoch=stored.controller_epoch,
        new_epoch=stored.controller_epoch + 1,
        owner_token=secrets.token_hex(16),
    )
    if claimed_row is None:
        raise ValueError("Another controller modified this kept run concurrently.")
    record = parse_stored_sandbox_run(claimed_row)
    rc = await stop_durable_sandbox_run(
        record,
        record.controller_epoch,
        docker_path=docker_path,
        sandbox_broker=sandbox_broker,
        runner=runner,
    )
    if rc != 0:
        raise ExternalAgentError("The kept sandbox resources could not be confirmed stopped.")
    return await session_store.delete_kept_external_run(session_id, instance_id=stored.instance_id)


async def drop_kept_run(
    keep_in: str | os.PathLike[str] | None,
    session_id: str,
    *,
    session_store: SessionStore | None = None,
    task_store: TaskStore | None = None,
    allow_without_session_store: bool = False,
    sandbox_broker: SandboxBrokerClient | None = None,
    runner: Runner | RunnerHandle | None = None,
    docker_path: str | None = None,
) -> bool:
    """Remove one kept run (local ``keep_in`` directory or durable sandbox record).

    Pass ``keep_in`` to drop a local kept-run directory, or ``keep_in=None`` with
    ``session_store`` to drop a durable sandbox-kept run record (and remove its
    stopped/dead container when applicable). Refuses while the matching session
    is still open, lacks its terminal event, has an unsettled worker task, or
    while its CLI keeper is still running.
    """

    if keep_in is None:
        if session_store is None:
            raise ValueError("Dropping a durable kept run (keep_in=None) requires session_store.")
        require_clean_nonblank(session_id, "session_id")
        return await _drop_durable_kept_run(
            session_id,
            session_store=session_store,
            task_store=task_store,
            sandbox_broker=sandbox_broker,
            runner=runner,
            docker_path=docker_path,
        )
    import fcntl

    _require_posix()
    session_id = _validate_session_dir_name(session_id)
    if type(allow_without_session_store) is not bool:
        raise TypeError("allow_without_session_store must be a bool.")
    if session_store is None and not allow_without_session_store:
        raise ValueError(
            "Dropping a kept run requires session_store, or allow_without_session_store=True "
            "when no session store is available."
        )

    opened = _open_keep_in_root(keep_in)
    if opened is None:
        return False
    root_fd, root = opened
    run_fd: int | None = None
    claim: RunClaim | None = None
    lock_fd: int | None = None
    try:
        try:
            run_fd = os.open(
                session_id, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root_fd
            )
        except FileNotFoundError:
            return False
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                raise ValueError("The run directory is a link or not a directory.") from None
            raise

        run_stat = os.fstat(run_fd)
        if run_stat.st_uid != os.geteuid() or run_stat.st_mode & 0o022:
            raise ValueError(
                "The run directory must belong to this user and not be writable by others."
            )
        directory = root / session_id
        try:
            if not os.path.samestat(run_stat, os.lstat(directory)):
                raise ValueError("The run directory changed while it was being verified.")
        except FileNotFoundError:
            return False

        # Refuse unrelated directories BEFORE RunClaim creates a `controller` file in them.
        if not _has_kept_run_marker(run_fd):
            raise ValueError(f"{session_id!r} does not appear to be a kept run directory.")

        try:
            claim = RunClaim(directory)
        except RunHeld:
            raise
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError("The run's controller file is a symbolic link.") from None
            raise
        except ValueError:
            if not directory.exists():
                return False
            raise

        # Re-verify that the directory was not swapped after acquiring RunClaim.
        try:
            if not os.path.samestat(run_stat, os.lstat(directory)):
                raise ValueError("The run directory changed while claiming it.")
        except FileNotFoundError:
            return False

        run_data, _, _ = _read_run_json(run_fd)
        run_instance_id = (
            run_data["instance_id"]
            if run_data is not None and isinstance(run_data.get("instance_id"), str)
            else None
        )
        run_host = (
            run_data["host"]
            if run_data is not None and isinstance(run_data.get("host"), str)
            else None
        )
        nonce = (
            run_data["nonce"]
            if run_data is not None and isinstance(run_data.get("nonce"), str)
            else None
        )
        current_identity = current_process_identity()
        current_host = None if current_identity is None else current_identity.host_boot_id
        same_host = run_host is not None and current_host is not None and run_host == current_host

        # Defense-in-depth probe: catches a live keeper even if ``lock`` was unlinked, and
        # refuses immediately without waiting on the lock-probe retry window.
        if same_host and nonce and _probe_control_socket(run_fd, directory, nonce):
            raise ValueError(_KEEPER_RUNNING_REFUSAL)

        # Open an existing ``lock`` without O_CREAT so a refused drop leaves no new file on
        # disk; holding RunClaim already prevents any controller from starting a new keeper.
        try:
            lock_fd = os.open("lock", os.O_RDWR | os.O_NOFOLLOW, dir_fd=run_fd)
        except FileNotFoundError:
            lock_fd = None
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise ValueError("The run's lock file is a symbolic link.") from None
            if exc.errno == errno.EACCES:
                lock_fd = os.open("lock", os.O_RDONLY | os.O_NOFOLLOW, dir_fd=run_fd)
            else:
                raise

        if lock_fd is not None:
            retry_until = time.monotonic() + _LOCK_PROBE_RETRY_S
            while True:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if same_host and nonce and _probe_control_socket(run_fd, directory, nonce):
                        raise ValueError(_KEEPER_RUNNING_REFUSAL) from None
                    if time.monotonic() >= retry_until:
                        raise ValueError(_KEEPER_RUNNING_REFUSAL) from None
                    await asyncio.sleep(_LOCK_PROBE_STEP_S)

        companion_dirs: list[Path] = []
        for state_name in _companion_state_names(run_data):
            resolved_state = _resolve_companion_state_dir(
                root_fd, root, state_name, strict_symlink=True
            )
            if resolved_state is not None:
                companion_dirs.append(resolved_state)

        current: Session | None = None
        if session_store is not None:
            current = await _load_session_for_kept_run(session_store, session_id)
            if (
                current is not None
                and current.status not in _ENDED
                and (run_instance_id is None or current.instance_id == run_instance_id)
            ):
                raise ValueError(
                    f"Session {session_id!r} is still {current.status.value}; use "
                    "rejoin_external_agent_run or recover_external_agent_run instead of "
                    "dropping its kept run."
                )

        if session_store is not None and current is not None:
            missing_event_refusal = await _missing_terminal_event_refusal(
                session_store,
                current,
                run_instance_id=run_instance_id,
            )
            if missing_event_refusal is not None:
                raise ValueError(missing_event_refusal)

        if task_store is not None and current is not None:
            task_refusal = await _unsettled_task_refusal(
                task_store,
                session_id,
                session=current,
                run_instance_id=run_instance_id,
            )
            if task_refusal is not None:
                raise ValueError(task_refusal)

        # Delete companion state-* directories first while holding both locks so a crash
        # mid-drop leaves the run directory visible in list_kept_runs for an idempotent retry.
        for state_dir in companion_dirs:
            await asyncio.to_thread(_remove_tree, state_dir)
        with suppress(FileNotFoundError):
            os.unlink("run.json", dir_fd=run_fd)
        await asyncio.to_thread(_remove_tree, directory)
        return True
    finally:
        if lock_fd is not None:
            os.close(lock_fd)
        if claim is not None:
            claim.release()
        if run_fd is not None:
            os.close(run_fd)
        os.close(root_fd)

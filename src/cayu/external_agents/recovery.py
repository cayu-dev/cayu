"""Explicit recovery after a supervisor has stopped an abandoned harness."""

from __future__ import annotations

import asyncio
import os
import secrets
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from datetime import UTC, datetime
from hashlib import sha256
from pathlib import Path
from typing import TYPE_CHECKING

from cayu.applications import CayuApp
from cayu.events import Event, EventType
from cayu.external_agents._authority import cancel_run_once, confirm_quiescence
from cayu.external_agents._kept import (
    STOP_TIMEOUT_S,
    RunRecord,
    claimed,
    discard_kept_run,
    kept_run_wait,
    read_run,
    stop_kept_run,
)
from cayu.external_agents._sandbox_kept import (
    SandboxRunRecord,
    discard_durable_kept_run,
    parse_stored_sandbox_run,
    stop_durable_sandbox_run,
)
from cayu.external_agents.base import ExternalAgentError
from cayu.external_agents.environment import join_cleanup
from cayu.runtime.application_lifecycle import _admitted_entrance
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.invocation import session_invocation_from_task
from cayu.sessions.records import Session, SessionStatus
from cayu.tasks import Task, TaskInterruptedHandoffConflict, TaskQuery, TaskStatus
from cayu.tasks._cancellation import _task_cancellation_requested
from cayu.tasks.abandoned import _declaring_worker_actor
from cayu.tasks.handoff import interrupted_task_handoff_request
from cayu.tasks.scheduling import TaskScheduleCancelRequest
from cayu.tasks.store import TaskStore

if TYPE_CHECKING:
    from cayu.runners.base import Runner
    from cayu.sandbox_broker.client import SandboxBrokerClient
    from cayu.tools.base import RunnerHandle

_SETTLED_TASK_STATUSES = frozenset({TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED})
_TERMINAL_EVENTS = {
    SessionStatus.COMPLETED: EventType.SESSION_COMPLETED,
    SessionStatus.FAILED: EventType.SESSION_FAILED,
    SessionStatus.INTERRUPTED: EventType.SESSION_INTERRUPTED,
}


async def _publish_recovery_event(app: CayuApp, event: Event) -> None:
    # Reuse the durable timestamp on retry. Newly discovered unknown spend
    # belongs to the current budget window, not the session's creation time.
    records = await app.session_store.query_events(
        EventQuery(session_id=event.session_id, event_id=event.id, limit=1)
    )
    if records:
        event = event.model_copy(update={"timestamp": records[0].event.timestamp})
    try:
        persisted = await app._event_writer.persist_exact_replay(event)
    except Exception:
        # A concurrent recovery may have won the first timestamp. Replay
        # still verifies every other field rather than adopting its payload.
        records = await app.session_store.query_events(
            EventQuery(session_id=event.session_id, event_id=event.id, limit=1)
        )
        if not records:
            raise
        persisted = await app._event_writer.persist_exact_replay(
            event.model_copy(update={"timestamp": records[0].event.timestamp})
        )
    [delivered] = await app._event_writer.fan_out_persisted([persisted])
    app._session_control.queue_out_of_band_event(delivered)


async def _publish_missing_interrupted_events(app: CayuApp, session: Session) -> None:
    interrupted_id = f"external-crash-interrupt-{session.instance_id}-{session.run_epoch}"
    ended = [
        record
        for record in await app.session_store.query_events(
            EventQuery(
                session_id=session.id,
                event_types=(EventType.SESSION_INTERRUPTED, EventType.SESSION_FAILED),
                limit=2,
            )
        )
        if record.event.id != interrupted_id
    ]
    if ended:
        return
    await _publish_recovery_event(
        app,
        Event(
            id=f"external-crash-usage-{session.instance_id}-{session.run_epoch}",
            type=EventType.MODEL_COMPLETED,
            session_id=session.id,
            agent_name=session.agent_name,
            payload={
                "provider_name": session.provider_name,
                "model": session.model,
                "usage": {},
                "external_agent": True,
                "usage_outcome": "unknown_after_crash",
            },
        ),
    )
    await _publish_recovery_event(
        app,
        Event(
            id=interrupted_id,
            type=EventType.SESSION_INTERRUPTED,
            session_id=session.id,
            agent_name=session.agent_name,
            payload={
                "external_agent": True,
                "reason": "supervisor_recovered_external_harness",
            },
        ),
    )


async def lease_left(task_store: TaskStore, task: Task) -> float:
    """Seconds until the lease of the task's worker expires, by the clock that decides it."""

    assert task.lease_expires_at is not None
    now = await task_store.lease_clock() if task_store.supports_lease_clock else datetime.now(UTC)
    return (task.lease_expires_at - now).total_seconds()


@_admitted_entrance
async def recover_external_agent_run(
    app: CayuApp,
    session_id: str,
    *,
    quiesce: Callable[[Session], Awaitable[None]] | None = None,
    evidence_id: str,
    keep_in: str | os.PathLike[str] | None = None,
    sandbox_broker: SandboxBrokerClient | None = None,
    runner: Runner | RunnerHandle | None = None,
    docker_path: str | None = None,
) -> Session:
    """Settle an abandoned unleased external run after positive quiescence.

    ``quiesce`` must stop and join the original service process, guest process
    tree and gateway requests, or validate a supervisor receipt proving that
    they are already stopped. Lease expiry is insufficient. It must raise if
    it cannot establish that fact. The receipt identifier enters the audit log.
    Worker-owned tasks keep their separate exact-lease recovery contract; this
    helper refuses them, except for a run that was kept, and for one whose cancellation
    was still pending when its worker's lease expired. Schedule a fresh run after
    successful recovery.

    For a run whose launcher had ``keep_in``, pass that directory in place of ``quiesce``:
    its keeper stops the CLI, and the run's files are deleted once it is settled. For a
    sandbox-kept run (``docker_agent_launch(..., keep=True)`` or
    ``runner_agent_launch(..., keep=True)``), omit both ``quiesce`` and ``keep_in`` (supply
    ``sandbox_broker`` or ``runner`` for remote runners). It raises ``ValueError`` and
    changes nothing while another process has the run, or while the lease of the task's
    worker hasn't expired.
    """
    if quiesce is not None and keep_in is not None:
        raise ValueError("External recovery takes either quiesce or keep_in.")
    durable_stored = None
    if quiesce is None and keep_in is None:
        try:
            durable_stored = await app.session_store.load_kept_external_run(session_id)
        except NotImplementedError:
            durable_stored = None
        if durable_stored is None:
            raise ValueError("External recovery takes either quiesce or keep_in.")
    if not evidence_id.strip() or len(evidence_id) > 512:
        raise ValueError("External recovery requires a bounded quiescence evidence ID.")
    if app.task_store is None:
        raise ValueError("External recovery requires the original task store.")
    session = await app.session_store.load(session_id)
    if session is None or session.runtime_name != "external_agent":
        raise ValueError("External recovery requires an existing external-agent session.")
    is_kept_recovery = keep_in is not None or durable_stored is not None
    tasks = await app.task_store.list_tasks(TaskQuery(session_id=session_id))
    if any(
        (
            task.status not in _SETTLED_TASK_STATUSES
            and (
                (
                    not is_kept_recovery
                    and task.worker_id is not None
                    and not _task_cancellation_requested(task)
                )
                or (
                    not is_kept_recovery
                    and task.restartable
                    and task.interrupted_handoff_id is None
                )
            )
        )
        or task.retry_series is not None
        or task.work_contract is not None
        for task in tasks
    ):
        raise ValueError("Worker-owned external tasks require exact-lease task recovery.")
    terminal_event = _TERMINAL_EVENTS.get(session.status)
    if (
        terminal_event is not None
        and all(task.status in _SETTLED_TASK_STATUSES for task in tasks)
        and await app.session_store.event_exists(
            EventQuery(session_id=session_id, event_type=terminal_event, limit=1)
        )
    ):
        if keep_in is not None and (Path(keep_in) / session.id).exists():
            with claimed(Path(keep_in).resolve() / session.id):
                await join_cleanup(
                    discard_kept_run(app.session_store, session, read_run(keep_in, session))
                )
        elif durable_stored is not None and durable_stored.instance_id == session.instance_id:
            sandbox_record = parse_stored_sandbox_run(durable_stored, session)
            await join_cleanup(
                discard_durable_kept_run(
                    app.session_store,
                    session,
                    sandbox_record,
                    docker_path=docker_path,
                    sandbox_broker=sandbox_broker,
                    runner=runner,
                )
            )
        return session

    caller = asyncio.current_task()
    if caller in app._session_control._active_control_tasks.get(session_id, ()) or any(
        run.runtime_task is caller for run in app._session_control.active_runs(session_id)
    ):
        raise ValueError("A running external harness cannot recover itself.")

    async def publish(event: Event) -> None:
        await _publish_recovery_event(app, event)

    async def take_from_its_worker() -> None:
        """Leave the task without a worker. The store refuses it while a lease is valid."""

        assert app.task_store is not None
        for task in await app.task_store.list_tasks(TaskQuery(session_id=session_id)):
            if task.worker_id is None or task.status in _SETTLED_TASK_STATUSES:
                continue
            if _task_cancellation_requested(task):
                # Its cancellation is settled with the lost claim, once the session has ended.
                expired = await lease_left(app.task_store, task) <= 0
            elif not is_kept_recovery:
                raise ValueError("Worker-owned external tasks require exact-lease task recovery.")
            else:
                try:
                    await app.task_store.recover_interrupted_task_worker(
                        interrupted_task_handoff_request(
                            task,
                            session_run_epoch=session.run_epoch,
                            parked=kept_run_wait(session),
                        )
                    )
                    expired = True
                except TaskInterruptedHandoffConflict:
                    expired = False
            if not expired:
                raise ValueError("The lease of the task's worker hasn't expired. Try again then.")

    async def recover() -> Session:
        if keep_in is None and durable_stored is None:
            # Only a task whose cancellation its worker didn't settle still names one here.
            await take_from_its_worker()
            return await settle(None)
        if durable_stored is not None:
            own = app._session_control._active_control_tasks.get(session_id)
            if not own:
                owner = await app.inspect_session_execution(session_id)
                if owner.state not in {"owner_lost", "unknown", "terminal"}:
                    raise ValueError(
                        f"The store still shows the run's owner {owner.state}. Try again."
                    )
            sandbox_record = parse_stored_sandbox_run(durable_stored, session)
            await take_from_its_worker()
            claimed_row = await app.session_store.claim_kept_external_run(
                session.id,
                instance_id=session.instance_id,
                expected_epoch=sandbox_record.controller_epoch,
                new_epoch=max(session.run_epoch, sandbox_record.controller_epoch) + 1,
                owner_token=secrets.token_hex(16),
            )
            if claimed_row is None:
                raise ValueError("Another process has gone on with the run meanwhile.")
            return await settle(parse_stored_sandbox_run(claimed_row, session))
        assert keep_in is not None
        # A run that is this application's own holds the claim until it is stopped below.
        own = app._session_control._active_control_tasks.get(session_id)
        with nullcontext() if own else claimed(Path(keep_in).resolve() / session.id):
            record = read_run(keep_in, session)
            await take_from_its_worker()
            return await settle(record)

    async def settle(record: RunRecord | SandboxRunRecord | None) -> Session:
        assert app.task_store is not None
        stopped = "External harness quiesced for recovery."
        if record is not None:
            held = await app.session_store.load(session_id)
            if held is None or (held.instance_id, held.run_epoch) != (
                session.instance_id,
                session.run_epoch,
            ):
                raise ValueError("Another process has gone on with the run meanwhile.")
            targets = tuple(app._session_control._interrupt_targets(session_id))
            # A run of this application hears of the recovery first. Otherwise it could take
            # the end of its CLI for a failure of its own.
            cancel_run_once(targets, message=stopped)
            if isinstance(record, SandboxRunRecord):
                rc = await stop_durable_sandbox_run(
                    record,
                    record.controller_epoch,
                    docker_path=docker_path,
                    sandbox_broker=sandbox_broker,
                    runner=runner,
                )
                if rc != 0:
                    raise ExternalAgentError("The kept CLI was not confirmed stopped.")
            else:
                try:
                    await stop_kept_run(record, session.run_epoch)
                except ExternalAgentError:
                    if targets:
                        # That run stops its CLI as well, and may be deleting the files.
                        await asyncio.wait(targets, timeout=STOP_TIMEOUT_S)
                    if record.directory.exists():
                        raise
        if quiesce is not None:
            await quiesce(session)
        confirm_quiescence(app, session)
        if record is None:
            targets = tuple(app._session_control._interrupt_targets(session_id))
            cancel_run_once(targets, message=stopped, stopped_too=True)
        await asyncio.gather(*targets, return_exceptions=True)
        current = await app.session_store.load(session_id)
        if current is None or (current.instance_id, current.run_epoch) != (
            session.instance_id,
            session.run_epoch,
        ):
            raise ValueError("External session changed while its harness was quiescing.")
        # A new supervisor receipt is a separate audit event. It must not alter
        # the stable terminal event when recovery retries after a partial write.
        receipt_digest = sha256(evidence_id.encode()).hexdigest()
        await publish(
            Event(
                id=f"external-quiesced-{session.instance_id}-{session.run_epoch}-{receipt_digest}",
                type="custom.external_agent.recovery_quiesced",
                session_id=session_id,
                agent_name=session.agent_name,
                payload=app._secret_redactor.redact_json(
                    {"external_agent": True, "evidence_id": evidence_id}
                ),
            )
        )
        # A run that lived until now wrote its own last event, and its usage before that.
        interrupted_id = f"external-crash-interrupt-{session.instance_id}-{session.run_epoch}"
        ended = [
            record
            for record in await app.session_store.query_events(
                EventQuery(
                    session_id=session_id,
                    event_types=(EventType.SESSION_INTERRUPTED, EventType.SESSION_FAILED),
                    limit=2,
                )
            )
            if record.event.id != interrupted_id
        ]
        if not ended and current.status in {
            SessionStatus.PENDING,
            SessionStatus.RUNNING,
            SessionStatus.INTERRUPTING,
            SessionStatus.INTERRUPTED,
            SessionStatus.FAILED,
        }:
            await publish(
                Event(
                    id=f"external-crash-usage-{session.instance_id}-{session.run_epoch}",
                    type=EventType.MODEL_COMPLETED,
                    session_id=session_id,
                    agent_name=session.agent_name,
                    payload={
                        "provider_name": session.provider_name,
                        "model": session.model,
                        "usage": {},
                        "external_agent": True,
                        "usage_outcome": "unknown_after_crash",
                    },
                )
            )
        if current.status in {
            SessionStatus.PENDING,
            SessionStatus.RUNNING,
            SessionStatus.INTERRUPTING,
            SessionStatus.INTERRUPTED,
        }:
            if not ended:
                await publish(
                    Event(
                        id=interrupted_id,
                        type=EventType.SESSION_INTERRUPTED,
                        session_id=session_id,
                        agent_name=session.agent_name,
                        payload={
                            "external_agent": True,
                            "reason": "supervisor_recovered_external_harness",
                        },
                    )
                )
            if current.status is not SessionStatus.INTERRUPTED:
                current = await app.session_store.transition_status(
                    session_id, from_statuses={current.status}, to_status=SessionStatus.INTERRUPTED
                )
        said = {
            SessionStatus.COMPLETED: EventType.SESSION_COMPLETED,
            SessionStatus.FAILED: EventType.SESSION_FAILED,
        }.get(current.status)
        if said is not None and not await app.session_store.event_exists(
            EventQuery(session_id=session_id, event_type=said, limit=1)
        ):
            # Its process died between ending the session and saying so.
            await publish(
                Event(
                    id=f"external-crash-ended-{session.instance_id}-{session.run_epoch}",
                    type=said,
                    session_id=session_id,
                    agent_name=session.agent_name,
                    payload={
                        "external_agent": True,
                        "reason": "supervisor_recovered_external_harness",
                    },
                )
            )
        for task in tasks:
            latest = await app.task_store.load_task(task.id)
            if latest is None or latest.status in _SETTLED_TASK_STATUSES:
                continue
            pre_attachment = (
                latest.session_instance_id is None
                and latest.status is TaskStatus.PENDING
                and latest.type == "external_agent"
                and session_invocation_from_task(latest.invocation, session_id=session.id)
                == session.invocation
            )
            if latest.worker_id and _task_cancellation_requested(latest):
                from cayu.tasks.worker import _settle_expired_owner_cancellation

                if not await _settle_expired_owner_cancellation(
                    app.task_store,
                    latest,
                    actor=_declaring_worker_actor("recover_external_agent_run"),
                    evidence_id=(
                        f"session-{current.status.value}:{current.instance_id}:{current.run_epoch}"
                    ),
                ):
                    raise ValueError("External task ownership changed during recovery.")
                continue
            if (
                latest.session_id != session.id
                or latest.worker_id is not None
                or not (latest.session_instance_id == session.instance_id or pre_attachment)
            ):
                raise ValueError("External task ownership changed during recovery.")
            if current.status is SessionStatus.COMPLETED:
                await app.task_store.complete_task(task.id, {"session_id": session.id})
            elif latest.schedule is not None:
                await app.task_store.cancel_scheduled_task(
                    TaskScheduleCancelRequest(
                        task_id=task.id,
                        operation_id=f"external-recovery:{session.instance_id}:{session.run_epoch}",
                        expected_revision=latest.schedule.revision,
                    )
                )
            else:
                await app.task_store.cancel_task(task.id, {"error": "ExternalHarnessAbandoned"})
        if isinstance(record, SandboxRunRecord):
            await discard_durable_kept_run(
                app.session_store,
                session,
                record,
                docker_path=docker_path,
                sandbox_broker=sandbox_broker,
                runner=runner,
            )
        elif record is not None and record.directory.exists():
            await discard_kept_run(app.session_store, session, record)
        return current

    result = await join_cleanup(recover())
    assert result is not None
    return result

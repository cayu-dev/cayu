"""Go on with a kept run after the process that started it is gone."""

from __future__ import annotations

import os
import secrets
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from typing import Any

from cayu.applications import CayuApp
from cayu.deadlines import ExecutionDeadlineExceeded
from cayu.external_agents._authority import RunTask, in_a_task_of_its_own
from cayu.external_agents._cleanup import ExternalCleanupIncomplete
from cayu.external_agents._kept import (
    Keep,
    KeptRun,
    RunClaim,
    RunRecord,
    ask_keeper,
    claimed,
    read_run,
)
from cayu.external_agents._sandbox_kept import (
    SIDECAR_RUNNER_BACKEND,
    SandboxKeepBase,
    SandboxRunRecord,
    parse_stored_sandbox_run,
)
from cayu.external_agents.base import (
    ExternalAgentContext,
    ExternalAgentError,
    ExternalAgentResult,
)
from cayu.external_agents.claude import ClaudeAgentAdapter
from cayu.external_agents.recording import RejoinedRun, _run_external_agent
from cayu.runtime.application_lifecycle import _admitted_entrance
from cayu.sessions._invocation_scope import _deactivate_session_run_fence
from cayu.sessions.records import Session, SessionStatus
from cayu.sessions.requests import RunRequest
from cayu.tasks import Task, TaskQuery, TaskStatus
from cayu.vaults.redaction import SecretRedactor


@_admitted_entrance
async def rejoin_external_agent_run(
    app: CayuApp,
    session_id: str,
    adapter: ClaudeAgentAdapter,
    *,
    keep_in: str | os.PathLike[str] | None = None,
    output_schema: dict[str, Any] | None = None,
    authorize: Callable[[str, dict[str, Any], str], Awaitable[bool]] | None = None,
    task_worker_id: str | None = None,
    task_lease_expires_at: datetime | None = None,
) -> ExternalAgentResult:
    """Collect or go on with a kept run after the process that started it is gone.

    Pass ``keep_in`` for a local/Linux run kept on disk, or omit ``keep_in``
    (``None``) for a sandbox-kept run (``docker_agent_launch(..., keep=True)``
    or ``runner_agent_launch(..., keep=True)``) whose locator and signing key
    live in ``app.session_store``.

    Pass the adapter, schema and ``authorize`` the run was started with. What the CLI did
    meanwhile is recorded, a tool request it is waiting on goes to ``authorize``, and the
    run ends as ``run_external_agent`` would have ended it. Budget limits and the deadline
    are the run's own: time away counts.

    A run that a task worker owned is rejoined by the handler of ``continue_kept_runs``, which
    passes the worker ID and lease it was given, as for ``run_external_agent``.

    Raises ``ValueError``, leaving the CLI and its log alone, while another process has the
    run, when it was started with other settings or secrets, and when this process couldn't
    connect to the CLI. ``recover_external_agent_run`` is the way out for a run that can't be
    rejoined. When the CLI and its keeper are gone, what the log holds is recorded: a run that
    had its answer completes, and any other fails.
    See ``cayu guide external-agents``.
    """
    if not isinstance(adapter, ClaudeAgentAdapter):
        raise ValueError(
            f"A run of {adapter.name} can't be rejoined, only one of ClaudeAgentAdapter. "
            "Settle it with recover_external_agent_run and start a new run."
        )
    if app.task_store is None:
        raise ValueError("Rejoining a run requires its task store.")
    if keep_in is None:

        async def rejoin_sandbox(run: RunTask) -> ExternalAgentResult:
            rejoined, request, prompt = await _take_over_sandbox(
                app, session_id, adapter, output_schema, run, task_worker_id
            )
            request = request.model_copy(
                update={
                    "task_worker_id": task_worker_id,
                    "task_lease_expires_at": task_lease_expires_at,
                }
            )
            return await _go_on(
                app, adapter, run, rejoined, request, prompt, output_schema, authorize
            )

        return await in_a_task_of_its_own(rejoin_sandbox)
    directory = Path(keep_in).resolve() / (await _running_session(app, session_id)).id

    async def rejoin(run: RunTask) -> ExternalAgentResult:
        rejoined, request, prompt = await _take_over(
            app, session_id, adapter, claim, Path(keep_in), output_schema, run, task_worker_id
        )
        request = request.model_copy(
            update={
                "task_worker_id": task_worker_id,
                "task_lease_expires_at": task_lease_expires_at,
            }
        )
        return await _go_on(app, adapter, run, rejoined, request, prompt, output_schema, authorize)

    # Everything in here is this process's alone, until the run is settled.
    with claimed(directory) as claim:
        return await in_a_task_of_its_own(rejoin)


async def _running_session(app: CayuApp, session_id: str) -> Session:
    session = await app.session_store.load(session_id)
    if session is None or session.runtime_name != "external_agent":
        raise ValueError("Rejoining requires an existing external-agent session.")
    if session.status is not SessionStatus.RUNNING:
        raise ValueError(f"The run can't be rejoined: its session is {session.status}.")
    return session


async def _take_over(
    app: CayuApp,
    session_id: str,
    adapter: ClaudeAgentAdapter,
    claim: RunClaim,
    keep_in: Path,
    output_schema: dict[str, Any] | None,
    run: RunTask,
    worker_id: str | None,
) -> tuple[RejoinedRun, RunRequest, str]:
    """Compare everything first; the run changes hands in the last step, or not at all."""

    from cayu.external_agents import _keeper

    session = await _running_session(app, session_id)
    task = await _own_task(app, session, worker_id)
    record = read_run(keep_in, session)
    prompt = record.log().prompt
    if prompt is None:
        raise ValueError("The CLI was never given its prompt.")
    found = await ask_keeper(record.directory, "find", session.run_epoch)
    if found not in {0, _keeper.LOST}:
        raise ValueError(
            "The run's directory can't be used: it must belong to this user, allow nobody "
            "else in, and be written by this version of Cayu."
        )
    keep, redactor = await _compare(app, session, adapter, record, prompt, output_schema)
    owner = await app.inspect_session_execution(session_id)
    # Every process that had the run held the claim, so they are gone. "unknown" is one that
    # died before it could say that it was the owner.
    if owner.state not in {"owner_lost", "unknown"}:
        raise ValueError(f"The store still shows the run's owner {owner.state}. Try again.")
    # From this write on the run is this process's to end, so a cancellation waits for it.
    # One that came before it changed nothing.
    taken = await run.whole(
        app.session_store.fence_stalled_run(
            session_id, statuses={SessionStatus.RUNNING}, inactive_for_seconds=0
        )
    )
    if taken is None:
        raise ValueError("The store shows that the run has an owner again.")
    if taken.run_epoch != session.run_epoch + 1:
        # Something that ignores the claim acted on the session. Nothing here has touched the
        # CLI, and the run has no owner, so it can be rejoined or recovered from this epoch.
        _deactivate_session_run_fence(session_id)
        raise ValueError("The run changed while it was taken over. Try again.")
    rejoined = RejoinedRun(
        record,
        KeptRun(
            taken,
            record.budget_limits,
            lambda: False,
            lambda: redactor,
            joins=keep,
            claim=claim,
            directories=list(record.directories),
        ),
        task,
        lost=found == _keeper.LOST,
    )
    request = RunRequest(
        agent_name=taken.agent_name,
        session_id=session_id,
        task_id=task.id,
        messages=[],
        labels=taken.labels,
        execution_deadline=record.deadline,
        budget_limits=record.budget_limits,
    )
    return rejoined, request, prompt


async def _own_task(app: CayuApp, session: Session, worker_id: str | None) -> Task:
    assert app.task_store is not None
    tasks = await app.task_store.list_tasks(TaskQuery(session_id=session.id))
    if len(tasks) != 1 or tasks[0].worker_id != worker_id:
        raise ValueError(
            "The run's task belongs to a worker. continue_kept_runs rejoins such a run."
            if worker_id is None
            else "The run's task doesn't belong to this worker."
        )
    if worker_id is None and tasks[0].interrupted_handoff_id is not None:
        raise ValueError("The run waits for a worker. continue_kept_runs rejoins it.")
    task = tasks[0]
    if task.status is not TaskStatus.RUNNING or task.session_instance_id != session.instance_id:
        raise ValueError("The run's task no longer belongs to it.")
    return task


async def _compare(
    app: CayuApp,
    session: Session,
    adapter: ClaudeAgentAdapter,
    record: RunRecord,
    prompt: str,
    output_schema: dict[str, Any] | None,
) -> tuple[Keep, SecretRedactor]:
    """Refuse an adapter, launcher or secrets that aren't the ones the run was started with.

    The launcher is asked what it would launch, and closed again. Only its ``keep_in`` is
    used after that, to join the CLI.
    """

    redactor = app._secret_redactor

    def protect(value: str) -> None:
        nonlocal redactor
        redactor = redactor.with_secret(value)

    context = ExternalAgentContext(
        session.id, prompt, record.deadline, output_schema, protect_secret=protect
    )
    async with adapter.launch(context) as launch:
        launch.protect_secrets(protect)
    if not isinstance(launch.keep, Keep) or launch.keep.root != record.directory.parent:
        raise ValueError("The adapter's launcher doesn't have the keep_in the run is in.")
    differing = record.differences(adapter.kept_settings(output_schema), redactor)
    if differing:
        raise ValueError(
            f"The run was started with something else for: {', '.join(differing)}. Rejoin it "
            "with what it was started with, or settle it with recover_external_agent_run."
        )
    return launch.keep, redactor


async def _take_over_sandbox(
    app: CayuApp,
    session_id: str,
    adapter: ClaudeAgentAdapter,
    output_schema: dict[str, Any] | None,
    run: RunTask,
    worker_id: str | None,
) -> tuple[RejoinedRun, RunRequest, str]:
    """Verify sandbox identity, HMAC log, and settings, then fence and claim the run."""

    session = await _running_session(app, session_id)
    task = await _own_task(app, session, worker_id)
    stored = await app.session_store.load_kept_external_run(session.id)
    if stored is None:
        raise ValueError("The session store holds no kept run of this session.")
    record = parse_stored_sandbox_run(stored, session)
    sandbox_keep, redactor = await _compare_sandbox(app, session, adapter, record, output_schema)
    try:
        owner = await app.inspect_session_execution(session_id)
        if owner.state not in {"owner_lost", "unknown"}:
            raise ValueError(f"The store still shows the run's owner {owner.state}. Try again.")
        claimed_stored = None
        if record.backend == SIDECAR_RUNNER_BACKEND:
            # Probing a fresh sidecar runner claims sidecar ownership on first command,
            # so serialize contenders on the durable record before touching the sidecar.
            new_epoch = max(session.run_epoch + 1, record.controller_epoch + 1)
            claimed_stored = await run.whole(
                app.session_store.claim_kept_external_run(
                    session_id,
                    instance_id=session.instance_id,
                    expected_epoch=record.controller_epoch,
                    new_epoch=new_epoch,
                    owner_token=secrets.token_hex(16),
                )
            )
            if claimed_stored is None:
                raise ValueError("Another controller took over this kept run.")
        alive, raw_log = await sandbox_keep.find(record)
        parsed_log = record.parse_log(raw_log)
        prompt = parsed_log.prompt
        if prompt is None:
            raise ValueError("The CLI was never given its prompt.")
        if claimed_stored is None:
            new_epoch = max(session.run_epoch + 1, record.controller_epoch + 1)
            claimed_stored = await run.whole(
                app.session_store.claim_kept_external_run(
                    session_id,
                    instance_id=session.instance_id,
                    expected_epoch=record.controller_epoch,
                    new_epoch=new_epoch,
                    owner_token=secrets.token_hex(16),
                )
            )
            if claimed_stored is None:
                raise ValueError("Another controller took over this kept run.")
        taken = await run.whole(
            app.session_store.fence_stalled_run(
                session_id, statuses={SessionStatus.RUNNING}, inactive_for_seconds=0
            )
        )
        if taken is None:
            raise ValueError("The store shows that the run has an owner again.")
        if taken.run_epoch != session.run_epoch + 1:
            _deactivate_session_run_fence(session_id)
            raise ValueError("The run changed while it was taken over. Try again.")
        claimed_record = parse_stored_sandbox_run(claimed_stored, taken)
        lost = (not alive) and (parsed_log.ended is None)
        rejoined = RejoinedRun(
            claimed_record,
            KeptRun(
                taken,
                claimed_record.budget_limits,
                lambda: False,
                lambda: redactor,
                session_store=app.session_store,
                joins_sandbox=sandbox_keep,
                sandbox_record=claimed_record,
                is_durable_kept=True,
            ),
            task,
            lost=lost,
        )
        request = RunRequest(
            agent_name=taken.agent_name,
            session_id=session_id,
            task_id=task.id,
            messages=[],
            labels=taken.labels,
            execution_deadline=claimed_record.deadline,
            budget_limits=claimed_record.budget_limits,
        )
        return rejoined, request, prompt
    except BaseException:
        with suppress(Exception):
            await sandbox_keep.release_resources()
        raise


async def _compare_sandbox(
    app: CayuApp,
    session: Session,
    adapter: ClaudeAgentAdapter,
    record: SandboxRunRecord,
    output_schema: dict[str, Any] | None,
) -> tuple[SandboxKeepBase, SecretRedactor]:
    """Compare adapter settings, secrets, and sandbox locator before claiming the run."""

    redactor = app._secret_redactor

    def protect(value: str) -> None:
        nonlocal redactor
        redactor = redactor.with_secret(value)

    context = ExternalAgentContext(
        session.id, "", record.deadline, output_schema, protect_secret=protect
    )
    async with adapter.launch(context) as launch:
        launch.protect_secrets(protect)
    if not isinstance(launch.keep, SandboxKeepBase):
        raise ValueError("The adapter's launcher does not have keep=True enabled for this sandbox.")
    differing = record.differences(adapter.kept_settings(output_schema), redactor)
    if differing:
        raise ValueError(
            f"The run was started with something else for: {', '.join(differing)}. Rejoin it "
            "with what it was started with, or settle it with recover_external_agent_run."
        )
    try:
        await launch.keep.verify_rejoin(record)
    except BaseException:
        with suppress(Exception):
            await launch.keep.release_resources()
        raise
    return launch.keep, redactor


async def _go_on(
    app: CayuApp,
    adapter: ClaudeAgentAdapter,
    run: RunTask,
    rejoined: RejoinedRun,
    request: RunRequest,
    prompt: str,
    output_schema: dict[str, Any] | None,
    authorize: Callable[[str, dict[str, Any], str], Awaitable[bool]] | None,
) -> ExternalAgentResult:
    deadline = request.execution_deadline
    try:
        return await _run_external_agent(
            app,
            request,
            adapter,
            run,
            prompt=prompt,
            output_schema=output_schema,
            authorize=authorize,
            rejoined=rejoined,
        )
    except ExternalAgentError as exc:
        if rejoined.overran and not isinstance(exc, ExternalCleanupIncomplete):
            # The keeper has stopped the CLI, which the adapter reports as it ended.
            raise ExecutionDeadlineExceeded(deadline, "external_agent") from exc
        raise
    except TimeoutError as exc:
        if "execution_deadline" in exc.__dict__:
            raise ExecutionDeadlineExceeded(deadline, "external_agent") from exc
        raise

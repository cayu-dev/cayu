"""A lost process leaves an approval's failure to recovery, whatever else it recorded.

Each case fails a closed approval, keeps the stores as they were when the process was
lost, and lets recovery finish what is left. Everything must end as it does when the
process lives, and an application that cannot finish it must leave it to one that can.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import shutil
import sqlite3
from collections import Counter
from datetime import UTC, datetime, timedelta
from functools import partial
from pathlib import Path

import pytest
from pydantic import SecretStr
from tests.core.test_foreground_subagent_recovery import _identity
from tests.core.test_sleep_until import _collect, _StableScriptedProvider
from tests.core.test_stop_closes_tool_round import _read
from tests.core.test_tool_effect_reconciliation_registration import _spec
from tests.runtime.runtime_tool_support import SideEffectTool

from cayu import AgentSpec, CayuApp, EventType, Message, ResumeRequest, RunRequest
from cayu.approvals.tools import (
    ToolApprovalDecision,
    ToolApprovalRecoveryOutcome,
    ToolApprovalRecoveryRequest,
    ToolApprovalRequest,
)
from cayu.budgets.run_limits import RunLimits
from cayu.environments import Environment, EnvironmentSpec
from cayu.observability.hooks import RuntimeHook
from cayu.providers.base import ModelStreamEvent
from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicAuthorityAliasKeyring
from cayu.runtime.tool_effects import (
    ToolEffectReceipt,
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationRequest,
    ToolEffectReconciliationResult,
)
from cayu.sessions.queries import SessionQuery
from cayu.sessions.records import SessionStatus
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
    IncompleteSessionsRecoveryRequest,
    RecoveryDecision,
    RecoveryExecutionRequest,
    RecoveryPlanAction,
    RecoveryPlanRequest,
    RecoveryPlanSelection,
)
from cayu.sessions.requests import InterruptSessionRequest
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import TaskCreate
from cayu.tasks.dispatch import DispatchRequest
from cayu.tasks.worker import _recover_expired_interrupted_task_handoffs
from cayu.tools.base import Tool, ToolEffect, ToolResult, ToolSpec
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy
from cayu.tools.subagents import SubagentSpec, SubagentTool
from cayu.vaults.redaction import SecretRedactor

# How the approval closed: (the agent that starts, the agent whose approval fails).
_CLOSED = {
    "approved": ("child", "child"),
    "denied": ("child", "child"),
    "expired": ("child", "child"),
    "limited": ("child", "child"),
    # The session is a foreground child: its close carries the child's continuation.
    "for_a_parent": ("parent", "child"),
    # Its approved call ran a foreground child: the close carries the parent's.
    "after_a_child": ("parent_gate", "parent_gate"),
    # Both at once.
    "in_the_middle": ("top", "parent_gate"),
}
# The first thing that the process did not do. Before ``failed`` nothing is owed yet.
_UNPUBLISHED = ["task_failure", "session_event"]
_LOST = [*_UNPUBLISHED, "first_hook", "second_hook"]
_WRONG = ["agent", "provider", "tool", "environment", "hooks", "no_hooks"]
# The call that closes the round: the one that asked, or a later one of the same round
# whose outcome a person or a reconciler supplies. The value is the later one's tool.
_NAMED = {"the_gate": "", "a_sibling": "note", "an_effect": "report"}
_HELD = "sent while the call waited"
_SECRET = "a-secret-in-the-answer"
_KEYRING = PublicAuthorityAliasKeyring(
    active_key_id="test",
    keys={"test": SecretStr(base64.urlsafe_b64encode(b"k" * 32).decode().rstrip("="))},
)


class _Hook(RuntimeHook):
    """Writes down in ``folder`` which failed session it saw."""

    def __init__(self, folder: Path, name: str, version: str = "1") -> None:
        self._file = folder / "hooks"
        self._name = name
        self._identity = _identity(f"matrix-{name}-{version}")
        self._version = version

    @property
    def execution_profile_identity(self):
        return self._identity

    async def after_session_failed(self, context) -> None:
        with self._file.open("a") as ran:
            ran.write(f"{context.session.agent_name}:{self._name}:{self._version}\n")


class _Note(Tool):
    """A second call of a round, which needs no approval of its own."""

    spec = ToolSpec(
        name="note",
        effect=ToolEffect.IDEMPOTENT,
        execution_profile_identity=_identity("matrix-note"),
    )

    def __init__(self) -> None:
        super().__init__()
        self.running, self.end = asyncio.Event(), asyncio.Event()

    async def run(self, ctx, args) -> ToolResult:
        self.running.set()
        await self.end.wait()
        return ToolResult(content="noted")


class _Report(Tool):
    """The same, with an effect outside whose outcome is not known."""

    spec = ToolSpec(
        name="report",
        effect=ToolEffect.EXTERNAL,
        execution_profile_identity=_identity("matrix-report"),
    )

    async def run(self, ctx, args) -> ToolResult:
        raise ConnectionError("The acknowledgement was lost.")


class _Reconciler:
    async def reconcile(self, *, context, receipt) -> ToolEffectReconciliationResult:
        return ToolEffectReconciliationResult(
            outcome="completed",
            observation="sent",
            receipt=ToolEffectReceipt(
                receipt_id="receipt",
                receipt_schema="deployment",
                receipt_schema_version=1,
                tool_call_id=context.tool_call_id,
                tool_name=context.tool_name,
                idempotency_key=context.idempotency_key,
                outcome="completed",
                message="reported",
                source="reconciler",
                observed_at=datetime(2026, 1, 1, tzinfo=UTC),
            ),
        )


def _answer(request):
    """Call what the message names, as ``task`` or ``task tool@task whose round has it``."""

    said = getattr(request.messages[-1].content[0], "text", "")
    task, _, second = said.partition(" ")
    call = {
        "start": ("subagent", {"agent": "parent_gate", "task": f"go {second}".strip()}),
        "go": ("subagent", {"agent": "child", "task": f"work {second}".strip()}),
        "work": ("side_effect", {}),
    }.get(task)
    if call is None:
        return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed({})]
    calls = [call]
    tool, _, where = second.partition("@")
    if where == task:
        calls.append((tool, {}))
    return [
        *(
            ModelStreamEvent.tool_call(id=f"call_{name}", name=name, arguments=arguments)
            for name, arguments in calls
        ),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


_PROMPT = {"child": "work", "parent": "go", "parent_gate": "go", "top": "start"}


class _App:
    """An application on the stores of ``folder``, without or with another ``wrong`` part."""

    def __init__(self, folder: Path, wrong: str | None = None) -> None:
        self.folder = folder
        self.sessions = SQLiteSessionStore(
            folder / "sessions.db",
            public_authority_alias_codec=PublicAuthorityAliasCodec(_KEYRING),
        )
        self.tasks = SQLiteTaskStore(folder / "tasks.db")
        self.note = _Note()
        version = "2" if wrong == "hooks" else "1"
        self.app = app = CayuApp(
            session_store=self.sessions,
            task_store=self.tasks,
            enable_logging=False,
            public_authority_alias_keyring=_KEYRING,
            secret_redactor=SecretRedactor(_SECRET),
            runtime_hooks=(
                []
                if wrong == "no_hooks"
                else [_Hook(folder, name, version) for name in ("first", "second")]
            ),
        )
        provider = _StableScriptedProvider(response_factory=_answer)
        if wrong == "provider":
            provider.name = "another"
        app.register_provider(provider, default=True)
        if wrong != "environment":
            spec = EnvironmentSpec(name="box", execution_profile_identity=_identity("matrix-box"))
            app.register_environment(Environment(spec=spec))
        if wrong == "agent":
            return
        for name, gated, delegates in (
            ("child", ["side_effect"], None),
            ("parent", [], "child"),
            ("parent_gate", ["subagent"], "child"),
            ("top", [], "parent_gate"),
        ):
            tools = [SideEffectTool()]
            if delegates is not None:
                tools = [
                    SubagentTool(
                        app,
                        agents={delegates: SubagentSpec(agent_name=delegates)},
                        execution_profile_identity=_identity("matrix-delegation"),
                    )
                ]
            if gated:
                tools += [self.note, _Report()]
            app.register_agent(
                AgentSpec(name=name, model="scripted-model"),
                tools=[] if wrong == "tool" else tools,
                tool_effect_reconcilers={
                    "report": ToolEffectReconciliationRegistration(
                        reconciler=_Reconciler(), spec=_spec(supports_lookup=True)
                    )
                }
                if gated and wrong != "tool"
                else None,
                tool_policy=AlwaysRequireApprovalToolPolicy(tools=gated, expires_in_seconds=600),
            )

    async def __aenter__(self) -> _App:
        return self

    async def __aexit__(self, *_exc) -> None:
        await self.app.drain_background_interruptions(timeout_s=10)
        await self.app.aclose()
        await self.sessions.close()
        await self.tasks.close()

    async def session(self, agent: str):
        found = (await self.sessions.list_sessions(SessionQuery(agent_name=agent))).sessions
        return found[0] if found else None

    async def approval(self, agent: str):
        session = await self.session(agent)
        return (await self.sessions.load_checkpoint(session.id))["pending_tool_approval"]

    async def recover(self, agent: str, **options):
        return await self.app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=(await self.session(agent)).id, **options)
        )

    async def deliver(self) -> None:
        """Deliver every stored event, also to a parent whose last delivery was put off."""

        later = datetime.now(UTC) + timedelta(seconds=31)
        self.sessions._ownership_clock = lambda: later
        await self.app.recover_persisted_event_side_effects()
        assert await self.app.drain_background_interruptions(timeout_s=10)

    async def ended(self) -> dict:
        """How every session and task ended, what was read, and which hooks ran."""

        seen = {}
        for agent in _PROMPT:
            session = await self.session(agent)
            if session is not None:
                counted = Counter(
                    # An approval's own failure is named by its close, so whoever publishes
                    # it gives it the same id.
                    event.id if event.id.startswith("approval-failure:") else str(event.type)
                    for event in await self.sessions.load_events(session.id)
                    if event.type
                    in {
                        EventType.SESSION_FAILED,
                        EventType.SESSION_COMPLETED,
                        EventType.TASK_FAILED,
                        EventType.TASK_COMPLETED,
                    }
                )
                read = [
                    m.model_dump_json() for m in await self.sessions.load_transcript(session.id)
                ]
                seen[agent] = (
                    str(session.status),
                    dict(counted),
                    sum(_HELD in message for message in read),
                    await self.sessions.load_deferred_interaction_input(session.id) is not None,
                )
        task = await self.tasks.load_task("job")
        earlier = await self.tasks.load_task("earlier job")
        hooks = self.folder / "hooks"
        return {
            **seen,
            "task": None if task is None else str(task.status),
            "earlier task": None if earlier is None else str(earlier.status),
            "hooks": hooks.read_text().split() if hooks.exists() else [],
        }

    async def failures(self, agent: str) -> list[str]:
        return [
            event.id
            for event in await self.sessions.load_events((await self.session(agent)).id)
            if event.type is EventType.SESSION_FAILED
        ]

    async def stored(self, agent: str) -> tuple:
        """Everything a later recovery reads."""

        session = await self.session(agent)
        task = await self.tasks.load_task("job")
        return (
            session,
            await self.sessions.load_checkpoint(session.id),
            [event.id for event in await self.sessions.load_events(session.id)],
            task,
        )


def _keep(folder: Path, kept: Path) -> None:
    """Keep the stores as a process that dies now leaves them, with every lease over."""

    kept.mkdir()
    past = (datetime.now(UTC) - timedelta(hours=1)).isoformat()
    for path in folder.iterdir():
        if path.is_dir():
            shutil.copytree(path, kept / path.name)
        elif path.suffix not in {".db", ".sqlite"}:
            if not path.name.endswith(("-wal", "-shm")):
                shutil.copy(path, kept / path.name)
        else:
            with (
                contextlib.closing(sqlite3.connect(path)) as old,
                contextlib.closing(sqlite3.connect(kept / path.name)) as new,
            ):
                old.backup(new)
                if path.stem == "tasks":
                    new.execute(
                        "UPDATE cayu_tasks SET lease_expires_at = ? "
                        "WHERE lease_expires_at IS NOT NULL",
                        (past,),
                    )
                else:
                    owners = "cayu_session_execution_owners"
                    for row, stored in new.execute(
                        f"SELECT rowid, owner_json FROM {owners}"
                    ).fetchall():
                        owner = json.loads(stored) | {"owner_id": "a-lost-process"}
                        if owner["lease_expires_at"] is not None:
                            owner["lease_expires_at"] = past
                        new.execute(
                            f"UPDATE {owners} SET owner_json = ? WHERE rowid = ?",
                            (json.dumps(owner), row),
                        )
                new.commit()


def _watch_the_publication(patch, app: CayuApp, session_id: str, keep) -> None:
    """Call ``keep`` with what comes next while the failure of ``session_id`` is published."""

    announce = app._terminal_event_publication.publish_recovered

    async def announce_and_keep(request):
        about = request.session.id == session_id
        if about:
            keep("session_event")
        async for event in announce(request):
            if about and event.type is EventType.SESSION_FAILED:
                keep("first_hook")
            if about and event.type is EventType.HOOK_COMPLETED:
                keep("second_hook")
            yield event

    patch.setattr(app._terminal_event_publication, "publish_recovered", announce_and_keep)


def _fail_after_the_close(patch, owner: _App, session_id: str, lost, also, kept: Path) -> None:
    """Break the continuation of the closed approval, and keep the stores when ``lost``."""

    app = owner.app
    store = app._runtime_session_store
    publish, read = store.publish_runtime_publication, store.load_transcript_snapshot
    prepare, emit = store.prepare_model_completion_stage, app._event_writer.emit
    decide = app._session_outcomes.fail
    closed: list[bool] = []
    said = []

    def keep(point: str) -> None:
        if point == lost and not kept.exists():
            _keep(owner.folder, kept)

    async def note_the_close(published_id, **options):
        receipt = await publish(published_id, **options)
        if published_id == session_id and options["request"].kind == "approval-close":
            closed.append(True)
        return receipt

    async def lose_the_read(read_id):
        if read_id == session_id and closed == [True]:
            closed.append(True)
            keep("failed")
            raise OSError("The transcript was not read.")
        return await read(read_id)

    async def lose_the_start(event, *args, **options):
        if closed and event.type is EventType.MODEL_STARTED:
            return said[-1]
        said.append(await emit(event, *args, **options))
        return said[-1]

    async def lose_the_prepared_call(*args, **options):
        stage = await prepare(*args, **options)
        if closed:
            raise OSError("The prepared call was lost.")
        return stage

    def lose_the_outcome(context, **options):
        if closed:
            raise OSError("The turn's own outcome was lost.")
        return decide(context, **options)

    async def move_and_keep(move, moved_id, **options):
        moved = await move(moved_id, **options)
        if moved_id == session_id and options["to_status"] is SessionStatus.FAILED:
            keep("task_failure")
        return moved

    patch.setattr(store, "publish_runtime_publication", note_the_close)
    if also == "prepared_call":
        # A context count prepares the call before it announces the model step.
        patch.setattr(app._event_writer, "emit", lose_the_start)
        patch.setattr(store, "prepare_model_completion_stage", lose_the_prepared_call)
        patch.setattr(app._session_outcomes, "fail", lose_the_outcome)
    else:
        patch.setattr(store, "load_transcript_snapshot", lose_the_read)
    # With a sandbox bound, the failure is stored together with what it owes the sandbox.
    for write in ("transition_status", "transition_status_and_checkpoint"):
        patch.setattr(store, write, partial(move_and_keep, getattr(store, write)))
    _watch_the_publication(patch, app, session_id, keep)


async def _lose_the_process(
    folder: Path,
    monkeypatch,
    *,
    closed: str = "approved",
    lost: str,
    task: str = "plain",
    also: str = "nothing",
    attached: str = "created",
    named: str = "the_gate",
) -> tuple[dict, ToolApprovalRequest]:
    """Fail a closed approval, and leave ``folder`` as it was when the process was ``lost``.

    Returns how everything ends when the process lives, and the answer to the approval.
    """

    first, fails = _CLOSED[closed]
    folder.mkdir()
    kept = folder.with_name("kept")
    limits = RunLimits(max_elapsed_seconds=600 if closed == "limited" else None, scope="session")
    answers = {}
    async with contextlib.AsyncExitStack() as apps:
        owner = await apps.enter_async_context(_App(folder))
        app = owner.app
        worker_id = lease = None
        if task != "none" and attached == "created":
            await app.create_task(TaskCreate(task_id="job", type="job"))
        if task == "worker":
            worker_id = "lost-worker"
            lease = (await owner.tasks.claim_task(worker_id)).lease_expires_at
        prompt = _PROMPT[first]
        if named != "the_gate":
            prompt += f" {_NAMED[named]}@{_PROMPT[fails]}"
        asks = [Message.text("user", prompt)]
        new = RunRequest(
            agent_name=first,
            environment_name="box",
            task_id=None if task == "none" else "job",
            task_worker_id=worker_id,
            task_lease_expires_at=lease,
            limits=limits,
            messages=asks,
        )
        if attached == "created":
            run = app.run(new)
        else:
            # The session's first turn had no task or another one; a later turn takes this one.
            earlier = None
            if attached == "after_another":
                earlier = "earlier job"
                await app.create_task(TaskCreate(task_id=earlier, type="job"))
            hello = [Message.text("user", "hello")]
            await _collect(app.run(new.model_copy(update={"task_id": earlier, "messages": hello})))
            session_id = (await owner.session(first)).id
            if task != "none":
                await app.create_task(TaskCreate(task_id="job", type="job", session_id=session_id))
            run = app.dispatch_inline(
                DispatchRequest(
                    session_id=session_id,
                    task_id=new.task_id,
                    limits=limits,
                    messages=asks,
                )
            )
        if also == "message":
            # The round of a run that was cut off asks again, and the message waits for it.
            assert await asyncio.create_task(_read(run, EventType.MODEL_COMPLETED))
            await asyncio.create_task(run.aclose())
            held = [Message.text("user", _HELD)]
            session_id = (await owner.session(first)).id
            await _collect(app.resume(ResumeRequest(session_id=session_id, messages=held)))
            assert (await owner.ended())[first][2:] == (0, True)
        else:
            await _collect(run)

        async def resolve(agent: str) -> None:
            asked = await owner.approval(agent)
            answers[agent] = ToolApprovalRequest(
                session_id=(await owner.session(agent)).id,
                approval_id=asked["approval_id"],
                tool_round_id=asked["tool_round_id"],
                tool_call_id=asked["tool_call_id"],
                decision=(
                    ToolApprovalDecision.DENY
                    if closed == "denied"
                    else ToolApprovalDecision.APPROVE
                ),
                # A gate that waits for its child keeps the answer without this.
                metadata={"note": _SECRET},
                task_worker_id=worker_id if agent == first else None,
            )
            await _collect(app.resolve_tool_approval(answers[agent]))

        async def close_by_the_sibling() -> None:
            answer = answers[fails]
            call = {"tool_round_id": answer.tool_round_id, "tool_call_id": f"call_{_NAMED[named]}"}
            if named == "a_sibling":
                await _collect(
                    app.recover_tool_approval(
                        ToolApprovalRecoveryRequest(
                            session_id=answer.session_id,
                            approval_id=answer.approval_id,
                            **call,
                            outcome=ToolApprovalRecoveryOutcome.COMPLETED,
                            message="noted",
                            task_worker_id=answer.task_worker_id,
                            limits=answer.limits,
                        )
                    )
                )
            else:
                target = await app.inspect_tool_effect(answer.session_id, **call)
                await _collect(
                    app.reconcile_tool_effect(
                        ToolEffectReconciliationRequest(
                            **target.model_dump(),
                            lookup=True,
                            task_worker_id=answer.task_worker_id,
                        )
                    )
                )

        async def settle() -> None:
            assert await app.drain_background_interruptions(timeout_s=10)
            await app.recover_persisted_event_side_effects()

        async def answer_the_child() -> None:
            await resolve("child")
            await settle()

        with monkeypatch.context() as patch:
            if fails == "parent_gate":
                await resolve("parent_gate")
            if named == "a_sibling":
                # The process is lost while the call runs, so only a person knows its outcome.
                asked = asyncio.create_task(answer_the_child())
                await asyncio.wait_for(owner.note.running.wait(), 60)
                _keep(folder, begun := folder.with_name("begun"))
                owner.note.end.set()
                await asked
                owner = await apps.enter_async_context(_App(begun))
                app = owner.app
                await owner.recover(fails)
            elif named == "an_effect":
                await answer_the_child()
            session_id = (await owner.session(fails)).id
            _fail_after_the_close(patch, owner, session_id, lost, also, kept)
            late = {"expired": app._recovery_coordinator, "limited": app._run_limit_controller}
            if closed in late:
                now = datetime.now(UTC) + timedelta(hours=1)
                patch.setattr(late[closed], "_clock", lambda: now)
            await (resolve("child") if named == "the_gate" else close_by_the_sibling())
            assert await app.drain_background_interruptions(timeout_s=10)
            await owner.deliver()
            close = await owner.sessions.load_runtime_publication_receipt(
                session_id, f"approval-close:{answers[fails].approval_id}"
            )
            assert (close.intent["decision"] == "limit_reached") is (closed == "limited")
        ended = await owner.ended()
        [failed] = await owner.failures(fails)
        assert failed.startswith("approval-failure:v1:")
        assert ended["hooks"] == [f"{fails}:first:1", f"{fails}:second:1"]
        if task != "none":
            assert ended["task"] == ("failed" if fails == first else "completed")
        assert ended["earlier task"] == ("completed" if attached == "after_another" else None)
    if lost == "nothing":
        if owner.folder != folder:
            shutil.rmtree(folder)
            owner.folder.rename(folder)
        return ended, answers[fails]
    assert kept.exists(), (lost, ended)
    shutil.rmtree(folder)
    kept.rename(folder)
    return ended, answers[fails]


async def _execute_a_recovery_plan(app: CayuApp, session_id: str):
    plan = await app.plan_recovery(
        RecoveryPlanRequest(
            selection=RecoveryPlanSelection(session_ids=(session_id,), inactive_for_seconds=0)
        )
    )
    [item] = plan.items
    if RecoveryPlanAction.AUTOMATIC_REPAIR not in item.allowed_actions:
        return None
    return await app.execute_recovery(
        RecoveryExecutionRequest(
            plan=plan,
            execution_id="repair",
            decisions=(
                RecoveryDecision(item_id=item.item_id, action=RecoveryPlanAction.AUTOMATIC_REPAIR),
            ),
        )
    )


async def _try_everything(wrong: _App, agent: str, answer: ToolApprovalRequest) -> None:
    """Every way in which an application can end a session or its task."""

    app, session_id = wrong.app, answer.session_id
    go_on = ResumeRequest(session_id=session_id, messages=[Message.text("user", "go on")])
    stop = InterruptSessionRequest(session_id=session_id, reason="stop")
    for attempt in (
        lambda: wrong.recover(agent),
        lambda: wrong.recover(agent, inactive_for_seconds=0),
        lambda: app.recover_incomplete_sessions(
            IncompleteSessionsRecoveryRequest(
                statuses={SessionStatus.FAILED}, inactive_for_seconds=0
            )
        ),
        lambda: _execute_a_recovery_plan(app, session_id),
        lambda: app.recover_abandoned_sessions(
            inactive_for_seconds=0, abandon_sessions_of_terminal_tasks=True
        ),
        lambda: app.reconcile_orphaned_sessions(inactive_for_seconds=0),
        lambda: _recover_expired_interrupted_task_handoffs(
            app, wrong.tasks, worker_id="worker-2", after=None, limit=10, stop=None
        ),
        lambda: app.abandon_session(session_id),
        lambda: app.close_session(session_id, reason="done with it"),
        lambda: _collect(app.interrupt_session(stop)),
        lambda: _collect(app.resume(go_on)),
        lambda: _collect(app.resolve_tool_approval(answer)),
    ):
        # A refusal is as good as a result that skipped the session.
        await asyncio.gather(attempt(), return_exceptions=True)


async def _finish(folder: Path, agent: str, answer: ToolApprovalRequest) -> dict:
    """Recover twice, tell the parents, and return how everything ended."""

    async with _App(folder) as right:
        await right.recover(agent)
        await right.recover(agent)
        await right.deliver()
        ended = await right.ended()
        # A retry returns the stored failure and publishes no other.
        await asyncio.gather(
            _collect(right.app.resolve_tool_approval(answer)), return_exceptions=True
        )
        assert await right.ended() == ended
        return ended


def _case(closed="approved", task="plain", also="nothing", attached="created", named="the_gate"):
    case = {"closed": closed, "task": task, "also": also, "attached": attached, "named": named}
    return pytest.param(case, id="-".join(case.values()))


_CASES = [
    *(_case(closed) for closed in _CLOSED),
    _case(task="none"),
    _case(task="worker"),
    _case("expired", task="worker"),
    _case(task="none", also="message"),
    _case(also="prepared_call"),
]
# No other call of a denied round runs, so none is left for a person to settle.
_NAMED_CASES = [
    *(
        _case(closed, named=named)
        for named in ("a_sibling", "an_effect")
        for closed in _CLOSED
        if closed != "denied"
    ),
    _case(task="worker", named="an_effect"),
    _case(also="prepared_call", named="a_sibling"),
    _case(also="prepared_call", named="an_effect"),
]
_ATTACHED_CASES = [
    *(
        _case(closed, attached=attached)
        for attached in ("later", "after_another")
        for closed in _CLOSED
    ),
    *(
        _case(task=task, also=also, attached=attached)
        for attached in ("later", "after_another")
        for task, also in (("plain", "message"), ("plain", "prepared_call"), ("none", "nothing"))
    ),
    _case(task="none", also="prepared_call", attached="after_another"),
    _case(also="prepared_call", attached="after_another", named="an_effect"),
]


async def _compare_with_a_living_process(
    folder: Path, monkeypatch, case: dict, lost: str, wrongs: list[str]
) -> None:
    fails = _CLOSED[case["closed"]][1]
    lived, answer = await _lose_the_process(folder, monkeypatch, lost=lost, **case)
    for wrong in wrongs:
        async with _App(folder, wrong) as other:
            before = await other.stored(fails)
            left = await other.ended()
            await _try_everything(other, fails, answer)
            if lost in _UNPUBLISHED:
                assert await other.stored(fails) == before, wrong
            assert await other.ended() == left, wrong
    if lost in _UNPUBLISHED:
        async with _App(folder) as right:
            # A child that wakes its parent again does not continue a parent that failed.
            before = await right.stored(fails)
            await right.deliver()
            assert await right.stored(fails) == before
    assert await _finish(folder, fails, answer) == lived


@pytest.mark.parametrize("lost", _LOST)
@pytest.mark.parametrize("case", _CASES)
def test_everything_ends_as_if_the_process_had_lived(case, lost, tmp_path, monkeypatch) -> None:
    folder = tmp_path / "stores"
    asyncio.run(_compare_with_a_living_process(folder, monkeypatch, case, lost, _WRONG))


@pytest.mark.parametrize("lost", _LOST)
@pytest.mark.parametrize("case", _NAMED_CASES)
def test_whichever_call_closed_the_round(case, lost, tmp_path, monkeypatch) -> None:
    """The close names the call that asked, also when another call's outcome closed it."""

    folder = tmp_path / "stores"
    asyncio.run(_compare_with_a_living_process(folder, monkeypatch, case, lost, ["hooks"]))


@pytest.mark.parametrize("lost", _LOST)
@pytest.mark.parametrize("case", _ATTACHED_CASES)
def test_whenever_the_task_was_attached(case, lost, tmp_path, monkeypatch) -> None:
    """The close names the task of its own turn, not the one the session was created with."""

    folder = tmp_path / "stores"
    asyncio.run(_compare_with_a_living_process(folder, monkeypatch, case, lost, ["hooks"]))


@pytest.mark.parametrize("wrong", _WRONG)
@pytest.mark.parametrize("lost", ["first_hook", "nothing"])
def test_another_application_leaves_the_hooks_of_a_stored_failure_alone(
    lost, wrong, tmp_path, monkeypatch
) -> None:
    """It may release the lost run, and no more than that."""

    async def scenario() -> None:
        folder = tmp_path / "stores"
        lived, answer = await _lose_the_process(folder, monkeypatch, lost=lost)
        async with _App(folder, wrong) as other:
            left = await other.ended()
            if lost == "nothing":
                recovered = await other.recover("child")
                assert recovered.actions == (IncompleteSessionRecoveryAction.SKIPPED_TERMINAL,)
            await _try_everything(other, "child", answer)
            assert await other.ended() == left
        assert await _finish(folder, "child", answer) == lived

    asyncio.run(scenario())


@pytest.mark.parametrize("closed", ["approved", "for_a_parent", "after_a_child"])
def test_a_failure_that_never_reached_the_status_is_not_made_up(
    closed, tmp_path, monkeypatch
) -> None:
    """The session still runs: ordinary recovery stops it, or continues a child's round."""

    async def scenario() -> None:
        folder, fails = tmp_path / "stores", _CLOSED[closed][1]
        _lived, answer = await _lose_the_process(folder, monkeypatch, closed=closed, lost="failed")
        ended = await _finish(folder, fails, answer)
        assert ended[fails][0] == ("completed" if closed == "for_a_parent" else "interrupted")
        assert ended["task"] == ("completed" if closed == "for_a_parent" else "running")
        assert ended["hooks"] == []

    asyncio.run(scenario())


@pytest.mark.parametrize("lost", ["nothing", "task_failure"])
@pytest.mark.parametrize("named", _NAMED)
def test_the_first_answer_finds_the_failure_whichever_call_closed_the_round(
    named, lost, tmp_path, monkeypatch
) -> None:
    async def scenario() -> None:
        folder = tmp_path / "stores"
        _lived, answer = await _lose_the_process(folder, monkeypatch, lost=lost, named=named)
        async with _App(folder) as right:
            if lost != "nothing":
                await right.recover("child")
            before = await right.stored("child")
            retried = await _collect(right.app.resolve_tool_approval(answer))
            assert [event.type for event in retried] == [
                EventType.SESSION_CHECKPOINTED,
                EventType.SESSION_FAILED,
            ]
            assert await right.stored("child") == before

    asyncio.run(scenario())


def test_a_close_without_its_task_is_left_alone(tmp_path, monkeypatch) -> None:
    """Recovery does not guess a task: another turn's could be failed, or this one's left."""

    async def scenario() -> None:
        folder = tmp_path / "stores"
        await _lose_the_process(folder, monkeypatch, lost="task_failure", attached="after_another")
        async with _App(folder) as right:
            load = right.app._runtime_session_store.load_runtime_publication_receipt

            async def load_an_older_close(*args, **options):
                receipt = await load(*args, **options)
                if receipt is None or receipt.kind != "approval-close":
                    return receipt
                intent = {key: value for key, value in receipt.intent.items() if key != "task_id"}
                return receipt.model_copy(update={"intent": intent})

            monkeypatch.setattr(
                right.app._runtime_session_store,
                "load_runtime_publication_receipt",
                load_an_older_close,
            )
            before = await right.stored("child")
            with pytest.raises(RuntimeError, match="without recording the task"):
                await right.recover("child")
            assert await right.stored("child") == before

    asyncio.run(scenario())


def test_an_application_without_the_agent_says_what_the_session_owes(tmp_path, monkeypatch):
    async def scenario() -> None:
        folder = tmp_path / "stores"
        await _lose_the_process(folder, monkeypatch, lost="task_failure")
        async with _App(folder, "agent") as other:
            skipped = await other.recover("child")
            assert skipped.actions == (IncompleteSessionRecoveryAction.SKIPPED_UNREGISTERED_AGENT,)
            assert "still owes the failure of its closed tool approval" in skipped.message

    asyncio.run(scenario())


def test_a_worker_that_settles_a_cancelled_task_leaves_the_session_to_recover(
    tmp_path, monkeypatch
) -> None:
    async def scenario() -> None:
        folder = tmp_path / "stores"
        lived, answer = await _lose_the_process(
            folder, monkeypatch, lost="task_failure", task="worker"
        )
        async with _App(folder, "agent") as other:
            await other.tasks.cancel_task("job")
            await _try_everything(other, "child", answer)
            assert (await other.ended())["task"] == "cancelled"
            assert await other.failures("child") == []
        async with _App(folder) as right:
            await right.recover("child")
            await right.recover("child")
            ended = await right.ended()
            [failed] = await right.failures("child")
            assert failed in lived["child"][1]
            assert (ended["child"][0], ended["task"]) == ("failed", "cancelled")
            assert ended["hooks"] == lived["hooks"]
            events = await right.sessions.load_events(answer.session_id)
            assert EventType.TASK_FAILED not in [event.type for event in events]

    asyncio.run(scenario())

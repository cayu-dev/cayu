from __future__ import annotations

import asyncio
from copy import deepcopy
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from tests._tool_admission_fixtures import (
    simulated_tool_app,
    simulated_tool_executables,  # noqa: F401
)
from tests.core.test_structured_commands import _profile as command_profile

from cayu import AgentSpec, CayuApp, EventType
from cayu._command_diagnostics import CommandDenialCode
from cayu._resource_access_errors import ResourceAccessDenied
from cayu.approvals.tools import (
    PendingToolApprovalEventView,
    ToolApprovalDecision,
    ToolApprovalRequest,
)
from cayu.approvals.user_input import UserInputResponse
from cayu.configuration import CayuConfig, RunDefaults, ToolExecutionConfig
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.observability.hooks import AfterToolCallDecision, BeforeToolCallDecision, RuntimeHook
from cayu.providers.base import ModelStreamEvent
from cayu.resource_access import (
    ResourceAccessPolicy,
    ResourceExecutionBinding,
    encode_grant,
    execution_access,
)
from cayu.runners.base import Runner
from cayu.runners.local import LocalRunner
from cayu.runtime import _first_delivery, _tool_call_replay
from cayu.runtime._answered_delivery import (
    _check_block,
    _check_planned_denial,
    _check_started_call,
    _check_unregistered_sibling,
    _outcomes,
)
from cayu.runtime._first_delivery import (
    _deliver_first_text_run,
    _FirstDeliveryElection,
    _FirstDeliveryPin,
)
from cayu.runtime._settled_delivery import (
    _deliver_settled_text_resume,
    _SettledDeliveryConflict,
    _SettledDeliveryElection,
    _SettledDeliveryPin,
)
from cayu.runtime._tool_effect_state import ToolEffectStateOwner, effect_storage_key
from cayu.runtime._tool_execution import tool_idempotency_key
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions._access_rules import SessionAccessRule, SessionAccessScope
from cayu.sessions._invocation_lifecycle import (
    InvocationLifecycleCommandKind,
    _InvocationLifecycleReceiptLedger,
)
from cayu.sessions.checkpoints import INVOCATION_LIFECYCLE_RECEIPT_CHECKPOINT_KEY
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.pending_action_contracts import PendingActionQuery
from cayu.sessions.records import SessionStatus
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
from cayu.tasks import InMemoryTaskStore
from cayu.tasks.session_wakes import deliver_session_wake
from cayu.tools import (
    MAX_TOOL_TERMINAL_PAYLOAD_BYTES,
    ExecCommandTool,
    ProcessCommandPolicy,
    SleepUntilTool,
    UserInputTool,
)
from cayu.tools.base import Tool, ToolEffect, ToolResult, ToolSpec
from cayu.tools.exposure import StaticToolExposurePolicy
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy, StaticToolPolicy
from cayu.tools.structured_commands import RunCommandTool, StructuredCommandToolPolicy


class _Record(Tool):
    spec = ToolSpec(
        max_terminal_payload_bytes=MAX_TOOL_TERMINAL_PAYLOAD_BYTES,
        name="record",
        description="Record.",
        input_schema={"type": "object"},
    )

    async def run(self, ctx, args):
        return ToolResult(content="recorded")


class _Owner:
    def __init__(self, election=_FirstDeliveryElection):
        self.election = election
        self.preparation = None
        self.pin = None

    async def lookup_delivery(self, pin):
        if self.pin is None:
            return None
        if self.pin != pin:
            raise _SettledDeliveryConflict("Delivery pin changed.")
        return self.election(False, "reserve", preparation=self.preparation)

    async def elect_delivery(self, pin):
        if (saved := await self.lookup_delivery(pin)) is not None:
            return saved
        self.pin = pin
        return self.election(True, "reserve", "nonce")

    async def acknowledge_preparation(self, election, preparation):
        self.preparation = preparation
        return preparation


_PIN = _FirstDeliveryPin("sample", "plain", "begin")


class _Clock:
    now = datetime(2027, 1, 1, tzinfo=UTC)

    def __call__(self):
        return self.now


def _app(
    script,
    clock,
    tmp_path=None,
    policy=None,
    *,
    tool_policy=None,
    exposure=None,
    config=None,
    commands=None,
    hooks=None,
    write=None,
):
    def respond(request):
        if script:
            item = script.pop(0)
            names = item if isinstance(item, tuple) else (item,)
            args = {
                "ask_user": {"question": "Which?"},
                "record": {},
                "write": {},
                "run_command": {"selector": "unlisted"},
                "unknown": {},
                "exec_command": {"argv": ["example"]},
                "sleep_until": {"duration_seconds": 30},
            }
            return [
                *(
                    ModelStreamEvent.tool_call(
                        id=f"call_{i}_{name}", name=name, arguments=args[name]
                    )
                    for i, name in enumerate(names)
                ),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ]
        return [ModelStreamEvent.text_delta("done"), ModelStreamEvent.completed()]

    if tmp_path is None:
        sessions = InMemorySessionStore()
        tasks = InMemoryTaskStore(clock=clock, ownership_clock=clock)
        owned = ()
    else:
        sessions = SQLiteSessionStore(tmp_path / "sessions.db")
        tasks = SQLiteTaskStore(tmp_path / "tasks.db", clock=clock, ownership_clock=clock)
        owned = (sessions, tasks)
    factory = CayuApp if commands is None else simulated_tool_app
    app = factory(
        config=config,
        runtime_hooks=hooks,
        owned_resources=owned,
        resource_access_policy=policy,
        session_store=sessions,
        task_store=tasks,
        enable_logging=False,
        clock=clock,
    )
    app.register_provider(ScriptedModelProvider(response_factory=respond), default=True)
    extra = []
    if commands is not None:
        extra.append(RunCommandTool(toolchain_profile=commands))
        tool_policy = StructuredCommandToolPolicy(
            toolchain_profile=commands,
            base_policy=AlwaysRequireApprovalToolPolicy(tools=["record"]),
        )
    if "exec_command" in script:

        class NoCommands(Runner):
            async def exec(self, command, **kwargs):
                pytest.fail("Denied command reached the runner")

        app.register_environment(
            Environment(EnvironmentSpec(name="test"), runner=NoCommands()), default=True
        )
        extra.append(ExecCommandTool(policy=ProcessCommandPolicy()))
    app.register_agent(
        AgentSpec(name="plain", model="local"),
        tools=[
            *extra,
            UserInputTool(),
            SleepUntilTool(),
            _Record(),
            write or _Record(_Record.spec.model_copy(update={"name": "write"})),
        ],
        tool_exposure_policy=exposure,
        tool_policy=tool_policy or AlwaysRequireApprovalToolPolicy(tools=["record"]),
    )
    return app


async def _resolve(app, clock, name, decision=ToolApprovalDecision.APPROVE):
    sessions = app._runtime_session_store
    if name == "record":
        event = next(
            e
            for e in await sessions.load_events("sample")
            if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED
        )
        action = event.payload["approval_id"]
        stream = app.resolve_tool_approval(
            ToolApprovalRequest(
                session_id="sample",
                approval_id=action,
                tool_round_id=event.payload["tool_round_id"],
                tool_call_id=event.payload["tool_call_id"],
                decision=decision,
            )
        )
    else:
        cp = await sessions.load_checkpoint("sample")
        pending = (
            cp["pending_wake"]["continuation"]
            if name == "sleep_until"
            else cp["pending_user_input"]
        )
        action = pending["input_id"]
        if name == "sleep_until":
            clock.now += timedelta(seconds=30)
            await deliver_session_wake(app, session_id="sample", wake_id=action)
            return
        stream = app.resolve_user_input(
            UserInputResponse(session_id="sample", input_id=action, answer="blue")
        )
    async for _ in stream:
        pass


async def _snapshot(store):
    return (
        await store.load("sample"),
        await store.load_checkpoint("sample"),
        await store.load_events("sample"),
        await store.load_transcript("sample"),
    )


async def _reject_replay(app, owner, terminal):
    # A skipped replay can leave an earlier hook pair and no replay marker.
    call = terminal.payload["tool_call_id"]
    for reads in ([("elected", (call,))], [None, ("dispatched", (call,))]):
        with patch.object(_tool_call_replay, "load_record", side_effect=reads) as load:
            assert await _completion(app, owner) is None
            assert load.await_count == len(reads)
            assert load.await_args.args[2] == terminal.payload["tool_round_id"]


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(
    ("script", "action", "error", "effect"),
    [
        pytest.param(
            ["write", "ask_user"],
            "ask_user",
            False,
            ToolEffect.EXTERNAL,
            id="script0-ask_user-False",
        ),
        pytest.param(
            [("ask_user", "write")],
            "ask_user",
            True,
            ToolEffect.EXTERNAL,
            id="script1-ask_user-True",
        ),
        pytest.param(["record"], "record", False, ToolEffect.EXTERNAL, id="script2-record-False"),
        pytest.param(
            ["write", "ask_user"], "ask_user", True, ToolEffect.IDEMPOTENT, id="idempotent"
        ),
    ],
)
def test_hook_result_closes_without_dispatch(backend, script, action, error, effect, tmp_path):
    class Cached(RuntimeHook):
        execution_profile_identity = ExecutionProfileBehaviorIdentity(
            name="tests:cached", behavior_version="1", implementation_version="1"
        )

        async def before_tool_call(self, context):
            if context.tool_name in {"write", "record"}:
                return BeforeToolCallDecision(
                    action="short_circuit",
                    synthetic_result=ToolResult(content="cached", is_error=error),
                )
            return None

        async def after_tool_call(self, context):
            if context.tool_name in {"write", "record"}:
                return AfterToolCallDecision(
                    action="modify", modified_result=ToolResult(content="rewritten", is_error=error)
                )
            return None

    async def scenario():
        clock, owner = _Clock(), _Owner()
        async with _app(
            list(script),
            clock,
            tmp_path if backend == "sqlite" else None,
            hooks=[Cached()],
            write=_Record(_Record.spec.model_copy(update={"name": "write", "effect": effect})),
        ) as app:
            store = app._runtime_session_store
            with patch.object(
                _Record, "run", side_effect=AssertionError("unexpected dispatch")
            ) as run:
                await _deliver_first_text_run(app, owner, pin=_PIN)
                await _resolve(app, clock, action)
                run.assert_not_called()
            snapshot = await _snapshot(store)
            assert snapshot[0].status is SessionStatus.COMPLETED
            terminal = next(e for e in snapshot[2] if "short_circuited_by" in e.payload)
            assert terminal.payload["result"]["content"] == "rewritten"
            assert terminal.type == (
                EventType.TOOL_CALL_FAILED if error else EventType.TOOL_CALL_COMPLETED
            )
            assert await _completion(app, owner) is not None
            if effect is ToolEffect.IDEMPOTENT:
                await _reject_replay(app, owner, terminal)
            query = store.query_events
            reads = 0

            async def prune_hook(request):
                nonlocal reads
                rows = await query(request)
                for row in rows:
                    event = row.event
                    if (
                        event.type == EventType.HOOK_COMPLETED
                        and event.payload["phase"] == "before_tool_call"
                        and event.payload["tool_name"] == terminal.tool_name
                    ):
                        reads += 1
                        if reads == 2:
                            return [r for r in rows if r.sequence != row.sequence]
                return rows

            with patch.object(store, "query_events", prune_hook):
                assert await _completion(app, owner) is None
                assert reads == 2

            async def conflicting_effect(self, session, *, tool_round_id, tool_call_id):
                if tool_call_id == terminal.payload["tool_call_id"]:
                    return SimpleNamespace(state="executing")
                return None

            with patch.object(ToolEffectStateOwner, "resolve_call", conflicting_effect):
                assert await _completion(app, owner) is None
            assert await _snapshot(store) == snapshot

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(
    ("block", "effect", "failed_tail"),
    [
        pytest.param(
            "before_tool_call_hook", ToolEffect.EXTERNAL, False, id="before_tool_call_hook"
        ),
        pytest.param("before_tool_call_hook", ToolEffect.NONE, False, id="none"),
        pytest.param("before_tool_call_hook", ToolEffect.IDEMPOTENT, False, id="idempotent"),
        pytest.param(
            "tool_policy_reauthorization",
            ToolEffect.EXTERNAL,
            False,
            id="tool_policy_reauthorization",
        ),
        pytest.param("tool_policy_reauthorization", ToolEffect.EXTERNAL, True, id="failed-tail"),
    ],
)
def test_hook_block_on_create_resume_and_answer(backend, block, effect, failed_tail, tmp_path):
    class Refuse(RuntimeHook):
        execution_profile_identity = ExecutionProfileBehaviorIdentity(
            name="tests:refuse", behavior_version="1", implementation_version="1"
        )

        async def before_tool_call(self, context):
            if context.tool_name != "write":
                return None
            if block == "before_tool_call_hook":
                return BeforeToolCallDecision(action="block", block_reason="held")
            return BeforeToolCallDecision(
                action="proceed_modified", modified_arguments={"extra": True}
            )

    class Observer(RuntimeHook):
        execution_profile_identity = ExecutionProfileBehaviorIdentity(
            name="tests:observer", behavior_version="1", implementation_version="1"
        )

        async def before_tool_call(self, context):
            if context.tool_name == "write":
                raise ValueError("observer failed")

    async def scenario():
        clock, first, script = _Clock(), _Owner(), ["write"]
        write = _Record(
            _Record.spec.model_copy(
                update={
                    "name": "write",
                    "effect": effect,
                    "input_schema": {"type": "object", "additionalProperties": False},
                }
            )
        )
        async with _app(
            script,
            clock,
            tmp_path if backend == "sqlite" else None,
            hooks=[Refuse(), Observer()] if failed_tail else [Refuse()],
            write=write,
        ) as app:
            store = app._runtime_session_store
            with patch.object(
                _Record, "run", side_effect=AssertionError("unexpected dispatch")
            ) as run:
                await _deliver_first_text_run(app, first, pin=_PIN)
                original = await _completion(app, first)
                assert original is not None
                for answered in (False, True):
                    session = await store.load("sample")
                    owner = _Owner(_SettledDeliveryElection)
                    pin = _SettledDeliveryPin(
                        "sample", session.instance_id, session.run_epoch, "plain", "next"
                    )
                    script.append("write")
                    if answered:
                        script.append("ask_user")
                    await _deliver_settled_text_resume(app, owner, pin=pin)
                    if answered:
                        await _resolve(app, clock, "ask_user")
                    result = await _deliver_settled_text_resume(app, owner, pin=pin)
                    assert result.completion is not None
                run.assert_not_called()
            snapshot = await _snapshot(store)
            blocks = [e for e in snapshot[2] if e.type == EventType.TOOL_CALL_BLOCKED]
            assert [e.payload["blocked_by"] for e in blocks] == [block] * 3
            assert await _completion(app, first) == original
            if effect is not ToolEffect.EXTERNAL:
                await _reject_replay(app, first, blocks[0])
            query = store.query_events

            async def missing(request):
                remove = EventType.HOOK_FAILED if failed_tail else EventType.HOOK_STARTED
                return [row for row in await query(request) if row.event.type != remove]

            with patch.object(store, "query_events", missing):
                assert await _completion(app, first) is None
            with patch.object(
                ToolEffectStateOwner,
                "resolve_call",
                return_value=SimpleNamespace(state="executing"),
            ):
                assert await _completion(app, first) is None
            assert await _snapshot(store) == snapshot

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(
    ("effect", "timeout"),
    [
        (ToolEffect.IDEMPOTENT, True),
        (ToolEffect.NONE, True),
        (ToolEffect.IDEMPOTENT, False),
        (ToolEffect.EXTERNAL, False),
    ],
)
def test_direct_tool_outcome_on_create_and_resume(backend, effect, timeout, tmp_path):
    calls = []

    class Write(_Record):
        spec = _Record.spec.model_copy(update={"name": "write", "effect": effect})

        async def run(self, ctx, args):
            calls.append(1)
            if timeout:
                await asyncio.Event().wait()
            return ToolResult(
                content="done", structured={"short_circuited_by": "before_tool_call_hook"}
            )

    async def scenario():
        clock, first = _Clock(), _Owner()
        script = ["write"]
        config = (
            CayuConfig(tool_execution=ToolExecutionConfig(tool_timeout_seconds=0.05))
            if timeout
            else None
        )
        async with _app(
            script, clock, tmp_path if backend == "sqlite" else None, config=config, write=Write()
        ) as app:
            store = app._runtime_session_store
            await _deliver_first_text_run(app, first, pin=_PIN)
            session = await store.load("sample")
            assert session.status is SessionStatus.COMPLETED
            pin = _SettledDeliveryPin(
                "sample", session.instance_id, session.run_epoch, "plain", "next"
            )
            owner = _Owner(_SettledDeliveryElection)
            script.append("write")
            await _deliver_settled_text_resume(app, owner, pin=pin)
            snapshot = await _snapshot(store)
            assert snapshot[0].status is SessionStatus.COMPLETED
            unknown = timeout and effect is ToolEffect.IDEMPOTENT
            if timeout:
                failures = [e for e in snapshot[2] if e.type == EventType.TOOL_CALL_FAILED]
                assert len(failures) == 2
                for event in failures:
                    assert event.payload["terminal_outcome"] == "tool_execution_timeout"
                    assert event.payload["outcome_unknown"] is unknown
            for result in (
                await _deliver_first_text_run(app, first, pin=_PIN),
                await _deliver_settled_text_resume(app, owner, pin=pin),
            ):
                assert result.status.value == "admitted"
                assert (result.completion is None) is unknown
            if effect is ToolEffect.EXTERNAL:
                with patch.object(ToolEffectStateOwner, "resolve_call", return_value=None):
                    assert await _completion(app, first) is None
                query = store.query_events

                async def forged(request):
                    rows = await query(request)
                    for row in rows:
                        if row.event.type == EventType.TOOL_CALL_COMPLETED:
                            row.event.payload["short_circuited_by"] = "before_tool_call_hook"
                    return rows

                with patch.object(store, "query_events", forged):
                    assert await _completion(app, first) is None
            assert len(calls) == 2
            assert await _snapshot(store) == snapshot

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("action", ["ask_user", "record", "sleep_until"])
def test_original_answered_delivery(backend, action, tmp_path):
    async def scenario():
        clock = _Clock()
        owner = _Owner()
        async with _app([action], clock, tmp_path if backend == "sqlite" else None) as app:
            store = app._runtime_session_store

            async def deliver():
                return await _deliver_first_text_run(app, owner, pin=_PIN)

            assert await deliver() is None
            paused = await _snapshot(store)
            assert paused[0].status is SessionStatus.INTERRUPTED
            assert (await deliver()).completion is None
            assert await _snapshot(store) == paused
            await _resolve(app, clock, action)
            completed = await _snapshot(store)
            assert completed[0].status is SessionStatus.COMPLETED

            load = _first_delivery.load_runtime_session_checkpoint_snapshot
            with patch.object(
                _first_delivery, "load_runtime_session_checkpoint_snapshot", wraps=load
            ) as reread:
                proof = (await deliver()).completion
                assert reread.await_count == 3
            assert proof is not None
            assert owner.preparation is not None
            assert proof.interaction_id == owner.preparation.expectation.interaction_id
            assert proof.admitted_run_epoch == paused[0].run_epoch - 1
            assert (
                proof.released_run_epoch == completed[0].run_epoch == proof.admitted_run_epoch + 3
            )
            assert proof.session_instance_id == completed[0].instance_id
            assert proof.completion_event_id == next(
                e.id for e in completed[2] if e.type is EventType.INTERACTION_COMPLETED
            )

            # Remove each piece of insert-only evidence, including the wake handover.
            read = store.load_runtime_publication_receipt
            kinds = {
                "ask_user": ["user-input-open", "user-input-close"],
                "record": ["approval-open", "approval-close"],
                "sleep_until": ["wake-open", "wake-close", "user-input-close"],
            }
            for kind in kinds[action]:

                async def missing(sid, publication_id, *, drop=kind):
                    if publication_id.startswith(drop + ":"):
                        return None
                    return await read(sid, publication_id)

                with patch.object(store, "load_runtime_publication_receipt", missing):
                    assert (await deliver()).completion is None

            # Change only after the authorized snapshot, between reads of the proof.
            async def prune(sid, publication_id):
                if snapshots.await_count == 2:
                    return None
                return await read(sid, publication_id)

            with (
                patch.object(
                    _first_delivery, "load_runtime_session_checkpoint_snapshot", wraps=load
                ) as snapshots,
                patch.object(store, "load_runtime_publication_receipt", prune),
            ):
                assert (await deliver()).completion is None
                assert snapshots.await_count == 2
            if action == "record":
                with patch.object(ToolEffectStateOwner, "resolve_call", return_value=None):
                    assert (await deliver()).completion is None
            assert await _snapshot(store) == completed

    asyncio.run(scenario())


@pytest.mark.parametrize("cut", ["paused", "interrupted", "summary", "hook", "released"])
def test_retained_wake_handover(cut, tmp_path):
    from cayu.runtime._session_wake_publication import close_pending_wake
    from cayu.sessions.authority import _canonical_runtime_publication_digest

    async def scenario():
        clock = _Clock()
        owner = _Owner()

        class Summarize(RuntimeHook):
            execution_profile_identity = ExecutionProfileBehaviorIdentity(
                name="tests:summarize", behavior_version="1", implementation_version="1"
            )

            async def after_session_interrupted(self, context):
                await close()
                await app.session_store.set_summary("sample", "Waiting for the timer")

        hooks = [Summarize()] if cut == "hook" else None
        async with _app(["sleep_until"], clock, tmp_path, hooks=hooks) as app:
            store = app._runtime_session_store
            emit = app._event_writer.emit
            release = store.release_session_invocation

            async def close():
                # Run the real handover outside the store lock, then leave resolution
                # to the next delivery, as after a lost acknowledgement.
                clock.now += timedelta(seconds=30)
                session = await store.load("sample")
                assert session.status is SessionStatus.INTERRUPTED
                pending = await close_pending_wake(
                    session_store=app.session_store,
                    event_writer=app._event_writer,
                    session=session,
                    transition="woke",
                )
                assert pending is not None

            async def after_pause(event):
                if cut == "paused" and event.type is EventType.TURN_COMPLETED:
                    await close()
                return await emit(event)

            async def before_release(command):
                if cut in ("interrupted", "summary"):
                    await close()
                    if cut == "summary":
                        await app.session_store.set_summary("sample", "Waiting for the timer")
                return await release(command)

            with (
                patch.object(app._event_writer, "emit", after_pause),
                patch.object(store, "release_session_invocation", before_release),
            ):
                assert await _deliver_first_text_run(app, owner, pin=_PIN) is None
            if cut == "released":
                await close()
            checkpoint = await store.load_checkpoint("sample")
            pending = checkpoint["pending_user_input"]
            action = pending["input_id"]
            epoch = pending["source_run_epoch"]
            handover = await store.load_runtime_publication_receipt(
                "sample", f"wake-close:{action}"
            )
            assert handover.source_run_epoch == epoch + (cut == "released")
            ledger = _InvocationLifecycleReceiptLedger.model_validate(
                checkpoint[INVOCATION_LIFECYCLE_RECEIPT_CHECKPOINT_KEY]
            )
            (released,) = [
                r.result_session
                for r in ledger.receipts
                if r.kind == InvocationLifecycleCommandKind.RELEASE
            ]
            if cut == "summary":
                assert released.last_activity_at == handover.published_at
                assert released.updated_at != handover.published_at
            events = await store.load_events("sample")
            boundary = next(e for e in events if e.type is EventType.SESSION_INTERRUPTED)
            woke = next(e for e in events if e.id == handover.appended_event_ids[0])
            assert (events.index(woke) < events.index(boundary)) == (cut == "paused")
            if cut == "hook":
                outcome = next(
                    e
                    for e in events
                    if e.type == EventType.HOOK_COMPLETED
                    and e.payload.get("phase") == "after_session_interrupted"
                )
                assert events.index(woke) < events.index(outcome)
                assert handover.published_at not in (released.updated_at, released.last_activity_at)
            await deliver_session_wake(app, session_id="sample", wake_id=action)
            completed = await _snapshot(store)
            assert completed[0].status is SessionStatus.COMPLETED

        async with _app([], clock, tmp_path, hooks=hooks) as reopened:
            store = reopened._runtime_session_store
            proof = await _completion(reopened, owner)
            assert proof is not None and proof.admitted_run_epoch == epoch
            assert proof.released_run_epoch == epoch + 3
            assert proof.completion_event_id == next(
                e.id for e in completed[2] if e.type == EventType.INTERACTION_COMPLETED
            )

            read = store.load_runtime_publication_receipt

            def rehashed(**fields):
                receipt = handover.model_copy(update=fields)
                material = receipt.model_dump(mode="json", exclude={"publication_digest"})
                return receipt.model_copy(
                    update={"publication_digest": _canonical_runtime_publication_digest(material)}
                )

            changes = [rehashed(source_run_epoch=epoch + 2)]
            if cut == "paused":
                # Release cannot yet have run, even with a consistent digest.
                changes.extend(
                    [
                        rehashed(source_run_epoch=epoch + 1),
                        rehashed(transcript_start_cursor=0, transcript_end_cursor=0),
                    ]
                )
            if cut == "summary":
                changes.append(handover.model_copy(update={"published_at": released.updated_at}))
            if cut == "interrupted":
                alternate = rehashed(source_run_epoch=epoch + 1)
                changes.append(handover.model_copy(update={"source_run_epoch": epoch + 1}))
                load = _first_delivery.load_runtime_session_checkpoint_snapshot

                async def inconsistent(sid, publication_id):
                    if snapshots.await_count == 2 and publication_id == handover.publication_id:
                        return alternate
                    return await read(sid, publication_id)

                # Each epoch is possible here, but the two authorized scans must agree.
                with (
                    patch.object(
                        _first_delivery, "load_runtime_session_checkpoint_snapshot", wraps=load
                    ) as snapshots,
                    patch.object(store, "load_runtime_publication_receipt", inconsistent),
                ):
                    assert await _completion(reopened, owner) is None
                    assert snapshots.await_count == 2
            for replacement in changes:

                async def changed(sid, publication_id, *, receipt=replacement):
                    if publication_id == handover.publication_id:
                        return receipt
                    return await read(sid, publication_id)

                with patch.object(store, "load_runtime_publication_receipt", changed):
                    assert await _completion(reopened, owner) is None
            if cut == "paused":
                await _reject_incomplete_wake(reopened, owner, boundary.id)
            assert await _snapshot(store) == completed

    asyncio.run(scenario())


@pytest.mark.parametrize("change", ["continuation", "wake", "epoch_type", "extra"])
def test_wake_interruption_must_preserve_decision_payload(change):
    from cayu.sessions._interaction_receipts import _load_invocation_terminal_event_receipt
    from cayu.sessions._paired_writes import owed_decision_from_install_mutation

    async def scenario():
        clock, owner = _Clock(), _Owner()
        async with _app(["sleep_until"], clock) as app:
            store = app._runtime_session_store
            emit = app._event_writer.emit

            async def write(event):
                if event.type == EventType.SESSION_INTERRUPTED:
                    # Alter the prepared event before the real append, so both
                    # the terminal receipt and the release cover the stored event.
                    if change == "continuation":
                        event.payload["continuation"]["input_id"] = "other-input"
                    elif change == "wake":
                        event.payload["wake"]["wake_id"] = "other-wake"
                    elif change == "epoch_type":
                        event.payload["continuation"]["source_run_epoch"] = True
                    else:
                        event.payload["finalization_note"] = "finished"
                return await emit(event)

            with patch.object(app._event_writer, "emit", write):
                assert await _deliver_first_text_run(app, owner, pin=_PIN) is None
            await _resolve(app, clock, "sleep_until")
            completed = await _snapshot(store)
            session, _, events, _ = completed
            assert session.status == SessionStatus.COMPLETED
            boundary = next(e for e in events if e.type == EventType.SESSION_INTERRUPTED)
            terminal = _load_invocation_terminal_event_receipt(
                await store._load_historical_interaction_settlement_record(
                    "sample", boundary.id, terminal=True
                )
            )
            assert terminal.event == boundary
            pause = next(e for e in events if e.type == EventType.INTERACTION_PAUSED)
            receipt = await store._load_historical_interaction_settlement_receipt(
                "sample",
                expected_session_instance_id=session.instance_id,
                expected_event=pause,
                expected_profile=terminal.active_profile.profile,
            )
            decision = owed_decision_from_install_mutation(
                receipt.checkpoint_mutation, event=pause, to_status=receipt.to_status
            )
            frozen = decision.terminal_payload
            assert decision.terminal_event_id == boundary.id
            assert (
                frozen["wake"]["wake_id"] == frozen["continuation"]["input_id"] == frozen["wake_id"]
            )
            if change == "extra":
                assert boundary.payload == {**frozen, "finalization_note": "finished"}
                assert await _completion(app, owner) is not None
            else:
                if change == "epoch_type":
                    assert type(frozen["continuation"]["source_run_epoch"]) is int
                    assert boundary.payload["continuation"]["source_run_epoch"] is True
                else:
                    assert boundary.payload[change] != frozen[change]
                assert await _completion(app, owner) is None
            assert await _snapshot(store) == completed

    asyncio.run(scenario())


async def _reject_incomplete_wake(app, owner, event_id):
    store = app._runtime_session_store
    load = store._load_historical_interaction_settlement_receipt

    async def no_decision(*args, **kwargs):
        receipt = await load(*args, **kwargs)
        if receipt.event.type is EventType.INTERACTION_PAUSED:
            return receipt.model_copy(update={"checkpoint_mutation": None})
        return receipt

    with patch.object(store, "_load_historical_interaction_settlement_receipt", no_decision):
        assert await _completion(app, owner) is None

    query = store.query_events

    async def reordered(request):
        rows = await query(request)
        if request.event_id == event_id:
            return [rows[0].model_copy(update={"sequence": 1})]
        return rows

    with patch.object(store, "query_events", reordered):
        assert await _completion(app, owner) is None

    record = store._load_historical_interaction_settlement_record
    reads = 0

    async def pruned(sid, key, *, terminal=False):
        nonlocal reads
        if terminal and key == event_id:
            reads += 1
            if reads == 2:
                return None
        return await record(sid, key, terminal=terminal)

    with patch.object(store, "_load_historical_interaction_settlement_record", pruned):
        assert await _completion(app, owner) is None
        assert reads == 2


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_settled_delivery_after_successive_pauses(backend, tmp_path):
    async def scenario():
        script = ["ask_user"]
        clock = _Clock()
        first = _Owner()
        async with _app(script, clock, tmp_path if backend == "sqlite" else None) as app:
            await _deliver_first_text_run(app, first, pin=_PIN)
            await _resolve(app, clock, "ask_user")
            baseline = await _deliver_first_text_run(app, first, pin=_PIN)
            assert baseline is not None
            original = baseline.completion
            assert original is not None
            owner = _Owner(_SettledDeliveryElection)
            pin = _SettledDeliveryPin(
                "sample", original.session_instance_id, original.released_run_epoch, "plain", "next"
            )

            async def deliver():
                return await _deliver_settled_text_resume(app, owner, pin=pin)

            script.extend(["record", "ask_user"])
            assert await deliver() is None
            await _resolve(app, clock, "record", ToolApprovalDecision.DENY)
            assert (await deliver()).completion is None
            await _resolve(app, clock, "ask_user")
            proof = (await deliver()).completion
            assert proof is not None
            assert proof.admitted_run_epoch == pin.expected_run_epoch + 1
            assert proof.released_run_epoch == proof.admitted_run_epoch + 5
            assert owner.preparation is not None
            assert (
                proof.interaction_id == owner.preparation.interaction_id != original.interaction_id
            )
            assert await _deliver_first_text_run(app, first, pin=_PIN) == baseline

    asyncio.run(scenario())


def test_recovery_and_uncertainty_hold_the_delivery():
    async def scenario():
        clock = _Clock()
        owner = _Owner()
        async with _app(["ask_user"], clock) as app:
            store = app._runtime_session_store

            async def deliver():
                return await _deliver_first_text_run(app, owner, pin=_PIN)

            await deliver()
            await _resolve(app, clock, "ask_user")
            assert (await deliver()).completion is not None
            load = store._load_historical_interaction_settlement_receipt
            for update in (
                {"recovery_claim_id": "claim"},
                {"status_changed": False},
                {"invocation_active_profile": None},
            ):

                async def changed(*args, override=update, **kwargs):
                    receipt = await load(*args, **kwargs)
                    if receipt.event.type == EventType.INTERACTION_PAUSED:
                        return receipt.model_copy(update=override)
                    return receipt

                with patch.object(
                    store, "_load_historical_interaction_settlement_receipt", changed
                ):
                    assert (await deliver()).completion is None

            query = store.query_events
            for event_type in (
                EventType.INTERACTION_PAUSED,
                EventType.INTERACTION_RESUMED,
                EventType.TOOL_CALL_COMPLETED,
                EventType.SESSION_RESUMED,
            ):

                async def pruned(request, remove=event_type):
                    return [r for r in await query(request) if r.event.type != remove]

                with patch.object(store, "query_events", pruned):
                    assert (await deliver()).completion is None

            async def manual(request):
                rows = await query(request)
                for row in rows:
                    if row.event.type == EventType.SESSION_RESUMED:
                        row.event.payload["manual_recovery"] = True
                return rows

            with patch.object(store, "query_events", manual):
                assert (await deliver()).completion is None

            with patch.object(
                ToolEffectStateOwner,
                "resolve_call",
                return_value=SimpleNamespace(state="outcome_unknown"),
            ):
                assert (await deliver()).completion is None

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize(
    ("settled", "revoke_at", "direct"),
    [
        pytest.param(False, 1, False, id="False-1"),
        pytest.param(False, 2, False, id="False-2"),
        pytest.param(True, 2, False, id="True-2"),
        pytest.param(True, 2, True, id="direct-2"),
    ],
)
def test_revocation_after_closure_read(backend, tmp_path, settled, revoke_at, direct):
    rules = (SessionAccessRule(allow_all=True),)
    full = SessionAccessScope(
        read=rules, inspect_state=rules, create=rules, execute=rules, modify=rules, delete=rules
    )

    class Policy(ResourceAccessPolicy):
        authority = "local"
        scope = full

        async def resolve(self, subject):
            return self.scope if subject == "reader" else SessionAccessScope()

    async def scenario():
        clock, owner, policy = _Clock(), _Owner(), Policy()
        binding = ResourceExecutionBinding(
            authority=policy.authority, subject="reader", admitted_json=encode_grant(full)
        )
        script = [] if settled else ["ask_user"]
        async with (
            _app(script, clock, tmp_path if backend == "sqlite" else None, policy) as app,
            execution_access(binding, policy, {}, store=app.session_store, session_id="sample"),
        ):
            store = app._runtime_session_store
            if settled:
                await _deliver_first_text_run(app, owner, pin=_PIN)
                session = await store.load("sample")
                assert session is not None and session.status is SessionStatus.COMPLETED
                owner = _Owner(_SettledDeliveryElection)
                pin = _SettledDeliveryPin(
                    "sample", session.instance_id, session.run_epoch, "plain", "next"
                )
                script.append("write" if direct else "ask_user")

            async def deliver():
                if settled:
                    return await _deliver_settled_text_resume(app, owner, pin=pin)
                return await _deliver_first_text_run(app, owner, pin=_PIN)

            await deliver()
            if not direct:
                await _resolve(app, clock, "ask_user")
            assert (await deliver()).completion is not None
            completed = await _snapshot(store)
            read = store.load_runtime_publication_receipt
            reads = 0

            async def revoke(sid, key):
                nonlocal reads
                receipt = await read(sid, key)
                if key.startswith("tool-round:" if direct else "user-input-close:"):
                    reads += 1
                    if reads == revoke_at:
                        policy.scope = replace(full, inspect_state=())
                return receipt

            with (
                patch.object(store, "load_runtime_publication_receipt", revoke),
                pytest.raises(ResourceAccessDenied),
            ):
                await deliver()
            assert reads == revoke_at
            policy.scope = full
            assert await _snapshot(store) == completed

    asyncio.run(scenario())


@pytest.mark.parametrize("sibling", ["record", "write"])
def test_grants_match_each_calls_policy(sibling):
    async def scenario():
        clock, owner = _Clock(), _Owner()
        async with _app([("record", sibling)], clock) as app:
            store = app._runtime_session_store

            async def probe():
                return await _deliver_first_text_run(app, owner, pin=_PIN)

            await probe()
            await _resolve(app, clock, "record")
            proof = await probe()
            assert proof is not None and proof.completion is not None
            query = store.query_events
            grants = [
                e
                for e in await store.load_events("sample")
                if e.type == EventType.TOOL_CALL_APPROVED
            ]
            assert len(grants) == (2 if sibling == "record" else 1)

            async def missing(request):
                return [r for r in await query(request) if r.event.id != grants[-1].id]

            with patch.object(store, "query_events", missing):
                held = await probe()
                assert held is not None and held.completion is None

    asyncio.run(scenario())


def test_external_rounds_and_changed_references_hold_the_delivery():
    async def scenario():
        clock, owner = _Clock(), _Owner()
        async with _app(["write", "ask_user", "write"], clock) as app:
            store = app._runtime_session_store

            async def probe():
                result = await _deliver_first_text_run(app, owner, pin=_PIN)
                assert result is not None
                return result.completion

            await _deliver_first_text_run(app, owner, pin=_PIN)
            await _resolve(app, clock, "ask_user")
            assert await probe() is not None
            session, _, events, _ = await _snapshot(store)
            terminals = [
                e
                for e in events
                if e.type == EventType.TOOL_CALL_COMPLETED and e.tool_name == "write"
            ]
            assert len(terminals) == 2
            read = store.load_session_operation
            query = store.query_events
            for terminal in terminals:
                record = await ToolEffectStateOwner(store).resolve_call(
                    session,
                    tool_round_id=terminal.payload["tool_round_id"],
                    tool_call_id=terminal.payload["tool_call_id"],
                )
                assert record is not None
                key = effect_storage_key(record.intent)

                async def altered(sid, op, *, target=key):
                    if op == target:
                        return None
                    return await read(sid, op)

                with patch.object(store, "load_session_operation", altered):
                    assert await probe() is None

                async def pruned(request, *, drop=terminal.id):
                    return [r for r in await query(request) if r.event.id != drop]

                with patch.object(store, "query_events", pruned):
                    assert await probe() is None
            for field in ("result_digest", "approval_id", "revision"):
                reads = 0

                async def conflict(sid, op, *, change=field):
                    nonlocal reads
                    raw = await read(sid, op)
                    if op == key:
                        reads += 1
                        raw = deepcopy(raw)
                        if change == "revision":
                            if reads == 2:
                                raw["revision"] += 1
                        elif change == "approval_id":
                            raw["intent"]["approval_id"] = "different"
                        else:
                            raw["terminal"]["result_digest"] = "0" * 64
                    return raw

                with patch.object(store, "load_session_operation", conflict):
                    assert await probe() is None
            for kind in (EventType.INTERACTION_STARTED, EventType.INTERACTION_RESUMED):
                reads = 0

                async def changed(request, *, target=kind):
                    nonlocal reads
                    rows = await query(request)
                    for row in rows:
                        if row.event.type == target:
                            reads += 1
                            if reads == 2:
                                row.event.payload["active_duration_ms"] += 1
                    return rows

                with patch.object(store, "query_events", changed):
                    assert await probe() is None
                    assert reads == 2

    asyncio.run(scenario())


async def _completion(app, owner):
    result = await _deliver_first_text_run(app, owner, pin=_PIN)
    assert result is not None
    return result.completion


async def _without_exposure(app, owner, terminal):
    store = app._runtime_session_store
    query = store.query_events

    async def pruned(request):
        nonlocal reads
        records = await query(request)
        for record in records:
            event = record.event
            if (
                event.type == EventType.TOOL_EXPOSURE_RECORDED
                and event.payload["model_step_id"] == terminal.payload["model_step_id"]
            ):
                reads += 1
                if reads == drop:
                    return [row for row in records if row.sequence != record.sequence]
        return records

    for drop in (1, 2):
        reads = 0
        with patch.object(store, "query_events", pruned):
            assert await _completion(app, owner) is None
            assert reads == drop


@pytest.mark.parametrize("name", ["unknown", "write", "exec_command"])
@pytest.mark.parametrize(("before", "backend"), [(True, "sqlite"), (False, "memory")])
def test_answered_after_tool_refusal(name, before, backend, tmp_path):
    async def scenario():
        clock, owner = _Clock(), _Owner()
        script = [name, "ask_user"] if before else ["ask_user", name]
        async with _app(
            script,
            clock,
            tmp_path if backend == "sqlite" else None,
            tool_policy=StaticToolPolicy(deny=["write"]),
        ) as app:
            store = app._runtime_session_store

            await _deliver_first_text_run(app, owner, pin=_PIN)
            await _resolve(app, clock, "ask_user")
            snapshot = await _snapshot(store)
            assert snapshot[0].status is SessionStatus.COMPLETED
            start, end = [
                e
                for e in snapshot[2]
                if e.tool_name == name
                and e.type
                in {
                    EventType.TOOL_CALL_STARTED,
                    EventType.TOOL_CALL_FAILED,
                    EventType.TOOL_CALL_BLOCKED,
                }
            ]
            assert start.type == EventType.TOOL_CALL_STARTED
            if name == "unknown":
                assert "effect" not in start.payload
                assert end.type == EventType.TOOL_CALL_FAILED
            else:
                assert end.type == EventType.TOOL_CALL_BLOCKED
                assert end.payload["denied_by"] == (
                    "command_policy" if name == "exec_command" else "tool_policy"
                )
            effect = await ToolEffectStateOwner(store).resolve_call(
                snapshot[0],
                tool_round_id=end.payload["tool_round_id"],
                tool_call_id=end.payload["tool_call_id"],
            )
            if name == "exec_command":
                assert effect is not None and effect.state == "failed"
                key = effect_storage_key(effect.intent)
                read = store.load_session_operation

                async def missing(sid, op):
                    return None if op == key else await read(sid, op)

                with patch.object(store, "load_session_operation", missing):
                    assert await _completion(app, owner) is None
            else:
                assert effect is None
                if name == "unknown":
                    await _without_exposure(app, owner, end)
                else:
                    reauthorized = end.model_copy(deep=True)
                    reauthorized.payload["blocked_by"] = "tool_policy_reauthorization"
                    invalid = end.model_copy(deep=True)
                    invalid.payload["metadata"]["reason"] = "invalid_arguments"
                    for conflict in (reauthorized, invalid):
                        with pytest.raises(ValueError):
                            _check_block(conflict, started=True, hidden=None, effect=None)
            assert await _completion(app, owner) is not None
            assert await _snapshot(store) == snapshot

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_unexposed_approval_sibling(backend, tmp_path):
    async def scenario():
        clock, owner = _Clock(), _Owner()
        exposure = StaticToolExposurePolicy(profile_id="limited", tools=["record"])
        async with _app(
            [("write", "record")],
            clock,
            tmp_path if backend == "sqlite" else None,
            exposure=exposure,
        ) as app:
            await _deliver_first_text_run(app, owner, pin=_PIN)
            await _resolve(app, clock, "record")
            snapshot = await _snapshot(app._runtime_session_store)
            assert snapshot[0].status is SessionStatus.COMPLETED
            [blocked] = [
                e
                for e in snapshot[2]
                if e.tool_name == "write"
                and e.type in {EventType.TOOL_CALL_STARTED, EventType.TOOL_CALL_BLOCKED}
            ]
            assert blocked.payload["blocked_by"] == "tool_exposure"
            with pytest.raises(ValueError):
                _check_block(blocked, started=True, hidden=True, effect=None)
            with pytest.raises(ValueError):
                _check_block(blocked, started=False, hidden=False, effect=None)
            await _without_exposure(app, owner, blocked)
            assert await _completion(app, owner) is not None

    asyncio.run(scenario())


@pytest.mark.parametrize("decision", [ToolApprovalDecision.APPROVE, ToolApprovalDecision.DENY])
def test_unlimited_approval_delivery(decision):
    async def scenario():
        clock, owner = _Clock(), _Owner()
        config = CayuConfig(run=RunDefaults(max_steps=None))
        async with _app(["record"], clock, config=config) as app:
            await _deliver_first_text_run(app, owner, pin=_PIN)
            await _resolve(app, clock, "record", decision)
            snapshot = await _snapshot(app._runtime_session_store)
            assert snapshot[0].status is SessionStatus.COMPLETED
            [request] = [e for e in snapshot[2] if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED]
            assert request.payload["approval"]["max_steps_unbounded"] is True
            view = PendingToolApprovalEventView.from_event(request)
            assert "max_steps_unbounded" not in view.model_dump()
            conflict = request.model_copy(deep=True)
            conflict.payload["approval"]["max_steps"] = 1
            with pytest.raises(ValueError, match="cannot also carry a step cap"):
                PendingToolApprovalEventView.from_event(conflict)
            assert await _completion(app, owner) is not None

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "action,decision",
    [
        ("record", ToolApprovalDecision.APPROVE),
        ("record", ToolApprovalDecision.DENY),
        ("ask_user", None),
        ("sleep_until", None),
    ],
)
@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_unregistered_sibling(action, decision, backend, tmp_path):
    async def scenario():
        clock, owner = _Clock(), _Owner()
        calls = (action, "unknown") if backend == "memory" else ("unknown", action, "write")
        async with _app([calls], clock, tmp_path if backend == "sqlite" else None) as app:
            store = app._runtime_session_store
            await _deliver_first_text_run(app, owner, pin=_PIN)
            await _resolve(app, clock, action, decision)
            completed = await _snapshot(store)
            assert completed[0].status is SessionStatus.COMPLETED
            [end] = [
                e
                for e in completed[2]
                if e.tool_name == "unknown"
                and e.type
                in {
                    EventType.TOOL_CALL_STARTED,
                    EventType.TOOL_CALL_APPROVED,
                    EventType.TOOL_CALL_FAILED,
                    EventType.TOOL_CALL_APPROVAL_DENIED,
                }
            ]
            if decision == ToolApprovalDecision.DENY:
                assert end.type == EventType.TOOL_CALL_APPROVAL_DENIED
                assert end.payload["approval_required"] is False
            else:
                assert end.type == EventType.TOOL_CALL_FAILED
                assert end.payload["registration_state"] == "unregistered_at_policy_plan"
                assert end.payload["result"]["structured"]["error"] == "tool_not_registered"
            proof = await _completion(app, owner)
            assert proof is not None
            assert await _completion(app, owner) == proof
            query = store.query_events

            async def pruned(request):
                return [row for row in await query(request) if row.event.id != end.id]

            with patch.object(store, "query_events", pruned):
                assert await _completion(app, owner) is None

            async def ambiguous(request):
                rows = await query(request)
                for row in rows:
                    event = row.event
                    if event.type in {
                        EventType.TOOL_CALL_APPROVAL_REQUESTED,
                        EventType.SESSION_AWAITING_USER_INPUT,
                    }:
                        plan = event.payload.get("approval", event.payload)
                        for call in plan["tool_calls"]:
                            if call["tool_name"] == "unknown":
                                call["policy_evidence"] = "ambiguous"
                return rows

            if action == "sleep_until":
                await _without_wake_decision(app, owner)
            else:
                with patch.object(store, "query_events", ambiguous):
                    assert await _completion(app, owner) is None

            resolve = ToolEffectStateOwner.resolve_call

            async def unexpected(self, session, *, tool_round_id, tool_call_id):
                if (tool_round_id, tool_call_id) == (
                    end.payload["tool_round_id"],
                    end.payload["tool_call_id"],
                ):
                    return SimpleNamespace(state="executing")
                return await resolve(
                    self, session, tool_round_id=tool_round_id, tool_call_id=tool_call_id
                )

            with patch.object(ToolEffectStateOwner, "resolve_call", unexpected):
                assert await _completion(app, owner) is None
            assert await _snapshot(store) == completed

    asyncio.run(scenario())


async def _without_wake_decision(app, owner, sibling="unknown"):
    store = app._runtime_session_store
    load = store._load_historical_interaction_settlement_receipt

    async def changed(*args, **kwargs):
        nonlocal reads
        receipt = await load(*args, **kwargs)
        if receipt.event.type != EventType.INTERACTION_PAUSED:
            return receipt
        reads += 1
        if reads != drop:
            return receipt
        if drop == 1:
            return receipt.model_copy(update={"checkpoint_mutation": None})
        # Corrupt only the retained plan on reread, leaving all published events intact.
        mutation = deepcopy(receipt.checkpoint_mutation)
        [install] = mutation["operations"]
        plan = install["value"]["terminal_payload"]["continuation"]["tool_calls"]
        [call] = [item for item in plan if item["tool_name"] == sibling]
        call["policy_evidence"] = "ambiguous"
        return receipt.model_copy(update={"checkpoint_mutation": mutation})

    for drop in (1, 2):
        reads = 0
        with patch.object(store, "_load_historical_interaction_settlement_receipt", changed):
            assert await _completion(app, owner) is None
            assert reads == drop


@pytest.mark.parametrize("simulated_tool_executables", [("/opt/tools/pytest",)], indirect=True)
@pytest.mark.usefixtures("simulated_tool_executables")
@pytest.mark.parametrize(
    "action,decision",
    [
        ("ask_user", None),
        ("sleep_until", None),
        ("record", ToolApprovalDecision.APPROVE),
        ("record", ToolApprovalDecision.DENY),
    ],
)
def test_planned_command_denial(action, decision, tmp_path):
    async def scenario():
        clock, owner = _Clock(), _Owner()
        profile = command_profile()
        reopen = decision == ToolApprovalDecision.DENY
        path = tmp_path if reopen else None
        calls = ("run_command", action) if reopen else (action, "run_command")
        async with _app([calls], clock, path, commands=profile) as app:
            store = app._runtime_session_store
            await _deliver_first_text_run(app, owner, pin=_PIN)
            if action == "record":
                page = await store.query_pending_actions(PendingActionQuery(session_id="sample"))
                assert not page.issues
                [pending] = page.actions
                [request] = [
                    e
                    for e in await store.load_events("sample")
                    if e.type == EventType.TOOL_CALL_APPROVAL_REQUESTED
                ]
                view = PendingToolApprovalEventView.from_event(request)
                assert pending.approval_id == view.approval_id
                assert (
                    PendingToolApprovalEventView.model_validate_json(view.model_dump_json()) == view
                )
                for call in view.tool_calls:
                    assert call.arguments_state == "quarantined" and call.arguments is None
                    if call.tool_name == "run_command":
                        assert call.command_denial_code is CommandDenialCode.UNKNOWN_SELECTOR
                    else:
                        assert "command_denial_code" not in call.model_dump()
            await _resolve(app, clock, action, decision)
            completed = await _snapshot(store)
            assert completed[0].status is SessionStatus.COMPLETED
            [block] = [e for e in completed[2] if e.tool_name == "run_command"]
            assert block.type == EventType.TOOL_CALL_BLOCKED
            assert block.payload["denied_by"] == "tool_policy"
            assert block.payload["metadata"]["command_denial_code"] == "unknown_selector"
            proof = await _completion(app, owner)
            assert proof is not None and owner.preparation is not None
            assert proof.interaction_id == owner.preparation.expectation.interaction_id
            [end] = [e for e in completed[2] if e.type == EventType.INTERACTION_COMPLETED]
            assert proof.completion_event_id == end.id
            assert await _completion(app, owner) == proof
            if action == "ask_user":
                await _check_denial_conflicts(store, completed, block)
            if action == "sleep_until":
                await _without_wake_decision(app, owner, "run_command")
            assert await _snapshot(store) == completed

            if decision == ToolApprovalDecision.APPROVE:
                pin = _SettledDeliveryPin(
                    "sample", proof.session_instance_id, proof.released_run_epoch, "plain", "next"
                )
                next_owner = _Owner(_SettledDeliveryElection)
                assert await _deliver_settled_text_resume(app, next_owner, pin=pin) is None
                next_run = await _deliver_settled_text_resume(app, next_owner, pin=pin)
                assert next_run is not None and next_run.completion is not None
                assert next_run.completion.interaction_id != proof.interaction_id

        if reopen:
            async with _app([], clock, path, commands=profile) as app:
                assert await _completion(app, owner) == proof
                assert await _snapshot(app._runtime_session_store) == completed

    with patch.object(
        LocalRunner, "exec", side_effect=AssertionError("Unexpected dispatch")
    ) as run:
        asyncio.run(scenario())
        run.assert_not_called()


async def _check_denial_conflicts(store, snapshot, block):
    session, _, events, _ = snapshot
    [question] = [e for e in events if e.type == EventType.SESSION_AWAITING_USER_INPUT]
    close = await store.load_runtime_publication_receipt(
        session.id, "user-input-close:" + question.payload["input_id"]
    )
    outcomes = [e for e in events if e.id in close.intent["referenced_event_ids"]]

    async def check(payload, rows=outcomes):
        return await _outcomes(store, session, close, rows, input_plan=(question, payload))

    assert await check(question.payload)
    withheld = deepcopy(question.payload)
    for call in withheld["tool_calls"]:
        call.pop("metadata", None)
        call.pop("reason", None)
    assert await check(withheld)

    gate = deepcopy(question.payload)
    gate["tool_calls"][0]["command_denial_code"] = "unknown_selector"
    with pytest.raises(ValueError):
        await check(gate)
    for change in (
        {"command_denial_code": "unsupported"},
        {"command_denial_code": None},
        {"command_denial_code": "argument_count"},
        {"policy_decision": "allow"},
        {"policy_decision": None, "policy_evidence": "unregistered"},
        {"arguments": {}},
        {"unsupported": True},
    ):
        payload = deepcopy(question.payload)
        payload["tool_calls"][1].update(change)
        with pytest.raises((TypeError, ValueError)):
            await check(payload)
    with pytest.raises(ValueError):
        await check(question.payload, [e for e in outcomes if e.id != block.id])

    extra = block.model_copy(update={"type": EventType.TOOL_CALL_APPROVED})
    with pytest.raises(ValueError):
        await check(question.payload, [extra, *outcomes])

    async def unexpected(self, session, *, tool_round_id, tool_call_id):
        if tool_call_id == block.payload["tool_call_id"]:
            return SimpleNamespace(state="executing")
        return None

    with (
        patch.object(ToolEffectStateOwner, "resolve_call", unexpected),
        pytest.raises(ValueError),
    ):
        await check(question.payload)

    for change in (
        {"decision": "allow"},
        {"denied_by": "command_policy"},
        {"blocked_by": "tool_policy_reauthorization"},
        {"metadata": {"command_denial_code": "output_mode"}},
        {"idempotency_key": "different"},
    ):
        conflict = block.model_copy(deep=True)
        conflict.payload.update(change)
        with pytest.raises(ValueError):
            _check_planned_denial(conflict, CommandDenialCode.UNKNOWN_SELECTOR)
    conflict = block.model_copy(deep=True)
    conflict.payload["result"]["structured"]["metadata"]["command_denial_code"] = "output_mode"
    with pytest.raises(ValueError):
        _check_planned_denial(conflict, CommandDenialCode.UNKNOWN_SELECTOR)


@pytest.mark.parametrize(
    ("action", "missing"),
    [("ask_user", "rebind"), ("sleep_until", "rebind"), ("sleep_until", "release")],
)
def test_last_authorized_snapshot_requires_retained_hop(action, missing):
    async def scenario():
        clock, owner = _Clock(), _Owner()
        async with _app([action], clock) as app:
            await _deliver_first_text_run(app, owner, pin=_PIN)
            await _resolve(app, clock, action)
            load = _first_delivery.load_runtime_session_checkpoint_snapshot
            reads = 0

            async def pruned(*args, **kwargs):
                nonlocal reads
                session, checkpoint = await load(*args, **kwargs)
                reads += 1
                if reads == 3:
                    assert checkpoint is not None
                    key = INVOCATION_LIFECYCLE_RECEIPT_CHECKPOINT_KEY
                    ledger = _InvocationLifecycleReceiptLedger.model_validate(checkpoint[key])
                    retained = tuple(
                        r
                        for r in ledger.receipts
                        if r.kind != InvocationLifecycleCommandKind(missing)
                        or r.result_session.status is SessionStatus.COMPLETED
                    )
                    assert len(retained) == len(ledger.receipts) - 1
                    checkpoint = {
                        **checkpoint,
                        key: _InvocationLifecycleReceiptLedger(receipts=retained).model_dump(
                            mode="json"
                        ),
                    }
                return session, checkpoint

            with patch.object(_first_delivery, "load_runtime_session_checkpoint_snapshot", pruned):
                assert await _completion(app, owner) is None
                assert reads == 3
            assert await _completion(app, owner) is not None

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("structured", "accepted"),
    [
        ({"error": "tool_not_registered"}, True),
        (None, True),
        ({"error": "tool_not_registered", "extra": 1}, False),
        ({"error": "other"}, False),
    ],
)
def test_unregistered_started_call_accepts_coded_and_legacy_shapes(structured, accepted):
    from tests._session_provenance import fixture_session_invocation

    from cayu.events import Event
    from cayu.sessions.records import Session

    async def scenario():
        store = InMemorySessionStore()
        session = Session(
            id="s",
            agent_name="assistant",
            provider_name="fixture",
            model="m",
            invocation=fixture_session_invocation("s"),
        )
        key = tool_idempotency_key(session_id="s", tool_round_id="r1", tool_call_id="c1")
        common = {
            "tool_round_id": "r1",
            "tool_call_id": "c1",
            "idempotency_key": key,
        }
        start = Event(
            type=EventType.TOOL_CALL_STARTED,
            session_id="s",
            agent_name="assistant",
            tool_name="missing_tool",
            payload=dict(common),
        )
        terminal = Event(
            type=EventType.TOOL_CALL_FAILED,
            session_id="s",
            agent_name="assistant",
            tool_name="missing_tool",
            payload={
                **common,
                "result": ToolResult(
                    content="Tool not registered: missing_tool",
                    structured=structured,
                    is_error=True,
                ).model_dump(mode="json"),
            },
        )
        if accepted:
            await _check_started_call(store, session, start, terminal, None, ordinary=True)
        else:
            with pytest.raises(ValueError):
                await _check_started_call(store, session, start, terminal, None, ordinary=True)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("extra_detail", "accepted"),
    [
        ({"error": "tool_not_registered"}, True),
        ({}, True),
        ({"error": "other"}, False),
        ({"error": "tool_not_registered", "extra": 1}, False),
    ],
)
def test_unregistered_sibling_accepts_coded_and_legacy_shapes(extra_detail, accepted):
    from cayu.events import Event

    key = tool_idempotency_key(
        session_id="s",
        tool_round_id="r1",
        tool_call_id="c1",
        pause_id="in1",
    )
    common = {
        "model_step_id": "step1",
        "model_attempt_id": "att1",
        "tool_round_id": "r1",
        "tool_call_id": "c1",
        "input_id": "in1",
    }
    detail = {
        **common,
        "tool_name": "missing_tool",
        "registration_state": "unregistered_at_policy_plan",
        **extra_detail,
    }
    event = Event(
        type=EventType.TOOL_CALL_FAILED,
        session_id="s",
        agent_name="assistant",
        tool_name="missing_tool",
        payload={
            **common,
            "idempotency_key": key,
            "registration_state": "unregistered_at_policy_plan",
            "result": ToolResult(
                content="Tool was not registered when the policy plan was recorded: missing_tool",
                structured=detail,
                is_error=True,
            ).model_dump(mode="json"),
        },
    )
    if accepted:
        _check_unregistered_sibling(event, None, None)
    else:
        with pytest.raises(ValueError):
            _check_unregistered_sibling(event, None, None)

"""Completed-run recovery reports copy-back failures instead of raising an evidence conflict."""

from __future__ import annotations

import asyncio
import contextlib
import os
import stat
import uuid
from pathlib import Path

import pytest

import cayu.environments.bindings as bindings
from cayu import (
    AgentSpec,
    CayuApp,
    Event,
    EventType,
    Message,
    RunRequest,
    SessionStatus,
    Tool,
    ToolContext,
    ToolEffect,
    ToolResult,
    ToolSpec,
)
from cayu.environments import Environment, EnvironmentSpec, SyncBinding
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.runtime import ToolCompletionPolicy
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions._completion_finalization import (
    PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY,
)
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
    active_invocation_execution_profile_is_released,
)
from cayu.sessions._invocation_scope import (
    _activate_session_interaction,
    _deactivate_session_interaction,
)
from cayu.sessions.execution import SessionExecutionConfig
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.messaging import EnqueueSessionMessageRequest, SessionMessageDeliveryMode
from cayu.sessions.recovery import (
    IncompleteSessionRecoveryAction,
    IncompleteSessionRecoveryRequest,
    IncompleteSessionRecoveryResult,
    IncompleteSessionsRecoveryRequest,
)
from cayu.sessions.requests import InterruptSessionRequest
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools import MAX_TOOL_TERMINAL_PAYLOAD_BYTES
from cayu.workspaces import LocalWorkspace

ALL_BACKENDS = pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])


class _Gate:
    def __init__(self) -> None:
        self.reached = asyncio.Event()
        self.opened = asyncio.Event()

    async def __call__(self) -> None:
        self.reached.set()
        await self.opened.wait()


async def _drain_stream(stream) -> list[Event]:
    items: list[Event] = []
    async with contextlib.aclosing(stream) as owned:
        async for event in owned:
            items.append(event)
    return items


class _FinishTool(Tool):
    def __init__(self, target: Path) -> None:
        self.spec = ToolSpec(
            name="finish",
            description="Write output and finish the turn.",
            input_schema={
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
                "additionalProperties": False,
            },
            effect=ToolEffect.IDEMPOTENT,
            max_terminal_payload_bytes=MAX_TOOL_TERMINAL_PAYLOAD_BYTES,
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name="tests:finish-tool",
                behavior_version="1",
                implementation_version="1",
            ),
        )
        super().__init__()
        self._target = target

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        del ctx
        text = str(args["text"])
        (self._target / "output.txt").write_text(text)
        return ToolResult(content=text, structured={"saved": text})


def _open_store(backend: str, location: str, shared_memory: InMemorySessionStore | None):
    if backend == "memory":
        assert shared_memory is not None
        return shared_memory
    if backend == "sqlite":
        return SQLiteSessionStore(location)
    from cayu.storage import PostgresSessionStore
    from cayu.storage.migrations import SchemaMode

    return PostgresSessionStore(location, schema_mode=SchemaMode.MIGRATE)


def _build_app(
    *,
    store,
    source: Path,
    target: Path,
    scripted_responses: list[list[ModelStreamEvent]],
) -> CayuApp:
    app = CayuApp(
        session_store=store,
        enable_logging=False,
        session_execution=SessionExecutionConfig(
            heartbeat_interval_seconds=0.1,
            lease_seconds=0.5,
        ),
    )
    app.register_provider(ScriptedModelProvider(scripted_responses), default=True)
    app.register_agent(
        AgentSpec(name="worker", model="fake-model"),
        tools=[_FinishTool(target)],
    )
    identity = ExecutionProfileBehaviorIdentity(
        name="sync-finish",
        behavior_version="1",
        implementation_version="1",
    )
    app.register_environment(
        Environment(
            EnvironmentSpec(name="sync", execution_profile_identity=identity),
            workspace=LocalWorkspace(source, workspace_id="source"),
            binding=SyncBinding(
                target_workspace=LocalWorkspace(target, workspace_id="target"),
            ),
        ),
        default=True,
    )
    return app


async def _wait_for_recovery(app: CayuApp, session_id: str) -> IncompleteSessionRecoveryResult:
    async with asyncio.timeout(15):
        while True:
            result = await app.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(
                    session_id=session_id,
                    inactive_for_seconds=0,
                )
            )
            if IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER not in result.actions:
                return result
            await asyncio.sleep(0.05)


async def _wait_for_batch_recovery(
    app: CayuApp,
    session_id: str,
    *,
    statuses: set[SessionStatus] | None = None,
) -> IncompleteSessionRecoveryResult:
    target_statuses = statuses or {SessionStatus.RUNNING}
    async with asyncio.timeout(15):
        while True:
            page = await app.recover_incomplete_sessions(
                IncompleteSessionsRecoveryRequest(
                    statuses=target_statuses,
                    inactive_for_seconds=0,
                )
            )
            matched = [item for item in page.results if item.session_id == session_id]
            if (
                matched
                and IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER
                not in matched[0].actions
            ):
                return matched[0]
            await asyncio.sleep(0.05)


async def _start_and_stall_after_tool_completed(
    *,
    app: CayuApp,
    store,
    session_id: str,
    monkeypatch: pytest.MonkeyPatch,
    max_steps: int | None = None,
) -> asyncio.Task[None]:
    gate = _Gate()

    async def run_first() -> None:
        request = RunRequest(
            agent_name="worker",
            session_id=session_id,
            messages=[Message.text("user", "finish it")],
            max_steps=max_steps,
            tool_completion=ToolCompletionPolicy(tool_names=("finish",)),
        )
        async with contextlib.aclosing(app.run(request)) as stream:
            async for event in stream:
                if event.type is EventType.TOOL_CALL_COMPLETED:
                    await gate()

    run_task = asyncio.create_task(run_first())
    await asyncio.wait_for(gate.reached.wait(), 30)

    # Stop execution heartbeats for the first worker's epoch so its lease expires like a killed
    # process, while allowing later recovery epochs on a shared in-memory store to renew normally.
    real_renew = store._renew_session_execution

    async def unreachable_first_epoch(expected, *args, **kwargs):
        if expected.run_epoch == 1:
            raise RuntimeError("store unreachable")
        return await real_renew(expected, *args, **kwargs)

    monkeypatch.setattr(store, "_renew_session_execution", unreachable_first_epoch)
    return run_task


@ALL_BACKENDS
@pytest.mark.parametrize("mode", ["single", "batch"])
def test_tool_completion_recovery_copy_back_failure_across_stores(
    request, tmp_path, monkeypatch, backend, mode
):
    location = (
        request.getfixturevalue("postgres_dsn")
        if backend == "postgres"
        else str(tmp_path / "sessions.sqlite")
    )

    async def scenario() -> None:
        source = tmp_path / "source"
        target = tmp_path / "target"
        source.mkdir()
        target.mkdir()
        (source / "kept.txt").write_text("kept")

        shared_memory = InMemorySessionStore() if backend == "memory" else None
        session_id = f"tool-complete-{uuid.uuid4().hex}"
        first_store = _open_store(backend, location, shared_memory)
        second_store = _open_store(backend, location, shared_memory)
        third_store = _open_store(backend, location, shared_memory)

        tool_call_response = [
            ModelStreamEvent.tool_call(id="call-1", name="finish", arguments={"text": "from-tool"}),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]
        first_app = _build_app(
            store=first_store,
            source=source,
            target=target,
            scripted_responses=[tool_call_response],
        )
        run_task = await _start_and_stall_after_tool_completed(
            app=first_app,
            store=first_store,
            session_id=session_id,
            monkeypatch=monkeypatch,
        )

        # Simulate a second worker process with its own in-process sync ownership table.
        monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
        second_app = _build_app(
            store=second_store,
            source=source,
            target=target,
            scripted_responses=[],
        )

        real_write_bytes = LocalWorkspace.write_bytes

        async def unwritable(self, path, content):
            if self.id == "source":
                raise PermissionError("source is not writable")
            return await real_write_bytes(self, path, content)

        third_app: CayuApp | None = None
        try:
            with monkeypatch.context() as fault:
                fault.setattr(LocalWorkspace, "write_bytes", unwritable)
                if mode == "single":
                    result = await _wait_for_recovery(second_app, session_id)
                else:
                    result = await _wait_for_batch_recovery(second_app, session_id)

                assert result.status is SessionStatus.FAILED
                assert IncompleteSessionRecoveryAction.FAILED in result.actions
                assert "PermissionError" in result.message
                assert "source is not writable" in result.message
                assert "discard_session_sandbox" in result.message

                checkpoint = await second_store.load_checkpoint(session_id)
                assert checkpoint is not None
                assert PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY in checkpoint
                assert {p.name for p in source.iterdir()} == {"kept.txt"}

                # Close the second process while source is still unwritable so its copy-back
                # remains owed for a later recovery process.
                await second_app.aclose(timeout_s=5)

            # Once the source is writable again, a later recovery saves the files cleanly.
            # Re-seed output.txt in target because second_app's SyncBinding.bind mirrored source
            # over target before copy-back failed.
            (target / "output.txt").write_text("from-tool")
            monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
            third_app = _build_app(
                store=third_store,
                source=source,
                target=target,
                scripted_responses=[],
            )
            repaired = await _wait_for_recovery(third_app, session_id)
            assert repaired.actions == (
                IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION,
            )
            assert repaired.status is SessionStatus.FAILED
            assert (source / "output.txt").read_text() == "from-tool"
            assert (source / "kept.txt").read_text() == "kept"
            final_checkpoint = await third_store.load_checkpoint(session_id)
            assert final_checkpoint is not None
            assert PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY not in final_checkpoint
        finally:
            run_task.cancel()
            await asyncio.gather(run_task, return_exceptions=True)
            if third_app is not None:
                await third_app.aclose(timeout_s=5)
            await second_app.aclose(timeout_s=5)
            await first_app.aclose(timeout_s=5)
            if backend != "memory":
                await third_store.close()
                await second_store.close()
                await first_store.close()

    asyncio.run(scenario())


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores directory read-only permissions")
def test_tool_completion_recovery_unwritable_source_directory_chmod(tmp_path, monkeypatch):
    async def scenario() -> None:
        source = tmp_path / "source"
        target = tmp_path / "target"
        source.mkdir()
        target.mkdir()
        (source / "kept.txt").write_text("kept")

        db_path = str(tmp_path / "sessions.sqlite")
        session_id = f"chmod-complete-{uuid.uuid4().hex}"
        first_store = SQLiteSessionStore(db_path)
        second_store = SQLiteSessionStore(db_path)
        third_store = SQLiteSessionStore(db_path)

        tool_call_response = [
            ModelStreamEvent.tool_call(
                id="call-1", name="finish", arguments={"text": "saved-after-chmod"}
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]
        first_app = _build_app(
            store=first_store,
            source=source,
            target=target,
            scripted_responses=[tool_call_response],
        )
        run_task = await _start_and_stall_after_tool_completed(
            app=first_app,
            store=first_store,
            session_id=session_id,
            monkeypatch=monkeypatch,
        )

        monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
        second_app = _build_app(
            store=second_store,
            source=source,
            target=target,
            scripted_responses=[],
        )
        third_app: CayuApp | None = None
        original_mode = stat.S_IMODE(source.stat().st_mode)
        try:
            source.chmod(0o555)
            result = await _wait_for_recovery(second_app, session_id)
            assert result.status is SessionStatus.FAILED
            assert IncompleteSessionRecoveryAction.FAILED in result.actions
            assert (
                "PermissionError" in result.message
                or "SyncBindingSourceConflictError" in result.message
            )
            assert "discard_session_sandbox" in result.message
            await second_app.aclose(timeout_s=5)

            source.chmod(original_mode)
            # Re-seed output.txt in target because second_app's SyncBinding.bind mirrored source
            # over target before copy-back failed.
            (target / "output.txt").write_text("saved-after-chmod")
            monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
            third_app = _build_app(
                store=third_store,
                source=source,
                target=target,
                scripted_responses=[],
            )
            repaired = await _wait_for_recovery(third_app, session_id)
            assert repaired.actions == (
                IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION,
            )
            assert (source / "output.txt").read_text() == "saved-after-chmod"
        finally:
            source.chmod(original_mode)
            run_task.cancel()
            await asyncio.gather(run_task, return_exceptions=True)
            if third_app is not None:
                await third_app.aclose(timeout_s=5)
            await second_app.aclose(timeout_s=5)
            await first_app.aclose(timeout_s=5)
            await third_store.close()
            await second_store.close()
            await first_store.close()

    asyncio.run(scenario())


def test_stop_over_completion_during_recovery_copy_back(tmp_path, monkeypatch):
    async def scenario() -> None:
        source = tmp_path / "source"
        target = tmp_path / "target"
        source.mkdir()
        target.mkdir()
        (source / "kept.txt").write_text("kept")

        db_path = str(tmp_path / "sessions.sqlite")
        session_id = f"stop-over-complete-{uuid.uuid4().hex}"
        first_store = SQLiteSessionStore(db_path)
        second_store = SQLiteSessionStore(db_path)
        third_store = SQLiteSessionStore(db_path)

        tool_call_response = [
            ModelStreamEvent.tool_call(
                id="call-1", name="finish", arguments={"text": "survived-stop"}
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]
        first_app = _build_app(
            store=first_store,
            source=source,
            target=target,
            scripted_responses=[tool_call_response],
        )
        run_task = await _start_and_stall_after_tool_completed(
            app=first_app,
            store=first_store,
            session_id=session_id,
            monkeypatch=monkeypatch,
        )

        monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
        second_app = _build_app(
            store=second_store,
            source=source,
            target=target,
            scripted_responses=[],
        )

        copy_gate = _Gate()
        real_write_bytes = LocalWorkspace.write_bytes

        async def paused_then_fails(self, path, content):
            if self.id == "source":
                await copy_gate()
                raise PermissionError("source is not writable")
            return await real_write_bytes(self, path, content)

        operator_store = SQLiteSessionStore(db_path)
        operator_app = _build_app(
            store=operator_store,
            source=source,
            target=target,
            scripted_responses=[],
        )

        third_app: CayuApp | None = None
        try:
            with monkeypatch.context() as fault:
                fault.setattr(LocalWorkspace, "write_bytes", paused_then_fails)
                recovery_task = asyncio.create_task(_wait_for_recovery(second_app, session_id))
                await asyncio.wait_for(copy_gate.reached.wait(), 30)

                # An operator stop arrives from another process while recovery's copy-back is in
                # flight, transitioning the session to INTERRUPTING before copy-back finishes.
                stop_task = asyncio.create_task(
                    _drain_stream(
                        operator_app.interrupt_session(
                            InterruptSessionRequest(session_id=session_id, reason="operator_stop")
                        )
                    )
                )
                async with asyncio.timeout(10):
                    while True:
                        loaded = await operator_store.load(session_id)
                        if loaded is not None and loaded.status is SessionStatus.INTERRUPTING:
                            break
                        await asyncio.sleep(0.02)
                copy_gate.opened.set()
                result = await recovery_task
                await asyncio.wait_for(stop_task, 15)

                assert result.status is SessionStatus.INTERRUPTED
                assert IncompleteSessionRecoveryAction.INTERRUPTED_ABANDONED in result.actions
                checkpoint = await second_store.load_checkpoint(session_id)
                assert checkpoint is not None
                assert PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY in checkpoint
                await second_app.aclose(timeout_s=5)

            # Re-seed output.txt in target because second_app's SyncBinding.bind mirrored source
            # over target before copy-back was interrupted.
            (target / "output.txt").write_text("survived-stop")
            monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
            third_app = _build_app(
                store=third_store,
                source=source,
                target=target,
                scripted_responses=[],
            )
            repaired = await _wait_for_recovery(third_app, session_id)
            assert repaired.actions == (
                IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION,
            )
            assert (source / "output.txt").read_text() == "survived-stop"
        finally:
            copy_gate.opened.set()
            run_task.cancel()
            await asyncio.gather(run_task, return_exceptions=True)
            if third_app is not None:
                await third_app.aclose(timeout_s=5)
            await operator_app.aclose(timeout_s=5)
            await second_app.aclose(timeout_s=5)
            await first_app.aclose(timeout_s=5)
            await operator_store.close()
            await third_store.close()
            await second_store.close()
            await first_store.close()

    asyncio.run(scenario())


def test_crash_between_failed_completion_write_and_fence_release(tmp_path, monkeypatch):
    async def scenario() -> None:
        source = tmp_path / "source"
        target = tmp_path / "target"
        source.mkdir()
        target.mkdir()
        (source / "kept.txt").write_text("kept")

        db_path = str(tmp_path / "sessions.sqlite")
        session_id = f"crash-mid-recovery-{uuid.uuid4().hex}"
        first_store = SQLiteSessionStore(db_path)
        second_store = SQLiteSessionStore(db_path)
        third_store = SQLiteSessionStore(db_path)

        tool_call_response = [
            ModelStreamEvent.tool_call(
                id="call-1", name="finish", arguments={"text": "after-crash"}
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]
        first_app = _build_app(
            store=first_store,
            source=source,
            target=target,
            scripted_responses=[tool_call_response],
        )
        run_task = await _start_and_stall_after_tool_completed(
            app=first_app,
            store=first_store,
            session_id=session_id,
            monkeypatch=monkeypatch,
        )

        monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
        second_app = _build_app(
            store=second_store,
            source=source,
            target=target,
            scripted_responses=[],
        )

        real_write_bytes = LocalWorkspace.write_bytes

        async def unwritable(self, path, content):
            if self.id == "source":
                raise PermissionError("source is not writable")
            return await real_write_bytes(self, path, content)

        class _SimulatedCrash(RuntimeError):
            pass

        real_reconcile = second_app._session_recovery._reconcile_recovered_interaction

        async def crash_after_failed_write(result, *args, **kwargs):
            if result.status is SessionStatus.FAILED:
                raise _SimulatedCrash("process killed after session.failed write")
            return await real_reconcile(result, *args, **kwargs)

        third_app: CayuApp | None = None
        try:
            with monkeypatch.context() as fault:
                fault.setattr(LocalWorkspace, "write_bytes", unwritable)
                fault.setattr(
                    second_app._session_recovery,
                    "_reconcile_recovered_interaction",
                    crash_after_failed_write,
                )
                with pytest.raises(_SimulatedCrash):
                    await _wait_for_recovery(second_app, session_id)

                loaded = await second_store.load(session_id)
                assert loaded is not None
                assert loaded.status is SessionStatus.FAILED
                checkpoint = await second_store.load_checkpoint(session_id)
                assert checkpoint is not None
                assert PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY in checkpoint
                await second_app.aclose(timeout_s=5)

            # A third process still recovers cleanly once the source is writable.
            # Re-seed output.txt in target because second_app's SyncBinding.bind mirrored source
            # over target before copy-back failed.
            (target / "output.txt").write_text("after-crash")
            monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
            third_app = _build_app(
                store=third_store,
                source=source,
                target=target,
                scripted_responses=[],
            )
            repaired = await _wait_for_recovery(third_app, session_id)
            assert repaired.actions == (
                IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION,
            )
            assert (source / "output.txt").read_text() == "after-crash"
        finally:
            run_task.cancel()
            await asyncio.gather(run_task, return_exceptions=True)
            if third_app is not None:
                await third_app.aclose(timeout_s=5)
            await second_app.aclose(timeout_s=5)
            await first_app.aclose(timeout_s=5)
            await third_store.close()
            await second_store.close()
            await first_store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_genuine_interaction_evidence_conflict_still_raises(tmp_path, backend):
    async def scenario() -> None:
        source = tmp_path / "source"
        target = tmp_path / "target"
        source.mkdir()
        target.mkdir()
        (source / "kept.txt").write_text("kept")

        store = (
            InMemorySessionStore()
            if backend == "memory"
            else SQLiteSessionStore(str(tmp_path / "sessions.sqlite"))
        )
        session_id = f"genuine-conflict-{uuid.uuid4().hex}"
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(
            ScriptedModelProvider(
                [[ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed()]]
            ),
            default=True,
        )
        app.register_agent(AgentSpec(name="worker", model="fake-model"))

        try:
            events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="worker",
                        session_id=session_id,
                        messages=[Message.text("user", "hello")],
                    )
                )
            ]
            completed_interaction = next(
                event for event in events if event.type is EventType.INTERACTION_COMPLETED
            )
            assert completed_interaction.interaction_id is not None

            # Force a genuine conflict: ordinary INTERACTION_COMPLETED (to_status=COMPLETED,
            # no pending_completion_finalization) alongside a FAILED session.
            await store.transition_status(
                session_id,
                from_statuses={SessionStatus.COMPLETED},
                to_status=SessionStatus.FAILED,
            )
            await store.append_event(
                session_id,
                Event(
                    type=EventType.SESSION_FAILED,
                    session_id=session_id,
                    agent_name="worker",
                    payload={"error": "corrupted", "error_type": "RuntimeError"},
                ),
            )

            _activate_session_interaction(session_id, completed_interaction.interaction_id)
            try:
                with pytest.raises(
                    RuntimeError,
                    match="Recovered interaction terminal evidence conflicts with session status.",
                ):
                    await app._session_recovery._reconcile_recovered_interaction(
                        IncompleteSessionRecoveryResult(
                            session_id=session_id,
                            previous_status=SessionStatus.RUNNING,
                            status=SessionStatus.FAILED,
                            actions=(IncompleteSessionRecoveryAction.FAILED,),
                            events=(),
                            message="Recovery failed.",
                        ),
                        recovered_active_through=None,
                        invocation_context=None,
                    )
            finally:
                _deactivate_session_interaction(session_id)
        finally:
            await app.aclose(timeout_s=5)
            if isinstance(store, SQLiteSessionStore):
                await store.close()

    asyncio.run(scenario())


def test_pending_finalization_without_workspace_finalize_phase_still_raises(tmp_path, monkeypatch):
    async def scenario() -> None:
        source = tmp_path / "source"
        target = tmp_path / "target"
        source.mkdir()
        target.mkdir()
        (source / "kept.txt").write_text("kept")

        store = InMemorySessionStore()
        session_id = f"wrong-phase-{uuid.uuid4().hex}"
        tool_call_response = [
            ModelStreamEvent.tool_call(id="call-1", name="finish", arguments={"text": "from-tool"}),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]
        first_app = _build_app(
            store=store,
            source=source,
            target=target,
            scripted_responses=[tool_call_response],
        )
        run_task = await _start_and_stall_after_tool_completed(
            app=first_app,
            store=store,
            session_id=session_id,
            monkeypatch=monkeypatch,
        )

        monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
        second_app = _build_app(
            store=store,
            source=source,
            target=target,
            scripted_responses=[],
        )
        real_write_bytes = LocalWorkspace.write_bytes

        async def unwritable(self, path, content):
            if self.id == "source":
                raise PermissionError("source is not writable")
            return await real_write_bytes(self, path, content)

        try:
            with monkeypatch.context() as fault:
                fault.setattr(LocalWorkspace, "write_bytes", unwritable)
                result = await _wait_for_recovery(second_app, session_id)
            assert result.status is SessionStatus.FAILED

            completed_interaction = next(
                event
                for event in await store.load_events(session_id)
                if event.type is EventType.INTERACTION_COMPLETED
            )
            assert completed_interaction.interaction_id is not None

            # Corrupt the stored SESSION_FAILED event so it lacks failure_phase="workspace_finalize".
            for record in store._session_event_records[session_id]:
                if record.event.type is EventType.SESSION_FAILED:
                    record.event.payload["failure_phase"] = "model_execution"

            _activate_session_interaction(session_id, completed_interaction.interaction_id)
            try:
                with pytest.raises(
                    RuntimeError,
                    match="Recovered interaction terminal evidence conflicts with session status.",
                ):
                    await second_app._session_recovery._reconcile_recovered_interaction(
                        result,
                        recovered_active_through=None,
                        invocation_context=None,
                    )
            finally:
                _deactivate_session_interaction(session_id)
        finally:
            run_task.cancel()
            await asyncio.gather(run_task, return_exceptions=True)
            await second_app.aclose(timeout_s=5)
            await first_app.aclose(timeout_s=5)

    asyncio.run(scenario())


@pytest.mark.parametrize("owes_files", [True, False])
def test_continued_run_recovery_result_reports_copy_back_error_and_way_on(tmp_path, owes_files):
    async def scenario() -> None:
        source = tmp_path / "source"
        target = tmp_path / "target"
        source.mkdir()
        target.mkdir()

        store = InMemorySessionStore()
        session_id = f"continued-result-{uuid.uuid4().hex}"
        app = _build_app(
            store=store,
            source=source,
            target=target,
            scripted_responses=[[ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed()]],
        )
        async for _ in app.run(
            RunRequest(
                agent_name="worker",
                session_id=session_id,
                messages=[Message.text("user", "hello")],
            )
        ):
            pass
        session = await store.transition_status(
            session_id,
            from_statuses={SessionStatus.COMPLETED},
            to_status=SessionStatus.FAILED,
        )
        if owes_files:

            def add_marker(_session, current):
                updated = {} if current is None else dict(current)
                updated[PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY] = {
                    "version": 1,
                    "outcome": "completed",
                    "environment_name": "sync",
                    "binding_generation_id": "gen-1",
                    "execution_profile_fingerprint": "fp-1",
                    "binding_state": {},
                }
                return updated

            await store.transform_checkpoint(session_id, add_marker)
        events = [
            Event(
                type=EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED,
                session_id=session_id,
                agent_name="worker",
                payload={
                    "error_type": "PermissionError",
                    "error": "source is not writable",
                },
            ),
            Event(
                type=EventType.SESSION_FAILED,
                session_id=session_id,
                agent_name="worker",
                payload={
                    "error_type": "PermissionError",
                    "error": "source is not writable",
                    "failure_phase": "workspace_finalize",
                },
            ),
        ]
        try:
            result = await app._incomplete_recovery._continued_run_recovery_result(
                session=session,
                previous_status=SessionStatus.RUNNING,
                actions=(),
                events=events,
                completed_action=IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_EVIDENCE,
                completed_message=(
                    "Replayed the retained producer model result without provider redispatch."
                ),
            )
            assert result.status is SessionStatus.FAILED
            assert result.actions == (IncompleteSessionRecoveryAction.FAILED,)
            assert "PermissionError" in result.message
            assert "source is not writable" in result.message
            assert ("discard_session_sandbox" in result.message) is owes_files
        finally:
            await app.aclose(timeout_s=5)

    asyncio.run(scenario())


def test_rejected_on_idle_message_during_recovery_copy_back_failure(tmp_path, monkeypatch):
    async def scenario() -> None:
        source = tmp_path / "source"
        target = tmp_path / "target"
        source.mkdir()
        target.mkdir()
        (source / "kept.txt").write_text("kept")

        db_path = str(tmp_path / "sessions.sqlite")
        session_id = f"on-idle-reject-{uuid.uuid4().hex}"
        first_store = SQLiteSessionStore(db_path)
        second_store = SQLiteSessionStore(db_path)
        third_store = SQLiteSessionStore(db_path)

        tool_call_response = [
            ModelStreamEvent.tool_call(id="call-1", name="finish", arguments={"text": "from-tool"}),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]
        first_app = _build_app(
            store=first_store,
            source=source,
            target=target,
            scripted_responses=[tool_call_response],
        )
        run_task = await _start_and_stall_after_tool_completed(
            app=first_app,
            store=first_store,
            session_id=session_id,
            monkeypatch=monkeypatch,
            max_steps=1,
        )

        monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
        second_app = _build_app(
            store=second_store,
            source=source,
            target=target,
            scripted_responses=[],
        )

        # Queue an ON_IDLE message before recovery completes the turn. Because max_steps=1 is
        # reached, completion settles INTERACTION_COMPLETED with status_changed=False, rejects
        # the queued message, and then runs workspace copy-back.
        await second_app.enqueue_session_message(
            EnqueueSessionMessageRequest(
                session_id=session_id,
                idempotency_key="idle-rejected-at-completion",
                content="follow up after max steps",
                delivery_mode=SessionMessageDeliveryMode.ON_IDLE,
            )
        )

        real_write_bytes = LocalWorkspace.write_bytes

        async def unwritable(self, path, content):
            if self.id == "source":
                raise PermissionError("source is not writable")
            return await real_write_bytes(self, path, content)

        third_app: CayuApp | None = None
        try:
            with monkeypatch.context() as fault:
                fault.setattr(LocalWorkspace, "write_bytes", unwritable)
                result = await _wait_for_recovery(second_app, session_id)

                assert result.status is SessionStatus.INTERRUPTED
                assert IncompleteSessionRecoveryAction.INTERRUPTED_ABANDONED in result.actions
                assert "PermissionError" in result.message
                assert "source is not writable" in result.message
                assert "discard_session_sandbox" in result.message

                # Prove the stored interaction settlement actually had status_changed=False.
                loaded = await second_store.load(session_id)
                assert loaded is not None
                checkpoint = await second_store.load_checkpoint(session_id)
                assert checkpoint is not None
                assert PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY in checkpoint
                active = active_invocation_execution_profile_from_checkpoint(checkpoint)
                assert active is not None
                completed_interaction = next(
                    event
                    for event in await second_store.load_events(session_id)
                    if event.type is EventType.INTERACTION_COMPLETED
                )
                if loaded.run_epoch == active.run_epoch:
                    receipt = await second_store._load_interaction_transition_receipt_by_event_id(
                        session_id,
                        event_id=completed_interaction.id,
                        expected_session_instance_id=loaded.instance_id,
                        expected_active_invocation_profile=active,
                    )
                else:
                    receipt = await second_store.load_historical_interaction_settlement(
                        session_id,
                        expected_session_instance_id=loaded.instance_id,
                        expected_event=completed_interaction,
                        expected_profile=active.profile,
                    )
                assert receipt is not None
                assert receipt.status_changed is False
                assert receipt.transition.to_status is SessionStatus.RUNNING

                await second_app.aclose(timeout_s=5)

            # Once the source is writable again, repair finishes copy-back and releases the fence.
            # Re-seed output.txt in target because second_app's SyncBinding.bind mirrored source
            # over target before copy-back failed.
            (target / "output.txt").write_text("after-rejected-idle")
            monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
            third_app = _build_app(
                store=third_store,
                source=source,
                target=target,
                scripted_responses=[],
            )
            repaired = await _wait_for_recovery(third_app, session_id)
            assert repaired.actions == (
                IncompleteSessionRecoveryAction.REPAIRED_WORKSPACE_FINALIZATION,
            )
            assert (source / "output.txt").read_text() == "after-rejected-idle"
            final_session = await third_store.load(session_id)
            final_checkpoint = await third_store.load_checkpoint(session_id)
            assert final_session is not None
            assert final_checkpoint is not None
            assert PENDING_COMPLETION_FINALIZATION_CHECKPOINT_KEY not in final_checkpoint
            final_active = active_invocation_execution_profile_from_checkpoint(final_checkpoint)
            assert final_active is not None
            assert active_invocation_execution_profile_is_released(
                final_active,
                session_id=final_session.id,
                run_epoch=final_session.run_epoch,
            )
        finally:
            run_task.cancel()
            await asyncio.gather(run_task, return_exceptions=True)
            if third_app is not None:
                await third_app.aclose(timeout_s=5)
            await second_app.aclose(timeout_s=5)
            await first_app.aclose(timeout_s=5)
            await third_store.close()
            await second_store.close()
            await first_store.close()

    asyncio.run(scenario())


def test_ordinary_completed_interaction_without_release_receipt_raises_conflict_not_fenced():
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = f"missing-release-receipt-{uuid.uuid4().hex}"
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(
            ScriptedModelProvider(
                [[ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed()]]
            ),
            default=True,
        )
        app.register_agent(AgentSpec(name="worker", model="fake-model"))

        try:
            events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="worker",
                        session_id=session_id,
                        messages=[Message.text("user", "hello")],
                    )
                )
            ]
            completed_interaction = next(
                event for event in events if event.type is EventType.INTERACTION_COMPLETED
            )
            assert completed_interaction.interaction_id is not None

            await store.transition_status(
                session_id,
                from_statuses={SessionStatus.COMPLETED},
                to_status=SessionStatus.FAILED,
            )
            await store.append_event(
                session_id,
                Event(
                    type=EventType.SESSION_FAILED,
                    session_id=session_id,
                    agent_name="worker",
                    payload={"error": "corrupted", "error_type": "RuntimeError"},
                ),
            )
            # Strip the release command receipt while keeping active.run_epoch < session.run_epoch.
            checkpoint = store._checkpoints[session_id]
            assert checkpoint is not None
            checkpoint.pop("invocation_lifecycle_receipts", None)
            store._sessions[session_id] = store._sessions[session_id].model_copy(
                update={"run_epoch": store._sessions[session_id].run_epoch + 1}
            )

            _activate_session_interaction(session_id, completed_interaction.interaction_id)
            try:
                with pytest.raises(
                    RuntimeError,
                    match="Recovered interaction terminal evidence conflicts with session status.",
                ):
                    await app._session_recovery._reconcile_recovered_interaction(
                        IncompleteSessionRecoveryResult(
                            session_id=session_id,
                            previous_status=SessionStatus.RUNNING,
                            status=SessionStatus.FAILED,
                            actions=(IncompleteSessionRecoveryAction.FAILED,),
                            events=(),
                            message="Recovery failed.",
                        ),
                        recovered_active_through=None,
                        invocation_context=None,
                    )
            finally:
                _deactivate_session_interaction(session_id)
        finally:
            await app.aclose(timeout_s=5)

    asyncio.run(scenario())


@pytest.mark.parametrize("epoch_mode", ["active", "historical"])
def test_custom_store_without_receipt_lookup_preserves_conflict_runtime_error(
    monkeypatch, epoch_mode
):
    async def scenario() -> None:
        store = InMemorySessionStore()
        session_id = f"custom-store-{epoch_mode}-{uuid.uuid4().hex}"
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(
            ScriptedModelProvider(
                [[ModelStreamEvent.text_delta("ok"), ModelStreamEvent.completed()]]
            ),
            default=True,
        )
        app.register_agent(AgentSpec(name="worker", model="fake-model"))

        try:
            events = [
                event
                async for event in app.run(
                    RunRequest(
                        agent_name="worker",
                        session_id=session_id,
                        messages=[Message.text("user", "hello")],
                    )
                )
            ]
            completed_interaction = next(
                event for event in events if event.type is EventType.INTERACTION_COMPLETED
            )
            assert completed_interaction.interaction_id is not None

            await store.transition_status(
                session_id,
                from_statuses={SessionStatus.COMPLETED},
                to_status=SessionStatus.FAILED,
            )
            await store.append_event(
                session_id,
                Event(
                    type=EventType.SESSION_FAILED,
                    session_id=session_id,
                    agent_name="worker",
                    payload={"error": "corrupted", "error_type": "RuntimeError"},
                ),
            )
            if epoch_mode == "active":
                checkpoint = await store.load_checkpoint(session_id)
                active = active_invocation_execution_profile_from_checkpoint(checkpoint)
                assert active is not None
                store._sessions[session_id] = store._sessions[session_id].model_copy(
                    update={"run_epoch": active.run_epoch}
                )

            async def unsupported(*_args, **_kwargs):
                raise NotImplementedError("custom store has no receipt lookup")

            monkeypatch.setattr(
                store, "_load_interaction_transition_receipt_by_event_id", unsupported
            )
            monkeypatch.setattr(
                store, "_load_historical_interaction_settlement_record", unsupported
            )

            _activate_session_interaction(session_id, completed_interaction.interaction_id)
            try:
                with pytest.raises(
                    RuntimeError,
                    match="Recovered interaction terminal evidence conflicts with session status.",
                ):
                    await app._session_recovery._reconcile_recovered_interaction(
                        IncompleteSessionRecoveryResult(
                            session_id=session_id,
                            previous_status=SessionStatus.RUNNING,
                            status=SessionStatus.FAILED,
                            actions=(IncompleteSessionRecoveryAction.FAILED,),
                            events=(),
                            message="Recovery failed.",
                        ),
                        recovered_active_through=None,
                        invocation_context=None,
                    )
            finally:
                _deactivate_session_interaction(session_id)
        finally:
            await app.aclose(timeout_s=5)

    asyncio.run(scenario())

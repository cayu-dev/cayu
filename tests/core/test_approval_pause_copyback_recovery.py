"""A pending approval must survive recovery of its interrupted workspace."""

import asyncio
from pathlib import Path

from tests.runtime.runtime_environment_support import WorkspaceIdTool
from tests.runtime.runtime_tool_support import RequireApprovalPolicy

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, SessionStatus
from cayu.environments import Environment, EnvironmentSpec, SyncBinding
from cayu.evals import ScriptedModelProvider
from cayu.providers import ModelStreamEvent
from cayu.sessions import IncompleteSessionRecoveryRequest
from cayu.storage import SQLiteSessionStore
from cayu.workspaces import LocalWorkspace


def test_recover_failed_interruption_copyback_without_answering_approval(tmp_path: Path):
    source, target = tmp_path / "source", tmp_path / "target"
    source.mkdir()
    target.mkdir()

    class OfflineBinding(SyncBinding):
        async def finalize(self, bound, *, outcome=None, metadata=None):
            raise OSError("source temporarily unavailable")

    def application(store, binding, provider):
        app = CayuApp(session_store=store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="agent", model="test"),
            tools=[WorkspaceIdTool()],
            tool_policy=RequireApprovalPolicy(),
        )
        app.register_environment(
            Environment(
                EnvironmentSpec(name="coding"),
                workspace=LocalWorkspace(source, workspace_id="source"),
                binding=binding(target_workspace=LocalWorkspace(target, workspace_id="target")),
            ),
            default=True,
        )
        return app

    async def scenario():
        store = SQLiteSessionStore(tmp_path / "sessions.sqlite")
        provider = ScriptedModelProvider(
            [
                [
                    ModelStreamEvent.tool_call(id="call", name="workspace_id", arguments={}),
                    ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
                ]
            ]
        )
        original = application(store, OfflineBinding, provider)
        try:
            async for event in original.run(
                RunRequest(
                    agent_name="agent", session_id="s", messages=[Message.text("user", "go")]
                )
            ):
                if event.type is EventType.MODEL_STARTED:
                    (target / "work.txt").write_text("retained")
            assert (await store.load("s")).status is SessionStatus.INTERRUPTED
        finally:
            await original.aclose(timeout_s=0.1)
            await store.close()

        store = SQLiteSessionStore(tmp_path / "sessions.sqlite")
        provider = ScriptedModelProvider([])
        fresh = application(store, SyncBinding, provider)
        try:
            checkpoint = await store.load_checkpoint("s")
            assert checkpoint["pending_completion_finalization"]["outcome"] == "interrupted"
            approval = checkpoint["pending_tool_approval"]["approval_id"]
            assert not (source / "work.txt").exists()
            result = await fresh.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id="s")
            )
            assert result.status is SessionStatus.INTERRUPTED
            assert (source / "work.txt").read_text() == "retained"
            after = await store.load_checkpoint("s")
            assert "pending_completion_finalization" not in after
            assert after["pending_tool_approval"]["approval_id"] == approval
            assert not provider.requests
            assert not any(
                e.type == EventType.TOOL_CALL_COMPLETED for e in await store.load_events("s")
            )
        finally:
            await fresh.aclose()
            await store.close()

    asyncio.run(scenario())

"""Terminal copy-back diagnostics must not republish invocation-local secrets."""

import asyncio
import json

from tests.core.test_workspace_mutation_receipts import (
    _portable_environment_spec,
    _SingleToolProvider,
)

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.environments import Environment, SyncBinding
from cayu.runners import LocalRunner
from cayu.tools import Tool, ToolContext, ToolResult, ToolSpec
from cayu.vaults import SecretRef, StaticVault
from cayu.workspaces import LocalWorkspace


class _WritePrivateLog(Tool):
    spec = ToolSpec(
        name="write_private_log",
        workspace_mutation=True,
        parallel_safe=False,
        max_terminal_payload_bytes=1024,
    )

    async def run(self, ctx: ToolContext, args: dict) -> ToolResult:
        assert ctx.vault is not None
        assert ctx.workspace is not None
        secret = await ctx.vault.resolve(SecretRef(name="log_id"))
        filename = secret.value.get_secret_value() + ".log"
        await ctx.workspace.write_bytes(filename, b"x" * 64)
        return ToolResult(content="log written")


def test_copy_back_size_error_does_not_publish_vault_secret(tmp_path):
    source_root = tmp_path / "source"
    target_root = tmp_path / "target"
    source_root.mkdir()
    target_root.mkdir()
    secret = "PRIVATE_COPY_BACK_LOG_IDENTIFIER_CANARY"

    async def scenario():
        app = CayuApp(enable_logging=False)
        app.register_provider(
            _SingleToolProvider(tool_name="write_private_log", arguments={}), default=True
        )
        app.register_environment(
            Environment(
                _portable_environment_spec("local"),
                workspace=LocalWorkspace(source_root, workspace_id="source"),
                runner=LocalRunner(target_root),
                binding=SyncBinding(
                    target_workspace=LocalWorkspace(target_root, workspace_id="target"),
                    max_file_bytes=16,
                    max_total_bytes=1024,
                ),
                vault=StaticVault({"log_id": secret}),
            ),
            default=True,
        )
        app.register_agent(
            AgentSpec(name="assistant", model="scripted-model"), tools=[_WritePrivateLog()]
        )
        public_events = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id="private-log-copy-back",
                    messages=[Message.text("user", "write a log")],
                )
            )
        ]
        durable_events = await app.session_store.load_events("private-log-copy-back")
        failures = [
            event
            for event in durable_events
            if event.type is EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED
        ]
        assert failures, [event.type for event in durable_events]
        assert failures[0].payload["error_type"] == "RuntimeError"
        tool_events = [
            event for event in durable_events if event.type is EventType.TOOL_CALL_COMPLETED
        ]
        assert tool_events
        assert secret not in repr(tool_events)
        serialized = json.dumps(
            [event.model_dump(mode="json") for event in public_events + durable_events]
        )
        assert secret not in serialized, (
            "Terminal copy-back failure republished a secret after the tool's redactor sealed",
            failures[0].payload,
        )

    asyncio.run(scenario())

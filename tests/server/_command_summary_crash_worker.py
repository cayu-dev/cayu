"""A run whose ``exec_command`` call the test kills mid-command.

``python -m tests.server._command_summary_crash_worker ROOT SCOPE SHELL`` runs one
call of ``SHELL`` on a ``LocalRunner``.
SCOPE ``dynamic`` gives the environment a vault, so its rounds' secrets aren't all
known up front.
"""

from __future__ import annotations

import asyncio
import base64
import sys
from pathlib import Path

from pydantic import SecretStr

from cayu import AgentSpec, CayuApp
from cayu.environments import Environment, EnvironmentSpec
from cayu.evals.testing import ScriptedModelProvider
from cayu.messages import Message, ToolResultPart
from cayu.providers import ModelStreamEvent
from cayu.runners import LocalRunner
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.public_authority import PublicAuthorityAliasCodec, PublicAuthorityAliasKeyring
from cayu.sessions import SessionExecutionConfig
from cayu.sessions.requests import RunRequest
from cayu.storage import SQLiteSessionStore
from cayu.tools import ExecCommandTool
from cayu.vaults.static import StaticVault
from cayu.workspaces import LocalWorkspace

SESSION = "crash-mid-command"


class _Provider(ScriptedModelProvider):
    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:command-summary:model", behavior_version="1", implementation_version="1"
        )


# A vault's workspace identity is stored as a keyed alias.
_KEYRING = PublicAuthorityAliasKeyring(
    active_key_id="test",
    keys={"test": SecretStr(base64.urlsafe_b64encode(b"k" * 32).decode().rstrip("="))},
)


def open_store(root: Path) -> SQLiteSessionStore:
    return SQLiteSessionStore(
        root / "sessions.sqlite3", public_authority_alias_codec=PublicAuthorityAliasCodec(_KEYRING)
    )


def build(root: Path, scope: str, shell: str = "true") -> CayuApp:
    def respond(request):
        if any(
            isinstance(part, ToolResultPart)
            for message in request.messages
            for part in message.content
        ):
            return [ModelStreamEvent.text_delta("Done."), ModelStreamEvent.completed()]
        return [
            ModelStreamEvent.tool_call(
                id="call-crash", name="exec_command", arguments={"kind": "shell", "shell": shell}
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    app = CayuApp(
        session_store=open_store(root),
        session_execution=SessionExecutionConfig(heartbeat_interval_seconds=0.2, lease_seconds=3),
        enable_logging=False,
        public_authority_alias_keyring=_KEYRING,
    )
    app.register_provider(_Provider(response_factory=respond), default=True)
    workspace = root / "workspace"
    workspace.mkdir(exist_ok=True)
    app.register_environment(
        Environment(
            EnvironmentSpec(
                name="local",
                execution_profile_identity=ExecutionProfileBehaviorIdentity(
                    name="tests:command-summary:environment",
                    behavior_version="1",
                    implementation_version="1",
                ),
            ),
            workspace=LocalWorkspace(workspace, workspace_id="workspace"),
            runner=LocalRunner(workspace),
            vault=StaticVault({"deploy": "unused-vault-value"}) if scope == "dynamic" else None,
        ),
        default=True,
    )
    app.register_agent(AgentSpec(name="shell", model="scripted"), tools=[ExecCommandTool()])
    return app


async def _run(root: Path, scope: str, shell: str) -> None:
    app = build(root, scope, shell)
    async for _event in app.run(
        RunRequest(agent_name="shell", session_id=SESSION, messages=[Message.text("user", "go")])
    ):
        pass


if __name__ == "__main__":
    asyncio.run(_run(Path(sys.argv[1]), sys.argv[2], sys.argv[3]))

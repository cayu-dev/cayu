from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import TYPE_CHECKING

from cayu import AgentSpec, CayuApp, Tool, ToolEffect, ToolResult, ToolSpec
from cayu.context import (
    CheckpointCompactionContextPolicy,
    ContextCompactor,
    ContextPolicy,
    DefaultContextPolicy,
    MessageWindowContextPolicy,
    ModelCompactor,
    TranscriptDigestCompactor,
)
from cayu.environments import (
    Environment,
    EnvironmentFactory,
    EnvironmentFactoryRequest,
    EnvironmentFactoryResult,
    EnvironmentSpec,
)
from cayu.evals import ScriptedModelProvider
from cayu.observability import RuntimeHook
from cayu.runners import LocalRunner, Runner
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.runtime.loop_policies import LoopPolicy, RequireFinalTool
from cayu.sessions.memory import InMemorySessionStore
from cayu.storage import SQLiteSessionStore
from cayu.tools import (
    AlwaysRequireApprovalToolPolicy,
    ExecCommandTool,
    ProcessCommandPolicy,
    ReadFileTool,
    StaticToolExposurePolicy,
    ToolExposurePolicy,
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyResult,
)
from cayu.tools.command_policy import CommandPolicy

if TYPE_CHECKING:
    import pytest

_LOGGER = "cayu._application_registration_entrances"


def _id(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=name,
        behavior_version="1",
        implementation_version="1",
    )


class _UndeclaredTool(Tool):
    spec = ToolSpec(
        name="file_bug",
        description="File a bug",
        effect=ToolEffect.IDEMPOTENT,
        input_schema={"type": "object"},
        max_terminal_payload_bytes=1024,
    )

    async def run(self, ctx, args):
        return ToolResult(content="ok")


class _DeclaredTool(Tool):
    spec = ToolSpec(
        name="file_bug_declared",
        description="File a bug",
        effect=ToolEffect.IDEMPOTENT,
        input_schema={"type": "object"},
        max_terminal_payload_bytes=1024,
        execution_profile_identity=_id("file_bug_declared"),
    )

    async def run(self, ctx, args):
        return ToolResult(content="ok")


class _UndeclaredPolicy(ToolPolicy):
    async def authorize(self, request):
        return ToolPolicyResult(decision=ToolPolicyDecision.REQUIRE_APPROVAL, reason="review")


class _DeclaredPolicy(_UndeclaredPolicy):
    execution_profile_identity = _id("declared_policy")


class _UndeclaredProvider(ScriptedModelProvider):
    pass


class _DeclaredProvider(ScriptedModelProvider):
    execution_profile_identity = _id("declared_provider")


class _UndeclaredExposurePolicy(ToolExposurePolicy):
    async def select(self, request):
        return ()


class _UndeclaredCommandPolicy(CommandPolicy):
    def evaluate(self, request):
        raise AssertionError("must not run")


class _UndeclaredLoopPolicy(LoopPolicy):
    async def before_model(self, ctx):
        return None


class _AppUndeclaredLoopPolicy(LoopPolicy):
    async def before_model(self, ctx):
        return None


class _UndeclaredHook(RuntimeHook):
    name = "agent_hook"


class _AppUndeclaredHook(RuntimeHook):
    name = "global_hook"


class _UndeclaredContextPolicy(ContextPolicy):
    def build(self, request):
        return request.messages


class _UndeclaredCompactor(ContextCompactor):
    async def compact(self, request):
        raise AssertionError("must not compact")


class _UndeclaredRunner(Runner):
    async def exec(self, command):
        raise AssertionError("must not run")


class _UndeclaredFactory(EnvironmentFactory):
    async def create(self, request: EnvironmentFactoryRequest) -> EnvironmentFactoryResult:
        raise AssertionError("must not create")


class _DeclaredFactory(_UndeclaredFactory):
    execution_profile_identity = _id("declared_factory")


def _undeclared_keep(message):
    return True


def _warning_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == _LOGGER and record.levelno == logging.WARNING
    ]


def test_durable_store_warns_once_per_undeclared_tool_policy_and_provider(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = SQLiteSessionStore(tmp_path / "sessions.db")
    app = CayuApp(session_store=store, enable_logging=False)

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        app.register_provider(_UndeclaredProvider([], name="custom"), default=True)
        app.register_agent(
            AgentSpec(name="first", model="fixture"),
            tools=[_UndeclaredTool()],
            tool_policy=_UndeclaredPolicy(),
        )

    messages = _warning_messages(caplog)
    assert len(messages) == 3
    by_prefix = {msg.split()[0]: msg for msg in messages}
    assert set(by_prefix) == {
        "provider:custom",
        "tool:first/file_bug",
        "tool_policy:first/_UndeclaredPolicy",
    }
    for msg in messages:
        assert "another process cannot resume, approve, or recover sessions" in msg
        assert "execution_profile_identity" in msg

    # Registering the same tool, policy, and provider class again on the same
    # application logs no additional warnings.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        app.register_provider(_UndeclaredProvider([], name="custom_second"))
        app.register_agent(
            AgentSpec(name="second", model="fixture"),
            tools=[_UndeclaredTool()],
            tool_policy=_UndeclaredPolicy(),
        )
    assert _warning_messages(caplog) == []


def test_in_memory_store_logs_no_undeclared_identity_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = CayuApp(
        session_store=InMemorySessionStore(),
        enable_logging=False,
        runtime_hooks=[_AppUndeclaredHook()],
        loop_policies=[_AppUndeclaredLoopPolicy()],
    )
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        app.register_provider(_UndeclaredProvider([], name="custom"), default=True)
        app.register_environment(
            Environment(EnvironmentSpec(name="dev"), runner=_UndeclaredRunner())
        )
        app.register_environment_factory(EnvironmentSpec(name="sandbox"), _UndeclaredFactory())
        app.register_agent(
            AgentSpec(name="agent", model="fixture"),
            tools=[_UndeclaredTool(), ExecCommandTool(policy=_UndeclaredCommandPolicy())],
            tool_policy=_UndeclaredPolicy(),
            tool_exposure_policy=_UndeclaredExposurePolicy(),
            loop_policies=[_UndeclaredLoopPolicy()],
            runtime_hooks=[_UndeclaredHook()],
            context_policy=_UndeclaredContextPolicy(),
            context_overflow_policy=CheckpointCompactionContextPolicy(
                compactor=_UndeclaredCompactor()
            ),
        )
    assert _warning_messages(caplog) == []


def test_durable_store_does_not_warn_for_builtin_or_declared_components(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = SQLiteSessionStore(tmp_path / "declared.db")
    app = CayuApp(session_store=store, enable_logging=False)
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        app.register_provider(ScriptedModelProvider([], name="scripted"), default=True)
        app.register_provider(_DeclaredProvider([], name="declared"))
        app.register_environment(
            Environment(
                EnvironmentSpec(name="local", execution_profile_identity=_id("local_env")),
                runner=LocalRunner(tmp_path),
            )
        )
        app.register_environment_factory(
            EnvironmentSpec(name="factory", execution_profile_identity=_id("factory_env")),
            _DeclaredFactory(),
        )
        app.register_agent(
            AgentSpec(name="agent", model="fixture"),
            tools=[
                ReadFileTool(),
                _DeclaredTool(),
                ExecCommandTool(
                    policy=ProcessCommandPolicy(
                        allowed_executables=["python3"],
                        allowed_cwds=[str(tmp_path)],
                    )
                ),
            ],
            tool_policy=_DeclaredPolicy(),
            tool_exposure_policy=StaticToolExposurePolicy(
                profile_id="only-declared",
                tools=["file_bug_declared"],
            ),
            loop_policies=[RequireFinalTool(tool_names=("file_bug_declared",))],
            context_policy=DefaultContextPolicy(),
            context_overflow_policy=CheckpointCompactionContextPolicy(
                compactor=TranscriptDigestCompactor()
            ),
        )
        app.register_agent(
            AgentSpec(name="builtin_policy_agent", model="fixture"),
            tool_policy=AlwaysRequireApprovalToolPolicy(),
        )
    assert _warning_messages(caplog) == []


def test_durable_store_warns_once_for_all_other_undeclared_component_kinds(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    store = SQLiteSessionStore(tmp_path / "all.db")
    app = CayuApp(
        session_store=store,
        enable_logging=False,
        runtime_hooks=[_AppUndeclaredHook()],
        loop_policies=[_AppUndeclaredLoopPolicy()],
    )

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        app.register_environment(
            Environment(EnvironmentSpec(name="dev"), runner=_UndeclaredRunner())
        )
        app.register_environment_factory(EnvironmentSpec(name="sandbox"), _UndeclaredFactory())
        app.register_agent(
            AgentSpec(name="primary", model="fixture"),
            tools=[ExecCommandTool(policy=_UndeclaredCommandPolicy())],
            tool_exposure_policy=_UndeclaredExposurePolicy(),
            loop_policies=[_UndeclaredLoopPolicy()],
            runtime_hooks=[_UndeclaredHook()],
            context_policy=_UndeclaredContextPolicy(),
            context_overflow_policy=CheckpointCompactionContextPolicy(
                compactor=_UndeclaredCompactor()
            ),
        )
        app.register_agent(
            AgentSpec(name="windowed", model="fixture"),
            context_policy=MessageWindowContextPolicy(max_messages=4, keep=_undeclared_keep),
            context_overflow_policy=CheckpointCompactionContextPolicy(
                compactor=ModelCompactor(
                    provider=_UndeclaredProvider([], name="compactor"),
                    model="fixture",
                )
            ),
        )

    warned_components = {msg.split()[0] for msg in _warning_messages(caplog)}
    assert warned_components == {
        "command_policy:primary/exec_command",
        "context_compactor:primary/_UndeclaredCompactor",
        "context_compactor_provider:windowed/_UndeclaredProvider",
        "context_policy:primary/_UndeclaredContextPolicy",
        "context_window_keep:windowed/_undeclared_keep",
        "environment:dev",
        "environment:sandbox",
        "environment_factory:sandbox/_UndeclaredFactory",
        "loop_policy:_AppUndeclaredLoopPolicy",
        "loop_policy:primary/_UndeclaredLoopPolicy",
        "runner:dev/_UndeclaredRunner",
        "runtime_hook:global_hook",
        "runtime_hook:primary/agent_hook",
        "tool_exposure_policy:primary/_UndeclaredExposurePolicy",
    }

    # Re-registering the same environment after unregistering it, or registering
    # another agent with the same undeclared components, does not warn again.
    caplog.clear()
    asyncio.run(app.unregister_environment("dev"))
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        app.register_environment(
            Environment(EnvironmentSpec(name="dev"), runner=_UndeclaredRunner())
        )
        app.register_agent(
            AgentSpec(name="duplicate_components", model="fixture"),
            tools=[ExecCommandTool(policy=_UndeclaredCommandPolicy())],
            tool_exposure_policy=_UndeclaredExposurePolicy(),
            loop_policies=[_UndeclaredLoopPolicy()],
            runtime_hooks=[_UndeclaredHook()],
            context_policy=_UndeclaredContextPolicy(),
            context_overflow_policy=CheckpointCompactionContextPolicy(
                compactor=_UndeclaredCompactor()
            ),
        )
    assert _warning_messages(caplog) == []


def test_wrapped_tool_policies_warn_per_undeclared_inner_policy(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    from cayu.tools import GuardedToolPolicy, RequiredArguments, ToolPolicyRouter

    class _ApprovedTool(Tool):
        spec = ToolSpec(
            name="publish",
            description="Publish",
            effect=ToolEffect.EXTERNAL,
            input_schema={"type": "object"},
            max_terminal_payload_bytes=1024,
            execution_profile_identity=_id("publish"),
        )
        approval_reason = "Confirm publish"

        async def run(self, ctx, args):
            return ToolResult(content="ok")

    class _PolicyA(ToolPolicy):
        async def authorize(self, request):
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)

    class _PolicyB(ToolPolicy):
        async def authorize(self, request):
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)

    class _PolicyC(ToolPolicy):
        async def authorize(self, request):
            return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)

    class _GuardPolicy:
        async def check(self, request):
            return None

    store = SQLiteSessionStore(tmp_path / "wrapped_policies.db")
    app = CayuApp(session_store=store, enable_logging=False)

    # register_agent wraps each agent's policy in ApprovalFloorToolPolicy
    # because _ApprovedTool sets approval_reason. Distinct undeclared inner
    # policies must each warn and name the inner policy, not the wrapper.
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        app.register_agent(
            AgentSpec(name="first", model="fixture"),
            tools=[_ApprovedTool()],
            tool_policy=_PolicyA(),
        )
        app.register_agent(
            AgentSpec(name="second", model="fixture"),
            tools=[_ApprovedTool()],
            tool_policy=_PolicyB(),
        )
    warned = {msg.split()[0] for msg in _warning_messages(caplog)}
    assert warned == {
        "tool_policy:first/_PolicyA",
        "tool_policy:second/_PolicyB",
    }

    # Reusing _PolicyA on a third agent logs no additional warning.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        app.register_agent(
            AgentSpec(name="third", model="fixture"),
            tools=[_ApprovedTool()],
            tool_policy=_PolicyA(),
        )
    assert _warning_messages(caplog) == []

    # Built-in ToolPolicyRouter and GuardedToolPolicy wrappers also unwrap to
    # their undeclared inner policies.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        app.register_agent(
            AgentSpec(name="routed", model="fixture"),
            tool_policy=ToolPolicyRouter(
                {
                    "a": GuardedToolPolicy(
                        guards=[RequiredArguments({"a": ("id",)}), _GuardPolicy()],
                        then=_PolicyC(),
                    )
                },
                default=AlwaysRequireApprovalToolPolicy(),
            ),
        )
    assert {msg.split()[0] for msg in _warning_messages(caplog)} == {
        "tool_policy:routed/_GuardPolicy",
        "tool_policy:routed/_PolicyC",
    }


def test_distinct_message_window_keep_functions_each_warn_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    def keep_user(message) -> bool:
        return True

    def keep_system(message) -> bool:
        return False

    store = SQLiteSessionStore(tmp_path / "window_keeps.db")
    app = CayuApp(session_store=store, enable_logging=False)

    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        app.register_agent(
            AgentSpec(name="first", model="fixture"),
            context_policy=MessageWindowContextPolicy(max_messages=4, keep=keep_user),
        )
        app.register_agent(
            AgentSpec(name="second", model="fixture"),
            context_policy=MessageWindowContextPolicy(max_messages=4, keep=keep_system),
        )
    assert {msg.split()[0] for msg in _warning_messages(caplog)} == {
        "context_window_keep:first/keep_user",
        "context_window_keep:second/keep_system",
    }

    # Reusing keep_user on another agent logs no additional warning.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        app.register_agent(
            AgentSpec(name="third", model="fixture"),
            context_policy=MessageWindowContextPolicy(max_messages=4, keep=keep_user),
        )
    assert _warning_messages(caplog) == []

    # Distinct anonymous lambdas also each warn once.
    caplog.clear()
    shared_lambda = lambda message: True  # noqa: E731
    with caplog.at_level(logging.WARNING, logger=_LOGGER):
        app.register_agent(
            AgentSpec(name="fourth", model="fixture"),
            context_policy=MessageWindowContextPolicy(max_messages=4, keep=shared_lambda),
        )
        app.register_agent(
            AgentSpec(name="fifth", model="fixture"),
            context_policy=MessageWindowContextPolicy(
                max_messages=4,
                keep=lambda message: False,
            ),
        )
        app.register_agent(
            AgentSpec(name="sixth", model="fixture"),
            context_policy=MessageWindowContextPolicy(max_messages=4, keep=shared_lambda),
        )
    assert [msg.split()[0] for msg in _warning_messages(caplog)] == [
        "context_window_keep:fourth/lambda",
        "context_window_keep:fifth/lambda",
    ]

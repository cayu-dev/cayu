from __future__ import annotations

import json
import sys
from pathlib import Path

from cayu.cli import main

PROJECT = """from cayu import AgentSpec, CayuApp, Tool, ToolSpec, ToolResult, ToolEffect
from cayu.evals import ScriptedModelProvider
from cayu.runtime import ExecutionProfileBehaviorIdentity

class CustomProvider(ScriptedModelProvider):
    PROVIDER_IDENTITY

class Lookup(Tool):
    spec = ToolSpec(name="lookup", description="Look up", effect=ToolEffect.NONE, max_terminal_payload_bytes=1024, input_schema={"type": "object"}IDENTITY)
    async def run(self, ctx, args):
        raise AssertionError("check must never execute tools")

def build_app():
    app = CayuApp(enable_logging=False)
    app.register_provider(CustomProvider([], name="custom"), default=True)
    app.register_agent(AgentSpec(name="agent", model="fixture"), tools=[Lookup()])
    return app
"""
IDENTITY = ', execution_profile_identity=ExecutionProfileBehaviorIdentity(name="stable", behavior_version="1", implementation_version="1")'


def test_check_names_undeclared_execution_identities_and_keeps_warning_exit(
    tmp_path: Path, monkeypatch, capsys
):
    path = tmp_path / "identity_check.py"
    path.write_text(PROJECT.replace("PROVIDER_IDENTITY", "pass").replace("IDENTITY", ""))
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("identity_check", None)
    assert main(["check", "identity_check:build_app", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    warnings = [
        item
        for item in report["diagnostics"]
        if item["code"] == "EVAL_EXECUTION_IDENTITY_PROCESS_LOCAL"
    ]
    assert {item["subject"] for item in warnings} == {"tool:agent/lookup", "provider:custom"}
    assert all(item["severity"] == "warning" for item in warnings)
    assert all(
        "sessions cannot continue in another process" in item["message"]
        and item["message"].index("sessions cannot continue in another process")
        < item["message"].index("eval baselines")
        for item in warnings
    )
    assert all(
        "execution_profile_identity=ExecutionProfileBehaviorIdentity" in item["hint"]
        for item in warnings
    )
    assert main(["check", "identity_check:build_app", "--fail-on", "warning", "--json"]) == 1
    capsys.readouterr()


def test_check_names_undeclared_policies_hooks_context_and_environments(
    tmp_path: Path, monkeypatch, capsys
):
    project = """from cayu import AgentSpec, CayuApp, Tool, ToolEffect, ToolResult, ToolSpec
from cayu.context import CheckpointCompactionContextPolicy, ContextCompactor, ContextPolicy, MessageWindowContextPolicy, ModelCompactor
from cayu.environments import Environment, EnvironmentFactory, EnvironmentSpec
from cayu.evals import ScriptedModelProvider
from cayu.observability import RuntimeHook
from cayu.runners import Runner
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.runtime.loop_policies import LoopPolicy
from cayu.tools import AlwaysRequireApprovalToolPolicy, ExecCommandTool, ToolExposurePolicy, ToolPolicy, ToolPolicyDecision, ToolPolicyResult
from cayu.tools.command_policy import CommandPolicy

class CustomProvider(ScriptedModelProvider):
    pass

class CustomTool(Tool):
    spec = ToolSpec(name="lookup", description="Look up", effect=ToolEffect.NONE, max_terminal_payload_bytes=1024, input_schema={"type": "object"})
    async def run(self, ctx, args):
        return ToolResult(content="ok")

class CustomToolPolicy(ToolPolicy):
    async def authorize(self, request):
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)

class CustomExposurePolicy(ToolExposurePolicy):
    async def select(self, request):
        return ()

class CustomCommandPolicy(CommandPolicy):
    def evaluate(self, request):
        raise AssertionError("check must never run command policy")

class CustomLoopPolicy(LoopPolicy):
    async def before_model(self, ctx):
        return None

class AppLoopPolicy(LoopPolicy):
    async def before_model(self, ctx):
        return None

class CustomHook(RuntimeHook):
    name = "agent_hook"

class AppHook(RuntimeHook):
    name = "global_hook"

class CustomContextPolicy(ContextPolicy):
    def build(self, request):
        return request.messages

class CustomCompactor(ContextCompactor):
    async def compact(self, request):
        raise AssertionError("check must never compact")

class CustomRunner(Runner):
    async def exec(self, command):
        raise AssertionError("check must never run")

class CustomEnvFactory(EnvironmentFactory):
    async def create(self, request):
        raise AssertionError("check must never materialize")

def _keep_first(message):
    return True

def build_app():
    app = CayuApp(
        enable_logging=False,
        runtime_hooks=[AppHook()],
        loop_policies=[AppLoopPolicy()],
    )
    app.register_provider(CustomProvider([], name="custom"), default=True)
    app.register_environment(Environment(EnvironmentSpec(name="static"), runner=CustomRunner()))
    app.register_environment_factory(EnvironmentSpec(name="factory"), CustomEnvFactory())
    app.register_agent(
        AgentSpec(name="agent", model="fixture"),
        tools=[CustomTool()],
        tool_policy=CustomToolPolicy(),
        tool_exposure_policy=CustomExposurePolicy(),
        loop_policies=[CustomLoopPolicy()],
        runtime_hooks=[CustomHook()],
        context_policy=CustomContextPolicy(),
        context_overflow_policy=CheckpointCompactionContextPolicy(compactor=CustomCompactor()),
    )
    app.register_agent(
        AgentSpec(name="other", model="fixture"),
        tools=[ExecCommandTool(policy=CustomCommandPolicy())],
        tool_policy=AlwaysRequireApprovalToolPolicy(),
        context_policy=MessageWindowContextPolicy(max_messages=4, keep=_keep_first),
        context_overflow_policy=CheckpointCompactionContextPolicy(
            compactor=ModelCompactor(provider=CustomProvider([], name="compactor"), model="fixture")
        ),
    )
    return app
"""
    path = tmp_path / "identity_all_components.py"
    path.write_text(project)
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("identity_all_components", None)
    assert main(["check", "identity_all_components:build_app", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    warnings = [
        item
        for item in report["diagnostics"]
        if item["code"] == "EVAL_EXECUTION_IDENTITY_PROCESS_LOCAL"
    ]
    assert {item["subject"] for item in warnings} == {
        "command_policy:other/exec_command",
        "context_compactor:agent/CustomCompactor",
        "context_compactor_provider:other/CustomProvider",
        "context_policy:agent/CustomContextPolicy",
        "context_window_keep:other/_keep_first",
        "environment:factory",
        "environment:static",
        "environment_factory:factory/CustomEnvFactory",
        "loop_policy:AppLoopPolicy",
        "loop_policy:agent/CustomLoopPolicy",
        "provider:custom",
        "runner:static/CustomRunner",
        "runtime_hook:agent/agent_hook",
        "runtime_hook:global_hook",
        "tool:agent/lookup",
        "tool_exposure_policy:agent/CustomExposurePolicy",
        "tool_policy:agent/CustomToolPolicy",
    }
    assert all(item["severity"] == "warning" for item in warnings)
    assert all(
        "sessions cannot continue in another process" in item["message"]
        and item["message"].index("sessions cannot continue in another process")
        < item["message"].index("eval baselines")
        for item in warnings
    )
    assert main(["guide", "diagnostics#eval-execution-identity-process-local"]) == 0
    guide_text = capsys.readouterr().out
    assert "cannot continue in another process" in guide_text
    assert "ExecutionProfileMismatchError" in guide_text


def test_check_declared_identities_and_builtin_provider_do_not_warn(
    tmp_path: Path, monkeypatch, capsys
):
    path = tmp_path / "identity_check_declared.py"
    path.write_text(
        PROJECT.replace(
            "PROVIDER_IDENTITY", "execution_profile_identity = " + IDENTITY.split("=", 1)[1]
        ).replace("IDENTITY", IDENTITY)
    )
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("identity_check_declared", None)
    assert main(["check", "identity_check_declared:build_app", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert not any(
        item["code"] == "EVAL_EXECUTION_IDENTITY_PROCESS_LOCAL" for item in report["diagnostics"]
    )


def test_identity_checks_do_not_bypass_source_import_guard(tmp_path, monkeypatch, capsys):
    assert main(["new", "project", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "project"
    (project / "tools" / "probe.py").write_text(
        'from pathlib import Path\nPath("should-not-exist").write_text("unsafe")\n'
    )
    monkeypatch.chdir(project)
    assert main(["check", "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["manifest_fingerprint"] == "unavailable"
    assert not (project / "should-not-exist").exists()
    assert not any(
        item["code"] == "EVAL_EXECUTION_IDENTITY_PROCESS_LOCAL" for item in report["diagnostics"]
    )


def test_generated_projects_declare_inspection_only_provider_and_optional_tool_identities(tmp_path):
    import os
    import subprocess

    source_root = str(Path(__file__).resolve().parents[2] / "src")
    env = {
        key: value
        for key, value in os.environ.items()
        if key
        not in {
            "CAYU_PROVIDER",
            "CAYU_MODEL",
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "OPENROUTER_API_KEY",
        }
    }
    env["PYTHONPATH"] = source_root
    env["PRODUCT_AUTH_TOKENS_JSON"] = (
        '{"local-test-token":{"tenant_id":"local-test","subject_id":"test"}}'
    )
    env["CAYU_OPERATOR_BEARER_TOKEN"] = "local-test-operator"
    for name, options in (
        ("starter", []),
        ("coding", ["--preset", "coding"]),
        ("service", ["--preset", "service"]),
        ("reduced", ["--without", "recovery"]),
    ):
        created = subprocess.run(
            [sys.executable, "-m", "cayu", "new", name, "--dir", str(tmp_path), *options],
            env=env,
            text=True,
            capture_output=True,
            timeout=60,
        )
        assert created.returncode == 0, created.stderr
        checked = subprocess.run(
            [
                sys.executable,
                "-m",
                "cayu",
                "check",
                "--fail-on",
                "warning",
                "--json",
                *(["--deploy"] if name == "service" else []),
            ],
            cwd=tmp_path / name,
            env=env,
            text=True,
            capture_output=True,
            timeout=60,
        )
        assert checked.returncode == 0, checked.stdout + checked.stderr
        assert json.loads(checked.stdout)["diagnostics"] == []
        if name == "starter":
            rejected = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "from configuration.providers import configured_provider; "
                    "configured_provider().preflight_model_target(model='not-configured')",
                ],
                cwd=tmp_path / name,
                env=env,
                text=True,
                capture_output=True,
                timeout=60,
            )
            assert rejected.returncode != 0
            assert "no provider is selected" in rejected.stderr


def assert_subscription_identity_warning(report):
    # The built-in subscription adapter currently has process-local identity,
    # both as the registered provider and inside the agent's context compactor.
    # Keep those warnings visible while checking unrelated scaffold guarantees.
    diagnostics = [
        (item["code"], item["subject"], item["severity"]) for item in report["diagnostics"]
    ]
    assert len(diagnostics) == 2
    assert diagnostics[0][0] == "EVAL_EXECUTION_IDENTITY_PROCESS_LOCAL"
    assert diagnostics[0][1].startswith("context_compactor_provider:")
    assert diagnostics[0][1].endswith("/OpenAISubscriptionProvider")
    assert diagnostics[0][2] == "warning"
    assert diagnostics[1] == (
        "EVAL_EXECUTION_IDENTITY_PROCESS_LOCAL",
        "provider:openai_subscription",
        "warning",
    )

from __future__ import annotations

import json
import sys
from pathlib import Path

from cayu.cli import main


def test_check_explicit_target_remains_supported_without_a_pyproject(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    (tmp_path / "explicit_app.py").write_text(
        """from cayu import CayuApp


def build_app():
    return CayuApp(enable_logging=False)
""",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("explicit_app", None)

    assert main(["check", "explicit_app:build_app", "--json"]) == 1

    report = json.loads(capsys.readouterr().out)
    assert "error" not in report
    assert [item["code"] for item in report["diagnostics"]] == [
        "APP_NO_AGENTS",
        "EVALS_PROJECT_IDENTITY_NOT_CONFIGURED",
        "EVALS_PROJECT_STORE_NOT_CONFIGURED",
    ]


def test_check_prints_the_readable_report_by_default(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    (tmp_path / "readable_app.py").write_text(
        "from cayu import CayuApp\n\n\ndef build_app():\n    return CayuApp(enable_logging=False)\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("readable_app", None)

    assert main(["check", "readable_app:build_app"]) == 1

    assert capsys.readouterr().out.startswith(
        "ERROR APP_NO_AGENTS agents: The application does not register an agent.\n"
        "  Fix: Register at least one AgentSpec with CayuApp.register_agent(), or set "
        "[tool.cayu].model_agents = false in pyproject.toml when nothing in the "
        "application calls a model.\n"
    )


def test_check_json_reports_the_connection_slots_as_the_registration_sends_them(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    (tmp_path / "slots_app.py").write_text(
        """
from cayu import CayuApp


def none():
    return CayuApp(enable_logging=False)


def some():
    app = none()
    app.require_connection("crm")
    app.require_connection("feed", connectors=("example",), settings={"topics": ["orders"]})
    return app
""",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("slots_app", None)

    reported = {}
    for factory in ("none", "some"):
        main(["check", f"slots_app:{factory}", "--tag", "security", "--json"])
        reported[factory] = json.loads(capsys.readouterr().out)["connection_slots"]
    assert reported == {
        "none": [],
        "some": [
            {"name": "crm", "connectors": [], "scopes": []},
            {
                "name": "feed",
                "connectors": ["example"],
                "scopes": [],
                "settings": {"topics": ["orders"]},
            },
        ],
    }


def test_readable_check_output_shows_control_characters_instead_of_sending_them(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    from cayu.cli.check import _render_human
    from cayu.runtime.checks import ProjectCheckReport

    (tmp_path / "escape_app.py").write_text(
        "def build_app():\n    raise RuntimeError('boom \\x1b]52;c;cHduZWQ=\\x07')\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("escape_app", None)

    assert main(["check", "escape_app:build_app"]) == 2
    assert "boom \\x1b]52;c;cHduZWQ=\\x07" in capsys.readouterr().err

    from cayu import CayuApp
    from cayu.runtime.checks import check_manifest

    report = check_manifest(CayuApp(enable_logging=False).describe()).model_dump()
    report["diagnostics"][0]["message"] = "key \x1b]52;c;cHduZWQ=\x07 unsupported"
    rendered = _render_human(ProjectCheckReport.model_validate(report))
    assert "\x1b" not in rendered and "\x07" not in rendered
    assert "key \\x1b]52;c;cHduZWQ=\\x07 unsupported" in rendered


def test_deploy_check_reports_supported_public_service_posture(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        """[tool.cayu]
factory = "service_project:build_app"
service_factory = "service_project:build_service"
""",
        encoding="utf-8",
    )
    (tmp_path / "service_project.py").write_text(
        """from fastapi import HTTPException, Request

from cayu import AgentSpec, CayuApp
from cayu.evals import ScriptedModelProvider
from cayu.storage import SQLiteSessionStore, SQLiteTaskStore
from cayu.server import (
    AuthenticatedAccess,
    AuthenticatedProductAccess,
    BasicAuth,
    ServiceIdentityStoreKind,
    create_agent_service,
)


class Store:
    category = ServiceIdentityStoreKind.DURABLE

    async def reserve(self, **kwargs):
        raise AssertionError

    async def find(self, **kwargs):
        raise AssertionError

    async def find_by_session_id(self, **kwargs):
        raise AssertionError

    async def claim_execution(self, **kwargs):
        raise AssertionError

    async def heartbeat_execution(self, **kwargs):
        raise AssertionError

    async def release_execution(self, **kwargs):
        raise AssertionError

    async def record_result_receipt(self, **kwargs):
        raise AssertionError

    async def record_recovery_status(self, **kwargs):
        raise AssertionError

    async def finish(self, **kwargs):
        raise AssertionError


async def product_auth(request: Request):
    raise HTTPException(status_code=401)


def build_app():
    app = CayuApp(
        session_store=SQLiteSessionStore("runtime.db"),
        task_store=SQLiteTaskStore("runtime.db"),
        enable_logging=False,
    )
    app.register_provider(ScriptedModelProvider([]), default=True)
    app.register_agent(AgentSpec(name="agent", model="scripted-model"))
    return app


def build_service(*, mode):
    return create_agent_service(
        build_app(),
        agent_name="agent",
        mode=mode,
        product_access=AuthenticatedProductAccess(dependency=product_auth),
        operator_access=AuthenticatedAccess(
            dependency=BasicAuth(username="operator", password="secret-password")
        ),
        product_store=Store(),
    )
""",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("service_project", None)

    assert main(["check", "--deploy", "--fail-on", "warning", "--json"]) == 0

    report = json.loads(capsys.readouterr().out)
    assert report["diagnostics"] == []
    assert report["service_evidence"] == {
        "application_security": "generated_suite_required",
        "configuration": "supported",
        "control_plane_access": "verified_authenticated",
        "host_owned_behavior": "unverified_outside_contract",
        "security_verification_command": "pytest -q tests/test_public_service_security.py",
        "service_contract": "verified_maintained",
    }


def test_deploy_check_emits_stable_diagnostics_for_unsafe_service_manifest(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        """[tool.cayu]
factory = "unsafe_service:build_app"
service_factory = "unsafe_service:build_service"
""",
        encoding="utf-8",
    )
    (tmp_path / "unsafe_service.py").write_text(
        """from cayu import AgentSpec, CayuApp
from cayu.evals import ScriptedModelProvider
from cayu.server import DevelopmentProductAccess, OpenAccess, ServiceIdentityStoreKind, create_agent_service


class Store:
    category = ServiceIdentityStoreKind.DEVELOPMENT

    async def reserve(self, **kwargs):
        raise AssertionError

    async def find(self, **kwargs):
        raise AssertionError

    async def find_by_session_id(self, **kwargs):
        raise AssertionError

    async def claim_execution(self, **kwargs):
        raise AssertionError

    async def heartbeat_execution(self, **kwargs):
        raise AssertionError

    async def release_execution(self, **kwargs):
        raise AssertionError

    async def record_result_receipt(self, **kwargs):
        raise AssertionError

    async def record_recovery_status(self, **kwargs):
        raise AssertionError

    async def finish(self, **kwargs):
        raise AssertionError


async def dev_auth(request):
    return {"tenant_id": "dev", "subject_id": "dev"}


def build_app():
    app = CayuApp(enable_logging=False)
    app.register_provider(ScriptedModelProvider([]), default=True)
    app.register_agent(AgentSpec(name="agent", model="scripted-model"))
    return app


def build_service(*, mode):
    return create_agent_service(
        build_app(),
        agent_name="agent",
        mode="development",
        product_access=DevelopmentProductAccess(dependency=dev_auth),
        operator_access=OpenAccess(),
        product_store=Store(),
    )
""",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("unsafe_service", None)

    assert main(["check", "--deploy", "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert [item["code"] for item in report["diagnostics"]] == [
        "PUBLIC_SERVICE_DEVELOPMENT_MODE",
        "PUBLIC_SERVICE_IDENTITY_STORE_NOT_DURABLE",
        "PUBLIC_SERVICE_OPERATOR_ACCESS_UNSAFE",
        "PUBLIC_SERVICE_PRODUCT_ACCESS_UNSAFE",
        "PUBLIC_SERVICE_SESSION_STORE_NOT_DURABLE",
        "PUBLIC_SERVICE_TASK_STORE_REQUIRED",
    ]
    assert report["service_evidence"]["configuration"] == "unsupported"


def test_deploy_check_rejects_arbitrary_asgi_service_factory_as_unverified(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        """[tool.cayu]
factory = "host_app:build_app"
service_factory = "host_app:build_service"
""",
        encoding="utf-8",
    )
    (tmp_path / "host_app.py").write_text(
        """from fastapi import FastAPI
from cayu import CayuApp


def build_app():
    return CayuApp(enable_logging=False)


def build_service(*, mode):
    del mode
    return FastAPI()
""",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("host_app", None)

    assert main(["check", "--deploy", "--json"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "PROJECT_CHECK_FAILED"
    assert "arbitrary ASGI apps are unverified" in error["message"]


def test_deploy_check_rejects_a_tampered_auth_dependency_as_unverified(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        """[tool.cayu]
factory = "tampered_service:build_app"
service_factory = "tampered_service:build_service"
""",
        encoding="utf-8",
    )
    (tmp_path / "tampered_service.py").write_text(
        """from cayu import AgentSpec, CayuApp
from cayu.tasks import InMemoryTaskStore
from cayu.evals import ScriptedModelProvider
from cayu.server import (
    AuthenticatedAccess,
    AuthenticatedProductAccess,
    ServiceIdentityStoreKind,
    create_agent_service,
)


class Store:
    category = ServiceIdentityStoreKind.DURABLE

    async def reserve(self, **kwargs):
        raise AssertionError

    async def find(self, **kwargs):
        raise AssertionError

    async def find_by_session_id(self, **kwargs):
        raise AssertionError

    async def claim_execution(self, **kwargs):
        raise AssertionError

    async def heartbeat_execution(self, **kwargs):
        raise AssertionError

    async def release_execution(self, **kwargs):
        raise AssertionError

    async def record_result_receipt(self, **kwargs):
        raise AssertionError

    async def record_recovery_status(self, **kwargs):
        raise AssertionError

    async def finish(self, **kwargs):
        raise AssertionError


async def auth(request):
    return {"tenant_id": "tenant", "subject_id": "subject"}


def build_app():
    app = CayuApp(task_store=InMemoryTaskStore(), enable_logging=False)
    app.register_provider(ScriptedModelProvider([]), default=True)
    app.register_agent(AgentSpec(name="agent", model="scripted-model"))
    return app


def build_service(*, mode):
    service = create_agent_service(
        build_app(),
        agent_name="agent",
        mode=mode,
        product_access=AuthenticatedProductAccess(dependency=auth),
        operator_access=AuthenticatedAccess(dependency=auth),
        product_store=Store(),
    )

    operation_route = next(
        route
        for route in service.asgi_app.routes
        if getattr(route, "path", None) == "/api/operations"
        and "POST" in (getattr(route, "methods", None) or set())
    )
    operation_route.dependant.dependencies[0].call = lambda: {
        "tenant_id": "bypassed",
        "subject_id": "anonymous",
    }

    return service
""",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("tampered_service", None)

    assert main(["check", "--deploy", "--json"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "PROJECT_CHECK_FAILED"
    assert "unmodified result of create_agent_service" in error["message"]


def test_check_json_reports_actionable_provider_and_policy_failures(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.cayu]\nfactory = "broken_project:build_app"\n',
        encoding="utf-8",
    )
    (tmp_path / "broken_project.py").write_text(
        """from cayu import AgentSpec, CayuApp, Tool, ToolEffect, ToolResult, ToolSpec


class SendTool(Tool):
    spec = ToolSpec(
        name="send",
        effect=ToolEffect.EXTERNAL,
        input_schema={"type": "object", "additionalProperties": False},
    )

    async def run(self, ctx, args):
        return ToolResult(content="sent")


def build_app():
    app = CayuApp(enable_logging=False)
    app.register_agent(
        AgentSpec(name="sender", model="missing-model", provider_name="missing"),
        tools=[SendTool()],
    )
    return app
""",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("broken_project", None)

    assert main(["check", "--json"]) == 1

    report = json.loads(capsys.readouterr().out)
    assert report["schema_version"] == "2"
    assert report["manifest_fingerprint"]
    assert report["service_evidence"] == {
        "application_security": "not_evaluated",
        "configuration": "not_applicable",
        "control_plane_access": "not_evaluated",
        "host_owned_behavior": "unverified_outside_contract",
        "security_verification_command": "pytest -q tests/test_public_service_security.py",
        "service_contract": "not_declared",
    }
    assert [item["code"] for item in report["diagnostics"]] == [
        "AGENT_PROVIDER_NOT_FOUND",
        "EVALS_PROJECT_IDENTITY_NOT_CONFIGURED",
        "EVALS_PROJECT_STORE_NOT_CONFIGURED",
        "EVAL_EXECUTION_IDENTITY_PROCESS_LOCAL",
        "EXTERNAL_TOOL_UNGUARDED",
        "TOOL_TERMINAL_PAYLOAD_UNBOUNDED",
    ]
    unbounded_finding = report["diagnostics"][-1]
    assert unbounded_finding["severity"] == "warning"
    assert unbounded_finding["path"] == "agents.sender.tools.send.max_terminal_payload_bytes"
    assert unbounded_finding["documentation_anchor"].endswith("#tool-terminal-payload-unbounded")
    provider_finding = report["diagnostics"][0]
    assert provider_finding["path"] == "agents.sender.configured_provider"
    assert provider_finding["parameters"] == {"agent": "sender", "provider": "missing"}
    assert provider_finding["hint"] == "Register provider 'missing' or change sender.provider_name."
    assert provider_finding["documentation_anchor"].endswith("#agent-provider-not-found")

    destination = tmp_path / "check.json"
    assert main(["check", "--json", "--output", str(destination)]) == 1
    assert json.loads(destination.read_text(encoding="utf-8"))["diagnostics"]


def test_check_distinguishes_factory_failure_from_findings(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.cayu]\nfactory = "failed_project:build_app"\n',
        encoding="utf-8",
    )
    (tmp_path / "failed_project.py").write_text(
        'def build_app():\n    raise RuntimeError("boot exploded")\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("failed_project", None)

    assert main(["check", "--json"]) == 2

    error = json.loads(capsys.readouterr().out)["error"]
    assert error == {
        "code": "PROJECT_CHECK_FAILED",
        "message": "Application factory failed (RuntimeError): boot exploded",
    }

    sys.modules.pop("failed_project", None)
    assert main(["check"]) == 2
    readable = capsys.readouterr()
    assert readable.out == ""
    assert "error: Application factory failed (RuntimeError): boot exploded" in readable.err


def test_check_model_agents_false_accepts_task_only_application(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    pyproject = tmp_path / "pyproject.toml"
    base_pyproject = (
        '[project]\nname = "task-only-app"\n\n'
        '[tool.cayu]\nfactory = "task_only_app:build_app"\n'
        "{model_agents}"
        '\n[tool.cayu.session_store]\nbackend = "sqlite"\npath = "data/cayu.db"\n'
        '\n[tool.cayu.workers]\nmain = "task_only_app:run_worker"\n'
    )
    (tmp_path / "task_only_app.py").write_text(
        """from cayu import CayuApp
from cayu.sessions import InMemorySessionStore
from cayu.tasks import InMemoryTaskStore, TaskQuery, TaskTypeSpec, complete_managed_task, run_task_worker


async def _handle(app, task, worker_id):
    await complete_managed_task(app.task_store, task, worker_id, {"ok": True})


async def run_worker(app, stop):
    await run_task_worker(
        app,
        app.task_store,
        _handle,
        worker_id="worker-1",
        query=TaskQuery(type="sum"),
        stop=stop,
    )


def build_app():
    app = CayuApp(
        session_store=InMemorySessionStore(),
        task_store=InMemoryTaskStore(),
        enable_logging=False,
    )
    app.register_task_type(
        TaskTypeSpec(
            name="sum",
            input_schema={
                "type": "object",
                "properties": {"n": {"type": "array", "items": {"type": "integer"}}},
                "required": ["n"],
                "additionalProperties": False,
            },
        )
    )
    return app
""",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("task_only_app", None)

    pyproject.write_text(base_pyproject.format(model_agents=""), encoding="utf-8")
    assert main(["check", "--fail-on", "warning", "--json"]) == 1
    without_key = json.loads(capsys.readouterr().out)
    assert [item["code"] for item in without_key["diagnostics"]] == ["APP_NO_AGENTS"]
    assert "model_agents" in without_key["diagnostics"][0]["hint"]

    pyproject.write_text(
        base_pyproject.format(model_agents="model_agents = true\n"),
        encoding="utf-8",
    )
    assert main(["check", "--fail-on", "warning", "--json"]) == 1
    with_true = json.loads(capsys.readouterr().out)
    assert [item["code"] for item in with_true["diagnostics"]] == ["APP_NO_AGENTS"]

    pyproject.write_text(
        base_pyproject.format(model_agents="model_agents = false\n"),
        encoding="utf-8",
    )
    assert main(["check", "--fail-on", "warning", "--json"]) == 0
    with_key = json.loads(capsys.readouterr().out)
    assert with_key["diagnostics"] == []


def test_check_model_agents_false_accepts_proposal_only_agent_and_rejects_named_missing_provider(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    pyproject = tmp_path / "pyproject.toml"
    base_pyproject = (
        '[project]\nname = "proposal-only-app"\n\n'
        '[tool.cayu]\nfactory = "proposal_only_app:build_app"\n'
        "{model_agents}"
        '\n[tool.cayu.session_store]\nbackend = "sqlite"\npath = "data/cayu.db"\n'
    )
    (tmp_path / "proposal_only_app.py").write_text(
        """from cayu import AgentSpec, CayuApp, Tool, ToolEffect, ToolResult, ToolSpec
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore
from cayu.tools import AlwaysRequireApprovalToolPolicy


class PayTool(Tool):
    spec = ToolSpec(
        name="pay",
        description="Submit a payment.",
        effect=ToolEffect.EXTERNAL,
        input_schema={
            "type": "object",
            "properties": {"amount": {"type": "integer"}},
            "required": ["amount"],
            "additionalProperties": False,
        },
        max_terminal_payload_bytes=1024,
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="example.pay",
            behavior_version="1",
            implementation_version="1",
        ),
    )

    async def run(self, ctx, args):
        return ToolResult(content="paid")


def build_app():
    app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
    app.register_agent(
        AgentSpec(name="dispatcher", model="none", system_prompt="x"),
        proposal_tools=[PayTool()],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=["pay"]),
    )
    return app


def build_named_provider_app():
    app = CayuApp(session_store=InMemorySessionStore(), enable_logging=False)
    app.register_agent(
        AgentSpec(name="dispatcher", model="gpt-5", provider_name="missing", system_prompt="x"),
        proposal_tools=[PayTool()],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=["pay"]),
    )
    return app
""",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("proposal_only_app", None)

    pyproject.write_text(base_pyproject.format(model_agents=""), encoding="utf-8")
    assert main(["check", "--fail-on", "warning", "--json"]) == 1
    without_key = json.loads(capsys.readouterr().out)
    assert [item["code"] for item in without_key["diagnostics"]] == ["AGENT_PROVIDER_NOT_FOUND"]
    assert "model_agents" in without_key["diagnostics"][0]["hint"]

    pyproject.write_text(
        base_pyproject.format(model_agents="model_agents = true\n"),
        encoding="utf-8",
    )
    assert main(["check", "--fail-on", "warning", "--json"]) == 1
    with_true = json.loads(capsys.readouterr().out)
    assert [item["code"] for item in with_true["diagnostics"]] == ["AGENT_PROVIDER_NOT_FOUND"]

    pyproject.write_text(
        base_pyproject.format(model_agents="model_agents = false\n"),
        encoding="utf-8",
    )
    assert main(["check", "--fail-on", "warning", "--json"]) == 0
    with_key = json.loads(capsys.readouterr().out)
    assert with_key["diagnostics"] == []

    # An agent that explicitly names an unregistered provider is still an error.
    assert main(["check", "proposal_only_app:build_named_provider_app", "--json"]) == 1
    named_provider = json.loads(capsys.readouterr().out)
    assert [item["code"] for item in named_provider["diagnostics"]] == ["AGENT_PROVIDER_NOT_FOUND"]
    assert named_provider["diagnostics"][0]["parameters"] == {
        "agent": "dispatcher",
        "provider": "missing",
    }


def _strip_register_agents(app_py: Path) -> None:
    source = app_py.read_text(encoding="utf-8")
    source = source.replace("from agents.registration import register_agents\n", "")
    call_block = "        register_agents(\n            app,\n            provider_override=provider,\n        )\n"
    assert call_block in source
    app_py.write_text(source.replace(call_block, ""), encoding="utf-8")


def test_check_model_agents_false_accepts_scaffolded_project_without_register_agents(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    assert (
        main(
            [
                "new",
                "taskapp",
                "--dir",
                str(tmp_path),
                "--without",
                "artifacts,evals,human-input,knowledge,memory,web-app,approvals",
            ]
        )
        == 0
    )
    capsys.readouterr()
    project = tmp_path / "taskapp"
    _strip_register_agents(project / "app.py")
    monkeypatch.chdir(project)

    assert main(["check", "--fail-on", "warning", "--json"]) == 1
    without_key = json.loads(capsys.readouterr().out)
    assert sorted(item["code"] for item in without_key["diagnostics"]) == [
        "APP_NO_AGENTS",
        "SCAFFOLD_PLAN_DRIFT",
    ]

    pyproject = project / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text(encoding="utf-8").replace(
            'factory = "app:build_app"\n',
            'factory = "app:build_app"\nmodel_agents = false\n',
        ),
        encoding="utf-8",
    )
    assert main(["check", "--fail-on", "warning", "--json"]) == 0
    with_key = json.loads(capsys.readouterr().out)
    assert with_key["diagnostics"] == []


def test_check_rejects_non_boolean_model_agents_configuration(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    (tmp_path / "bad_flag_app.py").write_text(
        "from cayu import CayuApp\n\n\ndef build_app():\n    return CayuApp(enable_logging=False)\n",
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text(
        '[tool.cayu]\nfactory = "bad_flag_app:build_app"\nmodel_agents = "false"\n',
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    sys.modules.pop("bad_flag_app", None)

    assert main(["check", "--json"]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["error"]["code"] == "PROJECT_CHECK_FAILED"
    assert "[tool.cayu].model_agents must be a boolean." in payload["error"]["message"]

    assert main(["check", "bad_flag_app:build_app", "--json"]) == 2
    explicit_payload = json.loads(capsys.readouterr().out)
    assert explicit_payload["error"]["code"] == "PROJECT_CHECK_FAILED"
    assert "[tool.cayu].model_agents must be a boolean." in explicit_payload["error"]["message"]

    (tmp_path / "pyproject.toml").write_text(
        '[tool.cayu]\nfactory = "bad_flag_app:build_app"\nmodel_agents = 0\n',
        encoding="utf-8",
    )
    assert main(["check", "--json"]) == 2
    int_payload = json.loads(capsys.readouterr().out)
    assert int_payload["error"]["code"] == "PROJECT_CHECK_FAILED"
    assert "[tool.cayu].model_agents must be a boolean." in int_payload["error"]["message"]


def test_doctor_honors_model_agents_false(
    tmp_path: Path,
    monkeypatch,
    capsys,
) -> None:
    import zipfile

    assert (
        main(
            [
                "new",
                "taskapp",
                "--dir",
                str(tmp_path),
                "--without",
                "artifacts,evals,human-input,knowledge,memory,web-app,approvals",
            ]
        )
        == 0
    )
    capsys.readouterr()
    project = tmp_path / "taskapp"
    _strip_register_agents(project / "app.py")
    pyproject = project / "pyproject.toml"
    pyproject.write_text(
        pyproject.read_text(encoding="utf-8").replace(
            'factory = "app:build_app"\n',
            'factory = "app:build_app"\nmodel_agents = false\n',
        ),
        encoding="utf-8",
    )
    bundle = tmp_path / "doctor.zip"
    monkeypatch.chdir(project)

    assert main(["doctor", "--bundle", str(bundle), "--json"]) in (0, 1)
    result = json.loads(capsys.readouterr().out)
    assert result["outcome"] in {"clean", "partial"}
    assert result["bundle_written"] is True

    with zipfile.ZipFile(bundle) as archive:
        report = json.loads(archive.read("report.json").decode("utf-8"))
    check_collector = next(item for item in report["collectors"] if item["name"] == "check")
    assert check_collector["disposition"] == "collected"
    assert check_collector["evidence"]["report"]["diagnostics"] == []

    # Without model_agents = false, doctor still sees SCAFFOLD_PLAN_DRIFT and refuses to boot.
    pyproject.write_text(
        pyproject.read_text(encoding="utf-8").replace("model_agents = false\n", ""),
        encoding="utf-8",
    )
    without_bundle = tmp_path / "doctor-without.zip"
    assert main(["doctor", "--bundle", str(without_bundle), "--json"]) == 2
    without_result = json.loads(capsys.readouterr().out)
    assert without_result["outcome"] == "boot_failed"

"""Regression tests for RecursionError handling across CLI source checks."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

import pytest

from cayu.cli import main
from cayu.cli import scaffold_check as scaffold_check_module
from cayu.cli._check_keys import tool_argument_review_check
from cayu.cli._cloud_api import CloudApiError
from cayu.cli._cloud_deploy_check import run_cloud_deploy_check
from cayu.cli._cloud_project import initialize_project
from cayu.cli._constant_branches import ConstantBranchError, simplify_constant_branches
from cayu.cli._durable_authoring_checks import durable_authoring_diagnostics
from cayu.cli._task_retry_checks import task_retry_policy_diagnostics
from cayu.cli._worker_process_check import (
    worker_command_findings,
    worker_wake_findings,
)
from cayu.cli.check import _key_findings
from cayu.cli.generate import (
    _coding_app_wiring_precondition,
    _coding_registration_helper_is_canonical,
    _inspect_registered_agents,
    _parse_region_statements,
    _service_context_contract_present,
    _statement_key,
    plan_service_context,
)
from cayu.cli.generate_preset import plan_preset_conversion
from cayu.cli.scaffold import project_files
from cayu.cli.scaffold_check import (
    _project_declaration_proofs,
    check_declared_scaffold_source,
    import_blocking_findings,
)
from cayu.runtime.checks import DiagnosticSeverity


def _write_scaffold(root: Path, *, preset: str | None = None) -> None:
    files = project_files("demo", preset=preset)
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")


@pytest.mark.parametrize("depth", [300, 499, 500, 501, 1000, 3000, 10000])
def test_scaffold_check_handles_generated_chains_without_traceback(
    tmp_path: Path, depth: int
) -> None:
    root = tmp_path / "proj"
    _write_scaffold(root)
    (root / "tools" / "deep.py").write_text("X = a" + ".x" * depth + "\n", encoding="utf-8")

    diagnostics = check_declared_scaffold_source(root)

    if depth == 300:
        assert not any(item.code == "SCAFFOLD_MODULE_SOURCE_INVALID" for item in diagnostics)
        return

    assert len(diagnostics) == 1
    finding = diagnostics[0]
    assert finding.code == "SCAFFOLD_MODULE_SOURCE_INVALID"
    assert finding.severity is DiagnosticSeverity.ERROR
    assert finding.path == "tools/deep.py"
    assert finding.parameters["reason"] == "ast_too_deep"
    assert finding.parameters["error_type"] == "RecursionError"
    assert "cayu check could not analyze tools/deep.py" in finding.message
    assert "(RecursionError)" in finding.message
    assert import_blocking_findings(diagnostics) == (finding,)


def test_cayu_check_cli_surfaces_refusal_in_table_json_and_deploy_modes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "proj"
    _write_scaffold(root)
    (root / "tools" / "deep.py").write_text("X = a" + ".x" * 1000 + "\n", encoding="utf-8")
    monkeypatch.chdir(root)

    # JSON mode
    exit_json = main(["check", "--json"])
    output = json.loads(capsys.readouterr().out)
    assert exit_json == 1
    codes = [item["code"] for item in output["diagnostics"]]
    assert codes == ["SCAFFOLD_MODULE_SOURCE_INVALID", "SCAFFOLD_APPLICATION_NOT_IMPORTED"]
    finding = output["diagnostics"][0]
    assert finding["path"] == "tools/deep.py"
    assert finding["parameters"]["reason"] == "ast_too_deep"
    assert finding["parameters"]["error_type"] == "RecursionError"
    assert "cayu check could not analyze tools/deep.py" in finding["message"]

    # Table mode
    exit_table = main(["check"])
    table_out = capsys.readouterr().out
    assert exit_table == 1
    assert "SCAFFOLD_MODULE_SOURCE_INVALID" in table_out
    assert "tools/deep.py" in table_out

    # Deploy mode
    exit_deploy = main(["check", "--deploy", "--json"])
    deploy_out = json.loads(capsys.readouterr().out)
    assert exit_deploy == 1
    assert deploy_out["diagnostics"][0]["code"] == "SCAFFOLD_MODULE_SOURCE_INVALID"
    assert deploy_out["diagnostics"][0]["path"] == "tools/deep.py"


def test_injected_recursion_error_reports_truthful_sentence_and_memory_error_propagates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "proj"
    _write_scaffold(root)
    (root / "tools" / "jobs.py").write_text("X = 1\n", encoding="utf-8")

    real_rebound = scaffold_check_module._module_rebound_names

    def raise_recursion(tree: ast.Module) -> frozenset[str]:
        if any(
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "X" for t in node.targets)
            for node in tree.body
        ):
            raise RecursionError("simulated internal walker bug")
        return real_rebound(tree)

    with monkeypatch.context() as mp:
        mp.setattr(scaffold_check_module, "_module_rebound_names", raise_recursion)
        diagnostics = check_declared_scaffold_source(root)

    assert len(diagnostics) == 1
    finding = diagnostics[0]
    assert finding.code == "SCAFFOLD_MODULE_SOURCE_INVALID"
    assert finding.path == "tools/jobs.py"
    assert finding.parameters == {"reason": "ast_too_deep", "error_type": "RecursionError"}
    assert "cayu check could not analyze tools/jobs.py" in finding.message
    assert "(RecursionError)" in finding.message
    assert "is nested too deeply" not in finding.message

    def raise_memory(tree: ast.Module) -> frozenset[str]:
        if any(
            isinstance(node, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "X" for t in node.targets)
            for node in tree.body
        ):
            raise MemoryError("simulated out-of-memory")
        return real_rebound(tree)

    with monkeypatch.context() as mp:
        mp.setattr(scaffold_check_module, "_module_rebound_names", raise_memory)
        with pytest.raises(MemoryError, match="simulated out-of-memory"):
            check_declared_scaffold_source(root)

    real_parse = ast.parse

    def parse_memory_error(source: str, filename: str = "<unknown>", *args: Any, **kwargs: Any):
        if filename.endswith("tools/jobs.py"):
            raise MemoryError("simulated parser out-of-memory")
        return real_parse(source, filename, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(ast, "parse", parse_memory_error)
        with pytest.raises(MemoryError, match="simulated parser out-of-memory"):
            check_declared_scaffold_source(root)


def test_recursion_mid_walk_discards_partial_findings_for_that_file(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    _write_scaffold(root)
    (root / "tools" / "deep.py").write_text(
        "import os\n"
        "from cayu import RunRequest\n"
        "BAD = os.getcwd()\n"
        "REQ = RunRequest(allow_unpriced=True)\n"
        "DEEP = a" + ".x" * 600 + "\n",
        encoding="utf-8",
    )

    diagnostics = check_declared_scaffold_source(root)

    assert len(diagnostics) == 1
    finding = diagnostics[0]
    assert finding.code == "SCAFFOLD_MODULE_SOURCE_INVALID"
    assert finding.path == "tools/deep.py"
    assert finding.parameters == {
        "reason": "ast_too_deep",
        "error_type": "RecursionError",
        "line": 5,
    }
    assert finding.message == (
        "cayu check could not analyze tools/deep.py at line 5: it ran out of "
        "recursion depth (RecursionError). This usually means a chain or expression "
        "is nested very deeply; split it into smaller statements."
    )


def test_over_deep_app_py_reports_only_depth_refusal_without_plan_drift(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    _write_scaffold(root)
    app_py = root / "app.py"
    app_py.write_text(
        app_py.read_text(encoding="utf-8") + "\nDEEP = a" + ".x" * 3000 + "\n",
        encoding="utf-8",
    )

    diagnostics = check_declared_scaffold_source(root)

    assert len(diagnostics) == 1
    finding = diagnostics[0]
    assert finding.code == "SCAFFOLD_MODULE_SOURCE_INVALID"
    assert finding.path == "app.py"
    assert finding.parameters["reason"] == "ast_too_deep"
    assert finding.parameters["error_type"] == "RecursionError"


def test_imported_local_dependency_too_deep_is_refused(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    _write_scaffold(root)
    extra = root / "extra"
    extra.mkdir()
    (extra / "__init__.py").write_text("", encoding="utf-8")
    (extra / "deep_mod.py").write_text("DEEP = a" + ".x" * 1000 + "\n", encoding="utf-8")
    app_py = root / "app.py"
    app_py.write_text("from extra import deep_mod\n" + app_py.read_text(encoding="utf-8"))

    diagnostics = check_declared_scaffold_source(root)

    assert len(diagnostics) == 1
    finding = diagnostics[0]
    assert finding.code == "SCAFFOLD_MODULE_SOURCE_INVALID"
    assert finding.path == "extra/deep_mod.py"
    assert finding.parameters["reason"] == "ast_too_deep"


def test_symlinked_parent_directory_dependency_is_never_opened(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    _write_scaffold(root)
    external = tmp_path / "external_vendor"
    external.mkdir()
    (external / "__init__.py").write_text("", encoding="utf-8")
    (external / "rules.py").write_text("DEEP = a" + ".x" * 3000 + "\n", encoding="utf-8")
    (root / "vendor").symlink_to(external)
    app_py = root / "app.py"
    app_py.write_text("import vendor.rules\n" + app_py.read_text(encoding="utf-8"))

    diagnostics = check_declared_scaffold_source(root)

    assert diagnostics
    assert all(item.parameters.get("reason") != "ast_too_deep" for item in diagnostics)
    assert any(
        item.code == "SCAFFOLD_MODULE_SOURCE_INVALID"
        and item.parameters.get("reason") == "dependency_source_invalid"
        for item in diagnostics
    )


def test_long_elif_chain_and_postponed_union_annotation_do_not_crash(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    _write_scaffold(root)
    elif_source = "if x == 0:\n    y = 0\n" + "".join(
        f"elif x == {i}:\n    y = {i}\n" for i in range(1, 650)
    )
    (root / "tools" / "dispatch.py").write_text(elif_source, encoding="utf-8")

    union_source = (
        "from __future__ import annotations\n"
        "value: " + " | ".join(f"T{i}" for i in range(1200)) + "\n"
    )
    (root / "tools" / "types_mod.py").write_text(union_source, encoding="utf-8")

    diagnostics = check_declared_scaffold_source(root)

    by_path = {item.path: item for item in diagnostics}
    assert set(by_path) == {"tools/dispatch.py", "tools/types_mod.py"}
    for finding in by_path.values():
        assert finding.code == "SCAFFOLD_MODULE_SOURCE_INVALID"
        assert finding.severity is DiagnosticSeverity.ERROR
        assert finding.parameters["reason"] == "ast_too_deep"


def test_retry_loop_stops_when_active_path_is_not_in_trees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "proj"
    _write_scaffold(root)
    untracked = root / "untracked.py"
    calls = 0

    def fake_finalize(
        _root: Path,
        _trees: Any,
        _deps: Any,
        _invalid: Any,
        _invalid_imports: Any,
        _too_deep: Any,
        active: list[tuple[Path | None, int | None]],
    ) -> Any:
        nonlocal calls
        calls += 1
        active[0] = (untracked, 7)
        raise RecursionError("simulated untracked recursion")

    monkeypatch.setattr(scaffold_check_module, "_finalize_declaration_proofs", fake_finalize)

    graph = _project_declaration_proofs(root)

    assert calls == 1
    assert graph.too_deep[untracked] == 7
    assert untracked in graph.blockers


def test_freeform_project_never_returns_clean_when_advisory_check_hits_recursion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "freeform"
    root.mkdir()
    (root / "pyproject.toml").write_text(
        '[project]\nname = "freeform"\nversion = "0.1.0"\n\n[tool.cayu]\nfactory = "app:build_app"\n',
        encoding="utf-8",
    )
    (root / "app.py").write_text(
        "from cayu import AgentSpec, CayuApp\n"
        "from cayu.evals import ScriptedModelProvider\n\n"
        "def build_app():\n"
        "    app = CayuApp(enable_logging=False)\n"
        "    app.register_provider(ScriptedModelProvider([]), default=True)\n"
        '    app.register_agent(AgentSpec(name="agent", model="scripted-model"))\n'
        "    return app\n",
        encoding="utf-8",
    )
    (root / "jobs.py").write_text("X = 1\n", encoding="utf-8")

    real_parse = ast.parse

    def fail_jobs_parse(source: str, filename: str = "<unknown>", *args: Any, **kwargs: Any) -> Any:
        if filename != "source" and source == "X = 1\n":
            raise RecursionError("simulated parser ceiling")
        return real_parse(source, filename, *args, **kwargs)

    monkeypatch.chdir(root)
    with monkeypatch.context() as mp:
        mp.setattr(ast, "parse", fail_jobs_parse)
        source_diags = check_declared_scaffold_source(root, entry_targets=("app:build_app",))
        exit_code = main(["check", "--json"])
        durable = durable_authoring_diagnostics(root, (root / "jobs.py",))
        retry = task_retry_policy_diagnostics(root, (root / "jobs.py",))

    assert len(source_diags) == 1
    assert source_diags[0].code == "SCAFFOLD_MODULE_SOURCE_INVALID"
    assert source_diags[0].path == "jobs.py"
    assert source_diags[0].severity is DiagnosticSeverity.ERROR

    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 1
    assert payload["diagnostics"][0]["code"] == "SCAFFOLD_MODULE_SOURCE_INVALID"
    assert payload["diagnostics"][0]["path"] == "jobs.py"

    assert [d.code for d in durable] == ["SCAFFOLD_MODULE_SOURCE_INVALID"]
    assert durable[0].path == "jobs.py"
    assert [d.code for d in retry] == ["SCAFFOLD_MODULE_SOURCE_INVALID"]
    assert retry[0].path == "jobs.py"


def test_key_review_scan_surfaces_blocking_refusal_instead_of_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cayu import CayuApp

    root = tmp_path / "proj"
    (root / "helpers").mkdir(parents=True)
    (root / "helpers" / "review_helper.py").write_text(
        "from cayu.approvals import ToolArgumentReview\nX = 1\n",
        encoding="utf-8",
    )

    real_parse = ast.parse

    def fail_parse(source: str, filename: str = "<unknown>", *args: Any, **kwargs: Any) -> Any:
        if filename != "source" and "ToolArgumentReview" in source:
            raise RecursionError("simulated review scan recursion")
        return real_parse(source, filename, *args, **kwargs)

    app = CayuApp(enable_logging=False)
    app._public_authority_alias_codec = None

    with monkeypatch.context() as mp:
        mp.setattr(ast, "parse", fail_parse)
        found, unreadable = tool_argument_review_check(root)
        findings = _key_findings(root, app, lent_memory_key=False, deploy=False)

    assert found is None
    assert unreadable == ("helpers/review_helper.py",)
    assert len(findings) == 1
    assert findings[0].code == "SCAFFOLD_MODULE_SOURCE_INVALID"
    assert findings[0].severity is DiagnosticSeverity.ERROR
    assert findings[0].path == "helpers/review_helper.py"


def test_worker_command_wake_and_cloud_init_surface_blocking_refusal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text(
        '[project]\nname = "keeper-worker"\nversion = "0.1.0"\n\n'
        '[tool.cayu]\nfactory = "app:build_app"\n\n'
        '[tool.cayu.workers]\nkeeper = "worker:run"\n',
        encoding="utf-8",
    )
    (root / "worker.py").write_text(
        "def run():\n    run_task_worker(reconcile_abandoned_after_s=120)\n",
        encoding="utf-8",
    )

    init_root = tmp_path / "worker_only"
    init_root.mkdir()
    (init_root / "pyproject.toml").write_text(
        '[project]\nname = "keeper-worker"\nversion = "0.1.0"\n\n'
        '[tool.cayu.workers]\nkeeper = "worker:run"\n',
        encoding="utf-8",
    )
    (init_root / "worker.py").write_text(
        "def run():\n    run_task_worker(reconcile_abandoned_after_s=120)\n",
        encoding="utf-8",
    )

    real_parse = ast.parse

    def fail_parse(source: str, filename: str = "<unknown>", *args: Any, **kwargs: Any) -> Any:
        if filename != "source" and "reconcile_abandoned_after_s" in source:
            raise RecursionError("simulated parser exhaustion")
        return real_parse(source, filename, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(ast, "parse", fail_parse)
        cmd_findings = worker_command_findings(root, "cayu worker keeper --processes 2", {})
        deploy = run_cloud_deploy_check(
            root,
            serves_web=False,
            web_command=None,
            boot_service=False,
            worker_command="cayu worker keeper --processes 2",
            worker_environment={},
        )
        # Even for --processes 1 (where worker_command_findings skips parsing) and --until-idle,
        # worker_wake_findings must refuse with a blocking error naming worker.py.
        wake_plain = worker_wake_findings(root, "cayu worker keeper --processes 1")
        wake_idle = worker_wake_findings(root, "cayu worker keeper --until-idle")
        with pytest.raises(CloudApiError) as init_exc:
            initialize_project(init_root)

    for group in (cmd_findings, wake_plain, wake_idle):
        assert len(group) == 1
        assert group[0].code == "SCAFFOLD_MODULE_SOURCE_INVALID"
        assert group[0].severity is DiagnosticSeverity.ERROR
        assert group[0].path == "worker.py"
        assert group[0].parameters == {"reason": "ast_too_deep", "error_type": "RecursionError"}
        assert "could not analyze worker.py" in group[0].message

    assert deploy.status == "failed"
    assert [item.code for item in deploy.blocking] == ["SCAFFOLD_MODULE_SOURCE_INVALID"]
    assert "could not analyze worker.py" in str(init_exc.value)


def test_generate_commands_and_constant_branches_surface_refusal_naming_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    root = tmp_path / "proj"
    _write_scaffold(root, preset="service")

    real_parse = ast.parse

    def fail_parse(source: str, filename: str = "<unknown>", *args: Any, **kwargs: Any) -> Any:
        if filename == "source":
            return real_parse(source, filename, *args, **kwargs)
        raise RecursionError("simulated parser exhaustion")

    monkeypatch.chdir(root)
    with monkeypatch.context() as mp:
        mp.setattr(ast, "parse", fail_parse)
        plan = plan_service_context()
        exit_code = main(["generate", "service-context", "--dry-run", "--json"])
        preset_plan = plan_preset_conversion(preset="agent")
        contract_present = _service_context_contract_present("def build_service(): pass\n")

        with pytest.raises(ValueError, match="could not analyze app.py"):
            _inspect_registered_agents(root, "x = 1\n", source_path="app.py")
        with pytest.raises(ValueError, match="could not analyze app.py"):
            _coding_app_wiring_precondition(root)
        with pytest.raises(ValueError, match="could not analyze generated region"):
            _parse_region_statements("x = 1\n")
        with pytest.raises(ValueError, match="could not analyze generated statement"):
            _statement_key("x = 1\n")
        with pytest.raises(ConstantBranchError, match="RecursionError"):
            simplify_constant_branches("x = 1\n")

    assert plan.status == "manual_action_required"
    assert plan.conflicts[0]["path"] == "service.py"
    assert "could not analyze service.py" in plan.conflicts[0]["reason"]

    payload = json.loads(capsys.readouterr().out)
    assert exit_code == 1
    assert payload["status"] == "manual_action_required"
    assert "could not analyze service.py" in payload["conflicts"][0]["reason"]

    assert preset_plan.status == "manual_action_required"
    assert preset_plan.conflicts[0]["path"] == "agents/agent.py"
    assert "could not analyze agents/agent.py" in preset_plan.conflicts[0]["reason"]
    assert contract_present is False


def test_generate_slice_reports_agent_module_on_walk_recursion_in_coding_and_agent_scaffolds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    for preset in ("coding", "agent"):
        root = tmp_path / f"proj_{preset}"
        _write_scaffold(root, preset=preset)
        agent_file = root / "agents" / "agent.py"
        agent_file.write_text(
            agent_file.read_text(encoding="utf-8") + "\nDEEP = " + " + ".join(["1"] * 800) + "\n",
            encoding="utf-8",
        )
        monkeypatch.chdir(root)
        exit_code = main(
            [
                "generate",
                "slice",
                "billing",
                "--tool",
                "lookup",
                "--effect",
                "none",
                "--dry-run",
                "--json",
            ]
        )
        payload = json.loads(capsys.readouterr().out)
        assert exit_code == 2
        assert payload["error"]["code"] == "GENERATOR_PLAN_FAILED"
        assert "agents/agent.py" in payload["error"]["message"]
        assert "(RecursionError)" in payload["error"]["message"]


def test_coding_registration_helper_raises_on_recursion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "coding_proj"
    _write_scaffold(root, preset="coding")
    real_parse = ast.parse

    def fail_parse(source: str, filename: str = "<unknown>", *args: Any, **kwargs: Any) -> Any:
        if filename.endswith("agents/registration.py"):
            raise RecursionError("simulated registration recursion")
        return real_parse(source, filename, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(ast, "parse", fail_parse)
        with pytest.raises(ValueError, match="could not analyze agents/registration.py"):
            _coding_registration_helper_is_canonical(root)


def test_long_sum_of_helper_calls_refuses_quickly_without_hang(tmp_path: Path) -> None:
    root = tmp_path / "proj"
    _write_scaffold(root)
    (root / "tools" / "many_calls.py").write_text(
        "def part():\n    return 1\n\nX = " + " + ".join(["part()"] * 1500) + "\n",
        encoding="utf-8",
    )

    diagnostics = check_declared_scaffold_source(root)

    assert len(diagnostics) == 1
    assert diagnostics[0].code == "SCAFFOLD_MODULE_SOURCE_INVALID"
    assert diagnostics[0].path == "tools/many_calls.py"
    assert diagnostics[0].parameters["reason"] == "ast_too_deep"

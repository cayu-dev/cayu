from __future__ import annotations

import json

import pytest
from tests.cli.test_scaffold_capabilities import close_constructed_sqlite_stores  # noqa: F401

from cayu.cli import main


@pytest.mark.parametrize("approvals", [False, True])
def test_generated_starter_accepts_effective_composite_coverage(
    tmp_path, monkeypatch, capsys, approvals
):
    args = ["new", "profile", "--dir", str(tmp_path)]
    if not approvals:
        args += ["--without", "approvals"]
    assert main(args) == 0
    capsys.readouterr()
    project = tmp_path / "profile"
    policy = project / "policies/tools.py"
    source = policy.read_text()
    downstream = (
        'AlwaysRequireApprovalToolPolicy(tools=("remember_knowledge",))'
        if approvals
        else 'StaticToolPolicy(deny=("remember_knowledge",))'
    )
    policy.write_text(
        source
        + "\nfrom cayu.tools import GuardedToolPolicy, RequiredArguments, AlwaysRequireApprovalToolPolicy\n"
        "\ndef build_tool_policy(external_tool_names):\n"
        '    return GuardedToolPolicy(guards=(RequiredArguments({"ask_user": ("question",)}),), '
        f"then={downstream})\n"
    )
    monkeypatch.chdir(project)
    assert main(["inspect", "--json"]) == 0
    manifest = json.loads(capsys.readouterr().out)
    proposal = next(
        tool for tool in manifest["agents"][0]["tools"] if tool["name"] == "remember_knowledge"
    )
    assert proposal["policy_coverage"] == ("approval_required" if approvals else "denied")
    assert proposal["parameter_policy_decision"] is None
    # A new project asks for whole-Agent editing, so a tool the owner makes pause also
    # needs a mandatory control.
    expected = ["MANDATORY_CONTROL_UNDECLARED"] if approvals else []
    assert main(["check", "--fail-on", "warning", "--json"]) == int(approvals)
    diagnostics = json.loads(capsys.readouterr().out)["diagnostics"]
    assert [item["code"] for item in diagnostics] == expected


def test_inspect_retains_manifest_when_a_capability_drifts(tmp_path, monkeypatch, capsys):
    assert main(["new", "profile", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "profile"
    registration = project / "tools/registration.py"
    source = registration.read_text()
    assert source.count("    tools.append(UserInputTool())\n") == 1
    registration.write_text(source.replace("    tools.append(UserInputTool())\n", ""))
    monkeypatch.chdir(project)
    assert main(["inspect", "--json", "--tool", "remember_knowledge"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["error"]["code"] == "SCAFFOLD_CAPABILITY_DRIFT"
    assert report["manifest"]["fingerprint"]
    assert report["manifest"]["agents"]
    assert report["manifest"]["providers"] == []
    assert [tool["name"] for agent in report["manifest"]["agents"] for tool in agent["tools"]] == [
        "remember_knowledge"
    ]
    assert any(d["parameters"]["capability"] == "human-input" for d in report["diagnostics"])


def test_a_custom_policy_behind_a_guard_is_reported_once_without_drift(
    tmp_path, monkeypatch, capsys
):
    assert main(["new", "profile", "--dir", str(tmp_path)]) == 0
    capsys.readouterr()
    project = tmp_path / "profile"
    policy = project / "policies/tools.py"
    policy.write_text(
        policy.read_text()
        + "\nfrom cayu.tools import GuardedToolPolicy, ToolPolicy, ToolPolicyResult\n"
        "\ndef build_tool_policy(external_tool_names):\n"
        "    class MergeModes(ToolPolicy):\n"
        "        async def authorize(self, request):\n"
        '            return ToolPolicyResult(decision="require_approval")\n'
        "\n"
        "    return GuardedToolPolicy(guards=(), then=MergeModes())\n"
    )
    monkeypatch.chdir(project)
    main(["check", "--json"])
    diagnostics = json.loads(capsys.readouterr().out)["diagnostics"]
    codes = [d["code"] for d in diagnostics]
    assert codes.count("EXTERNAL_TOOL_COVERAGE_UNKNOWN") == 1
    assert "SCAFFOLD_CAPABILITY_DRIFT" not in codes
    [finding] = [d for d in diagnostics if d["code"] == "EXTERNAL_TOOL_COVERAGE_UNKNOWN"]
    assert finding["parameters"]["policy"].endswith("MergeModes")

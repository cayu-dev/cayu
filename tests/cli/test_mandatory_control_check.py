"""`cayu check` compares the declared mandatory controls with the application's policies."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from cayu.cli import main

_PYPROJECT = """[project]
name = "example"
version = "0.1.0"

[tool.cayu]
factory = "app:build_app"

[tool.cayu.improvement]
objectives = "cayu-objectives.toml"
eval_targets = ["evals.agent:build_eval"]
"""

_OBJECTIVES = """schema_version = 1
sampled_review_rate_bps = 500

[[correctness_floor]]
suite_id = "agent-output"
"""

_APP = """from cayu import AgentSpec, CayuApp
from cayu.approvals import (
    InMemoryToolAuthorizationGrantStore,
    ToolAuthorizationGrantPolicy,
)
from cayu.evals.testing import ScriptedModelProvider
from cayu.tools import (
    AllowAllToolPolicy,
    AllowlistRule,
    AlwaysRequireApprovalToolPolicy,
    ApprovalFloorToolPolicy,
    DenyPatternRule,
    EveryCallRule,
    GuardedToolPolicy,
    ParameterConstrainedToolPolicy,
    RequiredFieldRule,
    StaticToolPolicy,
    Tool,
    ToolEffect,
    ToolPolicy,
    ToolPolicyDecision,
    ToolPolicyResult,
    ToolPolicyRouter,
    ToolResult,
    ToolSpec,
)


class Custom(ToolPolicy):
    async def authorize(self, request):
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)


class Guard:
    async def check(self, request):
        return None


class Send(Tool):
    spec = ToolSpec(
        name="send_update",
        description="Send a status update.",
        effect=ToolEffect.{effect},
        input_schema={{
            "type": "object",
            "properties": {{"text": {{"type": "string", "maxLength": 200}}}},
            "required": ["text"],
            "additionalProperties": False,
        }},
        max_terminal_payload_bytes=64 * 1024,
    )

    async def run(self, ctx, args):
        return ToolResult(content="Sent.")


def build_app():
    app = CayuApp(enable_logging=False)
    app.register_provider(ScriptedModelProvider([]), default=True)
    app.register_agent(
        AgentSpec(name="updates", model="scripted"), tools=[Send()], tool_policy={policy}
    )
    return app
"""

_ASKS = "AlwaysRequireApprovalToolPolicy(tools=['send_update'])"
_ALLOWS = "StaticToolPolicy(allow=['send_update'])"
_CONDITIONAL = (
    "ParameterConstrainedToolPolicy({'send_update': (RequiredFieldRule('text'),)}, "
    "decision=ToolPolicyDecision.REQUIRE_APPROVAL)"
)
_GRANTS = (
    "ToolAuthorizationGrantPolicy(policy_id='updates', "
    "store=InMemoryToolAuthorizationGrantStore(), grantable={'send_update': 'tool_call'}, "
    f"then={_ASKS})"
)
_LIMITED = (
    "ParameterConstrainedToolPolicy({'send_update': (AllowlistRule('text', values=['hi']),)}, "
    "decision=ToolPolicyDecision.REQUIRE_APPROVAL, approval_gate='over-limit')"
)
_NO_TEXT_LEFT = _LIMITED.replace(
    "AllowlistRule('text', values=['hi'])",
    "RequiredFieldRule('text'), DenyPatternRule('text', patterns=['.*'])",
)
_NO_TEXT_FOUND = _NO_TEXT_LEFT.replace(".*", "^(?!Status:)")
# Text that breaks the pattern is denied by the other rule first, so no call reaches the gate.
_NO_TEXT_ASKS = _NO_TEXT_LEFT.replace("'.*'", "r'^\\s*$'")
_OWN_GUARD = f"GuardedToolPolicy(guards=[Guard()], then={_ASKS})"
_REMEMBERED = _GRANTS.replace(_ASKS, _LIMITED)
_REMEMBERED_CONTROL = _REMEMBERED.replace(
    "then=",
    "mandatory_controls=[{'tool_name': 'send_update', 'approval_gate': 'over-limit'}], then=",
)
# Remembered approvals as ``cayu new`` generates them, with a control on the generated gate.
_EVERY_CALL = _REMEMBERED_CONTROL.replace("AllowlistRule('text', values=['hi'])", "EveryCallRule()")
_FLOORED_CUSTOM = "ApprovalFloorToolPolicy({'send_update': 'Sends mail.'}, Custom())"
_CONTROL = '[[mandatory_controls]]\ntool_name = "send_update"\n'
_GATED = _CONTROL + 'approval_gate = "over-limit"\n'
_WHOLE = '[mutable_surfaces]\nscope = "whole_agent"\n'
_RESTRICTED = '[mutable_surfaces]\nscope = "restricted"\nbody_paths = ["prompts"]\n'


def _findings(
    root: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    policy: str,
    declared: str,
    *,
    effect: str = "NONE",
) -> list[dict[str, Any]]:
    (root / "pyproject.toml").write_text(_PYPROJECT, encoding="utf-8")
    (root / "app.py").write_text(_APP.format(policy=policy, effect=effect), encoding="utf-8")
    (root / "cayu-objectives.toml").write_text(_OBJECTIVES + "\n" + declared, encoding="utf-8")
    monkeypatch.chdir(root)
    main(["check", "--json"])
    report = json.loads(capsys.readouterr().out)
    # The application loaded, so an empty result means the check found nothing.
    assert report["manifest_fingerprint"]
    assert not any("LOAD" in str(item["code"]) for item in report["diagnostics"])
    return [
        item for item in report["diagnostics"] if str(item["code"]).startswith("MANDATORY_CONTROL")
    ]


@pytest.mark.parametrize(
    ("policy", "declared", "expected"),
    (
        # A declared control whose tool a person always decides, or that never runs.
        (_ASKS, _CONTROL, []),
        ("StaticToolPolicy(deny=['send_update'])", _CONTROL, []),
        (_FLOORED_CUSTOM, _CONTROL, []),
        (_EVERY_CALL, _CONTROL, []),
        (_ASKS, _GATED, []),
        # One that can run without a person.
        (_ALLOWS, _CONTROL, [("MANDATORY_CONTROL_NOT_GATED", "warning")]),
        (_CONDITIONAL, _CONTROL, [("MANDATORY_CONTROL_NOT_GATED", "warning")]),
        (_GRANTS, _CONTROL, [("MANDATORY_CONTROL_NOT_GATED", "warning")]),
        # What a policy of the project's own decides.
        ("Custom()", _CONTROL, [("MANDATORY_CONTROL_UNVERIFIED", "info")]),
        ("Custom()", _GATED, [("MANDATORY_CONTROL_UNVERIFIED", "info")]),
        # Rules that together leave no call, or none that can be found, without a person.
        (_NO_TEXT_LEFT, _CONTROL, []),
        (_NO_TEXT_FOUND, _CONTROL, [("MANDATORY_CONTROL_UNVERIFIED", "info")]),
        (_NO_TEXT_FOUND, _GATED, []),
        (_NO_TEXT_FOUND, _WHOLE, []),
        # A gate that no call was found to reach.
        (_NO_TEXT_ASKS, _GATED, [("MANDATORY_CONTROL_UNVERIFIED", "info")]),
        # The project's own guard may deny any call, and what it lets through still waits.
        (_OWN_GUARD, _CONTROL, []),
        (
            _OWN_GUARD.replace(_ASKS, _ALLOWS),
            _CONTROL,
            [("MANDATORY_CONTROL_NOT_GATED", "warning")],
        ),
        (_OWN_GUARD.replace(_ASKS, _LIMITED), _GATED, [("MANDATORY_CONTROL_UNVERIFIED", "info")]),
        # A gate where calls ask, and ones where none does or a remembered approval can answer.
        (_LIMITED, _GATED, []),
        (
            _LIMITED.replace("over-limit", "big"),
            _GATED,
            [("MANDATORY_CONTROL_NOT_GATED", "warning")],
        ),
        (_CONDITIONAL, _GATED, [("MANDATORY_CONTROL_NOT_GATED", "warning")]),
        (_ALLOWS, _GATED, [("MANDATORY_CONTROL_NOT_GATED", "warning")]),
        (_REMEMBERED, _GATED, [("MANDATORY_CONTROL_NOT_GATED", "warning")]),
        (_REMEMBERED_CONTROL, _GATED, []),
        (_REMEMBERED_CONTROL, _CONTROL, [("MANDATORY_CONTROL_NOT_GATED", "warning")]),
        # A pausing tool that whole-Agent editing could change.
        (_ASKS, _WHOLE, [("MANDATORY_CONTROL_UNDECLARED", "warning")]),
        (_FLOORED_CUSTOM, _WHOLE, [("MANDATORY_CONTROL_UNDECLARED", "warning")]),
        (_EVERY_CALL, _WHOLE, [("MANDATORY_CONTROL_UNDECLARED", "warning")]),
        (_ASKS, _CONTROL + _WHOLE, []),
        (_ASKS, _RESTRICTED, []),
        (_ASKS, "", []),
        (_ALLOWS, _WHOLE, []),
        (_CONDITIONAL, _WHOLE, []),
        (_GRANTS, _WHOLE, []),
    ),
)
def test_controls_are_compared_with_the_tool_policies(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    policy: str,
    declared: str,
    expected: list[tuple[str, str]],
) -> None:
    findings = _findings(tmp_path, capsys, monkeypatch, policy, declared)
    assert [(item["code"], item["severity"]) for item in findings] == expected
    for item in findings:
        assert item["subject"] == "tool:updates/send_update"
        assert "send_update" in str(item["message"]) and "updates" in str(item["message"])
        anchor = str(item["documentation_anchor"]).split("#")[1]
        capsys.readouterr()
        assert main(["guide", f"diagnostics#{anchor}"]) == 0
        assert str(item["code"]) in capsys.readouterr().out


def test_undeclared_control_guidance_keeps_whole_agent_editing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    [warning] = _findings(tmp_path, capsys, monkeypatch, _ASKS, _WHOLE)
    assert warning["code"] == "MANDATORY_CONTROL_UNDECLARED"
    assert 'tool_name = "send_update"' in warning["hint"]
    assert 'scope = "whole_agent"' in warning["hint"]
    assert "restricted" not in warning["hint"]

    assert main(["guide", "diagnostics#mandatory-control-undeclared"]) == 0
    guide = capsys.readouterr().out
    example = guide.split("```toml\n", 1)[1].split("```", 1)[0]
    assert example == _CONTROL
    assert _findings(tmp_path, capsys, monkeypatch, _ASKS, _WHOLE + example) == []


def test_a_control_on_an_unregistered_tool_is_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    declared = _CONTROL.replace("send_update", "send_updates") + 'approval_gate = "over-limit"\n'
    [finding] = _findings(tmp_path, capsys, monkeypatch, _ASKS, declared)
    assert finding["code"] == "MANDATORY_CONTROL_TOOL_MISSING"
    assert finding["severity"] == "warning"
    assert "'send_updates'" in str(finding["message"])


@pytest.mark.parametrize("gate", ("", 'approval_gate = "over-limit"\n'))
def test_an_external_tool_under_a_custom_policy_is_reported_once(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    gate: str,
) -> None:
    assert not _findings(
        tmp_path, capsys, monkeypatch, "Custom()", _CONTROL + gate, effect="EXTERNAL"
    )
    main(["check", "--json"])
    codes = [item["code"] for item in json.loads(capsys.readouterr().out)["diagnostics"]]
    assert codes.count("EXTERNAL_TOOL_COVERAGE_UNKNOWN") == 1


def test_an_invalid_declaration_is_left_to_objectives_validate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert not _findings(tmp_path, capsys, monkeypatch, _ALLOWS, _CONTROL + "unknown = 1\n")


def test_a_nested_application_is_not_held_to_the_enclosing_projects_controls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _findings(tmp_path, capsys, monkeypatch, _ALLOWS, _CONTROL)
    nested = tmp_path / "service"
    nested.mkdir()
    pyproject = _PYPROJECT.split("[tool.cayu.improvement]")[0]
    (nested / "pyproject.toml").write_text(pyproject, encoding="utf-8")
    (nested / "app.py").write_text(_APP.format(policy=_ALLOWS, effect="NONE"), encoding="utf-8")
    monkeypatch.chdir(nested)
    main(["check", "--json"])
    report = json.loads(capsys.readouterr().out)
    assert report["manifest_fingerprint"]
    assert not [item for item in report["diagnostics"] if "MANDATORY" in item["code"]]


def test_an_unverified_control_names_the_deciding_policy_and_each_gate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    routed = "ToolPolicyRouter({'send_update': Custom()}, default=AllowAllToolPolicy())"
    [finding] = _findings(tmp_path, capsys, monkeypatch, routed, _CONTROL)
    assert "Custom decides it" in str(finding["message"])

    [finding] = _findings(tmp_path, capsys, monkeypatch, _NO_TEXT_FOUND, _CONTROL)
    assert "no call was found that they do" in str(finding["message"])

    other = _GATED.replace("over-limit", "outside-hours")
    findings = _findings(tmp_path, capsys, monkeypatch, routed, _GATED + other)
    assert [item["code"] for item in findings] == ["MANDATORY_CONTROL_UNVERIFIED"] * 2
    assert {item["parameters"]["approval_gate"] for item in findings} == {
        "over-limit",
        "outside-hours",
    }


def test_the_message_says_whether_no_call_asks_or_a_remembered_approval_can_answer(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    [absent] = _findings(tmp_path, capsys, monkeypatch, _ALLOWS, _GATED)
    assert "No call of agent 'updates' asks a person at gate 'over-limit'" in str(absent["message"])
    assert "Correct approval_gate" in str(absent["hint"])
    [remembered] = _findings(tmp_path, capsys, monkeypatch, _REMEMBERED, _GATED)
    assert "a remembered approval can answer them" in str(remembered["message"])
    assert "a mandatory control on 'send_update'" in str(remembered["hint"])


def test_a_misnamed_gate_is_reported_only_when_every_agent_can_be_read(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    other = _GATED.replace("over-limit", "outside-hours")
    [finding] = _findings(tmp_path, capsys, monkeypatch, _LIMITED, other)
    assert finding["code"] == "MANDATORY_CONTROL_NOT_GATED"
    assert "asks at 'over-limit'" in str(finding["message"])

    second = (
        f"{_LIMITED}\n    )\n    app.register_agent(\n"
        "        AgentSpec(name='other', model='scripted'), tools=[Send()], tool_policy=Custom()"
    )
    findings = _findings(tmp_path, capsys, monkeypatch, second, other)
    assert [(item["code"], item["severity"]) for item in findings] == [
        ("MANDATORY_CONTROL_UNVERIFIED", "info")
    ] * 2


@pytest.mark.parametrize("declared", ("", _CONTROL))
def test_objectives_validate_says_that_it_does_not_check_gating(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    declared: str,
) -> None:
    _findings(tmp_path, capsys, monkeypatch, _ALLOWS, declared + _RESTRICTED)
    main(["objectives", "validate"])
    output = capsys.readouterr().out
    assert "improvement declaration" in output
    assert ("`cayu check` compares them" in output) is bool(declared)

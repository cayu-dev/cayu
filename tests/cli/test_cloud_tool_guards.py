"""`cayu cloud organizations tool-guards` over Cloud's tool guard routes."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import httpx
from tests.cli.test_cloud_features import cloud as _cloud

from cayu.cli import main

if TYPE_CHECKING:
    import pytest

cloud = _cloud

_GUARDS = "/v1/organization/tool-guards"
_EXEMPTIONS = f"{_GUARDS}/exemptions"
_AGENTS = "/v1/applications?lifecycle=all"


def _settings(*, external: bool = False, untrusted: bool = False, required: bool = False):
    return {
        "organization": {
            "external_tools_guarded": external,
            "untrusted_sources_tainted": untrusted,
            "set_by": "user:ada",
            "set_at": "2026-12-03T12:00:00+00:00",
        },
        "install": {"required": ["external_tools_guarded"] if required else []},
        "effective": {
            "external_tools_guarded": {
                "on": external or required,
                "set_by": "operator" if required else ("organization_admin" if external else None),
            },
            "untrusted_sources_tainted": {
                "on": untrusted,
                "set_by": "organization_admin" if untrusted else None,
            },
        },
        "exemptions": [
            {
                "application_id": "example-agent",
                "tool": "send_email",
                "reason": "Sends only to the team.",
                "created_by": "user:ada",
                "created_at": "2026-12-03T12:00:00+00:00",
            }
        ],
    }


def _agents() -> httpx.Response:
    return httpx.Response(200, json={"items": [{"id": "example-agent", "name": "Example"}]})


def _run(arguments: list[str], capsys: pytest.CaptureFixture[str], *, as_json: bool = False):
    code = main(
        ["cloud", "organizations", "tool-guards", *arguments, *(["--json"] if as_json else [])]
    )
    captured = capsys.readouterr()
    return code, (json.loads(captured.out) if as_json else captured.out), captured.err


def test_show_prints_each_guard_who_turned_it_on_and_the_exemptions(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("GET", _GUARDS): httpx.Response(200, json=_settings(required=True))})

    code, out, _ = _run(["show"], capsys)

    assert code == 0
    lines = out.splitlines()
    assert lines[0] == "external_tools_guarded: on (set by the install's operator)"
    assert lines[1] == "untrusted_sources_tainted: off"
    assert "send_email" in out and "Sends only to the team." in out


def test_set_sends_only_the_guard_it_names(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    # The install requires external_tools_guarded; changing the other must not send it.
    fake = cloud(
        {("PUT", _GUARDS): httpx.Response(200, json=_settings(untrusted=True, required=True))}
    )

    code, output, err = _run(["set", "--untrusted-sources-tainted", "on"], capsys, as_json=True)

    assert code == 0, output
    (put,) = [request for request in fake.requests if request.method == "PUT"]
    assert json.loads(put.content) == {"untrusted_sources_tainted": True}
    assert output["operation"] == "organizations.tool_guards.set"
    assert "acting in Organization" in err


def test_a_guard_the_operator_requires_is_refused_with_clouds_words(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    message = (
        "The install's operator requires external_tools_guarded for every Organization, so it "
        "can't be turned off here. (release.admission.requiredToolGuards: the install's "
        "operator sets it)"
    )
    cloud(
        {
            ("GET", _GUARDS): httpx.Response(200, json=_settings(required=True)),
            ("PUT", _GUARDS): httpx.Response(
                409,
                json={"detail": {"code": "tool_guard_required_by_install", "message": message}},
            ),
        }
    )

    code, output, _ = _run(["set", "--external-tools-guarded", "off"], capsys, as_json=True)

    assert code != 0
    assert output["error"]["code"] == "tool_guard_required_by_install"
    assert "install's operator" in output["error"]["message"]


def test_exempt_resolves_the_agent_and_sends_the_reason(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    exemption = _settings()["exemptions"][0]
    fake = cloud(
        {
            ("GET", _AGENTS): _agents(),
            ("POST", _EXEMPTIONS): httpx.Response(201, json=exemption),
        }
    )

    code, out, _ = _run(
        ["exempt", "--application", "Example", "--tool", "send_email", "--reason", "Team only."],
        capsys,
    )

    assert code == 0, out
    post = next(request for request in fake.requests if request.method == "POST")
    assert json.loads(post.content) == {
        "application_id": "example-agent",
        "tool": "send_email",
        "reason": "Team only.",
    }
    assert out.startswith("Exempted send_email of example-agent (by user:ada)")


def test_unexempt_removes_it(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    path = f"{_EXEMPTIONS}/example-agent/send_email"
    cloud({("GET", _AGENTS): _agents(), ("DELETE", path): httpx.Response(204)})
    code, out, _ = _run(
        ["unexempt", "--application", "example-agent", "--tool", "send_email"], capsys
    )
    assert code == 0
    assert out.strip() == "Removed the exemption of send_email of example-agent."


def test_unexempt_without_an_exemption_keeps_clouds_code(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    path = f"{_EXEMPTIONS}/example-agent/send_email"
    cloud(
        {
            ("GET", _AGENTS): _agents(),
            ("DELETE", path): httpx.Response(
                404, json={"detail": {"code": "exemption_not_found", "message": "None."}}
            ),
        }
    )
    code, output, _ = _run(
        ["unexempt", "--application", "example-agent", "--tool", "send_email"],
        capsys,
        as_json=True,
    )
    assert code != 0
    assert output["error"]["code"] == "exemption_not_found"


def test_dry_run_names_each_refusing_tool_and_each_unchecked_guard(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    answer = {
        "parts": {"external_tools_guarded": "organization_admin"},
        "agents": [
            {
                "application_id": "example-agent",
                "name": "Example",
                "release": "dep_1",
                "outcome": "refused",
                "findings": [
                    {
                        "part": "external_tools_guarded",
                        "code": "EXTERNAL_TOOL_UNGUARDED",
                        "agent": "clerk",
                        "tool": "send_email",
                        "exempted_by": None,
                    }
                ],
                "unchecked": [],
                "warnings": [],
            },
            {
                "application_id": "example-notes",
                "name": "Notes",
                "release": "dep_3",
                "outcome": "admitted_unchecked",
                "findings": [],
                "unchecked": [
                    {
                        "part": "external_tools_guarded",
                        "reason": "The project didn't load with the image's environment.",
                    }
                ],
                "warnings": ["Admitted without checking the tool guard external_tools_guarded"],
            },
            {
                "application_id": "example-reports",
                "name": "Reports",
                "release": "dep_2",
                "outcome": "not_checked",
            },
        ],
        "unchecked": ["example-notes"],
    }
    fake = cloud(
        {
            (
                "GET",
                f"{_GUARDS}/dry-run?external_tools_guarded=true",
            ): httpx.Response(200, json=answer)
        }
    )

    code, out, _ = _run(["dry-run", "--external-tools-guarded", "on"], capsys)

    assert code == 0, out
    assert [request.method for request in fake.requests] == ["GET"]
    assert out.splitlines() == [
        "With external_tools_guarded on:",
        "  Example (dep_1): refused",
        "    external_tools_guarded: tool send_email of agent clerk (EXTERNAL_TOOL_UNGUARDED)",
        "  Notes (dep_3): admitted unchecked",
        "    external_tools_guarded not checked: "
        "The project didn't load with the image's environment.",
        "  Reports (dep_2): not checked",
    ]


def test_an_older_cloud_says_it_has_no_tool_guards(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({})
    code, output, _ = _run(["show"], capsys, as_json=True)
    assert code != 0
    assert output["error"]["category"] == "tool_guards_unsupported"


def test_set_needs_a_guard(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({("GET", _GUARDS): httpx.Response(200, json=_settings())})
    code, output, _ = _run(["set"], capsys, as_json=True)
    assert code != 0
    assert "--external-tools-guarded" in output["error"]["message"]


def test_an_exemption_is_checked_against_the_agents_recorded_home() -> None:
    from cayu.cli.cloud import _CHANGING_COMMANDS

    assert {
        action: _CHANGING_COMMANDS[("organizations", "tool-guards", action)]
        for action in ("set", "exempt", "unexempt")
    } == {"set": "organization", "exempt": "agent", "unexempt": "agent"}

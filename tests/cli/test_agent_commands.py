"""`--organization` on the commands outside `cayu cloud` that take `--application`."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from pathlib import Path

import pytest

from cayu.cli import _build_parser, main
from cayu.cli import cloud as cloud_cli
from cayu.cli._agent_commands import acting_as_named, agent_command
from cayu.cli._cloud_auth import CloudAuthError
from cayu.cli._cloud_task_health import fenced_tasks_warning
from cayu.cli._session_remote import _follow_up

_ON_CLOUD = ["cayu", "session", "show", "a b", "--application", "help-desk"]


def _named(organization: str | None) -> argparse.Namespace:
    return argparse.Namespace(cloud_organization=organization)


def _commands(
    parser: argparse.ArgumentParser, path: tuple[str, ...] = ()
) -> Iterator[tuple[tuple[str, ...], argparse.ArgumentParser]]:
    yield path, parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, command in action.choices.items():
                yield from _commands(command, (*path, name))


def test_every_command_that_takes_an_agent_takes_its_organization() -> None:
    taking = [
        (path, command)
        for path, command in _commands(_build_parser())
        if path[:1] != ("cloud",) and "--application" in command._option_string_actions
    ]

    assert {path[0] for path, _ in taking} >= {"session", "inbox", "task", "knowledge", "eval"}
    for path, command in taking:
        assert "--organization" in command._option_string_actions, path


@pytest.mark.parametrize(
    "command",
    [
        ["artifact", "list"],
        ["diagnostics", "requests"],
        ["diagnostics", "system"],
        ["doctor", "--model", "example"],
        ["environment", "list"],
        ["eval", "suites", "list"],
        ["grants", "list"],
        ["inbox", "list"],
        ["knowledge", "flags", "list"],
        ["knowledge", "list"],
        ["preauthorizations", "list", "--task", "task-1"],
        ["providers", "check", "example"],
        ["session", "list"],
        ["session", "send", "session-1", "--message", "Hello"],
        ["task", "list"],
        ["task", "series", "list"],
        [
            *("usage", "counts"),
            *("--since", "2026-12-01T00:00:00Z", "--until", "2026-12-02T00:00:00Z"),
        ],
    ],
)
def test_each_command_signs_in_where_the_option_says(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], command: list[str]
) -> None:
    signed_in: list[object] = []

    def refuse(*_args: object, organization: str | None = None, **_kwargs: object) -> object:
        signed_in.append(organization)
        raise CloudAuthError("login_required", "Sign in first.")

    monkeypatch.setattr(cloud_cli, "_cloud_client", refuse)
    monkeypatch.setenv("CAYU_CLOUD_ORGANIZATION", "org_variable")

    assert main([*command, "--application", "help-desk", "--organization", "org_named"]) != 0
    assert main([*command, "--application", "help-desk"]) != 0

    assert "Sign in first." in "".join(capsys.readouterr())
    # The option wins over the variable, and names it for its own command only.
    assert signed_in == ["org_named", "org_variable"]


def test_an_organization_without_an_agent_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["session", "list", "--organization", "org_named"])

    assert raised.value.code == 2
    assert "--organization applies only with --application" in capsys.readouterr().err


def test_a_malformed_organization_is_refused(capsys: pytest.CaptureFixture[str]) -> None:
    named = ["--application", "help-desk", "--organization", "not an id"]

    assert main(["session", "list", *named]) == 1
    assert "--organization must be an Organization id" in "".join(capsys.readouterr())


def test_a_printed_command_names_the_organization(monkeypatch: pytest.MonkeyPatch) -> None:
    plain = "cayu session show 'a b' --application help-desk"
    assert agent_command(_ON_CLOUD) == plain

    monkeypatch.setenv("CAYU_CLOUD_ORGANIZATION", "org_variable")
    assert agent_command(_ON_CLOUD) == f"{plain} --organization org_variable"
    with acting_as_named(_named("org_named")):
        assert agent_command(_ON_CLOUD) == f"{plain} --organization org_named"
        # A local store or server has no Organization, and `cayu cloud` names it itself.
        assert agent_command(_ON_CLOUD[:4]) == "cayu session show 'a b'"
        of_cloud = ["cayu", "cloud", "--organization", "org_named", "eval", "--application", "a"]
        assert agent_command(of_cloud).count("--organization") == 1


@pytest.mark.parametrize("kind", ["inbox", "transcript", "show"])
def test_a_session_follow_up_stays_in_the_organization(kind: str) -> None:
    args = argparse.Namespace(application="help-desk", context=None)

    with acting_as_named(_named("org_named")):
        follow_up = _follow_up(args, kind, "session-1")

    assert follow_up.endswith("--application help-desk --organization org_named")


def test_the_fenced_tasks_warning_names_the_organization_the_command_named() -> None:
    service = {"task_health": {"fenced_after_worker_loss": 1, "complete": True}}

    warning = fenced_tasks_warning(
        service, "invoices", organization="org_named", context=Path("my ctx.json")
    )

    assert warning is not None
    options = "--application invoices --context 'my ctx.json' --organization org_named"
    assert f"`cayu task fenced {options}`" in warning

"""The commands `cayu` prints act in the Organization the command that printed them did."""

from __future__ import annotations

import argparse

import pytest

from cayu.cli._agent_commands import agent_command
from cayu.cli._cloud_task_health import fenced_tasks_warning
from cayu.cli._session_remote import _follow_up

_SHOW = ["cayu", "session", "show", "a b"]


def test_a_command_for_a_cloud_agent_repeats_the_organization_variable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    on_cloud = [*_SHOW, "--application", "help-desk"]
    assert agent_command(on_cloud) == "cayu session show 'a b' --application help-desk"

    monkeypatch.setenv("CAYU_CLOUD_ORGANIZATION", "org_demo")
    assert agent_command(on_cloud) == (
        "CAYU_CLOUD_ORGANIZATION=org_demo cayu session show 'a b' --application help-desk"
    )
    # A local store or server has no Organization, and `cayu cloud` names it by its option.
    assert agent_command(_SHOW) == "cayu session show 'a b'"
    of_cloud = ["cayu", "cloud", "--organization", "org_demo", "eval", "--application", "help-desk"]
    assert agent_command(of_cloud).startswith("cayu cloud ")


@pytest.mark.parametrize("kind", ["inbox", "transcript", "show"])
def test_a_session_follow_up_stays_in_the_organization(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    monkeypatch.setenv("CAYU_CLOUD_ORGANIZATION", "org_demo")
    args = argparse.Namespace(application="help-desk", context=None)

    assert _follow_up(args, kind, "session-1").startswith("CAYU_CLOUD_ORGANIZATION=org_demo cayu ")


def test_the_fenced_tasks_warning_names_the_organization_the_command_named() -> None:
    service = {"task_health": {"fenced_after_worker_loss": 1, "complete": True}}

    warning = fenced_tasks_warning(service, "invoices", organization="org_demo")

    assert warning is not None
    assert "`CAYU_CLOUD_ORGANIZATION=org_demo cayu task fenced --application invoices`" in warning

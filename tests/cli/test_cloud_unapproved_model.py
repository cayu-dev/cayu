"""What `deploy` and `service status` say when nobody approved a model the Agent names."""

from __future__ import annotations

import shlex
from typing import Any

import pytest
from tests.cli.test_cloud_reach_calls import _context
from tests.cli.test_cloud_session_choice import _promoted_rerun
from tests.cli.test_cloud_worker_handoff import _run, _StatusCloud

from cayu.cli._cloud_api import CloudApiError
from cayu.cli._cloud_auth import CloudAuthError
from cayu.cli._cloud_gateway_agent_models import unapproved_model_warnings

_MODELS = "/v1/applications/acme-agent/models"
_SERVICE = {"application_id": "acme-agent", "deployment_id": "dep_new", "issues": []}
_WARNING = (
    "The Agent's model `primary` uses bedrock/claude-sonnet-4-5 (its default in the code), which "
    "isn't approved for it, so its model calls fail. Approved models: openai/gpt-6-luna, "
    "openai/gpt-6-mini. Choose one with `cayu cloud gateway models use MODEL --application "
    "acme-agent --slot primary`."
)


def _slot(**changes: Any) -> dict[str, Any]:
    return {
        "slot": "primary",
        "model": "bedrock/claude-sonnet-4-5",
        "source": "default",
        "declared": True,
        "approved": False,
        **changes,
    }


def _listing(*items: dict[str, Any], **changes: Any) -> dict[str, Any]:
    return {
        "release_id": "dep_new",
        "approved_models": ["openai/gpt-6-luna", "openai/gpt-6-mini"],
        "items": list(items or [_slot()]),
        **changes,
    }


class _Models:
    def __init__(self, answer: Any) -> None:
        self.answer = answer
        self.paths: list[str] = []

    def request(self, method: str, path: str, **kwargs: object) -> Any:
        assert (method, kwargs) == ("GET", {})
        self.paths.append(path)
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer


def _warnings(answer: Any, service: dict[str, Any] | None = _SERVICE) -> list[str]:
    return unapproved_model_warnings(
        _Models(answer),  # type: ignore[arg-type]
        application_id="acme-agent",
        service=service,
    )


def test_an_unapproved_default_names_the_model_the_choices_and_the_command() -> None:
    assert _warnings(_listing()) == [_WARNING]


def test_a_chosen_model_whose_approval_was_withdrawn_is_named_too() -> None:
    [warning] = _warnings(_listing(_slot(source="bound")))
    assert "bedrock/claude-sonnet-4-5 (chosen for it), which isn't approved" in warning


def test_with_nothing_approved_it_says_who_approves_models() -> None:
    [warning] = _warnings(_listing(approved_models=[]))
    assert warning.endswith(
        "No model is approved for the Agent yet; an Organization admin approves them."
    )


@pytest.mark.parametrize(
    "answer",
    [
        _listing(_slot(approved=True)),
        # Bound for an earlier Release; the serving one doesn't use it.
        _listing(_slot(declared=False)),
        # No model yet: the Agent's own code decides what that means.
        _listing(_slot(model=None, source="unbound")),
        # On its own provider, or approvals Cloud couldn't read.
        _listing(_slot(approved=None), approved_models=None),
        # Read from a Release this command doesn't report on.
        _listing(release_id="dep_old"),
        _listing(items="x"),
        {},
        None,
        CloudApiError("not_found", "Not found.", status_code=404),
        CloudAuthError("login_refresh_unavailable", "The login could not be refreshed."),
    ],
)
def test_it_says_nothing_it_cannot_tell(answer: Any) -> None:
    assert _warnings(answer) == []


def test_without_a_serving_release_nothing_is_read() -> None:
    client = _Models(_listing())
    for service in (None, {"deployment_id": None}):
        assert (
            unapproved_model_warnings(
                client,  # type: ignore[arg-type]
                application_id="acme-agent",
                service=service,
            )
            == []
        )
    assert client.paths == []


def test_service_status_prints_the_warning(monkeypatch, capsys) -> None:
    class Cloud(_StatusCloud):
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, Any]:
            if path == _MODELS:
                return _listing()
            return super().request(method, path, **kwargs)

    output = _run(
        monkeypatch,
        capsys,
        Cloud(release={}, service={**_SERVICE, "status": "running"}),
        "service",
        "status",
        "--application",
        "acme-agent",
    )

    assert output["warnings"] == [_WARNING]


def test_the_command_acts_where_this_one_did(tmp_path, monkeypatch, capsys) -> None:
    class Cloud(_StatusCloud):
        def request(self, method: str, path: str, **kwargs: object) -> dict[str, Any]:
            if path == _MODELS:
                return _listing()
            return super().request(method, path, **kwargs)

    client = Cloud(release={}, service={**_SERVICE, "status": "running"})
    status = ("service", "status", "--application", "acme-agent")
    use = "gateway models use MODEL --application acme-agent --slot primary`"

    context = str(_context(tmp_path / "my staging.json"))

    named = _run(monkeypatch, capsys, client, "--context", context, *status)
    assert f"`cayu cloud --context {shlex.quote(context)} {use}" in named["warnings"][0]

    monkeypatch.setenv("CAYU_CLOUD_CONTEXT", context)
    chosen = _run(monkeypatch, capsys, client, *status)
    assert f"`cayu cloud --context {shlex.quote(context)} {use}" in chosen["warnings"][0]

    monkeypatch.delenv("CAYU_CLOUD_CONTEXT")
    monkeypatch.setenv("CAYU_CLOUD_API_URL", "https://staging.example")
    monkeypatch.setenv("CAYU_CLOUD_API_KEY_FILE", str(tmp_path / "staging.key"))
    keyed = _run(monkeypatch, capsys, client, *status)["warnings"][0]
    assert "With CAYU_CLOUD_API_URL set as for this command, choose one with `cayu cloud" in keyed
    assert f"--api-key-file {tmp_path / 'staging.key'} {use}" in keyed
    assert "staging.example" not in keyed


def test_a_deploy_prints_the_warning(tmp_path, monkeypatch) -> None:
    client, deploy = _promoted_rerun(tmp_path, on_promote={})
    answered = client.request

    def request(method: str, path: str, **kwargs: object) -> Any:
        if path.endswith("/models"):
            return _listing(release_id=client.serving)
        return answered(method, path, **kwargs)

    monkeypatch.setattr(client, "request", request)

    output = deploy()

    assert any("bedrock/claude-sonnet-4-5" in line for line in output["warnings"])

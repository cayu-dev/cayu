"""`cayu cloud gateway models list|use|reset` over Cloud's routes for an Agent's models, and
the forms they replaced, which only say where they went."""

from __future__ import annotations

import json

import httpx
import pytest
from tests.cli.test_cloud_api_keys import cloud as _cloud

from cayu.cli import main

cloud = _cloud

_APPS = "/v1/applications"
_AGENTS = {"items": [{"id": "my-agent", "name": "My agent"}]}
_MODELS = f"{_APPS}/my-agent/models"
_LIST = ["gateway", "models", "list"]
_RESOLVE = ("GET", f"{_APPS}?lifecycle=all")
_LISTING = {
    "release_id": "rel_1",
    "approved_models": ["bedrock/claude-opus-4-1", "bedrock/claude-sonnet-4-5"],
    "items": [
        {
            "slot": "primary",
            "model": "bedrock/claude-opus-4-1",
            "source": "bound",
            "default": "bedrock/claude-sonnet-4-5",
            "label": "Primary model",
            "declared": True,
            "approved": True,
            "bound_by": "user_1",
            "bound_at": "2026-11-10T12:00:00Z",
        },
        {
            "slot": "fast",
            "model": None,
            "source": "unbound",
            "default": None,
            "label": None,
            "declared": False,
            "approved": None,
        },
    ],
}


def test_list_prints_a_table_or_the_json_envelope(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("GET", _MODELS): httpx.Response(200, json=_LISTING),
        }
    )

    assert main(["cloud", *_LIST, "--application", "My agent"]) == 0
    table = capsys.readouterr().out.splitlines()
    assert table[0].split() == ["NAME", "MODEL", "SOURCE", "APPROVED", "DECLARED"]
    assert table[1].split() == ["primary", "bedrock/claude-opus-4-1", "chosen", "yes", "yes"]
    assert table[2].split() == ["fast", "-", "none", "unknown", "no"]
    assert table[-3] == ("Approved models: bedrock/claude-opus-4-1, bedrock/claude-sonnet-4-5")
    # A Cayu Cloud from before model bounds answers no `models`.
    assert table[-1] == "Model bounds: not shown (needs a Cayu Cloud that serves model bounds)"

    assert main(["cloud", *_LIST, "--application", "my-agent", "--json"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["operation"] == "gateway.models.list"
    assert output["result"] == _LISTING
    assert [request.method for request in fake.requests].count("GET") == 4


def _listed_table(cloud, capsys: pytest.CaptureFixture[str], listing: dict) -> list[str]:
    cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("GET", _MODELS): httpx.Response(200, json=listing),
        }
    )
    assert main(["cloud", *_LIST, "--application", "my-agent"]) == 0
    return capsys.readouterr().out.splitlines()


def test_list_says_an_own_provider_agent_is_not_gated(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    listing = {
        **_LISTING,
        "model_provider": "own",
        "approved_models": None,
        "items": [{**item, "approved": None} for item in _LISTING["items"]],
    }

    table = _listed_table(cloud, capsys, listing)
    assert table[1].split() == [
        "primary",
        "bedrock/claude-opus-4-1",
        "chosen",
        "not",
        "gated",
        "yes",
    ]
    assert table[2].split() == ["fast", "-", "none", "not", "gated", "no"]
    assert table[-1] == (
        "Approved models: not checked (the Agent calls its own model provider, not the Gateway)"
    )

    assert main(["cloud", *_LIST, "--application", "my-agent", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["result"] == listing


@pytest.mark.parametrize(
    "provider", ["gateway", None, "someday"], ids=["gateway", "absent", "other"]
)
def test_list_keeps_unknown_approvals_unless_the_agent_uses_its_own_provider(
    cloud, capsys: pytest.CaptureFixture[str], provider: str | None
) -> None:
    listing = {**_LISTING, "approved_models": None}
    if provider is not None:
        listing["model_provider"] = provider

    table = _listed_table(cloud, capsys, listing)
    assert table[1].split() == ["primary", "bedrock/claude-opus-4-1", "chosen", "yes", "yes"]
    assert table[2].split() == ["fast", "-", "none", "unknown", "no"]
    assert "Approved models: unknown" in table


_LIMITS = [
    {
        "id": "bedrock/claude-opus-4-1",
        "max_input_tokens": 200000,
        "max_output_tokens": 32000,
        "wire_apis": ["chat_completions", "anthropic_messages"],
        "features": ["tools", "vision"],
        "reasoning_efforts": [],
    },
    {
        "id": "bedrock/claude-sonnet-4-5",
        "max_input_tokens": 200000,
        "max_output_tokens": 64000,
        "wire_apis": ["chat_completions"],
        "features": [],
        "reasoning_efforts": ["low", "high"],
    },
]


def test_list_shows_what_the_gateway_serves_each_model_with(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    listing = {**_LISTING, "model_provider": "gateway", "models": _LIMITS}

    table = _listed_table(cloud, capsys, listing)
    start = table.index("Approved models: bedrock/claude-opus-4-1, bedrock/claude-sonnet-4-5")
    assert table[start + 2].split() == [
        "MODEL", "MAX", "INPUT", "MAX", "OUTPUT", "WIRE", "APIS", "FEATURES"
    ]  # fmt: skip
    assert table[start + 3].split() == [
        "bedrock/claude-opus-4-1",
        "200000",
        "32000",
        "chat_completions,",
        "anthropic_messages",
        "tools,",
        "vision",
    ]
    assert table[start + 4].split() == [
        "bedrock/claude-sonnet-4-5",
        "200000",
        "64000",
        "chat_completions",
        "-",
    ]
    assert len(table) == start + 5

    assert main(["cloud", *_LIST, "--application", "my-agent", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["models"] == _LIMITS


@pytest.mark.parametrize(
    ("models", "line"),
    [
        (None, "Model bounds: unknown (Cayu Cloud couldn't read the Gateway's catalog)"),
        ([], "Model bounds: none (the Gateway serves none of these models)"),
    ],
    ids=["unreadable", "none-served"],
)
def test_list_says_when_cloud_has_no_model_bounds(
    cloud, capsys: pytest.CaptureFixture[str], models: list | None, line: str
) -> None:
    table = _listed_table(cloud, capsys, {**_LISTING, "models": models})
    assert table[-1] == line


def test_list_shows_no_bounds_for_an_agent_on_its_own_provider(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    listing = {**_LISTING, "model_provider": "own", "approved_models": None, "models": None}
    table = _listed_table(cloud, capsys, listing)
    assert not any(line.startswith(("Model bounds", "MODEL")) for line in table)


def _released(*declared: str, release_id: str | None = "rel_1") -> dict:
    """A listing whose serving Release declares ``declared``, beside one it doesn't."""

    items = [
        {"slot": name, "model": None, "source": "default", "declared": True} for name in declared
    ]
    items.append({"slot": "old", "model": None, "source": "bound", "declared": False})
    if release_id is None:
        items = [{**item, "declared": None} for item in items]
    return {**_LISTING, "release_id": release_id, "items": items}


def test_use_gives_the_named_model_without_reading_the_list(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("PUT", f"{_MODELS}/fast%20one"): httpx.Response(200, json={"slot": "fast one"}),
        }
    )

    arguments = ["gateway", "models", "use", "m", "--slot", "fast one", "--application", "my-agent"]
    assert main(["cloud", *arguments]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["operation"] == "gateway.models.use"
    assert output["result"] == {"slot": "fast one"}
    (put,) = (request for request in fake.requests if request.method == "PUT")
    assert json.loads(put.content) == {"model": "m"}
    # The Agent is resolved once, as the change is checked, and the models aren't read.
    assert [(r.method, r.url.raw_path.decode()) for r in fake.requests] == [
        _RESOLVE,
        ("PUT", f"{_MODELS}/fast%20one"),
    ]


def test_use_and_reset_without_slot_take_the_one_model_the_release_declares(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("GET", _MODELS): httpx.Response(200, json=_released("primary")),
            ("PUT", f"{_MODELS}/primary"): httpx.Response(200, json={"slot": "primary"}),
            ("DELETE", f"{_MODELS}/primary"): httpx.Response(204),
        }
    )

    assert main(["cloud", "gateway", "models", "use", "m", "--application", "my-agent"]) == 0
    assert json.loads(capsys.readouterr().out)["result"] == {"slot": "primary"}

    assert main(["cloud", "gateway", "models", "reset", "--application", "my-agent"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["operation"] == "gateway.models.reset"
    assert output["result"] == {"application_id": "my-agent", "slot": "primary", "reset": True}
    changes = [request.method for request in fake.requests if request.method != "GET"]
    assert changes == ["PUT", "DELETE"]
    resolved = [r for r in fake.requests if (r.method, r.url.raw_path.decode()) == _RESOLVE]
    assert len(resolved) == 2


def test_without_a_known_release_reset_takes_the_one_chosen_model_and_use_needs_slot(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    # Cloud then lists only the models someone chose.
    listing = {**_LISTING, "release_id": None, "items": [_LISTING["items"][0]]}
    fake = cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("GET", _MODELS): httpx.Response(200, json=listing),
            ("DELETE", f"{_MODELS}/primary"): httpx.Response(204),
        }
    )

    assert main(["cloud", "gateway", "models", "use", "m", "--application", "my-agent"]) == 2
    assert json.loads(capsys.readouterr().out)["error"] == {
        "category": "invalid_input",
        "message": (
            "Cayu Cloud doesn't know which Release serves the Agent. "
            "Name the model with --slot NAME."
        ),
    }
    assert not any(request.method == "PUT" for request in fake.requests)

    assert main(["cloud", "gateway", "models", "reset", "--application", "my-agent"]) == 0
    assert json.loads(capsys.readouterr().out)["result"]["slot"] == "primary"


@pytest.mark.parametrize(
    ("listing", "named", "action"),
    [
        (_released("primary", "fast"), "several models: primary, fast", ["use", "m"]),
        (_released("primary", "fast"), "several models: primary, fast", ["reset"]),
        (_released(), "no models its running Release declares", ["use", "m"]),
        (_released(), "no models its running Release declares", ["reset"]),
        (_released("primary", release_id=None), "several models: primary, old", ["reset"]),
        (
            {**_LISTING, "release_id": None, "items": []},
            "no chosen models Cayu Cloud lists",
            ["reset"],
        ),
    ],
    ids=[
        "several-declared-use",
        "several-declared-reset",
        "none-declared-use",
        "none-declared-reset",
        "several-chosen-release-unknown-reset",
        "none-chosen-release-unknown-reset",
    ],
)
def test_use_and_reset_without_slot_ask_for_one_unless_the_agent_has_one_model(
    cloud, capsys: pytest.CaptureFixture[str], listing: dict, named: str, action: list[str]
) -> None:
    fake = cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("GET", _MODELS): httpx.Response(200, json=listing),
        }
    )

    code = main(["cloud", "gateway", "models", *action, "--application", "my-agent"])

    assert code == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["category"] == "invalid_input"
    assert error["message"] == (f"The Agent has {named}. Name the one to change with --slot NAME.")
    assert all(request.method == "GET" for request in fake.requests)


@pytest.mark.parametrize(
    ("status", "code"), [(409, "models_unavailable"), (503, "models_unreadable")]
)
def test_reset_says_to_name_the_model_when_cloud_cant_list_them(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str
) -> None:
    fake = cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("GET", _MODELS): httpx.Response(
                status, json={"detail": {"code": code, "message": "Models can't be read."}}
            ),
        }
    )

    assert main(["cloud", "gateway", "models", "reset", "--application", "my-agent"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == code
    assert error["message"].endswith("Models can't be read. Name the model with --slot NAME.")
    assert all(request.method == "GET" for request in fake.requests)


def test_use_passes_on_clouds_refusal_to_list_the_models_unchanged(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("GET", _MODELS): httpx.Response(
                503,
                json={"detail": {"code": "models_unreadable", "message": "Models can't be read."}},
            ),
        }
    )

    assert main(["cloud", "gateway", "models", "use", "m", "--application", "my-agent"]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error["code"] == "models_unreadable"
    assert error["message"].endswith("Models can't be read.")
    assert all(request.method == "GET" for request in fake.requests)


def test_reset_names_its_model(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("DELETE", f"{_MODELS}/primary"): httpx.Response(204),
        }
    )

    arguments = ["gateway", "models", "reset", "--slot", "primary", "--application", "my-agent"]
    assert main(["cloud", *arguments]) == 0
    assert json.loads(capsys.readouterr().out)["result"] == {
        "application_id": "my-agent",
        "slot": "primary",
        "reset": True,
    }


def test_a_refused_model_reports_clouds_reason(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("PUT", f"{_MODELS}/primary"): httpx.Response(
                409,
                json={
                    "detail": {
                        "code": "model_not_approved",
                        "message": "Approved models: bedrock/claude-sonnet-4-5.",
                    }
                },
            ),
        }
    )

    arguments = ["gateway", "models", "use", "x", "--slot", "primary", "--application", "my-agent"]
    code = main(["cloud", *arguments])
    output = json.loads(capsys.readouterr().out)
    assert code != 0
    assert output["error"]["code"] == "model_not_approved"
    assert "Approved models" in output["error"]["message"]


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (409, "models_unavailable"),
        (503, "models_unavailable"),
        (503, "models_unreadable"),
        (422, "invalid_model"),
        (422, "invalid_name"),
    ],
)
def test_model_route_refusals_surface_their_code(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str
) -> None:
    cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("GET", _MODELS): httpx.Response(
                status, json={"detail": {"code": code, "message": "refused"}}
            ),
        }
    )
    assert main(["cloud", *_LIST, "--application", "my-agent", "--json"]) != 0
    assert json.loads(capsys.readouterr().out)["error"]["code"] == code


@pytest.mark.parametrize(
    "action", [["list", "--json"], ["use", "m", "--slot", "primary"], ["reset", "--slot", "x"]]
)
def test_an_agents_models_on_a_cloud_with_connections_off(
    cloud, capsys: pytest.CaptureFixture[str], action: list[str]
) -> None:
    missing = httpx.Response(404, json={"detail": "Not Found"})
    cloud(
        {
            _RESOLVE: httpx.Response(200, json=_AGENTS),
            ("GET", _MODELS): missing,
            ("PUT", f"{_MODELS}/primary"): missing,
            ("DELETE", f"{_MODELS}/x"): missing,
            ("GET", "/v1/connections-status"): httpx.Response(200, json={"enabled": False}),
        }
    )

    code = main(["cloud", "gateway", "models", *action, "--application", "my-agent"])

    assert code == 2
    assert json.loads(capsys.readouterr().out)["error"]["category"] == "connections_disabled"


@pytest.mark.parametrize(
    ("arguments", "moved"),
    [
        (
            ["models", "list", "--application", "my-agent", "--json"],
            "models` moved to `cayu cloud gateway models list",
        ),
        (["models"], "models` moved to `cayu cloud gateway models list"),
        (
            ["connections", "bind", "primary", "--model", "m", "--application", "my-agent"],
            "connections bind --model` moved to `cayu cloud gateway models use",
        ),
        (
            ["connections", "bind", "primary", "team", "--model", "m", "--application", "a"],
            "connections bind --model` moved to `cayu cloud gateway models use",
        ),
        (
            ["connections", "bind", "primary", "team", "--model=", "--application", "a"],
            "connections bind --model` moved to `cayu cloud gateway models use",
        ),
        (
            ["connections", "unbind", "primary", "--model", "--application", "my-agent"],
            "connections unbind --model` moved to `cayu cloud gateway models reset",
        ),
    ],
    ids=[
        "models-list",
        "models",
        "bind-model",
        "bind-model-and-connection",
        "bind-empty-model",
        "unbind-model",
    ],
)
def test_the_moved_forms_say_where_they_went_and_send_nothing(
    cloud, capsys: pytest.CaptureFixture[str], arguments: list[str], moved: str
) -> None:
    fake = cloud({})

    assert main(["cloud", *arguments]) == 2
    error = json.loads(capsys.readouterr().out)["error"]
    assert error == {"category": "invalid_input", "message": f"`cayu cloud {moved}`."}
    assert fake.requests == []


def test_the_moved_forms_are_left_out_of_help(capsys: pytest.CaptureFixture[str]) -> None:
    for arguments in (
        ["--help"],
        ["connections", "bind", "--help"],
        ["connections", "unbind", "--help"],
    ):
        with pytest.raises(SystemExit):
            main(["cloud", *arguments])
        listed = capsys.readouterr().out
        assert ",models," not in listed
        assert "--model" not in listed
        assert "List an Agent's model slots" not in listed

"""`cayu cloud gateway models list|use|reset`: an Agent's models.

An Agent names the models it needs in its code (`CayuApp.require_model`), each with a default.
`list` shows each one by its name in the code, the model new sessions use, whether someone chose
it or it is the code's default, and the models it may be given. `use MODEL` chooses one for new
sessions and `reset` goes back to the code's default. `--slot NAME` names which one; without it,
an Agent whose serving Release declares exactly one model uses that one, and one with several asks
for `--slot`. When Cloud doesn't know the Release it lists only the models someone chose: `reset`
then takes the one it lists, and `use` needs `--slot`.

These read and change Cloud's `/v1/applications/{id}/models`, which an install mounts with its
connections, so a bare 404 is reported as connections being off (`_connections_served`).
"""

from __future__ import annotations

import argparse
import shlex
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_auth import CloudAuthError
from cayu.cli._cloud_connections import _connections_served, _hinted, _yes_no
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_settings import _table

#: Where each model came from, as `list` words it; Cloud's own value for any other.
_SOURCES = {"bound": "chosen", "default": "default", "unbound": "none"}
#: Cloud's refusals of the listing that `use` or `reset` reads only to find the model; the change
#: itself may still work with --slot.
_UNREADABLE = frozenset({"models_unavailable", "models_unreadable"})
_NAME_IT = "Name the model with --slot NAME."


def add_agent_models_parsers(actions: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    listed = actions.add_parser(
        "list",
        help="List an Agent's models and the models it may use.",
        description=(
            "List the models the Agent names in its code: the model new sessions use, whether "
            "it was chosen or is the code's default, whether it is approved and whether the "
            "running Release declares it; then the approved models it can be given. An Agent "
            "that calls its own model provider rather than the Gateway isn't gated: its models "
            "show `not gated`."
        ),
    )
    listed.add_argument("--application", required=True, help=APPLICATION_HELP)
    listed.add_argument(
        "--json", action="store_true", help="Print the JSON envelope instead of a table."
    )
    listed.set_defaults(_cloud_render=render_agent_models)

    use = actions.add_parser(
        "use",
        help="Choose the model an Agent's new sessions use.",
        description=(
            "Give the Agent's model an approved MODEL, which new sessions use; sessions already "
            "running keep theirs. An Agent that names several models in its code needs --slot."
        ),
    )
    use.add_argument("model", metavar="MODEL", help="An approved model, such as openai/gpt-6-luna.")
    _add_agent_model_arguments(use)

    reset = actions.add_parser(
        "reset",
        help="Go back to the model an Agent's code names.",
        description=(
            "Go back to the default model the Agent's code names, for new sessions. An Agent "
            "that names several models in its code needs --slot."
        ),
    )
    _add_agent_model_arguments(reset)


def _add_agent_model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--application", required=True, help=APPLICATION_HELP)
    parser.add_argument(
        "--slot",
        metavar="NAME",
        help="Which of the Agent's models, by its name in the code; needed when it has several.",
    )


def _list(arguments: argparse.Namespace, client: CloudApiClient, agent: str | None) -> Any:
    return _connections_served(client, lambda: client.request("GET", _models(_agent(agent))))


def _use(arguments: argparse.Namespace, client: CloudApiClient, agent: str | None) -> Any:
    application_id = _agent(agent)

    def chosen() -> dict[str, Any]:
        slot = _slot(arguments, client, application_id, choosing=True)
        return client.request(
            "PUT", _slot_path(application_id, slot), payload={"model": arguments.model}
        )

    return _connections_served(client, chosen)


def _reset(arguments: argparse.Namespace, client: CloudApiClient, agent: str | None) -> Any:
    application_id = _agent(agent)

    def reset() -> dict[str, Any]:
        slot = _slot(arguments, client, application_id, choosing=False)
        client.request("DELETE", _slot_path(application_id, slot))
        return {"application_id": application_id, "slot": slot, "reset": True}

    return _connections_served(client, reset)


#: The `gateway models` actions on an Agent's models, by action.
AGENT_MODEL_ACTIONS = {"list": _list, "use": _use, "reset": _reset}


def unapproved_model_warnings(
    client: CloudApiClient,
    *,
    application_id: str,
    service: Mapping[str, Any] | None,
    suggestion: tuple[Sequence[str], Sequence[str]] = (("cayu", "cloud"), ()),
) -> list[str]:
    """For `deploy` and `service status`: each model the serving Release names whose calls the
    Gateway refuses, because nobody approved it for the Agent.

    ``suggestion`` makes the command it suggests act where this one did: how it starts, `cayu
    cloud` with the context and Organization this one used, and the environment variables this
    one read that no option repeats.

    Read once and best effort: the deploy or the status stands without it. Nothing is said for an
    Agent on its own model provider, which isn't gated, or while Cloud lists another Release.
    """

    release = None if service is None else service.get("deployment_id")
    if not isinstance(release, str):
        return []
    try:
        listing = client.request("GET", _models(application_id))
    except (CloudApiError, CloudAuthError):
        return []
    if not isinstance(listing, Mapping) or listing.get("release_id") != release:
        return []
    approved = listing.get("approved_models")
    items = listing.get("items")
    if not isinstance(approved, list) or not isinstance(items, list):
        return []
    choices = ", ".join(str(model) for model in approved)
    prefix, relied_on = suggestion
    # First, so nobody pastes the command before reading it: without them it can act elsewhere.
    keep = (
        f"With {' and '.join(relied_on)} set as for this command, choose" if relied_on else "Choose"
    )
    warnings = []
    for item in items:
        if not isinstance(item, Mapping) or item.get("declared") is not True:
            continue
        slot, model = item.get("slot"), item.get("model")
        if item.get("approved") is not False or not isinstance(model, str):
            continue
        origin = "chosen for it" if item.get("source") == "bound" else "its default in the code"
        options = ["--application", application_id, "--slot", str(slot)]
        use = shlex.join([*prefix, "gateway", "models", "use", "MODEL", *options])
        remedy = (
            f"Approved models: {choices}. {keep} one with `{use}`."
            if choices
            else "No model is approved for the Agent yet; an Organization admin approves them."
        )
        warnings.append(
            f"The Agent's model `{slot}` uses {model} ({origin}), which isn't approved for it, "
            f"so its model calls fail. {remedy}"
        )
    return warnings


def _agent(agent: str | None) -> str:
    if agent is None:
        raise ValueError("Name the Agent with --application.")
    return agent


def _models(application_id: str) -> str:
    return f"/v1/applications/{quote(application_id, safe='')}/models"


def _slot(
    arguments: argparse.Namespace, client: CloudApiClient, application_id: str, *, choosing: bool
) -> str:
    """The Agent's model --slot names; without it, its only one. ``choosing``: for `use`, which
    may give a model to one nobody chose yet."""

    if arguments.slot is not None:
        return arguments.slot
    try:
        listing = client.request("GET", _models(application_id))
    except CloudApiError as exc:
        # Cloud's change for `use` reads the approvals too, so --slot only helps `reset`.
        if exc.code in _UNREADABLE and not choosing:
            raise _hinted(exc, _NAME_IT) from None
        raise
    return _only_model(listing, choosing=choosing)


def _slot_path(application_id: str, slot: str) -> str:
    return f"{_models(application_id)}/{quote(slot, safe='')}"


def _only_model(listing: Mapping[str, Any], *, choosing: bool) -> str:
    """The name of the Agent's one model: the one its serving Release declares, or, for `reset`
    when Cloud doesn't know that Release, the one it lists. Cloud then lists only the models
    someone chose, so `use` could change one the person didn't mean: it needs --slot."""

    items = listing.get("items") or []
    if listing.get("release_id") is None:
        if choosing:
            raise ValueError(f"Cayu Cloud doesn't know which Release serves the Agent. {_NAME_IT}")
        empty = "no chosen models Cayu Cloud lists"
    else:
        items = [item for item in items if item.get("declared") is True]
        empty = "no models its running Release declares"
    names = [str(item.get("slot")) for item in items]
    if len(names) == 1:
        return names[0]
    named = f"several models: {', '.join(names)}" if names else empty
    raise ValueError(f"The Agent has {named}. Name the one to change with --slot NAME.")


def render_agent_models(outcome: Mapping[str, Any]) -> str:
    """An Agent's models as a table, then the models they can be given."""

    result = outcome["result"]
    # An Agent that calls its own model provider isn't gated by the Gateway, so Cloud answers no
    # approvals for it. Older Clouds don't say which provider an Agent uses.
    own_provider = result.get("model_provider") == "own"
    lines = _table(
        ("NAME", "MODEL", "SOURCE", "APPROVED", "DECLARED"),
        [
            (
                str(item.get("slot")),
                item.get("model") or "-",
                _SOURCES.get(str(item.get("source")), str(item.get("source"))),
                "not gated" if own_provider else _yes_no(item.get("approved")),
                _yes_no(item.get("declared")),
            )
            for item in result.get("items") or []
        ],
    )
    approved = result.get("approved_models")
    lines.append("")
    if own_provider:
        lines.append(
            "Approved models: not checked (the Agent calls its own model provider, not the Gateway)"
        )
    else:
        lines.append(
            "Approved models: " + ("unknown" if approved is None else ", ".join(approved) or "none")
        )
        lines.extend(_model_limits(result))
    return "\n".join(lines)


def _model_limits(result: Mapping[str, Any]) -> list[str]:
    """What the Gateway serves each approved or Agent model with, as a table under them."""

    if "models" not in result:
        return ["", "Model bounds: not shown (needs a Cayu Cloud that serves model bounds)"]
    models = result["models"]
    if models is None:
        return ["", "Model bounds: unknown (Cayu Cloud couldn't read the Gateway's catalog)"]
    if not models:
        return ["", "Model bounds: none (the Gateway serves none of these models)"]
    return [
        "",
        *_table(
            ("MODEL", "MAX INPUT", "MAX OUTPUT", "WIRE APIS", "FEATURES"),
            [
                (
                    str(item.get("id")),
                    _tokens(item.get("max_input_tokens")),
                    _tokens(item.get("max_output_tokens")),
                    ", ".join(item.get("wire_apis") or ()) or "-",
                    ", ".join(item.get("features") or ()) or "-",
                )
                for item in models
            ],
        ),
    ]


def _tokens(value: object) -> str:
    return str(value) if isinstance(value, int) and not isinstance(value, bool) else "-"

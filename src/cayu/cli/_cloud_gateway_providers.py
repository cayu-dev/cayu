"""`cayu cloud gateway providers`: Cayu and the Organization's own model accounts.

A provider serves the Gateway's models: Cayu always, and each own account the Organization adds
(one of each kind: `anthropic`, `openai`, `openai-subscription`, `bedrock-role`):

- `list` reads `GET /v1/gateway/providers`: the providers with a switch, each on or off with its
  models, and `accounts`, the own accounts with their status.
- `add`, `replace`, `sign-in` and `remove` change an own account (`POST /v1/gateway/providers`,
  `PUT .../{provider}/credential`, `POST .../{provider}/authorize`, `DELETE .../{provider}`).
  A credential is read from a file as `connections add` reads one; a kind that signs in
  (`openai-subscription`) opens its link and waits, as `connections add` does. Cayu has no
  account, so it is never added or removed.
- `on` and `off` turn a provider that has a switch on or off: the provider settings are read
  (`/v1/gateway/policies/providers`) and written back with that one switch turned at the
  revision read (`/v1/gateway/policies/set-providers`), so a change made in between is refused.

A Cayu Cloud from before the provider routes keeps own accounts as model connections; the
account commands then go through `/v1/connections` (`_through_connections`).
"""

from __future__ import annotations

import argparse
import secrets
import sys
from collections.abc import Callable, Mapping
from typing import Any
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_connections import (
    _PENDING_CHECKS,
    _add_credential_arguments,
    _add_sign_in_output,
    _catalog_entry,
    _completes_by_poll,
    _connect,
    _connection_error,
    _credential,
    _credential_fields,
    _signed_in,
)
from cayu.cli._cloud_resources import route_missing
from cayu.cli._cloud_settings import _cell, _table

_PROVIDERS = "/v1/gateway/providers"
_CONNECTIONS = "/v1/connections"
_SETTINGS = "/v1/gateway/policies/providers"
_SET_PROVIDERS = "/v1/gateway/policies/set-providers"
CAYU = "cayu"
#: The catalog's category of a connector that is a model provider's account.
MODEL_CATEGORY = "model"
#: The commands that change the Organization's providers.
WRITES = ("add", "replace", "sign-in", "remove", "on", "off")
_SCHEMA_VERSION = 1
#: A Bedrock role waits for the Gateway's check (`_PENDING_CHECKS`), which `list` shows.
_ROLE_WAITING = (
    "Waiting for Cayu Cloud's Gateway to check the role; see it with `cayu cloud gateway "
    "providers list` in a few minutes."
)
_KIND_HELP = "The provider's kind: anthropic, openai, openai-subscription or bedrock-role."


class _OlderCloud(Exception):
    """This Cayu Cloud has no provider routes."""


def add_providers_parser(areas: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    providers = areas.add_parser(
        "providers",
        help="List, add, remove and turn on or off the Organization's model providers.",
        description=(
            "Manage the Organization's model providers: Cayu, always there, and its own "
            "accounts, one of each kind. See which models each serves and in what order with "
            "`cayu cloud gateway models providers`."
        ),
    )
    actions = providers.add_subparsers(dest="gateway_providers_command", required=True)
    listed = actions.add_parser(
        "list",
        help="List the providers, on or off, and the own accounts.",
        description=(
            "List Cayu and the Organization's own accounts: whether each is on, how many of "
            "its models are in use (none while it is off), and each account's status. A kind "
            "without a switch shows `-`."
        ),
    )
    _add_json_argument(listed)
    listed.set_defaults(_cloud_render=render_providers)

    add = actions.add_parser(
        "add",
        help="Add an own account of a kind (admins).",
        description=(
            "Add the Organization's own account of KIND, with its credential from a file. A "
            "kind that signs in (openai-subscription) takes no credential: the command opens "
            "the link where you approve it and waits until it is connected."
        ),
    )
    _add_kind_argument(add)
    _add_credential_arguments(add, required=False)
    _add_sign_in_output(add, _seconds, account=True)
    add.set_defaults(_cloud_render=render_account)

    replace = actions.add_parser(
        "replace",
        help="Replace an own account's credential (admins).",
        description="Replace the credential of the Organization's own account of KIND.",
    )
    _add_kind_argument(replace)
    _add_credential_arguments(replace)
    _add_json_argument(replace)
    replace.set_defaults(_cloud_render=render_account)

    sign_in = actions.add_parser(
        "sign-in",
        help="Sign an own account in again (admins).",
        description=(
            "Start the sign-in of the Organization's own account of KIND again, for one that "
            "signs in: opens a new link where you approve it and waits until it is connected."
        ),
    )
    _add_kind_argument(sign_in)
    _add_sign_in_output(sign_in, _seconds, account=True)
    sign_in.set_defaults(_cloud_render=render_account)

    remove = actions.add_parser(
        "remove",
        help="Remove an own account and its credential (admins).",
        description=(
            "Remove the Organization's own account of KIND and the credential Cayu Cloud keeps "
            "for it. Cayu can't be removed; turn it off instead."
        ),
    )
    _add_kind_argument(remove)
    _add_json_argument(remove)
    remove.set_defaults(_cloud_render=render_account)

    for setting in ("on", "off"):
        switch = actions.add_parser(
            setting,
            help=f"Turn a provider {setting} (admins).",
            description=(
                f"Turn PROVIDER {setting}: one `list` shows with a switch (cayu, openai, "
                "bedrock-role)."
            ),
        )
        switch.add_argument("kind", metavar="PROVIDER", help="The provider, from `list`.")
        _add_json_argument(switch)
        switch.set_defaults(_cloud_render=render_switch)


def _add_kind_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("kind", metavar="KIND", help=_KIND_HELP)


def _add_json_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json", action="store_true", help="Print the JSON envelope instead of text."
    )


def _seconds(value: str) -> float:
    from cayu.cli.cloud import _positive_finite_seconds

    return _positive_finite_seconds(value)


def _error(category: str, message: str) -> Exception:
    from cayu.cli.cloud import CloudCommandError

    return CloudCommandError(category, message)


def providers_command(arguments: argparse.Namespace, client: CloudApiClient) -> Any:
    """Run one `gateway providers` action and answer its result."""

    action = arguments.gateway_providers_command
    if action == "list":
        return _list(arguments, client)
    if action in {"on", "off"}:
        return _switch(client, arguments.kind, on=action == "on")
    if arguments.kind == CAYU:
        raise _error(
            "invalid_input",
            "Cayu is always one of the Organization's providers and has no account to add, "
            "replace, sign in or remove. Turn it off with `cayu cloud gateway providers off cayu`.",
        )
    # Read once, so a credential piped from standard input reaches an older Cloud too.
    credential = (
        _credential(arguments, lambda: _credential_fields(client, arguments.kind))
        if getattr(arguments, "key_file", None) is not None
        or getattr(arguments, "credential", None) is not None
        else None
    )
    try:
        return _ACCOUNT_ACTIONS[action](arguments, client, credential)
    except _OlderCloud:
        return _through_connections(arguments, client, credential)


def _ask(
    client: CloudApiClient, method: str, path: str, payload: dict[str, Any] | None = None
) -> dict[str, Any]:
    """Cloud's answer on a provider route; `_OlderCloud` where Cloud has no such route. A
    refusal with Cloud's own code (`provider_not_found`) comes from a route it serves."""

    try:
        return client.request(method, path, payload=payload)
    except CloudApiError as exc:
        if route_missing(exc):
            raise _OlderCloud from None
        raise


def _list(arguments: argparse.Namespace, client: CloudApiClient) -> dict[str, Any]:
    try:
        read = _ask(client, "GET", _PROVIDERS)
    except _OlderCloud:
        read = {"providers": []}
    if "accounts" not in read:
        return {**read, "accounts": _through_connections(arguments, client)}
    return read


def _add(
    arguments: argparse.Namespace, client: CloudApiClient, credential: dict[str, str] | None
) -> dict[str, Any]:
    kind = arguments.kind
    payload: dict[str, Any] = {"provider": kind}
    if credential is not None:
        payload["credential"] = credential
        return _settled(client, _ask(client, "POST", _PROVIDERS, payload))
    entry = _catalog_entry(client, kind)
    if "completion" not in entry and entry.get("fields"):
        raise _error(
            "invalid_input", f"{kind} takes a credential: --key-file or --credential FIELD=@PATH."
        )
    return _sign_in(
        arguments,
        client,
        lambda port: _ask(
            client,
            "POST",
            _PROVIDERS,
            payload if port is None else {**payload, "return_port": port},
        ),
        entry,
    )


def _replace(
    arguments: argparse.Namespace, client: CloudApiClient, credential: dict[str, str] | None
) -> dict[str, Any]:
    kind = arguments.kind
    return _settled(
        client, _ask(client, "PUT", f"{_path(kind)}/credential", {"credential": credential})
    )


def _authorize(arguments: argparse.Namespace, client: CloudApiClient, _: object) -> dict[str, Any]:
    path = f"{_path(arguments.kind)}/authorize"
    return _sign_in(
        arguments,
        client,
        lambda port: _ask(client, "POST", path, None if port is None else {"return_port": port}),
    )


def _remove(arguments: argparse.Namespace, client: CloudApiClient, _: object) -> dict[str, Any]:
    _ask(client, "DELETE", _path(arguments.kind))
    return {"provider": arguments.kind, "removed": True}


_ACCOUNT_ACTIONS: dict[
    str, Callable[[argparse.Namespace, CloudApiClient, dict[str, str] | None], dict[str, Any]]
] = {
    "add": _add,
    "replace": _replace,
    "sign-in": _authorize,
    "remove": _remove,
}


def _path(kind: str) -> str:
    return f"{_PROVIDERS}/{quote(kind, safe='')}"


def _sign_in(
    arguments: argparse.Namespace,
    client: CloudApiClient,
    start: Callable[[int | None], dict[str, Any]],
    entry: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Start the account's sign-in with ``start`` and wait for it as `connections add` does:
    the account once it is connected. ``entry``: the kind's catalog entry, where already read."""

    from cayu.cli.cloud import CloudCommandError

    kind = arguments.kind
    try:
        outcome = _signed_in(
            # The connection helpers' sign-in, which reads the command it runs for.
            argparse.Namespace(**vars(arguments), connections_command="add"),
            client,
            lambda: (
                _completes_by_poll(client, kind)
                if entry is None
                else entry.get("completion") == "poll"
            ),
            lambda port: {**start(port), "name": kind, "provider": kind},
        )
    except CloudCommandError as exc:
        if arguments.gateway_providers_command != "add" or exc.category != "sign_in_timed_out":
            raise
        # The account `add` just created stays, pending its sign-in.
        raise _error(
            exc.category,
            f"The sign-in wasn't approved in time. The {kind} account is pending; finish it "
            f"with `cayu cloud gateway providers sign-in {kind}`.",
        ) from None
    if outcome.get("sign_in") != "completed":
        # Left to the portal: its link, to print.
        return outcome["result"]
    return _settled(client, _account(client, kind))


def _account(client: CloudApiClient, kind: str) -> dict[str, Any]:
    accounts = client.request("GET", _PROVIDERS).get("accounts") or []
    found = [item for item in accounts if isinstance(item, dict) and item.get("provider") == kind]
    if len(found) != 1:
        raise CloudApiError(
            "api_response_invalid", f"Cayu Cloud didn't list the {kind} account it connected."
        )
    return found[0]


def _settled(client: CloudApiClient, account: dict[str, Any]) -> dict[str, Any]:
    """``account`` as Cloud answered a change to it; refused when Cloud left it in error, but
    for a check that hasn't run yet (a Bedrock role, until the Gateway checks it), which is
    only a warning."""

    code, said = _connection_error(account.get("error"))
    if account.get("status") != "error":
        return account
    if code in _PENDING_CHECKS:
        print(f"Warning: {_ROLE_WAITING}", file=sys.stderr)
        return account
    kind = account.get("provider")
    then = (
        f"Sign it in again with `cayu cloud gateway providers sign-in {kind}`."
        if "completion" in _catalog_entry(client, kind)
        else f"Replace its credential with `cayu cloud gateway providers replace {kind}`."
    )
    raise _error(
        "provider_error",
        f"{kind} is in error"
        + (f" ({code})" if code else "")
        + (f": {said}" if said else ".")
        + f" {then}",
    )


def _switch(client: CloudApiClient, kind: str, *, on: bool) -> dict[str, Any]:
    listed = client.request("GET", _PROVIDERS).get("providers") or []
    switched = [item.get("provider") for item in listed if isinstance(item, dict)]
    if kind not in switched:
        raise _error(
            "invalid_input",
            f"{kind} has no switch: only these providers turn on and off: "
            f"{', '.join(str(name) for name in switched)}.",
        )
    settings = client.request("POST", _SETTINGS, payload={})
    revision = settings.get("revision")
    rules = settings.get("rules")
    if type(revision) is not int or revision < 0 or not isinstance(rules, list):
        raise CloudApiError("api_response_invalid", "Invalid Gateway provider settings.")
    rules = [
        {**rule, "enabled": on} if isinstance(rule, dict) and rule.get("provider") == kind else rule
        for rule in rules
    ]
    if not any(isinstance(rule, dict) and rule.get("provider") == kind for rule in rules):
        rules.append(
            {
                "schema_version": _SCHEMA_VERSION,
                "provider": kind,
                "enabled": on,
                "disabled_models": [],
            }
        )
    payload: dict[str, Any] = {
        "schema_version": _SCHEMA_VERSION,
        "expected_revision": revision,
        "rules": rules,
    }
    pins = settings.get("pins") or []
    # A whole replacement says it keeps the pins and backup vetoes, or Cloud refuses it.
    if pins or any(
        isinstance(rule, dict) and rule.get("fallback_to_cayu") is False for rule in rules
    ):
        payload.update(pins=pins, edit_fallback=True)
    saved = client.request("POST", _SET_PROVIDERS, payload=payload)
    turned = [
        rule.get("enabled")
        for rule in saved.get("rules") or []
        if isinstance(rule, dict) and rule.get("provider") == kind
    ]
    if saved.get("revision") != revision + 1 or turned != [on]:
        raise CloudApiError(
            "api_response_invalid",
            "Could not confirm the provider settings. Check them with `cayu cloud gateway "
            "providers list` before trying again.",
        )
    return {"provider": kind, "enabled": on, "revision": saved["revision"]}


def _through_connections(
    arguments: argparse.Namespace,
    client: CloudApiClient,
    credential: dict[str, str] | None = None,
) -> Any:
    """The action through `/v1/connections`, for a Cayu Cloud without the provider routes,
    where the own accounts are its model connections, one of each kind as the provider routes
    keep them (older data may hold more: those are named, never chosen between). It can go
    once no supported Cayu Cloud lacks the provider routes."""

    action = arguments.gateway_providers_command
    if action == "list":
        models = _model_connections(client)
        for kind in dict.fromkeys(item.get("connector") for item in models):
            mine = [item for item in models if item.get("connector") == kind]
            if len(mine) > 1:
                print(f"Warning: {_several(kind, mine)}", file=sys.stderr)
        return [_connected_account(item) for item in models]
    kind = arguments.kind
    named = argparse.Namespace(
        **vars(arguments), connections_command=action, connector=kind, scope=None
    )
    if action == "add":
        entry = _catalog_entry(client, kind)
        if entry.get("category") != MODEL_CATEGORY:
            raise _error(
                "invalid_input",
                f"{kind} isn't a kind of model provider this Cayu Cloud offers. {_KIND_HELP}",
            )
        mine = _model_connections(client, kind)
        if mine:
            raise _error(
                "model_connection_exists",
                f"The Organization already has an own {kind} account "
                f"({', '.join(str(item.get('name')) for item in mine)}): replace its credential "
                "or sign it in again, or remove it first.",
            )
        fields: dict[str, object] = {"name": f"{kind}-{secrets.token_hex(4)}"}
        if credential is not None:
            answer = client.request(
                "POST",
                _CONNECTIONS,
                payload={"connector": kind, **fields, "credential": credential},
            )
            return _settled(client, _connected_account(answer))
        return _connected_account(
            _connect(named, client, _CONNECTIONS, fields, entry=entry)["result"]
        )
    mine = _model_connections(client, kind)
    if not mine:
        raise _error("provider_not_found", f"The Organization has no own {kind} account.")
    if len(mine) > 1:
        raise _error("provider_ambiguous", _several(kind, mine))
    path = f"{_CONNECTIONS}/{quote(str(mine[0].get('name')), safe='')}"
    if action == "remove":
        client.request("DELETE", path)
        return {"provider": kind, "removed": True}
    if action == "replace":
        answer = client.request("PUT", f"{path}/credential", payload={"credential": credential})
        return _settled(client, _connected_account(answer))
    signed_in = _signed_in(
        named,
        client,
        lambda: _completes_by_poll(client, kind),
        lambda port: client.request(
            "POST", f"{path}/authorize", payload=None if port is None else {"return_port": port}
        ),
    )
    return _settled(client, _connected_account(signed_in["result"]))


def _several(kind: object, mine: list[dict[str, Any]]) -> str:
    return (
        f"The Organization has more than one {kind} account: "
        f"{', '.join(str(item.get('name')) for item in mine)}. Manage them with "
        "`cayu cloud connections`."
    )


def _model_connections(client: CloudApiClient, kind: str | None = None) -> list[dict[str, Any]]:
    """The model connections, or only those of ``kind``."""

    listed = client.request("GET", _CONNECTIONS).get("items") or []
    return [
        item
        for item in listed
        if isinstance(item, dict)
        and item.get("category") == MODEL_CATEGORY
        and kind in {None, item.get("connector")}
    ]


def _connected_account(connection: Mapping[str, Any]) -> dict[str, Any]:
    """A model connection as the provider routes answer its account, with the link of a sign-in
    left to the portal."""

    code, said = _connection_error(connection.get("error"))
    link = connection.get("authorization_url")
    return {
        **({} if link is None else {"authorization_url": link}),
        "provider": connection.get("connector"),
        "status": connection.get("status"),
        "error": (
            {"code": code, "message": said}
            if connection.get("status") == "error" and (code or said)
            else None
        ),
        "added_at": connection.get("created_at"),
        "updated_at": connection.get("updated_at"),
        **({"external_id": connection["external_id"]} if "external_id" in connection else {}),
    }


# Text output


def render_providers(outcome: Mapping[str, Any]) -> str:
    """One row per provider: Cayu first, then each kind with a switch or an account."""

    result = outcome["result"]
    switched = {
        item["provider"]: item
        for item in result.get("providers") or []
        if isinstance(item, dict) and isinstance(item.get("provider"), str)
    }
    # Each kind's accounts: one, but an older Cloud's data may hold more, which all show.
    accounts: dict[str, list[Mapping[str, Any]]] = {}
    for item in result.get("accounts") or []:
        if isinstance(item, dict) and isinstance(item.get("provider"), str):
            accounts.setdefault(item["provider"], []).append(item)
    rows = []
    for name in dict.fromkeys([CAYU, *switched, *accounts]):
        provider = switched.get(name)
        enabled = (provider or {}).get("enabled")
        models = (provider or {}).get("models") or []
        # A model's own `on` stays as set while its provider is off, which serves none of them.
        in_use = sum(1 for model in models if model.get("on")) if enabled else 0
        rows.append(
            (
                _cell(name),
                "-" if provider is None else ("on" if enabled else "off"),
                "-" if provider is None else f"{in_use}/{len(models)}",
                ", ".join(_account_cell(item) for item in accounts.get(name, ())) or "-",
            )
        )
    return "\n".join(_table(("PROVIDER", "ON", "MODELS IN USE", "ACCOUNT"), rows))


def _account_cell(account: Mapping[str, Any]) -> str:
    code, _ = _connection_error(account.get("error"))
    return _cell(account.get("status")) + (f" ({_cell(code)})" if code else "")


def render_account(outcome: Mapping[str, Any]) -> str:
    result = outcome["result"]
    kind = _cell(result.get("provider"))
    if result.get("removed"):
        return f"{kind} was removed."
    url = result.get("authorization_url")
    if isinstance(url, str):
        return (
            f"{kind} is waiting for its sign-in. Open this link in a browser where you're signed "
            f"in to the Cayu Cloud portal as the same person, and approve it there:\n\n  {_cell(url)}"
        )
    return f"{kind}: {_account_cell(result)}"


def render_switch(outcome: Mapping[str, Any]) -> str:
    result = outcome["result"]
    return f"{_cell(result['provider'])} is {'on' if result['enabled'] else 'off'}."

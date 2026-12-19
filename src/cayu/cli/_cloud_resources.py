"""What a binding reaches, by kind of resource: `connections bind --resource KIND=VALUE`, and how
`bound`, `requests` and `approve` show and send a binding's resources.

The CLI knows two kinds itself, a GitHub App's `repository` and Slack's `channel`, and always
sends them as `repositories` and `channels`, the fields every Cloud with those kinds takes; a
Cloud from before channel claims refuses `channels` (`channel_claims_unavailable`). Any other
kind goes in `resources`, once the connection's entry in Cayu Cloud's connector catalog
(`resource_kinds`) is read: a Cloud without one, or one that refuses `resources`, predates
resources (`resources_unavailable`). `KIND=*`, alone, names every one of a kind, only where the
catalog allows it (`allows_all`); the built-in kinds never take it. Cloud checks every value.

`approve` reviews a request's resources as Cloud names them now (`GET .../resources`, or on a
Cloud from before it `.../channels` and the repositories as asked for), shows that and sends
exactly it. Cloud refuses an approval that isn't the request's.
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Iterable, Mapping, Sequence
from typing import Any
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_settings import _cell, _value_cell

REPOSITORY = "repository"
CHANNEL = "channel"
#: `KIND=*`: every resource of the kind, where the kind allows it.
ALL = "*"
#: The kinds the CLI knows without Cloud's catalog, and the field every Cloud takes them in.
BUILT_IN = {REPOSITORY: "repositories", CHANNEL: "channels"}
#: A kind's id, as Cloud's catalog and `resources` name it.
_KIND = re.compile(r"[a-z][a-z0-9_]{0,31}")
#: How a Cloud refuses a field it doesn't know.
_CHANNELS_UNKNOWN = ("body.channels", "extra_forbidden")
_RESOURCES_UNKNOWN = ("body.resources", "extra_forbidden")

CHANNEL_CLAIMS_UNAVAILABLE = (
    "This Cayu Cloud predates channel claims, so it can't bind channels. Bind the slot without "
    "--resource channel=...; its Agent then hears no mentions, though its scopes still govern "
    "its Slack calls. Nothing was bound."
)
RESOURCES_UNAVAILABLE = (
    "This Cayu Cloud predates resources of kinds other than GitHub repositories and Slack "
    "channels, so it can't bind {kinds}. Nothing was bound."
)
_RESOURCE_HELP = (
    "A resource the binding reaches, as KIND=VALUE; repeat. repository=OWNER/NAME (or "
    "OWNER/*) for a GitHub App, which needs at least one; channel='#name' or a channel ID "
    "for Slack, whose mentions there the Agent hears, the app being in the channel; or any "
    "kind the connection's connector names in Cayu Cloud's catalog (`cayu cloud connectors` "
    "lists each one's resource_kinds). KIND=* names every one of a kind, where the kind allows "
    "it. A kind left out grants none of it; binding again replaces them."
)


def add_resource_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--resource",
        action="append",
        type=resource_argument,
        metavar="KIND=VALUE",
        help=_RESOURCE_HELP,
    )


def resource_argument(text: str) -> tuple[str, str]:
    """`--resource KIND=VALUE`: a kind's id and one value, or `*` for all of it."""

    kind, equals, value = text.partition("=")
    value = value.strip()
    if not equals or _KIND.fullmatch(kind) is None or not value:
        raise argparse.ArgumentTypeError(
            "give KIND=VALUE, such as repository=acme/web or channel=#support, or KIND=* for "
            "every one of a kind that allows it"
        )
    return kind, value


def asked(
    repositories: Sequence[str] | None, resources: Sequence[tuple[str, str]] | None
) -> dict[str, list[str]]:
    """What a bind names by kind: `--repository` values are the kind `repository`."""

    named: dict[str, list[str]] = {}
    if repositories:
        named[REPOSITORY] = list(repositories)
    for kind, value in resources or ():
        named.setdefault(kind, []).append(value)
    return named


def bind_fields(
    client: CloudApiClient,
    connection: str,
    repositories: Sequence[str] | None,
    resources: Sequence[tuple[str, str]] | None,
) -> dict[str, Any]:
    """The fields of a bind that name its resources: the built-in kinds in `repositories` and
    `channels`, any other in `resources`, once the connection's catalog is read. A `--resource`
    `KIND=*` is refused here, before anything is sent, where the catalog doesn't allow it;
    `--repository` values are sent as before."""

    fields: dict[str, Any] = {}
    for kind, values in asked(repositories, resources).items():
        if kind in BUILT_IN:
            fields[BUILT_IN[kind]] = list(values)
        else:
            fields.setdefault("resources", {})[kind] = list(values)
    others = fields.get("resources", {})
    kinds = connection_kinds(client, connection) if others else {}
    if kinds is None:
        raise command_error(
            "resources_unavailable", RESOURCES_UNAVAILABLE.format(kinds=_kinds(others))
        )
    for kind, values in asked(None, resources).items():
        if ALL in values and (
            kind in BUILT_IN or len(values) > 1 or kinds.get(kind, {}).get("allows_all") is not True
        ):
            raise command_error(
                "resource_all_not_allowed",
                "A GitHub App binding has no repository=*: name each repository, or OWNER/* for "
                "every one of an owner the App is installed on. Nothing was bound."
                if kind == REPOSITORY
                else "A Slack binding has no channel=*: name each channel. Nothing was bound."
                if kind == CHANNEL
                else f"{kind}=* names every one of the kind, alone, only where its connector "
                "allows it: name each one. Nothing was bound.",
            )
    return fields


def bind_refused(exc: CloudApiError, fields: Mapping[str, object]) -> Exception | None:
    """What a bind refused for naming a field this Cloud doesn't take says instead."""

    if "channels" in fields and _CHANNELS_UNKNOWN in exc.rejected_fields:
        return command_error("channel_claims_unavailable", CHANNEL_CLAIMS_UNAVAILABLE)
    resources = fields.get("resources")
    if isinstance(resources, Mapping) and _RESOURCES_UNKNOWN in exc.rejected_fields:
        return command_error(
            "resources_unavailable", RESOURCES_UNAVAILABLE.format(kinds=_kinds(map(str, resources)))
        )
    return None


def asked_in_words(named: Mapping[str, Sequence[str]]) -> list[str]:
    """Each kind a bind names and its values, in words: `repositories acme/web`."""

    return [f"{_label(kind)} {', '.join(values)}" for kind, values in named.items() if values]


def connection_kinds(
    client: CloudApiClient, connection: str
) -> dict[str, Mapping[str, Any]] | None:
    """The kinds of resource a binding to the connection names, by id, from Cloud's catalog:
    the connection's record answers them to developers and admins, and `GET /v1/connectors` to
    anyone. None for a Cloud without a catalog."""

    record = client.request("GET", f"/v1/connections/{quote(connection, safe='')}")
    kinds = record.get("resource_kinds")
    if not isinstance(kinds, list):
        items = client.request("GET", "/v1/connectors").get("items")
        if not isinstance(items, list) or not items:
            return None
        described = {
            item.get("id"): item.get("resource_kinds")
            for item in items
            if isinstance(item, Mapping)
        }
        if len(described) < len(items) or not all(
            isinstance(value, list) for value in described.values()
        ):
            return None
        kinds = described.get(record.get("connector")) or []
    return {kind["id"]: kind for kind in kinds if isinstance(kind, Mapping) and "id" in kind}


def named_resources(item: Mapping[str, Any], *, ids: bool = False) -> dict[str, list[str]]:
    """What a binding or request names, by kind: its `resources`, with the built-in kinds from
    `repositories` and `channels`, which a Cloud of any release answers (a binding's channels
    by name, each `#name`, or with ``ids`` `#name (ID)`; a request's as asked for)."""

    named: dict[str, list[str]] = {}
    resources = item.get("resources")
    if isinstance(resources, Mapping):
        for kind, values in resources.items():
            if isinstance(values, list) and values:
                named[str(kind)] = [str(value) for value in values]
    if item.get("repositories"):
        named[REPOSITORY] = [str(value) for value in item["repositories"]]
    if item.get("channels"):
        named[CHANNEL] = [
            (_channel_named(channel) if ids else f"#{channel.get('name')}")
            if isinstance(channel, Mapping)
            else str(channel)
            for channel in item["channels"]
        ]
    return named


def resources_cell(item: Mapping[str, Any]) -> str:
    """A binding's or request's resources for a table cell, `kind: values` by kind; `-` for
    none."""

    named = named_resources(item)
    if not named:
        return "-"
    return _value_cell("; ".join(f"{kind}: {', '.join(values)}" for kind, values in named.items()))


def grant_words(request: Mapping[str, Any]) -> str:
    """A request's resources after its scopes, in words, every one named: as the review named
    them (``reviewed``) where there is one, else as the request names them."""

    reviewed = request.get("reviewed")
    named = (
        {kind: [_reviewed_named(kind, item) for item in items] for kind, items in reviewed.items()}
        if isinstance(reviewed, Mapping)
        else named_resources(request, ids=True)
    )
    return "".join(
        f"; {_label(kind)}: {', '.join(_shown(value) for value in values)}"
        for kind, values in named.items()
    )


def renamed(request: Mapping[str, Any]) -> list[str]:
    """The reviewed resources asked for by another name than the service's: `#help is
    #support (C0...)`. Repositories are sent as asked for, so none is."""

    reviewed = request.get("reviewed")
    if not isinstance(reviewed, Mapping):
        return []
    return [
        f"{_shown(item['requested'])} is {_shown(_reviewed_named(kind, item))}"
        for kind, items in reviewed.items()
        if kind != REPOSITORY
        for item in items
        if str(item["requested"]).lower()
        not in {str(item["id"]).lower(), str(item["name"]).lower(), f"#{item['name']}".lower()}
    ]


def reviewed(client: CloudApiClient, path: str, request: Mapping[str, Any]) -> dict[str, list[Any]]:
    """A pending request's resources as Cloud names them now, by each kind it asks for, for the
    approval to show and send: `GET .../resources`, or on a Cloud from before it Slack's names
    for its channels (`.../channels`) and its repositories as asked for. A request that names
    none is reviewed with no call; one whose review names none of a kind it asks for is
    refused, so no kind it asks for is left out unseen."""

    named = named_resources(request)
    if not named:
        return {}
    try:
        answer = client.request("GET", f"{path}/resources")
    except CloudApiError as exc:
        if not route_missing(exc):
            raise
        found = _reviewed_before_resources(client, path, named)
    else:
        given = answer.get("resources")
        given = given if isinstance(given, Mapping) else {}
        found = {
            kind: [
                _reviewed_item(item) for item in given.get(kind) or () if isinstance(item, Mapping)
            ]
            for kind in named
        }
    missing = [kind for kind in named if not found.get(kind)]
    if missing:
        raise command_error(
            "resource_review_unavailable",
            f"Cayu Cloud names no {', '.join(map(_label, missing))} for this request now, so it "
            "can't be approved as it asks. Nothing was approved: decline it, or review it in the "
            "portal.",
        )
    return found


def approval_fields(
    request: Mapping[str, Any], found: Mapping[str, Sequence[Any]]
) -> dict[str, Any]:
    """What an approval sends of a request's resources, exactly as the review named them: the
    built-in kinds as `repositories` (always, as before resources) and `channels`, any other in
    `resources`."""

    fields: dict[str, Any] = {
        "repositories": [str(item["requested"]) for item in found[REPOSITORY]]
        if REPOSITORY in found
        else list(request.get("repositories") or [])
    }
    for kind, items in found.items():
        if kind == CHANNEL:
            fields["channels"] = [
                {
                    "id": item["id"],
                    "name": item["name"],
                    "private": item["details"].get("private") is True,
                }
                for item in items
            ]
        elif kind != REPOSITORY:
            fields.setdefault("resources", {})[kind] = list(items)
    return fields


def route_missing(exc: CloudApiError) -> bool:
    """Whether Cloud answered as one without the route: a bare 404 (FastAPI's "Not Found"), or
    405. A structured refusal, even with a code this CLI doesn't know, came from a route Cloud
    serves."""

    return exc.status_code == 405 or (
        exc.status_code == 404
        and not exc.structured
        and exc.code is None
        and exc.detail in {None, "Not Found"}
    )


def command_error(category: str, message: str) -> Exception:
    from cayu.cli.cloud import CloudCommandError

    return CloudCommandError(category, message)


def _reviewed_before_resources(
    client: CloudApiClient, path: str, named: Mapping[str, Sequence[str]]
) -> dict[str, list[Any]]:
    """A request's resources reviewed by a Cloud from before `.../resources`: its repositories
    as asked for, and its channels as Slack names them now (`.../channels`)."""

    others = [kind for kind in named if kind not in BUILT_IN]
    if others:
        raise command_error(
            "resource_review_unavailable",
            f"This Cayu Cloud predates resources, so it can't review this request's "
            f"{_kinds(others)} from the command line. Nothing was approved.",
        )
    found: dict[str, list[Any]] = {}
    if REPOSITORY in named:
        found[REPOSITORY] = [
            {"requested": value, "id": value, "name": value, "details": {}}
            for value in named[REPOSITORY]
        ]
    if CHANNEL in named:
        try:
            answer = client.request("GET", f"{path}/channels")
        except CloudApiError as exc:
            if not route_missing(exc):
                raise
            raise command_error(
                "channel_review_unavailable",
                "This Cayu Cloud can't name a request's channels as Slack does, so they can't be "
                "reviewed from the command line: approve it in the portal. Nothing was approved.",
            ) from None
        found[CHANNEL] = [
            _reviewed_item({**item, "details": {"private": item.get("private") is True}})
            for item in answer.get("items") or ()
            if isinstance(item, Mapping)
        ]
    return found


def _reviewed_item(item: Mapping[str, Any]) -> dict[str, Any]:
    details = item.get("details")
    return {
        "requested": item.get("requested"),
        "id": item.get("id"),
        "name": item.get("name"),
        "details": dict(details) if isinstance(details, Mapping) else {},
    }


def _reviewed_named(kind: str, item: Mapping[str, Any]) -> str:
    """A reviewed resource as it is sent: a channel `#name (ID)`, private ones said to be; a
    repository as asked for; another `name (id)`; "all" for every one."""

    if item.get("id") == ALL:
        return "all"
    if kind == CHANNEL:
        return _channel_named({**item["details"], "id": item.get("id"), "name": item.get("name")})
    if kind == REPOSITORY:
        return str(item.get("requested"))
    if item.get("name") == item.get("id"):
        return str(item.get("id"))
    return f"{item.get('name')} ({item.get('id')})"


def _channel_named(channel: Mapping[str, Any]) -> str:
    """A channel as Slack names it: `#name (ID)`, or `#name (ID, private)`."""

    private = ", private" if channel.get("private") else ""
    return f"#{channel.get('name')} ({channel.get('id')}{private})"


def _label(kind: str) -> str:
    """A kind in a sentence: the built-in ones by their field, any other by its id."""

    return BUILT_IN.get(kind, f"{kind} resources")


def _kinds(kinds: Iterable[str]) -> str:
    return ", ".join(map(_label, kinds))


def _shown(value: object) -> str:
    """A value a service named, safe for the terminal."""

    return _cell(str(value), limit=200)

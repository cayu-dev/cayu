"""`cayu cloud connectors` and `cayu cloud connections`: an Organization's connections.

A connection is one of the Organization's authorized model credentials or app connectors
(`team-anthropic`, `warehouse`), which its Agents use through Cayu Cloud without ever holding
the credential. Developers and admins add connections and bind them to an Agent's slots; only an
admin changes which Agents may use one, rotates its credential or removes it.

Credentials are read from files, never from the command line: `--key-file PATH` for an API key,
`--credential FIELD=@PATH` for a field kept in a file (a private key) and `--credential
FIELD=VALUE` only for a one-line field that isn't secret (`account`, `user`, a GitHub App's
`app_id`, SAP's `base_url`), as Cloud's `GET /v1/connectors` describes each connector's fields.
No answer ever holds a credential. `connections check` asks Cloud to test a connection that can
be checked, such as SAP or a GitHub App, and prints each service's result. Cloud answers a check,
and the add or rotate it runs, even when it failed: a command whose answer leaves the connection
`error` fails (`ConnectionCheckFailedError`), and one whose check only couldn't finish
(`check_error` on a connection that isn't `error`), or hasn't run yet (a Bedrock role's
`not_checked`, until Cloud's Gateway checks it), succeeds with a warning. A GitHub App's
binding names the repositories its slot may call with `bind --repository OWNER/NAME` (or
`OWNER/*`), which Cloud checks with GitHub; `connections repositories NAME` lists those the App
reaches. `bind --resource KIND=VALUE` names any kind of resource a binding reaches
(`_cloud_resources`): `repository=OWNER/NAME` is the same as `--repository`, and a Slack
binding claims the channels whose mentions its Agent hears with `channel='#NAME'`.
`connections bound` prints an Agent's bound slots and the ones its serving Release declares
but nobody bound. `connections github-events enable NAME` has Cloud point the GitHub App's one
webhook at itself with a new secret, which nobody sees, so the App's events reach the Agents
whose handlers take them; `--replace` moves a webhook that goes elsewhere, and running it again
rotates the secret.

A connector that signs in (Slack) takes no credential: an admin adds it without one, or starts
its sign-in again with `connections authorize`, and Cloud answers the link where the person
approves it, which these commands print and open. They then wait for the sign-in to come back
to them and complete it (`_cloud_sign_in`), or, with `--no-wait`, leave it to the portal. One
signed in through the install's Nango (`completion: "poll"`) comes back to nobody: the command
asks Cloud to complete it until the person has approved it. One that signs in with a device code
also answers the `user_code` the person enters on the linked page, which the command prints
before it opens the page.
A connector the catalog lists with `"auth": "none"` takes neither: `add` creates it ready, with
no return port and no wait.

`connections activity` lists the calls Agents made through a connection, newest first, since
`--since` (a duration such as `7d` or a time with its offset; Cloud's default is the last 24
hours), a page at a time: the answer's `next_cursor` goes on with `--cursor`, given with the
`--since` instant the answer names so every page reads the same window.

`connections remove` ends Cayu's access through the connection. Where Cloud answers that the
account's grant stays at the provider (`grant_kept_at_provider`: a connector signed in through an
app other installs share), it says so, with the provider's page where the person removes the
app; `--json` prints the answer as Cloud gave it. An older Cloud answers 204 and nothing more.

A person's own connection is their own account on a connector that takes one (`personal` in
`GET /v1/connectors`, such as Snowflake): only they see it, and an Agent uses it only while they
are the one asking. `connections connect --own CONNECTOR` adds yours, with its credential or
its sign-in as `add` takes them, and `--own CONNECTOR` on `list`, `authorize`, `activity` and
`remove` reads, reconnects or removes it (`/v1/me/connections`). `bind SLOT --asker --connector
CONNECTOR` binds an Agent's slot to the asking person's own connection, which `bound` shows as
"each person's own CONNECTOR"; an admin turns own connections to a connector off or on with
`cayu cloud connectors personal CONNECTOR --off` or `--on`.

Who may bind a connection is its admin's choice: `add --binding approval` (Cloud's default) makes
each developer's binding wait for an admin's approval, `--binding free` lets developers bind it
directly, and `connections binding NAME RULE` changes it; `connectors personal CONNECTOR
--asker-binding RULE` does the same for slots bound to people's own connections. An API key's
binding always waits. Cloud answers a binding that waits with 202 and the request, which `bind`
prints as not bound yet and exits `EXIT_BINDING_PENDING`. `connections requests` lists what
waits, and an admin signed in as a person decides one with `approve REQUEST_ID`, which sends
the grant it read and showed (`--yes` skips asking), or `decline REQUEST_ID`. `bound` shows an
Agent's slots that wait.

`cayu cloud models list` shows an Agent's model slots; `connections bind SLOT --model MODEL` binds
one to an approved model and `connections unbind SLOT --model` unbinds it, so new sessions use
the slot's default.
"""

from __future__ import annotations

import argparse
import contextlib
import re
import sys
import webbrowser
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, TypeGuard
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_api_keys import API_KEY_PREFIX
from cayu.cli._cloud_compass import _invalid_here
from cayu.cli._cloud_compass_probes import _positive_whole_number
from cayu.cli._cloud_connector_tools import (
    add_connector_tools_parser,
    add_run_tool_parser,
    connector_tools_command,
    run_tool_command,
)
from cayu.cli._cloud_diagnostics import safe_text
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_resources import (
    add_resource_argument,
    approval_fields,
    asked,
    asked_in_words,
    bind_fields,
    bind_refused,
    grant_words,
    renamed,
    resources_cell,
    reviewed,
    route_missing,
)
from cayu.cli._cloud_settings import _cell, _table, _value_cell
from cayu.cli._cloud_sign_in import (
    DEFAULT_SIGN_IN_WAIT_SECONDS,
    LINK_REUSED,
    SignInLinkReused,
    SignInLinkShared,
    SignInMayHaveCompleted,
    SignInReturn,
    SignInTimedOut,
    connected,
    polled,
    returning_state,
)

_CONNECTIONS = "/v1/connections"
#: The Organization's binding requests: the bindings that wait for an admin's approval.
_BINDING_REQUESTS = "/v1/connection-binding-requests"
#: A bind answer's `status` while the binding waits for an admin (Cloud answers it 202).
PENDING_APPROVAL = "pending_approval"
#: `connections bind`'s exit status when Cloud keeps the binding waiting for an admin: nothing
#: is bound yet, so a script must not read it as done.
EXIT_BINDING_PENDING = 3
#: Who may bind a connection: developers directly (`free`), or each after an admin's approval.
BINDING_RULES = ("approval", "free")
#: The states `connections requests --state` lists; `all` lists every one.
REQUEST_STATES = ("pending", "approved", "declined", "withdrawn", "all")
#: The `connections` actions on binding approvals, which a Cayu Cloud from before them lacks.
APPROVAL_ACTIONS = frozenset({"requests", "approve", "decline", "binding"})
#: The caller's own connections, one per connector.
_OWN_CONNECTIONS = "/v1/me/connections"
_OWN_HELP = (
    "Your own connection to CONNECTOR, given as NAME: only you see it, and an Agent uses it "
    "only while you are the one asking."
)
#: The `connections` actions on one Agent's slots, which name the Agent with --application.
AGENT_ACTIONS = frozenset({"bound", "bind", "unbind", "run-tool"})
#: For a Cayu Cloud whose `GET /v1/connectors` doesn't describe each connector's fields (one from
#: before it did): the credential fields that aren't secret, which --credential may give as
#: FIELD=VALUE; every other field is read from a file (FIELD=@PATH).
PLAIN_FIELDS = frozenset(
    {
        "account",
        "user",
        "app_id",
        "base_url",
        "token_url",
        "client_id",
        "oauth_scope",
        "sap_client",
    }
)
#: For such a Cayu Cloud, the credential fields its connectors take; an error names only these,
#: since anything else given as a field name may be a mistyped secret.
KNOWN_FIELDS = PLAIN_FIELDS | {
    "api_key",
    "private_key",
    "client_secret",
    "client_certificate",
    "client_key",
    "ca_bundle",
}


#: Cloud's always-mounted answer to whether its connections are on (`{"enabled": bool}`).
CONNECTIONS_STATUS = "/v1/connections-status"
CONNECTIONS_DISABLED = "connections_disabled"
CONNECTIONS_DISABLED_MESSAGE = "Connections are turned off in this Cayu Cloud installation."
CONNECTIONS_UNAVAILABLE = (
    "This Cayu Cloud doesn't serve connections: they're turned off in this installation, or "
    "it predates them."
)
REPOSITORY_LISTING_UNAVAILABLE = (
    "This Cayu Cloud can't list a connection's repositories: it predates that. Name them with "
    "`bind --repository OWNER/NAME` as the App's installations in GitHub show them."
)
OWN_UNAVAILABLE = (
    "This Cayu Cloud doesn't serve people's own connections: it predates them, or connections "
    "are turned off there."
)
APPROVALS_UNAVAILABLE = (
    "This Cayu Cloud doesn't serve binding approvals: it predates them, and binds every "
    "connection at once."
)
BINDING_RULE_UNAVAILABLE = (
    "This Cayu Cloud doesn't take who may bind a connection: it predates binding approvals, and "
    "binds every connection at once. Leave out {flag}."
)
GITHUB_EVENTS_UNAVAILABLE = (
    "This Cayu Cloud can't set a GitHub App's webhook: it predates GitHub App events."
)
ACTIVITY_PAGING_UNAVAILABLE = (
    "This Cayu Cloud doesn't page a connection's activity, so --cursor can't go on: list it "
    "without --cursor, narrowing it with --since and --limit."
)

# Any whole number of minutes, hours or days back; one past the earliest time Python's
# datetime holds is refused here, and Cloud judges the rest.
_DURATION = re.compile(r"([1-9][0-9]*)([mhd])")
#: A connection's `error` code, alone or before its message (`role_not_assumable: AWS ...`).
_ERROR_CODE = re.compile(r"[a-z][a-z0-9_]*")
_CODED_ERROR = re.compile(r"(?P<code>[a-z][a-z0-9_]*)(?:: (?P<said>.+))?", re.DOTALL)
_DURATION_UNITS = {"m": "minutes", "h": "hours", "d": "days"}
#: Cloud's refusal of repositories a GitHub App isn't installed on, which names every one.
_UNREACHABLE = re.compile(r"(?P<head>.+? can't reach )(?P<names>.+?)(?P<tail>: it isn't .+)")
#: How many of them the CLI repeats; the rest are counted, and Cloud's message stays short.
_NAMED_REPOSITORIES = 5
#: The longest Cloud message (a refusal's, a binding's warning) the CLI repeats.
_MESSAGE_LIMIT = 512
#: Where a removal kept the account's grant at the provider: `{"provider", "access_url"}`, or null.
_GRANT_KEPT = "grant_kept_at_provider"


class CredentialArgumentError(ValueError):
    """A credential argument names no field, or its file can't be read."""


class ConnectionCheckFailedError(CloudApiError):
    """Cloud answered a check, add, rotate or sign-in with the connection in error;
    `details` carries the connection, with each service's result where it was checked."""

    def __init__(self, result: dict[str, Any]) -> None:
        name = result.get("name")
        check_error = result.get("check_error") or None
        checked = _check_said(result)
        if check_error is not None and check_error not in _TRANSIENT_CHECK_ERRORS:
            # This check set the connection to error, for the reason it names.
            code, message = check_error, f"{name} is in error: {checked}"
        else:
            # The connection was in error before: its own reason, then the check's, if any.
            error_code, said = _connection_error(result.get("error"))
            code = error_code or check_error
            message = f"{name} is in error" + (f" ({error_code})" if error_code else "")
            message += f": {said}" if said else ""
            message += "" if message.endswith(".") else "."
            message += (
                f" The check also couldn't finish: {checked}"
                if checked is not None
                else f" See it with `cayu cloud connections show {name}`."
            )
        super().__init__("connection_check_failed", message, code=code)
        self.details: dict[str, Any] = {"result": result}


@dataclass(frozen=True)
class CredentialFields:
    """The credential fields a connection's connector takes, and those of them --credential may
    give as FIELD=VALUE."""

    known: Collection[str]
    plain: Collection[str]
    #: The fields that aren't secret but span lines (a PEM certificate), read from a file too.
    multiline: Collection[str] = ()
    #: The connector, where Cloud described its fields; None for the lists above.
    connector: str | None = None


_OLDER_CLOUD_FIELDS = CredentialFields(known=KNOWN_FIELDS, plain=PLAIN_FIELDS)


def add_connections_parsers(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
    *,
    seconds: Callable[[str], float],
) -> None:
    connectors = commands.add_parser(
        "connectors",
        help="List the connectors this Cayu Cloud offers, or a connector package's tools.",
        description="List the connectors this install offers: what a connection can be made to.",
    )
    connector_actions = add_connector_tools_parser(connectors)
    personal = connector_actions.add_parser(
        "personal",
        help="Let people connect their own account to a connector, or stop them (admins).",
        description=(
            "Turn people's own connections to CONNECTOR on or off for the Organization, and set "
            "who may bind an Agent's slot to them; either or both. Off, nobody adds or "
            "reconnects one, and Cayu Cloud refuses the Agents' calls through those there are "
            "(connector_personal_off); each person can still remove theirs."
        ),
    )
    personal.add_argument("connector", help="A connector that takes a person's own account.")
    turned = personal.add_mutually_exclusive_group()
    turned.add_argument("--on", action="store_true", help="Let people connect their own.")
    turned.add_argument("--off", action="store_true", help="Stop people's own connections.")
    personal.add_argument(
        "--asker-binding",
        choices=BINDING_RULES,
        help=(
            "Who may bind a slot to people's own connections to it: `approval` (the default), "
            "each developer's binding waits for an admin, or `free`, developers bind directly."
        ),
    )
    personal.add_argument(
        "--json", action="store_true", help="Print the JSON envelope instead of a sentence."
    )
    personal.set_defaults(_cloud_render=render_personal)
    connections = commands.add_parser(
        "connections",
        help="Add, list, bind, change or remove the Organization's connections; read their calls.",
        description=(
            "Manage the Organization's connections: its model credentials and app connectors, "
            "which Agents use through Cayu Cloud without holding the credential."
        ),
    )
    actions = connections.add_subparsers(dest="connections_command", required=True)
    listed = actions.add_parser(
        "list",
        help="List the Organization's connections, or with --own yours.",
        description=(
            "List the Organization's connections, never their credentials. Bind one to an "
            "Agent's slot with `cayu cloud connections bind`. With --own, list your own "
            "connections, which only you see."
        ),
    )
    listed.add_argument("--own", action="store_true", help="List your own connections.")
    show = actions.add_parser(
        "show",
        help="Show one connection.",
        description=(
            "Show one connection: its connector, status, scopes and the Agents that may use it. "
            "See its bindings with `cayu cloud connections bound --application AGENT`."
        ),
    )
    show.add_argument("name")

    add = actions.add_parser(
        "add",
        help="Add a connection with its credential, or one that signs in.",
        description=(
            "Add a connection to CONNECTOR under --name. A developer names the Agents that may "
            "use it with --agent; an admin who names none makes it available to every Agent. "
            "A connector that signs in (slack) takes no credential and only an admin adds it: "
            "the command opens the link where you approve it and waits until it is connected."
        ),
    )
    add.add_argument("connector", help="The connector, from `cayu cloud connectors`.")
    add.add_argument("--name", required=True, help="The connection's name, such as team-anthropic.")
    _add_credential_arguments(add, required=False)
    add.add_argument(
        "--scope", action="append", help="A scope it may hold; repeat. None: all it can hold."
    )
    add.add_argument("--agent", action="append", help="An Agent that may use it; repeat for each.")
    add.add_argument(
        "--binding",
        choices=BINDING_RULES,
        help=(
            "Who may bind it to an Agent's slot: `approval` (Cayu Cloud's default), each "
            "developer's binding waits for an admin, or `free`, developers bind it directly "
            "(admins choose it). An API key's binding always waits."
        ),
    )
    _add_sign_in_output(add, seconds)

    connect = actions.add_parser(
        "connect",
        help="Connect your own account to a connector (--own).",
        description=(
            "Connect your own account to CONNECTOR, one per connector, which Cayu Cloud names: "
            "only you see it, and an Agent whose slot is bound to the asking person's own "
            "connection uses it only while you are the one asking. Give its credential as "
            "`add` takes one, or, for a connector that signs in, approve it in the browser "
            "the command opens. Any person of the Organization can, unless an admin turned "
            "own connections to the connector off."
        ),
    )
    connect.add_argument(
        "connector", help="A connector that takes your own account, from `cayu cloud connectors`."
    )
    connect.add_argument(
        "--own",
        action="store_true",
        required=True,
        help="Your own connection, not the Organization's (required).",
    )
    _add_credential_arguments(connect, required=False)
    connect.add_argument(
        "--scope", action="append", help="A scope it may hold; repeat. None: all it can hold."
    )
    _add_sign_in_output(connect, seconds)

    authorize = actions.add_parser(
        "authorize",
        help="Start a connection's sign-in again (admins; anyone for their own).",
        description=(
            "Start the sign-in of a connection that signs in again: to finish a pending one, "
            "retry one in error, or reconnect a ready one. Opens a new link where you approve "
            "it and waits until it is connected. With --own, your own connection to the "
            "connector NAME."
        ),
    )
    authorize.add_argument("name")
    _add_own_argument(authorize)
    _add_sign_in_output(authorize, seconds)

    agents = actions.add_parser(
        "agents",
        help="Choose which Agents may use a connection (admins).",
        description="Make the connection available to exactly these Agents, or to every Agent.",
    )
    agents.add_argument("name")
    which = agents.add_mutually_exclusive_group(required=True)
    which.add_argument("--agent", action="append", help="An Agent that may use it; repeat.")
    which.add_argument("--all", action="store_true", help="Every Agent of the Organization.")

    binding = actions.add_parser(
        "binding",
        help="Choose who may bind a connection (admins).",
        description=(
            "Set who may bind the connection to an Agent's slot from now on: `approval`, each "
            "developer's binding waits for an admin, or `free`, developers bind it directly. "
            "Bindings already waiting keep waiting for an admin; an API key's always wait."
        ),
    )
    binding.add_argument("name")
    binding.add_argument("rule", choices=BINDING_RULES)

    requests = actions.add_parser(
        "requests",
        help="List the bindings that wait for an admin's approval.",
        description=(
            "List the Organization's binding requests, newest first: the Agent, slot and "
            "connection of each, the scopes and repositories it would grant, who asked and "
            "when, and whether it replaced an earlier request. Pending ones unless --state "
            "names another. An admin decides one with `cayu cloud connections approve` or "
            "`decline`."
        ),
    )
    requests.add_argument("--application", help=f"Only this Agent's. {APPLICATION_HELP}")
    requests.add_argument(
        "--state", choices=REQUEST_STATES, help="Only requests in this state (default: pending)."
    )
    requests.add_argument(
        "--json", action="store_true", help="Print the JSON envelope instead of a table."
    )
    requests.set_defaults(_cloud_render=render_requests)

    approve = actions.add_parser(
        "approve",
        help="Approve a binding that waits, binding its slot (admins).",
        description=(
            "Read the binding request, show the exact grant it asks for (connection, scopes, "
            "repositories) and, once you confirm, approve that grant: Cayu Cloud binds the "
            "slot only to it, and refuses with binding_request_changed if it isn't the "
            "request's. Only an admin signed in as a person decides; an API key is refused "
            "person_required."
        ),
    )
    approve.add_argument("request_id", metavar="REQUEST_ID")
    approve.add_argument(
        "--yes",
        action="store_true",
        help="Approve without asking; the grant sent is still the one read from Cayu Cloud.",
    )
    approve.add_argument(
        "--json", action="store_true", help="Print the JSON envelope instead of a sentence."
    )
    approve.set_defaults(_cloud_render=render_decided)

    decline = actions.add_parser(
        "decline",
        help="Decline a binding that waits; its slot stays as it was (admins).",
        description=(
            "Decline the binding request: its slot stays as it was. Only an admin signed in as "
            "a person decides; an API key is refused person_required."
        ),
    )
    decline.add_argument("request_id", metavar="REQUEST_ID")
    decline.add_argument(
        "--json", action="store_true", help="Print the JSON envelope instead of a sentence."
    )
    decline.set_defaults(_cloud_render=render_decided)

    rotate = actions.add_parser(
        "rotate",
        help="Replace a connection's credential (admins).",
        description="Replace the credential; the next call through the connection uses it.",
    )
    rotate.add_argument("name")
    _add_credential_arguments(rotate)

    activity = actions.add_parser(
        "activity",
        help="List the calls Agents made through a connection.",
        description=(
            "List the calls the Organization's Agents made through the connection, newest "
            "first: when, which Agent and slot, the method and path, the connector's status or "
            "why Cloud refused the call, and how long it took. Never a query, body or "
            "credential. Cloud keeps each call for its install's retention, 30 days by default. "
            "With --own, the calls through your own connection to the connector NAME."
        ),
    )
    activity.add_argument("name")
    _add_own_argument(activity)
    activity.add_argument(
        "--since",
        type=_since,
        metavar="DURATION|TIME",
        help=(
            "Only calls since then: a duration back from now (30m, 24h, 7d) or a time with "
            "its offset (2026-11-19T09:00:00Z). Cayu Cloud decides when it is left out."
        ),
    )
    activity.add_argument(
        "--limit",
        type=_positive_whole_number,
        metavar="N",
        help="At most N calls; Cayu Cloud decides when it is left out.",
    )
    activity.add_argument(
        "--cursor",
        help="Go on after an earlier listing, from its next_cursor, with the --since it printed.",
    )
    activity.add_argument(
        "--json", action="store_true", help="Print the JSON envelope instead of a table."
    )
    activity.set_defaults(_cloud_render=render_activity)

    check = actions.add_parser(
        "check",
        help="Test a connection and each service it reaches (admins).",
        description=(
            "Ask Cloud to test the connection now: that its credential signs in (a GitHub App's "
            "key reads the App), and, for SAP, one small read of each service it holds, "
            "printing each service's result. A rejected credential or certificate, or a host "
            "the install doesn't allow, sets the connection to error and the command fails; "
            "a host it couldn't reach leaves the status as it was, with a warning."
        ),
    )
    check.add_argument("name")
    check.add_argument(
        "--json", action="store_true", help="Print the JSON envelope instead of a table."
    )
    check.set_defaults(_cloud_render=render_check, _cloud_render_failure=render_check_failure)

    repositories = actions.add_parser(
        "repositories",
        help="List the repositories a GitHub App connection reaches.",
        description=(
            "List the repositories the connection's GitHub App is installed on, which a "
            "binding may name with `bind --repository`, and whether each is private."
        ),
    )
    repositories.add_argument("name")
    repositories.add_argument(
        "--json", action="store_true", help="Print the JSON envelope instead of a table."
    )
    repositories.set_defaults(_cloud_render=render_repositories)

    github_events = actions.add_parser(
        "github-events",
        help="Send a GitHub App connection's events to the Agents that take them (admins).",
        description=(
            "Have Cayu Cloud set the GitHub App's webhook, so the App's events reach the "
            "Agents whose on_connection_event handlers take them."
        ),
    )
    github_events_actions = github_events.add_subparsers(
        dest="github_events_command", required=True
    )
    enable = github_events_actions.add_parser(
        "enable",
        help="Point the App's webhook at Cayu Cloud with a new secret (admins, as a person).",
        description=(
            "Point the connection's GitHub App webhook at Cayu Cloud with a new secret, which "
            "Cloud keeps and never shows. Running it again rotates the secret. Then, in the "
            "App's settings on GitHub, tick the webhook Active, grant the read permission each "
            "event needs and subscribe to those events; each installation's owner accepts the "
            "new permissions."
        ),
    )
    enable.add_argument("name", metavar="CONNECTION")
    enable.add_argument(
        "--replace",
        action="store_true",
        help="Point the App's webhook here even where it goes elsewhere now.",
    )
    enable.add_argument(
        "--json", action="store_true", help="Print the JSON envelope instead of a sentence."
    )
    enable.set_defaults(_cloud_render=render_github_events)

    add_run_tool_parser(actions)

    remove = actions.add_parser(
        "remove",
        help="Remove a connection (admins; anyone for their own).",
        description=(
            "Remove the connection and forget its credential; unbind every Agent first. With "
            "--own, remove your own connection to the connector NAME: slots bound to the asking "
            "person's own connection refuse your requests until you connect again."
        ),
    )
    remove.add_argument("name")
    _add_own_argument(remove)
    remove.add_argument(
        "--json",
        action="store_true",
        help="Print the JSON envelope, also for a removal that kept a grant at the provider.",
    )
    remove.set_defaults(_cloud_render=render_removed)

    bound = actions.add_parser(
        "bound",
        help="List an Agent's bound slots and the slots it declares.",
        description=(
            "List the Agent's slots and the connection bound to each, the bindings that wait "
            "for an admin's approval, then the slots its serving Release declares that nobody "
            "bound yet. Bind one with `cayu cloud connections bind`."
        ),
    )
    bound.add_argument("--application", required=True, help=APPLICATION_HELP)
    bound.add_argument(
        "--json", action="store_true", help="Print the JSON envelope instead of a table."
    )
    bound.set_defaults(_cloud_render=render_bound)
    bind = actions.add_parser(
        "bind",
        help="Bind one of an Agent's slots to a connection, or its model slot to a model.",
        description=(
            "Bind the Agent's SLOT to CONNECTION, optionally to fewer of its scopes and to the "
            "resources it reaches by kind (a GitHub App's repositories, the Slack channels whose "
            "mentions the Agent hears, or another kind its connector names); with --asker "
            "--connector CONNECTOR, "
            "to the asking person's own connection to CONNECTOR, which each call uses for "
            "whoever is asking and refuses when nobody is; or, with --model, bind its model "
            "slot SLOT to an approved model, which new sessions use. A binding that waits for "
            f"an admin's approval binds nothing yet: the command says so and exits "
            f"{EXIT_BINDING_PENDING}."
        ),
    )
    bind.add_argument("slot")
    bind.add_argument("connection", nargs="?")
    bind.add_argument("--application", required=True, help=APPLICATION_HELP)
    bind.add_argument("--scope", action="append", help="A scope the binding uses; repeat.")
    bind.add_argument(
        "--repository",
        action="append",
        metavar="OWNER/NAME",
        help=(
            "A repository a GitHub App binding may call, or OWNER/* for every one of an owner "
            "the App is installed on; repeat. A GitHub App binding needs at least one. The same "
            "as --resource repository=OWNER/NAME."
        ),
    )
    add_resource_argument(bind)
    bind.add_argument(
        "--asker",
        action="store_true",
        help="Bind SLOT to the asking person's own connection to --connector, not a connection.",
    )
    bind.add_argument(
        "--connector", help="With --asker, the connector each person's own connection is to."
    )
    bind.add_argument(
        "--model", help="Bind the model slot SLOT to this approved model instead of a connection."
    )
    bind.add_argument(
        "--json", action="store_true", help="Print the JSON envelope, also for one that waits."
    )
    bind.set_defaults(_cloud_render=render_bind)
    unbind = actions.add_parser(
        "unbind",
        help="Unbind one of an Agent's slots.",
        description=(
            "Unbind the Agent's SLOT: its calls through it stop at once. An admin can then "
            "remove the connection with `cayu cloud connections remove`. With --model, unbind "
            "its model slot SLOT: new sessions use the slot's default."
        ),
    )
    unbind.add_argument("slot")
    unbind.add_argument("--application", required=True, help=APPLICATION_HELP)
    unbind.add_argument(
        "--model", action="store_true", help="Unbind the model slot SLOT, not a connection slot."
    )


def add_models_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    models = commands.add_parser(
        "models",
        help="List an Agent's model slots.",
        description=(
            "Read an Agent's model slots: the models it declares by name, and the approved "
            "model each one uses. Bind one with `cayu cloud connections bind SLOT --model MODEL`."
        ),
    )
    actions = models.add_subparsers(dest="models_command", required=True)
    listed = actions.add_parser(
        "list",
        help="List an Agent's model slots and approved models.",
        description=(
            "List the Agent's model slots: each one's model, whether it is bound or uses its "
            "default, whether the model is approved and whether the running Release declares "
            "the slot; then the approved models it can be bound to. An Agent that calls its "
            "own model provider rather than the Gateway isn't gated: its slots show "
            "`not gated`."
        ),
    )
    listed.add_argument("--application", required=True, help=APPLICATION_HELP)
    listed.add_argument(
        "--json", action="store_true", help="Print the JSON envelope instead of a table."
    )
    listed.set_defaults(_cloud_render=render_models)


def _add_own_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--own", action="store_true", help=_OWN_HELP)


def _add_credential_arguments(parser: argparse.ArgumentParser, *, required: bool = True) -> None:
    given = parser.add_mutually_exclusive_group(required=required)
    given.add_argument("--key-file", type=Path, help="A file holding the API key.")
    given.add_argument(
        "--credential",
        action="append",
        metavar="FIELD=@PATH|FIELD=VALUE",
        help="One credential field; @PATH reads it from a file. Repeat for each field.",
    )


def _add_sign_in_output(parser: argparse.ArgumentParser, seconds: Callable[[str], float]) -> None:
    parser.add_argument(
        "--json",
        action="store_true",
        help=(
            "Print the JSON envelope: the connected connection, or with --no-wait the link as "
            "the result's authorization_url (none for a connector signed in through the "
            "install's Nango)."
        ),
    )
    parser.add_argument(
        "--no-wait",
        action="store_true",
        help=(
            "Print the link and return: the portal finishes the sign-in, in a browser signed in "
            "to it as you. For scripts, or a terminal on another machine than the browser. A "
            "connector signed in through the install's Nango completes only while the command "
            "waits, so it is refused."
        ),
    )
    parser.add_argument(
        "--wait-seconds",
        type=seconds,
        default=DEFAULT_SIGN_IN_WAIT_SECONDS,
        help="How long to wait for the sign-in to come back (default: 600, as long as a link works).",
    )
    parser.add_argument(
        "--no-browser", action="store_true", help="Print the link without opening a browser."
    )
    parser.add_argument(
        "--port",
        type=_loopback_port,
        help=(
            "The port on 127.0.0.1 to wait on (default: any free one), for example one forwarded "
            "with `ssh -L PORT:127.0.0.1:PORT` from the computer with the browser. Not used by "
            "a connector signed in through the install's Nango, which nothing comes back from."
        ),
    )
    parser.set_defaults(_cloud_render=render_sign_in)


def _loopback_port(value: str) -> int:
    try:
        port = int(value)
    except ValueError:
        port = 0
    if not 1024 <= port <= 65535:
        raise argparse.ArgumentTypeError("must be a port from 1024 to 65535")
    return port


def render_sign_in(outcome: Mapping[str, Any]) -> str | None:
    """A sign-in as text: the connection it connected, or, for one left to the portal, the link
    to open. Any other result has no text form."""

    result = outcome["result"]
    if outcome.get("sign_in") == "completed":
        return "\n".join([connected(result), *_warning_lines(outcome)])
    if result.get("completion") == "poll":
        return (
            f"{result['name']} is waiting for its sign-in, which completes only while a command "
            f"waits for it. To connect it, run `{_again(result)}` without --no-wait, or connect "
            "it in the portal."
        )
    url = result.get("authorization_url")
    if not isinstance(url, str):
        return None
    opening = (
        f"{result['name']} keeps working until you sign in again. To reconnect it"
        if result.get("status") == "ready"
        else f"{result['name']} is waiting for its sign-in. To connect it"
    )
    return "\n".join(
        (
            f"{opening}, open this link in a browser where you're signed in to the Cayu Cloud "
            "portal as the same person, in the same Organization, that started it, and approve "
            "it there:",
            "",
            f"  {url}",
            "",
            f"The link works once, within 10 minutes. For a new one: {_again(result)}",
        )
    )


def render_models(outcome: Mapping[str, Any]) -> str:
    """An Agent's model slots as a table, then the models they can be bound to."""

    result = outcome["result"]
    # An Agent that calls its own model provider isn't gated by the Gateway, so Cloud answers no
    # approvals for it. Older Clouds don't say which provider an Agent uses.
    own_provider = result.get("model_provider") == "own"
    lines = _table(
        ("SLOT", "MODEL", "SOURCE", "APPROVED", "DECLARED"),
        [
            (
                str(item.get("slot")),
                item.get("model") or "-",
                str(item.get("source")),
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
    """What the Gateway serves each approved or slot model with, as a table under the slots."""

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


#: A connection check's own failures in words, for a Cayu Cloud that doesn't say them itself
#: (`check_message`).
_CHECK_ERRORS = {
    "host_unreachable": "The check couldn't reach the connection's host.",
    "token_url_unreachable": "The check couldn't reach the token URL.",
    "auth_failed": "SAP rejected the connection's credential; an admin should check or rotate it.",
    "certificate_rejected": (
        "SAP rejected the connection's client certificate; an admin should check or rotate it."
    ),
    "host_not_allowed": (
        "This Cayu Cloud doesn't allow the connection's host; an admin should fix base_url or "
        "ask the install's operator to allow it."
    ),
}
#: The check's failures that leave the connection's status as it was; every other one sets it
#: to error.
_TRANSIENT_CHECK_ERRORS = frozenset({"host_unreachable", "token_url_unreachable"})
#: The codes of a connection that is `error` only until a check that hasn't run yet: Cloud's
#: Gateway, not its API, checks a Bedrock role (`bedrock-role`).
_PENDING_CHECKS = {
    "not_checked": (
        "Waiting for Cayu Cloud's Gateway to check the role; read the connection again in a "
        "few minutes."
    ),
}


def render_check(outcome: Mapping[str, Any]) -> str:
    """A connection check as text: the connection's status, why the check itself couldn't
    finish when it couldn't, then one row per service."""

    result = outcome["result"]
    error = result.get("error")
    if isinstance(error, Mapping):
        error = error.get("message") or error.get("code")
    heading = f"{result.get('name')}: {result.get('status') or 'unknown'}"
    lines = [heading + (f" ({error})" if error else "")]
    if result.get("status") == "error" and (said := _check_said(result)) is not None:
        lines.append(said)
    lines.extend(_warning_lines(outcome))
    services = result.get("services") or []
    if services:
        lines.append("")
        lines.extend(
            _table(
                ("SERVICE", "RESULT", "DETAIL"),
                [
                    (
                        str(item.get("service")),
                        str(item.get("result")),
                        str(item.get("message") or item.get("status") or "-"),
                    )
                    for item in services
                ],
            )
        )
    return "\n".join(lines)


def render_check_failure(error: Mapping[str, Any]) -> str | None:
    """A check that left the connection in error, as `render_check` prints it; any other
    failure has no text form."""

    result = error.get("result")
    if error.get("category") != "connection_check_failed" or not isinstance(result, Mapping):
        return None
    return render_check({"result": result})


def _check_said(result: Mapping[str, Any]) -> str | None:
    """Why the check itself couldn't use the connection, in words with its code, and whether
    that left its status as it was; None where the check didn't fail."""

    check_error = result.get("check_error")
    if not check_error:
        return None
    said = result.get("check_message") or _CHECK_ERRORS.get(check_error, "The check failed.")
    then = (
        " The connection's status is unchanged; try again later."
        if check_error in _TRANSIENT_CHECK_ERRORS
        else ""
    )
    return f"{said} ({check_error}){then}"


def _connection_error(error: Any) -> tuple[str | None, str | None]:
    """A connection's `error` as its code and what it says in words: a mapping's `code` and
    `message`, or Cloud's string, a code alone or `code: message`. Only a string shaped like a
    code is taken for one; any other is only words."""

    if isinstance(error, Mapping):
        code, said = error.get("code"), error.get("message")
    elif isinstance(error, str) and (coded := _CODED_ERROR.fullmatch(error)):
        code, said = coded["code"], coded["said"]
    else:
        code, said = None, error
    return (
        code if isinstance(code, str) and _ERROR_CODE.fullmatch(code) else None,
        safe_text(said, _MESSAGE_LIMIT) if isinstance(said, str) and said else None,
    )


def _warning_lines(outcome: Mapping[str, Any]) -> list[str]:
    return [f"Warning: {warning}" for warning in outcome.get("warnings") or ()]


def _judged(arguments: argparse.Namespace, outcome: dict[str, Any]) -> dict[str, Any]:
    """``outcome`` of a write Cloud answers with the connection it checked or connected, even
    when that failed: a `ConnectionCheckFailedError` where a check that ran left the connection
    in error; where only the check couldn't finish, or hasn't run yet (`_PENDING_CHECKS`), the
    outcome with that as a warning, also printed to standard error when the command prints
    JSON."""

    result = outcome["result"]
    codes = (result.get("check_error"), _connection_error(result.get("error"))[0])
    pending = next(
        (
            _PENDING_CHECKS[code]
            for code in codes
            if isinstance(code, str) and code in _PENDING_CHECKS
        ),
        None,
    )
    if result.get("status") == "error" and pending is None:
        raise ConnectionCheckFailedError(result)
    said = pending or _check_said(result)
    if said is None:
        return outcome
    in_text = not getattr(arguments, "json", False) and (
        arguments.connections_command == "check" or outcome.get("sign_in") == "completed"
    )
    if not in_text:
        print(f"Warning: {said}", file=sys.stderr)
    return {**outcome, "warnings": [said]}


def render_activity(outcome: Mapping[str, Any]) -> str:
    """A connection's calls as a table, newest first, then how to read on where more follow."""

    result = outcome["result"]
    items = result.get("items") or []
    since = result.get("since")
    window = f" since {since}" if since else ""
    if not items:
        return f"No calls{window}."
    lines = _table(
        ("TIME", "AGENT", "SLOT", "REQUEST", "RESULT", "DURATION"),
        [
            (
                str(item.get("at")),
                _agent_cell(item),
                str(item.get("slot")),
                f"{item.get('method')} {item.get('path')}",
                str(item.get("status") if item.get("status") is not None else item.get("error")),
                f"{item.get('duration_ms')} ms",
            )
            for item in items
        ],
    )
    lines.extend(["", f"{len(items)} {'call' if len(items) == 1 else 'calls'}{window}."])
    cursor = result.get("next_cursor")
    if isinstance(cursor, str):
        # The window this page read, as an instant: a relative --since would move with the clock.
        then = f" --since {since}" if since else ""
        lines.append(f"More calls follow: pass --cursor {cursor}{then}.")
    return "\n".join(lines)


def render_repositories(outcome: Mapping[str, Any]) -> str:
    """The repositories a connection reaches as a table, then whether the list is whole."""

    items = outcome["result"].get("items") or []
    if not items:
        return "The App reaches no repositories: install it on some in GitHub."
    lines = _table(
        ("NAME", "PRIVATE"),
        [(str(item.get("name")), _yes_no(item.get("private"))) for item in items],
    )
    if outcome["result"].get("complete") is False:
        lines.append(f"Lists the first {len(items)}; the App reaches more.")
    return "\n".join(lines)


def render_github_events(outcome: Mapping[str, Any]) -> str | None:
    """Where the App's webhook now goes, then the steps left in GitHub."""

    result = outcome["result"]
    connection, url = result.get("connection"), result.get("url")
    if not (_printed(connection) and _printed(url)):
        return None
    return "\n".join(
        (
            f"The GitHub App of {connection} now sends its webhook to {url}.",
            "In the App's settings on GitHub, tick the webhook Active, grant the read permission "
            "each event needs and subscribe to those events; each installation's owner then "
            "accepts the new permissions.",
        )
    )


def render_bound(outcome: Mapping[str, Any]) -> str:
    """An Agent's bound slots as a table, then the slots its serving Release declares that
    aren't bound. A Cayu Cloud from before declared slots answers only the bound ones."""

    result = outcome["result"]
    items = result.get("items") or []
    lines = (
        _table(
            ("SLOT", "CONNECTION", "SCOPES", "RESOURCES"),
            [
                (
                    str(item.get("slot")),
                    _bound_connection(item),
                    _listed(item.get("scopes")),
                    resources_cell(item),
                )
                for item in items
            ],
        )
        if items
        else ["No slots bound."]
    )
    pending = result.get("pending") or []
    if pending:
        lines.extend(["", "Waiting for an admin's approval (not bound yet):"])
        lines.extend(
            _table(
                ("SLOT", "CONNECTION", "SCOPES", "RESOURCES", "REQUEST"),
                [
                    (
                        str(item.get("slot")),
                        _requested_connection(item),
                        _listed(item.get("scopes")),
                        resources_cell(item),
                        str(item.get("id")),
                    )
                    for item in pending
                ],
            )
        )
        lines.append("An admin approves one with `cayu cloud connections approve REQUEST`.")
    if "declared" not in result:
        return "\n".join(lines)
    release = result.get("release_id")
    if release is None:
        lines.extend(
            [
                "",
                "Cayu Cloud doesn't know which Release serves this Agent, so its declared slots "
                "aren't shown.",
            ]
        )
        return "\n".join(lines)
    waiting = {item.get("slot") for item in pending}
    unbound = [
        slot
        for slot in result.get("declared") or []
        if not slot.get("bound") and slot.get("slot") not in waiting
    ]
    if unbound:
        lines.extend(["", f"Declared by release {release} but not bound:"])
        lines.extend(
            _table(
                ("SLOT", "EXPECTS", "NEEDS", "DESCRIPTION"),
                [
                    (
                        str(slot.get("slot")),
                        _listed(slot.get("connectors")),
                        _listed(slot.get("scopes")),
                        _cell(slot.get("description") or None),
                    )
                    for slot in unbound
                ],
            )
        )
        lines.append(
            "Bind one with `cayu cloud connections bind SLOT CONNECTION --application AGENT`."
        )
    return "\n".join(lines)


def _bound_connection(item: Mapping[str, Any]) -> str:
    """The connection a slot uses: for one bound to the asking person's own, whose that is."""

    if item.get("owner") == "asker":
        return f"each person's own {item.get('connector')}"
    return str(item.get("connection"))


def render_personal(outcome: Mapping[str, Any]) -> str:
    """Whether people may now connect their own account to the connector, and who may bind a
    slot to those connections where Cloud says."""

    result = outcome["result"]
    connector = result.get("connector")
    if result.get("personal_allowed"):
        said = f"People in the Organization may connect their own {connector} account."
    else:
        said = (
            f"People's own {connector} connections are off: nobody adds or reconnects one, and "
            "Agents' calls through existing ones are refused."
        )
    rule = result.get("asker_binding")
    if rule == "free":
        return f"{said}\nDevelopers bind an Agent's slot to them directly."
    if rule == "approval":
        return f"{said}\nEach developer's binding of a slot to them waits for an admin's approval."
    return said


def render_bind(outcome: Mapping[str, Any]) -> str | None:
    """A binding that waits for an admin, in words: nothing is bound yet. A slot bound at once
    has no text form, so it prints the JSON envelope as it always has."""

    result = outcome["result"]
    if result.get("status") != PENDING_APPROVAL:
        return None
    request = result.get("id")
    return "\n".join(
        (
            f"Not bound yet: the binding of {result.get('slot')} to "
            f"{_requested_connection(result)} waits for an admin's approval (request {request}).",
            f"An admin approves it with `cayu cloud connections approve {request}` or declines it "
            f"with `cayu cloud connections decline {request}`; `cayu cloud connections requests` "
            "lists what waits.",
        )
    )


def render_removed(outcome: Mapping[str, Any]) -> str | None:
    """A removal that kept the account's grant at the provider, in words: where the person
    removes the app. Any other removal has no text form, so it prints the JSON envelope as it
    always has."""

    result = outcome["result"]
    kept = result.get(_GRANT_KEPT)
    if not isinstance(kept, Mapping):
        return None
    provider, url = kept.get("provider"), kept.get("access_url")
    if not (_printed(provider) and _printed(url) and url.startswith("https://")):
        return None
    removed = (
        f"your own {result.get('connector')} connection"
        if result.get("own")
        else result.get("name")
    )
    return (
        f"Removed {removed}. Access through Cayu has ended, but your {provider} account still "
        f"lists the app. Remove it at {url}."
    )


def _printed(value: object) -> TypeGuard[str]:
    """Whether Cloud's ``value`` prints as one short line, with nothing that moves the terminal."""

    return isinstance(value, str) and 0 < len(value) <= _MESSAGE_LIMIT and value.isprintable()


def render_requests(outcome: Mapping[str, Any]) -> str:
    """Binding requests as a table, newest first, with the grant each asks for."""

    items = outcome["result"].get("items") or []
    if not items:
        return "No binding requests."
    with_state = any(item.get("state") != "pending" for item in items)
    lines = _table(
        (
            "REQUEST",
            "AGENT",
            "SLOT",
            "CONNECTION",
            "SCOPES",
            "RESOURCES",
            "ASKED BY",
            "ASKED AT",
            "REPLACES",
            *(("STATE",) if with_state else ()),
        ),
        [
            (
                str(item.get("id")),
                str(item.get("application_id")),
                str(item.get("slot")),
                _requested_connection(item),
                _listed(item.get("scopes")),
                resources_cell(item),
                _asked_by(item),
                str(item.get("requested_at")),
                str(item.get("replaces") or "-"),
                *((_request_state(item),) if with_state else ()),
            )
            for item in items
        ],
    )
    count = len(items)
    lines.extend(["", f"{count} binding {'request' if count == 1 else 'requests'}."])
    if any(item.get("state") == "pending" for item in items):
        lines.append(
            "An admin approves one with `cayu cloud connections approve REQUEST` or declines it "
            "with `cayu cloud connections decline REQUEST`."
        )
    return "\n".join(lines)


def render_decided(outcome: Mapping[str, Any]) -> str:
    """An approved or declined binding request, in words."""

    result = outcome["result"]
    slot = f"{result.get('slot')} of {result.get('application_id')}"
    if outcome["operation"] == "connections.approve":
        found = outcome.get("_text_only", {}).get("reviewed")
        granted = {**result, "reviewed": found} if found else result
        return (
            f"Approved {result.get('id')}: {slot} is bound to {_requested_connection(result)}, "
            f"{_grant(granted)}."
        )
    return f"Declined {result.get('id')}: {slot} stays as it was."


def _requested_connection(item: Mapping[str, Any]) -> str:
    """What a binding request binds its slot to: a connection, people's own, or one removed."""

    if item.get("owner") == "asker":
        return f"each person's own {item.get('connector')}"
    return str(item.get("connection") or "a removed connection")


def _asked_by(item: Mapping[str, Any]) -> str:
    """Who asked: a person, an API key, or `-` where Cloud doesn't say (a member's view)."""

    if "requested_by" not in item:
        return "-"
    return str(item["requested_by"] or "an API key")


def _request_state(item: Mapping[str, Any]) -> str:
    reason = item.get("reason")
    return f"{item.get('state')} ({reason})" if reason else str(item.get("state"))


def _grant(request: Mapping[str, Any]) -> str:
    """The scopes and resources a request grants, in words, every one named by kind. Only a
    connector whose bindings name resources has any (a GitHub App's repositories, which it needs
    at least one of, or Slack's channels), so a request without them grants scopes alone."""

    scopes = ", ".join(str(scope) for scope in request.get("scopes") or ()) or "no scopes"
    return f"scopes: {scopes}{grant_words(request)}"


def _listed(value: object) -> str:
    """A list for a table cell: its first items and how many more; `--json` has them all."""

    if not isinstance(value, list) or not value:
        return "-"
    return _value_cell(", ".join(str(item) for item in value))


def _agent_cell(item: Mapping[str, Any]) -> str:
    """The Agent's name, else its id; a connection check's calls (slot `check`) have none."""

    if not item.get("application_id"):
        return "connection check"
    return str(item.get("application_name") or item.get("application_id"))


def _since(value: str) -> str:
    """`--since`: a duration back from now, or a time with its offset, as Cloud's RFC 3339."""

    duration = _DURATION.fullmatch(value)
    if duration:
        try:
            back = timedelta(**{_DURATION_UNITS[duration.group(2)]: int(duration.group(1))})
            return (datetime.now(UTC) - back).isoformat()
        except OverflowError:
            raise argparse.ArgumentTypeError(
                "is before the earliest time this CLI can write"
            ) from None
    try:
        moment = datetime.fromisoformat(value)
    except ValueError:
        moment = None
    if moment is None or moment.tzinfo is None:
        raise argparse.ArgumentTypeError(
            "give a duration such as 30m, 24h or 7d, or a time with its offset, such as "
            "2026-11-19T09:00:00Z"
        )
    return moment.isoformat()


def _yes_no(value: object) -> str:
    return "unknown" if value is None else "yes" if value else "no"


def models_command(
    arguments: argparse.Namespace, *, client: CloudApiClient, application_id: str
) -> dict[str, Any]:
    """Run one `models` action on the Agent ``application_id``."""

    return _connections_served(
        client,
        lambda: {
            "operation": f"models.{arguments.models_command}",
            "result": client.request("GET", _models(application_id)),
        },
    )


def _models(application_id: str) -> str:
    return f"/v1/applications/{quote(application_id, safe='')}/models"


def connectors_command(arguments: argparse.Namespace, client: CloudApiClient) -> dict[str, Any]:
    if arguments.connectors_command == "tools":
        return _connections_served(client, lambda: connector_tools_command(arguments, client))
    if arguments.connectors_command == "personal":
        return _connections_served(
            client, lambda: _personal(arguments, client), predates=_OWN_PREDATES
        )
    return _connections_served(
        client,
        lambda: {"operation": "connectors.list", "result": client.request("GET", "/v1/connectors")},
    )


def connections_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: str | None = None,
    agents: list[str] | None = None,
) -> dict[str, Any]:
    """Run one `connections` action. The caller resolves the Agents it names: the Agent actions'
    --application as ``application_id``, and `add` and `agents`' --agent values as ``agents``."""

    action = arguments.connections_command
    predates = None
    if getattr(arguments, "own", False) or action == "connect":
        predates = _OWN_PREDATES
    elif action in APPROVAL_ACTIONS:
        predates = _APPROVALS_PREDATE
    elif action == "github-events":
        predates = ("github_events_unavailable", GITHUB_EVENTS_UNAVAILABLE)
    return _connections_served(
        client,
        lambda: _connections_action(
            arguments, client=client, application_id=application_id, agents=agents
        ),
        predates=predates,
    )


_OWN_PREDATES = ("own_connections_unavailable", OWN_UNAVAILABLE)
_APPROVALS_PREDATE = ("binding_approvals_unavailable", APPROVALS_UNAVAILABLE)


def _connections_served(
    client: CloudApiClient,
    request: Callable[[], dict[str, Any]],
    *,
    predates: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Answer ``request``, saying in words when this Cayu Cloud serves no connections.

    An install with connections turned off doesn't mount their routes, so they answer a
    bare 404: no code, only FastAPI's "Not Found". The always-mounted
    ``GET /v1/connections-status`` then says whether connections are off; a Cloud without
    it is older, and either off or from before connections. A refusal with one of Cloud's
    own codes, such as ``connection_not_found`` for a name it doesn't have, is passed on.
    ``predates``: the category and message for a route a Cloud from before it answers with a
    bare 404 too (people's own connections, binding approvals).
    """

    try:
        return request()
    except CloudApiError as exc:
        if not route_missing(exc):
            raise
        enabled = _connections_enabled(client)
        if predates is not None and enabled is not False:
            raise _command_error(*predates) from None
        if enabled is None:
            raise _command_error("connections_unavailable", CONNECTIONS_UNAVAILABLE) from None
        if not enabled:
            raise _command_error(CONNECTIONS_DISABLED, CONNECTIONS_DISABLED_MESSAGE) from None
        raise


def _connections_enabled(client: CloudApiClient) -> bool | None:
    """Whether this Cloud has connections on, or None when it doesn't say (an older one)."""

    try:
        status = client.request("GET", CONNECTIONS_STATUS)
    except CloudApiError as exc:
        if route_missing(exc):
            return None
        raise
    enabled = status.get("enabled") if isinstance(status, dict) else None
    return enabled if isinstance(enabled, bool) else None


def _command_error(category: str, message: str) -> Exception:
    from cayu.cli.cloud import CloudCommandError

    return CloudCommandError(category, message)


def _connections_action(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: str | None,
    agents: list[str] | None,
) -> dict[str, Any]:
    action = arguments.connections_command
    if action == "run-tool":
        assert application_id is not None
        return run_tool_command(arguments, client, application_id)
    if action == "list":
        result = client.request("GET", _OWN_CONNECTIONS if arguments.own else _CONNECTIONS)
    elif action == "connect":
        return _connect(arguments, client, _OWN_CONNECTIONS)
    elif action == "add":
        fields: dict[str, object] = {"name": arguments.name}
        if agents is not None:
            fields["agents"] = agents
        if arguments.binding is None:
            return _connect(arguments, client, _CONNECTIONS, fields)
        try:
            return _connect(
                arguments, client, _CONNECTIONS, {**fields, "binding": arguments.binding}
            )
        except CloudApiError as exc:
            if not _field_refused(exc, "binding"):
                raise
            raise _command_error(
                "binding_rules_unavailable", BINDING_RULE_UNAVAILABLE.format(flag="--binding")
            ) from None
    elif action == "requests":
        result = _binding_requests(arguments, client, application_id)
    elif action in {"approve", "decline"}:
        return _decide(arguments, client)
    elif action in AGENT_ACTIONS:
        result = _agent_action(arguments, client, application_id)
        if action == "bind" and result.get("status") == PENDING_APPROVAL:
            # Nothing is bound until an admin approves it, so the command doesn't exit 0.
            return {
                "operation": "connections.bind",
                "result": result,
                "_exit_status": EXIT_BINDING_PENDING,
            }
    elif getattr(arguments, "own", False):
        return _own_action(arguments, client)
    else:
        path = f"{_CONNECTIONS}/{quote(arguments.name, safe='')}"
        if action == "show":
            result = client.request("GET", path)
        elif action == "authorize" and not arguments.no_wait:
            return _signed_in(
                arguments,
                client,
                lambda: _completes_by_poll(client, client.request("GET", path).get("connector")),
                lambda port: client.request(
                    "POST",
                    f"{path}/authorize",
                    payload=None if port is None else {"return_port": port},
                ),
            )
        elif action == "authorize":
            connector = client.request("GET", path).get("connector")
            _refuse_unwaited(connector, _catalog_entry(client, connector))
            result = _printable(client.request("POST", f"{path}/authorize"))
        elif action == "check":
            result = client.request("POST", f"{path}/check")
            return _judged(arguments, {"operation": "connections.check", "result": result})
        elif action == "repositories":
            result = _repositories(client, arguments.name, path)
        elif action == "github-events":
            return {
                "operation": "connections.github-events.enable",
                "result": _github_events_enabled(arguments, client, path),
            }
        elif action == "activity":
            result = _activity(arguments, client, path)
        elif action == "agents":
            result = client.request(
                "PUT", f"{path}/agents", payload={"agents": None if arguments.all else agents}
            )
        elif action == "binding":
            result = client.request("PUT", f"{path}/binding", payload={"binding": arguments.rule})
        elif action == "rotate":
            credential = _credential(
                arguments,
                lambda: _credential_fields(client, client.request("GET", path).get("connector")),
            )
            result = client.request("PUT", f"{path}/credential", payload={"credential": credential})
            return _judged(arguments, {"operation": "connections.rotate", "result": result})
        else:
            result = _removed(
                client.request("DELETE", path), {"name": arguments.name, "removed": True}
            )
    kind = "models" if action in {"bind", "unbind"} and arguments.model else "connections"
    return {"operation": f"{kind}.{action}", "result": result}


def _personal(arguments: argparse.Namespace, client: CloudApiClient) -> dict[str, Any]:
    """Set a connector's settings for people's own connections: on or off, and who may bind a
    slot to them; at least one."""

    payload: dict[str, object] = {}
    if arguments.on or arguments.off:
        payload["personal"] = arguments.on
    if arguments.asker_binding is not None:
        payload["asker_binding"] = arguments.asker_binding
    if not payload:
        raise ValueError("Give --on or --off, --asker-binding RULE, or both.")
    path = f"/v1/organization/connectors/{quote(arguments.connector, safe='')}"
    try:
        result = client.request("PUT", path, payload=payload)
    except CloudApiError as exc:
        if not _field_refused(exc, "asker_binding"):
            raise
        raise _command_error(
            "binding_rules_unavailable", BINDING_RULE_UNAVAILABLE.format(flag="--asker-binding")
        ) from None
    return {"operation": "connectors.personal", "result": result}


def _field_refused(exc: CloudApiError, field: str) -> bool:
    """Whether Cloud refused the request for naming ``field``, as one from before it does."""

    if exc.status_code != 422:
        return False
    errors = exc.body.get("errors") if exc.body else None
    named = {path for path, _ in exc.rejected_fields}
    named.update(
        ".".join(str(part) for part in item.get("loc") or ())
        for item in errors or ()
        if isinstance(item, dict) and isinstance(item.get("loc"), list)
    )
    return field in named or f"body.{field}" in named


def _binding_requests(
    arguments: argparse.Namespace, client: CloudApiClient, application_id: str | None
) -> dict[str, Any]:
    """The Organization's binding requests, of one Agent or in one state where given."""

    query = {
        key: value
        for key, value in (("state", arguments.state), ("application_id", application_id))
        if value is not None
    }
    return client.request("GET", _BINDING_REQUESTS, query=query or None)


def _decide(arguments: argparse.Namespace, client: CloudApiClient) -> dict[str, Any]:
    """Approve or decline a binding request. An approval reads the request first and sends the
    exact grant it read, after showing it and asking unless --yes, as the portal does: Cloud
    binds only that grant, so nothing is bound that wasn't shown."""

    action = arguments.connections_command
    if client.api_key.startswith(API_KEY_PREFIX):
        # Cloud refuses a key whatever it holds; refusing first shows it no grant to confirm.
        raise CloudApiError("person_required", _KEY_DECIDING, code="person_required")
    path = f"{_BINDING_REQUESTS}/{quote(arguments.request_id, safe='')}"
    payload: dict[str, object] | None = None
    found: dict[str, list[Any]] = {}
    if action == "approve":
        request = client.request("GET", path)
        if request.get("state") != "pending":
            raise CloudApiError(
                "binding_request_decided",
                _no_longer_pending(request),
                code="binding_request_decided",
            )
        # Cloud binds only the resources the approval names, as the review named them here.
        found = reviewed(client, path, request)
        payload = {"scopes": list(request["scopes"]), **approval_fields(request, found)}
        if found:
            request = {**request, "reviewed": found}
        if not arguments.yes and not _confirmed(request):
            raise _command_error("not_confirmed", "Nothing was approved.")
    try:
        result = client.request("POST", f"{path}/{action}", payload=payload)
    except CloudApiError as exc:
        hint = _DECISION_HINTS.get(exc.code or "")
        if hint is None:
            raise
        raise _hinted(exc, hint) from None
    bound = result.get("binding")
    warning = bound.get("repositories_warning") if isinstance(bound, Mapping) else None
    if warning:
        said = safe_text(warning, _MESSAGE_LIMIT)
        print(
            f"Warning: {said or 'Bound, but the repositories were not checked.'}", file=sys.stderr
        )
    outcome: dict[str, Any] = {"operation": f"connections.{action}", "result": result}
    if found:
        # Cloud bound exactly what the review named, so the text names it as reviewed.
        outcome["_text_only"] = {"reviewed": found}
    return outcome


_KEY_DECIDING = (
    "An Organization API key never approves or declines a binding: sign in as an admin with "
    "`cayu cloud login` and run it again. Nothing was decided."
)
#: What to do after Cloud refused a decision with these codes.
_DECISION_HINTS = {
    "person_required": (
        "Sign in as an admin with `cayu cloud login` and decide it again; an Organization API "
        "key never decides a binding."
    ),
    "binding_request_changed": (
        "Nothing was bound. Read it again with `cayu cloud connections requests` before deciding."
    ),
    "channel_changed_since_request": (
        "Nothing was bound. Approve it again to review the channels as Slack names them now."
    ),
    "resource_changed_since_request": (
        "Nothing was bound. Approve it again to review them as the service names them now."
    ),
    "binding_request_decided": (
        "Nothing was changed. `cayu cloud connections requests --state all` shows how it ended."
    ),
}


def _no_longer_pending(request: Mapping[str, Any]) -> str:
    """Why a binding request read for approval can't be approved: how it ended."""

    if request.get("reason") == "replaced":
        return (
            f"Binding request {request.get('id')} was replaced by a newer request for "
            f"{request.get('slot')}, which may ask for other scopes or repositories; review it "
            "with `cayu cloud connections requests`. Nothing was approved."
        )
    by = request.get("decided_by")
    ended = _request_state(request) + (f" by {by}" if by else "")
    return f"Binding request {request.get('id')} is {ended} already. Nothing was approved."


def _confirmed(request: Mapping[str, Any]) -> bool:
    """Show the grant an approval sends and ask, on standard error; refuse to guess when nobody
    is at a terminal to answer."""

    if not sys.stdin.isatty():
        raise _command_error(
            "confirmation_required",
            "Approving a binding needs a yes: run it at a terminal, or pass --yes. Nothing was "
            "approved.",
        )
    asked = _asked_by(request)
    other_names = renamed(request)
    print(
        f"Binding request {request.get('id')} binds {request.get('slot')} of "
        f"{request.get('application_id')} to {_requested_connection(request)}, "
        f"{_grant(request)}.\nAsked by {asked} at {request.get('requested_at')}"
        + (", replacing an earlier request." if request.get("replaces") else ".")
        + (f"\nAsked for by another name: {'; '.join(other_names)}." if other_names else ""),
        file=sys.stderr,
    )
    print("Approve it? [y/N] ", end="", file=sys.stderr, flush=True)
    return sys.stdin.readline().strip().lower() in {"y", "yes"}


def _activity(arguments: argparse.Namespace, client: CloudApiClient, path: str) -> dict[str, Any]:
    """The calls through the connection at ``path``, a page of them."""

    query = {
        key: str(value)
        for key, value in (
            ("since", arguments.since),
            ("limit", arguments.limit),
            ("cursor", arguments.cursor),
        )
        if value is not None
    }
    try:
        result = client.request("GET", f"{path}/activity", query=query)
    except CloudApiError as exc:
        raise _invalid_here(exc) or exc from None
    if arguments.cursor is not None and "next_cursor" not in result:
        # A Cayu Cloud from before paging ignores the cursor and answers the first page.
        raise _command_error("activity_paging_unavailable", ACTIVITY_PAGING_UNAVAILABLE)
    return result


def _connect(
    arguments: argparse.Namespace,
    client: CloudApiClient,
    route: str,
    fields: dict[str, object] | None = None,
) -> dict[str, Any]:
    """Add a connection to ``arguments.connector`` at ``route`` (the Organization's, or the
    caller's own) with ``fields`` beside it: with its credential, ready and checked; without
    one, signed in, waiting for it or, with --no-wait, printing where to approve it."""

    payload: dict[str, object] = {"connector": arguments.connector, **(fields or {})}
    if arguments.key_file is not None or arguments.credential is not None:
        payload["credential"] = _credential(
            arguments, lambda: _credential_fields(client, arguments.connector)
        )
    if arguments.scope is not None:
        payload["scopes"] = arguments.scope
    operation = f"connections.{arguments.connections_command}"
    if "credential" in payload:
        result = client.request("POST", route, payload=payload)
        return _judged(arguments, {"operation": operation, "result": result})
    entry = _catalog_entry(client, arguments.connector)
    if entry.get("auth") == "none":
        # Authorized by nothing: Cloud adds it ready, and refuses a return port for it.
        result = client.request("POST", route, payload=payload)
        return _judged(arguments, {"operation": operation, "result": result})
    # None given: a connector that signs in, which Cloud answers with where to approve it.
    if not arguments.no_wait:
        return _signed_in(
            arguments,
            client,
            lambda: entry.get("completion") == "poll",
            lambda port: client.request(
                "POST",
                route,
                payload=payload if port is None else {**payload, "return_port": port},
            ),
        )
    _refuse_unwaited(arguments.connector, entry)
    return {
        "operation": operation,
        "result": _printable(client.request("POST", route, payload=payload)),
    }


def _own_action(arguments: argparse.Namespace, client: CloudApiClient) -> dict[str, Any]:
    """`authorize`, `activity` or `remove` on the caller's own connection to the connector
    ``arguments.name``: the command's outcome."""

    connector = arguments.name
    path = f"{_OWN_CONNECTIONS}/{quote(connector, safe='')}"
    action = arguments.connections_command
    operation = f"connections.{action}"
    if action == "activity":
        return {"operation": operation, "result": _activity(arguments, client, path)}
    if action == "authorize" and not arguments.no_wait:
        return _signed_in(
            arguments,
            client,
            lambda: _completes_by_poll(client, connector),
            lambda port: client.request(
                "POST",
                f"{path}/authorize",
                payload=None if port is None else {"return_port": port},
            ),
        )
    if action == "authorize":
        _refuse_unwaited(connector, _catalog_entry(client, connector))
        return {
            "operation": operation,
            "result": _printable(client.request("POST", f"{path}/authorize")),
        }
    return {
        "operation": operation,
        "result": _removed(
            client.request("DELETE", path), {"connector": connector, "own": True, "removed": True}
        ),
    }


def _removed(answer: Mapping[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    """A removal's ``result`` with the grant it kept at the provider as Cloud answered it, null
    included; nothing from an older Cloud, which answers 204."""

    if _GRANT_KEPT in answer:
        result[_GRANT_KEPT] = answer[_GRANT_KEPT]
    return result


def _again(connection: Mapping[str, Any]) -> str:
    """The command that starts the connection's sign-in again: for a person's own, by its
    connector."""

    if connection.get("owner"):
        return f"cayu cloud connections authorize --own {connection.get('connector')}"
    return f"cayu cloud connections authorize {connection.get('name')}"


def _shown(connection: Mapping[str, Any]) -> str:
    """The command that shows the connection."""

    if connection.get("owner"):
        return "cayu cloud connections list --own"
    return f"cayu cloud connections show {connection.get('name')}"


def _repositories(client: CloudApiClient, name: str, path: str) -> dict[str, Any]:
    """The repositories connection ``name`` reaches. Its route answers a bare 404 on a Cayu
    Cloud from before it: unless connections are off there, that Cloud can't list them."""

    try:
        return client.request("GET", f"{path}/repositories")
    except CloudApiError as exc:
        if exc.code == "credential_invalid":
            raise _hinted(
                exc,
                "An admin replaces its key with `cayu cloud connections rotate "
                f"{name} --credential app_id=APP_ID --credential private_key=@PATH`.",
            ) from None
        if not route_missing(exc):
            raise
        if _connections_enabled(client) is False:
            raise _command_error(CONNECTIONS_DISABLED, CONNECTIONS_DISABLED_MESSAGE) from None
        raise _command_error(
            "repository_listing_unavailable", REPOSITORY_LISTING_UNAVAILABLE
        ) from None


def _github_events_enabled(
    arguments: argparse.Namespace, client: CloudApiClient, path: str
) -> dict[str, Any]:
    """Have Cloud set the App's webhook; a refusal says what to run next where Cloud's own
    message doesn't."""

    try:
        return client.request(
            "POST", f"{path}/github-events", payload={"replace": arguments.replace}
        )
    except CloudApiError as exc:
        message = (exc.body or {}).get("message")
        # Cloud's message names an address or GitHub's words, which the CLI may not repeat.
        meaning = _GITHUB_EVENTS_REFUSED.get(exc.code or "")
        said = (
            None
            if meaning is None or (isinstance(message, str) and message in str(exc))
            else f"Cayu Cloud API returned HTTP {exc.status_code}: {meaning}"
        )
        if exc.code == "github_webhook_in_use":
            raise _hinted(
                exc,
                f"`cayu cloud connections github-events enable {arguments.name} --replace` "
                "moves it.",
                said=said,
            ) from None
        if exc.code == "github_webhook_config_failed" and said is not None:
            raise _hinted(exc, "Check the App on GitHub, then run this again.", said=said) from None
        if exc.code == "connection_not_ready":
            raise _hinted(
                exc, f"`cayu cloud connections check {arguments.name}` reads the App."
            ) from None
        raise


#: What Cloud's refusals of `github-events enable` mean, for when its message can't be shown.
_GITHUB_EVENTS_REFUSED = {
    "github_webhook_in_use": "The App's webhook goes to another address, and an App has one.",
    "github_webhook_config_failed": "GitHub didn't set the App's webhook, or couldn't be reached.",
}


def _hinted(exc: CloudApiError, hint: str, *, said: str | None = None) -> CloudApiError:
    """``exc`` with ``hint`` after its message, or after ``said`` in its place, keeping its code
    and Cloud's answer."""

    return CloudApiError(
        exc.category,
        f"{said or exc} {hint}",
        status_code=exc.status_code,
        detail=exc.detail,
        code=exc.code,
        rejected_fields=exc.rejected_fields,
        body=exc.body,
    )


def _signed_in(
    arguments: argparse.Namespace,
    client: CloudApiClient,
    polled: Callable[[], bool],
    start: Callable[[int | None], dict[str, Any]],
) -> dict[str, Any]:
    """Start a sign-in that returns to this command (``start`` with its loopback port), wait for
    it, and complete it: the connected connection. Stopping leaves the connection `pending`.

    One that Cloud completes by poll (`completion: "poll"`) returns to nobody: it is asked for
    instead (`_polled`), and needs no port, so a port that can't be listened on refuses only
    the others' (``polled``: whether the catalog says it completes by poll), before anything starts. A Cayu Cloud from before command-line sign-ins either refuses the port
    before creating anything (``start`` again without it) or ignores it: then the link it
    answered is printed to finish in the portal, as with --no-wait."""

    try:
        listener: SignInReturn | None = SignInReturn(arguments.port or 0)
    except OSError:
        if not polled():
            raise _port_unavailable(arguments.port) from None
        listener = None
    with listener if listener is not None else contextlib.nullcontext():
        try:
            started = start(None if listener is None else listener.port)
        except CloudApiError as exc:
            if listener is None or not _return_port_refused(exc):
                raise
            started = start(None)
        if started.get("completion") != "poll":
            if listener is None:
                raise _port_unavailable(arguments.port, f" Then: {_again(started)}")
            return _returned(arguments, client, listener, started)
    return _polled(arguments, client, started)


def _port_unavailable(port: int | None, then: str = "") -> Exception:
    return _command_error(
        "sign_in_port_unavailable",
        f"Can't listen on 127.0.0.1:{port} for the sign-in; it is in use or not allowed. Choose "
        f"another with --port, or leave it out for any free port.{then}",
    )


def _returned(
    arguments: argparse.Namespace,
    client: CloudApiClient,
    listener: SignInReturn,
    started: dict[str, Any],
) -> dict[str, Any]:
    """Wait on ``listener`` for the sign-in ``started`` to come back, and complete it."""

    operation = f"connections.{arguments.connections_command}"
    url = started["authorization_url"]
    state = returning_state(url, listener.port)
    if state is None:
        print(_PORTAL_ONLY, file=sys.stderr)
        return {"operation": operation, "result": _printable(started)}
    name = started["name"]
    again = _again(started)
    link = listener.opening(url)
    try:
        print(
            f"Approve {name} in your browser; this command finishes connecting it. If no "
            f"browser opens, open this link on this computer:\n\n  {link}\n",
            file=sys.stderr,
        )
        if not arguments.no_browser:
            webbrowser.open(link)
        print(
            f"Waiting for the sign-in on 127.0.0.1:{listener.port}. Ctrl-C stops waiting.",
            file=sys.stderr,
        )
        result = listener.wait(
            state=state,
            finish=lambda returned: client.request(
                "POST", f"{_CONNECTIONS}/sign-in/complete", payload={**returned}
            ),
            seconds=arguments.wait_seconds,
        )
    except SignInTimedOut:
        raise _command_error(
            "sign_in_timed_out",
            f"The sign-in didn't come back in time. {name} stays as it was; for a new link: "
            f"{again}",
        ) from None
    except SignInLinkReused:
        raise _command_error("sign_in_link_reused", LINK_REUSED) from None
    except SignInLinkShared as shared:
        account = shared.connection.get("account")
        workspace = account.get("name") if isinstance(account, Mapping) else None
        raise _command_error(
            "sign_in_link_shared",
            f"{name} was connected, but another browser also opened its sign-in link, so it "
            f"may be connected to someone else's workspace ({workspace or 'unknown'}). Check "
            f"it with `{_shown(started)}`; if it isn't yours, remove it and connect again from "
            "a computer only you use.",
        ) from None
    except SignInMayHaveCompleted:
        raise _may_have_connected(started) from None
    except KeyboardInterrupt:
        raise _stopped_waiting(started) from None
    return _judged(arguments, {"operation": operation, "result": result, "sign_in": "completed"})


def _polled(
    arguments: argparse.Namespace, client: CloudApiClient, started: dict[str, Any]
) -> dict[str, Any]:
    """Open the link of the sign-in ``started``, which Cloud completes by poll, and ask Cloud to
    complete it with its state until the person has approved it: the connected connection."""

    name = started["name"]
    again = _again(started)
    state, url = started.get("state"), started.get("authorization_url")
    user_code = started.get("user_code")
    if not isinstance(state, str) or not isinstance(url, str):
        raise _command_error(
            "sign_in_unfinishable",
            f"Cayu Cloud didn't answer the link and the state to complete {name}'s sign-in "
            f"with. {name} stays as it was; connect it in the portal, or try again: {again}",
        )
    try:
        if arguments.port is not None:
            print(
                f"{name} signs in without coming back to this command, so --port isn't used.",
                file=sys.stderr,
            )
        if isinstance(user_code, str) and user_code:
            # The page asks for the code, so it is printed before the browser takes the screen.
            print(
                f"To connect {name}, open this link and enter the code below; this command "
                f"finishes connecting it.\n\n  {url}\n\n  Code: {user_code}\n",
                file=sys.stderr,
            )
        else:
            print(
                f"Approve {name} in your browser; this command finishes connecting it. If no "
                f"browser opens, open this link:\n\n  {url}\n",
                file=sys.stderr,
            )
        if not arguments.no_browser:
            webbrowser.open(url)
        print("Waiting for the sign-in. Ctrl-C stops waiting.", file=sys.stderr)
        answer = polled(
            lambda: client.request(
                "POST", f"{_CONNECTIONS}/sign-in/complete", payload={"state": state}
            ),
            seconds=arguments.wait_seconds,
        )
    except SignInTimedOut:
        raise _command_error(
            "sign_in_timed_out",
            f"The sign-in wasn't approved in time. {name} stays as it was; for a new link: {again}",
        ) from None
    except SignInMayHaveCompleted:
        raise _may_have_connected(started) from None
    except KeyboardInterrupt:
        raise _stopped_waiting(started) from None
    except CloudApiError as exc:
        hint = _poll_refusal_hint(exc.code, started)
        if hint is None:
            raise
        raise _hinted(exc, hint) from None
    return _judged(
        arguments,
        {
            "operation": f"connections.{arguments.connections_command}",
            "result": {key: value for key, value in answer.items() if key != "sign_in"},
            "sign_in": "completed",
        },
    )


def _poll_refusal_hint(code: str | None, started: Mapping[str, Any]) -> str | None:
    """What to do after Cloud refused to complete the polled sign-in ``started`` with ``code``."""

    name = started["name"]
    again = _again(started)
    another = (
        f"remove yours with `cayu cloud connections remove --own {started.get('connector')}` "
        "and connect again"
        if started.get("owner")
        else "add another connection"
    )
    return {
        "state_expired": f"A sign-in lasts 10 minutes; for a new link: {again}",
        "state_reused": f"This sign-in was already completed or replaced; for a new link: {again}",
        "state_unknown": f"Cayu Cloud doesn't know this sign-in; for a new link: {again}",
        "access_denied": f"The approval was refused; for a new link: {again}",
        "exchange_failed": f"The connector couldn't complete it; try again: {again}",
        "account_changed": (
            f"It was approved for another account than {name}'s, which keeps its own. To "
            f"connect that account, {another}."
        ),
        "sign_in_not_yours": f"Only the person who started a sign-in completes it: {again}",
        "connection_removed": (
            f"{name} was removed meanwhile; connect it again with `cayu cloud connections "
            + (f"connect --own {started.get('connector')}`." if started.get("owner") else "add`.")
        ),
    }.get(code or "")


def _may_have_connected(started: Mapping[str, Any]) -> Exception:
    return _command_error(
        "sign_in_interrupted",
        f"Stopped while the sign-in was being completed: {started['name']} may be connected. "
        f"Check with {_shown(started)}.",
    )


def _stopped_waiting(started: Mapping[str, Any]) -> Exception:
    return _command_error(
        "sign_in_interrupted",
        f"Stopped waiting. {started['name']} stays as it was; for a new link: {_again(started)}",
    )


def _refuse_unwaited(connector: object, entry: Mapping[str, Any]) -> None:
    """Refuse --no-wait, before anything starts, for a connector the catalog says completes
    by poll: only a waiting command completes its sign-in, and starting one replaces any other
    still waiting."""

    if entry.get("completion") == "poll":
        raise _command_error(
            "sign_in_needs_wait",
            f"{connector} completes its sign-in while the command waits, so --no-wait can't "
            "connect it. Run the same command without --no-wait, or connect it in the portal.",
        )


def _completes_by_poll(client: CloudApiClient, connector: object) -> bool:
    """Whether the catalog says ``connector`` completes its sign-in by poll; False where it
    doesn't say."""

    return _catalog_entry(client, connector).get("completion") == "poll"


def _catalog_entry(client: CloudApiClient, connector: object) -> Mapping[str, Any]:
    """``connector``'s entry in the catalog; empty where the catalog doesn't list it."""

    listed = client.request("GET", "/v1/connectors")
    items = listed.get("items") if isinstance(listed, dict) else None
    return next(
        (item for item in items or () if isinstance(item, dict) and item.get("id") == connector),
        {},
    )


def _printable(started: dict[str, Any]) -> dict[str, Any]:
    """A sign-in's answer to print without waiting: never its state or a `device_code`, nor
    for one that completes by poll the link or the `user_code`, which connect nothing without
    a waiting command."""

    hidden = (
        {"state", "device_code", "authorization_url", "user_code"}
        if started.get("completion") == "poll"
        else {"state", "device_code"}
    )
    return {key: value for key, value in started.items() if key not in hidden}


_PORTAL_ONLY = (
    "This Cayu Cloud can't finish a sign-in from the terminal: finish it in the portal as below."
)


def _return_port_refused(exc: CloudApiError) -> bool:
    """Whether Cloud refused the request only for naming a return port (one from before
    command-line sign-ins, which refuses fields it doesn't know before acting)."""

    errors = exc.body.get("errors") if exc.status_code == 422 and exc.body else None
    return (
        exc.code == "invalid_request"
        and isinstance(errors, list)
        and len(errors) > 0
        and all(isinstance(item, dict) and item.get("loc") == ["return_port"] for item in errors)
    )


def _agent_action(
    arguments: argparse.Namespace, client: CloudApiClient, application_id: str | None
) -> dict[str, Any]:
    if application_id is None:
        raise ValueError("An Agent's connections need its application id.")
    if arguments.connections_command != "bound" and arguments.model:
        if arguments.connections_command == "bind" and (arguments.asker or arguments.connector):
            raise ValueError(
                "A model slot binds to --model MODEL alone: no --asker or --connector."
            )
        return _model_slot_action(arguments, client, application_id)
    slots = f"/v1/applications/{quote(application_id, safe='')}/connections"
    if arguments.connections_command == "bound":
        return client.request("GET", slots)
    slot = f"{slots}/{quote(arguments.slot, safe='')}"
    if arguments.connections_command == "bind" and (arguments.asker or arguments.connector):
        return _bind_asker(arguments, client, slot)
    if arguments.connections_command == "bind" and arguments.connection is None:
        raise ValueError(
            "Bind SLOT to a CONNECTION, to the asking person's own with --asker --connector "
            "CONNECTOR, or its model slot with --model MODEL."
        )
    if arguments.connections_command == "bind":
        payload: dict[str, object] = {"connection": arguments.connection}
        if arguments.scope is not None:
            payload["scopes"] = arguments.scope
        fields = bind_fields(client, arguments.connection, arguments.repository, arguments.resource)
        payload.update(fields)
        try:
            bound = client.request("PUT", slot, payload=payload)
        except CloudApiError as exc:
            refused = bind_refused(exc, fields)
            if refused is not None:
                raise refused from None
            if exc.code == "channel_requests_held":
                raise _hinted(exc, _held_request_hint(arguments, application_id)) from None
            if exc.code != "repositories_not_installed":
                raise
            raise _hinted(
                exc,
                "See the repositories it reaches with "
                f"`cayu cloud connections repositories {arguments.connection}`.",
                said=_unreachable(exc),
            ) from None
        warning = bound.get("repositories_warning")
        if warning:
            said = safe_text(warning, _MESSAGE_LIMIT)
            print(
                f"Warning: {said or 'Bound, but the repositories were not checked.'}",
                file=sys.stderr,
            )
        return bound
    client.request("DELETE", slot)
    return {"application_id": application_id, "slot": arguments.slot, "unbound": True}


def _held_request_hint(arguments: argparse.Namespace, application_id: str) -> str:
    """What an admin binds instead of the request Cloud held, in words: the Organization and
    Cloud that Cayu Cloud said this command acts in, and the slot, connection, scopes and
    resources asked for. Its reader is not the admin, who signs in elsewhere, so it names no
    command to copy."""

    restrictions = [
        *([f"scopes {', '.join(arguments.scope)}"] if arguments.scope else []),
        *asked_in_words(asked(arguments.repository, arguments.resource)),
    ]
    restricted = f", with {'; '.join(restrictions)}" if restrictions else ""
    return (
        f"Nothing was asked for. Ask an admin of {arguments._cloud_acting.describe()} to bind "
        f"slot {arguments.slot} of Agent {application_id} to connection {arguments.connection} "
        f"directly{restricted}. `cayu cloud connections bind --help` and the Cayu Cloud docs "
        "give the command."
    )


def _bind_asker(arguments: argparse.Namespace, client: CloudApiClient, slot: str) -> dict[str, Any]:
    """Bind the slot to the asking person's own connection to ``--connector``."""

    if not arguments.asker or not arguments.connector:
        raise ValueError(
            "Bind SLOT to the asking person's own connection with --asker --connector."
        )
    if (
        arguments.connection is not None
        or arguments.repository is not None
        or arguments.resource is not None
    ):
        raise ValueError(
            "A slot bound to the asking person's own connection names its --connector alone: "
            "no CONNECTION, --repository or --resource."
        )
    payload: dict[str, object] = {"owner": "asker", "connector": arguments.connector}
    if arguments.scope is not None:
        payload["scopes"] = arguments.scope
    return client.request("PUT", slot, payload=payload)


def _unreachable(exc: CloudApiError) -> str | None:
    """Cloud's refusal of repositories the App isn't installed on, naming the first few of
    them: a long list would leave the message too long to repeat. None where Cloud said it
    otherwise."""

    message = exc.body.get("message") if exc.body else None
    matched = _UNREACHABLE.fullmatch(message) if isinstance(message, str) else None
    if matched is None:
        return None
    names = matched["names"].split(", ")
    if len(names) > _NAMED_REPOSITORIES:
        more = len(names) - _NAMED_REPOSITORIES
        names = [*names[:_NAMED_REPOSITORIES], f"... (+{more} more)"]
    said = safe_text(matched["head"] + ", ".join(names) + matched["tail"], _MESSAGE_LIMIT)
    return None if said is None else f"Cayu Cloud API returned HTTP {exc.status_code}: {said}"


def _model_slot_action(
    arguments: argparse.Namespace, client: CloudApiClient, application_id: str
) -> dict[str, Any]:
    slot = f"{_models(application_id)}/{quote(arguments.slot, safe='')}"
    if arguments.connections_command == "bind":
        if (
            arguments.connection is not None
            or arguments.scope is not None
            or arguments.repository is not None
            or arguments.resource is not None
        ):
            raise ValueError(
                "A model slot binds to --model MODEL alone: no CONNECTION, --scope, --repository "
                "or --resource."
            )
        return client.request("PUT", slot, payload={"model": arguments.model})
    client.request("DELETE", slot)
    return {"application_id": application_id, "slot": arguments.slot, "unbound": True}


def _credential_fields(client: CloudApiClient, connector: object) -> CredentialFields:
    """The fields ``connector`` takes, as Cloud describes them; the lists above where it
    doesn't (an older Cloud, or a connector it doesn't offer, which it then refuses)."""

    fields = _catalog_entry(client, connector).get("fields")
    if not isinstance(fields, list) or not all(
        isinstance(item, dict) and isinstance(item.get("name"), str) for item in fields
    ):
        return _OLDER_CLOUD_FIELDS
    unsecret = [item for item in fields if item.get("secret") is False]
    return CredentialFields(
        known=tuple(item["name"] for item in fields),
        plain=frozenset(item["name"] for item in unsecret if item.get("multiline") is False),
        multiline=frozenset(item["name"] for item in unsecret if item.get("multiline") is True),
        connector=str(connector),
    )


def _credential(
    arguments: argparse.Namespace, described: Callable[[], CredentialFields]
) -> dict[str, str]:
    """The credential the arguments give; ``described`` tells which fields it may have, asked
    only for --credential."""

    if arguments.key_file is not None:
        return {"api_key": _read(arguments.key_file)}
    given: list[tuple[str, str]] = []
    for item in arguments.credential:
        name, separator, value = item.partition("=")
        # Never repeat a malformed argument: it may be a mistyped secret.
        if not separator or not name.isidentifier() or not value:
            raise CredentialArgumentError("A credential field is FIELD=@PATH or FIELD=VALUE.")
        given.append((name, value))
    takes = described()
    fields: dict[str, str] = {}
    for name, value in given:
        # Never repeat a field name the connector doesn't take: it may be a mistyped secret.
        if name not in takes.known and takes.connector is not None:
            raise CredentialArgumentError(
                f"A credential field isn't one the {takes.connector} connector takes: "
                f"{', '.join(takes.known) or 'it takes none'}."
            )
        shown = name if name in takes.known else "FIELD"
        if name in fields:
            raise CredentialArgumentError(f"The credential field {shown} is given twice.")
        if value.startswith("@"):
            fields[name] = _read(Path(value[1:]))
        elif name in takes.plain:
            fields[name] = value
        else:
            why = "multi-line" if name in takes.multiline else "secret"
            raise CredentialArgumentError(
                f"The credential field {shown} is {why}: give it from a file, {shown}=@PATH."
            )
    return fields


def _read(path: Path) -> str:
    try:
        value = path.expanduser().read_text().strip()
    except OSError as exc:
        # Never repeat the path: it may be a secret given where its file belongs.
        raise CredentialArgumentError(
            f"Could not read a credential file: {exc.strerror}."
        ) from None
    if not value:
        raise CredentialArgumentError("A credential file is empty.")
    return value

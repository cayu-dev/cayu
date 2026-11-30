"""`cayu cloud reach list|end`: which of the Organization's Agents may reach which.

One Agent reaches another only through the reached Agent's fork controller, so each fork
controller is a grant. `list` reads every grant on the Organization's active Agents in one
request (`GET /v1/organization/reach-grants`): the reached Agent, the calling Agent when Cloud
knows it, what it may read and do, who granted it and when, and its kind, which says how it
ends. A grant a Compass enrollment made is ended with `cayu cloud compass disable`; one made on
the general fork controller route is ended with `end`, which removes the Agent's fork controller
(`DELETE /v1/applications/{id}/fork-controller`). Cloud refuses `end` on a Compass enrollment
(`fork_controller_conflict`) and to an API key (`person_required`), and the command reports
Cloud's own message for each.

Reading needs a developer or an admin, or an API key that can read. Nothing here is a
credential: Cloud answers no token or digest. The commands print text, or the JSON envelope
with `--json`.
"""

from __future__ import annotations

import argparse
import shlex
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_features import _reworded
from cayu.cli._cloud_gateway import _route_missing
from cayu.cli._cloud_project import is_application_slug
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_settings import _cell
from cayu.cli._output import terminal_safe

_PATH = "/v1/organization/reach-grants"
#: The `reach` commands that change something.
WRITES = ("end",)

LIST_UNSUPPORTED = (
    "This Cayu Cloud doesn't list the grants between its Agents; it may be older than that. "
    "`cayu cloud compass agents` lists the Agents Compass reaches."
)
_LABEL_WIDTH = len("Host tools:")


def add_reach_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add `reach` to `cayu cloud`."""

    group = commands.add_parser(
        "reach",
        help="List which of the Organization's Agents may reach which, and end a grant.",
        description=(
            "List the grants by which one of the Organization's Agents may reach another, "
            "and end one. A Compass enrollment is ended with `cayu cloud compass disable`."
        ),
    )
    actions = group.add_subparsers(dest="reach_command", required=True)
    listed = actions.add_parser(
        "list",
        help="List every grant between the Organization's Agents.",
        description=(
            "List every grant on the Organization's active Agents: the Agent it reaches, the "
            "calling Agent when Cayu Cloud knows it, what it may read and do, who granted it "
            "and when, and the command that ends it. Needs a developer or an admin, or an API "
            "key that can read."
        ),
    )
    add_output_argument(listed, render_reach)

    end = actions.add_parser(
        "end",
        help="End the grant on an Agent by removing its fork controller.",
        description=(
            "End the grant by which other Agents reach this Agent: Cayu Cloud removes the "
            "Agent's fork controller and its token's digest, and rolls the Agent's service out "
            "again without them. Needs a signed-in developer or admin (`cayu cloud login`); Cloud "
            "refuses an API key. A Compass enrollment is ended with `cayu cloud compass "
            "disable` instead, and Cloud refuses this command for one."
        ),
    )
    end.add_argument("--application", required=True, help=APPLICATION_HELP)
    add_output_argument(end, render_reach)


def reach_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: str | None,
    recovery_arguments: Sequence[str] = (),
) -> dict[str, Any]:
    """Run one `cayu cloud reach` command and return its JSON answer. ``recovery_arguments``
    are the command's own ``--context``, ``--api-key-file`` and ``--organization``, which the
    command that ends each listed grant keeps, so a copied one acts where the list was read."""

    action = arguments.reach_command
    try:
        if action == "list":
            result = _list(client, recovery_arguments)
        else:
            assert application_id is not None
            result = _end(client, application_id)
    except CloudApiError as exc:
        raise _explained(exc, action) from None
    return {"operation": f"reach.{action}", "result": result}


def _list(client: CloudApiClient, recovery_arguments: Sequence[str]) -> dict[str, Any]:
    listing = client.request("GET", _PATH)
    items = listing.get("items")
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise CloudApiError(
            "api_response_invalid", "Cayu Cloud's list of grants between Agents is invalid."
        )
    return {
        "items": [
            {
                **item,
                "end_command": end_command(
                    item.get("kind"), item.get("application_id"), recovery_arguments
                ),
            }
            for item in items
        ]
    }


def end_command(kind: object, agent: object, recovery_arguments: Sequence[str] = ()) -> str | None:
    """The whole command that ends a grant of ``kind`` on ``agent``, in the Cloud and
    Organization the list was read in; None for a kind this CLI doesn't know or an Agent id
    that isn't a slug."""

    if not isinstance(agent, str) or not is_application_slug(agent):
        return None
    if kind == "compass":
        command = ["compass", "disable", agent]
    elif kind == "general":
        command = ["reach", "end", "--application", agent]
    else:
        return None
    return shlex.join(["cayu", "cloud", *recovery_arguments, *command])


def _end(client: CloudApiClient, application_id: str) -> dict[str, Any]:
    answer = client.request(
        "DELETE", f"/v1/applications/{quote(application_id, safe='')}/fork-controller"
    )
    service = answer.get("service")
    return {
        "application_id": application_id,
        "fork_controller": None,
        "service": service if isinstance(service, dict) else None,
    }


def _explained(exc: CloudApiError, action: str) -> CloudApiError:
    """A Cloud older than the list in words. Cloud's own refusals keep their code and message:
    a Compass enrollment's (`fork_controller_conflict`) names `cayu cloud compass disable`, and
    an API key's (`person_required`) says to sign in."""

    if action == "list" and _route_missing(exc):
        return _reworded(exc, LIST_UNSUPPORTED, category="reach_grants_unsupported")
    if action == "end" and exc.status_code == 404 and exc.code is None:
        return _reworded(
            exc,
            "Cayu Cloud found no fork controller route for this Agent: the Agent may have "
            "been removed, or this Cayu Cloud may be older than the route.",
        )
    return exc


def render_reach(output: Mapping[str, Any]) -> str:
    """What `list` and `end` print without `--json`."""

    result = output["result"]
    if output["operation"] == "reach.end":
        lines = [
            f"Ended the grant on {_cell(result.get('application_id'))}: its fork controller "
            "is removed, and no Agent reaches it through one."
        ]
        status = (result.get("service") or {}).get("status")
        if status is not None:
            lines.append(f"Its service: {_cell(status)}.")
        return "\n".join(lines)
    items = result["items"]
    if not items:
        return "No Agent of this Organization may reach another."
    return "\n\n".join("\n".join(_grant_lines(item)) for item in items)


def _grant_lines(grant: Mapping[str, Any]) -> list[str]:
    agent = grant.get("application_id")
    controller = grant.get("fork_controller")
    controller = controller if isinstance(controller, dict) else {}
    kind = grant.get("kind")
    heading = f"{_cell(agent)}"
    name = grant.get("application_name")
    if name is not None and name != agent:
        heading += f" ({_cell(name)})"
    heading += ": " + (
        "Compass enrollment" if kind == "compass" else "grant" if kind == "general" else _cell(kind)
    )
    caller = controller.get("caller")
    if caller is None:
        calling = "not known to Cayu Cloud"
    else:
        calling = _cell(caller)
        caller_name = grant.get("caller_name")
        if caller_name is not None and caller_name != caller:
            calling += f" ({_cell(caller_name)})"
    fields: list[tuple[str, str]] = [
        ("Caller", calling),
        ("Controller", _cell(controller.get("name"))),
        ("Reads", _list_cell(controller.get("agents"))),
        ("Mode", _cell(controller.get("mode"))),
        ("Host tools", _list_cell(controller.get("host_tools"))),
        ("Model runs", _model_runs(controller)),
        ("Granted", _granted(controller)),
        ("End with", _end_with(grant.get("end_command"))),
    ]
    return [heading] + [f"  {(label + ':').ljust(_LABEL_WIDTH)} {value}" for label, value in fields]


def _list_cell(value: object) -> str:
    if not isinstance(value, list) or not value:
        return "none"
    return ", ".join(_cell(item) for item in value)


def _model_runs(controller: Mapping[str, Any]) -> str:
    if controller.get("allow_model_runs") is not True:
        return "not allowed"
    budget = controller.get("fork_budget")
    usd = budget.get("usd") if isinstance(budget, dict) else None
    return "allowed" if usd is None else f"allowed, up to ${_cell(usd)} a fork"


def _granted(controller: Mapping[str, Any]) -> str:
    at, by = controller.get("granted_at"), controller.get("granted_by")
    if at is None and by is None:
        return "not recorded"
    return f"{_cell(at)} by {_cell(by)}"


def _end_with(command: object) -> str:
    # Never shortened: a command cut short can't be copied.
    return terminal_safe(command) if isinstance(command, str) else "-"

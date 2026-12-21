"""`cayu cloud reach list|calls|grant|end|rotate`: which of the Organization's Agents may reach
which, and the calls they made.

One Agent reaches another only through the reached Agent's fork controller, so each fork
controller is a grant. `list` reads every grant on the Organization's active Agents in one
request (`GET /v1/organization/reach-grants`): the reached Agent, the calling Agent when Cloud
knows it, what it may read and do, who granted it and when, and its kind, which says how it
ends. A grant a Compass enrollment made is ended with `cayu cloud compass disable`; one made on
the general fork controller route is ended with `end`, which removes the Agent's fork controller
(`DELETE /v1/applications/{id}/fork-controller`). Cloud refuses `end` on a Compass enrollment
(`fork_controller_conflict`) and to an API key (`person_required`), and the command reports
Cloud's own message for each.

`rotate` gives an Agent's fork controller a new token
(`POST /v1/applications/{id}/fork-controller/rotate`): the grant's generation goes up by one, its
new digest replaces the old, and the Agent's service rolls. Cloud answers the controller and the
service, never the token: the calling Agent fetches the new one with its own credential. Cloud
refuses an API key (`person_required`), an Agent with no grant (`reach_not_granted`), a grant
whose token Cloud doesn't make (`reach_not_derived`, or `fork_controller_conflict` for the one a
Compass enrollment's Compass minted), an install that can't make tokens (`reach_unavailable`) and
a grant that changed meanwhile (`fork_controller_changed`).

`grant` lets a calling Agent of the same Organization reach an Agent through it, as the fork
controller it names (`PUT /v1/applications/{id}/fork-controller` with `caller`, `name` and
`agents`): Cloud makes the token from the grant, writes only its digest, and rolls the Agent's
service. A grant with the same caller and name keeps the grant and its token, with what it reads
set to the agents named; another caller or name is a new grant, replacing the old. Cloud refuses
an API key (`person_required`), the controller a Compass enrollment made or Compass's own name
(`fork_controller_conflict`), the Agent itself or a built-in as the caller, and an install that
can't make tokens (`reach_unavailable`). A Cloud from before such grants refuses `caller`
(HTTP 422), which the command says plainly. The grant prints as one entry of `list`.

A grant whose calling Agent is a built-in paused with its feature (a Compass while continuous
improvement is turned off) carries `paused`: why, the feature, who changed it and when. `list`
shows such a grant as paused, kept as it is until the feature is on again, with the command that
brings it back (`resume_command`, in the same Cloud and Organization like `end_command`, never
with the API key file); a Cloud from before pausing sends no `paused`, and a grant shows as
before.

`calls` lists the calls made under the grants (`_cloud_reach_calls`).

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
from cayu.cli._cloud_compass import _invalid_here
from cayu.cli._cloud_features import _reworded, resume_command
from cayu.cli._cloud_gateway import _route_missing
from cayu.cli._cloud_project import is_application_slug
from cayu.cli._cloud_reach_calls import add_calls_parser, calls_refused, list_calls, render_calls
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_settings import _cell
from cayu.cli._output import terminal_safe

_PATH = "/v1/organization/reach-grants"
#: What a fork controller is never printed with: its token and the token's digest.
_NEVER_SHOWN = frozenset({"token", "token_sha256"})
#: The `reach` commands that change something.
WRITES = ("grant", "end", "rotate")

LIST_UNSUPPORTED = (
    "This Cayu Cloud doesn't list the grants between its Agents; it may be older than that. "
    "`cayu cloud compass agents` lists the Agents Compass reaches."
)
_LABEL_WIDTH = len("Host tools:")


def add_reach_parser(commands: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add `reach` to `cayu cloud`."""

    group = commands.add_parser(
        "reach",
        help=(
            "List which of the Organization's Agents may reach which and the calls they made, "
            "and make, end or rotate a grant."
        ),
        description=(
            "List the grants by which one of the Organization's Agents may reach another and "
            "the calls made under them, make one, end one, or rotate its token. A Compass "
            "enrollment is ended with `cayu cloud compass disable`."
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
    add_output_argument(add_calls_parser(actions), render_reach)

    grant = actions.add_parser(
        "grant",
        help="Let one of the Organization's Agents reach another.",
        description=(
            "Let the calling Agent reach this Agent, to read and fork the sessions of the "
            "agents named: Cayu Cloud sets the Agent's fork controller, makes its token from "
            "the grant, and rolls the Agent's service out again. Prints the grant as "
            "`cayu cloud reach list` does. The calling Agent fetches the token from Cayu Cloud "
            "with its own credential; it is never printed. The grant is the observe mode, with "
            "no host tools and no model runs. An Agent has one fork controller: running this "
            "again with the same caller and name keeps the grant and its token, and sets what "
            "it reads to the agents named now; another caller or name replaces the grant, and "
            "the old token stops working. Needs a signed-in developer or admin "
            "(`cayu cloud login`); Cloud refuses an API key, and a Compass enrollment, which "
            "`cayu cloud compass enroll` changes."
        ),
    )
    grant.add_argument(
        "--application",
        required=True,
        help="The Agent the calling Agent may reach, by its id or its name.",
    )
    grant.add_argument(
        "--caller",
        required=True,
        help=(
            "The calling Agent, which may reach it: another active Agent of the Organization, "
            "by its id or its name."
        ),
    )
    grant.add_argument(
        "--name",
        required=True,
        help=(
            "The fork controller's name. The Agent knows the calling Agent by it, as "
            "`fork-controller:NAME`."
        ),
    )
    grant.add_argument(
        "--agent",
        action="append",
        dest="agents",
        required=True,
        metavar="NAME",
        help=(
            "A Cayu agent inside the Agent whose sessions the calling Agent may read and fork; "
            "repeat for each. Name every agent to keep: one left out is no longer read."
        ),
    )
    add_output_argument(grant, render_reach)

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

    rotate = actions.add_parser(
        "rotate",
        help="Give the grant on an Agent a new token.",
        description=(
            "Give the grant by which another Agent reaches this Agent a new token: Cayu Cloud "
            "raises the grant's generation, replaces its token's digest and rolls the Agent's "
            "service out again, so the old token stops working. The token is never printed: "
            "the calling Agent fetches the new one from Cayu Cloud with its own credential "
            "(Compass, for a Compass enrollment, once the Agent refuses the old one). Needs a "
            "signed-in developer or admin (`cayu cloud login`); Cloud refuses an API key, and "
            "a grant whose token it doesn't make."
        ),
    )
    rotate.add_argument("--application", required=True, help=APPLICATION_HELP)
    add_output_argument(rotate, render_reach)


def reach_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: str | None,
    caller_id: str | None = None,
    recovery_arguments: Sequence[str] = (),
) -> dict[str, Any]:
    """Run one `cayu cloud reach` command and return its JSON answer. ``recovery_arguments``
    are the command's own ``--context``, ``--api-key-file`` and ``--organization``, which the
    command that ends each listed grant keeps, so a copied one acts where the list was read.
    ``caller_id`` is `grant`'s calling Agent, resolved like ``application_id``."""

    action = arguments.reach_command
    try:
        if action == "list":
            result = _list(client, recovery_arguments)
        elif action == "calls":
            result = list_calls(arguments, client, application_id)
        elif action == "grant":
            assert application_id is not None and caller_id is not None
            result = _grant(
                client,
                application_id,
                caller=caller_id,
                name=arguments.name,
                agents=arguments.agents,
                recovery_arguments=recovery_arguments,
            )
        elif action == "rotate":
            assert application_id is not None
            result = _rotate(client, application_id)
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
                "resume_command": _resume_command(item.get("paused"), recovery_arguments),
            }
            for item in items
        ]
    }


def _resume_command(pause: Any, recovery_arguments: Sequence[str]) -> str | None:
    """The command that brings a paused grant back, where the list was read; None for a grant
    that isn't paused (or a Cloud from before pausing)."""

    if not isinstance(pause, dict):
        return None
    return resume_command(pause.get("feature"), pause.get("reason"), recovery_arguments)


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


def _grant(
    client: CloudApiClient,
    application_id: str,
    *,
    caller: str,
    name: str,
    agents: Sequence[str],
    recovery_arguments: Sequence[str],
) -> dict[str, Any]:
    """The grant as one entry of `list`: the general route never makes a Compass enrollment
    (Cloud refuses Compass's name there), so its kind is `general`. Cloud's answer names no
    Agent's display name, so neither does the entry."""

    answer = client.request(
        "PUT",
        f"/v1/applications/{quote(application_id, safe='')}/fork-controller",
        payload={"caller": caller, "name": name, "agents": list(agents)},
    )
    controller = answer.get("fork_controller")
    service = answer.get("service")
    if not isinstance(controller, dict):
        raise CloudApiError(
            "api_response_invalid", "Cayu Cloud's answer to making the grant is invalid."
        )
    return {
        "application_id": application_id,
        "kind": "general",
        "fork_controller": {
            key: value for key, value in controller.items() if key not in _NEVER_SHOWN
        },
        "end_command": end_command("general", application_id, recovery_arguments),
        "resume_command": None,
        "service": service if isinstance(service, dict) else None,
    }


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


def _rotate(client: CloudApiClient, application_id: str) -> dict[str, Any]:
    answer = client.request(
        "POST", f"/v1/applications/{quote(application_id, safe='')}/fork-controller/rotate"
    )
    controller = answer.get("fork_controller")
    service = answer.get("service")
    if not isinstance(controller, dict):
        raise CloudApiError(
            "api_response_invalid", "Cayu Cloud's answer to rotating the grant is invalid."
        )
    return {
        "application_id": application_id,
        # Cloud answers no token or digest; neither is kept should one ever be sent.
        "fork_controller": {
            name: value for name, value in controller.items() if name not in _NEVER_SHOWN
        },
        "service": service if isinstance(service, dict) else None,
    }


def _explained(exc: CloudApiError, action: str) -> CloudApiError:
    """A Cloud older than the list or the calls in words. Cloud's own refusals keep their code and message:
    a Compass enrollment's (`fork_controller_conflict`) names `cayu cloud compass disable`, and
    an API key's (`person_required`) says to sign in."""

    if action == "list" and _route_missing(exc):
        return _reworded(exc, LIST_UNSUPPORTED, category="reach_grants_unsupported")
    if action == "calls":
        return calls_refused(exc) or _invalid_here(exc) or exc
    if action in WRITES and exc.status_code == 404 and exc.code is None:
        return _reworded(
            exc,
            "Cayu Cloud found no fork controller route for this Agent: the Agent may have "
            "been removed, or this Cayu Cloud may be older than the route.",
        )
    if action == "grant" and ("body.caller", "extra_forbidden") in exc.rejected_fields:
        return _reworded(
            exc,
            "This Cayu Cloud takes no calling Agent for a grant; it is older than grants "
            "between Agents, so `cayu cloud reach grant` can't make one there.",
        )
    if action == "rotate" and exc.code == "reach_not_granted":
        return _reworded(
            exc,
            f"{exc} No Agent reaches it through a grant, so there is no token to rotate; "
            "`cayu cloud reach list` shows the grants there are.",
        )
    return exc


def render_reach(output: Mapping[str, Any]) -> str:
    """What `list`, `calls`, `grant`, `end` and `rotate` print without `--json`."""

    result = output["result"]
    if output["operation"] == "reach.calls":
        return render_calls(result)
    if output["operation"] == "reach.grant":
        return "\n".join([*_grant_lines(result), *_service_lines(result)])
    if output["operation"] == "reach.rotate":
        return "\n".join(_rotated_lines(result))
    if output["operation"] == "reach.end":
        lines = [
            f"Ended the grant on {_cell(result.get('application_id'))}: its fork controller "
            "is removed, and no Agent reaches it through one."
        ]
        return "\n".join([*lines, *_service_lines(result)])
    items = result["items"]
    if not items:
        return "No Agent of this Organization may reach another."
    return "\n\n".join("\n".join(_grant_lines(item)) for item in items)


def _rotated_lines(result: Mapping[str, Any]) -> list[str]:
    controller = result["fork_controller"]
    generation = controller.get("generation")
    lines = [
        f"Rotated the grant on {_cell(result.get('application_id'))}"
        + ("" if generation is None else f": its token is now generation {_cell(generation)}")
        + ", and the old one stops working once the Agent's service rolls out again."
    ]
    caller = controller.get("caller")
    if controller.get("name") == "compass":
        lines.append(
            "Compass fetches the new token from Cayu Cloud once the Agent refuses the old one; "
            "it is never printed."
        )
    else:
        fetcher = "The calling Agent" if caller is None else _cell(caller)
        lines.append(
            f"{fetcher} fetches the new token from Cayu Cloud with its own credential; "
            "it is never printed."
        )
    return [*lines, *_service_lines(result)]


def _service_lines(result: Mapping[str, Any]) -> list[str]:
    """The Agent's service after a change rolled it, when Cloud answered it."""

    status = (result.get("service") or {}).get("status")
    return [] if status is None else [f"Its service: {_cell(status)}."]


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
    pause = grant.get("paused")
    if isinstance(pause, dict):
        heading += ", paused"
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
    if isinstance(pause, dict):
        fields.insert(0, ("Paused", _paused(pause, grant.get("resume_command"))))
    return [heading] + [f"  {(label + ':').ljust(_LABEL_WIDTH)} {value}" for label, value in fields]


def _paused(pause: Mapping[str, Any], command: object) -> str:
    """Why a grant is paused and how it comes back, from its ``paused`` and the command that
    brings it back (`_resume_command`)."""

    feature = pause.get("feature")
    named = "its feature" if not isinstance(command, str) else f"the {_cell(feature)} feature"
    reason = pause.get("reason")
    back = "turns the feature on again"
    if reason == "feature_off":
        why = f"{named} is turned off"
    elif reason == "not_in_level":
        why = f"{named} is at a level without the calling Agent"
        back = "sets the feature to a level that includes it"
    else:
        why = f"of {named} ({_cell(reason)})"
    by, at = pause.get("changed_by"), pause.get("changed_at")
    since = "" if at is None else f"since {_cell(at)}, "
    who = "" if by is None else f" (changed by {_cell(by)})"
    shown = f" (`{terminal_safe(command)}`)" if isinstance(command, str) else ""
    return (
        f"{since}because {why}{who}; it works again, as it was, once an Organization admin "
        f"{back}{shown}"
    )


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

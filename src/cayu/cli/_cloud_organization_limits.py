"""`cayu cloud organizations limits show|set`: the Organization's limits and ceilings.

`show` reads `GET /v1/organization/limits`: the limits the Cayu Cloud install sets for the
Organization (CPU, memory and running Agents, each null where none is set), what its Agents use
against them, each Agent that counts, and, as `ceilings`, the ceilings an admin of the
Organization sets. Reading needs a developer or an admin, or an API key that can read.

`set` replaces the ceilings (`PUT /v1/organization/limits/ceilings`). The one ceiling is
`compass_mission_budget_usd`, the most one mission on the Organization's Compound may spend, and
so the most an enrollment with Compass may set as its mission budget;
`--remove-compass-mission-budget` removes it. Only a signed-in admin of the Organization sets
them: Cloud refuses anyone else, an API key included, with `admin_required`, and an amount that
isn't one with `invalid_ceiling`. A ceiling changes no enrollment; Cloud checks it when
something asks for more (`CEILING_HOLDS`): it refuses an enrollment, a mission Compass files and
a person's or an API key's start with `over_organization_ceiling`, and leaves a mission Compass
made ready waiting.

A Cloud that answers no `ceilings` is older than them: `show` says they aren't offered, and
`set` says this Cloud can't set them. Both print text, or the JSON envelope with `--json`.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from typing import Any

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_features import _reworded
from cayu.cli._cloud_gateway import _route_missing
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_settings import _cell, _table

_PATH = "/v1/organization/limits"
_CEILINGS_PATH = f"{_PATH}/ceilings"
_MISSION_BUDGET = "compass_mission_budget_usd"
#: The `organizations limits` commands that change something.
WRITES = ("set",)

LIMITS_UNSUPPORTED = (
    "This Cayu Cloud doesn't report the Organization's limits; it may be older than them."
)
CEILINGS_UNSUPPORTED = (
    "This Cayu Cloud doesn't offer ceilings for the Organization; it may be older than them. "
    "Nothing changed."
)
_NOT_OFFERED = "not offered by this Cayu Cloud"
#: What Cayu Cloud does with each kind of request above the ceiling; `set` prints it.
CEILING_HOLDS = (
    "Cayu Cloud refuses with over_organization_ceiling an enrollment whose mission budget is "
    "above it, a mission Compass files above it, and a mission a person or an API key starts "
    "with a cost limit above it or unbounded; a start that names no cost limit runs under it. "
    "A mission Compass made ready above it isn't started: it waits, and Cloud tries it again on "
    "its later passes. An enrollment saved above it before stays as it is."
)
# How each limit Cloud names reads; one this CLI doesn't know is shown by its own name.
_DIMENSIONS = {
    "cpu_millis": "CPU (millicores)",
    "memory_mb": "Memory (MB)",
    "agents": "Running Agents",
}


def add_organization_limits_parser(
    actions: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Add `limits show|set` beside `organizations use`."""

    limits = actions.add_parser(
        "limits",
        help="Show the Organization's limits and use, and set its ceilings.",
        description=(
            "Show the limits the Cayu Cloud install sets for the Organization and what its "
            "Agents use against them, and the ceilings an admin of the Organization sets. "
            "Acts in the Organization the command acts in (`--organization` chooses another "
            "of yours)."
        ),
    )
    commands = limits.add_subparsers(dest="organization_limits_command", required=True)
    show = commands.add_parser(
        "show",
        help="Show the limits, what the Agents use, and the ceilings.",
        description=(
            "Show the Organization's limits (CPU, memory and running Agents; none where the "
            "install sets none), what its Agents use against them, each Agent that counts, and "
            "the ceilings its admin set. Needs a developer or an admin, or an API key that can "
            "read."
        ),
    )
    add_output_argument(show, render_organization_limits)

    change = commands.add_parser(
        "set",
        help="Set or remove the ceiling for one mission's spend (admins).",
        description=(
            "Set the most one mission on the Organization's Compound may spend, which is also "
            "the most an enrollment with Compass may set as its mission budget, or remove that "
            f"ceiling. {CEILING_HOLDS} Needs a signed-in Organization admin (`cayu cloud "
            "login`); Cloud refuses an API key."
        ),
    )
    budget = change.add_mutually_exclusive_group(required=True)
    budget.add_argument(
        "--compass-mission-budget-usd",
        metavar="USD",
        help='The ceiling in US dollars, such as "50" or "12.50".',
    )
    budget.add_argument(
        "--remove-compass-mission-budget",
        action="store_true",
        help="Remove the ceiling, so an enrollment's mission budget is bounded only by Compass.",
    )
    add_output_argument(change, render_organization_limits)


def organization_limits_command(
    arguments: argparse.Namespace, *, client: CloudApiClient
) -> dict[str, Any]:
    """Run one `cayu cloud organizations limits` command and return its JSON answer."""

    action = arguments.organization_limits_command
    try:
        if action == "show":
            result = _show(client)
        else:
            amount = (
                None
                if arguments.remove_compass_mission_budget
                else arguments.compass_mission_budget_usd
            )
            result = client.request("PUT", _CEILINGS_PATH, payload={_MISSION_BUDGET: amount})
    except CloudApiError as exc:
        raise _explained(exc, action) from None
    return {"operation": f"organizations.limits.{action}", "result": result}


def _show(client: CloudApiClient) -> dict[str, Any]:
    answer = client.request("GET", _PATH)
    if not isinstance(answer.get("limits"), dict) or not isinstance(answer.get("used"), dict):
        raise CloudApiError(
            "api_response_invalid", "Cayu Cloud's limits of the Organization are invalid."
        )
    if "ceilings" not in answer:
        # Older than ceilings: say so rather than leave it out, so none set and none offered
        # never read alike.
        return {**answer, "ceilings": None}
    return answer


def _explained(exc: CloudApiError, action: str) -> CloudApiError:
    """A Cloud older than the route in words, and who may set a ceiling. Cloud's other
    refusals keep their code and message (`invalid_ceiling`, `developer_required`)."""

    if _route_missing(exc):
        if action == "show":
            return _reworded(exc, LIMITS_UNSUPPORTED, category="organization_limits_unsupported")
        return _reworded(exc, CEILINGS_UNSUPPORTED, category="organization_ceilings_unsupported")
    if action == "set" and exc.status_code == 403 and exc.code in {None, "admin_required"}:
        reason = "" if exc.code is None else f"{exc} "
        return _reworded(
            exc,
            f"{reason}`cayu cloud organizations limits set` needs a signed-in Organization "
            "admin (`cayu cloud login`); an Organization API key can't set ceilings.",
            category="organization_admin_required",
        )
    return exc


def render_organization_limits(output: Mapping[str, Any]) -> str:
    """What `show` and `set` print without `--json`."""

    result = output["result"]
    if output["operation"] == "organizations.limits.set":
        return "\n".join(_ceiling_lines(result, changed=True))
    lines = [f"Organization {_cell(result.get('organization_id'))}"]
    limits, used = result["limits"], result["used"]
    rows = [
        (
            _DIMENSIONS.get(name, _cell(name)),
            _cell(used.get(name)),
            "none" if limits.get(name) is None else _cell(limits.get(name)),
        )
        for name in [*limits, *(name for name in used if name not in limits)]
    ]
    lines.append("  Limits the Cayu Cloud install sets:")
    lines += [f"    {line}" for line in _table(("LIMIT", "USED", "MAXIMUM"), rows)]
    listed = result.get("agents")
    agents = _agent_rows(listed if isinstance(listed, list) else [])
    if agents:
        lines.append("  Agents that count:")
        header = ("AGENT", "PROCESSES", "RUNS", "CPU (MILLICORES)", "MEMORY (MB)")
        lines += [f"    {line}" for line in _table(header, agents)]
    else:
        lines.append("  Agents that count: none")
    ceilings = result.get("ceilings")
    if not isinstance(ceilings, dict):
        lines.append(f"  Ceilings: {_NOT_OFFERED}")
    else:
        lines.append("  Ceilings its admin sets:")
        lines += [f"    {line}" for line in _ceiling_lines(ceilings, changed=False)]
    return "\n".join(lines)


def _ceiling_lines(ceilings: Mapping[str, Any], *, changed: bool) -> list[str]:
    amount = ceilings.get(_MISSION_BUDGET)
    currency = _cell(ceilings.get("currency") or "USD")
    if amount is not None:
        value = f"{_cell(amount)} {currency}"
    else:
        value = "removed" if changed else "none"
    lines = [f"Compass mission budget: {value}"]
    at, by = ceilings.get("set_at"), ceilings.get("set_by")
    if at is not None or by is not None:
        lines.append(f"Set: {_cell(at)} by {_cell(by)}")
    if changed and amount is not None:
        lines.append(CEILING_HOLDS)
    return lines


def _agent_rows(agents: Sequence[Any]) -> list[tuple[str, ...]]:
    return [
        (
            _cell(agent.get("application_id")),
            _processes(agent.get("processes")),
            _cell(agent.get("runs")),
            _cell(agent.get("cpu_millis")),
            _cell(agent.get("memory_mb")),
        )
        for agent in agents
        if isinstance(agent, dict)
    ]


def _processes(value: object) -> str:
    if not isinstance(value, list) or not value:
        return "-"
    return ", ".join(_cell(item) for item in value)

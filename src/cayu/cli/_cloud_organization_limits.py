"""`cayu cloud organizations limits show|set`: the Organization's limits and ceilings.

`show` reads `GET /v1/organization/limits`: the limits the Cayu Cloud install sets for the
Organization (CPU, memory and running Agents, each null where none is set), what its Agents use
against them, each Agent that counts, and, as `ceilings`, the ceilings an admin of the
Organization sets. A Cloud that also answers `quotas` lists every quota it declares, in its
order, with its value, where the value comes from and its use; `show` prints that list in place
of the limits, each quota it doesn't know by its title, value and unit, and skips an item it
can't read. A Cloud older than the list gets the limits as before. Reading needs a developer or
an admin, or an API key that can read.

`set` sets the ceilings it names (`PUT /v1/organization/limits/ceilings`) and leaves the others
as they are. `compass_mission_budget_usd` limits the budget a mission or enrollment
can request. Actual costs can be higher.
`--remove-compass-mission-budget` removes it. `run_max_steps` is the most model steps one run of
the Organization's Agents may take; `--remove-run-max-steps` removes it. Only a signed-in admin
of the Organization sets them: Cloud refuses anyone else, an API key included, with
`admin_required`, and a value that isn't one with `invalid_ceiling`. A ceiling changes no
enrollment or setting; Cloud checks it when something asks for more (`CEILING_HOLDS`,
`RUN_CEILING_HOLDS`): it refuses an enrollment, a mission Compass files, a person's or an API
key's start, and a settings change asking for more steps with `over_organization_ceiling`, leaves
a mission Compass made ready waiting, and gives each Agent's runs the lower run ceiling.

A Cloud that answers no `ceilings` is older than them: `show` says they aren't offered, and
`set` says this Cloud can't set them; one that answers no `run_max_steps` is older than that
ceiling, and the same holds for it. Both print text, or the JSON envelope with `--json`.
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Mapping, Sequence
from typing import Any

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_features import _reworded
from cayu.cli._cloud_gateway import _route_missing
from cayu.cli._cloud_mission_cost import MISSION_COST_NOTE
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_settings import _cell, _table

_PATH = "/v1/organization/limits"
_CEILINGS_PATH = f"{_PATH}/ceilings"
_MISSION_BUDGET = "compass_mission_budget_usd"
_RUN_STEPS = "run_max_steps"
#: The `organizations limits` commands that change something.
WRITES = ("set",)

LIMITS_UNSUPPORTED = (
    "This Cayu Cloud doesn't report the Organization's limits; it may be older than them."
)
CEILINGS_UNSUPPORTED = (
    "This Cayu Cloud doesn't offer ceilings for the Organization; it may be older than them. "
    "Nothing changed."
)
RUN_CEILING_UNSUPPORTED = "This Cayu Cloud can't set a ceiling on a run's steps; it may be older than it. Nothing changed."
_NOT_OFFERED = "not offered by this Cayu Cloud"
#: What Cayu Cloud does with each kind of request above the ceiling; `set` prints it.
CEILING_HOLDS = (
    "Cayu Cloud refuses with over_organization_ceiling an enrollment whose mission budget is "
    "above it, a mission Compass files above it, and a mission a person or an API key starts "
    "with a cost limit above it or unbounded; a start that names no cost limit uses this limit or a lower one. "
    f"{MISSION_COST_NOTE} "
    "A mission Compass made ready above it isn't started: it waits, and Cloud tries it again on "
    "its later passes. An enrollment saved above it before stays as it is."
)
#: What Cayu Cloud does with a request for more steps per run than the ceiling.
RUN_CEILING_HOLDS = (
    "Cayu Cloud refuses with over_organization_ceiling a settings change that asks an Agent for "
    "more steps per run (config.run.max_steps) or a higher run ceiling of its own "
    "(config.run.ceiling.max_steps). An Agent whose Release runs Cayu 0.24.0 or later gets the "
    "lower of its own run ceiling and this one, and its runs take no more steps; an older one "
    "can't hold it, and its settings say so."
)
# Where a quota's value comes from, as Cloud names it; one this CLI doesn't know shows as sent.
# `unset`, or none sent: neither an override, the plan nor the install sets it, so its default holds.
_SOURCES = {"unset": "default"}
# The words of a quota's value in its unit that read better otherwise.
_WORDS = {"included or none": {"none": "not included"}}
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
        help="Show the quotas or limits, what the Agents use, and the ceilings.",
        description=(
            "Show the Organization's quotas, each with its value, what its Agents use and "
            "where the value comes from (from a Cayu Cloud older than quotas, its limits: CPU, "
            "memory and running Agents, none where the install sets none), each Agent that "
            "counts, and the ceilings its admin set. Needs a developer or an admin, or an API "
            "key that can read."
        ),
    )
    add_output_argument(show, render_organization_limits)

    change = commands.add_parser(
        "set",
        help="Set or remove the ceilings on mission budgets and steps per run (admins).",
        description=(
            "Set or remove the ceilings it names, leaving the others as they are. The ceiling limits "
            f"the mission budget a person or Compass can request. {CEILING_HOLDS} The most model steps "
            f"one run of the Organization's Agents may take: {RUN_CEILING_HOLDS} Needs a "
            "signed-in Organization admin (`cayu cloud login`); Cloud refuses an API key."
        ),
    )
    budget = change.add_mutually_exclusive_group()
    budget.add_argument(
        "--compass-mission-budget-usd",
        metavar="USD",
        help='The highest mission stop limit allowed in US dollars, such as "50" or "12.50".',
    )
    budget.add_argument(
        "--remove-compass-mission-budget",
        action="store_true",
        help="Remove the ceiling, so an enrollment's mission budget is bounded only by Compass.",
    )
    steps = change.add_mutually_exclusive_group()
    steps.add_argument(
        "--run-max-steps",
        metavar="STEPS",
        type=_whole_steps,
        help="The most model steps one run of the Organization's Agents may take, such as 40.",
    )
    steps.add_argument(
        "--remove-run-max-steps",
        action="store_true",
        help="Remove the ceiling, so each Agent's runs are bounded only by its own settings.",
    )
    add_output_argument(change, render_organization_limits)


def _whole_steps(value: str) -> int:
    try:
        steps = int(value)
    except ValueError:
        steps = 0
    if steps < 1:
        raise argparse.ArgumentTypeError(f"must be a whole number of steps from 1, not {value!r}")
    return steps


def organization_limits_command(
    arguments: argparse.Namespace, *, client: CloudApiClient
) -> dict[str, Any]:
    """Run one `cayu cloud organizations limits` command and return its JSON answer."""

    action = arguments.organization_limits_command
    if action == "show":
        try:
            return {"operation": "organizations.limits.show", "result": _show(client)}
        except CloudApiError as exc:
            raise _explained(exc, action) from None
    payload = _named_ceilings(arguments)
    try:
        result = client.request("PUT", _CEILINGS_PATH, payload=payload)
    except CloudApiError as exc:
        raise _explained(exc, action, sent=payload) from None
    return {"operation": "organizations.limits.set", "changed": sorted(payload), "result": result}


def _named_ceilings(arguments: argparse.Namespace) -> dict[str, Any]:
    """The ceilings `set` names, each its value or None to remove it; Cloud leaves the rest."""

    payload: dict[str, Any] = {}
    if arguments.remove_compass_mission_budget:
        payload[_MISSION_BUDGET] = None
    elif arguments.compass_mission_budget_usd is not None:
        payload[_MISSION_BUDGET] = arguments.compass_mission_budget_usd
    if arguments.remove_run_max_steps:
        payload[_RUN_STEPS] = None
    elif arguments.run_max_steps is not None:
        payload[_RUN_STEPS] = arguments.run_max_steps
    if not payload:
        raise CloudApiError(
            "invalid_input",
            "Name a ceiling to set or remove: --compass-mission-budget-usd, "
            "--remove-compass-mission-budget, --run-max-steps or --remove-run-max-steps.",
        )
    return payload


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


def _explained(
    exc: CloudApiError, action: str, *, sent: Mapping[str, Any] | None = None
) -> CloudApiError:
    """A Cloud older than the route or the run ceiling in words, and who may set a ceiling.
    Cloud's other refusals keep their code and message (`invalid_ceiling`,
    `developer_required`)."""

    if (
        sent is not None
        and _RUN_STEPS in sent
        and exc.status_code == 422
        and (f"body.{_RUN_STEPS}", "extra_forbidden") in exc.rejected_fields
    ):
        return _reworded(
            exc, RUN_CEILING_UNSUPPORTED, category="organization_run_ceiling_unsupported"
        )
    if _route_missing(exc):
        if action == "show":
            return _reworded(exc, LIMITS_UNSUPPORTED, category="organization_limits_unsupported")
        return _reworded(exc, CEILINGS_UNSUPPORTED, category="organization_ceilings_unsupported")
    if action == "set" and exc.status_code == 403 and (exc.uncoded or exc.code == "admin_required"):
        reason = "" if exc.uncoded else f"{exc} "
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
        # `organization_limits_command` names at least one ceiling `set` sent.
        return "\n".join(_ceiling_lines(result, changed=set(output["changed"])))
    lines = [f"Organization {_cell(result.get('organization_id'))}"]
    listed_quotas = result.get("quotas")
    quotas = _quota_rows(listed_quotas if isinstance(listed_quotas, list) else [])
    if quotas:
        lines.append("  Quotas:")
        lines += [f"    {line}" for line in _table(("QUOTA", "VALUE", "FROM"), quotas)]
    else:
        lines += _limit_lines(result["limits"], result["used"])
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
        lines += [f"    {line}" for line in _ceiling_lines(ceilings, changed=None)]
    return "\n".join(lines)


def _limit_lines(limits: Mapping[str, Any], used: Mapping[str, Any]) -> list[str]:
    """The limits table of a Cloud that lists no quotas."""

    rows = [
        (
            _DIMENSIONS.get(name, _cell(name)),
            _cell(used.get(name)),
            "none" if limits.get(name) is None else _cell(limits.get(name)),
        )
        for name in [*limits, *(name for name in used if name not in limits)]
    ]
    lines = ["  Limits the Cayu Cloud install sets:"]
    return lines + [f"    {line}" for line in _table(("LIMIT", "USED", "MAXIMUM"), rows)]


def _quota_rows(quotas: Sequence[Any]) -> list[tuple[str, str, str]]:
    """Each quota Cloud lists that this CLI can read, in Cloud's order: its title, its value
    (with its use where metered) and where the value comes from. An item of a shape it doesn't
    know, or without a value, is skipped (only an explicit null means no limit); none at all
    (an older Cloud) gives no rows."""

    rows: list[tuple[str, str, str]] = []
    for quota in quotas:
        if (
            not isinstance(quota, dict)
            or not isinstance(quota.get("name"), str)
            or "value" not in quota
        ):
            continue
        name, value, used = quota["name"], quota["value"], quota.get("used")
        if not name or not (value is None or isinstance(value, (bool, str)) or _finite(value)):
            continue
        title, unit, source = quota.get("title"), quota.get("unit"), quota.get("source")
        rows.append(
            (
                _cell(title if isinstance(title, str) and title else name),
                _quota_value(
                    value, used if _finite(used) else None, unit if isinstance(unit, str) else ""
                ),
                _cell(_SOURCES.get(source, source) if isinstance(source, str) else "default"),
            )
        )
    return rows


def _quota_value(value: bool | str | float | None, used: float | None, unit: str) -> str:
    """What the portal's "Your plan" says: "1.5 of 4 vCPU used", "512 MB of 8 GB used",
    "3 Agents used, no limit", "not included", or another word as Cloud sends it."""

    def amount(number: float) -> tuple[str, str]:
        if unit in _UNITS:
            return _UNITS[unit](number)
        return _number(number), unit

    if isinstance(value, bool):
        return "included" if value else "not included"
    if isinstance(value, str):
        return _cell(_WORDS.get(unit, {}).get(value, value))
    if value is None:
        return "no limit" if used is None else f"{_amount(*amount(used))} used, no limit"
    if used is None:
        return _amount(*amount(value))
    (used_number, used_unit), (number, most_unit) = amount(used), amount(value)
    used_text = used_number if used_unit == most_unit else _amount(used_number, used_unit)
    return _cell(f"{used_text} of {_amount(number, most_unit)} used")


def _amount(number: str, unit: str) -> str:
    return _cell(f"{number} {unit}".strip())


def _number(number: float) -> str:
    """A number as sent: a whole float without its ".0", another without float noise."""

    if isinstance(number, float):
        return str(int(number)) if number.is_integer() else f"{number:.12g}"
    return str(number)


def _vcpu(millis: float) -> tuple[str, str]:
    return _number(millis / 1000), "vCPU"


def _gb_or_mb(mb: float) -> tuple[str, str]:
    if mb >= 1024 and mb % 1024 == 0:
        return _number(mb / 1024), "GB"
    return _number(mb), "MB"


# Units the portal shows otherwise, by its rule (`formatCpu`, `formatMemory`): CPU in vCPU, and
# memory in GB where it is a whole number of them, otherwise in MB.
_UNITS = {"millicores": _vcpu, "MB": _gb_or_mb}


def _finite(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _ceiling_lines(ceilings: Mapping[str, Any], *, changed: set[str] | None) -> list[str]:
    """Each ceiling, or with ``changed`` (`set`) only the ones it named, then who set them and,
    for each one set, what Cloud does above it."""

    currency = _cell(ceilings.get("currency") or "USD")
    shown = {
        _MISSION_BUDGET: (
            "Highest mission stop limit",
            lambda value: f"{_cell(value)} {currency}",
        ),
        _RUN_STEPS: ("Steps per run", _cell),
    }
    lines: list[str] = []
    holds: list[str] = []
    for name, (label, text) in shown.items():
        if changed is not None and name not in changed:
            continue
        if name not in ceilings:
            value = _NOT_OFFERED
        elif ceilings[name] is not None:
            value = text(ceilings[name])
            holds.append(CEILING_HOLDS if name == _MISSION_BUDGET else RUN_CEILING_HOLDS)
        else:
            value = "none" if changed is None else "removed"
        lines.append(f"{label}: {value}")
    at, by = ceilings.get("set_at"), ceilings.get("set_by")
    if at is not None or by is not None:
        lines.append(f"Set: {_cell(at)} by {_cell(by)}")
    if changed is not None:
        lines += holds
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

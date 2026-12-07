"""`cayu cloud organizations tool-guards show|set|exempt|unexempt|dry-run`.

An Organization's tool guards make Cayu Cloud refuse a Release that leaves a tool unguarded:
`external_tools_guarded` (every tool with an external effect waits for a person's approval) and
`untrusted_sources_tainted` (every tool that brings outside content into a session is a taint
source protecting those tools). Cloud decides it from `cayu check --tag security --json`, which
it runs in each Release's image.

- `show` reads `GET /v1/organization/tool-guards`: the guards the Organization's admin turned on,
  the ones the install's operator requires, which are on, and the admin's exemptions. Reading
  needs a developer or an admin, or an API key that can read.
- `set` turns guards on or off (`PUT /v1/organization/tool-guards`), sending only the guards it
  names; Cloud keeps the other's setting. A guard the operator requires can't be turned off.
- `exempt` exempts one tool of one Agent, with a reason, and `unexempt` removes it
  (`/v1/organization/tool-guards/exemptions`). An exemption doesn't lift a guard the operator
  requires.
- `dry-run` lists which Agents' selected Releases would be refused with the guards it names on
  (both, when it names neither), and which would be admitted unchecked, with the reason (their
  check couldn't run or their `cayu` can't report a guard's diagnostic), from what Cloud kept
  when it admitted each Release.

Releases already admitted keep running when a guard is turned on; each Agent's next Release is
checked. Everything but `show` needs a signed-in Organization admin. Each prints text, or the
JSON envelope with `--json`.
"""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_features import _reworded
from cayu.cli._cloud_gateway import _route_missing
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_settings import _cell, _table

_PATH = "/v1/organization/tool-guards"
_EXEMPTIONS = f"{_PATH}/exemptions"
_DRY_RUN = f"{_PATH}/dry-run"
GUARDS = ("external_tools_guarded", "untrusted_sources_tainted")
#: The `organizations tool-guards` commands that change something: `set` the Organization's
#: guards, `exempt` and `unexempt` one Agent's exemption.
WRITES = ("set", "exempt", "unexempt")
AGENT_WRITES = ("exempt", "unexempt")

_SETTERS = {"operator": "the install's operator", "organization_admin": "an admin"}

UNSUPPORTED = (
    "This Cayu Cloud doesn't offer tool guards; it may be older than them. Nothing changed."
)


def add_tool_guards_parser(actions: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add `tool-guards` beside `organizations limits`."""

    group = actions.add_parser(
        "tool-guards",
        help="Show and set the tool guards the Organization's Releases must keep.",
        description=(
            "Show and set the tool guards Cayu Cloud admits the Organization's Releases under: "
            "external_tools_guarded (every tool with an external effect waits for a person) "
            "and untrusted_sources_tainted (every tool that brings outside content into a "
            "session is a taint source protecting those tools). Releases already running keep "
            "running; each Agent's next Release is checked."
        ),
    )
    commands = group.add_subparsers(dest="tool_guards_command", required=True)
    show = commands.add_parser(
        "show",
        help="Show the guards, who turned them on, and the exemptions.",
        description=(
            "Show which guards are on and who turned each on (an Organization admin, or the "
            "install's operator for every Organization), and each exempted tool with its "
            "reason. Needs a developer or an admin, or an API key that can read."
        ),
    )
    add_output_argument(show, render_tool_guards)

    change = commands.add_parser(
        "set",
        help="Turn guards on or off (admins).",
        description=(
            "Turn guards on or off; a guard not named keeps its setting. A guard the install's "
            "operator requires can't be turned off. Needs a signed-in Organization admin."
        ),
    )
    _add_guard_arguments(change)
    add_output_argument(change, render_tool_guards)

    exempt = commands.add_parser(
        "exempt",
        help="Exempt one tool of one Agent from the guards (admins).",
        description=(
            "Exempt one tool of one Agent from the Organization's guards, with a reason; Cloud "
            "keeps who made it. It replaces an earlier exemption of the same tool, and doesn't "
            "lift a guard the install's operator requires. Needs a signed-in Organization admin."
        ),
    )
    _add_tool_arguments(exempt)
    exempt.add_argument("--reason", required=True, help="Why the tool may run unguarded.")
    add_output_argument(exempt, render_tool_guards)

    unexempt = commands.add_parser(
        "unexempt",
        help="Remove one tool's exemption (admins).",
        description="Remove an exemption made with `exempt`. Needs a signed-in Organization admin.",
    )
    _add_tool_arguments(unexempt)
    add_output_argument(unexempt, render_tool_guards)

    dry_run = commands.add_parser(
        "dry-run",
        help=(
            "List the Agents whose current Release the guards would refuse or admit unchecked "
            "(admins)."
        ),
        description=(
            "List each Agent's selected Release and what the guards named here (both, when "
            "none is named), the ones the install requires and the current exemptions would "
            "do with it: refused, with each tool that refuses it; admitted_unchecked, with "
            "each guard Cloud couldn't check and why (its check couldn't run, or its cayu "
            "can't report the guard's diagnostic); or admitted. A Release Cloud admitted "
            "before it ran the check shows as not_checked. Changes nothing. Needs a signed-in "
            "Organization admin."
        ),
    )
    _add_guard_arguments(dry_run)
    add_output_argument(dry_run, render_tool_guards)


def _add_guard_arguments(parser: argparse.ArgumentParser) -> None:
    for guard in GUARDS:
        parser.add_argument(
            "--" + guard.replace("_", "-"),
            dest=guard,
            choices=("on", "off"),
            help=f"Turn {guard} on or off.",
        )


def _add_tool_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--application", required=True, help="The Agent (its name or id).")
    parser.add_argument("--tool", required=True, help="The tool's name, as `cayu check` names it.")


def tool_guards_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: Callable[[str], str],
) -> dict[str, Any]:
    """Run one `cayu cloud organizations tool-guards` command and return its JSON answer.
    ``application_id`` resolves `--application` to the Agent's id."""

    action = arguments.tool_guards_command
    try:
        result = _request(arguments, client=client, application_id=application_id)
    except CloudApiError as exc:
        raise _explained(exc, action) from None
    return {"operation": f"organizations.tool_guards.{action.replace('-', '_')}", "result": result}


def _chosen(arguments: argparse.Namespace) -> dict[str, bool]:
    return {
        guard: getattr(arguments, guard) == "on"
        for guard in GUARDS
        if getattr(arguments, guard) is not None
    }


def _request(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: Callable[[str], str],
) -> dict[str, Any]:
    action = arguments.tool_guards_command
    if action == "show":
        return client.request("GET", _PATH)
    if action == "set":
        chosen = _chosen(arguments)
        if not chosen:
            raise CloudApiError(
                "invalid_arguments",
                "Name a guard to change: --external-tools-guarded or --untrusted-sources-tainted.",
            )
        # Only the guards named: Cloud keeps the other as it is, so changing one never asks
        # to turn off one the install requires.
        return client.request("PUT", _PATH, payload=dict(chosen))
    if action == "dry-run":
        query = {guard: "true" if value else "false" for guard, value in _chosen(arguments).items()}
        return client.request("GET", _DRY_RUN, query=query or None)
    agent = application_id(arguments.application)
    if action == "exempt":
        return client.request(
            "POST",
            _EXEMPTIONS,
            payload={"application_id": agent, "tool": arguments.tool, "reason": arguments.reason},
        )
    client.request(
        "DELETE", f"{_EXEMPTIONS}/{quote(agent, safe='')}/{quote(arguments.tool, safe='')}"
    )
    return {"application_id": agent, "tool": arguments.tool, "removed": True}


def _explained(exc: CloudApiError, action: str) -> CloudApiError:
    """A Cloud older than tool guards, and who may change them, in words. Cloud's other
    refusals keep their code and message (`tool_guard_required_by_install` names the operator's
    setting)."""

    if _route_missing(exc) and exc.code not in {"agent_not_found", "exemption_not_found"}:
        return _reworded(exc, UNSUPPORTED, category="tool_guards_unsupported")
    if (
        action != "show"
        and exc.status_code == 403
        and exc.code
        in {
            None,
            "admin_required",
            "organization_admin_required",
        }
    ):
        return _reworded(
            exc,
            f"`cayu cloud organizations tool-guards {action}` needs a signed-in Organization "
            "admin (`cayu cloud login`); an Organization API key can't change tool guards.",
            category="organization_admin_required",
        )
    return exc


def render_tool_guards(output: Mapping[str, Any]) -> str:
    """What every `tool-guards` command prints without `--json`."""

    operation = output["operation"]
    result = output["result"]
    if operation.endswith(".dry_run"):
        return "\n".join(_dry_run_lines(result))
    if operation.endswith(".exempt"):
        return (
            f"Exempted {_cell(result.get('tool'))} of {_cell(result.get('application_id'))} "
            f"(by {_cell(result.get('created_by'))}): {_cell(result.get('reason'))}"
        )
    if operation.endswith(".unexempt"):
        return (
            f"Removed the exemption of {_cell(result.get('tool'))} of "
            f"{_cell(result.get('application_id'))}."
        )
    lines = []
    effective = result.get("effective") or {}
    for guard in GUARDS:
        state = effective.get(guard) or {}
        on = state.get("on") is True
        by = _SETTERS.get(str(state.get("set_by")), "")
        lines.append(f"{guard}: {'on' if on else 'off'}" + (f" (set by {by})" if by else ""))
    organization = result.get("organization") or {}
    if organization.get("set_by") is not None:
        lines.append(
            f"Changed: {_cell(organization.get('set_at'))} by {_cell(organization.get('set_by'))}"
        )
    exemptions = result.get("exemptions")
    rows = _exemption_rows(exemptions if isinstance(exemptions, list) else [])
    if rows:
        lines.append("Exemptions:")
        lines += [f"  {line}" for line in _table(("AGENT", "TOOL", "BY", "REASON"), rows)]
    else:
        lines.append("Exemptions: none")
    if operation.endswith(".set"):
        lines += ["", "Releases already running keep running; each Agent's next one is checked."]
    return "\n".join(lines)


def _exemption_rows(items: Sequence[Any]) -> list[tuple[str, ...]]:
    return [
        (
            _cell(item.get("application_id")),
            _cell(item.get("tool")),
            _cell(item.get("created_by")),
            _cell(item.get("reason"), limit=80),
        )
        for item in items
        if isinstance(item, dict)
    ]


def _dry_run_lines(result: Mapping[str, Any]) -> list[str]:
    parts = result.get("parts") or {}
    named = ", ".join(_cell(part) for part in parts) or "none"
    lines = [f"With {named} on:"]
    agents = result.get("agents")
    if not isinstance(agents, list) or not agents:
        return [*lines, "  No Agent has a selected Release."]
    for agent in agents:
        if not isinstance(agent, dict):
            continue
        name = agent.get("name") or agent.get("application_id")
        lines.append(
            f"  {_cell(name)} ({_cell(agent.get('release'))}): "
            f"{_cell(agent.get('outcome')).replace('_', ' ')}"
        )
        for item in agent.get("unchecked") or ():
            lines.append(
                f"    {_cell(item.get('part'))} not checked: {_cell(item.get('reason'), limit=200)}"
            )
        for item in agent.get("findings") or ():
            exempt = item.get("exempted_by")
            lines.append(
                f"    {_cell(item.get('part'))}: tool {_cell(item.get('tool'))} of agent "
                f"{_cell(item.get('agent'))} ({_cell(item.get('code'))})"
                + (f", exempted by {_cell(exempt)}" if exempt else "")
            )
    return lines

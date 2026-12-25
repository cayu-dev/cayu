"""`cayu cloud organizations telemetry show|enable|disable`: the Organization's Agent telemetry.

Where the Cayu Cloud install runs a telemetry collector, an admin of the Organization can have its
hosted Agents send their traces and counts there; the install forwards them to its monitoring.
Each Agent gets the standard OpenTelemetry settings at its next publication. Nothing is sent
unless its app builds an OpenTelemetry sink and its exporters from them
(`docs/opentelemetry-metrics.md`).

- `show` reads `GET /v1/organization/telemetry`: whether the admin turned it on (`enabled`),
  whether the install offers it (`offered`), whether the Agents send (`active`, both), and who
  changed it last. Reading needs a developer or an admin, or an API key that can read.
- `enable` and `disable` set it (`PUT /v1/organization/telemetry`). Only a signed-in admin of the
  Organization; Cloud refuses an API key. Turning it on where the install runs no collector is
  refused with `telemetry_not_offered`; turning it off always succeeds.

A Cloud older than the setting gives `organization_telemetry_unsupported`. Each prints text, or
the JSON envelope with `--json`.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from typing import Any

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_features import _reworded
from cayu.cli._cloud_gateway import _route_missing
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_settings import _cell

_PATH = "/v1/organization/telemetry"
#: The `organizations telemetry` commands that change something.
WRITES = ("enable", "disable")

UNSUPPORTED = (
    "This Cayu Cloud doesn't offer Agent telemetry; it may be older than it. Nothing changed."
)


def add_organization_telemetry_parser(
    actions: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    """Add `telemetry show|enable|disable` beside `organizations limits`."""

    group = actions.add_parser(
        "telemetry",
        help="Show and turn on or off sending the Agents' traces and counts to the install.",
        description=(
            "Show whether the Organization's Agents send their traces and counts to the Cayu "
            "Cloud install's telemetry collector, and turn it on or off. Acts in the "
            "Organization the command acts in (`--organization` chooses another of yours)."
        ),
    )
    commands = group.add_subparsers(dest="organization_telemetry_command", required=True)
    show = commands.add_parser(
        "show",
        help="Show whether the Agents send telemetry.",
        description=(
            "Show whether an admin turned telemetry on, whether the install offers it, whether "
            "the Agents send, and who changed it last. Needs a developer or an admin, or an API "
            "key that can read."
        ),
    )
    add_output_argument(show, render_organization_telemetry)
    for action, verb in (("enable", "on"), ("disable", "off")):
        change = commands.add_parser(
            action,
            help=f"Turn the Agents' telemetry {verb} (admins).",
            description=(
                f"Turn the Agents' telemetry {verb}. Each Agent takes the change at its next "
                "publication (a deploy, a rollback or an environment rollout). Needs a signed-in "
                "Organization admin (`cayu cloud login`); Cloud refuses an API key."
            ),
        )
        add_output_argument(change, render_organization_telemetry)


def organization_telemetry_command(
    arguments: argparse.Namespace, *, client: CloudApiClient
) -> dict[str, Any]:
    """Run one `cayu cloud organizations telemetry` command and return its JSON answer."""

    action = arguments.organization_telemetry_command
    try:
        if action == "show":
            result = client.request("GET", _PATH)
        else:
            result = client.request("PUT", _PATH, payload={"enabled": action == "enable"})
    except CloudApiError as exc:
        raise _explained(exc, action) from None
    return {"operation": f"organizations.telemetry.{action}", "result": result}


def _explained(exc: CloudApiError, action: str) -> CloudApiError:
    """A Cloud older than the setting, and who may change it, in words. Cloud's other refusals
    keep their code and message (`telemetry_not_offered` names the install's setting)."""

    if _route_missing(exc):
        return _reworded(exc, UNSUPPORTED, category="organization_telemetry_unsupported")
    if (
        action != "show"
        and exc.status_code == 403
        and (exc.uncoded or exc.code in {"admin_required", "organization_admin_required"})
    ):
        return _reworded(
            exc,
            f"`cayu cloud organizations telemetry {action}` needs a signed-in Organization "
            "admin (`cayu cloud login`); an Organization API key can't change it.",
            category="organization_admin_required",
        )
    return exc


def render_organization_telemetry(output: Mapping[str, Any]) -> str:
    """What every `telemetry` command prints without `--json`."""

    result = output["result"]
    enabled = result.get("enabled") is True
    offered = result.get("offered") is True
    if result.get("active") is True:
        state = "on: the Agents send their traces and counts to the install's collector"
    elif enabled:
        state = "off: turned on, but this install runs no telemetry collector"
    elif offered:
        state = "off (the install offers it)"
    else:
        state = "off (the install doesn't offer it)"
    lines: list[str] = [f"Telemetry: {state}"]
    if result.get("set_by") is not None:
        lines.append(f"Changed: {_cell(result.get('set_at'))} by {_cell(result.get('set_by'))}")
    if not output["operation"].endswith(".show"):
        lines += ["", "Each Agent takes the change at its next publication."]
    return "\n".join(lines)

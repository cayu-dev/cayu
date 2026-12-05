"""`cayu cloud gateway timezone`: the Organization's Gateway policy timezone.

The timezone decides where the Organization's daily, weekly and monthly caps and alert budgets
begin and end. A change doesn't apply at once: Cloud schedules it for the Organization's next
midnight in its current timezone (`/v1/gateway/policies/schedule`), and until then the current
timezone's windows stay in force. Scheduling another change before that replaces the pending
one; a pending change can't be cancelled, only replaced. Only an Organization admin reads or
sets it.
"""

from __future__ import annotations

import argparse
import uuid
from collections.abc import Mapping
from datetime import UTC, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError, available_timezones

from cayu.cli._output import terminal_safe

_MAX_NAME = 100


def add_timezone_parser(areas: argparse._SubParsersAction[argparse.ArgumentParser]) -> None:
    """Add `timezone` to `cayu cloud gateway`."""

    timezone = areas.add_parser(
        "timezone",
        help="Show and set the Organization's Gateway policy timezone.",
        description=(
            "Show or set the timezone the Organization's daily, weekly and monthly caps and "
            "alert budgets follow. A change takes effect at the next midnight in the current "
            "timezone, not at once."
        ),
    )
    actions = timezone.add_subparsers(dest="gateway_timezone_command", required=True)
    show = actions.add_parser(
        "show",
        help="Show the timezone in force and any change waiting to take effect.",
        description="Show the Organization's policy timezone and its pending change, if any.",
    )
    _add_json_argument(show)
    change = actions.add_parser(
        "set",
        help="Schedule a new timezone for the next midnight.",
        description=(
            "Schedule the Organization's policy timezone, an IANA name such as Europe/London. "
            "It takes effect at the next midnight in the current timezone; a change already "
            "pending is replaced, and can't be cancelled."
        ),
    )
    change.add_argument(
        "timezone", type=timezone_name, help="An IANA timezone, such as Asia/Tokyo."
    )
    _add_json_argument(change)
    show.set_defaults(_cloud_render=render_timezone)
    change.set_defaults(_cloud_render=render_timezone)


def _add_json_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--json", action="store_true", help="Print the JSON envelope instead of text."
    )


def timezone_name(value: str) -> str:
    """The canonical IANA name of ``value``, or a refusal saying what is accepted."""

    if not 1 <= len(value) <= _MAX_NAME:
        raise argparse.ArgumentTypeError(f"must be an IANA timezone of 1 to {_MAX_NAME} characters")
    try:
        # A case-insensitive file system finds "europe/london", which Cloud's zone list doesn't.
        if value in available_timezones():
            return ZoneInfo(value).key
    except (ValueError, ZoneInfoNotFoundError, OSError):
        pass
    raise argparse.ArgumentTypeError(
        f"{value!r} isn't an IANA timezone name; use one such as Europe/London or Asia/Tokyo"
    )


def next_midnight(now: datetime, zone: str) -> datetime:
    """The first instant of the day after ``now``'s in ``zone``, as Cloud's daily window ends it.

    When that midnight doesn't exist (a forward clock change skips it), it is the first valid
    instant after it.
    """

    local = datetime.combine(now.astimezone(ZoneInfo(zone)).date() + timedelta(days=1), time.min)
    return _first_instant(local, ZoneInfo(zone))


def _first_instant(local: datetime, zone: ZoneInfo) -> datetime:
    candidates = []
    projections = []
    for fold in (0, 1):
        instant = local.replace(tzinfo=zone, fold=fold).astimezone(UTC)
        projections.append(instant)
        if instant.astimezone(zone).replace(tzinfo=None) == local:
            candidates.append(instant)
    if candidates:
        return min(candidates)
    before, after = sorted(projections)
    while after - before > timedelta(microseconds=1):
        middle = before + (after - before) // 2
        if middle.astimezone(zone).replace(tzinfo=None) < local:
            before = middle
        else:
            after = middle
    return after


class TimezoneRefused(Exception):
    """A change that can't be scheduled, and why; nothing was sent."""


def transition(expected: Mapping[str, Any], target: str, now: datetime) -> dict[str, Any] | None:
    """The transition that schedules ``target``, or ``None`` when it is already in force or
    already the pending change.

    ``expected`` is the schedule's current expectation. A new change starts at revision 1 under
    a new ID; one replacing a pending change keeps its ID at the next revision, as Cloud
    requires. A pending change can't be cancelled, and one that is due can't be replaced.
    """

    active, pending = expected["active_timezone"], expected.get("pending")
    if pending is None:
        if target == active:
            return None
    elif target == pending["target_timezone"]:
        return None
    elif target == active:
        raise TimezoneRefused(
            f"A change to {terminal_safe(str(pending['target_timezone']))} is pending and can't be "
            "cancelled; schedule another timezone to replace it, or wait until it takes effect "
            f"at {terminal_safe(str(pending['effective_at']))}. Nothing was changed."
        )
    elif now >= datetime.fromisoformat(pending["effective_at"]):
        raise TimezoneRefused(
            f"The change to {terminal_safe(str(pending['target_timezone']))} is taking effect now; "
            "run `show`, then "
            "set the timezone again once it has. Nothing was changed."
        )
    wire: dict[str, Any] = {
        "schema_version": 1,
        "target_timezone": target,
        "requested_at": now.astimezone(UTC).isoformat(),
        "effective_at": next_midnight(now, active).isoformat(),
    }
    if pending is None:
        return wire | {"transition_id": str(uuid.uuid4()), "revision": 1}
    return wire | {"transition_id": pending["transition_id"], "revision": pending["revision"] + 1}


def summary(
    organization: str, expected: Mapping[str, Any], *, changed: bool | None = None
) -> dict[str, Any]:
    """What `show` and `set` report: the timezone in force and the pending change; `set` adds
    whether it scheduled one (`changed`)."""

    pending = expected.get("pending")
    return {
        "organization_id": organization,
        "active_timezone": expected["active_timezone"],
        **({} if changed is None else {"changed": changed}),
        "pending": None
        if pending is None
        else {
            "target_timezone": pending["target_timezone"],
            "requested_at": pending["requested_at"],
            "effective_at": pending["effective_at"],
            "transition_id": pending["transition_id"],
            "revision": pending["revision"],
        },
    }


def render_timezone(outcome: Mapping[str, Any]) -> str:
    cell = _cell
    result = outcome["result"]
    lines = [
        f"Organization: {cell(result['organization_id'])}",
        f"Timezone in force: {cell(result['active_timezone'])}",
    ]
    pending = result["pending"]
    if pending is None:
        lines.append("Pending change: none")
    else:
        lines.append(
            f"Pending change: {cell(pending['target_timezone'])}, taking effect "
            f"{cell(pending['effective_at'])} (the next midnight in "
            f"{cell(result['active_timezone'])}); until then {cell(result['active_timezone'])} "
            "windows stay in force."
        )
    return "\n".join(lines)


def _cell(value: object) -> str:
    return "-" if value is None or value == "" else terminal_safe(str(value))

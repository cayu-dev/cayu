"""The rules Cayu Cloud applies to a `[[schedules]]` entry, checked before anything is uploaded.

Cloud runs an Agent's schedules as Kubernetes CronJobs, so an expression is what a CronJob takes,
or one of two forms that translate to it exactly:

- `<minutes> <hours> <day-of-month> <month> <day-of-week>` or a macro such as `@daily`, read as
  Kubernetes reads them (`cron.ParseStandard` of robfig/cron v3). Days of the week are 0-6 from
  Sunday. When both day fields are set, a run starts when either matches;
- `cron(<minutes> <hours> <day-of-month> <month> <day-of-week> <year>)`: the same fields, but with
  days of the week 1-7 from Sunday and any year (`*` or `?`);
- `rate(<n> minute|minutes|hour|hours|day|days)` where the interval divides the clock: a minute
  rate that divides an hour, an hour rate that divides a day, or `rate(1 day)`.

`L`, `W`, `#` and a year limit are refused, since a CronJob can't run them. So is `@every`, which
the parser takes but Kubernetes doesn't document: it counts from the last run, not on the clock.

A schedule's `timezone` is an IANA zone name (`America/Los_Angeles`) its cron fields or macro are
read in, so it fires at the same local time all year; without one it is UTC. Kubernetes decides
what a time that a clock change skips or repeats does. A `rate()` expression counts an interval,
not a time of day, so it takes no zone.
"""

from __future__ import annotations

import re
from functools import cache
from zoneinfo import available_timezones

from cayu.cli._cloud_api import CloudApiError

#: The zone a schedule without `timezone` runs in, and the names Cloud treats as that zone.
DEFAULT_SCHEDULE_TIMEZONE = "UTC"
UTC_NAMES = frozenset({"UTC", "Etc/UTC"})

_RATE = re.compile(r"rate\((\d+) (minute|minutes|hour|hours|day|days)\)")
_CRON = re.compile(r"cron\((.*)\)")
_UNSUPPORTED_CRON = re.compile(r"[LW#]", re.IGNORECASE)
_ZONE_PREFIX = re.compile(r"(CRON_)?TZ=")
_MACROS = ("@yearly", "@annually", "@monthly", "@weekly", "@daily", "@midnight", "@hourly")
_FORMS = (
    "use the five fields <minutes> <hours> <day-of-month> <month> <day-of-week>, a macro such as "
    "@daily, rate(<n> minutes|hours|days) or "
    "cron(<minutes> <hours> <day-of-month> <month> <day-of-week> <year>)"
)
_MONTHS = {
    name: number
    for number, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), 1
    )
}
_DAYS = ("sun", "mon", "tue", "wed", "thu", "fri", "sat")
# Month and day names, which may contain L or W without being those tokens.
_NAMES = re.compile("|".join((*_MONTHS, *_DAYS)), re.IGNORECASE)
# Each field's name, lowest and highest value, and the names it takes. The day of the week comes
# after these, numbered from 0 or from 1.
_FIELDS: tuple[tuple[str, int, int, dict[str, int]], ...] = (
    ("minutes", 0, 59, {}),
    ("hours", 0, 23, {}),
    ("day-of-month", 1, 31, {}),
    ("month", 1, 12, _MONTHS),
)
# A number as the parser reads it: ASCII digits that fit 64 bits, with an optional plus sign.
_NUMBER = re.compile(r"\+?0*[0-9]{1,18}")
# An IANA name's shape, for a machine whose zone database can't be listed.
_ZONE_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_+-]*(/[A-Za-z0-9][A-Za-z0-9_+-]*){0,2}")
_ZONE_NAME_MAX = 64


def _invalid(message: str) -> CloudApiError:
    return CloudApiError("manifest_invalid", message)


def check_schedule_expression(expression: str) -> None:
    """Refuse ``expression`` unless Cayu Cloud can run it as a Kubernetes CronJob."""

    value = expression.strip()
    rate = _RATE.fullmatch(value)
    if rate is not None:
        _check_rate(int(rate.group(1)), rate.group(2), expression)
        return
    cron = _CRON.fullmatch(value)
    if cron is not None:
        fields = cron.group(1).split()
        if len(fields) != 6:
            raise _invalid(
                f"Schedule {expression!r} must have six cron fields inside cron(); a five-field "
                "schedule is written without cron()."
            )
        if fields[5] not in {"*", "?"}:
            raise _invalid(f"Schedule {expression!r} limits the year, which Kubernetes can't run.")
        _check_fields(fields[:5], expression, first_day=1)
        return
    if _ZONE_PREFIX.match(value):
        raise _invalid(
            f"Schedule {expression!r} sets a time zone in the expression; set the schedule's "
            "timezone instead."
        )
    if value.startswith("@"):
        _check_macro(value, expression)
        return
    fields = value.split()
    if len(fields) != 5:
        raise _invalid(f"Schedule {expression!r} can't run on Cayu Cloud: {_FORMS}.")
    _check_fields(fields, expression, first_day=0)


def _check_macro(value: str, expression: str) -> None:
    if value.split()[0] == "@every":
        raise _invalid(
            f"Schedule {expression!r} counts from its last run, not on the clock: use rate(), "
            "such as rate(15 minutes), or cron fields."
        )
    # Kubernetes takes a macro only as it is written here, without spaces around it.
    if expression not in _MACROS:
        raise _invalid(
            f"Schedule {expression!r} is not a macro Kubernetes takes: use one of "
            f"{', '.join(_MACROS)}, written exactly so."
        )


def _check_rate(count: int, unit: str, expression: str) -> None:
    singular = unit.rstrip("s")
    if count < 1 or (count == 1) != (unit == singular):
        raise _invalid(f"Schedule {expression!r} is not a valid rate expression.")
    if (
        (singular == "minute" and 60 % count == 0 and count < 60)
        or (singular == "hour" and 24 % count == 0 and count < 24)
        or (singular == "day" and count == 1)
    ):
        return
    raise _invalid(
        f"Schedule {expression!r} can't keep its exact interval on Kubernetes, which runs "
        "schedules on the clock: use a minute rate that divides an hour, an hour rate that "
        "divides a day, rate(1 day), or cron fields."
    )


def _check_fields(fields: list[str], expression: str, *, first_day: int) -> None:
    """Check the five cron fields, with days of the week numbered from ``first_day`` (Sunday)."""

    if any(_UNSUPPORTED_CRON.search(_NAMES.sub("", field)) for field in fields):
        raise _invalid(
            f"Schedule {expression!r} uses L, W or #, which Kubernetes schedules don't support."
        )
    days = {name: number for number, name in enumerate(_DAYS, first_day)}
    bounds = (*_FIELDS, ("day-of-week", first_day, first_day + 6, days))
    for field, (label, lowest, highest, names) in zip(fields, bounds, strict=True):
        # The parser skips an empty list item.
        for item in filter(None, field.split(",")):
            problem = _item_problem(item, lowest, highest, names)
            if problem is not None:
                raise _invalid(
                    f"Schedule {expression!r} has {item!r} in its {label} field, {problem}."
                )


def _item_problem(item: str, lowest: int, highest: int, names: dict[str, int]) -> str | None:
    """What Kubernetes refuses in one list item of a cron field, or None when it takes it."""

    base, *steps = item.split("/")
    if len(steps) > 1:
        return "which has more than one step"
    if steps and (_NUMBER.fullmatch(steps[0]) is None or int(steps[0]) == 0):
        return "whose step is not a whole number of at least 1"
    ends = base.split("-")
    if ends[0] in {"*", "?"}:
        # The parser reads no further, so it takes `*-5` as `*`.
        return None
    if len(ends) > 2:
        return "which is not a value or a range"
    values: list[int] = []
    for end in ends:
        value = names.get(end.lower())
        if value is None and _NUMBER.fullmatch(end) is not None:
            value = int(end)
        if value is None:
            return "which is not a value it takes"
        if not lowest <= value <= highest:
            return f"which is outside {lowest}-{highest}"
        values.append(value)
    if values[0] > values[-1]:
        return "a range that runs backwards"
    return None


@cache
def _known_zones() -> frozenset[str]:
    # `localtime` links to the host's own zone and `Factory` is tzdata's placeholder: neither
    # names a place. Cloud refuses both too.
    return frozenset(available_timezones()) - {"localtime", "Factory"}


def check_schedule_timezone(timezone: object, *, expression: str, name: str) -> None:
    """Refuse a `timezone` that isn't an IANA zone name, or one on a `rate()` schedule."""

    if type(timezone) is not str or not timezone:
        raise _invalid(
            f'Schedule "{name}" timezone must be an IANA time zone name, such as '
            "America/Los_Angeles."
        )
    known = _known_zones()
    # Without a zone database here (Windows without tzdata), only the name's shape is checked;
    # Cloud still refuses a name it doesn't know.
    unknown = (
        timezone not in known
        if known
        else len(timezone) > _ZONE_NAME_MAX or _ZONE_NAME.fullmatch(timezone) is None
    )
    if unknown:
        raise _invalid(
            f'Schedule "{name}" timezone {timezone!r} is not an IANA time zone name, such as '
            "America/Los_Angeles."
        )
    if timezone not in UTC_NAMES and _RATE.fullmatch(expression.strip()) is not None:
        raise _invalid(
            f'Schedule "{name}" sets timezone {timezone!r} on {expression!r}: a rate() '
            "expression counts an interval, not a time of day, so it takes no time zone. "
            "Use cron fields, or remove timezone."
        )

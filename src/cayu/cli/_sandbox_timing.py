"""Read legacy broker audit clocks. All durations are in seconds."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any


def _time(value: object) -> datetime | None:
    if isinstance(value, str):
        try:
            stamp = datetime.fromisoformat(value)
            if stamp.tzinfo:
                return stamp.astimezone(UTC)
        except (ValueError, OverflowError):
            pass
    return None


def legacy_timing(record: Mapping[str, Any], events: Any) -> dict[str, Any]:
    now = datetime.now(UTC)
    created = _time(record.get("created_at"))
    ready = _time(record.get("ready_at"))
    ongoing = record.get("status") in ("ready", "provisioning", "destroying")
    end = now if ongoing else _time(record.get("destroyed_at"))
    starts: dict[str, datetime] = {}
    spans = []
    incomplete = False
    transfers = False
    kinds = set()
    for event in events if isinstance(events, list) else ():
        if not isinstance(event, Mapping) or (at := _time(event.get("at"))) is None:
            incomplete = True
            continue
        kind = event.get("kind")
        if not isinstance(kind, str):
            incomplete = True
            continue
        kinds.add(kind)
        detail = event.get("detail")
        key = detail.get("command_id") if isinstance(detail, Mapping) else None
        if kind in ("failed", "allocation_released") and record.get("status") == "failed":
            end = at
        if kind == "command_started":
            if not isinstance(key, str) or key in starts:
                incomplete = True
            else:
                starts[key] = at
        elif kind in ("command_finished", "command_cancelled"):
            start = starts.pop(key, None) if isinstance(key, str) else None
            if start is None or start > at:
                incomplete = True
            else:
                spans.append((start, at))
        elif kind.startswith(("archive_", "copy_")):
            transfers = True
    activity = record.get("activity")
    commands = activity.get("commands") if isinstance(activity, Mapping) else None
    # Only a current running count corroborates unmatched command starts.
    if isinstance(commands, Mapping):
        if commands.get("count") != len(starts) + len(spans):
            incomplete = True
        elif record.get("status") == "ready" and end and commands.get("running") == len(starts):
            spans.extend((start, end) for start in starts.values())
            starts.clear()
    complete = (
        not (starts or incomplete)
        and {"requested", "ready"} <= kinds
        and (ongoing or "destroyed" in kinds)
    )

    result: dict[str, Any] = {
        "source": "legacy_events",
        "ongoing": ongoing,
        "time_to_ready": (ready - created).total_seconds()
        if ready and created and ready >= created
        else None,
        "lifetime": (end - created).total_seconds() if end and created and end >= created else None,
        "gap_total": None,
        "gap_longest": None,
        "transfer_union": None,
        "complete": False,
    }
    if ready and end and end >= ready:
        cursor = ready
        gaps = []
        for start, stop in sorted(spans):
            if stop <= ready or start >= end:
                continue
            gaps.append(max(0.0, (start - cursor).total_seconds()))
            cursor = max(cursor, min(end, stop))
        gaps.append((end - cursor).total_seconds())
        wall = (end - ready).total_seconds() - sum(gaps)
        result["known_command_seconds"] = wall if spans or complete else None
        result["command_union"] = wall if complete else None
        if complete and not transfers:
            result.update(complete=True, gap_total=sum(gaps), gap_longest=max(gaps))
    return result


def timing_lines(timing: Mapping[str, Any]) -> list[str]:
    def seconds(name: str) -> str:
        value = timing.get(name)
        return f"{value:g}s" if isinstance(value, (int, float)) else "unknown"

    lines = [
        f"Time to ready {seconds('time_to_ready')}  Lifetime {seconds('lifetime')}"
        + (" (ongoing)" if timing.get("ongoing") else ""),
        f"Command wall time {seconds('command_union')}  Transfers {seconds('transfer_union')}",
        f"No recorded activity {seconds('gap_total')}  Longest gap {seconds('gap_longest')}",
    ]
    if not timing.get("complete"):
        lines.append("Incomplete activity history.")
    if any(name in timing for name in ("queue", "quota", "meter", "teardown")):
        lines.append(
            f"Queue {seconds('queue')}  Quota {seconds('quota')}  Reservation {seconds('meter')}  Teardown {seconds('teardown')}"
        )
    coverage = timing.get("pool_coverage") or "unavailable"
    lines.append(
        f"Caller-reported pool time {seconds('reported_pool_total')} ({coverage}, server receipt clock)"
    )
    stays = timing.get("reported_pool_intervals")
    for stay in stays if isinstance(stays, list) else ():
        if isinstance(stay, Mapping) and isinstance(stay.get("seconds"), (int, float)):
            lines.append(f"  {stay['seconds']:g}s · {stay.get('outcome') or 'unknown'}")
    return lines

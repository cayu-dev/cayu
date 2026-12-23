"""``list_sandboxes`` sends the broker's filters and refuses an answer that ignored them."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pytest

from cayu.sandbox_broker import SandboxBrokerError, SandboxProvenance
from cayu.testing import FakeSandboxBroker

_SINCE = datetime(2026, 10, 18, 13, tzinfo=UTC)


async def _filled(broker: FakeSandboxBroker) -> dict[str, str]:
    """Three sandboxes by the name of what each is for."""

    made = {}
    for name, labels, provenance in (
        ("build", {"kind": "build", "team": "a"}, SandboxProvenance(session_id="s1", task_id="t1")),
        ("test", {"kind": "test", "team": "a"}, SandboxProvenance(session_id="s1", task_id="t2")),
        ("plain", {}, None),
    ):
        runner = await broker.runner(labels=labels, provenance=provenance)
        made[runner.sandbox_id] = name
        if name == "test":
            broker.sandboxes[runner.sandbox_id].created_at = "2026-10-18T14:00:00Z"
    return made


@pytest.mark.parametrize(
    ("filters", "found"),
    [
        ({}, {"build", "test", "plain"}),
        ({"session": "s1"}, {"build", "test"}),
        ({"task": "t2"}, {"test"}),
        ({"labels": {"team": "a"}}, {"build", "test"}),
        ({"labels": {"team": "a", "kind": "build"}}, {"build"}),
        ({"since": _SINCE}, {"test"}),
        # The broker echoes the time in UTC.
        ({"since": _SINCE.astimezone(timezone(timedelta(hours=-8)))}, {"test"}),
        # An hour New York has twice, on the day its clocks go back.
        ({"since": datetime(2026, 11, 1, 1, 30, tzinfo=ZoneInfo("America/New_York"))}, set()),
        ({"session": "s1", "labels": {"kind": "build"}, "status": "ready"}, {"build"}),
        ({"session": "s1", "status": "destroyed"}, set()),
    ],
)
def test_a_list_returns_only_what_every_filter_matches(
    tmp_path: Path, filters: dict[str, Any], found: set[str]
) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        made = await _filled(broker)
        sandboxes, cursor = await broker.client().list_sandboxes(**filters)
        assert {made[sandbox.id] for sandbox in sandboxes} == found and cursor is None

    asyncio.run(scenario())


def test_a_broker_that_ignores_a_filter_is_not_taken_to_have_filtered(tmp_path: Path) -> None:
    async def scenario() -> None:
        broker = FakeSandboxBroker(tmp_path)
        await _filled(broker)
        broker.list_filters = False
        client = broker.client()
        assert len((await client.list_sandboxes(status="ready"))[0]) == 3
        for filters in (
            {"session": "s1"},
            {"task": "t1"},
            {"labels": {"a": "b"}},
            {"since": _SINCE},
        ):
            with pytest.raises(
                SandboxBrokerError, match=f"filter the sandboxes by {next(iter(filters))}"
            ):
                await client.list_sandboxes(**filters)
        with pytest.raises(ValueError, match="time zone"):
            await client.list_sandboxes(since=datetime(2026, 10, 18))
        # An empty id would be sent as no filter at all.
        for empty in ({"session": ""}, {"task": ""}):
            with pytest.raises(ValueError, match="must not be empty"):
                await client.list_sandboxes(**empty)

    asyncio.run(scenario())

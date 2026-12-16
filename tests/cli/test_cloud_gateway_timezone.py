"""`cayu cloud gateway timezone show|set` over Cayu Cloud's policy schedule route."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from tests.cli.test_cloud_api_keys import cloud as _cloud
from tests.cli.test_cloud_gateway import (
    _IDENTITY,
    _ME,
    _ORG_POLICY,
    _READ,
    _body,
    _configuration,
    _refusal,
    _row,
    _run,
)

from cayu.cli import _cloud_gateway, main
from cayu.cli._cloud_gateway_timezone import next_midnight

cloud = _cloud

_SCHEDULE_ROUTE = "/v1/gateway/policies/schedule"
_NOW = datetime(2026, 12, 5, 10, 0, tzinfo=UTC)


def _schedule(active: str = "Europe/London", pending: dict[str, Any] | None = None) -> dict:
    return {
        "schema_version": 1,
        "expected": {
            "organization_id": "org_1",
            "active_timezone": active,
            "pending": pending,
        },
        "windows": [],
    }


def _pending(target: str = "Asia/Tokyo", revision: int = 1) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "transition_id": "transition-1",
        "revision": revision,
        "target_timezone": target,
        "requested_at": "2026-12-05T08:00:00+00:00",
        "effective_at": "2026-12-06T00:00:00+00:00",
    }


def _read(schedule: object) -> httpx.Response:
    return httpx.Response(
        200, json=_configuration(_row("organization", "org_1", _ORG_POLICY), schedule=schedule)
    )


def _scheduled(active: str, pending: dict[str, Any]) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "schema_version": 1,
            "change": {"after": {"schedule": _schedule(active, pending)}},
        },
    )


class _Frozen(datetime):
    @classmethod
    def now(cls, tz=None):  # type: ignore[no-untyped-def]
        return _NOW.astimezone(tz)


@pytest.fixture(autouse=True)
def _frozen_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_cloud_gateway, "datetime", _Frozen)


def test_the_next_midnight_follows_the_zone_and_its_clock_changes() -> None:
    assert next_midnight(_NOW, "Europe/London") == datetime(2026, 12, 6, tzinfo=UTC)
    assert next_midnight(_NOW, "Asia/Tokyo") == datetime(2026, 12, 5, 15, tzinfo=UTC)
    # 22:00 on the 4th in New York is already the 5th in UTC.
    assert next_midnight(datetime(2026, 12, 5, 3, tzinfo=UTC), "America/New_York") == datetime(
        2026, 12, 5, 5, tzinfo=UTC
    )
    # São Paulo skipped midnight on 4 November 2018: the day began at 01:00 (03:00 UTC).
    assert next_midnight(datetime(2018, 11, 3, 12, tzinfo=UTC), "America/Sao_Paulo") == datetime(
        2018, 11, 4, 3, tzinfo=UTC
    )


def test_show_prints_the_zone_in_force_and_the_pending_change(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): _read(_schedule(pending=_pending())),
        }
    )

    assert main(["cloud", "gateway", "timezone", "show"]) == 0

    assert _body(fake.requests[-1]) == {"keys": [["organization", "org_1"]]}
    lines = capsys.readouterr().out.splitlines()
    assert lines[1] == "Timezone in force: Europe/London"
    assert lines[2].startswith(
        "Pending change: Asia/Tokyo, taking effect 2026-12-06T00:00:00+00:00 "
        "(the next midnight in Europe/London)"
    )


def test_show_without_a_pending_change_says_none_and_json_gives_the_result(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): _read(_schedule()),
        }
    )

    assert main(["cloud", "gateway", "timezone", "show"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "Pending change: none"

    code, output = _run(["timezone", "show", "--json"], capsys)
    assert code == 0
    assert output["operation"] == "gateway.timezone.show"
    assert output["result"] == {
        "organization_id": "org_1",
        "active_timezone": "Europe/London",
        "pending": None,
    }


def test_set_schedules_the_change_for_the_next_midnight_and_shows_it_pending(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): _read(_schedule()),
            ("POST", _SCHEDULE_ROUTE): _scheduled("Europe/London", _pending()),
        }
    )

    code, output = _run(["timezone", "set", "Asia/Tokyo", "--json"], capsys)

    assert code == 0
    body = _body(fake.requests[-1])
    assert fake.requests[-1].url.path == _SCHEDULE_ROUTE
    transition = body["transition"]
    assert body["before"]["schedule"] == _schedule()
    assert (transition["target_timezone"], transition["revision"]) == ("Asia/Tokyo", 1)
    assert transition["requested_at"] == "2026-12-05T10:00:00+00:00"
    assert transition["effective_at"] == "2026-12-06T00:00:00+00:00"
    assert transition["transition_id"]
    assert output["result"]["changed"] is True
    assert output["result"]["pending"]["target_timezone"] == "Asia/Tokyo"
    assert output["result"]["active_timezone"] == "Europe/London"


def test_set_prints_when_the_change_takes_effect(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): _read(_schedule()),
            ("POST", _SCHEDULE_ROUTE): _scheduled("Europe/London", _pending()),
        }
    )

    assert main(["cloud", "gateway", "timezone", "set", "Asia/Tokyo"]) == 0

    text = capsys.readouterr().out
    assert "Timezone in force: Europe/London" in text
    assert "Pending change: Asia/Tokyo, taking effect 2026-12-06T00:00:00+00:00" in text


def test_set_replaces_a_pending_change_under_its_id_and_next_revision(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): _read(_schedule(pending=_pending())),
            ("POST", _SCHEDULE_ROUTE): _scheduled("Europe/London", _pending("Europe/Paris", 2)),
        }
    )

    code, _ = _run(["timezone", "set", "Europe/Paris", "--json"], capsys)

    assert code == 0
    transition = _body(fake.requests[-1])["transition"]
    assert (transition["transition_id"], transition["revision"]) == ("transition-1", 2)
    assert transition["target_timezone"] == "Europe/Paris"


@pytest.mark.parametrize(
    ("schedule", "target"),
    [(_schedule(), "Europe/London"), (_schedule(pending=_pending()), "Asia/Tokyo")],
)
def test_set_to_what_is_in_force_or_already_pending_sends_nothing(
    cloud, capsys: pytest.CaptureFixture[str], schedule: dict[str, Any], target: str
) -> None:
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): _read(schedule),
        }
    )

    code, output = _run(["timezone", "set", target, "--json"], capsys)

    assert code == 0
    assert output["result"]["changed"] is False
    assert all(request.url.path != _SCHEDULE_ROUTE for request in fake.requests)


def test_set_refuses_to_cancel_a_pending_change_or_replace_a_due_one(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): _read(_schedule(pending=_pending())),
        }
    )

    code, output = _run(["timezone", "set", "Europe/London"], capsys)
    assert code == 2
    assert "can't be cancelled" in output["error"]["message"]

    due = _pending() | {"effective_at": "2026-12-05T09:00:00+00:00"}
    fake.routes[("POST", _READ)] = _read(_schedule(pending=due))
    code, output = _run(["timezone", "set", "Europe/Paris"], capsys)
    assert code == 2
    assert "taking effect now" in output["error"]["message"]
    assert all(request.url.path != _SCHEDULE_ROUTE for request in fake.requests)


def test_set_refuses_a_name_that_is_not_an_iana_timezone_before_asking_cloud(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})

    code, output = _run(["timezone", "set", "Mars/Olympus"], capsys)

    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert "isn't an IANA timezone name" in output["error"]["message"]
    assert fake.requests == []


def test_a_refusal_from_cloud_keeps_its_code_and_message(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): _read(_schedule()),
            ("POST", _SCHEDULE_ROUTE): _refusal(
                400, "unsupported_request", "Refused: a change to Asia/Tokyo is pending."
            ),
        }
    )

    code, output = _run(["timezone", "set", "Asia/Tokyo"], capsys)

    assert code == 2
    assert output["error"]["code"] == "unsupported_request"
    assert "a change to Asia/Tokyo is pending" in output["error"]["message"]


def test_an_unknown_outcome_names_the_operation_and_how_to_read_it_back(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): _read(_schedule()),
            ("POST", _SCHEDULE_ROUTE): _refusal(
                409, "outcome_unknown", "Request outcome requires reconciliation."
            ),
        }
    )

    code, output = _run(["timezone", "set", "Asia/Tokyo"], capsys)

    assert code == 2
    message = output["error"]["message"]
    assert f"operation {_body(fake.requests[-1])['operation_id']}" in message
    assert "`cayu cloud gateway timezone show`" in message


def test_an_organization_not_enrolled_in_the_gateway_says_so(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): httpx.Response(200, json=_configuration(None, schedule=None)),
        }
    )

    code, output = _run(["timezone", "show"], capsys)

    assert code == 2
    assert "enrolled in the Gateway" in output["error"]["message"]


def test_set_says_where_it_acts_and_refuses_another_organization(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ME): httpx.Response(200, json=_IDENTITY),
            ("POST", _READ): _read(_schedule()),
            ("POST", _SCHEDULE_ROUTE): _scheduled("Europe/London", _pending()),
        }
    )

    assert main(["cloud", "gateway", "timezone", "set", "Asia/Tokyo"]) == 0
    assert "acting in Organization Test Organization (org_test)" in capsys.readouterr().err

    requests = len(fake.requests)
    code, output = _run(["timezone", "set", "Asia/Tokyo", "--organization", "org_other"], capsys)
    assert code == 2
    assert "org_other" in output["error"]["message"]
    assert len(fake.requests) == requests


def test_a_long_name_is_judged_by_the_zone_list_alone() -> None:
    import argparse

    from cayu.cli._cloud_gateway_timezone import timezone_name

    with pytest.raises(argparse.ArgumentTypeError, match="isn't an IANA timezone name"):
        timezone_name("Europe/" + "x" * 200)

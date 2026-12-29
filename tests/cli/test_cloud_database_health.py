"""`cayu cloud service database` over Cloud's Agent database health."""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from cayu.cli import _cloud_api, _cloud_database_health, main
from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_api import CloudApiClient
from cayu.cli._cloud_database_health import SERVER_READ_TIMEOUT_SECONDS, window_minutes

_AGENT = "/v1/applications/acme-agent"
_HEALTH = f"{_AGENT}/service/database"
_LIST = ("GET", "/v1/applications?lifecycle=all")
_AGENTS = httpx.Response(200, json={"items": [{"id": "acme-agent", "name": "Acme Agent"}]})

_ANSWER: dict[str, Any] = {
    "schema_version": 1,
    "application_id": "acme-agent",
    "observed_at": "2026-11-06T18:30:00+00:00",
    "window": {"start": "2026-11-06T17:30:00+00:00", "end": "2026-11-06T18:30:00+00:00"},
    "round_trips": {
        "path": "direct",
        "connect_ms": 21.4,
        "samples": 10,
        "median_ms": 0.62,
        "min_ms": 0.51,
        "max_ms": 1.9,
    },
    "connections": {
        "total": 7,
        "active": 1,
        "idle": 6,
        "idle_in_transaction": 0,
        "other": 0,
        "waiting_on_locks": 0,
    },
    "pooler": {
        "samples": 120,
        "tasks": 2,
        "queries": 51120,
        "queries_per_second": 14.2,
        "avg_query_ms": 1.1,
        "avg_transaction_ms": 3.4,
        "avg_wait_ms": 0.02,
        "max_wait_ms": 0.0,
        "max_client_waiting": 0,
        "max_server_connections": 4,
    },
    "server": {"connections": 41, "max_connections": 600, "warn_at": 360, "above_warning": False},
    "instance": {
        "shared": True,
        "instance_class": "db.t4g.small",
        "cpu_percent": {"average": 18.5, "max": 61.0},
        "cpu_credit_balance": {"latest": 140.2, "min": 132.0},
        "connections": {"max": 88},
    },
    "unavailable": {},
}
_STATUS = f"{_AGENT}/service"
_SERVER_ONLY = f"{_HEALTH}?parts=server"
_SERVICE: dict[str, Any] = {
    "application_id": "acme-agent",
    "status": "running",
    "database": {"name": "acme_agent", "provisioned": True, "schema_revision": 12},
}
# Cloud's answer to `?parts=server`: the other parts not asked for.
_SERVER_ANSWER: dict[str, Any] = {
    **_ANSWER,
    "round_trips": None,
    "connections": None,
    "pooler": None,
    "instance": None,
    "unavailable": dict.fromkeys(
        ("round_trips", "connections", "pooler", "instance"), "not_requested"
    ),
}


class _Cloud:
    def __init__(self, routes: dict[tuple[str, str], httpx.Response | Exception]) -> None:
        self.routes = {_LIST: _AGENTS, **routes}
        self.requests: list[httpx.Request] = []
        self.timeouts: list[object] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.routes[(request.method, request.url.raw_path.decode())]
        if isinstance(answer, Exception):
            raise answer
        return answer


@pytest.fixture
def cloud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Callable[[dict[tuple[str, str], httpx.Response | Exception]], _Cloud]:
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "cloud-config.json"))
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)

    def install(routes: dict[tuple[str, str], httpx.Response | Exception]) -> _Cloud:
        fake = _Cloud(routes)
        real_client = httpx.Client

        def client(**kwargs: Any) -> httpx.Client:
            fake.timeouts.append(kwargs.get("timeout"))
            return real_client(transport=httpx.MockTransport(fake), **kwargs)

        monkeypatch.setattr(_cloud_api.httpx, "Client", client)
        monkeypatch.setattr(
            cloud_cli,
            "_cloud_client",
            lambda *_args, **_kwargs: CloudApiClient(
                api_url="https://cloud.example", api_key="login-token"
            ),
        )
        return fake

    return install


def _run(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = main(["cloud", "service", "database", "--application", "Acme Agent", *arguments])
    return code, capsys.readouterr().out


def test_help_names_the_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        main(["cloud", "service", "database", "--help"])
    assert raised.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "--window" in help_text
    assert "PgBouncer" in help_text


def test_the_table_shows_every_part(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({("GET", f"{_HEALTH}?window_minutes=60"): httpx.Response(200, json=_ANSWER)})

    code, out = _run(["--window", "1h"], capsys)

    assert code == 0, out
    assert fake.requests[-1].headers["Authorization"] == "Bearer login-token"
    assert "Window: 2026-11-06 17:30Z to 2026-11-06 18:30Z" in out
    assert "Connect: 21.4 ms" in out
    assert "SELECT 1 x 10: median 0.62 ms, min 0.51 ms, max 1.9 ms" in out
    assert "TOTAL  ACTIVE  IDLE  IDLE IN TX  OTHER  WAITING ON LOCKS" in out
    assert "PgBouncer for this Agent (120 samples from 2 tasks):" in out
    assert "Queries: 51120 (14.2/s), average 1.1 ms" in out
    assert "Wait for a server connection: average 0.02 ms, longest 0.0 ms" in out
    assert "Most in a minute: 0 clients waiting, 4 server connections" in out
    assert "Server connections now (every database): 41 of 600, warning at 360" in out
    assert "Shared db.t4g.small (every Agent of the install):" in out
    assert "CPU credits: now 140.2, lowest 132.0" in out
    assert "Connections: at most 88 of 600" in out


def test_json_keeps_only_the_known_fields(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    leaky = {
        **_ANSWER,
        "host": "agents.cluster.example.internal",
        "round_trips": {
            **_ANSWER["round_trips"],
            "dsn": "postgresql://admin:secret@host/db",
            "connect_ms": "postgresql://admin:secret@host/db",
            "path": "agents.cluster.example.internal",
        },
        "instance": {
            **_ANSWER["instance"],
            "endpoint": "agents.example:5432",
            "instance_class": "agents.cluster.example.internal:5432",
        },
        "pooler": {**_ANSWER["pooler"], "avg_query_ms": "secret"},
        "server": {**_ANSWER["server"], "warn_at": "secret", "host": "agents.example"},
        "observed_at": "postgresql://admin:secret@host/db",
        "unavailable": {"pooler": "postgresql://admin:secret@host/db"},
    }
    cloud({("GET", f"{_HEALTH}"): httpx.Response(200, json=leaky)})

    code, out = _run(["--json"], capsys)

    assert code == 0, out
    envelope = json.loads(out)
    assert envelope["ok"] is True
    assert envelope["operation"] == "service.database"
    result = envelope["result"]
    assert result["schema_version"] == 1
    # Text where a number belongs is dropped, never printed.
    assert result["round_trips"] == {**_ANSWER["round_trips"], "connect_ms": None, "path": None}
    assert result["pooler"] == {**_ANSWER["pooler"], "avg_query_ms": None}
    assert result["instance"] == {**_ANSWER["instance"], "instance_class": None}
    assert result["server"] == {**_ANSWER["server"], "warn_at": None}
    assert result["observed_at"] is None
    assert result["unavailable"] == {}
    for text in ("secret", "agents.cluster", "endpoint", "dsn"):
        assert text not in out


@pytest.mark.parametrize("path", [[], {}, 3, None])
def test_a_path_that_isnt_text_is_dropped(
    cloud, capsys: pytest.CaptureFixture[str], path: object
) -> None:
    answer = {**_ANSWER, "round_trips": {**_ANSWER["round_trips"], "path": path}}
    cloud({("GET", f"{_HEALTH}"): httpx.Response(200, json=answer)})

    code, out = _run(["--json"], capsys)

    assert code == 0, out
    result = json.loads(out)["result"]
    assert result["round_trips"] == {**_ANSWER["round_trips"], "path": None}


def test_unavailable_parts_say_why(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    answer = {
        **_ANSWER,
        "pooler": None,
        "instance": None,
        "unavailable": {"pooler": "no_samples", "instance": "metrics_not_permitted"},
    }
    cloud({("GET", f"{_HEALTH}"): httpx.Response(200, json=answer)})

    code, out = _run([], capsys)

    assert code == 0, out
    assert "PgBouncer: unavailable (no PgBouncer lines for this Agent in the window" in out
    assert "Instance: unavailable (Cloud may not read these metrics yet)." in out
    assert "Connect: 21.4 ms" in out


def test_a_burstable_class_is_told_apart(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    answer = {
        **_ANSWER,
        "instance": {
            **_ANSWER["instance"],
            "instance_class": "db.m7g.large",
            "cpu_credit_balance": None,
        },
    }
    cloud({("GET", f"{_HEALTH}"): httpx.Response(200, json=answer)})

    code, out = _run([], capsys)

    assert code == 0, out
    assert "CPU credits: - (not a burstable class)" in out


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (
            httpx.Response(
                404,
                json={"detail": {"code": "agent_database_not_found", "message": "none yet"}},
            ),
            "The Agent has no database yet; deploy it first.",
        ),
        (
            httpx.Response(
                503,
                json={
                    "detail": {
                        "code": "agent_database_health_unavailable",
                        "message": "no databases",
                    }
                },
            ),
            "gives its Agents no database",
        ),
        (httpx.Response(404, json={"detail": "Not Found"}), "doesn't report an Agent's database"),
        # A 503 that isn't Cloud's own refusal (an outage) stays what it was.
        (httpx.Response(503, json={"detail": "Service Unavailable"}), "HTTP 503"),
    ],
)
def test_refusals_say_what_they_mean(
    cloud, capsys: pytest.CaptureFixture[str], response: httpx.Response, message: str
) -> None:
    cloud({("GET", f"{_HEALTH}"): response})

    code, out = _run(["--json"], capsys)

    assert code != 0
    assert message in out


@pytest.mark.parametrize(
    ("value", "minutes"), [("15m", 15), ("1m", 1), ("2h", 120), ("6h", 360), ("900h", 54000)]
)
def test_the_window_is_minutes_or_hours(value: str, minutes: int) -> None:
    assert window_minutes(value) == minutes


@pytest.mark.parametrize("value", ["0m", "0h", "-1m", "90s", "1d", "soon", "15"])
def test_a_window_that_is_not_a_positive_span_is_refused(value: str) -> None:
    with pytest.raises(argparse.ArgumentTypeError):
        window_minutes(value)


def test_a_long_window_is_sent_and_clouds_refusal_is_shown_in_its_words(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    detail = [
        {"loc": ["query", "window_minutes"], "msg": "Input is past a fake bound", "type": "x"}
    ]
    fake = cloud(
        {("GET", f"{_HEALTH}?window_minutes=54000"): httpx.Response(422, json={"detail": detail})}
    )

    code, out = _run(["--window", "900h", "--json"], capsys)

    assert code != 0 and "window_minutes=54000" in str(fake.requests[-1].url)
    assert "Input is past a fake bound" in json.loads(out)["error"]["message"]


def test_help_states_no_window_of_clouds(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        main(["cloud", "service", "database", "--help"])

    help_text = " ".join(capsys.readouterr().out.split())
    assert "Cayu Cloud decides when it is left out" in help_text
    assert "6h" not in help_text and "(15m)" not in help_text


@pytest.mark.parametrize(
    ("code", "words"),
    [
        ("no_pooler", "PgBouncer: unavailable (PgBouncer doesn't front this install's Agents)."),
        (
            "agent_uses_pgbouncer",
            "PgBouncer: this Agent goes through PgBouncer; Cloud doesn't read PgBouncer's figures "
            "here (agent_uses_pgbouncer).",
        ),
        (
            "agent_uses_direct_address",
            "PgBouncer: PgBouncer runs, but this install doesn't route Agents through it; this "
            "Agent uses the direct address (agent_uses_direct_address).",
        ),
        (
            "agent_not_republished_since_routing",
            "PgBouncer: this Agent still uses the direct address; it moves to PgBouncer at its "
            "next publication (agent_not_republished_since_routing).",
        ),
        (
            "agent_address_mixed",
            "PgBouncer: this Agent's processes use different addresses; deploy it again "
            "(agent_address_mixed).",
        ),
        (
            "agent_not_running",
            "PgBouncer: this Agent has no running service (agent_not_running).",
        ),
        (
            "agent_address_unknown",
            "PgBouncer: Cloud couldn't tell which address this Agent's service was given "
            "(agent_address_unknown).",
        ),
        # A code this CLI doesn't know yet is shown as Cloud sent it.
        ("agent_uses_a_newer_pooler", "PgBouncer: unavailable (agent_uses_a_newer_pooler)."),
    ],
)
def test_each_pooler_answer_has_its_words(
    cloud, capsys: pytest.CaptureFixture[str], code: str, words: str
) -> None:
    answer = {**_ANSWER, "pooler": None, "unavailable": {"pooler": code}}
    cloud({("GET", _HEALTH): httpx.Response(200, json=answer)})

    code_, out = _run([], capsys)

    assert code_ == 0, out
    assert words in out


@pytest.mark.parametrize(
    ("server", "unavailable", "line"),
    [
        (
            {"connections": 360, "max_connections": 600, "warn_at": 360, "above_warning": True},
            {},
            "Server connections now (every database): 360 of 600, at or above the warning line "
            "(360)",
        ),
        (
            None,
            {"server": "too_many_connections"},
            "Server connections: unavailable (the server has no connection left).",
        ),
        (
            None,
            {"server": "database_unreachable"},
            "Server connections: unavailable (Cloud couldn't reach the database).",
        ),
    ],
)
def test_the_server_line_says_where_the_count_stands(
    cloud,
    capsys: pytest.CaptureFixture[str],
    server: dict[str, Any] | None,
    unavailable: dict[str, str],
    line: str,
) -> None:
    answer = {**_ANSWER, "server": server, "unavailable": unavailable}
    cloud({("GET", _HEALTH): httpx.Response(200, json=answer)})

    code, out = _run([], capsys)

    assert code == 0, out
    assert line in out


def test_a_cloud_without_the_server_part_says_it_isnt_reported(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    answer = {key: value for key, value in _ANSWER.items() if key != "server"}
    cloud({("GET", _HEALTH): httpx.Response(200, json=answer)})

    code, out = _run([], capsys)

    assert code == 0, out
    assert "Server connections: not reported by this Cayu Cloud." in out
    assert "Connections: at most 88\n" in out + "\n"


def _status(capsys: pytest.CaptureFixture[str]) -> dict[str, Any]:
    code = main(["cloud", "service", "status", "--application", "Acme Agent"])
    out = capsys.readouterr().out
    assert code == 0, out
    return json.loads(out)


def _status_cloud(
    cloud: Callable[[dict[tuple[str, str], httpx.Response | Exception]], _Cloud],
    database: httpx.Response | Exception,
    service: dict[str, Any] = _SERVICE,
) -> _Cloud:
    return cloud(
        {
            ("GET", _STATUS): httpx.Response(200, json=service),
            ("GET", f"{_AGENT}/worker-exits"): httpx.Response(200, json={"exits": []}),
            ("GET", _SERVER_ONLY): database,
        }
    )


@pytest.mark.parametrize(("connections", "warns"), [(360, True), (512, True), (359, False)])
def test_service_status_warns_at_or_above_the_line(
    cloud, capsys: pytest.CaptureFixture[str], connections: int, warns: bool
) -> None:
    server = {
        "connections": connections,
        "max_connections": 600,
        "warn_at": 360,
        "above_warning": connections >= 360,
    }
    fake = _status_cloud(cloud, httpx.Response(200, json={**_SERVER_ANSWER, "server": server}))

    output = _status(capsys)

    asked = [request for request in fake.requests if request.url.path.endswith("/database")]
    assert [str(request.url.query, "ascii") for request in asked] == ["parts=server"]
    if warns:
        assert output["warnings"] == [
            f"The Agent database server has {connections} of 600 connections in use, at or "
            "above its warning line (360). Every Agent of this Cayu Cloud shares that server, "
            "and a new connection fails once it is full; tell the install's operator."
        ]
    else:
        assert "warnings" not in output
    assert output["result"]["status"] == "running"


def test_service_status_reads_the_server_with_a_short_timeout(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = _status_cloud(cloud, httpx.Response(200, json=_SERVER_ANSWER))

    _status(capsys)

    def timeouts(path: str) -> list[object]:
        return [
            fake.timeouts[index]
            for index, request in enumerate(fake.requests)
            if request.url.path == path
        ]

    assert SERVER_READ_TIMEOUT_SECONDS == 5
    assert timeouts(_HEALTH) == [SERVER_READ_TIMEOUT_SECONDS]
    # The status itself keeps the client's own timeout.
    assert timeouts(_STATUS) == [30.0]


def test_service_status_warns_when_the_server_is_full(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    full = {
        **_SERVER_ANSWER,
        "server": None,
        "unavailable": {**_SERVER_ANSWER["unavailable"], "server": "too_many_connections"},
    }
    _status_cloud(cloud, httpx.Response(200, json=full))

    output = _status(capsys)

    assert output["warnings"] == [
        "The Agent database server refused Cloud's connection check: it has no connection "
        "left. Every Agent of this Cayu Cloud shares that server, and a new connection fails "
        "once it is full; tell the install's operator."
    ]


# How long the slow body holds its rest: past the deadline, so a status that waited would warn.
_SLOW_BODY_SECONDS = 5.0


class _SlowBody(httpx.SyncByteStream):
    """A body whose headers and first half come at once and whose rest comes only after
    `release`, or `_SLOW_BODY_SECONDS`: past the deadline."""

    def __init__(self, body: bytes) -> None:
        self.body = body
        self.release = threading.Event()

    def __iter__(self) -> Iterator[bytes]:
        half = len(self.body) // 2
        yield self.body[:half]
        self.release.wait(_SLOW_BODY_SECONDS)
        yield self.body[half:]


def test_service_status_stops_waiting_for_a_slow_body_at_the_deadline(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    deadline = 0.3
    monkeypatch.setattr(_cloud_database_health, "SERVER_READ_TIMEOUT_SECONDS", deadline)
    full = {"connections": 600, "max_connections": 600, "warn_at": 360, "above_warning": True}
    body = _SlowBody(json.dumps({**_SERVER_ANSWER, "server": full}).encode())
    _status_cloud(
        cloud,
        httpx.Response(200, headers={"Content-Type": "application/json"}, stream=body),
    )

    started = time.monotonic()
    try:
        output = _status(capsys)
    finally:
        body.release.set()

    assert time.monotonic() - started < deadline + 2
    assert "warnings" not in output
    assert output["result"]["status"] == "running"


@pytest.mark.parametrize(
    "database",
    [
        # A Cloud from before the part ignores `parts` and answers in full without it.
        httpx.Response(200, json={key: value for key, value in _ANSWER.items() if key != "server"}),
        httpx.Response(
            200,
            json={
                **_SERVER_ANSWER,
                "server": None,
                "unavailable": {**_SERVER_ANSWER["unavailable"], "server": "database_unreachable"},
            },
        ),
        # The other parts not asked for say nothing either.
        httpx.Response(200, json={**_SERVER_ANSWER, "server": None}),
        httpx.Response(404, json={"detail": {"code": "agent_database_not_found", "message": "x"}}),
        httpx.Response(404, json={"detail": "Not Found"}),
        httpx.Response(503, json={"detail": "Service Unavailable"}, headers={"Retry-After": "1"}),
        httpx.ReadTimeout("timed out"),
    ],
)
def test_service_status_adds_nothing_it_cannot_tell(
    cloud, capsys: pytest.CaptureFixture[str], database: httpx.Response | Exception
) -> None:
    _status_cloud(cloud, database)

    output = _status(capsys)

    assert "warnings" not in output
    assert output["result"]["status"] == "running"


@pytest.mark.parametrize(
    "service",
    [
        {k: v for k, v in _SERVICE.items() if k != "database"},
        {**_SERVICE, "database": None},
    ],
)
def test_service_status_of_an_agent_without_a_database_reads_nothing_more(
    cloud, capsys: pytest.CaptureFixture[str], service: dict[str, Any]
) -> None:
    fake = _status_cloud(cloud, httpx.Response(500), service=service)

    output = _status(capsys)

    assert "warnings" not in output
    assert not [request for request in fake.requests if request.url.path.endswith("/database")]

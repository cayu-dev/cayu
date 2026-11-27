"""`CloudApiClient.request` sends a request again while the Compass or Compound it needs starts.

Cloud answers `503` with `Retry-After` and `compass_unavailable` or `compound_unavailable` while
a sleeping Compass or Compound starts, having sent nothing to it. A read, or a write under an
idempotency key, is sent again after the wait, within a bound; nothing else is.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from tests.cli.test_cloud_compass import cloud as _compass_cloud

from cayu.cli import _cloud_api, main
from cayu.cli._cloud_api import CloudApiClient, CloudApiError

cloud = _compass_cloud
_REAL_NOTICE = _cloud_api._notice

_AGENT = "/v1/compass/agents/month-end-close"
_MISSION = "/v1/compound/missions/mis_1"


def _starting(
    code: str = "compass_unavailable", retry_after: str | None = "10", **headers: str
) -> httpx.Response:
    product = "Compass" if code == "compass_unavailable" else "Compound"
    return httpx.Response(
        503,
        json={
            "detail": {
                "code": code,
                "message": f"{product} was asleep and is starting; try again in a minute.",
            }
        },
        headers={**({} if retry_after is None else {"Retry-After": retry_after}), **headers},
    )


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []
        self.notices: list[str] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds

    def notice(self, message: str) -> None:
        self.notices.append(message)


class _Cloud:
    def __init__(self, answers: list[httpx.Response]) -> None:
        self.answers = answers
        self.requests: list[httpx.Request] = []
        # How long each send takes on ``clock``, when given.
        self.took = 0.0
        self.clock: _Clock | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.clock is not None:
            self.clock.now += self.took
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(_cloud_api, "_monotonic", fake.monotonic)
    monkeypatch.setattr(_cloud_api, "_sleep", fake.sleep)
    monkeypatch.setattr(_cloud_api, "_notice", fake.notice)
    return fake


@pytest.fixture
def answering(monkeypatch: pytest.MonkeyPatch) -> Callable[[list[httpx.Response]], _Cloud]:
    def install(answers: list[httpx.Response]) -> _Cloud:
        fake = _Cloud(answers)
        real_client = httpx.Client
        monkeypatch.setattr(
            _cloud_api.httpx,
            "Client",
            lambda **kwargs: real_client(transport=httpx.MockTransport(fake), **kwargs),
        )
        return fake

    return install


def _client(**changes: Any) -> CloudApiClient:
    return CloudApiClient(api_url="https://cloud.example", api_key="login-token", **changes)


def test_a_read_is_sent_again_after_retry_after_until_the_agent_is_up(
    clock: _Clock, answering: Callable[[list[httpx.Response]], _Cloud]
) -> None:
    fake = answering([_starting(), _starting(), httpx.Response(200, json={"items": []})])

    assert _client().request("GET", _AGENT) == {"items": []}

    assert len(fake.requests) == 3
    assert clock.sleeps == [10.0, 10.0]
    assert len(clock.notices) == 1
    assert clock.notices[0].startswith("cayu cloud: Compass is starting;")


def test_a_write_under_a_key_is_sent_again_with_the_same_key_and_body(
    clock: _Clock, answering: Callable[[list[httpx.Response]], _Cloud]
) -> None:
    fake = answering(
        [_starting("compound_unavailable", "5"), httpx.Response(202, json={"command": "steer"})]
    )

    result = _client().request(
        "POST", f"{_MISSION}/steer", payload={"message": "Focus."}, idempotency_key="steer-1"
    )

    assert result == {"command": "steer"}
    assert [request.headers["Idempotency-Key"] for request in fake.requests] == [
        "steer-1",
        "steer-1",
    ]
    assert [json.loads(request.content) for request in fake.requests] == [
        {"message": "Focus."},
        {"message": "Focus."},
    ]
    assert clock.sleeps == [5.0]
    assert "Compound is starting" in clock.notices[0]


@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE"])
def test_a_write_without_a_key_is_never_sent_again(
    method: str, clock: _Clock, answering: Callable[[list[httpx.Response]], _Cloud]
) -> None:
    fake = answering([_starting("compound_unavailable"), httpx.Response(200, json={})])

    with pytest.raises(CloudApiError) as raised:
        _client().request(method, f"{_MISSION}/stop")

    assert len(fake.requests) == 1
    assert clock.sleeps == []
    assert clock.notices == []
    assert raised.value.code == "compound_unavailable"
    assert raised.value.status_code == 503


@pytest.mark.parametrize(
    "answer",
    [
        # The product isn't available: waiting won't change that.
        _starting(retry_after=None),
        # Another 503, even with Retry-After.
        httpx.Response(
            503,
            json={"detail": {"code": "staging_unavailable", "message": "Not now."}},
            headers={"Retry-After": "10"},
        ),
        httpx.Response(503, text="Service Unavailable", headers={"Retry-After": "10"}),
        # A Retry-After that isn't whole seconds within a day.
        _starting(retry_after="soon"),
        _starting(retry_after="Wed, 21 Oct 2026 07:28:00 GMT"),
        _starting(retry_after="-5"),
        _starting(retry_after="1.5"),
        _starting(retry_after="99999999"),
        # Not a 503.
        httpx.Response(
            409,
            json={"detail": {"code": "compass_unavailable", "message": "No."}},
            headers={"Retry-After": "10"},
        ),
    ],
)
def test_only_the_starting_answer_is_sent_again(
    answer: httpx.Response, clock: _Clock, answering: Callable[[list[httpx.Response]], _Cloud]
) -> None:
    fake = answering([answer, httpx.Response(200, json={})])

    with pytest.raises(CloudApiError):
        _client().request("GET", _AGENT)

    assert len(fake.requests) == 1
    assert clock.sleeps == []


def test_a_long_retry_after_waits_at_most_thirty_seconds(
    clock: _Clock, answering: Callable[[list[httpx.Response]], _Cloud]
) -> None:
    answering([_starting(retry_after="600"), httpx.Response(200, json={})])

    _client().request("GET", _AGENT)

    assert clock.sleeps == [30.0]


def test_a_zero_retry_after_still_waits_a_second(
    clock: _Clock, answering: Callable[[list[httpx.Response]], _Cloud]
) -> None:
    answering([_starting(retry_after="0"), httpx.Response(200, json={})])

    _client().request("GET", _AGENT)

    assert clock.sleeps == [1.0]


def test_an_agent_that_never_starts_fails_within_the_bound_and_says_so(
    clock: _Clock, answering: Callable[[list[httpx.Response]], _Cloud]
) -> None:
    fake = answering([_starting(retry_after="25")])

    with pytest.raises(CloudApiError) as raised:
        _client().request("GET", _AGENT)

    # 25 seconds at a time, and never a wait that would end past two minutes.
    assert clock.sleeps == [25.0, 25.0, 25.0, 25.0]
    assert sum(clock.sleeps) <= 120
    assert len(fake.requests) == 5
    assert len(clock.notices) == 1
    error = raised.value
    assert error.code == "compass_unavailable"
    assert error.status_code == 503
    assert str(error) == (
        "Compass is still starting after 100 seconds of waiting; run the same command again "
        "in a minute."
    )


def test_the_time_each_send_takes_counts_toward_the_bound(
    clock: _Clock, answering: Callable[[list[httpx.Response]], _Cloud]
) -> None:
    fake = answering([_starting()])
    fake.took = 20.0
    fake.clock = clock

    with pytest.raises(CloudApiError):
        _client().request("GET", _AGENT)

    # Each send takes 20 seconds and each wait 10: the fourth answer comes at 110 and its wait
    # ends at 120, the bound; the fifth comes at 140, so it isn't waited on.
    assert clock.sleeps == [10.0, 10.0, 10.0, 10.0]
    assert len(fake.requests) == 5


def test_a_client_without_a_wait_sends_once(
    clock: _Clock, answering: Callable[[list[httpx.Response]], _Cloud]
) -> None:
    fake = answering([_starting(), httpx.Response(200, json={})])

    with pytest.raises(CloudApiError) as raised:
        _client(agent_start_wait_seconds=0).request("GET", _AGENT)

    assert len(fake.requests) == 1
    assert clock.sleeps == []
    # Cloud's own message, as before.
    assert "was asleep and is starting" in str(raised.value)


def test_a_command_with_its_own_deadline_narrows_the_wait() -> None:
    client = _client()

    assert client.waiting_for_start_at_most(45).agent_start_wait_seconds == 45
    assert client.waiting_for_start_at_most(600).agent_start_wait_seconds == 120
    assert client.waiting_for_start_at_most(-3).agent_start_wait_seconds == 0
    with pytest.raises(ValueError):
        _client(agent_start_wait_seconds=float("inf"))


def test_the_cli_says_on_standard_error_that_compass_is_starting_and_prints_one_answer(
    cloud, capsys: pytest.CaptureFixture[str], clock: _Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The real notice, which writes to standard error.
    monkeypatch.setattr(_cloud_api, "_notice", _REAL_NOTICE)
    enrollment = {"application_id": "month-end-close", "enrollment": {"state": "enrolled"}}
    fake = cloud({("PUT", _AGENT): [_starting(), httpx.Response(200, json=enrollment)]})

    code = main(
        [
            "cloud",
            "compass",
            "enroll",
            "month-end-close",
            "--agent",
            "close",
            "--idempotency-key",
            "enroll-1",
        ]
    )

    captured = capsys.readouterr()
    output = json.loads(captured.out)
    assert code == 0, output
    assert output["ok"] is True
    assert output["idempotency_key"] == "enroll-1"
    assert "Compass is starting" in captured.err
    assert [request.headers["Idempotency-Key"] for request in fake.requests] == [
        "enroll-1",
        "enroll-1",
    ]


def test_the_cli_reports_a_mission_stop_that_found_compound_starting_without_sending_it_again(
    cloud, clock: _Clock, capsys: pytest.CaptureFixture[str]
) -> None:
    routed = cloud(
        {
            ("GET", "/v1/me"): [httpx.Response(200, json={"organization_id": "org_1"})],
            ("GET", "/v1/me/organizations"): [
                httpx.Response(200, json={"items": [{"id": "org_1", "name": "Acme"}]})
            ],
            ("POST", f"{_MISSION}/stop"): [_starting("compound_unavailable")],
        }
    )

    code = main(["cloud", "compound", "stop", "mis_1"])

    output = json.loads(capsys.readouterr().out)
    assert code == 2
    assert output["error"]["code"] == "compound_unavailable"
    assert [request.method for request in routed.requests].count("POST") == 1
    assert clock.sleeps == []

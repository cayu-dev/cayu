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


# A read Cloud may hold while it wakes Compass or Compound waits for Cloud's own answer, and one
# that gets none counts as finding the product starting.

_HELD = "/v1/compass/agents/my-agent"


class _Silent:
    """Cloud that gives no answer to the first ``silent`` sends (raising ``error`` as httpx
    does), each taking ``took`` seconds on ``clock``, and then ``answer``."""

    def __init__(
        self,
        clock: _Clock,
        *,
        silent: int,
        took: float,
        error: type[httpx.RequestError] = httpx.ReadTimeout,
        answer: httpx.Response | None = None,
    ) -> None:
        self.clock = clock
        self.silent = silent
        self.took = took
        self.error = error
        self.answer = httpx.Response(200, json={"items": []}) if answer is None else answer
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.clock.now += self.took
        if len(self.requests) <= self.silent:
            raise self.error("no answer", request=request)
        return self.answer

    def read_timeouts(self) -> list[float]:
        return [request.extensions["timeout"]["read"] for request in self.requests]


@pytest.fixture
def transport(monkeypatch: pytest.MonkeyPatch) -> Callable[[Callable[..., Any]], None]:
    real_client = httpx.Client

    def install(handler: Callable[..., Any]) -> None:
        monkeypatch.setattr(
            _cloud_api.httpx,
            "Client",
            lambda **kwargs: real_client(transport=httpx.MockTransport(handler), **kwargs),
        )

    return install


def test_a_held_read_waits_for_cloud_s_hold_and_other_requests_keep_the_timeout(
    clock: _Clock, transport: Callable[[Callable[..., Any]], None]
) -> None:
    cloud = _Silent(clock, silent=0, took=0)
    transport(cloud)
    client = _client()

    client.request("GET", _HELD)
    client.request("GET", "/v1/compound")
    client.request("GET", "/v1/compound/missions/mis_1/changes")
    client.request("GET", "/v1/me")
    client.request("GET", "/v1/compounding")
    client.request("POST", "/v1/compound/missions", payload={}, idempotency_key="start-1")

    assert cloud.read_timeouts() == [60.0, 60.0, 60.0, 30.0, 30.0, 30.0]


def test_a_chosen_timeout_bounds_every_request(
    clock: _Clock, transport: Callable[[Callable[..., Any]], None]
) -> None:
    cloud = _Silent(clock, silent=0, took=0)
    transport(cloud)

    _client(timeout_seconds=10, wake_read_timeout_seconds=None).request("GET", _HELD)
    _client(timeout_seconds=90).request("GET", _HELD)
    _client(timeout_seconds=90, wake_read_timeout_seconds=None).request("GET", "/v1/me")

    assert cloud.read_timeouts() == [10.0, 90.0, 90.0]
    with pytest.raises(ValueError):
        _client(wake_read_timeout_seconds=0)


@pytest.mark.parametrize("error", [httpx.ReadTimeout, httpx.RemoteProtocolError, httpx.ReadError])
def test_a_held_read_without_an_answer_is_sent_again_as_starting(
    error: type[httpx.RequestError],
    clock: _Clock,
    transport: Callable[[Callable[..., Any]], None],
) -> None:
    cloud = _Silent(clock, silent=1, took=60, error=error)
    transport(cloud)

    assert _client().request("GET", _HELD) == {"items": []}

    assert len(cloud.requests) == 2
    assert clock.sleeps == [1.0]
    assert len(clock.notices) == 1
    assert clock.notices[0].startswith("cayu cloud: Compass is starting;")


def test_a_held_read_that_never_gets_an_answer_is_reported_as_still_starting(
    clock: _Clock, transport: Callable[[Callable[..., Any]], None]
) -> None:
    cloud = _Silent(clock, silent=99, took=60)
    transport(cloud)

    with pytest.raises(CloudApiError) as raised:
        _client().request("GET", f"{_MISSION}/summary")

    # Sent at 0 and 61; the second gives up at 121, past the 2-minute bound.
    assert len(cloud.requests) == 2
    assert clock.sleeps == [1.0]
    error = raised.value
    assert error.category == "agent_starting"
    assert error.code == "compound_unavailable"
    assert error.transport_error == "read_timeout"
    assert error.request == f"GET {_MISSION}/summary"
    assert str(error) == (
        f"Compound is still starting: Cayu Cloud didn't answer GET {_MISSION}/summary "
        "(read timeout) after 121 seconds of waiting; run the same command again in a minute."
    )


def test_a_chosen_timeout_below_cloud_s_hold_keeps_sending_within_the_bound_and_says_so(
    clock: _Clock, transport: Callable[[Callable[..., Any]], None]
) -> None:
    cloud = _Silent(clock, silent=99, took=10)
    transport(cloud)

    with pytest.raises(CloudApiError) as raised:
        _client(timeout_seconds=10, wake_read_timeout_seconds=None).request("GET", _HELD)

    # Each send gives up after 10 seconds and waits 1; the eleventh gives up at 120.
    assert len(cloud.requests) == 11
    assert clock.now == 120
    assert raised.value.code == "compass_unavailable"
    assert str(raised.value).endswith(
        "run the same command again in a minute, or raise --timeout-seconds to 60, how long "
        "Cayu Cloud may hold a read while Compass starts."
    )


def test_a_client_without_a_wait_reports_a_held_read_without_an_answer_at_once(
    clock: _Clock, transport: Callable[[Callable[..., Any]], None]
) -> None:
    cloud = _Silent(clock, silent=99, took=60)
    transport(cloud)

    with pytest.raises(CloudApiError) as raised:
        _client(agent_start_wait_seconds=0).request("GET", _HELD)

    assert len(cloud.requests) == 1
    assert clock.sleeps == []
    assert raised.value.category == "agent_starting"


def test_a_starting_answer_after_a_read_without_one_shares_the_bound(
    clock: _Clock, transport: Callable[[Callable[..., Any]], None]
) -> None:
    cloud = _Silent(clock, silent=1, took=60, answer=_starting(retry_after="10"))
    transport(cloud)

    with pytest.raises(CloudApiError) as raised:
        _client().request("GET", _HELD)

    # No answer by 60, sent again at 61; "starting" at 121 is past the bound, so it is final.
    assert len(cloud.requests) == 2
    assert clock.sleeps == [1.0]
    assert raised.value.code == "compass_unavailable"
    assert raised.value.status_code == 503
    assert str(raised.value).startswith("Compass is still starting after 121 seconds")


@pytest.mark.parametrize(
    ("method", "path", "idempotency_key"),
    [
        # A write: what it did is unknown, so it is never sent again, even under a key.
        ("POST", "/v1/compound/missions", "start-1"),
        ("POST", f"{_MISSION}/stop", None),
        # A read of a route that wakes nothing.
        ("GET", "/v1/me", None),
    ],
)
def test_a_request_cloud_doesn_t_hold_for_a_wake_reports_no_answer_as_unavailable(
    method: str,
    path: str,
    idempotency_key: str | None,
    clock: _Clock,
    transport: Callable[[Callable[..., Any]], None],
) -> None:
    cloud = _Silent(clock, silent=99, took=30)
    transport(cloud)

    with pytest.raises(CloudApiError) as raised:
        _client().request(method, path, payload={}, idempotency_key=idempotency_key)

    assert len(cloud.requests) == 1
    assert clock.sleeps == []
    assert raised.value.category == "api_unavailable"
    assert raised.value.transport_error == "read_timeout"


@pytest.mark.parametrize("error", [httpx.ConnectTimeout, httpx.ConnectError])
def test_a_held_read_that_can_t_reach_cloud_is_unavailable(
    error: type[httpx.RequestError],
    clock: _Clock,
    transport: Callable[[Callable[..., Any]], None],
) -> None:
    cloud = _Silent(clock, silent=99, took=5, error=error)
    transport(cloud)

    with pytest.raises(CloudApiError) as raised:
        _client().request("GET", _HELD)

    assert len(cloud.requests) == 1
    assert raised.value.category == "api_unavailable"


class _StalledBody(httpx.SyncByteStream):
    def __iter__(self):  # type: ignore[no-untyped-def]
        yield b'{"items": '
        raise httpx.ReadTimeout("stalled")


def test_a_held_read_whose_answer_stalls_midway_is_unavailable_and_not_sent_again(
    clock: _Clock, transport: Callable[[Callable[..., Any]], None]
) -> None:
    cloud = _Silent(clock, silent=0, took=0, answer=httpx.Response(200, stream=_StalledBody()))
    transport(cloud)

    with pytest.raises(CloudApiError) as raised:
        _client().request("GET", _HELD)

    # Cloud had begun its answer, so it wasn't holding the read for a wake.
    assert len(cloud.requests) == 1
    assert clock.sleeps == []
    assert raised.value.category == "api_unavailable"
    assert raised.value.transport_error == "read_timeout"
    assert raised.value.request == f"GET {_HELD}"


@pytest.mark.parametrize(
    ("options", "reads", "hint"),
    [
        # Cloud's hold, sent at 0 and 61.
        ([], [60.0, 60.0], False),
        # The chosen timeout bounds the read, sent at 0, 46 and 92.
        (["--timeout-seconds", "45"], [45.0, 45.0, 45.0], True),
    ],
)
def test_the_cli_reports_a_compound_read_without_an_answer_as_still_starting(
    options: list[str],
    reads: list[float],
    hint: bool,
    clock: _Clock,
    transport: Callable[[Callable[..., Any]], None],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "cloud-config.json"))
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    monkeypatch.setenv("CAYU_CLOUD_API_URL", "https://cloud.example")
    monkeypatch.setenv("CAYU_CLOUD_API_KEY", "test-key")
    sent: list[float] = []

    def cloud(request: httpx.Request) -> httpx.Response:
        sent.append(request.extensions["timeout"]["read"])
        clock.now += request.extensions["timeout"]["read"]
        raise httpx.ReadTimeout("no answer", request=request)

    transport(cloud)

    code = main(["cloud", *options, "compound", "status", "mis_1"])

    error = json.loads(capsys.readouterr().out)["error"]
    assert code == 2
    assert error["category"] == "agent_starting"
    assert error["code"] == "compound_unavailable"
    assert error["transport_error"] == "read_timeout"
    assert error["request"] == f"GET {_MISSION}"
    assert ("raise --timeout-seconds to 60" in error["message"]) is hint
    assert sent == reads


# A command that waits on Compass or Compound rides out a read that found the product still
# starting, as it rides out Cloud being unavailable, until its own wait ends.


class _Waking:
    """Cloud whose reads of ``path`` get no answer for ``silent`` sends, each giving up after
    the read's own timeout on ``clock``, and then ``answer``; other requests get ``other``."""

    def __init__(
        self,
        clock: _Clock,
        path: str,
        *,
        silent: int,
        answer: dict[str, Any],
        other: dict[str, Any] | None = None,
    ) -> None:
        self.clock = clock
        self.path = path
        self.silent = silent
        self.answer = answer
        self.other = {} if other is None else other
        self.reads = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if (request.method, request.url.path) != ("GET", self.path):
            return httpx.Response(202, json=self.other)
        self.reads += 1
        if self.reads <= self.silent:
            self.clock.now += request.extensions["timeout"]["read"]
            raise httpx.ReadTimeout("no answer", request=request)
        return httpx.Response(200, json=self.answer)


def test_compound_watch_keeps_waiting_through_reads_that_found_compound_starting(
    cloud,
    clock: _Clock,
    transport: Callable[[Callable[..., Any]], None],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from cayu.cli import _cloud_compound

    monkeypatch.setattr(_cloud_compound, "_monotonic", clock.monotonic)
    monkeypatch.setattr(_cloud_compound, "_sleep", clock.sleep)
    cloud({})
    detail = {
        "mission_id": "mis_1",
        "compound": {"mission": {"status": "running"}},
        "hosted": {"status": "running", "root_failure": None},
        "waiting_on_person": {"open_requests": 0, "unreviewed_changes": 1},
    }
    # Each read gives up after 60 seconds: the first two polls' starting waits end at 121
    # and 243 seconds, both well inside the watch's own 600.
    waking = _Waking(clock, _MISSION, silent=4, answer=detail)
    transport(waking)

    code = main(
        ["cloud", "compound", "watch", "mis_1", "--poll-seconds", "1", "--wait-seconds", "600"]
    )

    output = json.loads(capsys.readouterr().out)
    assert code == 0, output
    assert output["result"]["polls"] == 1
    assert waking.reads == 5
    assert clock.now < 600


def test_compound_watch_ends_at_its_own_wait_when_compound_never_answers(
    cloud,
    clock: _Clock,
    transport: Callable[[Callable[..., Any]], None],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from cayu.cli import _cloud_compound

    monkeypatch.setattr(_cloud_compound, "_monotonic", clock.monotonic)
    monkeypatch.setattr(_cloud_compound, "_sleep", clock.sleep)
    cloud({})
    waking = _Waking(clock, _MISSION, silent=99, answer={})
    transport(waking)

    code = main(
        ["cloud", "compound", "watch", "mis_1", "--poll-seconds", "1", "--wait-seconds", "300"]
    )

    error = json.loads(capsys.readouterr().out)["error"]
    assert code == 2
    # It polled again after each starting answer until its own wait ran out.
    assert error["category"] == "wait_timeout"
    assert clock.now >= 300
    assert waking.reads > 2


def test_a_compass_wait_keeps_waiting_through_reads_that_found_compass_starting(
    cloud,
    clock: _Clock,
    transport: Callable[[Callable[..., Any]], None],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr("cayu.cli._cloud_compass.time.monotonic", clock.monotonic)
    monkeypatch.setattr("cayu.cli._cloud_compass.time.sleep", clock.sleep)
    cloud({})
    waking = _Waking(
        clock,
        f"{_HELD}/jobs/job_1",
        silent=2,
        answer={"job_id": "job_1", "status": "succeeded"},
        other={"job_id": "job_1", "status": "queued"},
    )
    transport(waking)

    code = main(
        [
            "cloud",
            "compass",
            "pass",
            "my-agent",
            "--wait",
            "--poll-seconds",
            "1",
            "--wait-seconds",
            "600",
        ]
    )

    output = json.loads(capsys.readouterr().out)
    assert code == 0, output
    assert output["result"] == {"job_id": "job_1", "status": "succeeded"}
    assert waking.reads == 3

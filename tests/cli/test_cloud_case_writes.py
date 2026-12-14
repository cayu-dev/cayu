"""`cayu cloud cases write` and `cayu cloud cases writes list|show` over Cloud's case writes."""

from __future__ import annotations

import io
import json
import time
from collections.abc import Callable, Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

import httpx
import pytest

from cayu.cli import _cloud_api, _cloud_case_writes, main
from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_api import CloudApiClient
from cayu.cli._cloud_auth import CloudAuthCredentials, CloudAuthStore
from cayu.cli._cloud_case_state import CaseReviewState, SignedIn

_WRITES = "/v1/applications/example-agent/case-review/writes"
_ESTIMATE = f"{_WRITES}/estimate"
#: What a command signs in with, before the fixture swaps it for an API key.
_SIGN_IN = cloud_cli._cloud_sign_in
_AGENTS = [{"id": "example-agent", "name": "Example agent", "lifecycle": "active"}]
_START = "2026-11-28T09:00:00Z"
_END = "2026-12-12T09:00:00Z"


def _cost(**changes: object) -> dict[str, Any]:
    return {
        "currency": "USD",
        "at_most_usd": "6",
        "fork_budget_usd": "0.5",
        "total_budget_usd": "10",
        "spent_usd": "4",
        "total_left_usd": "6",
        "max_forks": 20,
        "forks_used": 4,
        "forks_left": 16,
        "allowance_expires_at": "2099-12-19T09:00:00Z",
        "summary": "Writing cases can spend up to about 6 USD: each case writer is one fork.",
        **changes,
    }


def _estimate(start: str = _START, end: str = _END, **cost: object) -> dict[str, Any]:
    return {
        "application_id": "example-agent",
        "agent": "support",
        "window": {"start": start, "end": end, "lookback_days": 14},
        "cost": _cost(**cost),
    }


def _job(job_id: str = "job-1", status: str = "queued", **changes: object) -> dict[str, Any]:
    return {
        "job_id": job_id,
        "status": status,
        "started_by": "user:person",
        "created_at": "2026-12-12T09:00:01Z",
        "started_at": None,
        "finished_at": None,
        "window": {"start": _START, "end": _END},
        "case_proposals": None,
        "error": None,
        **changes,
    }


_SUCCEEDED = _job(
    status="succeeded",
    finished_at="2026-12-12T09:10:00Z",
    case_proposals={
        "state": "proposed",
        "code": None,
        "message": None,
        "writers": 5,
        "writers_failed": 1,
        "unwritten": 0,
        "cases": {"proposed": 4, "refused": 0, "waiting": 0},
        "suite_id": "support",
    },
)
_FAILED = _job(
    status="failed",
    finished_at="2026-12-12T09:02:00Z",
    error={
        "code": "agent_not_serving",
        "message": "Agent example-agent stayed asleep, so no case writer ran.",
    },
)


def _refusal(status: int, code: str, message: str, **extra: object) -> httpx.Response:
    return httpx.Response(status, json={"detail": {"code": code, "message": message, **extra}})


_Answer = httpx.Response | Callable[[httpx.Request], httpx.Response]


class _Cloud:
    def __init__(self, routes: dict[tuple[str, str], _Answer]) -> None:
        self.routes = {
            ("GET", "/v1/applications"): httpx.Response(200, json={"items": _AGENTS}),
            **routes,
        }
        self.requests: list[httpx.Request] = []
        self.sleeps: list[float] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.routes.get((request.method, request.url.path))
        if answer is None:
            return httpx.Response(404, json={"detail": "Not Found"})
        return answer if isinstance(answer, httpx.Response) else answer(request)

    def posts(self) -> list[dict[str, Any]]:
        return [
            json.loads(request.content) for request in self.requests if request.method == "POST"
        ]

    def reads(self, path: str) -> int:
        return sum(1 for request in self.requests if request.url.path == path)


class _Compass:
    """Cloud's start as `CaseWrites.start` behaves: a request is named by its window and the
    job it says it holds. One Cloud has seen is answered with the job it started (``cost``
    null), whatever figure it carries, before anything is priced. One it hasn't seen is priced:
    without a confirmed figure, or with one below the estimate, it is refused with 409
    `case_writes_cost_changed` and the fresh estimate, and nothing starts; otherwise a job
    starts. ``lose`` loses the answer after the job started; ``lose_before`` before the request
    reached Compass. A request naming a held job still running is answered with that job."""

    def __init__(self, lose: int = 0, lose_before: int = 0, figure: str = "6") -> None:
        self.jobs: dict[tuple[object, ...], str] = {}
        self.running: set[str] = set()
        self.lose = lose
        self.lose_before = lose_before
        self.figure = figure

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        held = body.get("after_job_id")
        estimate = _estimate(body["start"], body["end"], at_most_usd=self.figure)
        window = {"start": body["start"], "end": body["end"]}
        if held in self.running:
            return httpx.Response(
                202,
                json={**estimate, "cost": None, "job": _job(held, status="running", window=window)},
            )
        if self.lose_before:
            self.lose_before -= 1
            raise httpx.ReadTimeout("timed out")
        key = (body["start"], body["end"], held)
        known = key in self.jobs
        if not known:
            confirmed = body.get("confirmed_at_most_usd")
            if confirmed is None or Decimal(confirmed) < Decimal(self.figure):
                return _refusal(
                    409,
                    "case_writes_cost_changed",
                    "Writing cases could spend up to about 6 USD; nothing started.",
                    estimate=estimate,
                )
            self.jobs[key] = f"job-{len(self.jobs) + 1}"
        if self.lose:
            self.lose -= 1
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(
            202,
            json={
                **estimate,
                "cost": None if known else estimate["cost"],
                "job": _job(self.jobs[key], window=window),
            },
        )


@pytest.fixture
def cloud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Iterator[Callable[[dict[tuple[str, str], _Answer]], _Cloud]]:
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "cloud-config.json"))
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_ORGANIZATION", raising=False)
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    sleeps: list[float] = []
    monkeypatch.setattr(_cloud_case_writes, "_sleep", sleeps.append)

    def install(routes: dict[tuple[str, str], _Answer]) -> _Cloud:
        fake = _Cloud(routes)
        fake.sleeps = sleeps
        real_client = httpx.Client
        monkeypatch.setattr(
            _cloud_api.httpx,
            "Client",
            lambda **kwargs: real_client(transport=httpx.MockTransport(fake), **kwargs),
        )
        monkeypatch.setattr(
            cloud_cli,
            "_cloud_client",
            lambda *_args, **_kwargs: CloudApiClient(
                api_url="https://cloud.example", api_key="login-token"
            ),
        )
        monkeypatch.setattr(
            cloud_cli,
            "_cloud_sign_in",
            lambda *_args, **_kwargs: cloud_cli._SignIn(
                api_url="https://cloud.example", api_key="login-token"
            ),
        )
        return fake

    yield install
    time.tzset()


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def _terminal(monkeypatch: pytest.MonkeyPatch, answers: str) -> None:
    monkeypatch.setattr("sys.stdin", _Terminal(answers))


def _json(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", "cases", *arguments, "--json"])
    return code, json.loads(capsys.readouterr().out)


def _text(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(["cloud", "cases", *arguments])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


_WRITE = ["write", "--application", "example-agent"]


def test_a_dry_run_prints_the_window_and_the_bound_and_starts_nothing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("GET", _ESTIMATE): httpx.Response(200, json=_estimate())})

    code, out, err = _text([*_WRITE, "--dry-run"], capsys)

    assert code == 0, err
    assert fake.posts() == []
    lines = out.splitlines()
    assert lines[0] == "Write cases for Agent example-agent, agent support"
    assert lines[1] == (
        "  Window:            2026-11-28 09:00:00Z to 2026-12-12 09:00:00Z "
        "(the 14 days Compass's passes read)"
    )
    assert lines[2] == "  Up to about:       6 USD, what the model-run allowance has left"
    assert (
        "  Per fork:          at most 0.5 USD; Compass's enrollment has 16 of its 20 forks left"
        in lines
    )
    assert "Writing cases can spend up to about 6 USD" in out
    assert lines[-1] == (
        "Nothing was started (--dry-run). To start it: `cayu cloud cases write --application "
        f"example-agent --since {_START} --until {_END} --at-most-usd 6 --yes`"
    )


def test_the_bound_names_the_forks_when_they_bound_it(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("GET", _ESTIMATE): httpx.Response(200, json=_estimate(at_most_usd="2", forks_left=4))})

    code, out, _ = _text([*_WRITE, "--dry-run"], capsys)

    assert code == 0
    assert "  Up to about:       2 USD, 4 forks left at the per-fork cap of 0.5 USD" in out


def test_the_window_is_sent_to_the_estimate_and_durations_become_times(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("GET", _ESTIMATE): httpx.Response(200, json=_estimate())})

    code, output = _json(
        [
            *_WRITE,
            "--since",
            "3d",
            "--until",
            "2026-12-12T01:00:00-08:00",
            "--agent",
            "support",
            "--dry-run",
        ],
        capsys,
    )

    assert code == 0
    assert output["operation"] == "cases.write"
    assert output["started"] is False
    assert output["result"] == _estimate()
    (read,) = [request for request in fake.requests if request.url.path == _ESTIMATE]
    assert read.url.params["end"] == "2026-12-12T09:00:00Z"
    assert read.url.params["start"].endswith("Z")
    assert read.url.params["agent"] == "support"


def test_yes_needs_a_ceiling(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({})

    code, output = _json([*_WRITE, "--yes"], capsys)

    assert code == 2
    assert output["error"]["category"] == "ceiling_required"
    # Only the Agent's name was resolved: no estimate, nothing started.
    assert {request.url.path for request in fake.requests} == {"/v1/applications"}


def test_yes_with_a_ceiling_starts_and_sends_the_ceiling_and_the_estimates_window(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _Compass(),
        }
    )

    code, output = _json([*_WRITE, "--at-most-usd", "7.5", "--yes", "--agent", "support"], capsys)

    assert code == 0
    assert fake.posts() == [{"start": _START, "end": _END, "confirmed_at_most_usd": "7.5"}]
    (post,) = [request for request in fake.requests if request.method == "POST"]
    assert post.url.params["agent"] == "support"
    assert output["started"] is True
    assert output["replayed"] is False
    assert output["held"] is False
    assert "earlier_requests" not in output
    assert output["result"]["job"]["job_id"] == "job-1"
    assert output["follow_command"] == (
        "cayu cloud cases writes show --application example-agent job-1 --wait"
    )
    assert output["again_command"] == (
        "cayu cloud cases write --application example-agent --agent support "
        f"--since {_START} --until {_END} --after-job job-1"
    )


def test_an_estimate_above_the_ceiling_starts_nothing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("GET", _ESTIMATE): httpx.Response(200, json=_estimate())})

    code, output = _json([*_WRITE, "--at-most-usd", "5", "--yes"], capsys)

    assert code == 2
    assert output["error"]["category"] == "case_writes_over_ceiling"
    assert "up to about 6 USD, more than --at-most-usd 5" in output["error"]["message"]
    assert fake.posts() == []


def test_a_person_at_a_terminal_is_shown_the_estimate_and_asked(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _Compass(),
        }
    )
    _terminal(monkeypatch, "y\n")

    code, out, err = _text(_WRITE, capsys)

    assert code == 0, err
    assert "Up to about:       6 USD" in err
    assert "Write cases for Agent example-agent, spending up to about 6 USD? [y/N]" in err
    # The figure the person saw and said yes to.
    assert fake.posts() == [{"start": _START, "end": _END, "confirmed_at_most_usd": "6"}]
    assert out.splitlines()[0] == (
        "Asked Compass to write cases for Agent example-agent, spending up to about 6 USD."
    )
    assert (
        "Follow it with `cayu cloud cases writes show --application example-agent job-1 --wait`."
        in out
    )
    # A change says where it acts.
    assert "acting in Organization" in err


def test_a_no_at_the_terminal_starts_nothing(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud({("GET", _ESTIMATE): httpx.Response(200, json=_estimate())})
    _terminal(monkeypatch, "n\n")

    code, output = _json(_WRITE, capsys)

    assert code == 2
    assert output["error"]["category"] == "not_confirmed"
    assert fake.posts() == []


def test_without_a_terminal_or_yes_nothing_starts(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud({("GET", _ESTIMATE): httpx.Response(200, json=_estimate())})
    monkeypatch.setattr("sys.stdin", io.StringIO(""))

    code, output = _json(_WRITE, capsys)

    assert code == 2
    assert output["error"]["category"] == "confirmation_required"
    assert fake.posts() == []


@pytest.mark.parametrize("since", [[], ["--since", "3d"]])
def test_a_lost_answer_asked_about_again_finds_the_job_and_never_starts_a_second(
    cloud, capsys: pytest.CaptureFixture[str], since: list[str]
) -> None:
    compass = _Compass(lose=1)
    windows = iter([_estimate(), _estimate(end="2026-12-12T09:05:00Z")])
    fake = cloud(
        {
            ("GET", _ESTIMATE): lambda _request: httpx.Response(200, json=next(windows)),
            ("POST", _WRITES): compass,
        }
    )
    command = [*_WRITE, *since, "--at-most-usd", "10", "--yes"]

    code, output = _json(command, capsys)

    assert code == 2
    assert output["error"]["category"] == "case_writes_outcome_unknown"
    message = output["error"]["message"]
    assert "asks Cayu Cloud whether it started that job" in message
    assert "`cayu cloud cases write --application example-agent --forget`" in message

    # The same command, minutes later: "now" has moved, but the kept request is asked about.
    code, output = _json(command, capsys)

    assert code == 0
    assert output["replayed"] is True
    assert output["started"] is False
    assert output["earlier_requests"][0]["started"] is True
    assert output["result"]["job"]["job_id"] == "job-1"
    assert len(compass.jobs) == 1
    assert fake.reads(_ESTIMATE) == 1
    # Asked about without a confirmed figure, so it could only find the job.
    assert fake.posts() == [
        {"start": _START, "end": _END, "confirmed_at_most_usd": "10"},
        {"start": _START, "end": _END},
    ]

    # Answered: a third run is a new request again.
    code, output = _json(command, capsys)
    assert code == 0
    assert fake.reads(_ESTIMATE) == 2


def test_a_request_that_never_arrived_starts_nothing_unconfirmed(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    compass = _Compass(lose_before=1)
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): compass,
        }
    )
    assert _json([*_WRITE, "--since", "3d", "--at-most-usd", "10", "--yes"], capsys)[0] == 2
    monkeypatch.setattr("sys.stdin", io.StringIO(""))

    # A script with no --yes, no ceiling and no terminal.
    code, output = _json([*_WRITE, "--since", "3d"], capsys)

    assert code == 2
    assert output["error"]["category"] == "confirmation_required"
    assert compass.jobs == {}
    # Asked about once, without a figure; Cloud refused it, so it was dropped and the command
    # went on as a new request, which needs a yes.
    assert fake.posts()[1] == {"start": _START, "end": _END}
    assert fake.reads(_ESTIMATE) == 2

    code, output = _json([*_WRITE, "--since", "3d"], capsys)
    assert code == 2
    assert len(fake.posts()) == 2


def test_a_kept_request_is_shown_before_it_is_asked_about(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _Compass(lose=1),
        }
    )
    command = [*_WRITE, "--at-most-usd", "10", "--yes"]

    code, out, err = _text(command, capsys)
    assert code == 2
    assert out == ""
    assert "Cayu Cloud may have started the job" in err

    code, out, err = _text(command, capsys)
    assert code == 0, err
    assert (
        "the answer to an earlier request was lost (kept 20" in err
        and "the window 2026-11-28 09:00:00Z to 2026-12-12 09:00:00Z, confirmed up to about 10 "
        "USD. Asking Cayu Cloud whether it started that job; this starts nothing."
        in err
    )
    assert out.splitlines()[0] == (
        "This request was already started: showing that job (job-1, queued). To write this "
        "window again, run the same command with --after-job job-1."
    )


def test_another_request_goes_on_once_the_kept_one_is_settled(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    compass = _Compass(lose=1)
    windows = iter([_estimate(), _estimate(start="2026-12-01T00:00:00Z")])
    fake = cloud(
        {
            ("GET", _ESTIMATE): lambda _request: httpx.Response(200, json=next(windows)),
            ("POST", _WRITES): compass,
        }
    )
    assert _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)[0] == 2

    code, output = _json(
        [*_WRITE, "--since", "2026-12-01T00:00:00Z", "--at-most-usd", "10", "--yes"], capsys
    )

    assert code == 0
    assert output["earlier_requests"] == [
        {
            "request": output["earlier_requests"][0]["request"],
            "started": True,
            "job_id": "job-1",
        }
    ]
    assert output["started"] is True
    assert output["result"]["job"]["job_id"] == "job-2"
    assert len(compass.jobs) == 2
    assert [post.get("confirmed_at_most_usd") for post in fake.posts()] == ["10", None, "10"]


def test_an_expired_kept_request_is_dropped_without_asking(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            # The allowance the figure was confirmed under has expired since.
            ("GET", _ESTIMATE): httpx.Response(
                200, json=_estimate(allowance_expires_at="2020-01-01T00:00:00Z")
            ),
            ("POST", _WRITES): _Compass(lose=1),
        }
    )
    command = [*_WRITE, "--at-most-usd", "10", "--yes"]
    assert _json(command, capsys)[0] == 2

    code = main(["cloud", "cases", *command, "--json"])
    captured = capsys.readouterr()

    assert code == 0
    assert "dropped an earlier request whose answer was lost" in captured.err
    assert "earlier_requests" not in json.loads(captured.out)
    # No ask: the second run went straight to a new estimate and start.
    assert [post.get("confirmed_at_most_usd") for post in fake.posts()] == ["10", "10"]


def test_forget_drops_the_kept_request_without_sending_it(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _Compass(lose=1),
        }
    )
    assert _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)[0] == 2

    code, out, err = _text([*_WRITE, "--forget"], capsys)

    assert code == 0, err
    assert out.strip() == (
        "Dropped the kept request for the window 2026-11-28 09:00:00Z to 2026-12-12 09:00:00Z "
        "without asking Cayu Cloud about it."
    )
    assert len(fake.posts()) == 1
    code, output = _json([*_WRITE, "--forget"], capsys)
    assert code == 0
    assert output["result"] == {"dropped": []}


def _lost_then(*answers: httpx.Response) -> Callable[[httpx.Request], httpx.Response]:
    """A start whose answer is lost, then each of ``answers`` in turn."""

    queue = iter(answers)
    lost = [True]

    def answer(_request: httpx.Request) -> httpx.Response:
        if lost[0]:
            lost[0] = False
            raise httpx.ReadTimeout("timed out")
        return next(queue)

    return answer


# Refusals Cloud's start gives before it looks for the request's job: they prove nothing.
_BEFORE_THE_JOB = [
    (503, "case_review_unavailable"),
    (409, "case_review_off"),
    (403, "developer_required"),
    (409, "compass_not_watching"),
    (503, "case_writes_unconfigured"),
]
# Refusals it gives only for a request it never saw, or for a window it took the first time.
_AFTER_THE_JOB = [
    (409, "forks_used_up"),
    (409, "model_runs_used_up"),
    (409, "case_writes_cost_changed"),
    (422, "invalid_case_window"),
]


def test_the_table_of_refusals_that_prove_nothing_started() -> None:
    assert {code for _, code in _AFTER_THE_JOB} <= _cloud_case_writes.STARTED_NOTHING
    assert not {code for _, code in _BEFORE_THE_JOB} & _cloud_case_writes.STARTED_NOTHING


@pytest.mark.parametrize(("status", "code"), _BEFORE_THE_JOB)
def test_a_refusal_before_cloud_looks_for_the_job_keeps_the_request(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _lost_then(
                _refusal(status, code, "Refused."), _refusal(status, code, "Refused.")
            ),
        }
    )
    command = [*_WRITE, "--at-most-usd", "10", "--yes"]
    assert _json(command, capsys)[0] == 2

    exit_code, output = _json(command, capsys)

    assert exit_code == 2
    assert output["error"]["code"] == code
    message = output["error"]["message"]
    assert "stays kept" in message
    assert "`cayu cloud cases write --application example-agent --forget`" in message
    # Nothing new was estimated or started, and the next run asks about it again.
    assert fake.reads(_ESTIMATE) == 1
    _json(command, capsys)
    assert [post.get("confirmed_at_most_usd") for post in fake.posts()] == ["10", None, None]


@pytest.mark.parametrize(("status", "code"), _AFTER_THE_JOB)
def test_a_refusal_after_cloud_looked_for_the_job_drops_the_request(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _lost_then(
                _refusal(status, code, "Refused."),
                httpx.Response(202, json={**_estimate(), "job": _job("job-2")}),
            ),
        }
    )
    command = [*_WRITE, "--at-most-usd", "10", "--yes"]
    assert _json(command, capsys)[0] == 2

    exit_code, output = _json(command, capsys)

    assert exit_code == 0
    assert output["earlier_requests"][0]["started"] is False
    assert output["result"]["job"]["job_id"] == "job-2"
    assert fake.reads(_ESTIMATE) == 2


def test_forget_reads_who_is_signed_in_without_renewing_the_login(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud({})
    for name in ("CAYU_CLOUD_API_KEY", "CAYU_CLOUD_API_KEY_FILE", "CAYU_CLOUD_API_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("CAYU_CLOUD_AUTH", raising=False)
    monkeypatch.setattr(cloud_cli, "_cloud_sign_in", _SIGN_IN)
    # A saved login about to expire, which any client would renew first.
    CloudAuthStore().save(
        CloudAuthCredentials(
            api_url=cloud_cli._PRODUCTION_API_URL,
            workos_api_hostname="auth.example.test",
            workos_client_id="client-a",
            access_token="login-token",
            refresh_token="refresh-token",
            expires_at=time.time() + 1,
            organization_id="org-a",
            user_id="person-a",
        )
    )

    def offline(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("renewed the login or asked Cloud")

    for name in (
        "fresh_cloud_credentials",
        "cloud_credentials_in_organization",
        "_require_membership",
        "_cloud_client",
    ):
        monkeypatch.setattr(cloud_cli, name, offline)

    def state(person: str) -> CaseReviewState:
        signed_in = SignedIn(cloud_cli._PRODUCTION_API_URL, "org-b", person)
        return CaseReviewState.for_agent(
            cloud_cli._agent_homes_directory(), signed_in, "example-agent", "example-agent"
        )

    request = {"agent": None, "start": _START, "end": _END, "after_job_id": None}
    state("person-a").keep_write(request)
    state("person-b").keep_write(request)

    code = main(
        [
            "cloud",
            "--organization",
            "org-b",
            "cases",
            "write",
            "--application",
            "example-agent",
            "--forget",
            "--json",
        ]
    )

    assert code == 0
    assert json.loads(capsys.readouterr().out)["result"]["dropped"] == [request]
    # Only the signed-in person's: another person's request in that Organization stays kept.
    assert state("person-a").pending_writes()[0] == []
    assert state("person-b").pending_writes()[0] == [request]


def test_forget_works_while_cloud_cant_answer(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _Compass(lose=1),
        }
    )
    # Kept by a write that named the Agent by its name.
    assert (
        main(
            [
                "cloud",
                "cases",
                "write",
                "--application",
                "Example agent",
                "--at-most-usd",
                "10",
                "--yes",
                "--json",
            ]
        )
        == 2
    )
    capsys.readouterr()

    def down(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    fake.routes = {key: down for key in fake.routes}
    before = len(fake.requests)

    code, output = _json(["write", "--application", "Example agent", "--forget"], capsys)

    assert code == 0
    assert len(output["result"]["dropped"]) == 1
    assert len(fake.requests) == before
    # By the Agent's id too; nothing is left to drop.
    code, output = _json(["write", "--application", "example-agent", "--forget"], capsys)
    assert code == 0
    assert output["result"]["dropped"] == []
    assert len(fake.requests) == before


def test_a_held_job_still_running_is_not_suggested_again(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    compass = _Compass()
    compass.running.add("job-1")
    cloud({("GET", _ESTIMATE): httpx.Response(200, json=_estimate()), ("POST", _WRITES): compass})

    code, out, _ = _text([*_WRITE, "--after-job", "job-1", "--at-most-usd", "10", "--yes"], capsys)

    assert code == 0
    assert out.splitlines()[0] == (
        "Job job-1, which you named with --after-job, is still under way, so nothing new was "
        "started. Follow it with `cayu cloud cases writes show --application example-agent "
        "job-1 --wait`, and ask for the window again once it has finished."
    )
    assert "--after-job job-1." not in out

    code, output = _json([*_WRITE, "--after-job", "job-1", "--at-most-usd", "10", "--yes"], capsys)
    assert (output["started"], output["replayed"], output["held"]) == (False, False, True)
    assert output["again_command"] is None


def test_clouds_own_started_and_replayed_are_taken_at_their_word(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    # A Cloud that says how it answered: a replay that still carries a cost.
    cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): httpx.Response(
                202, json={**_estimate(), "started": False, "replayed": True, "job": _job()}
            ),
        }
    )

    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)

    assert code == 0
    assert (output["started"], output["replayed"]) == (False, True)


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (504, "compass_outcome_unknown"),
        (503, "compass_unavailable"),
    ],
)
def test_a_server_error_that_may_have_started_keeps_the_request(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str
) -> None:
    answers = iter(
        [
            _refusal(status, code, "Compass didn't confirm the request."),
            httpx.Response(202, json={**_estimate(), "cost": None, "job": _job()}),
        ]
    )
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): lambda _request: next(answers),
        }
    )
    command = [*_WRITE, "--at-most-usd", "10", "--yes"]

    exit_code, output = _json(command, capsys)
    assert exit_code == 2
    assert output["error"]["category"] == "case_writes_outcome_unknown"

    exit_code, output = _json(command, capsys)
    assert exit_code == 0
    assert output["replayed"] is True
    assert fake.reads(_ESTIMATE) == 1


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (503, "case_writes_unconfigured"),
        (503, "case_review_unavailable"),
        (409, "forks_used_up"),
    ],
)
def test_a_refusal_that_started_nothing_keeps_nothing(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _refusal(status, code, "Cayu Cloud refused it."),
        }
    )
    command = [*_WRITE, "--at-most-usd", "10", "--yes"]

    for _ in range(2):
        exit_code, output = _json(command, capsys)
        assert exit_code == 2
        assert output["error"]["message"] == f"Cayu Cloud refused it. ({code})"
    # Nothing was kept, so the second run was a new request: no ask without a figure.
    assert fake.reads(_ESTIMATE) == 2
    assert all("confirmed_at_most_usd" in post for post in fake.posts())


def test_a_grown_figure_is_shown_and_asked_about_again(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    grown = _estimate(at_most_usd="8", total_left_usd="8")
    answers = iter(
        [
            _refusal(
                409,
                "case_writes_cost_changed",
                "Writing cases could now spend up to about 8 USD. Nothing started.",
                estimate=grown,
            ),
            httpx.Response(202, json={**grown, "job": _job()}),
        ]
    )
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): lambda _request: next(answers),
        }
    )
    _terminal(monkeypatch, "y\ny\n")

    code, _, err = _text(_WRITE, capsys)

    assert code == 0, err
    assert "Writing cases could now spend up to about 8 USD." in err
    assert "spending up to about 8 USD? [y/N]" in err
    assert [post["confirmed_at_most_usd"] for post in fake.posts()] == ["6", "8"]


def test_a_grown_figure_past_the_ceiling_is_refused_and_never_confirmed(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    grown = _estimate(at_most_usd="12", total_left_usd="12")
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _refusal(
                409, "case_writes_cost_changed", "The figure grew.", estimate=grown
            ),
        }
    )

    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)

    assert code == 2
    assert output["error"]["category"] == "case_writes_over_ceiling"
    assert "up to about 12 USD, more than --at-most-usd 10" in output["error"]["message"]
    assert len(fake.posts()) == 1


def test_wait_follows_the_job_to_its_end_and_backs_off_after_errors(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    reads = iter(
        [
            httpx.Response(
                200,
                json={
                    "application_id": "example-agent",
                    "agent": "support",
                    "job": _job(status="running"),
                },
            ),
            httpx.Response(503, json={"detail": "unavailable"}),
            httpx.Response(503, json={"detail": "unavailable"}),
            httpx.Response(
                200, json={"application_id": "example-agent", "agent": "support", "job": _SUCCEEDED}
            ),
        ]
    )
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _Compass(),
            ("GET", f"{_WRITES}/job-1"): lambda _request: next(reads),
        }
    )

    code, out, err = _text([*_WRITE, "--at-most-usd", "10", "--yes", "--wait"], capsys)

    assert code == 0, err
    assert fake.sleeps == [3.0, 3.0, 6.0, 12.0]
    assert "job job-1: queued." in err
    assert "job job-1: running." in err
    assert "job job-1: finished, 4 proposed for review." in err
    assert "  Writers:           5 run, 1 failed" in out
    assert "  Cases:             4 proposed, 0 waiting, 0 refused (suite support)" in out
    assert "Follow it with" not in out


def test_wait_on_a_job_that_failed_exits_1_with_its_reason(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _Compass(),
            ("GET", f"{_WRITES}/job-1"): httpx.Response(
                200, json={"application_id": "example-agent", "agent": "support", "job": _FAILED}
            ),
        }
    )

    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes", "--wait"], capsys)

    assert code == 1
    assert output["result"]["job"]["error"]["code"] == "agent_not_serving"


def test_ctrl_c_stops_waiting_not_the_job(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _Compass(),
        }
    )

    def interrupted(_seconds: float) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(_cloud_case_writes, "_sleep", interrupted)

    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes", "--wait"], capsys)

    assert code == 0
    assert output["stopped_waiting"] is True
    assert output["result"]["job"]["status"] == "queued"


def test_writes_show_reads_one_job(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        {
            ("GET", f"{_WRITES}/job-1"): httpx.Response(
                200, json={"application_id": "example-agent", "agent": "support", "job": _SUCCEEDED}
            )
        }
    )

    code, out, err = _text(["writes", "show", "--application", "example-agent", "job-1"], capsys)

    assert code == 0
    assert out.splitlines()[:3] == [
        "Case-writing job job-1: finished, 4 proposed for review",
        "  Asked by:          user:person",
        "  Window:            2026-11-28 09:00:00Z to 2026-12-12 09:00:00Z",
    ]
    # A read says nothing about where it acts.
    assert "acting in Organization" not in err


# Jobs that finished with no case, as Cloud answered them on a real install: Compass's refusal
# before any writer ran (no counts), and every writer failing.
_AGENT_REFUSED = _job(
    status="succeeded",
    finished_at="2026-12-12T09:02:00Z",
    case_proposals={
        "state": "waiting",
        "code": "agent_refused",
        "message": "The agent refused the request.",
        "writers": None,
        "writers_failed": None,
        "unwritten": None,
        "cases": {"proposed": 0, "refused": 0, "waiting": 0},
        "suite_id": None,
    },
)
_WRITERS_FAILED = _job(
    status="succeeded",
    finished_at="2026-12-12T09:05:00Z",
    case_proposals={
        "state": "refused",
        "code": "case_writers_failed",
        "message": "Every case writer failed, so no case came of them.",
        "writers": 3,
        "writers_failed": 3,
        "unwritten": 0,
        "cases": {"proposed": 0, "refused": 0, "waiting": 0},
        "suite_id": "support",
    },
)


@pytest.mark.parametrize(
    ("job", "why"),
    [
        (_AGENT_REFUSED, "The agent refused the request. (agent_refused)"),
        (
            _WRITERS_FAILED,
            "Every case writer failed, so no case came of them. (case_writers_failed)",
        ),
    ],
)
def test_a_job_that_proposed_no_case_reads_as_nothing_and_exits_1(
    cloud, capsys: pytest.CaptureFixture[str], job: dict[str, Any], why: str
) -> None:
    cloud(
        {
            ("GET", f"{_WRITES}/job-1"): httpx.Response(
                200, json={"application_id": "example-agent", "agent": "support", "job": job}
            )
        }
    )

    code, out, _ = _text(["writes", "show", "--application", "example-agent", "job-1"], capsys)

    assert code == 1
    lines = out.splitlines()
    assert lines[0] == "Case-writing job job-1: finished, but no case came of it"
    assert f"  Why:               {why}" in lines
    assert "succeeded" not in out

    code, output = _json(["writes", "show", "--application", "example-agent", "job-1"], capsys)
    assert code == 1
    assert output["outcome"] == "no_cases"
    # The result's fields as Cloud gave them.
    assert output["result"]["job"] == job


def test_a_job_refused_before_its_writers_ran_shows_no_writer_counts(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", f"{_WRITES}/job-1"): httpx.Response(
                200,
                json={"application_id": "example-agent", "agent": "support", "job": _AGENT_REFUSED},
            )
        }
    )

    code, out, _ = _text(["writes", "show", "--application", "example-agent", "job-1"], capsys)

    assert code == 1
    assert "Writers:" not in out
    assert "Sources unwritten:" not in out
    assert "Failed writers:" not in out


def test_write_wait_on_a_job_whose_writers_all_failed_exits_1(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _Compass(),
            ("GET", f"{_WRITES}/job-1"): httpx.Response(
                200,
                json={
                    "application_id": "example-agent",
                    "agent": "support",
                    "job": _WRITERS_FAILED,
                },
            ),
        }
    )

    code, out, _ = _text([*_WRITE, "--at-most-usd", "10", "--yes", "--wait"], capsys)

    assert code == 1
    assert "Case-writing job job-1: finished, but no case came of it" in out
    assert "  Writers:           3 run, 3 failed" in out
    assert "  Failed writers:    the job doesn't say why each failed" in out


def test_some_writers_failing_still_proposes_and_says_where_their_errors_are(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", f"{_WRITES}/job-1"): httpx.Response(
                200, json={"application_id": "example-agent", "agent": "support", "job": _SUCCEEDED}
            )
        }
    )

    code, output = _json(["writes", "show", "--application", "example-agent", "job-1"], capsys)
    assert code == 0
    assert output["outcome"] == "cases_proposed"

    code, out, _ = _text(["writes", "show", "--application", "example-agent", "job-1"], capsys)
    assert code == 0
    assert "  Writers:           5 run, 1 failed" in out
    assert "`cayu cloud compass probe show`" in out
    # Cloud's job carries no cost or per-writer error today, and nothing is said of them.
    assert "USD" not in out


def test_cases_waiting_to_be_proposed_are_not_nothing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    waiting = _job(
        status="succeeded",
        case_proposals={
            "state": "waiting",
            "code": "reach_paused",
            "message": "The cases wait until case review is on again.",
            "writers": 2,
            "writers_failed": 0,
            "unwritten": 0,
            "cases": {"proposed": 0, "refused": 0, "waiting": 2},
            "suite_id": "support",
        },
    )
    cloud(
        {
            ("GET", f"{_WRITES}/job-1"): httpx.Response(
                200, json={"application_id": "example-agent", "agent": "support", "job": waiting}
            )
        }
    )

    code, out, _ = _text(["writes", "show", "--application", "example-agent", "job-1"], capsys)

    assert code == 0
    assert out.splitlines()[0] == "Case-writing job job-1: finished, 2 waiting to be proposed"
    assert (
        "  Why:               The cases wait until case review is on again. (reach_paused)" in out
    )


def test_writes_show_of_a_failed_job_exits_1(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        {
            ("GET", f"{_WRITES}/job-1"): httpx.Response(
                200, json={"application_id": "example-agent", "agent": None, "job": _FAILED}
            )
        }
    )

    code, out, _ = _text(["writes", "show", "--application", "example-agent", "job-1"], capsys)

    assert code == 1
    assert (
        "  Failed:            Agent example-agent stayed asleep, so no case writer ran. "
        "(agent_not_serving)"
    ) in out


def test_writes_show_of_a_job_cloud_doesnt_have(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({})

    code, output = _json(["writes", "show", "--application", "example-agent", "job-9"], capsys)

    assert code == 2
    assert output["error"]["category"] == "case_write_job_not_found"


def test_writes_list_reads_again_the_jobs_this_computer_started(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _Compass(),
            ("GET", f"{_WRITES}/job-1"): httpx.Response(
                200, json={"application_id": "example-agent", "agent": "support", "job": _SUCCEEDED}
            ),
        }
    )

    code, output = _json(["writes", "list", "--application", "example-agent"], capsys)
    assert code == 0
    assert output == {"ok": True, "operation": "cases.writes.list", "result": {"items": []}}

    assert _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)[0] == 0
    code, output = _json(["writes", "list", "--application", "example-agent"], capsys)

    assert code == 0
    assert output["result"]["items"] == [
        {"job_id": "job-1", "job": _SUCCEEDED, "outcome": "cases_proposed", "error": None}
    ]


_REFUSALS = [
    (409, "case_review_off", "Case review isn't on for Agent example-agent."),
    (409, "case_review_paused", "This Organization turned case review off."),
    (409, "case_review_setting_up", "The Organization's case service is being set up."),
    (409, "case_review_not_enabled", "The Organization's case service isn't on."),
    (409, "compass_not_watching", "The Organization's Compass doesn't watch Agent example-agent."),
    (
        409,
        "case_proposals_not_granted",
        "Compass may not propose cases for Agent example-agent yet.",
    ),
    (409, "case_writes_unsupported", "The Organization's Compass built-in must be upgraded."),
    (409, "model_runs_not_allowed", "Compass may not run the model on Agent example-agent now."),
    (409, "model_runs_used_up", "Compass's model-run allowance has spent its total."),
    (409, "forks_used_up", "Compass has used every fork its enrollment allows."),
    (409, "case_writes_unpriced", "Cayu Cloud can't tell what writing cases could spend."),
    (409, "cost_budget_unpriced", "Compass's enrollment sets a cost budget."),
    (409, "builtin_agent", "A built-in Agent's cases aren't written."),
    (409, "agent_quarantined", "Agent example-agent is quarantined."),
    (422, "invalid_case_window", "The window is at most 90 days."),
    (403, "developer_required", "Only a developer or an admin writes cases."),
    (404, "agent_not_found", "Agent example-agent isn't an active Agent here."),
    (503, "case_writes_unconfigured", "This install doesn't run both Compass and case services."),
    (503, "compass_unavailable", "Compass couldn't answer. Try again in a few minutes."),
]


@pytest.mark.parametrize(("status", "code", "message"), _REFUSALS)
def test_every_refusal_of_the_estimate_prints_clouds_sentence_and_code(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str, message: str
) -> None:
    fake = cloud({("GET", _ESTIMATE): _refusal(status, code, message)})

    exit_code, out, err = _text([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)

    assert exit_code == 2
    assert out == ""
    assert err.splitlines()[-1].startswith(f"Error: {message} ({code})")
    assert fake.posts() == []


def test_an_api_key_is_told_to_sign_in_as_a_person(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("GET", _ESTIMATE): _refusal(403, "person_required", "Sign in as a person.")})

    code, output = _json([*_WRITE, "--dry-run"], capsys)

    assert code == 2
    assert output["error"]["code"] == "person_required"
    assert output["error"]["message"].startswith("Only a person asks Compass to write cases")


def test_agent_required_names_the_watched_agents(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud(
        {
            ("GET", _ESTIMATE): _refusal(
                422,
                "agent_required",
                "Compass watches several of the Agent's agents.",
                agents=["support", "triage"],
            )
        }
    )

    code, output = _json([*_WRITE, "--dry-run"], capsys)

    assert code == 2
    assert output["error"]["message"] == (
        "Compass watches several of the Agent's agents. (agent_required) Name one with "
        "--agent: support, triage."
    )


def test_a_cloud_without_the_routes_says_it_doesnt_offer_writing_cases(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({})

    code, output = _json([*_WRITE, "--dry-run"], capsys)

    assert code == 2
    assert output["error"]["category"] == "case_writes_not_offered"


def test_writing_cases_acts_on_the_agent_and_reading_jobs_doesnt() -> None:
    assert cloud_cli._CHANGING_COMMANDS[("cases", "write")] == "agent"
    assert ("cases", "writes", "list") not in cloud_cli._CHANGING_COMMANDS
    assert ("cases", "writes", "show") not in cloud_cli._CHANGING_COMMANDS


def test_a_bad_window_is_a_usage_error(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({})

    code = main(["cloud", "cases", *_WRITE, "--since", "2026-12-01T00:00:00", "--json"])

    assert code == 2
    assert fake.requests == []

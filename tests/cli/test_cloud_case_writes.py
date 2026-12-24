"""`cayu cloud cases write` and `cayu cloud cases writes list|show` over Cloud's case writes."""

from __future__ import annotations

import io
import json
import shlex
import time
from collections.abc import Callable, Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode

import httpx
import pytest

from cayu.cli import _cloud_api, _cloud_case_retry, _cloud_case_writes, main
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
def test_a_lost_answer_never_auto_posts_even_after_receipt_pruned_and_cap_removed(
    cloud, capsys: pytest.CaptureFixture[str], since: list[str]
) -> None:
    # Even if Cloud pruned the receipt and would now accept a figureless POST, the CLI sends 0
    # POSTs automatically on the next run.
    lost = [True]

    def start_route(_request: httpx.Request) -> httpx.Response:
        if lost[0]:
            lost[0] = False
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(202, json={**_estimate(), "job": _job("job-unconfirmed")})

    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): start_route,
        }
    )
    command = [*_WRITE, *since, "--at-most-usd", "10", "--yes"]

    code, output = _json(command, capsys)

    assert code == 2
    assert output["error"]["category"] == "case_writes_outcome_unknown"
    message = output["error"]["message"]
    assert "The job may still start or may already have run" in message
    assert "Check Case review job history before confirming again." in message
    assert "A new confirmation may pay again." in message
    assert "will not send it again automatically" in message
    assert "`cayu cloud cases write --application example-agent --forget`" in message
    assert "cannot cancel work already started" in message

    # Repeating with --yes (or without a terminal) stops with 0 new POSTs and 0 new estimates.
    code, output = _json(command, capsys)
    assert code == 2
    assert output["error"]["category"] == "case_writes_unverified_pending"
    assert "The job may still start or may already have run." in output["error"]["message"]
    assert fake.reads(_ESTIMATE) == 1
    assert len(fake.posts()) == 1


def test_a_kept_request_blocks_non_tty_and_different_windows_until_dismissed(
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

    # Non-TTY without --yes, and a different window with --yes, both stop with 0 new POSTs.
    for cmd in (
        [*_WRITE, "--since", "3d"],
        [*_WRITE, "--since", "2026-12-01T00:00:00Z", "--at-most-usd", "10", "--yes"],
    ):
        code, output = _json(cmd, capsys)
        assert code == 2
        assert output["error"]["category"] == "case_writes_unverified_pending"
    assert compass.jobs == {}
    assert len(fake.posts()) == 1
    assert fake.reads(_ESTIMATE) == 1

    # After explicit --forget, a new request proceeds normally.
    assert _json([*_WRITE, "--forget"], capsys)[0] == 0
    code, output = _json(
        [*_WRITE, "--since", "2026-12-01T00:00:00Z", "--at-most-usd", "10", "--yes"], capsys
    )
    assert code == 0
    assert output["result"]["job"]["job_id"] == "job-1"
    assert fake.reads(_ESTIMATE) == 2
    assert len(fake.posts()) == 2


def test_interactive_terminal_requires_separate_dismissal_and_purchase_prompts(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _Compass(lose=1),
        }
    )
    assert _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)[0] == 2

    # Declining dismissal keeps the record and sends nothing.
    _terminal(monkeypatch, "n\n")
    code, out, err = _text(_WRITE, capsys)
    assert code == 2
    assert out == ""
    assert "Kept unverified request(s): window 2026-11-28 09:00:00Z to 2026-12-12 09:00:00Z" in err
    assert "confirmed up to about 10 USD" in err
    assert "Dismiss these kept records and check a fresh estimate" in err
    assert "even an empty job history cannot rule out a payment" in err
    assert "The kept records stay; nothing was sent." in err
    assert len(fake.posts()) == 1
    assert fake.reads(_ESTIMATE) == 1

    # Confirming dismissal then declining the purchase drops the record and starts nothing.
    _terminal(monkeypatch, "y\nn\n")
    code, _, err = _text(_WRITE, capsys)
    assert code == 2
    assert "Write cases for Agent example-agent, spending up to about 6 USD? [y/N]" in err
    assert "Nothing was started." in err
    assert len(fake.posts()) == 1
    assert fake.reads(_ESTIMATE) == 2

    # Next run starts cleanly without the dismissal prompt.
    _terminal(monkeypatch, "y\n")
    code, _, err = _text(_WRITE, capsys)
    assert code == 0, err
    assert "Dismiss these kept records" not in err
    assert len(fake.posts()) == 2


def test_dry_run_warns_migrates_legacy_state_and_dismisses_nothing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _Compass(lose=1),
        }
    )
    assert _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)[0] == 2

    code, out, err = _text([*_WRITE, "--dry-run"], capsys)

    assert code == 0
    assert "Nothing was started (--dry-run)." in out
    assert "The job may still start or may already have run." in err
    assert len(fake.posts()) == 1
    # Dry run never dismisses kept records.
    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)
    assert code == 2
    assert output["error"]["category"] == "case_writes_unverified_pending"
    assert len(fake.posts()) == 1


def test_legacy_pending_writes_move_under_lock_without_expiry_and_never_auto_post(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _refusal(409, "request_unresolved", "Key was pruned."),
        }
    )
    signed_in = SignedIn("https://cloud.example", None, None)
    state = CaseReviewState.for_agent(
        cloud_cli._agent_homes_directory(), signed_in, "example-agent", "example-agent"
    )
    # Hand-written legacy file from an older CLI, with an already-expired allowance timestamp.
    state.path.parent.mkdir(parents=True, exist_ok=True)
    state.path.write_text(
        json.dumps(
            {
                "scope": {
                    "api_url": "https://cloud.example",
                    "organization_id": None,
                    "user_id": None,
                    "application_id": "example-agent",
                },
                "references": ["example-agent"],
                "pending_writes": {
                    json.dumps([None, _START, _END, None]): {
                        "agent": None,
                        "start": _START,
                        "end": _END,
                        "after_job_id": None,
                        "confirmed": "10",
                        "kept_at": "2020-01-01T00:00:00Z",
                        "expires_at": "2020-01-02T00:00:00Z",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)

    assert code == 2
    assert output["error"]["category"] == "case_writes_unverified_pending"
    assert fake.posts() == []
    assert fake.reads(_ESTIMATE) == 0
    # Legacy pending_writes was moved into unverified_writes under lock so an older binary sees
    # no pending_writes to re-send.
    saved = json.loads(state.path.read_text(encoding="utf-8"))
    assert "pending_writes" not in saved
    assert len(saved["unverified_writes"]) == 1
    (entry_id, entry) = next(iter(saved["unverified_writes"].items()))
    assert entry["id"] == entry_id
    assert entry["start"] == _START


def test_identical_starts_get_unique_local_ids_and_drop_independently(tmp_path: Path) -> None:
    signed_in = SignedIn("https://cloud.example.test", "org-a", "person-a")
    state = CaseReviewState.for_agent(tmp_path, signed_in, "example-agent")
    request = {"agent": None, "start": _START, "end": _END, "after_job_id": None}

    first_id = state.keep_unverified_write({**request, "kept_at": "2026-12-01T00:00:00Z"})
    second_id = state.keep_unverified_write({**request, "kept_at": "2026-12-01T00:01:00Z"})

    assert first_id != second_id
    assert [item["id"] for item in state.unverified_writes()] == [first_id, second_id]
    assert len(state.drop_unverified_writes([first_id])) == 1
    assert [item["id"] for item in state.unverified_writes()] == [second_id]
    assert len(state.forget_writes()) == 1
    assert state.unverified_writes() == []


def test_concurrent_entry_during_dismissal_is_preserved_and_blocks_start_under_lock(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _Compass(lose=1),
        }
    )
    assert _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)[0] == 2
    signed_in = SignedIn("https://cloud.example", None, None)
    state = CaseReviewState.for_agent(
        cloud_cli._agent_homes_directory(), signed_in, "example-agent", "example-agent"
    )
    added = [False]
    answers = iter([True, True])

    def prompt(_question: str) -> bool:
        if not added[0]:
            added[0] = True
            state.keep_unverified_write(
                {
                    "agent": None,
                    "start": _START,
                    "end": _END,
                    "after_job_id": None,
                    "confirmed": "8",
                    "kept_at": "2026-12-12T09:05:00Z",
                }
            )
        return next(answers)

    monkeypatch.setattr("sys.stdin", _Terminal(""))
    monkeypatch.setattr(_cloud_case_writes, "_yes", prompt)

    code, output = _json(_WRITE, capsys)

    assert code == 2
    assert output["error"]["category"] == "case_writes_unverified_pending"
    assert "confirmed up to about 8 USD" in output["error"]["message"]
    assert len(fake.posts()) == 1
    assert len(state.unverified_writes()) == 1


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        json.dumps(
            {
                "scope": {
                    "api_url": "https://other.example",
                    "organization_id": None,
                    "user_id": None,
                    "application_id": "example-agent",
                }
            }
        ),
        json.dumps(
            {
                "scope": {
                    "api_url": "https://cloud.example",
                    "organization_id": None,
                    "user_id": None,
                    "application_id": "example-agent",
                },
                "unverified_writes": "bad",
            }
        ),
        json.dumps(
            {
                "scope": {
                    "api_url": "https://cloud.example",
                    "organization_id": None,
                    "user_id": None,
                    "application_id": "example-agent",
                },
                "unverified_writes": None,
            }
        ),
        json.dumps(
            {
                "scope": {
                    "api_url": "https://cloud.example",
                    "organization_id": None,
                    "user_id": None,
                    "application_id": "example-agent",
                },
                "pending_writes": None,
            }
        ),
        json.dumps(
            {
                "scope": {
                    "api_url": "https://cloud.example",
                    "organization_id": None,
                    "user_id": None,
                    "application_id": "example-agent",
                },
                "pending_writes": {"k": {"start": _START}},
            }
        ),
        "{}",
        json.dumps(
            {
                "scope": {
                    "api_url": "https://cloud.example",
                    "organization_id": None,
                    "user_id": None,
                    "application_id": "example-agent",
                },
                "schema_version": 99,
                "pending_guarded_writes": {"cid-1": {"start": _START, "end": _END}},
            }
        ),
        json.dumps(
            {
                "scope": {
                    "api_url": "https://cloud.example",
                    "organization_id": None,
                    "user_id": None,
                    "application_id": "example-agent",
                },
                "schema_version": 99,
            }
        ),
        json.dumps(
            {
                "scope": {
                    "api_url": "https://cloud.example",
                    "organization_id": None,
                    "user_id": None,
                    "application_id": "example-agent",
                },
                "schema_version": True,
            }
        ),
        json.dumps(
            {
                "scope": {
                    "api_url": "https://cloud.example",
                    "organization_id": None,
                    "user_id": None,
                    "application_id": "example-agent",
                },
                "pending_guarded_writes": {"cid-1": {"start": _START, "end": _END}},
            }
        ),
    ],
    ids=[
        "invalid-json",
        "non-dict",
        "mismatched-scope",
        "invalid-unverified-map",
        "null-unverified-map",
        "null-legacy-map",
        "malformed-legacy-entry",
        "existing-empty-object",
        "future-schema-version-with-guarded",
        "future-schema-version-alone",
        "bool-schema-version",
        "unknown-key-without-version",
    ],
)
def test_corrupt_or_mismatched_state_file_fails_closed_with_zero_posts(
    cloud, capsys: pytest.CaptureFixture[str], content: str
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _Compass(),
        }
    )
    signed_in = SignedIn("https://cloud.example", None, None)
    state = CaseReviewState.for_agent(
        cloud_cli._agent_homes_directory(), signed_in, "example-agent", "example-agent"
    )
    state.path.parent.mkdir(parents=True, exist_ok=True)
    state.path.write_text(content, encoding="utf-8")

    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)

    assert code == 2
    assert output["error"]["category"] == "case_review_state_unreadable"
    assert str(state.path) in output["error"]["message"]
    assert "Inspect or remove that file" in output["error"]["message"]
    assert "--forget" not in output["error"]["message"]
    assert fake.posts() == []
    assert fake.reads(_ESTIMATE) == 0


def test_invalid_utf8_state_file_fails_closed_with_state_unreadable(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _Compass(),
        }
    )
    signed_in = SignedIn("https://cloud.example", None, None)
    state = CaseReviewState.for_agent(
        cloud_cli._agent_homes_directory(), signed_in, "example-agent", "example-agent"
    )
    state.path.parent.mkdir(parents=True, exist_ok=True)
    state.path.write_bytes(b"\xff\xfe\xfd")

    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)

    assert code == 2
    assert output["error"]["category"] == "case_review_state_unreadable"
    assert "is not valid UTF-8" in output["error"]["message"]
    assert fake.posts() == []


def test_state_error_after_successful_post_keeps_job_and_never_says_nothing_sent(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    signed_in = SignedIn("https://cloud.example", None, None)
    state = CaseReviewState.for_agent(
        cloud_cli._agent_homes_directory(), signed_in, "example-agent", "example-agent"
    )

    def start_then_corrupt_state(_request: httpx.Request) -> httpx.Response:
        state.path.write_text("{corrupt", encoding="utf-8")
        return httpx.Response(202, json={**_estimate(), "job": _job("job-paid")})

    cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): start_then_corrupt_state,
        }
    )

    code, out, err = _text([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)

    assert code == 0
    assert "job-paid" in out
    assert "Cloud answered job job-paid" in err
    assert str(state.path) in err
    assert "the job stands" in err
    assert "--forget" not in err
    assert "nothing was sent" not in (out + err).lower()


def test_unrelated_corrupt_state_file_does_not_block_forget_by_exact_agent_id(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _Compass(lose=1),
        }
    )
    assert _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)[0] == 2
    other = cloud_cli._agent_homes_directory() / "case-review" / "0000000000000000.json"
    other.write_text("{truncated", encoding="utf-8")

    code, output = _json([*_WRITE, "--forget"], capsys)

    assert code == 0
    assert len(output["result"]["dropped"]) == 1


def test_unreadable_state_file_oserror_fails_closed_with_zero_posts(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _Compass(),
        }
    )
    signed_in = SignedIn("https://cloud.example", None, None)
    state = CaseReviewState.for_agent(
        cloud_cli._agent_homes_directory(), signed_in, "example-agent", "example-agent"
    )
    state.path.parent.mkdir(parents=True, exist_ok=True)
    state.path.write_text("{}", encoding="utf-8")
    real_read_text = Path.read_text

    def deny(self: Path, *args: Any, **kwargs: Any) -> str:
        if self == state.path:
            raise PermissionError(13, "Permission denied")
        return real_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", deny)

    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)

    assert code == 2
    assert output["error"]["category"] == "case_review_state_unreadable"
    assert "could not be read (Permission denied)" in output["error"]["message"]
    assert "Inspect or remove that file" in output["error"]["message"]
    assert fake.posts() == []
    assert fake.reads(_ESTIMATE) == 0


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(
            502, json={"error": {"code": "upstream_timeout", "message": "upstream timed out"}}
        ),
        _refusal(502, "invalid_compass_record", "Compass answered without its job."),
        _refusal(502, "case_review_outcome_unknown", "Case review outcome unknown."),
        httpx.Response(500, json={"detail": {"code": "internal_error", "message": "Boom."}}),
        httpx.Response(408, text="request timeout"),
        _refusal(
            409,
            "case_writes_recovery_unresolved",
            "Compass remembers the request but couldn't verify its job.",
        ),
        _refusal(404, "new_uncertain", "Unknown 404 code."),
        _refusal(405, "new_uncertain", "Unknown 405 code."),
        httpx.Response(405, json={"error": {"code": "method_blocked", "message": "Blocked."}}),
        httpx.Response(404, text="<html>proxy 404</html>"),
        httpx.Response(405, text="<html>proxy 405</html>"),
        httpx.Response(404, json={"detail": "Not Found"}),
        httpx.Response(405, json={"detail": "Method Not Allowed"}),
        _refusal(409, "request_unresolved", "Key was pruned."),
        _refusal(409, "unknown_future_conflict", "Some new conflict."),
        _refusal(409, "compass_refused", "Compass refused with unknown code."),
        _refusal(422, "invalid_request", "Compass rejected this request."),
        httpx.Response(422, json={"detail": [{"msg": "Could not verify the queued job"}]}),
        httpx.Response(202, text="<html>proxy</html>"),
        httpx.Response(202, json={"application_id": "example-agent", "job": {}}),
        httpx.Response(202, json={"application_id": "example-agent", "job": {"job_id": ""}}),
        httpx.Response(202, json={"application_id": "example-agent", "job": {"job_id": "   "}}),
    ],
    ids=[
        "proxy-502",
        "invalid-compass-record-502",
        "case-review-outcome-unknown-502",
        "server-500",
        "proxy-408",
        "recovery-unresolved-409",
        "unknown-404-detail",
        "unknown-405-detail",
        "unknown-405-error",
        "unstructured-404-html",
        "unstructured-405-html",
        "unstructured-404-not-found",
        "unstructured-405-method-not-allowed",
        "request-unresolved-409",
        "unknown-conflict-409",
        "compass-refused-409",
        "coded-invalid-request-422",
        "message-only-422",
        "invalid-json-202",
        "missing-job-id-202",
        "blank-job-id-202",
        "whitespace-job-id-202",
    ],
)
def test_proxy_structured_502_and_malformed_202_keep_the_unverified_entry(
    cloud, capsys: pytest.CaptureFixture[str], response: httpx.Response
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): response,
        }
    )
    command = [*_WRITE, "--at-most-usd", "10", "--yes"]

    code, output = _json(command, capsys)
    assert code == 2
    assert output["error"]["category"] == "case_writes_outcome_unknown"
    assert "nothing was started" not in output["error"]["message"].lower()
    # Entry was kept: next run (even for a different window) blocks with 0 new POSTs.
    code, output = _json([*command, "--since", "3d"], capsys)
    assert code == 2
    assert output["error"]["category"] == "case_writes_unverified_pending"
    assert len(fake.posts()) == 1


def test_proven_not_dispatched_closed_matrix_across_all_400_to_599_statuses() -> None:
    # Exhaustive gate over every HTTP status 400..599: only the closed allowlist drops an entry,
    # and no unproven error may say "Nothing was started".
    known_proven = _cloud_case_writes._PRE_DISPATCH_REFUSALS
    known_unproven = {
        (409, "compass_refused"),
        (422, "invalid_request"),
        (422, "compass_refused"),
        (502, "invalid_compass_record"),
        (502, "case_review_outcome_unknown"),
        (503, "compass_unavailable"),
        (504, "compass_outcome_unknown"),
    }
    words = _cloud_case_writes._Words("example-agent", None, ())
    sample_req = {"start": _START, "end": _END, "confirmed": "10", "kept_at": _START}

    for status in range(400, 600):
        # 1. Known proven codes for this status drop.
        for proven_status, code in known_proven:
            if proven_status == status:
                exc = _cloud_api._rejection(_refusal(status, code, "Refused."))
                assert _cloud_case_writes._proven_not_dispatched(exc) is True, (status, code)

        # 2. Known unproven registered codes keep and never say "Nothing was started".
        for unproven_status, code in known_unproven:
            if unproven_status == status:
                exc = _cloud_api._rejection(_refusal(status, code, "Uncertain."))
                assert _cloud_case_writes._proven_not_dispatched(exc) is False, (status, code)
                assert "nothing was started" not in str(_cloud_case_writes._explained(exc)).lower()
                assert (
                    "nothing was started"
                    not in str(_cloud_case_writes._lost(exc, sample_req, words)).lower()
                )

        # 3. Unknown/unregistered structured codes (both `detail` and `error` envelopes) keep,
        #    even when their message or detail text says "Not Found" or "Method Not Allowed".
        for body in (
            {"detail": {"code": "unknown_new_code", "message": "Unknown."}},
            {"error": {"code": "unknown_new_code", "message": "Unknown."}},
            {"detail": {"code": "unknown_new_code", "message": "Not Found"}},
            {"detail": {"code": "unknown_new_code", "message": "Method Not Allowed"}},
        ):
            exc = _cloud_api._rejection(httpx.Response(status, json=body))
            assert _cloud_case_writes._proven_not_dispatched(exc) is False, (status, body)
            assert _cloud_case_writes._positive_route_missing(exc) is False, (status, body)
            assert "nothing was started" not in str(_cloud_case_writes._explained(exc)).lower()
            assert (
                "nothing was started"
                not in str(_cloud_case_writes._lost(exc, sample_req, words)).lower()
            )

    # Structured 404/405 carrying "Not Found" / "Method Not Allowed" detail must never count as a
    # missing route (kills a mutation dropping `not exc.structured` in `_positive_route_missing`).
    for status, detail in ((404, "Not Found"), (405, "Method Not Allowed")):
        structured_exc = _cloud_api.CloudApiError(
            "api_request_rejected",
            f"Cayu Cloud API returned HTTP {status}: {detail}",
            status_code=status,
            detail=detail,
            code=None,
            structured=True,
        )
        assert _cloud_case_writes._positive_route_missing(structured_exc) is False
        assert _cloud_case_writes._proven_not_dispatched(structured_exc) is False
        assert (
            "nothing was started" not in str(_cloud_case_writes._explained(structured_exc)).lower()
        )
        assert (
            "nothing was started"
            not in str(_cloud_case_writes._lost(structured_exc, sample_req, words)).lower()
        )

    for status in range(400, 600):
        # 4. Unstructured bodies: only FastAPI 422 schema validation (with rejected_fields) proves
        #    nothing was dispatched on POST /writes; unstructured 404 "Not Found" and 405
        #    "Method Not Allowed" stay kept and never say "Nothing was started" via _lost.
        for resp, expected in (
            (httpx.Response(status, text="plain error"), False),
            (httpx.Response(status, text=""), False),
            (httpx.Response(status, json={"detail": "Some other error"}), False),
            (httpx.Response(status, json={"detail": "Not Found"}), False),
            (httpx.Response(status, json={"detail": "Method Not Allowed"}), False),
            (httpx.Response(status, json={"detail": [{"msg": "Could not verify job"}]}), False),
            (
                httpx.Response(
                    status,
                    json={"detail": [{"loc": ["body", "start"], "msg": "bad", "type": "val"}]},
                ),
                status == 422,
            ),
        ):
            exc = _cloud_api._rejection(resp)
            assert _cloud_case_writes._proven_not_dispatched(exc) is expected, (status, resp.text)
            if not expected:
                if _cloud_case_writes._positive_route_missing(exc):
                    # Missing-route explanation remains for GET /estimate (before any POST).
                    assert _cloud_case_writes._explained(exc).category == "case_writes_not_offered"
                else:
                    assert (
                        "nothing was started" not in str(_cloud_case_writes._explained(exc)).lower()
                    )
                assert (
                    "nothing was started"
                    not in str(_cloud_case_writes._lost(exc, sample_req, words)).lower()
                )


def test_mixed_shell_race_commits_legacy_migration_before_raising(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    # Reproduce mixed_old_after: new CLI reads clean state before GET estimate, an older CLI
    # writes a legacy pending_writes entry while new CLI is at estimate, then new CLI hits
    # keep_unverified_write(require_clear=True) and must commit the move to unverified_writes
    # on disk before raising so a subsequent older CLI sees empty pending_writes.
    signed_in = SignedIn("https://cloud.example", None, None)
    state = CaseReviewState.for_agent(
        cloud_cli._agent_homes_directory(), signed_in, "example-agent", "example-agent"
    )

    def estimate_while_old_cli_writes(_request: httpx.Request) -> httpx.Response:
        state.path.parent.mkdir(parents=True, exist_ok=True)
        state.path.write_text(
            json.dumps(
                {
                    "scope": dict(state.scope or {}),
                    "pending_writes": {
                        "old-key": {"start": _START, "end": _END, "confirmed": "10"}
                    },
                }
            ),
            encoding="utf-8",
        )
        return httpx.Response(200, json=_estimate())

    fake = cloud(
        {
            ("GET", _ESTIMATE): estimate_while_old_cli_writes,
            ("POST", _WRITES): _Compass(),
        }
    )

    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)

    assert code == 2
    assert output["error"]["category"] == "case_writes_unverified_pending"
    assert fake.posts() == []
    saved = json.loads(state.path.read_text(encoding="utf-8"))
    assert "pending_writes" not in saved
    assert len(saved["unverified_writes"]) == 1


def test_writes_list_and_decisions_migrate_legacy_pending_writes_on_disk(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({("GET", _ESTIMATE): httpx.Response(200, json=_estimate())})
    signed_in = SignedIn("https://cloud.example", None, None)
    state = CaseReviewState.for_agent(
        cloud_cli._agent_homes_directory(), signed_in, "example-agent", "example-agent"
    )
    legacy = {
        "scope": dict(state.scope or {}),
        "pending_writes": {"old-key": {"start": _START, "end": _END, "confirmed": "10"}},
    }
    state.path.parent.mkdir(parents=True, exist_ok=True)
    state.path.write_text(json.dumps(legacy), encoding="utf-8")

    code, _, err = _text(["writes", "list", "--application", "example-agent"], capsys)

    assert code == 0
    assert "Kept unverified request(s):" in err
    saved = json.loads(state.path.read_text(encoding="utf-8"))
    assert "pending_writes" not in saved
    assert len(saved["unverified_writes"]) == 1

    # Also prove direct jobs() and decisions() reads migrate legacy pending_writes on disk.
    for method in ("jobs", "decisions"):
        state.path.write_text(json.dumps(legacy), encoding="utf-8")
        getattr(state, method)()
        saved = json.loads(state.path.read_text(encoding="utf-8"))
        assert "pending_writes" not in saved, method
        assert len(saved["unverified_writes"]) == 1, method


def test_missing_estimate_figure_refuses_even_with_yes(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate(at_most_usd=None)),
            ("POST", _WRITES): _Compass(),
        }
    )

    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)

    assert code == 2
    assert output["error"]["category"] == "api_response_invalid"
    assert fake.posts() == []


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
    lines = out.strip().splitlines()
    assert lines[0].startswith(
        "Cleared the kept request for window 2026-11-28 09:00:00Z to 2026-12-12 09:00:00Z"
    )
    assert lines[-1] == (
        "Cleared all kept requests for this Agent on this computer; this cannot cancel work "
        "already started."
    )
    assert len(fake.posts()) == 1
    code, output = _json([*_WRITE, "--forget"], capsys)
    assert code == 0
    assert output["result"] == {"dropped": []}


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
    id_a = state("person-a").keep_unverified_write(request)
    id_b = state("person-b").keep_unverified_write(request)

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
    assert json.loads(capsys.readouterr().out)["result"]["dropped"] == [{**request, "id": id_a}]
    # Only the signed-in person's: another person's request in that Organization stays kept.
    assert state("person-a").unverified_writes() == []
    assert state("person-b").unverified_writes() == [{**request, "id": id_b}]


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
    other_window = {"start": "2026-11-20T00:00:00Z", "end": "2026-11-25T00:00:00Z"}
    held_job = _job("job-other", status="running", started_by="user:colleague", window=other_window)
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): httpx.Response(
                202,
                json={
                    **_estimate(),
                    "cost": None,
                    "started": False,
                    "replayed": False,
                    "held": True,
                    "job": held_job,
                },
            ),
        }
    )

    code, out, _ = _text([*_WRITE, "--wait", "--at-most-usd", "10", "--yes"], capsys)

    assert code == _cloud_case_writes.HELD_EXIT == 3
    assert out.splitlines()[0] == (
        "An unfinished job blocked this start. Nothing new was queued. It may have finished "
        "since; follow it with `cayu cloud cases writes show --application example-agent "
        "job-other --wait` and ask again once it has finished."
    )
    assert "  Asked by:          user:colleague" in out
    assert "  Window:            2026-11-20 00:00:00Z to 2026-11-25 00:00:00Z" in out
    assert "--after-job" not in out
    # --wait must not poll the blocking job.
    assert fake.reads(f"{_WRITES}/job-other") == 0

    # Even if the blocking job already finished as failed before Cloud's follow-up read, a held
    # start never adopts its exit code 1.
    failed_other = {**_FAILED, "job_id": "job-other", "started_by": "user:colleague"}
    fake.routes[("POST", _WRITES)] = httpx.Response(
        202,
        json={
            **_estimate(),
            "cost": None,
            "started": False,
            "replayed": False,
            "held": True,
            "job": failed_other,
        },
    )
    code, output = _json([*_WRITE, "--wait", "--at-most-usd", "10", "--yes"], capsys)
    assert code == _cloud_case_writes.HELD_EXIT == 3
    assert output["result"]["job"]["job_id"] == "job-other"
    assert (output["started"], output["replayed"], output["held"], output["start_unknown"]) == (
        False,
        False,
        True,
        False,
    )
    assert output["again_command"] is None


def test_start_unknown_and_unknown_job_status_are_preserved(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    unknown_job = _job(
        "job-u",
        status="unknown",
        outcome="unknown",
        outcome_message="Cloud couldn't read the job's current status.",
    )
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): httpx.Response(
                202, json={**_estimate(), "start_unknown": True, "job": unknown_job}
            ),
            ("GET", f"{_WRITES}/job-u"): httpx.Response(
                200, json={"application_id": "example-agent", "job": _SUCCEEDED}
            ),
        }
    )

    code, out, _ = _text([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)
    assert code == 0
    assert out.splitlines()[0] == (
        "Compass accepted job job-u (up to about 6 USD), but Cayu Cloud couldn't confirm whether "
        "this request started it."
    )
    assert "  Status:            Cloud couldn't read the job's current status." in out

    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)
    assert code == 0
    assert (output["started"], output["replayed"], output["held"], output["start_unknown"]) == (
        False,
        False,
        False,
        True,
    )
    assert output["outcome"] == "unknown"

    # --wait still polls a job whose status is unknown until it reaches FINISHED.
    code, output = _json([*_WRITE, "--wait", "--at-most-usd", "10", "--yes"], capsys)
    assert code == 0
    assert output["outcome"] == "cases_proposed"
    assert fake.reads(f"{_WRITES}/job-u") == 1


def test_replay_prints_exact_bounds_and_resolved_agent_command(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): httpx.Response(
                202, json={**_estimate(), "started": False, "replayed": True, "job": _job()}
            ),
        }
    )

    code, out, _ = _text([*_WRITE, "--since", "3d", "--at-most-usd", "10", "--yes"], capsys)
    assert code == 0
    expected_again = (
        "cayu cloud cases write --application example-agent --agent support "
        f"--since {_START} --until {_END} --after-job job-1"
    )
    assert f"To write this window again, run `{expected_again}`." in out.splitlines()[0]


@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (404, "compass_record_not_found", "Compass has no such enrollment."),
        (409, "case_writes_admission_unavailable", "This install cannot check unfinished jobs."),
        (409, "case_writes_enrollment_changed", "Cloud couldn't verify the selected enrollment."),
        (409, "case_writes_recovery_unresolved", "Compass has no answer for this request."),
        (409, "case_writes_target_mismatch", "The estimate reference doesn't match."),
        (503, "case_writes_running_unknown", "Compass refused this start."),
    ],
)
def test_new_guarded_contract_refusal_codes_are_registered(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str, message: str
) -> None:
    cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): _refusal(status, code, message),
        }
    )

    exit_code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)

    assert exit_code == 2
    assert output["error"]["code"] == code
    if code == "case_writes_recovery_unresolved":
        assert output["error"]["category"] == "case_writes_outcome_unknown"
        assert output["error"]["message"].startswith(f"{message} ({code}) ")
    else:
        assert output["error"]["message"] == f"{message} ({code})"


def _guarded_estimate(
    *,
    binding: str | None = "cw1-binding-a",
    agent: str | None = "support",
    at_most_usd: str | None = "6.00",
    start: str = _START,
    end: str = _END,
) -> dict[str, Any]:
    return {
        **_estimate(at_most_usd=at_most_usd, start=start, end=end),
        "agent": agent,
        "guarded_start": True,
        "estimate_binding": binding,
    }


@pytest.mark.parametrize(
    "bad",
    [_guarded_estimate(binding=None), _guarded_estimate(agent=None)],
    ids=["missing-binding", "missing-agent"],
)
def test_guarded_estimate_without_binding_or_agent_stops_before_sending(
    cloud, capsys: pytest.CaptureFixture[str], bad: dict[str, Any]
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=bad),
            ("POST", _WRITES): _Compass(),
        }
    )
    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)
    assert code == 2
    assert output["error"]["category"] == "api_response_invalid"
    assert fake.posts() == []


def test_guarded_purchase_confirmation_id_is_deterministic_without_ceiling_in_both_modes(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import uuid

    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate()),
            ("GET", f"{_WRITES}/job-0"): httpx.Response(
                200,
                json={
                    "application_id": "example-agent",
                    "agent": "support",
                    "job": _job("job-0", status="succeeded"),
                },
            ),
            ("POST", _WRITES): lambda _req: httpx.Response(
                202, json={**_estimate(), "started": True, "held": False, "job": _job()}
            ),
        }
    )

    assert _json([*_WRITE, "--at-most-usd", "20", "--yes"], capsys)[0] == 0
    assert _json([*_WRITE, "--at-most-usd", "20.00", "--yes"], capsys)[0] == 0
    assert _json([*_WRITE, "--at-most-usd", "30", "--yes"], capsys)[0] == 0
    _terminal(monkeypatch, "y\n")
    assert _json(_WRITE, capsys)[0] == 0
    _terminal(monkeypatch, "y\n")
    assert _json(_WRITE, capsys)[0] == 0
    assert _json([*_WRITE, "--after-job", "job-0", "--at-most-usd", "20", "--yes"], capsys)[0] == 0
    # A fresh too-low ceiling is still refused before sending any POST.
    low_code, low_out = _json([*_WRITE, "--at-most-usd", "5", "--yes"], capsys)
    assert low_code == 2
    assert low_out["error"]["category"] == "case_writes_over_ceiling"

    posts = fake.posts()
    assert len(posts) == 6
    for post in posts:
        assert post["if_running"] == "return"
        assert post["estimate_binding"] == "cw1-binding-a"
        assert uuid.UUID(post["confirmation_id"]).version == 4
    # Identical for 20, 20.00, 30, and no ceiling (terminal); differs when --after-job changes.
    ids = [post["confirmation_id"] for post in posts]
    assert len(set(ids[:5])) == 1
    assert ids[5] != ids[0]
    # Resolved agent is passed in query string even when --agent was omitted.
    post_reqs = [req for req in fake.requests if req.method == "POST"]
    assert all(req.url.params.get("agent") == "support" for req in post_reqs)

    # Every non-ceiling term changes the confirmation_id; ceiling alone never does.
    base_scope = SignedIn("https://cloud.example", "org-a", "user-a")
    base_state = CaseReviewState.for_agent(tmp_path, base_scope, "app-a", "app-a")
    base_entry: dict[str, Any] = {
        "agent": "support",
        "start": _START,
        "end": _END,
        "estimate_binding": "cw1-binding-a",
        "confirmed": "20",
        "after_job_id": None,
    }
    base_id = _cloud_case_writes._confirmation_id(base_state, base_entry)
    for ceiling in ("20.00", "30", "6", None):
        assert (
            _cloud_case_writes._confirmation_id(base_state, {**base_entry, "confirmed": ceiling})
            == base_id
        )
    for label, state_override, entry_override in (
        ("api_url", SignedIn("https://other.example", "org-a", "user-a"), {}),
        ("organization_id", SignedIn("https://cloud.example", "org-b", "user-a"), {}),
        ("user_id", SignedIn("https://cloud.example", "org-a", "user-b"), {}),
        ("application_id", None, {}),
        ("agent", None, {"agent": "billing"}),
        ("start", None, {"start": "2026-11-29T09:00:00Z"}),
        ("end", None, {"end": "2026-12-13T09:00:00Z"}),
        ("estimate_binding", None, {"estimate_binding": "cw1-binding-b"}),
        ("after_job_id", None, {"after_job_id": "job-0"}),
    ):
        alt_app = "app-b" if label == "application_id" else "app-a"
        alt_state = CaseReviewState.for_agent(
            tmp_path, state_override or base_scope, alt_app, alt_app
        )
        assert (
            _cloud_case_writes._confirmation_id(alt_state, {**base_entry, **entry_override})
            != base_id
        ), label


def test_writes_list_warns_about_kept_guarded_confirmations(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate()),
            ("POST", _WRITES): lambda _req: (_ for _ in ()).throw(httpx.ReadTimeout("timed out")),
        }
    )
    code_lost, lost_out = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)
    assert code_lost == 2
    assert "will not send a new purchase automatically" in lost_out["error"]["message"]
    assert "looks it up with Cayu Cloud first (without buying)" in lost_out["error"]["message"]
    code, _out, err = _text(["writes", "list", "--application", "example-agent"], capsys)
    assert code == 0
    assert "Kept guarded confirmation(s):" in err
    assert "will not send a new purchase automatically" in err
    assert "looks it up with Cayu Cloud first (without buying)" in err
    assert "--forget" in err
    assert len(fake.posts()) == 1


def test_write_after_job_help_matches_guarded_and_predecessor_behavior(
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["cloud", "cases", "write", "--help"])
    assert exc.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "starts fresh" not in help_text
    assert "on guarded installs" not in help_text
    assert "without --since/--until, uses that job's exact window" in help_text
    assert "both at a terminal and with --yes" in help_text


@pytest.mark.parametrize("mode", ["yes", "terminal"])
@pytest.mark.parametrize("sequence", ["null_first", "null_second"])
def test_guarded_start_null_stops_before_purchase_in_both_modes_and_keeps_one_job(
    cloud,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    sequence: str,
) -> None:
    """When Cloud cannot check guarded support (`guarded_start: null`) on either the first or
    second estimate, the CLI stops before prompting or buying (exit 2, `case_writes_mode_unknown`),
    never falls back to the ordinary key, and healthy repeats produce only one job."""

    est_true = _guarded_estimate()
    est_null = {**_guarded_estimate(), "guarded_start": None}
    estimates = iter(
        [est_null, est_true] if sequence == "null_first" else [est_true, est_null, est_true]
    )
    receipts: dict[str, dict[str, Any]] = {}
    created_jobs: list[str] = []

    def writes_route(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        cid = body.get("confirmation_id")
        assert isinstance(cid, str), "must never fall back to unguarded purchase"
        if cid in receipts:
            return httpx.Response(
                202,
                json={
                    **_estimate(),
                    "cost": None,
                    "started": False,
                    "replayed": True,
                    "held": False,
                    "job": receipts[cid],
                },
            )
        job = _job(f"job-{len(created_jobs) + 1}", status="succeeded")
        created_jobs.append(job["job_id"])
        receipts[cid] = job
        return httpx.Response(
            202,
            json={**_estimate(), "started": True, "replayed": False, "held": False, "job": job},
        )

    fake = cloud(
        {
            ("GET", _ESTIMATE): lambda _req: httpx.Response(200, json=next(estimates)),
            ("POST", _WRITES): writes_route,
        }
    )
    cmd = [*_WRITE, "--at-most-usd", "20", "--yes"] if mode == "yes" else [*_WRITE]

    def run_once() -> tuple[int, dict[str, Any]]:
        if mode == "terminal":
            _terminal(monkeypatch, "y\n")
        return _json(cmd, capsys)

    if sequence == "null_first":
        code1, out1 = run_once()
        assert code1 == 2
        assert out1["error"]["category"] == "case_writes_mode_unknown"
        assert (
            "couldn't check how this install starts Write cases just now"
            in out1["error"]["message"]
        )
        assert "Nothing was sent" in out1["error"]["message"]
        assert fake.posts() == []
        code2, out2 = run_once()
        assert code2 == 1
        assert out2["started"] is True
        assert created_jobs == ["job-1"]
    else:
        code1, out1 = run_once()
        assert code1 == 1
        assert out1["started"] is True
        code2, out2 = run_once()
        assert code2 == 2
        assert out2["error"]["category"] == "case_writes_mode_unknown"
        assert "Nothing was sent" in out2["error"]["message"]
        assert len(fake.posts()) == 1
        code3, out3 = run_once()
        assert code3 == 1
        assert out3["replayed"] is True
        assert out3["started"] is False
        assert created_jobs == ["job-1"]


@pytest.mark.parametrize("blank_agent", ["", "   "])
@pytest.mark.parametrize("extra_args", [["--at-most-usd", "20", "--yes"], ["--dry-run"]])
def test_blank_agent_option_refused_before_any_request(
    cloud, capsys: pytest.CaptureFixture[str], blank_agent: str, extra_args: list[str]
) -> None:
    fake = cloud({})
    code, output = _json([*_WRITE, "--agent", blank_agent, *extra_args], capsys)
    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    message = output["error"]["message"]
    assert "--agent" in message
    assert "without a name" in message
    assert "leave --agent out" in message
    assert fake.requests == []


@pytest.mark.parametrize("guarded_start", [True, False], ids=["guarded", "unguarded"])
@pytest.mark.parametrize("mode", ["yes", "terminal"])
@pytest.mark.parametrize(
    ("given_agent", "returned_agent"),
    [
        ("close", "audit"),
        ("close", "Close"),
        (" close ", "close"),
        ("close", " close "),
        ("close", ""),
        ("close", "   "),
        ("close", None),
        ("close", ...),
        ("close", 123),
    ],
    ids=[
        "different-name",
        "case-mismatch",
        "padded-cli",
        "padded-estimate",
        "empty-estimate",
        "spaces-estimate",
        "null-estimate",
        "missing-estimate",
        "non-string-estimate",
    ],
)
def test_contradictory_agent_in_estimate_stops_before_prompt_or_post(
    cloud,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    guarded_start: bool,
    mode: str,
    given_agent: str,
    returned_agent: object,
) -> None:
    est = _guarded_estimate(agent="close") if guarded_start else {**_estimate(), "agent": "close"}
    if returned_agent is ...:
        est.pop("agent", None)
    else:
        est["agent"] = returned_agent
    fake = cloud({("GET", _ESTIMATE): httpx.Response(200, json=est), ("POST", _WRITES): _Compass()})
    cmd = [*_WRITE, "--agent", given_agent]
    if mode == "yes":
        cmd += ["--at-most-usd", "20", "--yes"]
    else:
        _terminal(monkeypatch, "y\n")
    code, output = _json(cmd, capsys)
    assert code == 2
    assert output["error"]["category"] == "case_writes_agent_mismatch"
    assert given_agent in output["error"]["message"]
    if isinstance(returned_agent, str) and returned_agent.strip():
        assert returned_agent in output["error"]["message"]
    else:
        assert "no agent" in output["error"]["message"]
    assert "Nothing was started." in output["error"]["message"]
    assert fake.posts() == []


@pytest.mark.parametrize(
    "returned_agent",
    ["audit", "Close", " close ", "", "   ", None, ..., 123],
    ids=[
        "different-name",
        "case-mismatch",
        "padded-estimate",
        "empty-estimate",
        "spaces-estimate",
        "null-estimate",
        "missing-estimate",
        "non-string-estimate",
    ],
)
def test_contradictory_agent_in_unguarded_reprice_stops_before_second_post(
    cloud,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    returned_agent: object,
) -> None:
    _terminal(monkeypatch, "y\ny\n")
    updated = {**_estimate(at_most="10"), "agent": "close"}
    if returned_agent is ...:
        updated.pop("agent", None)
    else:
        updated["agent"] = returned_agent
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(
                200, json={**_estimate(at_most="5"), "agent": "close"}
            ),
            ("POST", _WRITES): _refusal(
                409,
                "case_writes_cost_changed",
                "Spending grew.",
                estimate=updated,
            ),
        }
    )
    code, output = _json([*_WRITE, "--agent", "close"], capsys)
    assert code == 2
    assert output["error"]["category"] == "case_writes_agent_mismatch"
    assert "close" in output["error"]["message"]
    if isinstance(returned_agent, str) and returned_agent.strip():
        assert returned_agent in output["error"]["message"]
    else:
        assert "no agent" in output["error"]["message"]
    assert "Nothing was started." in output["error"]["message"]
    assert len(fake.posts()) == 1


@pytest.mark.parametrize("initial_mode", ["false", "absent"])
@pytest.mark.parametrize(
    "updated_guarded",
    [None, True, "yes", 0],
    ids=["to-null", "to-true", "to-str", "to-int"],
)
@pytest.mark.parametrize("mode", ["terminal", "yes"])
def test_unguarded_reprice_stops_when_start_mode_changes_or_becomes_unknown(
    cloud,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    initial_mode: str,
    updated_guarded: object,
    mode: str,
) -> None:
    initial = _estimate(at_most="5")
    if initial_mode == "false":
        initial["guarded_start"] = False
    updated = {**_estimate(at_most="10"), "guarded_start": updated_guarded}
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=initial),
            ("POST", _WRITES): _refusal(
                409, "case_writes_cost_changed", "Spending grew.", estimate=updated
            ),
        }
    )
    cmd = list(_WRITE)
    if mode == "yes":
        cmd += ["--at-most-usd", "20", "--yes"]
    else:
        _terminal(monkeypatch, "y\ny\n")
    code, output = _json(cmd, capsys)
    assert code == 2
    assert output["error"]["category"] == "case_writes_mode_changed"
    assert (
        "changed or couldn't be checked while the request was being repriced"
        in output["error"]["message"]
    )
    assert "Nothing was started" in output["error"]["message"]
    assert len(fake.posts()) == 1


@pytest.mark.parametrize("updated_mode", ["absent", "false"])
@pytest.mark.parametrize("mode", ["terminal", "yes"])
def test_unguarded_reprice_allows_absent_or_false_guarded_start(
    cloud,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    updated_mode: str,
    mode: str,
) -> None:
    updated = _estimate(at_most="10")
    if updated_mode == "false":
        updated["guarded_start"] = False
    responses = iter(
        [
            _refusal(409, "case_writes_cost_changed", "Spending grew.", estimate=updated),
            httpx.Response(202, json={**_estimate(at_most="10"), "job": _job()}),
        ]
    )
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(
                200, json={**_estimate(at_most="5"), "guarded_start": False}
            ),
            ("POST", _WRITES): lambda _req: next(responses),
        }
    )
    if mode == "yes":
        code, output = _json([*_WRITE, "--at-most-usd", "20", "--yes"], capsys)
        assert code == 2
        assert output["error"]["code"] == "case_writes_cost_changed"
        assert len(fake.posts()) == 1
    else:
        _terminal(monkeypatch, "y\ny\n")
        code, output = _json(_WRITE, capsys)
        assert code == 0
        assert output["started"] is True
        assert len(fake.posts()) == 2


@pytest.mark.parametrize(
    "estimate_payload",
    [{**_estimate(), "guarded_start": False}, _estimate()],
    ids=["explicit-false", "field-absent"],
)
def test_guarded_start_false_or_absent_uses_ordinary_path(
    cloud, capsys: pytest.CaptureFixture[str], estimate_payload: dict[str, Any]
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=estimate_payload),
            ("POST", _WRITES): _Compass(),
        }
    )
    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)
    assert code == 0
    assert output["started"] is True
    assert len(fake.posts()) == 1
    assert "confirmation_id" not in fake.posts()[0]


@pytest.mark.parametrize(
    ("second_guarded", "race_between_estimate_and_post"),
    [
        (False, False),
        (None, False),
        (False, True),
        (None, True),
    ],
    ids=[
        "kept-guarded-blocks-false-pre-estimate",
        "kept-guarded-blocks-null-pre-estimate",
        "kept-guarded-race-blocks-false-before-ordinary-post",
        "kept-guarded-race-blocks-null-before-ordinary-post",
    ],
)
@pytest.mark.parametrize(
    "older_server",
    ["extra_forbid_422", "older_compass_gate"],
    ids=["pre-guard-cloud-422", "older-compass-gate-refusal"],
)
def test_kept_guarded_entry_never_allows_ordinary_purchase_across_flag_flips(
    cloud,
    capsys: pytest.CaptureFixture[str],
    second_guarded: bool | None,
    race_between_estimate_and_post: bool,
    older_server: str,
) -> None:
    signed_in = SignedIn("https://cloud.example", None, None)
    state = CaseReviewState.for_agent(
        cloud_cli._agent_homes_directory(), signed_in, "example-agent", "example-agent"
    )
    guarded_entry = {
        "agent": "support",
        "requested_agent": None,
        "start": _START,
        "end": _END,
        "after_job_id": None,
        "since": None,
        "until": None,
        "confirmed": "10",
        "expires_at": "2099-12-19T09:00:00Z",
        "estimate_binding": "cw1-binding-a",
        "if_running": "return",
        "kept_at": _START,
        "confirmation_id": "11111111-1111-4111-8111-111111111111",
    }
    if not race_between_estimate_and_post:
        state.keep_guarded_write(guarded_entry)

    def estimate_route(_request: httpx.Request) -> httpx.Response:
        if race_between_estimate_and_post:
            state.keep_guarded_write(guarded_entry)
        return httpx.Response(200, json={**_guarded_estimate(), "guarded_start": second_guarded})

    compass = _Compass()

    def writes_route(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if older_server == "extra_forbid_422":
            extra = [
                k for k in ("confirmation_id", "estimate_binding", "resolve_only") if k in body
            ]
            if extra:
                return httpx.Response(
                    422,
                    json={
                        "detail": [
                            {
                                "loc": ["body", field],
                                "msg": "Extra inputs are not permitted",
                                "type": "extra_forbidden",
                            }
                            for field in extra
                        ]
                    },
                )
        elif body.get("resolve_only") is True:
            return _refusal(
                409,
                "case_writes_admission_unavailable",
                "This install cannot check or resolve guarded starts.",
            )
        return compass(request)

    fake = cloud({("GET", _ESTIMATE): estimate_route, ("POST", _WRITES): writes_route})

    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)

    assert code == 2
    assert compass.jobs == {}
    if race_between_estimate_and_post:
        assert fake.posts() == []
        expected_cat = (
            "case_writes_mode_unknown"
            if second_guarded is None
            else "case_writes_unverified_pending"
        )
        assert output["error"]["category"] == expected_cat
    else:
        assert fake.reads(_ESTIMATE) == 0
        assert len(fake.posts()) == 1
        assert fake.posts()[0]["resolve_only"] is True
        assert output["error"]["category"] == "case_writes_outcome_unknown"
    assert len(state.guarded_writes()) == 1


@pytest.mark.parametrize(
    "failure",
    [
        httpx.ReadTimeout("timed out"),
        _refusal(504, "compass_outcome_unknown", "Compass answer lost."),
        _refusal(422, "invalid_request", "Compass version too old."),
        httpx.Response(202, json={**_estimate(), "cost": None, "job": _job()}),
        httpx.Response(202, json={**_estimate(), "held": True, "started": True, "job": _job()}),
        httpx.Response(202, json={**_estimate(), "held": True, "replayed": True, "job": _job()}),
        httpx.Response(
            202, json={**_estimate(), "started": True, "start_unknown": True, "job": _job()}
        ),
        httpx.Response(202, json={**_estimate(), "started": True, "replayed": True, "job": _job()}),
    ],
    ids=[
        "timeout",
        "504-unknown",
        "coded-422",
        "202-missing-disposition",
        "202-held-and-started",
        "202-held-and-replayed",
        "202-started-and-start-unknown",
        "202-started-and-replayed",
    ],
)
def test_guarded_lost_or_coded_422_keeps_in_separate_key_and_stops_safely(
    cloud, capsys: pytest.CaptureFixture[str], failure: Any
) -> None:
    def fail_post(_request: httpx.Request) -> httpx.Response:
        if isinstance(failure, Exception):
            raise failure
        return failure

    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate()),
            ("POST", _WRITES): fail_post,
        }
    )
    command = [*_WRITE, "--at-most-usd", "10", "--yes"]

    code, output = _json(command, capsys)
    assert code == 2
    assert output["error"]["category"] == "case_writes_outcome_unknown"
    signed_in = SignedIn("https://cloud.example", None, None)
    state = CaseReviewState.for_agent(
        cloud_cli._agent_homes_directory(), signed_in, "example-agent", "example-agent"
    )
    raw = json.loads(state.path.read_text(encoding="utf-8"))
    assert "unverified_writes" not in raw
    assert "pending_writes" not in raw
    assert len(raw["pending_guarded_writes"]) == 1
    entry = next(iter(raw["pending_guarded_writes"].values()))
    assert entry["agent"] == "support"
    assert entry["requested_agent"] is None

    # Next write runs resolve_only=True (never a purchase) and keeps on unresolved failure.
    code, output = _json(command, capsys)
    assert code == 2
    assert len(fake.posts()) == 2
    assert fake.posts()[1]["resolve_only"] is True
    assert fake.posts()[1]["confirmation_id"] == entry["confirmation_id"]
    assert fake.posts()[1]["estimate_binding"] == "cw1-binding-a"
    assert len(state.guarded_writes()) == 1
    # --dry-run sends 0 POSTs (not even resolve_only) and dismisses nothing; --forget clears all.
    code, _, err = _text([*_WRITE, "--dry-run"], capsys)
    assert code == 0 and "did not look them up or dismiss them" in err
    assert len(fake.posts()) == 2
    assert len(state.guarded_writes()) == 1
    assert _json([*_WRITE, "--forget"], capsys)[0] == 0
    assert state.guarded_writes() == []


@pytest.mark.parametrize(
    ("first_guarded", "other_map"),
    [(False, "pending_guarded_writes"), (True, "unverified_writes")],
    ids=["unguarded-blocked-by-guarded", "guarded-blocked-by-unguarded"],
)
def test_cross_mode_race_blocks_both_directions_under_lock(
    cloud, capsys: pytest.CaptureFixture[str], first_guarded: bool, other_map: str
) -> None:
    import uuid

    signed_in = SignedIn("https://cloud.example", None, None)
    state = CaseReviewState.for_agent(
        cloud_cli._agent_homes_directory(), signed_in, "example-agent", "example-agent"
    )
    cid = str(uuid.uuid4())

    def estimate_with_interleaved_peer(_request: httpx.Request) -> httpx.Response:
        if other_map == "pending_guarded_writes":
            state.keep_guarded_write(
                {
                    "confirmation_id": cid,
                    "agent": "support",
                    "requested_agent": None,
                    "start": _START,
                    "end": _END,
                    "estimate_binding": "cw1-binding-a",
                    "confirmed": "10",
                    "kept_at": _START,
                }
            )
        else:
            state.keep_unverified_write(
                {"start": _START, "end": _END, "confirmed": "10", "kept_at": _START}
            )
        return httpx.Response(200, json=_guarded_estimate() if first_guarded else _estimate())

    fake = cloud(
        {
            ("GET", _ESTIMATE): estimate_with_interleaved_peer,
            ("POST", _WRITES): _Compass(),
        }
    )

    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)

    assert code == 2
    assert output["error"]["category"] == "case_writes_unverified_pending"
    assert fake.posts() == []
    saved = json.loads(state.path.read_text(encoding="utf-8"))
    assert len(saved[other_map]) == 1
    assert (
        "unverified_writes" if other_map == "pending_guarded_writes" else "pending_guarded_writes"
    ) not in saved


@pytest.mark.parametrize(
    ("first_args", "second_args"),
    [
        ([], []),
        (["--since", "3d"], ["--since", "3d"]),
        ([], ["--agent", "support"]),
        (["--agent", "support"], []),
        (["--agent", "support", "--since", "3d"], ["--since", "3d"]),
        (
            ["--agent", "support", "--since", _START, "--until", _END],
            ["--since", _START, "--until", _END],
        ),
        (["--since", "3d"], ["--since", "72h"]),
        (["--until", "1h"], ["--until", "60m"]),
        (["--since", "3d", "--until", "1h"], ["--since", "72h", "--until", "60m"]),
    ],
    ids=[
        "default-window-overnight",
        "relative-3d",
        "omitted-then-explicit-agent",
        "explicit-then-omitted-agent-default",
        "explicit-then-omitted-agent-relative",
        "explicit-then-omitted-agent-fixed",
        "relative-alias-3d-72h",
        "relative-alias-1h-60m",
        "relative-alias-both-bounds",
    ],
)
def test_guarded_omitted_agent_recovers_finished_job_without_buying_second(
    cloud, capsys: pytest.CaptureFixture[str], first_args: list[str], second_args: list[str]
) -> None:
    finished = _job("job-done", status="succeeded")
    call = [0]

    def writes_route(request: httpx.Request) -> httpx.Response:
        call[0] += 1
        body = json.loads(request.content)
        if call[0] == 1:
            assert body.get("resolve_only") is None
            raise httpx.ReadTimeout("timed out after commit")
        assert body["resolve_only"] is True
        assert request.url.params.get("agent") == "support"
        return httpx.Response(
            202,
            json={
                **_estimate(),
                "cost": None,
                "started": False,
                "replayed": True,
                "held": False,
                "job": finished,
            },
        )

    # Shift the second estimate's window overnight so any accidental re-estimate would buy a new window.
    windows = iter(
        [
            _guarded_estimate(),
            _guarded_estimate(start="2026-11-29T09:00:00Z", end="2026-12-13T09:00:00Z"),
        ]
    )
    fake = cloud(
        {
            ("GET", _ESTIMATE): lambda _req: httpx.Response(200, json=next(windows)),
            ("POST", _WRITES): writes_route,
        }
    )

    assert _json([*_WRITE, *first_args, "--at-most-usd", "10", "--yes"], capsys)[0] == 2
    code, output = _json([*_WRITE, *second_args, "--at-most-usd", "10", "--yes"], capsys)

    # Finished with no cases exits 1 (job outcome), replayed=True, and only 2 POSTs total.
    assert code == 1
    assert output["replayed"] is True
    assert output["started"] is False
    assert "checked_earlier_only" not in output
    assert output["result"]["job"]["job_id"] == "job-done"
    assert output["earlier_requests"][0]["job_id"] == "job-done"
    assert fake.reads(_ESTIMATE) == 1
    assert len(fake.posts()) == 2
    assert fake.posts()[0]["confirmation_id"] == fake.posts()[1]["confirmation_id"]
    assert fake.posts()[1]["resolve_only"] is True


def test_guarded_interactive_ambiguous_retry_returns_recovered_job_without_prompt_or_buy(
    cloud, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    call = [0]

    def writes_route(request: httpx.Request) -> httpx.Response:
        call[0] += 1
        body = json.loads(request.content)
        if call[0] == 1:
            raise httpx.ReadTimeout("timed out after commit")
        assert body["resolve_only"] is True
        return httpx.Response(
            202,
            json={
                **_estimate(),
                "cost": None,
                "started": False,
                "replayed": True,
                "held": False,
                "job": _job("job-1"),
            },
        )

    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate()),
            ("POST", _WRITES): writes_route,
        }
    )
    _terminal(monkeypatch, "y\n")
    assert _text([*_WRITE, "--agent", "support", "--since", "3d"], capsys)[0] == 2

    # Second run at a terminal with omitted --agent and 72h alias: no prompt, no estimate, no buy.
    _terminal(monkeypatch, "y\n")
    code, out, err = _text([*_WRITE, "--since", "72h"], capsys)

    assert code == 0
    assert "checking earlier kept request for window" in err
    assert "This is the job your earlier request started: job job-1" in out
    assert "To write this window again, run" in out
    assert "--after-job job-1" in out
    assert fake.reads(_ESTIMATE) == 1
    assert len(fake.posts()) == 2


@pytest.mark.parametrize(
    ("first_args", "second_args", "first_start", "first_end", "expected_same"),
    [
        ([], [], _START, _END, True),
        (["--since", "3d"], ["--since", "3d"], _START, _END, True),
        ([], ["--agent", "support"], _START, _END, True),
        (["--agent", "support"], [], _START, _END, True),
        (["--agent", "support", "--since", "3d"], ["--since", "3d"], _START, _END, True),
        (["--since", "3d"], ["--since", "72h"], _START, _END, True),
        (["--until", "1h"], ["--until", "60m"], _START, _END, True),
        (
            ["--since", "2026-12-15T06:00:00.123Z", "--until", "2026-12-17T06:00:00.123Z"],
            ["--since", "2026-12-15T06:00:00.123Z", "--until", "2026-12-17T06:00:00.123Z"],
            "2026-12-15T06:00:00Z",
            "2026-12-17T06:00:00Z",
            True,
        ),
        (
            ["--since", "2026-12-15T06:00:00.123Z", "--until", "2026-12-17T06:00:00.123Z"],
            ["--since", "2026-12-15T06:00:00Z", "--until", "2026-12-17T06:00:00Z"],
            "2026-12-15T06:00:00Z",
            "2026-12-17T06:00:00Z",
            True,
        ),
        (
            ["--since", "2026-12-15T06:00:00Z", "--until", "2026-12-17T06:00:00Z"],
            ["--since", "2026-12-15T07:00:00+01:00", "--until", "2026-12-17T01:00:00-05:00"],
            "2026-12-15T06:00:00Z",
            "2026-12-17T06:00:00Z",
            True,
        ),
        (
            ["--since", "2026-12-15T06:00:00Z", "--until", "2026-12-17T06:00:00Z"],
            ["--since", "2026-12-01T00:00:00Z", "--until", "2026-12-10T00:00:00Z"],
            "2026-12-15T06:00:00Z",
            "2026-12-17T06:00:00Z",
            False,
        ),
        (
            ["--agent", "support"],
            ["--agent", "billing"],
            _START,
            _END,
            False,
        ),
        (
            ["--since", "2026-12-15T06:00:00Z", "--until", "2026-12-17T06:00:00Z"],
            [],
            "2026-12-15T06:00:00Z",
            "2026-12-17T06:00:00Z",
            False,
        ),
        (
            [],
            ["--since", "2026-12-01T00:00:00Z", "--until", "2026-12-10T00:00:00Z"],
            _START,
            _END,
            False,
        ),
        (
            ["--since", "3d"],
            ["--since", "2026-12-01T00:00:00Z", "--until", "2026-12-10T00:00:00Z"],
            _START,
            _END,
            False,
        ),
        (
            ["--since", "2026-12-15T06:00:00Z", "--until", "2026-12-17T06:00:00Z"],
            ["--since", "3d"],
            "2026-12-15T06:00:00Z",
            "2026-12-17T06:00:00Z",
            False,
        ),
        (
            ["--since", "3d"],
            ["--since", "7d"],
            _START,
            _END,
            False,
        ),
        (
            [],
            ["--after-job", "job-1"],
            _START,
            _END,
            False,
        ),
    ],
    ids=[
        "same-default",
        "same-relative",
        "omitted-to-explicit-agent",
        "explicit-to-omitted-agent-default",
        "explicit-to-omitted-agent-relative",
        "relative-alias-3d-72h",
        "relative-alias-1h-60m",
        "milliseconds-identical",
        "milliseconds-to-whole-seconds",
        "timezone-equivalent",
        "different-fixed-window",
        "different-agent",
        "fixed-to-default",
        "default-to-fixed",
        "relative-to-fixed",
        "fixed-to-relative",
        "relative-3d-to-7d",
        "after-job-added",
    ],
)
def test_guarded_recovery_never_purchases_in_same_run(
    cloud,
    capsys: pytest.CaptureFixture[str],
    first_args: list[str],
    second_args: list[str],
    first_start: str,
    first_end: str,
    expected_same: bool,
) -> None:
    # Earlier job finished as failed (exit 1 if adopted, HELD_EXIT when not adopted).
    earlier_job = _job("job-1", status="failed")
    call = [0]

    def writes_route(request: httpx.Request) -> httpx.Response:
        call[0] += 1
        body = json.loads(request.content)
        if call[0] == 1:
            assert body.get("resolve_only") is None
            raise httpx.ReadTimeout("timed out after commit")
        assert body["resolve_only"] is True
        return httpx.Response(
            202,
            json={
                **_estimate(start=first_start, end=first_end),
                "cost": None,
                "started": False,
                "replayed": True,
                "held": False,
                "job": earlier_job,
            },
        )

    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(
                200, json=_guarded_estimate(start=first_start, end=first_end)
            ),
            ("POST", _WRITES): writes_route,
        }
    )

    assert _json([*_WRITE, *first_args, "--at-most-usd", "20", "--yes"], capsys)[0] == 2
    code, output = _json([*_WRITE, *second_args, "--at-most-usd", "20", "--yes"], capsys)

    # Zero purchase POSTs during the recovery run for every pair: only 1 resolve_only POST.
    recovery_posts = fake.posts()[1:]
    assert len(recovery_posts) == 1
    assert recovery_posts[0]["resolve_only"] is True
    assert sum(1 for post in recovery_posts if post.get("resolve_only") is not True) == 0
    assert fake.reads(_ESTIMATE) == 1
    assert output["started"] is False
    assert [item["job_id"] for item in output["earlier_requests"]] == ["job-1"]
    if expected_same:
        assert "checked_earlier_only" not in output
        assert output["replayed"] is True
        assert output["result"]["job"]["job_id"] == "job-1"
        assert code == 1
    else:
        assert code == _cloud_case_writes.HELD_EXIT == 3
        assert output["checked_earlier_only"] is True
        assert output["replayed"] is False
        assert output["held"] is False
        assert output["start_unknown"] is False
        assert output["result"] == {}
        assert "outcome" not in output
        assert "follow_command" not in output
        assert "again_command" not in output
        earlier_item = output["earlier_requests"][0]
        assert earlier_item["job"]["job_id"] == "job-1"
        assert earlier_item["outcome"] == "failed"
        assert "job-1" in earlier_item["follow_command"]
        assert "--after-job job-1" in earlier_item["again_command"]


def test_same_bound_matches_only_when_asked_the_same_way() -> None:
    """Two bounds match only if asked the same way: both omitted, both equal durations in common
    units, or both fixed instants equal floored to UTC whole seconds."""

    import argparse

    instant = "2026-12-15T06:00:00Z"
    forms = {
        "omitted": (None, None, None),
        "duration": ("3d", None, "72h"),
        "fixed": (
            "2026-12-15T06:00:00.456Z",
            "2026-12-15T06:00:00.456Z",
            "2026-12-15T08:00:00+02:00",
        ),
    }
    for given_kind, (given, parsed, _asked_alt) in forms.items():
        for asked_kind, (_g, _p, asked) in forms.items():
            expected = given_kind == asked_kind
            assert _cloud_case_writes._same_bound(given, parsed, asked, instant) is expected, (
                given_kind,
                asked_kind,
            )

    # Also verify each bound independently through _same_request (for both --since and --until).
    kept_base = {
        "agent": "support",
        "start": "2026-12-15T06:00:00Z",
        "end": "2026-12-17T06:00:00Z",
        "after_job_id": None,
    }
    since_forms = {
        "omitted": (None, None),
        "duration": ("3d", "72h"),
        "fixed": ("2026-12-15T06:00:00Z", "2026-12-15T06:00:00.999Z"),
    }
    until_forms = {
        "omitted": (None, None),
        "duration": ("1h", "60m"),
        "fixed": ("2026-12-17T06:00:00Z", "2026-12-17T06:00:00.123Z"),
    }
    for given_kind, (given_since, _) in since_forms.items():
        for asked_kind, (_, asked_since) in since_forms.items():
            args = argparse.Namespace(
                agent="support", since=given_since, until=None, after_job=None
            )
            kept = {**kept_base, "since": asked_since, "until": None}
            start = given_since if given_kind == "fixed" else None
            assert _cloud_case_writes._same_request(args, kept, start=start, end=None) is (
                given_kind == asked_kind
            ), ("since", given_kind, asked_kind)
    for given_kind, (given_until, _) in until_forms.items():
        for asked_kind, (_, asked_until) in until_forms.items():
            args = argparse.Namespace(
                agent="support", since=None, until=given_until, after_job=None
            )
            kept = {**kept_base, "since": None, "until": asked_until}
            end = given_until if given_kind == "fixed" else None
            assert _cloud_case_writes._same_request(args, kept, start=None, end=end) is (
                given_kind == asked_kind
            ), ("until", given_kind, asked_kind)


def test_guarded_recovery_default_window_then_copied_fixed_since_exits_3_without_polling(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    """After a lost default-window request, copying its start into --since with --until open
    must report checked_earlier_only (exit 3), never poll --wait, and never purchase."""

    created_jobs: list[str] = []
    polls = [0]

    def writes_route(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body.get("resolve_only") is True:
            return httpx.Response(
                202,
                json={
                    **_estimate(),
                    "cost": None,
                    "started": False,
                    "replayed": True,
                    "held": False,
                    "job": _job("job-1", status="running"),
                },
            )
        created_jobs.append("job-1")
        raise httpx.ReadTimeout("lost reply")

    def read_job(_request: httpx.Request) -> httpx.Response:
        polls[0] += 1
        return httpx.Response(200, json={"job": _job("job-1", status="succeeded")})

    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate()),
            ("POST", _WRITES): writes_route,
            ("GET", f"{_WRITES}/job-1"): read_job,
        }
    )

    assert _json([*_WRITE, "--at-most-usd", "20", "--yes"], capsys)[0] == 2
    code, output = _json(
        [*_WRITE, "--since", _START, "--at-most-usd", "20", "--yes", "--wait"], capsys
    )

    assert code == _cloud_case_writes.HELD_EXIT == 3
    assert output["checked_earlier_only"] is True
    assert output["replayed"] is False
    assert output["started"] is False
    assert output["result"] == {}
    assert polls[0] == 0
    assert created_jobs == ["job-1"]
    assert len(fake.posts()) == 2
    assert fake.posts()[1]["resolve_only"] is True


@pytest.mark.parametrize("after_lookup", ["prune_receipt", "unguarded_rollback"])
def test_guarded_millisecond_recovery_never_buys_after_prune_or_rollback(
    cloud, capsys: pytest.CaptureFixture[str], after_lookup: str
) -> None:
    """Repeating an identical millisecond-bounded --yes after losing the reply recovers job 1
    and sends zero purchase POSTs even if Compass prunes the receipt or rolls back to unguarded
    starts immediately after the lookup."""

    start_ms, end_ms = "2026-12-15T06:00:00.123Z", "2026-12-17T06:00:00.123Z"
    start_s, end_s = "2026-12-15T06:00:00Z", "2026-12-17T06:00:00Z"
    created_jobs: list[str] = []
    receipt_present = [False]
    unguarded = [False]

    def estimate_route(_request: httpx.Request) -> httpx.Response:
        est = _guarded_estimate(start=start_s, end=end_s)
        if unguarded[0]:
            est["guarded_start"] = False
        return httpx.Response(200, json=est)

    def writes_route(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        if body.get("resolve_only") is True:
            assert receipt_present[0]
            if after_lookup == "prune_receipt":
                receipt_present[0] = False
            else:
                unguarded[0] = True
            return httpx.Response(
                202,
                json={
                    **_estimate(start=start_s, end=end_s),
                    "cost": None,
                    "started": False,
                    "replayed": True,
                    "held": False,
                    "job": _job("job-1", status="succeeded"),
                },
            )
        job_id = f"job-{len(created_jobs) + 1}"
        created_jobs.append(job_id)
        if len(created_jobs) == 1:
            receipt_present[0] = True
            raise httpx.ReadTimeout("timed out after commit")
        return httpx.Response(
            202,
            json={
                **_estimate(start=start_s, end=end_s),
                "started": True,
                "replayed": False,
                "held": False,
                "job": _job(job_id),
            },
        )

    fake = cloud({("GET", _ESTIMATE): estimate_route, ("POST", _WRITES): writes_route})
    cmd = [*_WRITE, "--since", start_ms, "--until", end_ms, "--at-most-usd", "20", "--yes"]

    assert _json(cmd, capsys)[0] == 2
    code, output = _json(cmd, capsys)

    assert code == 1
    assert output["replayed"] is True
    assert output["started"] is False
    assert "checked_earlier_only" not in output
    assert output["result"]["job"]["job_id"] == "job-1"
    assert created_jobs == ["job-1"]
    assert len(fake.posts()) == 2
    assert fake.posts()[1]["resolve_only"] is True
    assert fake.reads(_ESTIMATE) == 1


@pytest.mark.parametrize(
    ("first_args", "second_args", "first_start", "first_end", "second_estimate"),
    [
        (
            ["--since", "2026-12-15T00:00:00Z", "--until", "2026-12-17T00:00:00Z"],
            [],
            "2026-12-15T00:00:00Z",
            "2026-12-17T00:00:00Z",
            _guarded_estimate(start="2026-12-18T00:00:00Z", end="2026-12-20T00:00:00Z"),
        ),
        (
            [],
            ["--since", "2026-12-01T00:00:00Z", "--until", "2026-12-10T00:00:00Z"],
            _START,
            _END,
            _guarded_estimate(start="2026-12-01T00:00:00Z", end="2026-12-10T00:00:00Z"),
        ),
        (
            [],
            ["--after-job", "job-old"],
            _START,
            _END,
            _guarded_estimate(),
        ),
        (
            ["--agent", "support"],
            ["--agent", "billing"],
            _START,
            _END,
            _guarded_estimate(agent="billing"),
        ),
    ],
    ids=[
        "fixed-to-default",
        "explicit-different-fixed-window",
        "new-after-job",
        "explicit-different-agent",
    ],
)
def test_guarded_earlier_other_request_stops_without_buying_and_rerun_starts_new_job(
    cloud,
    capsys: pytest.CaptureFixture[str],
    first_args: list[str],
    second_args: list[str],
    first_start: str,
    first_end: str,
    second_estimate: dict[str, Any],
) -> None:
    # Earlier job is still running (or failed): run 2 must not poll it and must not buy.
    historical = _job("job-old", status="queued")
    job_reads = [0]
    call = [0]

    def writes_route(request: httpx.Request) -> httpx.Response:
        call[0] += 1
        body = json.loads(request.content)
        if call[0] == 1:
            raise httpx.ReadTimeout("timed out after commit")
        if call[0] == 2:
            assert body["resolve_only"] is True
            return httpx.Response(
                202,
                json={
                    **_estimate(start=first_start, end=first_end),
                    "cost": None,
                    "started": False,
                    "replayed": True,
                    "held": False,
                    "job": historical,
                },
            )
        assert body.get("resolve_only") is None
        return httpx.Response(
            202,
            json={
                **second_estimate,
                "started": True,
                "replayed": False,
                "held": False,
                "job": _job("job-new"),
            },
        )

    def read_job(_request: httpx.Request) -> httpx.Response:
        job_reads[0] += 1
        return httpx.Response(
            200,
            json={
                "application_id": "example-agent",
                "agent": "support",
                "job": _job("job-old", status="succeeded"),
            },
        )

    estimates = iter([_guarded_estimate(start=first_start, end=first_end), second_estimate])
    fake = cloud(
        {
            ("GET", _ESTIMATE): lambda _req: httpx.Response(200, json=next(estimates)),
            ("POST", _WRITES): writes_route,
            ("GET", f"{_WRITES}/job-old"): read_job,
        }
    )

    assert _json([*_WRITE, *first_args, "--at-most-usd", "10", "--yes"], capsys)[0] == 2

    # Run 2 (even with --wait): settles earlier kept request ahead of predecessor read/estimate,
    # does NOT poll, does NOT render --dry-run, exits 3, and does NOT buy.
    code, out, err = _text(
        [*_WRITE, *second_args, "--at-most-usd", "10", "--yes", "--wait"], capsys
    )
    assert code == _cloud_case_writes.HELD_EXIT == 3
    assert "checking earlier kept request for window" in err
    assert "An earlier kept request for" in out
    assert "was still open; it started job job-old" in out
    assert "Your new request was NOT started." in out
    assert "Run the command again to start it" in out
    assert "Case-writing job job-old:" in out
    assert "Follow it with" in out
    assert "--dry-run" not in out
    assert job_reads[0] == 0
    assert fake.reads(_ESTIMATE) == 1
    assert len(fake.posts()) == 2
    assert fake.posts()[1]["resolve_only"] is True

    # Run 3: kept confirmation is now settled, so the new request estimates and starts cleanly.
    code3, output3 = _json([*_WRITE, *second_args, "--at-most-usd", "10", "--yes"], capsys)
    assert code3 == 0
    assert output3["started"] is True
    assert output3["result"]["job"]["job_id"] == "job-new"
    assert fake.reads(_ESTIMATE) == 2
    assert len(fake.posts()) == 3


@pytest.mark.parametrize(
    ("response", "expected_snippet"),
    [
        (
            _refusal(
                409,
                "case_writes_recovery_unresolved",
                "Compass has no answer for this request.",
                reason="request_not_held",
            ),
            "Compass has no answer for this request.",
        ),
        (
            _refusal(
                409,
                "case_writes_recovery_unresolved",
                "Compass couldn't verify its job.",
                reason="request_unresolved",
            ),
            "Compass couldn't verify its job.",
        ),
        (
            _refusal(
                409,
                "case_writes_recovery_unresolved",
                "Predecessor could not be verified.",
                reason="predecessor_unverified",
            ),
            "Never drop or replace --after-job.",
        ),
        (
            _refusal(
                409,
                "case_writes_recovery_unresolved",
                "Need ID.",
                reason="confirmation_required",
            ),
            "Need ID.",
        ),
        (
            _refusal(
                409,
                "case_writes_recovery_unresolved",
                "Key reused.",
                reason="idempotency_key_reused",
            ),
            "Key reused.",
        ),
        (_refusal(409, "case_writes_target_mismatch", "Target changed."), "Target changed."),
        (
            _refusal(409, "case_writes_enrollment_changed", "Enrollment changed."),
            "Enrollment changed.",
        ),
        (
            _refusal(409, "case_writes_admission_unavailable", "Admission down."),
            "Admission down.",
        ),
        (_refusal(422, "invalid_request", "Compass too old."), "Compass too old."),
        (_refusal(503, "case_writes_running_unknown", "Compass refused."), "Compass refused."),
        (_refusal(504, "compass_outcome_unknown", "Contradiction."), "Contradiction."),
        (_refusal(403, "person_required", "Only a person."), "person_required"),
        (httpx.Response(404, json={"detail": "Not Found"}), "HTTP 404"),
        (
            httpx.Response(
                202,
                json={
                    **_estimate(),
                    "cost": None,
                    "started": False,
                    "replayed": False,
                    "held": True,
                    "job": _job("job-other"),
                },
            ),
            "without a verified replay",
        ),
        (
            httpx.Response(
                202,
                json={
                    **_estimate(),
                    "cost": None,
                    "started": True,
                    "replayed": False,
                    "held": False,
                    "job": _job("job-started-on-lookup"),
                },
            ),
            "without a verified replay",
        ),
        (
            httpx.Response(
                202,
                json={
                    **_estimate(),
                    "cost": None,
                    "started": False,
                    "replayed": False,
                    "held": False,
                    "start_unknown": True,
                    "job": _job("job-unknown-on-lookup"),
                },
            ),
            "without a verified replay",
        ),
        (
            httpx.Response(
                202,
                json={
                    **_estimate(),
                    "cost": None,
                    "started": True,
                    "replayed": True,
                    "held": False,
                    "job": _job("job-conflict"),
                },
            ),
            "ambiguous start disposition",
        ),
    ],
    ids=[
        "request_not_held",
        "request_unresolved",
        "predecessor_unverified",
        "confirmation_required",
        "idempotency_key_reused",
        "target_mismatch",
        "enrollment_changed",
        "admission_unavailable",
        "coded_422",
        "running_unknown",
        "contradiction_504",
        "forbidden_403",
        "missing_route_404",
        "non_replay_held_202",
        "non_replay_started_202",
        "non_replay_start_unknown_202",
        "replayed_and_started_202",
    ],
)
def test_guarded_resolve_only_unresolved_answers_keep_and_never_buy(
    cloud, capsys: pytest.CaptureFixture[str], response: httpx.Response, expected_snippet: str
) -> None:
    call = [0]

    def writes_route(_request: httpx.Request) -> httpx.Response:
        call[0] += 1
        if call[0] == 1:
            raise httpx.ReadTimeout("timed out")
        return response

    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate()),
            ("GET", f"{_WRITES}/job-0"): httpx.Response(
                200,
                json={
                    "application_id": "example-agent",
                    "agent": "support",
                    "job": _job("job-0", status="succeeded"),
                },
            ),
            ("POST", _WRITES): writes_route,
        }
    )
    command = [*_WRITE, "--after-job", "job-0", "--at-most-usd", "10", "--yes"]
    assert _json(command, capsys)[0] == 2

    code, output = _json(command, capsys)

    assert code == 2
    assert output["error"]["category"] == "case_writes_outcome_unknown"
    assert expected_snippet in output["error"]["message"]
    assert "The job may still start or may already have run" in output["error"]["message"]
    assert "nothing was started" not in output["error"]["message"].lower()
    # Recovery runs ahead of predecessor reads: job-0 was read only during run 1, not run 2.
    assert fake.reads(f"{_WRITES}/job-0") == 1
    assert len(fake.posts()) == 2
    assert fake.posts()[1]["resolve_only"] is True
    assert fake.posts()[1]["after_job_id"] == "job-0"
    assert fake.posts()[1]["confirmation_id"] == fake.posts()[0]["confirmation_id"]
    signed_in = SignedIn("https://cloud.example", None, None)
    state = CaseReviewState.for_agent(
        cloud_cli._agent_homes_directory(), signed_in, "example-agent", "example-agent"
    )
    assert len(state.guarded_writes()) == 1


def test_guarded_enrollment_changed_allows_recheck_and_recovers(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    call = [0]

    def writes_route(request: httpx.Request) -> httpx.Response:
        call[0] += 1
        if call[0] == 1:
            raise httpx.ReadTimeout("timed out")
        body = json.loads(request.content)
        assert body["resolve_only"] is True
        if call[0] == 2:
            return _refusal(409, "case_writes_enrollment_changed", "Missing incarnation.")
        return httpx.Response(
            202,
            json={
                **_estimate(),
                "cost": None,
                "started": False,
                "replayed": True,
                "held": False,
                "job": _job("job-1"),
            },
        )

    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate()),
            ("POST", _WRITES): writes_route,
        }
    )
    command = [*_WRITE, "--at-most-usd", "10", "--yes"]
    assert _json(command, capsys)[0] == 2
    assert _json(command, capsys)[0] == 2
    code, output = _json(command, capsys)

    assert code == 0
    assert output["replayed"] is True
    assert output["result"]["job"]["job_id"] == "job-1"
    assert len(fake.posts()) == 3
    assert fake.posts()[1]["resolve_only"] is True
    assert fake.posts()[2]["resolve_only"] is True


def test_guarded_resolve_only_post_reply_state_error_still_returns_job(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    call = [0]

    def writes_route(_request: httpx.Request) -> httpx.Response:
        call[0] += 1
        if call[0] == 1:
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(
            202,
            json={
                **_estimate(),
                "cost": None,
                "started": False,
                "replayed": True,
                "held": False,
                "job": _job("job-recovered"),
            },
        )

    cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate()),
            ("POST", _WRITES): writes_route,
        }
    )
    command = [*_WRITE, "--at-most-usd", "10", "--yes"]
    assert _json(command, capsys)[0] == 2

    def fail_drop(self: CaseReviewState, confirmation_id: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(CaseReviewState, "drop_guarded_write", fail_drop)
    code, out, err = _text(command, capsys)

    assert code == 0
    assert "job-recovered" in out
    assert "couldn't update its kept state" in err
    assert "the job stands" in err
    assert "--forget" not in err
    assert "nothing was sent" not in (out + err).lower()


def test_guarded_resolve_only_refuses_401_resend_when_login_changes(
    cloud, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace

    from cayu.cli._cloud_api import CloudLogin

    store = CloudAuthStore(tmp_path / "auth.json")
    creds = CloudAuthCredentials(
        api_url="https://cloud.example",
        access_token="tok-1",
        refresh_token="ref-1",
        expires_at=4102444800,
        user_id="user-a",
        organization_id="org-a",
        workos_api_hostname="api.workos.example",
        workos_client_id="client_test",
    )
    store.save(creds)
    call = [0]

    def writes_route(_request: httpx.Request) -> httpx.Response:
        call[0] += 1
        if call[0] == 1:
            raise httpx.ReadTimeout("timed out")
        return _refusal(401, "unauthorized", "Expired.")

    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate()),
            ("POST", _WRITES): writes_route,
        }
    )

    def refresh_to_other_user(_rejected: str) -> str:
        store.save(replace(creds, access_token="tok-2", user_id="user-b"))
        return "tok-2"

    login = CloudLogin(path=store.path, user_id="user-a", organization_id="org-a")
    sign_in = cloud_cli._SignIn(api_url="https://cloud.example", api_key="tok-1", login=store)
    monkeypatch.setattr(cloud_cli, "_cloud_sign_in", lambda *_args, **_kw: sign_in)
    monkeypatch.setattr(
        cloud_cli,
        "_cloud_client",
        lambda *_args, **_kw: CloudApiClient(
            "https://cloud.example",
            api_key="tok-1",
            login=login,
            rejected_api_key_provider=refresh_to_other_user,
        ),
    )
    command = [*_WRITE, "--at-most-usd", "10", "--yes"]
    assert _json(command, capsys)[0] == 2

    code, output = _json(command, capsys)

    assert code == 2
    assert output["error"]["category"] == "case_writes_outcome_unknown"
    assert len(fake.posts()) == 2
    assert fake.posts()[1]["resolve_only"] is True
    signed_in = SignedIn("https://cloud.example", "org-a", "user-a")
    state = CaseReviewState.for_agent(
        cloud_cli._agent_homes_directory(), signed_in, "example-agent", "example-agent"
    )
    assert len(state.guarded_writes()) == 1


def test_guarded_null_map_and_unknown_key_fail_closed_and_guarded_writes_migrates_legacy(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate()),
            ("POST", _WRITES): _Compass(),
        }
    )
    signed_in = SignedIn("https://cloud.example", None, None)
    state = CaseReviewState.for_agent(
        cloud_cli._agent_homes_directory(), signed_in, "example-agent", "example-agent"
    )
    state.path.parent.mkdir(parents=True, exist_ok=True)
    scope = dict(state.scope or {})
    for bad in (
        {"scope": scope, "pending_guarded_writes": None},
        {"scope": scope, "future_writes": {"k": {"start": _START, "end": _END}}},
    ):
        state.path.write_text(json.dumps(bad), encoding="utf-8")
        code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)
        assert code == 2
        assert output["error"]["category"] == "case_review_state_unreadable"
    assert fake.posts() == []

    # guarded_writes() migrates legacy pending_writes on disk under lock.
    state.path.write_text(
        json.dumps(
            {
                "scope": scope,
                "pending_writes": {"k1": {"start": _START, "end": _END, "confirmed": "10"}},
            }
        ),
        encoding="utf-8",
    )
    assert state.guarded_writes() == []
    saved = json.loads(state.path.read_text(encoding="utf-8"))
    assert "pending_writes" not in saved
    assert len(saved["unverified_writes"]) == 1


@pytest.mark.parametrize(
    "refusal_code",
    ["case_writes_cost_changed", "case_writes_target_mismatch"],
)
def test_guarded_reprice_and_target_mismatch_never_downgrade_to_unguarded(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, refusal_code: str
) -> None:
    import uuid

    # Cloud's refusal estimate omits guarded_start by contract; CLI must stay guarded and
    # require estimate_binding + matching agent + window, minting a new UUID4 confirmation_id.
    updated_estimate = {
        **_estimate(at_most_usd="8.00"),
        "agent": "support",
        "estimate_binding": "cw1-binding-b",
    }
    responses = iter(
        [
            _refusal(409, refusal_code, "Selection changed.", estimate=updated_estimate),
            httpx.Response(
                202, json={**_estimate(), "started": True, "held": False, "job": _job()}
            ),
        ]
    )
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate()),
            ("POST", _WRITES): lambda _req: next(responses),
        }
    )
    _terminal(monkeypatch, "y\ny\n")

    code, output = _json(_WRITE, capsys)

    assert code == 0
    assert output["started"] is True
    posts = fake.posts()
    assert len(posts) == 2
    assert posts[0]["if_running"] == "return"
    assert posts[1]["if_running"] == "return"
    assert posts[0]["estimate_binding"] == "cw1-binding-a"
    assert posts[1]["estimate_binding"] == "cw1-binding-b"
    assert posts[1]["confirmed_at_most_usd"] == "8"
    assert posts[0]["confirmation_id"] != posts[1]["confirmation_id"]
    assert uuid.UUID(posts[1]["confirmation_id"]).version == 4
    post_reqs = [req for req in fake.requests if req.method == "POST"]
    assert [req.url.params.get("agent") for req in post_reqs] == ["support", "support"]


@pytest.mark.parametrize("guarded_start", [True, False], ids=["guarded", "unguarded"])
@pytest.mark.parametrize("agent_source", ["omitted", "after_job"])
def test_reprice_stops_when_updated_estimate_changes_pinned_agent_or_window(
    cloud,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    guarded_start: bool,
    agent_source: str,
) -> None:
    """Every reprice (guarded or unguarded, terminal or --yes, agent omitted or pinned via
    --after-job) must match the exact agent and window pinned from the first estimate; any
    mismatch stops before prompting with zero further POSTs while unchanged terms still reprice."""

    pred_start, pred_end = "2026-12-01T00:00:00Z", "2026-12-03T00:00:00Z"
    pinned_agent = "close" if agent_source == "after_job" else "support"
    base_est = (
        _guarded_estimate(at_most_usd="5", agent=pinned_agent, start=pred_start, end=pred_end)
        if guarded_start
        else {
            **_estimate(at_most="5", start=pred_start, end=pred_end),
            "agent": pinned_agent,
            "guarded_start": False,
        }
    )
    pred_job = _job("job-pred", status="succeeded", window={"start": pred_start, "end": pred_end})
    base_cmd = [*_WRITE, *(["--after-job", "job-pred"] if agent_source == "after_job" else [])]

    def make_updated(kind: str) -> dict[str, Any]:
        upd = (
            _guarded_estimate(
                at_most_usd="8",
                agent=pinned_agent,
                start=pred_start,
                end=pred_end,
                binding="cw1-binding-b",
            )
            if guarded_start
            else {**_estimate(at_most="8", start=pred_start, end=pred_end), "agent": pinned_agent}
        )
        upd.pop("guarded_start", None)
        if kind == "changed_agent":
            upd["agent"] = "billing"
        elif kind == "changed_start":
            upd["window"] = {"start": "2026-11-20T00:00:00Z", "end": pred_end}
        elif kind == "changed_end":
            upd["window"] = {"start": pred_start, "end": "2026-12-05T00:00:00Z"}
        elif kind == "unreadable_window":
            upd["window"] = {"start": "not-a-date", "end": pred_end}
        return upd

    expected_category = (
        "after_job_estimate_mismatch"
        if agent_source == "after_job"
        else "case_writes_reprice_mismatch"
    )
    routes: dict[tuple[str, str], Any] = {
        ("GET", f"{_WRITES}/job-pred"): httpx.Response(
            200, json={"application_id": "example-agent", "agent": "close", "job": pred_job}
        ),
        ("GET", _ESTIMATE): httpx.Response(200, json=base_est),
        ("POST", _WRITES): _Compass(),
    }
    fake = cloud(routes)

    for kind in ("changed_agent", "changed_start", "changed_end", "unreadable_window"):
        for mode in ("terminal", "yes"):
            before_posts = len(fake.posts())
            fake.routes[("POST", _WRITES)] = _refusal(
                409, "case_writes_cost_changed", "Cost grew.", estimate=make_updated(kind)
            )
            cmd = [*base_cmd, "--at-most-usd", "20", "--yes"] if mode == "yes" else list(base_cmd)
            if mode == "terminal":
                _terminal(monkeypatch, "y\ny\n")
            code, output = _json(cmd, capsys)
            assert code == 2, (kind, mode)
            assert output["error"]["category"] == expected_category, (kind, mode)
            msg = output["error"]["message"]
            assert "something else than was asked" in msg, (kind, mode)
            assert "Nothing was started" in msg, (kind, mode)
            assert pinned_agent in msg, (kind, mode)
            if kind == "changed_agent":
                assert "billing" in msg
            elif kind == "changed_start":
                assert "2026-11-20 00:00:00Z" in msg
            elif kind == "changed_end":
                assert "2026-12-05 00:00:00Z" in msg
            else:
                assert "unreadable window" in msg
            assert len(fake.posts()) - before_posts == 1, (kind, mode)

    # Unchanged terms still reprice cleanly at a terminal and stop with Cloud's refusal on --yes.
    for mode in ("terminal", "yes"):
        before_posts = len(fake.posts())
        reprice_answers = iter(
            [
                _refusal(
                    409,
                    "case_writes_cost_changed",
                    "Cost grew.",
                    estimate=make_updated("unchanged"),
                ),
                httpx.Response(
                    202,
                    json={
                        **_estimate(start=pred_start, end=pred_end),
                        "agent": pinned_agent,
                        "started": True,
                        "held": False,
                        "job": _job("job-ok", window={"start": pred_start, "end": pred_end}),
                    },
                ),
            ]
        )
        fake.routes[("POST", _WRITES)] = lambda _req, it=reprice_answers: next(it)
        if mode == "yes":
            code, output = _json([*base_cmd, "--at-most-usd", "20", "--yes"], capsys)
            assert code == 2
            assert output["error"]["code"] == "case_writes_cost_changed"
            assert len(fake.posts()) - before_posts == 1
        else:
            _terminal(monkeypatch, "y\ny\n")
            code, output = _json(base_cmd, capsys)
            assert code == 0
            assert output["started"] is True
            assert len(fake.posts()) - before_posts == 2


def test_guarded_reprice_stops_with_yes_and_rejects_missing_binding(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    updated_no_binding = {**_estimate(at_most_usd="8.00"), "agent": "support"}
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate()),
            ("POST", _WRITES): _refusal(
                409, "case_writes_target_mismatch", "Target changed.", estimate=updated_no_binding
            ),
        }
    )

    # With --yes, drops the refused entry and stops immediately with 1 POST.
    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)
    assert code == 2
    assert output["error"]["code"] == "case_writes_target_mismatch"
    assert len(fake.posts()) == 1

    # Interactively, missing estimate_binding on the updated estimate refuses BEFORE asking a
    # second time (only one "y\n" supplied; a second prompt would fail with not_confirmed).
    _terminal(monkeypatch, "y\n")
    code, output = _json(_WRITE, capsys)
    assert code == 2
    assert output["error"]["category"] == "api_response_invalid"
    assert len(fake.posts()) == 2


def test_guarded_repeated_target_mismatch_stops_after_three_prompts_and_names_target(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    same_cost_new_target = {
        **_estimate(at_most_usd="20.00"),
        "agent": "support",
        "estimate_binding": "cw1-binding-b",
    }
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate(at_most_usd="20.00")),
            ("POST", _WRITES): _refusal(
                409,
                "case_writes_target_mismatch",
                "Selection changed.",
                estimate=same_cost_new_target,
            ),
        }
    )
    # Exactly three confirmations for three POST attempts; no unused fourth prompt.
    _terminal(monkeypatch, "y\ny\ny\n")

    code, out, err = _text(_WRITE, capsys)

    assert code == 2
    assert out == ""
    assert err.count("[y/N]") == 3
    assert "target kept changing" in err
    assert "spend kept growing" not in err
    assert len(fake.posts()) == 3


@pytest.mark.parametrize("code_name", ["case_writes_cost_changed", "case_writes_target_mismatch"])
@pytest.mark.parametrize(
    "returned_agent",
    ["audit", "Close", " close ", "", "   ", None, ..., 123],
    ids=[
        "different-name",
        "case-mismatch",
        "padded-estimate",
        "empty-estimate",
        "spaces-estimate",
        "null-estimate",
        "missing-estimate",
        "non-string-estimate",
    ],
)
def test_contradictory_agent_in_guarded_reprice_stops_before_second_post(
    cloud,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    code_name: str,
    returned_agent: object,
) -> None:
    _terminal(monkeypatch, "y\ny\n")
    updated = _guarded_estimate(at_most_usd="10", agent="close", binding="bind-2")
    if returned_agent is ...:
        updated.pop("agent", None)
    else:
        updated["agent"] = returned_agent
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(
                200, json=_guarded_estimate(at_most_usd="5", agent="close", binding="bind-1")
            ),
            ("POST", _WRITES): _refusal(
                409,
                code_name,
                "Updated estimate.",
                estimate=updated,
            ),
        }
    )
    code, output = _json([*_WRITE, "--agent", "close"], capsys)
    assert code == 2
    assert output["error"]["category"] == "case_writes_agent_mismatch"
    assert "close" in output["error"]["message"]
    if isinstance(returned_agent, str) and returned_agent.strip():
        assert returned_agent in output["error"]["message"]
    else:
        assert "no agent" in output["error"]["message"]
    assert "Nothing was started." in output["error"]["message"]
    assert len(fake.posts()) == 1


@pytest.mark.parametrize("code_name", ["case_writes_cost_changed", "case_writes_target_mismatch"])
@pytest.mark.parametrize(
    "updated_guarded",
    [False, None, "yes", 1],
    ids=["to-false", "to-null", "to-str", "to-int"],
)
@pytest.mark.parametrize("mode", ["terminal", "yes"])
def test_guarded_reprice_stops_when_start_mode_changes_or_becomes_unknown(
    cloud,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    code_name: str,
    updated_guarded: object,
    mode: str,
) -> None:
    updated = {
        **_guarded_estimate(at_most_usd="10", agent="close", binding="bind-2"),
        "guarded_start": updated_guarded,
    }
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(
                200, json=_guarded_estimate(at_most_usd="5", agent="close", binding="bind-1")
            ),
            ("POST", _WRITES): _refusal(409, code_name, "Updated estimate.", estimate=updated),
        }
    )
    cmd = [*_WRITE, "--agent", "close"]
    if mode == "yes":
        cmd += ["--at-most-usd", "20", "--yes"]
    else:
        _terminal(monkeypatch, "y\ny\n")
    code, output = _json(cmd, capsys)
    assert code == 2
    assert output["error"]["category"] == "case_writes_mode_changed"
    assert (
        "changed or couldn't be checked while the request was being repriced"
        in output["error"]["message"]
    )
    assert "Nothing was started" in output["error"]["message"]
    assert len(fake.posts()) == 1


@pytest.mark.parametrize("code_name", ["case_writes_cost_changed", "case_writes_target_mismatch"])
@pytest.mark.parametrize("updated_mode", ["absent", "true"])
@pytest.mark.parametrize("mode", ["terminal", "yes"])
def test_guarded_reprice_allows_absent_or_true_guarded_start(
    cloud,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    code_name: str,
    updated_mode: str,
    mode: str,
) -> None:
    updated = _guarded_estimate(at_most_usd="10", agent="close", binding="bind-2")
    if updated_mode == "absent":
        updated.pop("guarded_start", None)
    responses = iter(
        [
            _refusal(409, code_name, "Updated estimate.", estimate=updated),
            httpx.Response(
                202,
                json={
                    **_estimate(at_most="10"),
                    "agent": "close",
                    "started": True,
                    "held": False,
                    "job": _job(),
                },
            ),
        ]
    )
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(
                200, json=_guarded_estimate(at_most_usd="5", agent="close", binding="bind-1")
            ),
            ("POST", _WRITES): lambda _req: next(responses),
        }
    )
    if mode == "yes":
        code, output = _json([*_WRITE, "--agent", "close", "--at-most-usd", "20", "--yes"], capsys)
        assert code == 2
        assert output["error"]["code"] == code_name
        assert len(fake.posts()) == 1
    else:
        _terminal(monkeypatch, "y\ny\n")
        code, output = _json([*_WRITE, "--agent", "close"], capsys)
        assert code == 0
        assert output["started"] is True
        assert len(fake.posts()) == 2
        assert fake.posts()[1]["estimate_binding"] == "bind-2"


@pytest.mark.parametrize("switch_field", ["user_id", "organization_id", "workos_client_id"])
def test_guarded_401_resends_only_for_same_authority_and_same_person(
    cloud,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    switch_field: str,
) -> None:
    from dataclasses import replace

    from cayu.cli._cloud_api import CloudLogin

    store = CloudAuthStore(tmp_path / "auth.json")
    creds = CloudAuthCredentials(
        api_url="https://cloud.example",
        access_token="tok-1",
        refresh_token="ref-1",
        expires_at=4102444800,
        user_id="user-a",
        organization_id="org-a",
        workos_api_hostname="api.workos.example",
        workos_client_id="client_test",
    )
    store.save(creds)
    switch_on_401 = [False]
    responses = iter(
        [
            _refusal(401, "unauthorized", "Expired."),
            httpx.Response(
                202, json={**_estimate(), "started": True, "held": False, "job": _job()}
            ),
            _refusal(401, "unauthorized", "Expired."),
        ]
    )
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate()),
            ("POST", _WRITES): lambda _req: next(responses),
        }
    )

    def refresh(_rejected: str) -> str:
        if switch_on_401[0]:
            store.save(replace(creds, access_token="tok-2", **{switch_field: "other"}))
        else:
            store.save(replace(creds, access_token="tok-2"))
        return "tok-2"

    login = CloudLogin(path=store.path, user_id="user-a", organization_id="org-a")
    sign_in = cloud_cli._SignIn(
        api_url="https://cloud.example",
        api_key="tok-1",
        login=store,
    )
    monkeypatch.setattr(cloud_cli, "_cloud_sign_in", lambda *_args, **_kw: sign_in)
    monkeypatch.setattr(
        cloud_cli,
        "_cloud_client",
        lambda *_args, **_kw: CloudApiClient(
            "https://cloud.example",
            api_key="tok-1",
            login=login,
            rejected_api_key_provider=refresh,
        ),
    )
    command = [*_WRITE, "--at-most-usd", "10", "--yes"]

    # Case 1: same authority and same person -> 401 refreshes once and succeeds.
    code, output = _json(command, capsys)
    assert code == 0
    assert output["started"] is True
    assert len(fake.posts()) == 2

    # Case 2: saved login switched user, organization, or WorkOS client -> 0 resends, entry kept.
    switch_on_401[0] = True
    store.save(creds)
    code, output = _json(command, capsys)
    assert code == 2
    assert output["error"]["category"] == "case_writes_outcome_unknown"
    assert len(fake.posts()) == 3
    signed_in = SignedIn("https://cloud.example", "org-a", "user-a")
    state = CaseReviewState.for_agent(
        cloud_cli._agent_homes_directory(), signed_in, "example-agent", "example-agent"
    )
    assert len(state.guarded_writes()) == 1


def test_guarded_401_with_selected_organization_resends_once_for_same_person(
    cloud,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.cli._cloud_api import CloudLogin

    # Saved default login is in org-a; command acts in org-b via --organization org-b.
    # On 401, renewal issues a token for org-b while leaving the saved default login in org-a.
    store = CloudAuthStore(tmp_path / "auth.json")
    store.save(
        CloudAuthCredentials(
            api_url="https://cloud.example",
            access_token="tok-a",
            refresh_token="ref-a",
            expires_at=4102444800,
            user_id="user-a",
            organization_id="org-a",
            workos_api_hostname="api.workos.example",
            workos_client_id="client_test",
        )
    )
    responses = iter(
        [
            _refusal(401, "unauthorized", "Expired."),
            httpx.Response(
                202, json={**_estimate(), "started": True, "held": False, "job": _job("job-b")}
            ),
        ]
    )
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate()),
            ("POST", _WRITES): lambda _req: next(responses),
        }
    )
    login = CloudLogin(path=store.path, user_id="user-a", organization_id="org_test")
    sign_in = cloud_cli._SignIn(api_url="https://cloud.example", login=store)
    monkeypatch.setattr(cloud_cli, "_cloud_sign_in", lambda *_args, **_kw: sign_in)
    monkeypatch.setattr(
        cloud_cli,
        "_cloud_client",
        lambda *_args, **_kw: CloudApiClient(
            "https://cloud.example",
            api_key="tok-b-1",
            login=login,
            rejected_api_key_provider=lambda _rejected: "tok-b-2",
        ),
    )

    code = main(
        [
            "cloud",
            "--organization",
            "org_test",
            "cases",
            "write",
            "--application",
            "example-agent",
            "--at-most-usd",
            "10",
            "--yes",
            "--json",
        ]
    )
    output = json.loads(capsys.readouterr().out)

    assert code == 0, output
    assert output["started"] is True
    assert output["result"]["job"]["job_id"] == "job-b"
    posts = fake.posts()
    assert len(posts) == 2
    assert posts[0] == posts[1]
    state = CaseReviewState.for_agent(
        cloud_cli._agent_homes_directory(),
        SignedIn("https://cloud.example", "org_test", "user-a"),
        "example-agent",
        "example-agent",
    )
    assert state.guarded_writes() == []


def test_guarded_purchase_drops_predecessor_unverified_and_keeps_other_recovery_unresolved(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    responses = iter(
        [
            _refusal(
                409,
                "case_writes_recovery_unresolved",
                "Cloud couldn't verify the previous job. Resolve with the original ID and exact request.",
                reason="predecessor_unverified",
            ),
            _refusal(
                409,
                "case_writes_recovery_unresolved",
                "Could not verify earlier job.",
                reason="request_unresolved",
            ),
        ]
    )
    cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate()),
            ("GET", f"{_WRITES}/job-bad"): httpx.Response(
                200,
                json={
                    "application_id": "example-agent",
                    "agent": "support",
                    "job": _job("job-bad", status="succeeded"),
                },
            ),
            ("POST", _WRITES): lambda _req: next(responses),
        }
    )
    signed_in = SignedIn("https://cloud.example", None, None)
    state = CaseReviewState.for_agent(
        cloud_cli._agent_homes_directory(), signed_in, "example-agent", "example-agent"
    )

    code, output = _json(
        [*_WRITE, "--after-job", "job-bad", "--at-most-usd", "10", "--yes"], capsys
    )
    assert code == 2
    assert output["error"]["category"] == "predecessor_unverified"
    assert output["error"]["code"] == "case_writes_recovery_unresolved"
    assert "Resolve with the original ID" not in output["error"]["message"]
    assert "Nothing was started." in output["error"]["message"]
    assert state.guarded_writes() == []

    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)
    assert code == 2
    assert output["error"]["category"] == "case_writes_outcome_unknown"
    assert len(state.guarded_writes()) == 1


def test_after_job_default_window_adopts_predecessor_window_and_pins_agent(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    pred_start, pred_end = "2026-12-01T00:00:00Z", "2026-12-03T00:00:00Z"
    pred_job = _job("job-pred", status="succeeded", window={"start": pred_start, "end": pred_end})
    fake = cloud(
        {
            ("GET", f"{_WRITES}/job-pred"): httpx.Response(
                200,
                json={"application_id": "example-agent", "agent": "close", "job": pred_job},
            ),
            ("GET", _ESTIMATE): httpx.Response(
                200,
                json=_guarded_estimate(agent="close", start=pred_start, end=pred_end),
            ),
            ("POST", _WRITES): lambda _req: httpx.Response(
                202,
                json={
                    **_estimate(start=pred_start, end=pred_end),
                    "agent": "close",
                    "started": True,
                    "replayed": False,
                    "held": False,
                    "job": _job("job-next", window={"start": pred_start, "end": pred_end}),
                },
            ),
        }
    )

    # --yes with default window adopts predecessor's exact bounds and agent.
    code, output = _json(
        [*_WRITE, "--after-job", "job-pred", "--at-most-usd", "20", "--yes"], capsys
    )
    assert code == 0
    assert output["started"] is True
    est_reqs = [req for req in fake.requests if req.url.path == _ESTIMATE]
    assert est_reqs[0].url.params.get("start") == pred_start
    assert est_reqs[0].url.params.get("end") == pred_end
    assert est_reqs[0].url.params.get("agent") == "close"
    assert fake.posts()[0]["start"] == pred_start
    assert fake.posts()[0]["end"] == pred_end
    assert fake.posts()[0]["after_job_id"] == "job-pred"

    # Terminal with matching fixed window (different timezone offset) also succeeds.
    _terminal(monkeypatch, "y\n")
    code2, _ = _json(
        [
            *_WRITE,
            "--since",
            "2026-12-01T01:00:00+01:00",
            "--until",
            "2026-12-03T01:00:00+01:00",
            "--after-job",
            "job-pred",
        ],
        capsys,
    )
    assert code2 == 0
    assert fake.posts()[1]["after_job_id"] == "job-pred"


@pytest.mark.parametrize(
    ("extra_args", "expected_category", "expected_snippet"),
    [
        (["--since", "1h"], "after_job_window_mismatch", "--since 1h"),
        (["--until", "30m"], "after_job_window_mismatch", "--until 30m"),
        (
            ["--since", "2026-12-10T00:00:00Z", "--until", "2026-12-12T00:00:00Z"],
            "after_job_window_mismatch",
            "2026-12-10 00:00:00Z to 2026-12-12 00:00:00Z",
        ),
        (
            ["--since", "2026-11-15T00:00:00Z"],
            "after_job_window_mismatch",
            "--since 2026-11-15T00:00:00Z",
        ),
        (["--agent", "billing"], "after_job_agent_mismatch", "belongs to agent close, not billing"),
    ],
    ids=[
        "relative-since-does-not-adopt-month-job",
        "relative-until-rejected",
        "different-fixed-window",
        "half-open-fixed-bound",
        "explicit-agent-conflict",
    ],
)
def test_after_job_conflicts_stop_before_estimate_or_post_with_exact_command(
    cloud,
    capsys: pytest.CaptureFixture[str],
    extra_args: list[str],
    expected_category: str,
    expected_snippet: str,
) -> None:
    month_start, month_end = "2026-11-15T00:00:00Z", "2026-12-15T00:00:00Z"
    pred_job = _job(
        "job-month", status="succeeded", window={"start": month_start, "end": month_end}
    )
    fake = cloud(
        {
            ("GET", f"{_WRITES}/job-month"): httpx.Response(
                200,
                json={"application_id": "example-agent", "agent": "close", "job": pred_job},
            ),
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate(agent="close")),
            ("POST", _WRITES): _Compass(),
        }
    )

    code, output = _json(
        [*_WRITE, *extra_args, "--after-job", "job-month", "--at-most-usd", "20", "--yes"], capsys
    )

    assert code == 2
    assert output["error"]["category"] == expected_category
    assert expected_snippet in output["error"]["message"]
    assert "Nothing was started." in output["error"]["message"]
    assert (
        f"--agent close --since {month_start} --until {month_end} --after-job job-month"
        in (output["error"]["message"])
    )
    assert fake.reads(_ESTIMATE) == 0
    assert fake.posts() == []


@pytest.mark.parametrize(
    ("job_response", "expected_category"),
    [
        (httpx.Response(404, json={"detail": "Not Found"}), "case_write_job_not_found"),
        (
            httpx.Response(
                200,
                json={
                    "application_id": "example-agent",
                    "agent": "close",
                    "job": _job("job-bad", window={"start": None, "end": _END}),
                },
            ),
            "invalid_after_job",
        ),
        (
            httpx.Response(
                200,
                json={
                    "application_id": "example-agent",
                    "agent": "close",
                    "job": _job("job-bad", window={"start": _END, "end": _START}),
                },
            ),
            "invalid_after_job",
        ),
        (
            httpx.Response(
                200,
                json={
                    "application_id": "example-agent",
                    "agent": "close",
                    "job": _job("job-bad", started_by="user:colleague"),
                },
            ),
            "after_job_foreign",
        ),
    ],
    ids=["unreadable-404", "missing-bound", "inverted-window", "foreign-starter"],
)
def test_after_job_unreadable_invalid_or_foreign_stops_before_estimate_or_post(
    cloud,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    job_response: httpx.Response,
    expected_category: str,
) -> None:
    # Signed in with a known user_id so foreign starter check fires.
    store = CloudAuthStore(tmp_path / "auth.json")
    store.save(
        CloudAuthCredentials(
            api_url="https://cloud.example",
            access_token="tok",
            refresh_token="ref",
            expires_at=4102444800,
            user_id="person",
            organization_id="org-a",
            workos_api_hostname="api.workos.example",
            workos_client_id="client_test",
        )
    )
    fake = cloud(
        {
            ("GET", f"{_WRITES}/job-bad"): job_response,
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate(agent="close")),
            ("POST", _WRITES): _Compass(),
        }
    )
    sign_in = cloud_cli._SignIn(api_url="https://cloud.example", api_key="tok", login=store)
    monkeypatch.setattr(cloud_cli, "_cloud_sign_in", lambda *_a, **_kw: sign_in)

    code, output = _json(
        [*_WRITE, "--after-job", "job-bad", "--at-most-usd", "20", "--yes"], capsys
    )

    assert code == 2
    assert output["error"]["category"] == expected_category
    assert fake.reads(_ESTIMATE) == 0
    assert fake.posts() == []


def test_after_job_verifies_returned_estimate_and_never_widens_or_omits_on_reprice(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    pred_start, pred_end = "2026-12-01T00:00:00Z", "2026-12-03T00:00:00Z"
    pred_job = _job("job-pred", status="succeeded", window={"start": pred_start, "end": pred_end})

    # 1. Estimate returns a different window than predecessor -> stops before POST.
    fake = cloud(
        {
            ("GET", f"{_WRITES}/job-pred"): httpx.Response(
                200, json={"application_id": "example-agent", "agent": "close", "job": pred_job}
            ),
            ("GET", _ESTIMATE): httpx.Response(
                200,
                json=_guarded_estimate(agent="close", start="2026-11-01T00:00:00Z", end=pred_end),
            ),
            ("POST", _WRITES): _Compass(),
        }
    )
    code, output = _json(
        [*_WRITE, "--after-job", "job-pred", "--at-most-usd", "20", "--yes"], capsys
    )
    assert code == 2
    assert output["error"]["category"] == "after_job_estimate_mismatch"
    assert fake.posts() == []

    # 2. Reprice tries to widen window -> stops before re-prompting or second POST.
    fake.routes[("GET", _ESTIMATE)] = httpx.Response(
        200, json=_guarded_estimate(agent="close", start=pred_start, end=pred_end)
    )
    fake.routes[("POST", _WRITES)] = _refusal(
        409,
        "case_writes_cost_changed",
        "Cost grew.",
        estimate=_guarded_estimate(
            agent="close", start="2026-11-01T00:00:00Z", end=pred_end, at_most_usd="8.00"
        ),
    )
    _terminal(monkeypatch, "y\ny\n")
    code2, output2 = _json([*_WRITE, "--after-job", "job-pred"], capsys)
    assert code2 == 2
    assert output2["error"]["category"] == "after_job_estimate_mismatch"
    assert len(fake.posts()) == 1

    # 3. Reprice keeps same window and agent -> preserves --after-job on the retry POST.
    reprice_responses = iter(
        [
            _refusal(
                409,
                "case_writes_cost_changed",
                "Cost grew.",
                estimate=_guarded_estimate(
                    agent="close", start=pred_start, end=pred_end, at_most_usd="8.00"
                ),
            ),
            httpx.Response(
                202,
                json={
                    **_estimate(start=pred_start, end=pred_end),
                    "agent": "close",
                    "started": True,
                    "replayed": False,
                    "held": False,
                    "job": _job("job-next", window={"start": pred_start, "end": pred_end}),
                },
            ),
        ]
    )
    fake.routes[("POST", _WRITES)] = lambda _req: next(reprice_responses)
    _terminal(monkeypatch, "y\ny\n")
    code3, output3 = _json([*_WRITE, "--after-job", "job-pred"], capsys)
    assert code3 == 0
    assert output3["started"] is True
    assert [post["after_job_id"] for post in fake.posts()[1:]] == ["job-pred", "job-pred"]


def test_window_write_command_is_suppressed_for_foreign_predecessor() -> None:
    action = _action("/retry-writers", "close")
    job = _job_to_retry(action)
    assert (
        _cloud_case_retry.window_write_command(action, job, signed_in_person="person") is not None
    )
    assert _cloud_case_retry.window_write_command(action, job, signed_in_person="other") is None
    assert (
        _cloud_case_retry.window_write_command(
            action, {**job, "started_by": None}, signed_in_person="person"
        )
        is None
    )


def test_writes_show_and_list_suppress_foreign_retried_write_command_only(
    cloud, tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    store = CloudAuthStore(tmp_path / "auth.json")
    store.save(
        CloudAuthCredentials(
            api_url="https://cloud.example",
            access_token="tok-1",
            refresh_token="ref-1",
            expires_at=4102444800,
            user_id="user-a",
            organization_id="org-a",
            workos_api_hostname="api.workos.example",
            workos_client_id="client_test",
        )
    )
    action = _action("/retry-writers", "close")
    own_job = {**_job_to_retry(action), "job_id": "job-own", "started_by": "user:user-a"}
    foreign_job = {**_job_to_retry(action), "job_id": "job-foreign", "started_by": "user:other"}
    cloud(
        {
            ("GET", f"{_WRITES}/job-own"): httpx.Response(
                200, json={"application_id": "example-agent", "agent": "close", "job": own_job}
            ),
            ("GET", f"{_WRITES}/job-foreign"): httpx.Response(
                200, json={"application_id": "example-agent", "agent": "close", "job": foreign_job}
            ),
        }
    )
    sign_in = cloud_cli._SignIn(
        api_url="https://cloud.example",
        api_key="tok-1",
        login=store,
    )
    monkeypatch.setattr(cloud_cli, "_cloud_sign_in", lambda *_args, **_kw: sign_in)
    monkeypatch.setattr(
        cloud_cli,
        "_cloud_client",
        lambda *_args, **_kw: CloudApiClient("https://cloud.example", api_key="tok-1", login=store),
    )
    state = CaseReviewState.for_agent(
        cloud_cli._agent_homes_directory(),
        SignedIn("https://cloud.example", "org-a", "user-a"),
        "example-agent",
        "example-agent",
    )
    state.remember_job("job-own", agent="close", window=own_job["window"])
    state.remember_job("job-foreign", agent="close", window=foreign_job["window"])

    # `writes show`: own job keeps both retry_command and retried_write_command; foreign job keeps
    # retry_command and suppresses retried_write_command.
    code, shown_own = _json(["writes", "show", "--application", "example-agent", "job-own"], capsys)
    assert code == 1
    assert shown_own["retry_command"] is not None
    assert shown_own["retried_write_command"] is not None
    assert "--after-job job-own" in shown_own["retried_write_command"]

    code, shown_foreign = _json(
        ["writes", "show", "--application", "example-agent", "job-foreign"], capsys
    )
    assert code == 1
    assert shown_foreign["retry_command"] is not None
    assert shown_foreign["retried_write_command"] is None

    # `writes list`: same distinction across both remembered jobs.
    code, listed = _json(["writes", "list", "--application", "example-agent"], capsys)
    assert code == 0
    by_id = {item["job_id"]: item for item in listed["result"]["items"]}
    assert by_id["job-own"]["retry_command"] is not None
    assert by_id["job-own"]["retried_write_command"] is not None
    assert by_id["job-foreign"]["retry_command"] is not None
    assert by_id["job-foreign"]["retried_write_command"] is None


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
    assert exit_code == 2
    assert output["error"]["category"] == "case_writes_unverified_pending"
    assert fake.reads(_ESTIMATE) == 1
    assert len(fake.posts()) == 1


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
    # This job carries no cost or per-writer error.
    assert "USD" not in out


def test_writer_rows_show_the_session_and_reason_without_terminal_controls() -> None:
    proposals = {
        **_SUCCEEDED["case_proposals"],
        "writer_outcomes": [
            {"session_id": "first", "state": "wrote", "cases": 1},
            {
                "session_id": "second\nline",
                "state": "failed",
                "cases": 0,
                "error_code": "source_awaiting_approval",
                "error": "Review the pending answer.\x1b",
            },
        ],
        "writer_outcomes_omitted": 3,
    }
    out = "\n".join(_cloud_case_writes.render_job({**_SUCCEEDED, "case_proposals": proposals}))
    assert "Session first" in out and "1 case" in out
    assert "Session second?line" in out and "0 cases" in out
    assert "source_awaiting_approval" in out and "Review the pending answer.?" in out
    assert "3 more" in out
    assert "doesn't say why" not in out


@pytest.mark.parametrize(
    "rows",
    [
        None,
        [],
        [None, {}],
        "unreadable",
        [{"state": "wrote", "cases": 2}],
        [{"error": {}}],
        [{"state": "failed", "error": "   ", "error_code": "\t"}],
        [{"state": "wrote", "error": "Other result"}, {"state": "failed"}],
    ],
)
def test_missing_writer_rows_keep_the_probe_hint(rows) -> None:
    proposals = {**_SUCCEEDED["case_proposals"], "writer_outcomes": rows}
    out = "\n".join(_cloud_case_writes.render_job({**_SUCCEEDED, "case_proposals": proposals}))
    assert "cayu cloud compass probe show" in out


def test_writer_rows_distinguish_long_session_and_source_ids() -> None:
    prefix = "same-" * 40
    rows = [
        {"session_id": prefix + suffix, "state": "failed", "error": "No answer"}
        for suffix in ("first", "second")
    ]
    rows.append({"source_id": prefix + "third", "state": "skipped", "error_code": "skipped"})
    proposals = {"writers_failed": 3, "writer_outcomes": rows}
    out = "\n".join(_cloud_case_writes.render_job(_job(case_proposals=proposals)))
    for suffix in ("first", "second", "third"):
        assert prefix + suffix in out
    assert "probe show" not in out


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
        {
            "job_id": "job-1",
            "job": _SUCCEEDED,
            "outcome": "cases_proposed",
            "retry_command": None,
            "retried_write_command": None,
            "error": None,
        }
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
    fake = cloud({})

    code, output = _json([*_WRITE, "--dry-run"], capsys)
    assert code == 2
    assert output["error"]["category"] == "case_writes_not_offered"
    assert "Nothing was started." in output["error"]["message"]

    # Normal write also fails on GET /estimate before any POST can be attempted.
    code, output = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)
    assert code == 2
    assert output["error"]["category"] == "case_writes_not_offered"
    assert "Nothing was started." in output["error"]["message"]
    assert fake.posts() == []


def test_writing_cases_acts_on_the_agent_and_reading_jobs_doesnt() -> None:
    assert cloud_cli._CHANGING_COMMANDS[("cases", "write")] == "agent"
    assert cloud_cli._CHANGING_COMMANDS[("cases", "retry-writers")] == "agent"
    assert ("cases", "writes", "list") not in cloud_cli._CHANGING_COMMANDS
    assert ("cases", "writes", "show") not in cloud_cli._CHANGING_COMMANDS


def test_a_bad_window_is_a_usage_error(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({})

    code = main(["cloud", "cases", *_WRITE, "--since", "2026-12-01T00:00:00", "--json"])

    assert code == 2
    assert fake.requests == []


# --- `cases retry-writers` -----------------------------------------------------------------

_RETRY = f"{_WRITES}/retry-writers"
_RETRY_WRITERS = ["retry-writers", "--application", "example-agent"]


def _action(suffix: str, agent: str) -> dict[str, str]:
    """An action as Cloud names one: the path under the Agent's Write cases, with the watched
    agent percent-encoded as a query value."""

    return {
        "method": "POST",
        "path": f"{_WRITES}{suffix}?{urlencode({'agent': agent}, quote_via=quote)}",
    }


def _retried(
    agent: str = "close", retried: tuple[str, ...] = ("probe-a", "probe-b")
) -> dict[str, Any]:
    return {
        "application_id": "example-agent",
        "agent": agent,
        "retried": list(retried),
        "summary": (
            f"Compass set {len(retried)} case writers of Agent example-agent to be retried. "
            "Nothing ran and nothing was spent now."
            if retried
            else "No case writer of Agent example-agent was waiting to be retried."
        ),
        "action": _action("", agent) if retried else None,
    }


def _job_to_retry(action: dict[str, str] | None) -> dict[str, Any]:
    proposals = dict(_WRITERS_FAILED["case_proposals"])
    proposals["retry_writers"] = {
        "writers": 2,
        "by_themselves": 0,
        "message": "In this job, 2 case writers ended without a usable result."
        + ("" if action is not None else " Compass no longer watches their agent."),
        "action": action,
    }
    return {**_WRITERS_FAILED, "case_proposals": proposals}


def test_retry_writers_marks_them_and_names_write_cases_for_the_same_agent(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("POST", _RETRY): httpx.Response(200, json=_retried())})

    code, output = _json([*_RETRY_WRITERS, "--agent", "close"], capsys)

    assert code == 0
    assert output["ok"] is True
    assert output["operation"] == "cases.retry-writers"
    assert output["result"] == _retried()
    assert output["write_command"] == (
        "cayu cloud cases write --application example-agent --agent close"
    )
    (sent,) = [request for request in fake.requests if request.url.path == _RETRY]
    assert sent.method == "POST"
    assert sent.url.params["agent"] == "close"
    assert sent.content == b""
    # A fresh key without --idempotency-key, named in the answer.
    assert sent.headers["Idempotency-Key"] == output["idempotency_key"]
    assert output["idempotency_key"].startswith("cases-retry-writers-")
    # Nothing is started: only the retry was posted, with no body.
    assert [request.url.path for request in fake.requests if request.method == "POST"] == [_RETRY]

    code, out, err = _text([*_RETRY_WRITERS, "--idempotency-key", "retry-1"], capsys)

    assert code == 0, err
    sent = [request for request in fake.requests if request.url.path == _RETRY][-1]
    assert sent.headers["Idempotency-Key"] == "retry-1"
    assert "agent" not in sent.url.params
    assert out.splitlines()[:3] == [
        "Case writers of Agent example-agent, agent close",
        "  Writers marked:  probe-a, probe-b",
        "  Idempotency key: retry-1",
    ]
    assert "Nothing ran and nothing was spent now." in out
    assert out.splitlines()[-1] == (
        "Retrying ran nothing and spent nothing. A later Write cases whose window holds a marked "
        "writer's session runs it: `cayu cloud cases write --application example-agent --agent "
        "close` asks for the default window, which ends now and reaches back as far as "
        "Compass's passes read; give --since and --until for older sessions. It prints its "
        "estimate and asks first."
    )
    assert "acting in Organization" in err

    # Nothing to retry: Cloud names no action, so no command is offered.
    fake.routes[("POST", _RETRY)] = httpx.Response(200, json=_retried(retried=()))
    code, output = _json(_RETRY_WRITERS, capsys)
    assert (code, output["write_command"]) == (0, None)
    code, out, _ = _text(_RETRY_WRITERS, capsys)
    assert code == 0
    assert "  Writers marked:  none" in out
    assert "cayu cloud cases write" not in out


_RETRY_REFUSALS = [
    (
        409,
        "case_writer_retry_unsupported",
        "The Organization's Compass built-in doesn't offer retrying case writers yet; it must be "
        "upgraded.",
    ),
    (409, "compass_not_watching", "The Organization's Compass doesn't watch Agent example-agent."),
    (
        404,
        "agent_not_watched",
        "The Organization's Compass doesn't watch agent audit of Agent example-agent.",
    ),
    (422, "idempotency_key_required", "Send an Idempotency-Key header."),
    (403, "developer_required", "Only a developer or an admin retries case writers."),
    (409, "idempotency_key_reused", "That key was used for another request."),
    # Compass's own refusal passes through; a server error with Cloud's code is a refusal,
    # not a lost answer.
    (409, "disabled", "The Organization's Compass is off for Agent example-agent."),
    (503, "case_writes_unconfigured", "This install doesn't run both Compass and case services."),
]


def test_every_refusal_of_a_retry_prints_clouds_sentence_and_code(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})
    for status, code, message in _RETRY_REFUSALS:
        fake.routes[("POST", _RETRY)] = _refusal(status, code, message)

        exit_code, out, err = _text([*_RETRY_WRITERS, "--idempotency-key", "k-1"], capsys)

        assert exit_code == 2, code
        assert out == ""
        assert err.splitlines()[-1].startswith(f"Error: {message} ({code})"), err
        assert "may have marked" not in err
        exit_code, output = _json(_RETRY_WRITERS, capsys)
        assert exit_code == 2
        assert (output["ok"], output["error"]["code"]) == (False, code)
        assert output["error"]["category"] != "case_writer_retry_outcome_unknown"
        assert output["error"]["idempotency_key"].startswith("cases-retry-writers-")

    fake.routes[("POST", _RETRY)] = _refusal(
        422, "agent_required", "Compass watches several agents.", agents=["close", "audit"]
    )
    exit_code, output = _json(_RETRY_WRITERS, capsys)
    assert exit_code == 2
    assert output["error"]["message"] == (
        "Compass watches several agents. (agent_required) Name one: `--agent close`, "
        "`--agent audit`."
    )

    fake.routes[("POST", _RETRY)] = _refusal(403, "person_required", "Sign in as a person.")
    exit_code, output = _json(_RETRY_WRITERS, capsys)
    assert (exit_code, output["error"]["code"]) == (2, "person_required")
    assert output["error"]["message"].startswith(
        "Only a person asks for case writers to be retried"
    )

    del fake.routes[("POST", _RETRY)]
    exit_code, output = _json(_RETRY_WRITERS, capsys)
    assert (exit_code, output["error"]["category"]) == (2, "case_writer_retry_not_offered")


def test_a_lost_retry_answer_names_the_same_request_under_its_key(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {("POST", _RETRY): _refusal(504, "compass_outcome_unknown", "Compass's answer was lost.")}
    )

    code, output = _json([*_RETRY_WRITERS, "--agent", "close"], capsys)

    assert code == 2
    key = output["error"]["idempotency_key"]
    assert output["error"]["category"] == "case_writer_retry_outcome_unknown"
    again = (
        "cayu cloud cases retry-writers --application example-agent --agent close "
        f"--idempotency-key {key}"
    )
    assert f"`{again}`" in output["error"]["message"]
    fake.routes[("POST", _RETRY)] = httpx.Response(200, json=_retried())

    code = main([*shlex.split(again)[1:], "--json"])
    output = json.loads(capsys.readouterr().out)

    assert code == 0
    assert output["idempotency_key"] == key
    sent = [request for request in fake.requests if request.url.path == _RETRY]
    assert [request.headers["Idempotency-Key"] for request in sent] == [key, key]


def test_a_job_offers_its_retry_command_only_when_cloud_names_the_action(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})
    show = ["writes", "show", "--application", "example-agent", "job-1"]
    offered = _job_to_retry(_action("/retry-writers", "close"))
    fake.routes[("GET", f"{_WRITES}/job-1")] = httpx.Response(
        200, json={"application_id": "example-agent", "agent": "close", "job": offered}
    )
    command = "cayu cloud cases retry-writers --application example-agent --agent close"
    # The job's own window again, after it: a request for a window already asked for answers
    # its first job.
    write = (
        "cayu cloud cases write --application example-agent --agent close "
        f"--since {_START} --until {_END} --after-job job-1"
    )

    code, out, _ = _text(show, capsys)

    assert code == 1
    assert "  Retry writers:     In this job, 2 case writers ended without a usable result." in out
    assert out.splitlines()[-1] == (
        f"To mark those writers to run again, run `{command}`; it runs nothing and spends "
        "nothing. A later Write cases whose window holds their sessions runs them, such as this "
        f"job's window again: `{write}`, which prints its estimate and asks first."
    )
    code, output = _json(show, capsys)
    assert (code, output["retry_command"], output["retried_write_command"]) == (1, command, write)
    parsed = _parsed(write)
    assert (parsed.agent, parsed.since, parsed.until, parsed.after_job) == (
        "close",
        _START,
        _END,
        "job-1",
    )

    # A job that doesn't give its window: the condition in words, and no window guessed.
    windowless = {**offered, "window": None}
    fake.routes[("GET", f"{_WRITES}/job-1")] = httpx.Response(
        200, json={"application_id": "example-agent", "agent": "close", "job": windowless}
    )
    code, out, _ = _text(show, capsys)
    assert out.splitlines()[-1] == (
        f"To mark those writers to run again, run `{command}`; it runs nothing and spends "
        "nothing. A later Write cases whose window holds their sessions runs them; it prints its "
        "estimate and asks first."
    )
    code, output = _json(show, capsys)
    assert (output["retry_command"], output["retried_write_command"]) == (command, None)

    # No action: Cloud's sentence alone, and no command.
    fake.routes[("GET", f"{_WRITES}/job-1")] = httpx.Response(
        200, json={"application_id": "example-agent", "agent": "close", "job": _job_to_retry(None)}
    )
    code, out, _ = _text(show, capsys)
    assert code == 1
    assert "Compass no longer watches their agent." in out
    assert "retry-writers" not in out
    code, output = _json(show, capsys)
    assert (code, output["retry_command"]) == (1, None)
    # A job without `retry_writers` (an older Cloud or Compass) says nothing of a retry.
    fake.routes[("GET", f"{_WRITES}/job-1")] = httpx.Response(
        200, json={"application_id": "example-agent", "agent": "close", "job": _WRITERS_FAILED}
    )
    code, out, _ = _text(show, capsys)
    assert "Retry writers" not in out
    assert "retry-writers" not in out


def test_an_agent_name_that_needs_encoding_round_trips(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    agent = "night shift/eu & co?"
    fake = cloud(
        {
            ("POST", _RETRY): httpx.Response(200, json=_retried(agent)),
            ("GET", f"{_WRITES}/job-1"): httpx.Response(
                200,
                json={
                    "application_id": "example-agent",
                    "agent": agent,
                    "job": _job_to_retry(_action("/retry-writers", agent)),
                },
            ),
        }
    )

    code, output = _json([*_RETRY_WRITERS, "--agent", agent], capsys)

    assert code == 0
    assert fake.requests[-1].url.path == _RETRY
    assert fake.requests[-1].url.params["agent"] == agent
    assert output["write_command"] == (
        f"cayu cloud cases write --application example-agent --agent '{agent}'"
    )
    code, output = _json(["writes", "show", "--application", "example-agent", "job-1"], capsys)
    assert output["retry_command"] == (
        f"cayu cloud cases retry-writers --application example-agent --agent '{agent}'"
    )
    # Sent as printed, the same agent reaches Cloud.
    assert main([*shlex.split(output["retry_command"])[1:], "--json"]) == 0
    capsys.readouterr()
    assert [request for request in fake.requests if request.url.path == _RETRY][-1].url.params[
        "agent"
    ] == agent
    # The Agent too is taken from the action's path, decoded; an action the CLI has no
    # command for offers none.
    assert (
        _cloud_case_retry.action_command(
            {"method": "POST", "path": "/v1/applications/a%2Fb/case-review/writes?agent=x"},
            ["--context", "staging.json"],
        )
        == "cayu cloud --context staging.json cases write --application a/b --agent x"
    )
    for action in (
        {"method": "GET", "path": f"{_WRITES}/retry-writers"},
        {"method": "POST", "path": f"{_WRITES}/estimate"},
        {"method": "POST", "path": f"{_RETRY}?agent=x&agent=y"},
        {"method": "POST", "path": f"{_RETRY}?agent="},
        {"method": "POST", "path": f"{_RETRY}?other=x"},
        None,
    ):
        assert _cloud_case_retry.action_command(action) is None, action


def _parsed(command: str) -> Any:
    """``command``, a `cayu cloud` line the CLI suggested, parsed as `cayu cloud` parses one."""

    from cayu.cli._cursor_arguments import attach_cursor_values

    words = shlex.split(command)
    assert words[:2] == ["cayu", "cloud"], command
    parser = cloud_cli._build_parser()
    return parser.parse_args(attach_cursor_values(parser, words[2:]))


def test_suggested_retry_commands_keep_values_that_begin_with_a_dash(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    key, agent = "-Jx4abc", "-canary"
    fake = cloud(
        {("POST", _RETRY): _refusal(504, "compass_outcome_unknown", "Compass's answer was lost.")}
    )

    # A lost answer names the same request under the same key, and for the same agent.
    code, output = _json([*_RETRY_WRITERS, f"--agent={agent}", f"--idempotency-key={key}"], capsys)

    assert code == 2
    assert output["error"]["idempotency_key"] == key
    (again,) = [
        part
        for part in output["error"]["message"].split("`")
        if part.startswith("cayu cloud ") and "retry-writers" in part
    ]
    parsed = _parsed(again)
    assert (parsed.cases_command, parsed.application, parsed.agent, parsed.idempotency_key) == (
        "retry-writers",
        "example-agent",
        agent,
        key,
    )
    fake.routes[("POST", _RETRY)] = httpx.Response(200, json=_retried(agent))
    assert main([*shlex.split(again)[1:], "--json"]) == 0
    output = json.loads(capsys.readouterr().out)
    sent = [request for request in fake.requests if request.url.path == _RETRY]
    assert [request.headers["Idempotency-Key"] for request in sent] == [key, key]
    assert [request.url.params["agent"] for request in sent] == [agent, agent]

    # The answer's start of Write cases, and a job's retry, each for that agent.
    parsed = _parsed(output["write_command"])
    assert (parsed.cases_command, parsed.application, parsed.agent) == (
        "write",
        "example-agent",
        agent,
    )
    fake.routes[("GET", f"{_WRITES}/job-1")] = httpx.Response(
        200,
        json={
            "application_id": "example-agent",
            "agent": agent,
            "job": _job_to_retry(_action("/retry-writers", agent)),
        },
    )
    code, output = _json(["writes", "show", "--application", "example-agent", "job-1"], capsys)
    parsed = _parsed(output["retry_command"])
    assert (parsed.cases_command, parsed.application, parsed.agent) == (
        "retry-writers",
        "example-agent",
        agent,
    )
    code, out, _ = _text(["writes", "show", "--application", "example-agent", "job-1"], capsys)
    assert f"`{output['retry_command']}`" in out


def test_suggested_write_cases_commands_keep_values_that_begin_with_a_dash() -> None:
    words = _cloud_case_writes._Words(
        "example-agent", "-canary", ["--context", "staging.json", "--organization", "-acme"]
    )

    parsed = _parsed(
        words.write(
            {"start": _START, "end": _END, "after_job_id": "-job-1"}, confirmed=Decimal("6")
        )
    )
    assert (parsed.cases_command, parsed.application, parsed.agent, parsed.after_job) == (
        "write",
        "example-agent",
        "-canary",
        "-job-1",
    )
    assert (parsed.at_most_usd, parsed.yes, parsed.context) == ("6", True, Path("staging.json"))
    assert parsed.intended_organization == "-acme"
    parsed = _parsed(words.show("-job-1"))
    assert (parsed.writes_command, parsed.application, parsed.job_id, parsed.wait) == (
        "show",
        "example-agent",
        "-job-1",
        True,
    )
    parsed = _parsed(words.forget())
    assert (parsed.cases_command, parsed.forget) == ("write", True)


def test_a_retry_refusal_whose_sentence_has_no_next_step_gets_one(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({})
    start = "cayu cloud cases write --application example-agent --agent close"
    again = (
        "cayu cloud cases retry-writers --application example-agent --agent close "
        "--idempotency-key k-1"
    )
    for status, code, said, then in [
        (
            404,
            "agent_not_watched",
            "Compass doesn't watch agent audit of Agent example-agent; it watches close.",
            "Name one it watches with --agent; nothing was marked.",
        ),
        (
            422,
            "idempotency_key_required",
            "Idempotency-Key is required: 1 to 128 printable ASCII characters.",
            "Run the command again with such an --idempotency-key, or without one for a fresh key.",
        ),
        (
            409,
            "disabled",
            "Compass refused this request because of its current state.",
            "The Agent's Compass enrollment is disabled, so nothing was marked. Enroll the Agent "
            "again with the settings it has: `cayu cloud compass show example-agent` prints them "
            "(its watched agents in `enrollment.agents`, its fork limit in "
            "`enrollment.budget.max_forks`, and its schedule's `monthly_budget` and "
            "`mission_budget`, with `lookback_days` and `min_runs` where they were set). `cayu "
            "cloud compass enroll` takes each as an option and sets the whole enrollment, so an "
            "option left out takes Cloud's default, and it needs --monthly-budget-usd.",
        ),
        (
            503,
            "case_writes_unconfigured",
            "This install doesn't run both Compass and Organizations' own case services.",
            "Nothing was marked: retrying case writers needs an install that runs both, which "
            "only its operator can set up.",
        ),
        (
            502,
            "invalid_compass_record",
            "Compass answered a retry of case writers without the writers it retried.",
            "Compass may or may not have marked writers. Send the same request again with "
            f"`{again}`: if Compass marked them, it is answered as the first was and marks "
            "nothing twice; if not, it marks them now. A later Write cases whose window holds "
            f"their sessions, such as `{start}` (the default window, ending now), runs any "
            "marked, and prints its estimate and asks first.",
        ),
    ]:
        fake.routes[("POST", _RETRY)] = _refusal(status, code, said)

        exit_code, output = _json(
            [*_RETRY_WRITERS, "--agent", "close", "--idempotency-key", "k-1"], capsys
        )

        assert exit_code == 2, code
        assert output["error"]["code"] == code
        assert output["error"]["message"] == f"{said} ({code}) {then}"


def test_a_compass_still_starting_names_the_same_request_and_marks_nothing(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    now = [0.0]
    monkeypatch.setattr(_cloud_api, "_monotonic", lambda: now[0])
    monkeypatch.setattr(_cloud_api, "_sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    starting = httpx.Response(
        503,
        json={"detail": {"code": "compass_unavailable", "message": "Compass is starting."}},
        headers={"Retry-After": "25"},
    )
    fake = cloud({("POST", _RETRY): starting})
    again = (
        "cayu cloud cases retry-writers --application example-agent --agent close "
        "--idempotency-key k-1"
    )

    # The CLI sends it again under the same key until its wait ends, then says so once.
    code, output = _json([*_RETRY_WRITERS, "--agent", "close", "--idempotency-key", "k-1"], capsys)

    assert code == 2
    assert output["error"]["code"] == "compass_unavailable"
    assert output["error"]["category"] != "case_writer_retry_outcome_unknown"
    assert output["error"]["message"] == (
        "The Organization's Compass is still starting, so the request didn't reach it and "
        f"nothing was marked. Send it again in a minute with `{again}`, which keeps its key."
    )
    sent = [request for request in fake.requests if request.url.path == _RETRY]
    assert len(sent) > 1
    assert {request.headers["Idempotency-Key"] for request in sent} == {"k-1"}

    # A starting answer the CLI doesn't wait out (its wait would end past the bound) says the
    # same.
    ticks = iter(range(0, 10_000_000, 1000))
    monkeypatch.setattr(_cloud_api, "_monotonic", lambda: float(next(ticks)))
    code, after = _json([*_RETRY_WRITERS, "--agent", "close", "--idempotency-key", "k-1"], capsys)
    assert code == 2
    assert after["error"] == output["error"]
    assert len([request for request in fake.requests if request.url.path == _RETRY]) == (
        len(sent) + 1
    )


def test_an_agent_cloud_would_refuse_is_refused_before_anything_is_sent(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("POST", _RETRY): httpx.Response(200, json=_retried())})

    for agent in ("", "a" * 257):
        code, output = _json([*_RETRY_WRITERS, f"--agent={agent}"], capsys)

        assert code == 2
        assert output["error"]["category"] == "invalid_input"
        assert output["error"]["message"].startswith("--agent takes the name of a watched agent")
    assert [request for request in fake.requests if request.url.path == _RETRY] == []
    code, _ = _json([*_RETRY_WRITERS, f"--agent={'a' * 256}"], capsys)
    assert code == 0


def test_the_watched_agents_to_choose_from_are_listed_as_typed(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("POST", _RETRY): _refusal(
                422, "agent_required", "Compass watches several agents.", agents=["-canary", "a b"]
            )
        }
    )

    code, output = _json(_RETRY_WRITERS, capsys)

    assert code == 2
    assert output["error"]["message"] == (
        "Compass watches several agents. (agent_required) Name one: `--agent=-canary`, "
        "`--agent 'a b'`."
    )


def test_an_action_with_text_the_terminal_filter_changes_offers_no_command() -> None:
    for path in (
        f"{_RETRY}?agent=a%1b%5b31mRED",
        "/v1/applications/a%07b/case-review/writes/retry-writers?agent=x",
    ):
        action = {"method": "POST", "path": path}
        assert _cloud_case_retry.action_command(action) is None, path
        job = _job_to_retry(action)
        assert _cloud_case_retry.window_write_command(action, job) is None, path
    # A job id or window the filter would change, or that isn't a time with its zone, gives
    # no `cases write` over the job's window.
    action = _action("/retry-writers", "close")
    for changes in (
        {"job_id": "job\x1b1"},
        {"window": {"start": "3d", "end": _END}},
        {"window": {"start": "2026-11-28T09:00:00", "end": _END}},
        {"window": {"start": _START}},
    ):
        job = {**_job_to_retry(action), **changes}
        assert _cloud_case_retry.window_write_command(action, job) is None, changes


def test_turning_case_review_on_or_off_again_keeps_values_that_begin_with_a_dash() -> None:
    from cayu.cli import _cloud_cases

    for action in ("enable", "disable"):
        command = _cloud_cases._command(
            action, "example-agent", ["--context", "-ctx.json", "--organization", "-acme"]
        )

        parsed = _parsed(command)
        assert (parsed.cases_command, parsed.application) == (action, "example-agent")
        assert (parsed.context, parsed.intended_organization) == (Path("-ctx.json"), "-acme")


def test_a_duration_back_takes_any_whole_number_the_clock_can_write() -> None:
    import argparse
    from datetime import UTC, datetime

    assert _cloud_case_writes._when("400000m") < datetime.now(UTC).isoformat()
    with pytest.raises(argparse.ArgumentTypeError, match="earliest time"):
        _cloud_case_writes._when("99999999999d")


@pytest.mark.parametrize(
    ("status", "cloud_outcome", "expected_outcome", "expected_exit", "expected_headline"),
    [
        (None, "unknown", "unknown", 0, "unknown"),
        ("unknown", "unknown", "unknown", 0, "unknown"),
        ("queued", "running", "running", 0, "queued"),
        ("running", "running", "running", 0, "running"),
        ("succeeded", "cases_proposed", "cases_proposed", 0, "finished, cases proposed for review"),
        (
            "succeeded",
            "cases_waiting",
            "cases_waiting",
            0,
            "finished, any unsent cases wait at Compass",
        ),
        ("succeeded", "no_cases", "no_cases", 1, "finished, but no case came of it"),
        ("succeeded", "unknown", "unknown", 4, "finished, but its result couldn't be read"),
        ("failed", "failed", "failed", 1, "failed"),
        ("failed", "no_cases", "failed", 1, "failed"),
        ("failed", "cases_proposed", "failed", 1, "failed"),
        ("failed", "cases_waiting", "failed", 1, "failed"),
        ("failed", "unknown", "failed", 1, "failed"),
    ],
)
def test_cloud_outcome_matrix_across_status_outcome_and_agent_wide_counts(
    cloud,
    capsys: pytest.CaptureFixture[str],
    status: str | None,
    cloud_outcome: str,
    expected_outcome: str,
    expected_exit: int,
    expected_headline: str,
) -> None:
    proposals_shapes: list[tuple[str, dict[str, Any] | None]] = [
        ("no-proposals", None),
        ("null-cases", {"state": "proposed", "code": None, "message": None, "cases": None}),
        (
            "zero-cases",
            {
                "state": "proposed",
                "code": None,
                "message": None,
                "cases": {"proposed": 0, "waiting": 0, "refused": 0},
            },
        ),
        (
            "agent-proposed",
            {
                "state": "proposed",
                "code": None,
                "message": None,
                "cases": {"proposed": 7, "waiting": 0, "refused": 0},
            },
        ),
        (
            "agent-waiting",
            {
                "state": "proposed",
                "code": None,
                "message": None,
                "cases": {"proposed": 0, "waiting": 5, "refused": 0},
            },
        ),
    ]
    jobs_by_shape: list[tuple[str, str, dict[str, Any] | None, dict[str, Any]]] = []
    routes: dict[tuple[str, str], httpx.Response] = {}
    for shape_idx, (shape_name, proposals_shape) in enumerate(proposals_shapes):
        job_id = f"job-m-{shape_idx}"
        sentence = f"Cloud sentence for {status}/{cloud_outcome} ({shape_name})."
        job = _job(
            job_id=job_id,
            status=status,  # type: ignore[arg-type]
            outcome=cloud_outcome,
            outcome_message=sentence,
            finished_at="2026-12-12T09:10:00Z" if status in {"succeeded", "failed"} else None,
            case_proposals=proposals_shape,
            error={"code": "job_error", "message": sentence} if status == "failed" else None,
        )
        routes[("GET", f"{_WRITES}/{job_id}")] = httpx.Response(
            200, json={"application_id": "example-agent", "agent": "support", "job": job}
        )
        jobs_by_shape.append((job_id, sentence, proposals_shape, job))
    cloud(routes)

    for job_id, sentence, proposals_shape, job in jobs_by_shape:
        code, out, _ = _text(["writes", "show", "--application", "example-agent", job_id], capsys)
        assert code == expected_exit, (job_id, status, cloud_outcome)
        lines = out.splitlines()
        assert lines[0] == f"Case-writing job {job_id}: {expected_headline}"
        if status == "succeeded":
            assert f"  Result:            {sentence}" in lines
            assert "Compass proposed no case and gave no reason." not in out
            if proposals_shape and proposals_shape.get("cases"):
                assert any(line.startswith("  Agent cases:") for line in lines)
                assert not any(line.startswith("  Cases:") for line in lines)
            if cloud_outcome in {"cases_proposed", "cases_waiting"}:
                assert "7 proposed for review" not in lines[0]
                assert "5 waiting to be proposed" not in lines[0]
            if cloud_outcome == "unknown":
                assert (
                    "This job is finished, so running the command again won't change this job's "
                    "answer; run `cayu cloud cases list --application example-agent` to see "
                    "proposed cases waiting for review."
                ) in out
        elif status in {None, "unknown"} and cloud_outcome == "unknown":
            assert f"  Status:            {sentence}" in lines
        elif status == "failed":
            assert f"  Failed:            {sentence} (job_error)" in lines
            if proposals_shape and proposals_shape.get("cases"):
                assert any(line.startswith("  Cases:") for line in lines)

        code, payload = _json(["writes", "show", "--application", "example-agent", job_id], capsys)
        assert code == expected_exit, (job_id, status, cloud_outcome)
        assert payload["ok"] is True
        assert payload["outcome"] == expected_outcome
        assert payload["result"]["job"] == job
        assert "_text_only" not in payload


def test_succeeded_unknown_fallback_and_deduped_stop_message(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    # Missing outcome_message on succeeded + unknown still prints a clear Result line.
    bare = _job(
        job_id="job-bare",
        status="succeeded",
        outcome="unknown",
        outcome_message=None,
        case_proposals=None,
    )
    # Stopped job where Cloud repeats outcome_message as case_proposals.message prints it once.
    stopped_text = "Cloud can't tell whether Compass offered the cases or keeps them."
    stopped = _job(
        job_id="job-stop",
        status="succeeded",
        outcome="unknown",
        outcome_message=stopped_text,
        case_proposals={
            "state": "refused",
            "code": "unplaced_stop",
            "message": stopped_text,
            "cases": {"proposed": 3, "waiting": 0, "refused": 0},
        },
    )
    # Blank outcome_message with an unrelated case_proposals.message still shows the fallback.
    unrelated = _job(
        job_id="job-unrelated",
        status="succeeded",
        outcome="unknown",
        outcome_message="",
        case_proposals={
            "state": "refused",
            "code": "agent_refused",
            "message": "The agent refused the request.",
        },
    )
    cloud(
        {
            ("GET", f"{_WRITES}/job-bare"): httpx.Response(
                200, json={"application_id": "example-agent", "agent": "support", "job": bare}
            ),
            ("GET", f"{_WRITES}/job-stop"): httpx.Response(
                200, json={"application_id": "example-agent", "agent": "support", "job": stopped}
            ),
            ("GET", f"{_WRITES}/job-unrelated"): httpx.Response(
                200, json={"application_id": "example-agent", "agent": "support", "job": unrelated}
            ),
        }
    )
    next_step = (
        "This job is finished, so running the command again won't change this job's answer; "
        "run `cayu cloud cases list --application example-agent` to see proposed cases waiting "
        "for review."
    )

    code, out, _ = _text(["writes", "show", "--application", "example-agent", "job-bare"], capsys)
    assert code == 4
    assert out.splitlines()[0] == (
        "Case-writing job job-bare: finished, but its result couldn't be read"
    )
    assert "  Result:            Cayu Cloud couldn't read what came of this job." in out
    assert next_step in out

    # Passing --organization preserves it in the suggested cases list command.
    code = main(
        [
            "cloud",
            "--organization",
            "org_test",
            "cases",
            "writes",
            "show",
            "--application",
            "example-agent",
            "job-bare",
        ]
    )
    scoped_out = capsys.readouterr().out
    assert code == 4
    assert (
        "run `cayu cloud --organization org_test cases list --application example-agent` to see "
        "proposed cases waiting for review."
    ) in scoped_out

    code, out, _ = _text(["writes", "show", "--application", "example-agent", "job-stop"], capsys)
    assert code == 4
    assert out.splitlines()[0] == (
        "Case-writing job job-stop: finished, but its result couldn't be read"
    )
    assert out.count(stopped_text) == 1
    assert f"  Why:               {stopped_text} (unplaced_stop)" in out
    assert "  Result:" not in out
    assert next_step in out

    code, out, _ = _text(
        ["writes", "show", "--application", "example-agent", "job-unrelated"], capsys
    )
    assert code == 4
    assert "  Result:            Cayu Cloud couldn't read what came of this job." in out
    assert "  Why:               The agent refused the request. (agent_refused)" in out
    assert next_step in out


def test_status_unknown_with_blank_outcome_message_keeps_legacy_status_line(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    legacy_empty = _job(job_id="job-e1", status="unknown", outcome_message="")
    legacy_spaces = _job(job_id="job-e2", status="unknown", outcome_message="   ")
    modern_empty = _job(job_id="job-e3", status="unknown", outcome="unknown", outcome_message="")
    cloud(
        {
            ("GET", f"{_WRITES}/job-e1"): httpx.Response(
                200,
                json={"application_id": "example-agent", "agent": "support", "job": legacy_empty},
            ),
            ("GET", f"{_WRITES}/job-e2"): httpx.Response(
                200,
                json={"application_id": "example-agent", "agent": "support", "job": legacy_spaces},
            ),
            ("GET", f"{_WRITES}/job-e3"): httpx.Response(
                200,
                json={"application_id": "example-agent", "agent": "support", "job": modern_empty},
            ),
        }
    )

    for job_id, expected_status_line in (
        ("job-e1", "  Status:            "),
        ("job-e2", "  Status:               "),
        ("job-e3", "  Status:            "),
    ):
        code, out, _ = _text(["writes", "show", "--application", "example-agent", job_id], capsys)
        assert code == 0
        assert out.splitlines()[0] == f"Case-writing job {job_id}: unknown"
        assert expected_status_line in out.splitlines()


def test_write_and_writes_show_help_document_exit_4(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as write_exit:
        main(["cloud", "cases", "write", "--help"])
    assert write_exit.value.code == 0
    write_help = " ".join(capsys.readouterr().out.split())
    assert "exits 1" in write_help
    assert "exits 3" in write_help
    assert "exits 4" in write_help

    with pytest.raises(SystemExit) as show_exit:
        main(["cloud", "cases", "writes", "show", "--help"])
    assert show_exit.value.code == 0
    show_help = " ".join(capsys.readouterr().out.split())
    assert "exits 1" in show_help
    assert "exits 4" in show_help


@pytest.mark.parametrize("extra_outcome", [{}, {"outcome": "future_value"}, {"outcome": "running"}])
def test_absent_or_unrecognized_cloud_outcome_matches_legacy_count_behaviour(
    cloud, capsys: pytest.CaptureFixture[str], extra_outcome: dict[str, Any]
) -> None:
    cases_matrix = [
        (
            "job-prop",
            _job(
                job_id="job-prop",
                status="succeeded",
                case_proposals={
                    "state": "proposed",
                    "code": None,
                    "message": None,
                    "cases": {"proposed": 4, "waiting": 0, "refused": 0},
                    "suite_id": "support",
                },
                **extra_outcome,
            ),
            0,
            "cases_proposed",
            "finished, 4 proposed for review",
            "  Cases:             4 proposed, 0 waiting, 0 refused (suite support)",
        ),
        (
            "job-wait",
            _job(
                job_id="job-wait",
                status="succeeded",
                case_proposals={
                    "state": "waiting",
                    "code": None,
                    "message": None,
                    "cases": {"proposed": 0, "waiting": 2, "refused": 0},
                },
                **extra_outcome,
            ),
            0,
            "cases_waiting",
            "finished, 2 waiting to be proposed",
            "  Cases:             0 proposed, 2 waiting, 0 refused",
        ),
        (
            "job-none",
            _job(
                job_id="job-none",
                status="succeeded",
                case_proposals={
                    "state": "proposed",
                    "code": None,
                    "message": None,
                    "cases": {"proposed": 0, "waiting": 0, "refused": 0},
                },
                **extra_outcome,
            ),
            1,
            "no_cases",
            "finished, but no case came of it",
            "  Why:               Compass proposed no case and gave no reason.",
        ),
        (
            "job-null",
            _job(job_id="job-null", status="succeeded", case_proposals=None, **extra_outcome),
            1,
            "no_cases",
            "finished, but no case came of it",
            None,
        ),
    ]
    routes = {
        ("GET", f"{_WRITES}/{job_id}"): httpx.Response(
            200, json={"application_id": "example-agent", "agent": "support", "job": job}
        )
        for job_id, job, *_ in cases_matrix
    }
    routes[("GET", f"{_WRITES}/job-null-status")] = httpx.Response(
        200,
        json={
            "application_id": "example-agent",
            "agent": "support",
            "job": _job(job_id="job-null-status", status=None),  # type: ignore[arg-type]
        },
    )
    cloud(routes)

    for job_id, _job_data, expected_exit, expected_outcome, headline, expected_line in cases_matrix:
        code, out, _ = _text(["writes", "show", "--application", "example-agent", job_id], capsys)
        assert code == expected_exit
        assert out.splitlines()[0] == f"Case-writing job {job_id}: {headline}"
        assert "  Result:" not in out
        assert "  Agent cases:" not in out
        if expected_line is not None:
            assert expected_line in out
        code, payload = _json(["writes", "show", "--application", "example-agent", job_id], capsys)
        assert code == expected_exit
        assert payload["outcome"] == expected_outcome

    # Absent outcome with status None stays identical to legacy behaviour ("running", headline "-").
    code, out, _ = _text(
        ["writes", "show", "--application", "example-agent", "job-null-status"], capsys
    )
    assert code == 0
    assert out.splitlines()[0] == "Case-writing job job-null-status: -"
    code, payload = _json(
        ["writes", "show", "--application", "example-agent", "job-null-status"], capsys
    )
    assert code == 0
    assert payload["outcome"] == "running"


def test_wait_stops_with_zero_polls_on_finished_unknown_and_failed_jobs(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    unreadable = _job(
        job_id="job-u1",
        status="succeeded",
        outcome="unknown",
        outcome_message="Compass finished this job without saying what came of it.",
        finished_at="2026-12-12T09:10:00Z",
        case_proposals=None,
    )
    failed_proposed = _job(
        job_id="job-failed",
        status="failed",
        outcome="cases_proposed",
        finished_at="2026-12-12T09:10:00Z",
        error={"code": "job_error", "message": "Job failed."},
    )
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): httpx.Response(
                200, json={**_estimate(), "replayed": True, "job": unreadable}
            ),
            ("GET", f"{_WRITES}/job-u1"): httpx.Response(
                200, json={"application_id": "example-agent", "agent": "support", "job": unreadable}
            ),
            ("GET", f"{_WRITES}/job-failed"): httpx.Response(
                200,
                json={
                    "application_id": "example-agent",
                    "agent": "support",
                    "job": failed_proposed,
                },
            ),
        }
    )

    # 1. Already succeeded + unknown: 0 extra polls (1 GET total), exits 4.
    code, out, err = _text(
        ["writes", "show", "--application", "example-agent", "job-u1", "--wait"], capsys
    )
    assert code == 4
    assert fake.sleeps == []
    assert sum(1 for r in fake.requests if r.url.path == f"{_WRITES}/job-u1") == 1
    assert err == ""
    assert out.splitlines()[0] == (
        "Case-writing job job-u1: finished, but its result couldn't be read"
    )

    # 2. Replayed start returning succeeded + unknown with --wait: 0 follow GETs, exits 4.
    code, payload = _json([*_WRITE, "--at-most-usd", "10", "--yes", "--wait"], capsys)
    assert code == 4
    assert payload["ok"] is True
    assert payload["replayed"] is True
    assert payload["outcome"] == "unknown"
    assert fake.sleeps == []
    assert sum(1 for r in fake.requests if r.url.path == f"{_WRITES}/job-u1") == 1

    # 3. Failed job with Cloud outcome cases_proposed: 0 extra polls, exits 1.
    code, payload = _json(
        ["writes", "show", "--application", "example-agent", "job-failed", "--wait"], capsys
    )
    assert code == 1
    assert payload["outcome"] == "failed"
    assert fake.sleeps == []
    assert sum(1 for r in fake.requests if r.url.path == f"{_WRITES}/job-failed") == 1


def test_wait_polls_null_and_unknown_status_until_finished_unknown(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    no_status = _job(
        status=None,  # type: ignore[arg-type]
        outcome="unknown",
        outcome_message="Compass's answer gives no status Cloud can read.",
    )
    unknown_status = _job(
        status="unknown",
        outcome="unknown",
        outcome_message="Cloud couldn't read the job's current status.",
    )
    unreadable = _job(
        status="succeeded",
        outcome="unknown",
        outcome_message="Compass finished this job without saying what came of it.",
        finished_at="2026-12-12T09:10:00Z",
        case_proposals=None,
    )
    reads = iter(
        [
            httpx.Response(
                200, json={"application_id": "example-agent", "agent": "support", "job": no_status}
            ),
            httpx.Response(
                200,
                json={"application_id": "example-agent", "agent": "support", "job": unknown_status},
            ),
            httpx.Response(
                200, json={"application_id": "example-agent", "agent": "support", "job": unreadable}
            ),
        ]
    )
    fake = cloud({("GET", f"{_WRITES}/job-1"): lambda _request: next(reads)})

    code, out, err = _text(
        ["writes", "show", "--application", "example-agent", "job-1", "--wait"], capsys
    )
    assert code == 4
    assert fake.sleeps == [3.0, 3.0]
    assert sum(1 for r in fake.requests if r.url.path == f"{_WRITES}/job-1") == 3
    assert err.count("job job-1: unknown.") == 1
    assert "job job-1: finished, but its result couldn't be read." in err
    assert "  Result:            Compass finished this job without saying what came of it." in out


def test_writes_list_with_succeeded_unknown_job_exits_0_and_renders_truthfully(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    unreadable = _job(
        job_id="job-u1",
        status="succeeded",
        outcome="unknown",
        outcome_message="Compass finished this job without saying what came of it.",
        finished_at="2026-12-12T09:10:00Z",
        case_proposals={
            "state": "proposed",
            "code": None,
            "message": None,
            "cases": {"proposed": 5, "waiting": 0, "refused": 0},
        },
    )
    cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_estimate()),
            ("POST", _WRITES): httpx.Response(
                202, json={**_estimate(), "replayed": False, "job": unreadable}
            ),
            ("GET", f"{_WRITES}/job-u1"): httpx.Response(
                200, json={"application_id": "example-agent", "agent": "support", "job": unreadable}
            ),
        }
    )

    assert _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)[0] == 4
    code, payload = _json(["writes", "list", "--application", "example-agent"], capsys)
    assert code == 0
    assert payload["result"]["items"][0]["outcome"] == "unknown"
    code, out, _ = _text(["writes", "list", "--application", "example-agent"], capsys)
    assert code == 0
    assert "Case-writing job job-u1: finished, but its result couldn't be read" in out
    assert "  Result:            Compass finished this job without saying what came of it." in out
    assert "  Agent cases:       5 proposed, 0 waiting, 0 refused" in out
    assert (
        "This job is finished, so running the command again won't change this job's answer; "
        "run `cayu cloud cases list --application example-agent` to see proposed cases waiting "
        "for review."
    ) in out


def test_held_with_succeeded_unknown_blocking_job_keeps_exit_3(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    unreadable = _job(
        job_id="job-u1",
        status="succeeded",
        outcome="unknown",
        outcome_message="Compass finished this job without saying what came of it.",
        finished_at="2026-12-12T09:10:00Z",
        case_proposals=None,
    )
    cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate()),
            ("POST", _WRITES): httpx.Response(
                202,
                json={
                    **_guarded_estimate(),
                    "cost": None,
                    "started": False,
                    "replayed": False,
                    "held": True,
                    "job": unreadable,
                },
            ),
        }
    )

    code, payload = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)
    assert code == 3
    assert payload["held"] is True
    assert payload["outcome"] == "unknown"
    code, out, _ = _text([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)
    assert code == 3
    assert "An unfinished job blocked this start." in out
    assert "Case-writing job job-u1: finished, but its result couldn't be read" in out
    assert (
        "Run `cayu cloud cases list --application example-agent` to see proposed cases waiting "
        "for review."
    ) in out
    assert "running the command again" not in out


def test_checked_earlier_only_with_succeeded_unknown_keeps_exit_3(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    unreadable = _job(
        job_id="job-u1",
        status="succeeded",
        outcome="unknown",
        outcome_message="Compass finished this job without saying what came of it.",
        finished_at="2026-12-12T09:10:00Z",
        case_proposals=None,
    )
    second_window = ("2026-12-01T09:00:00Z", "2026-12-12T09:00:00Z")
    replayed = httpx.Response(
        202,
        json={
            **_guarded_estimate(),
            "cost": None,
            "started": False,
            "replayed": True,
            "held": False,
            "job": unreadable,
        },
    )
    post_answers = iter(
        [
            httpx.Response(504, json={"detail": {"code": "compass_outcome_unknown"}}),
            replayed,
            httpx.Response(504, json={"detail": {"code": "compass_outcome_unknown"}}),
            replayed,
        ]
    )
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate()),
            ("POST", _WRITES): lambda _request: next(post_answers),
        }
    )
    second_args = [
        "write",
        "--application",
        "example-agent",
        "--since",
        second_window[0],
        "--until",
        second_window[1],
        "--at-most-usd",
        "10",
        "--yes",
    ]

    assert _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)[0] == 2
    code, payload = _json(second_args, capsys)
    assert code == 3
    assert payload["checked_earlier_only"] is True
    assert payload["earlier_requests"][0]["outcome"] == "unknown"

    assert _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)[0] == 2
    code, out, _ = _text(second_args, capsys)
    assert code == 3
    assert "Your new request was NOT started." in out
    assert "Case-writing job job-u1: finished, but its result couldn't be read" in out
    assert "  Result:            Compass finished this job without saying what came of it." in out
    assert (
        "Run `cayu cloud cases list --application example-agent` to see proposed cases waiting "
        "for review."
    ) in out
    assert "running the command again" not in out
    assert sum(1 for r in fake.requests if r.url.path == _WRITES) == 4


def test_matched_recovery_of_succeeded_unknown_adopts_exit_4(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    unreadable = _job(
        job_id="job-u1",
        status="succeeded",
        outcome="unknown",
        outcome_message="Compass finished this job without saying what came of it.",
        finished_at="2026-12-12T09:10:00Z",
        case_proposals=None,
    )
    post_answers = iter(
        [
            httpx.Response(504, json={"detail": {"code": "compass_outcome_unknown"}}),
            httpx.Response(
                202,
                json={
                    **_guarded_estimate(),
                    "cost": None,
                    "started": False,
                    "replayed": True,
                    "held": False,
                    "job": unreadable,
                },
            ),
        ]
    )
    fake = cloud(
        {
            ("GET", _ESTIMATE): httpx.Response(200, json=_guarded_estimate()),
            ("POST", _WRITES): lambda _request: next(post_answers),
        }
    )

    code, _ = _json([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)
    assert code == 2
    code, out, err = _text([*_WRITE, "--at-most-usd", "10", "--yes"], capsys)
    assert code == 4
    assert "finished, but its result couldn't be read" in err
    assert "Case-writing job job-u1: finished, but its result couldn't be read" in out
    assert "  Result:            Compass finished this job without saying what came of it." in out
    assert (
        "Run `cayu cloud cases list --application example-agent` to see proposed cases waiting "
        "for review."
    ) in out
    assert "running the command again" not in out
    assert sum(1 for r in fake.requests if r.url.path == _WRITES) == 2

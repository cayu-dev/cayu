"""`cayu cloud cases list|show|confirm|discard` over Cloud's projection of case review."""

from __future__ import annotations

import json
import shlex
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from cayu.cli import _cloud_api, main
from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_api import CloudApiClient
from cayu.cli._cloud_case_state import CaseReviewState
from cayu.cli._cloud_cli_sign_in import CliSession, CliSessionStore

_ROOT = "/v1/applications/example-agent/case-review"
_LOOKUP = "/v1/applications/example-agent/activity/runs/lookup"
_AGENTS = [{"id": "example-agent", "name": "Example agent", "lifecycle": "active"}]
_PROTOCOL = "arena-case-review-v1"
_CASE_A = "case-" + "1" * 32
_CASE_B = "case-" + "2" * 32
_RUN = "run_" + "3" * 64
_RUNS = "/v1/applications/example-agent/activity/runs"
_SESSION = "session-" + "4" * 32


def _revision(digit: str) -> str:
    return "sha256:" + digit * 64


def _card(case_id: str, digit: str, **source: object) -> dict[str, Any]:
    return {
        "case_id": case_id,
        "content_revision": _revision(digit),
        "history_revision": _revision(str(int(digit) + 5)),
        "suite_id": "support",
        "proposed_at": "2026-12-10T09:30:00Z",
        "source": {
            "kind": "reviewed_failure",
            # As the case service gives a case drawn from a reviewed failure: its session and
            # checkpoint, and no run.
            "source_id": "5" * 64,
            "session_id": _SESSION,
            "run_id": None,
            "checkpoint": 2,
            **source,
        },
        "approved_at": None,
        "reviewer": None,
    }


_SUMMARY = {
    "protocol": _PROTOCOL,
    "application_id": "example-agent",
    "pending_proposal_count": 2,
    "development_case_count": 14,
    "sealed_case_count": 7,
}


def _page(*cards: dict[str, Any], cursor: str | None = None) -> dict[str, Any]:
    return {
        "protocol": _PROTOCOL,
        "application_id": "example-agent",
        "items": list(cards),
        "next_cursor": cursor,
    }


def _receipt(decision: str, digit: str = "9") -> dict[str, Any]:
    return {
        "protocol": _PROTOCOL,
        "decision_id": digit * 64,
        "decision": decision,
        "status": "recorded",
        "decided_at": "2026-12-12T10:00:00Z",
        "reviewer": {
            "issuer": "example-issuer",
            "subject": "person",
            "organization_id": "org_example",
            "session_id": "session-review",
        },
    }


def _refusal(status: int, code: str, message: str) -> httpx.Response:
    return httpx.Response(status, json={"detail": {"code": code, "message": message}})


_Answer = httpx.Response | Callable[[httpx.Request], httpx.Response]


class _Cloud:
    def __init__(self, routes: dict[tuple[str, str], _Answer]) -> None:
        self.routes = {
            ("GET", "/v1/applications"): httpx.Response(200, json={"items": _AGENTS}),
            **routes,
        }
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        answer = self.routes.get((request.method, request.url.path))
        if answer is None:
            return httpx.Response(404, json={"detail": "Not Found"})
        return answer if isinstance(answer, httpx.Response) else answer(request)

    def decisions(self) -> list[httpx.Request]:
        return [request for request in self.requests if request.method == "POST"]

    def reads(self, path: str) -> int:
        return sum(1 for request in self.requests if request.url.path == path)


class _Arena:
    """The case service's proposals and decisions: a decision takes the case off the list, and
    the same key again answers the decision recorded under it."""

    def __init__(
        self, *cards: dict[str, Any], lose: int = 0, lose_calls: Sequence[int] = ()
    ) -> None:
        self.cards = {card["case_id"]: card for card in cards}
        self.recorded: dict[str, dict[str, Any]] = {}
        self.lose = lose
        # The decisions (counted from 1) whose answer is lost after they were recorded.
        self.lose_calls = set(lose_calls)
        self.calls = 0

    def proposals(self, _request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_page(*self.cards.values()))

    def decide(self, request: httpx.Request) -> httpx.Response:
        self.calls += 1
        key = request.headers["idempotency-key"]
        body = json.loads(request.content)
        if key not in self.recorded:
            card = self.cards.pop(body["case_id"], None)
            if card is None or card["content_revision"] != body["content_revision"]:
                return _refusal(
                    409,
                    "case_review_refused",
                    "The review snapshot changed. Reload it before a new decision.",
                )
            self.recorded[key] = _receipt(body["decision"], str(len(self.recorded) + 1))
        if self.lose or self.calls in self.lose_calls:
            self.lose = max(0, self.lose - 1)
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(200, json=self.recorded[key])

    def routes(self) -> dict[tuple[str, str], _Answer]:
        return {
            ("GET", f"{_ROOT}/proposals"): self.proposals,
            ("POST", f"{_ROOT}/decisions"): self.decide,
        }


@pytest.fixture
def cloud(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Callable[[dict[tuple[str, str], _Answer]], _Cloud]:
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "cloud-config.json"))
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    monkeypatch.delenv("CAYU_CLOUD_ORGANIZATION", raising=False)

    def install(routes: dict[tuple[str, str], _Answer]) -> _Cloud:
        fake = _Cloud(routes)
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

    return install


def _json(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, dict[str, Any]]:
    code = main(["cloud", "cases", *arguments, "--json"])
    return code, json.loads(capsys.readouterr().out)


def _text(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(["cloud", "cases", *arguments])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def _lookup(request: httpx.Request) -> httpx.Response:
    assert request.url.params["run_id"] == _RUN
    return httpx.Response(
        200,
        json={
            "status": "known",
            "reason": None,
            "run": {
                "run_id": _RUN,
                "agent_name": "support",
                "started_at": "2026-12-09T08:00:00Z",
                "lineage": "known",
                "coverage": {"lineage_known": True, "root_observed": True, "excluded_fork": False},
            },
        },
    )


def _session_runs(request: httpx.Request) -> httpx.Response:
    """The Agent's activity listing one session's runs, newest first, as Cloud summarizes each
    root run."""

    assert request.url.params["session_id"] == _SESSION

    def run(run_id: str, started_at: str) -> dict[str, Any]:
        return {
            "generation": "generation-1",
            "previous_generation": False,
            "run_id": run_id,
            "root_run_id": None,
            "parent_run_id": None,
            "session_id": _SESSION,
            "agent_name": "support",
            "status": "completed",
            "started_at": started_at,
            "ended_at": None,
            "release_id": None,
            "model_steps": 2,
            "tool_calls": 0,
            "waiting_for": [],
            "cost": [],
            "cost_complete": True,
            "runs_started": 0,
            "touches": 0,
            "stepped_in": 0,
        }

    return httpx.Response(
        200,
        json={
            "availability": {"state": "current"},
            "last_synced_at": "2026-12-12T09:00:00Z",
            "items": [
                run("run_" + "7" * 64, "2026-12-09T08:05:00+00:00"),
                run("run_" + "6" * 64, "2026-12-09T08:00:00+00:00"),
            ],
            "next_cursor": None,
        },
    )


def test_list_shows_the_counts_and_tells_proposals_apart(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", f"{_ROOT}/summary"): httpx.Response(200, json=_SUMMARY),
            ("GET", f"{_ROOT}/proposals"): httpx.Response(
                200,
                json=_page(
                    _card(_CASE_A, "1"),
                    _card(_CASE_B, "2", kind="agent_suite", session_id=None, checkpoint=None),
                    _card("case-" + "8" * 32, "3", run_id=_RUN),
                    cursor="next-page",
                ),
            ),
            ("GET", _LOOKUP): _lookup,
            ("GET", _RUNS): _session_runs,
        }
    )

    code, out, err = _text(["list", "--application", "Example agent"], capsys)

    assert code == 0, err
    lines = out.splitlines()
    assert lines[0] == (
        "Cases for Agent example-agent: 2 waiting for review; "
        "14 stored in development, 7 stored in held-out"
    )
    assert lines[1] == "Mission coverage: Coverage not checked"
    assert lines[2] == (
        "Confirmation stores cases. To require them on a mission where supported, use "
        "`cayu cloud compound start --require-confirmed-cases`."
    )
    assert lines[4].split() == ["CASE", "PROPOSED", "SUITE", "FROM"]
    assert lines[5].startswith(f"{_CASE_A}  2026-12-10 09:30:00Z  support")
    # The session's agent and its earliest run's start, from the Agent's activity.
    assert lines[5].endswith("a reviewed failure, support session started 2026-12-09 08:00:00Z")
    assert lines[6].endswith("the agent's eval suite")
    assert lines[7].endswith("a reviewed failure, support session started 2026-12-09 08:00:00Z")
    assert lines[-1] == (
        "More: `cayu cloud cases list --application example-agent --limit 20 --cursor next-page`"
    )
    (page,) = [request for request in fake.requests if request.url.path == f"{_ROOT}/proposals"]
    assert page.url.params["limit"] == "20"
    assert "acting in Organization" not in err


def test_list_sends_the_limit_given_and_shows_clouds_refusal_in_its_words(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    refusal = {"detail": [{"loc": ["query", "limit"], "msg": "Too large", "type": "invalid"}]}
    fake = cloud(
        {
            ("GET", f"{_ROOT}/summary"): httpx.Response(200, json=_SUMMARY),
            ("GET", f"{_ROOT}/proposals"): httpx.Response(422, json=refusal),
        }
    )

    code, output = _json(["list", "--application", "example-agent", "--limit", "5000"], capsys)

    assert code == 2
    assert output["error"]["message"].endswith("(query.limit): Too large")
    (page,) = [request for request in fake.requests if request.url.path == f"{_ROOT}/proposals"]
    assert page.url.params["limit"] == "5000"
    for limit in ("0", "many"):
        assert _json(["list", "--application", "example-agent", "--limit", limit], capsys)[0] == 2
    assert fake.reads(f"{_ROOT}/proposals") == 1


def test_a_decision_finds_its_case_on_the_last_page_and_sends_a_long_note(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    arena = _Arena(_card(_CASE_A, "1"))
    pages = 60

    def paged(request: httpx.Request) -> httpx.Response:
        assert "limit" not in request.url.params
        page = int(request.url.params.get("cursor", "0"))
        if page + 1 < pages:
            return httpx.Response(200, json=_page(cursor=str(page + 1)))
        return arena.proposals(request)

    fake = cloud({**arena.routes(), ("GET", f"{_ROOT}/proposals"): paged})
    note = "n" * 5000

    code, output = _json(
        ["confirm", "--application", "example-agent", _CASE_A, "--note", note], capsys
    )

    assert code == 0, output
    assert fake.reads(f"{_ROOT}/proposals") == pages
    (decision,) = fake.decisions()
    assert json.loads(decision.content)["note"] == note


def test_a_decision_stops_on_a_repeated_proposals_cursor(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud({("GET", f"{_ROOT}/proposals"): httpx.Response(200, json=_page(cursor="same"))})

    code, output = _json(["confirm", "--application", "example-agent", _CASE_A], capsys)

    assert code != 0
    assert output["error"]["category"] == "api_response_invalid"
    assert fake.reads(f"{_ROOT}/proposals") == 2
    assert fake.decisions() == []


def test_list_json_is_clouds_answers_and_the_source_sessions(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    card = _card(_CASE_A, "1")
    cloud(
        {
            ("GET", f"{_ROOT}/summary"): httpx.Response(200, json=_SUMMARY),
            ("GET", f"{_ROOT}/proposals"): httpx.Response(200, json=_page(card)),
            ("GET", _RUNS): _session_runs,
        }
    )

    code, output = _json(["list", "--application", "example-agent", "--limit", "5"], capsys)

    assert code == 0
    assert output["operation"] == "cases.list"
    assert output["result"] == {"summary": _SUMMARY, "proposals": _page(card)}
    assert output["source_sessions"] == {
        _SESSION: {
            "agent_name": "support",
            "started_at": "2026-12-09T08:00:00+00:00",
            "complete": True,
        }
    }
    assert output["next_command"] is None


@pytest.mark.parametrize(
    "activity",
    [
        httpx.Response(503, json={"detail": "unavailable"}),
        httpx.Response(
            200,
            json={"availability": None, "last_synced_at": None, "items": [], "next_cursor": None},
        ),
    ],
)
def test_a_source_the_activity_doesnt_know_shows_its_session(
    cloud, capsys: pytest.CaptureFixture[str], activity: httpx.Response
) -> None:
    cloud(
        {
            ("GET", f"{_ROOT}/summary"): httpx.Response(200, json=_SUMMARY),
            ("GET", f"{_ROOT}/proposals"): httpx.Response(200, json=_page(_card(_CASE_A, "1"))),
            ("GET", _RUNS): activity,
        }
    )

    code, out, _ = _text(["list", "--application", "example-agent"], capsys)

    assert code == 0
    assert out.splitlines()[5].endswith(f"a reviewed failure, session {_SESSION}")


def test_list_development_lists_the_confirmed_cases_with_their_ids(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    confirmed = {
        **_card(_CASE_A, "1"),
        "approved_at": "2026-12-12T10:00:00Z",
        "reviewer": "user:person",
    }
    fake = cloud(
        {
            ("GET", f"{_ROOT}/summary"): httpx.Response(200, json=_SUMMARY),
            ("GET", f"{_ROOT}/development-cases"): httpx.Response(
                200, json=_page(confirmed, cursor="more")
            ),
            ("GET", _RUNS): _session_runs,
        }
    )

    code, out, err = _text(["list", "--application", "example-agent", "--development"], capsys)

    assert code == 0, err
    lines = out.splitlines()
    assert lines[4] == "Stored in development (their content is shown to no one):"
    assert lines[6].split() == ["CASE", "CONFIRMED", "CONFIRMED", "BY", "SUITE", "FROM"]
    assert lines[7].startswith(f"{_CASE_A}  2026-12-12 10:00:00Z")
    assert "user:person" in lines[7]
    assert lines[-1] == (
        "More: `cayu cloud cases list --application example-agent --limit 20 --development "
        "--cursor more`"
    )
    assert fake.reads(f"{_ROOT}/proposals") == 0

    code, output = _json(["list", "--application", "example-agent", "--development"], capsys)
    assert code == 0
    assert output["result"] == {
        "summary": _SUMMARY,
        "development_cases": _page(confirmed, cursor="more"),
    }


def test_list_of_an_agent_without_cases_says_so(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    message = "Cases aren't set up for this agent yet."
    cloud({("GET", f"{_ROOT}/summary"): _refusal(404, "case_review_not_set_up", message)})

    code, output = _json(["list", "--application", "example-agent"], capsys)

    assert code == 2
    assert output["error"]["code"] == "case_review_not_set_up"
    assert output["error"]["message"] == f"{message} (case_review_not_set_up)"


def test_show_finds_the_revision_and_prints_input_and_assertions(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    card = _card(_CASE_A, "1")
    snapshot = {
        **card,
        "content": {
            "kind": "suite_case",
            "suite_id": "support",
            "case_id": "refund-policy",
            "question": "A customer asks for a refund\nafter 40 days.",
            "assertions": [
                {"name": "cites_policy", "revision": "v2"},
                {"name": "no_refund_promised", "revision": None},
            ],
        },
    }
    fake = cloud(
        {
            ("GET", f"{_ROOT}/proposals"): httpx.Response(
                200, json=_page(_card(_CASE_B, "2"), card)
            ),
            ("GET", f"{_ROOT}/proposals/{_CASE_A}/{_revision('1')}"): httpx.Response(
                200, json=snapshot
            ),
        }
    )

    code, out, err = _text(["show", "--application", "example-agent", _CASE_A], capsys)

    assert code == 0, err
    assert out.splitlines() == [
        f"Proposed case {_CASE_A}",
        "  Suite:    support",
        "  Proposed: 2026-12-10 09:30:00Z",
        f"  From:     a reviewed failure, session {_SESSION}",
        f"  Revision: {_revision('1')}",
        "",
        "Input:",
        "  A customer asks for a refund",
        "  after 40 days.",
        "",
        "Expected assertions:",
        "  - cites_policy (v2)",
        "  - no_refund_promised",
    ]
    assert fake.decisions() == []


def test_show_with_a_revision_reads_the_snapshot_alone_and_prints_a_portable_case(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    snapshot = {
        **_card(_CASE_A, "1"),
        "content": {"kind": "portable_case", "case": {"input": "Hello", "expected": "Hi"}},
    }
    fake = cloud(
        {
            ("GET", f"{_ROOT}/proposals/{_CASE_A}/{_revision('1')}"): httpx.Response(
                200, json=snapshot
            )
        }
    )

    code, output = _json(
        ["show", "--application", "example-agent", _CASE_A, "--revision", _revision("1")], capsys
    )

    assert code == 0
    assert output["operation"] == "cases.show"
    assert output["result"] == snapshot
    assert fake.reads(f"{_ROOT}/proposals") == 0

    code, out, _ = _text(
        ["show", "--application", "example-agent", _CASE_A, "--revision", _revision("1")], capsys
    )
    assert "Proposed input and assertions:" in out
    assert '  "input": "Hello"' in out


def test_show_of_a_case_not_waiting_says_so(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({("GET", f"{_ROOT}/proposals"): httpx.Response(200, json=_page(_card(_CASE_B, "2")))})

    code, output = _json(["show", "--application", "example-agent", _CASE_A], capsys)

    assert code == 2
    assert output["error"]["category"] == "case_not_proposed"


def test_confirm_records_each_case_on_its_listed_revisions(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    arena = _Arena(_card(_CASE_A, "1"), _card(_CASE_B, "2"))
    fake = cloud(arena.routes())

    code, out, err = _text(
        ["confirm", "--application", "example-agent", _CASE_A, _CASE_B, "--note", "Looks right."],
        capsys,
    )

    assert code == 0, err
    assert out.splitlines() == [
        f"Confirmed {_CASE_A} (decision {'1' * 64})",
        f"Confirmed {_CASE_B} (decision {'2' * 64})",
        "Confirmation stores cases. To require them on a mission where supported, use "
        "`cayu cloud compound start --require-confirmed-cases`.",
    ]
    first, second = fake.decisions()
    assert json.loads(first.content) == {
        "case_id": _CASE_A,
        "content_revision": _revision("1"),
        "history_revision": _revision("6"),
        "decision": "confirm",
        "note": "Looks right.",
    }
    assert first.headers["idempotency-key"].startswith("cayu-cli-case-")
    assert first.headers["idempotency-key"] != second.headers["idempotency-key"]
    # The proposals were read once for both cases; a decision says where it acts.
    assert fake.reads(f"{_ROOT}/proposals") == 1
    assert "acting in Organization" in err


def test_discard_sends_the_reason(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    arena = _Arena(_card(_CASE_A, "1"))
    fake = cloud(arena.routes())

    code, output = _json(
        ["discard", "--application", "example-agent", _CASE_A, "--reason", "Duplicate."], capsys
    )

    assert code == 0
    assert output["operation"] == "cases.discard"
    assert output["result"] == {
        "items": [{"case_id": _CASE_A, "receipt": _receipt("discard", "1")}]
    }
    (decision,) = fake.decisions()
    assert json.loads(decision.content)["note"] == "Duplicate."


def test_discard_needs_a_reason(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    fake = cloud({})

    assert main(["cloud", "cases", "discard", "--application", "example-agent", _CASE_A]) == 2
    capsys.readouterr()
    code, output = _json(
        ["discard", "--application", "example-agent", _CASE_A, "--reason", "  "], capsys
    )
    assert code == 2
    assert output["error"]["category"] == "invalid_input"
    assert fake.decisions() == []


def test_a_decision_on_a_case_not_waiting_decides_nothing(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(_Arena(_card(_CASE_B, "2")).routes())

    code, output = _json(["confirm", "--application", "example-agent", _CASE_B, _CASE_A], capsys)

    assert code == 2
    assert output["error"]["category"] == "case_not_proposed"
    assert fake.decisions() == []


def test_a_lost_answer_sent_again_gets_the_decision_recorded(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    arena = _Arena(_card(_CASE_A, "1"), lose=1)
    fake = cloud(arena.routes())
    command = ["discard", "--application", "example-agent", _CASE_A, "--reason", "Duplicate."]

    code, output = _json(command, capsys)

    assert code == 2
    assert output["error"]["category"] == "case_review_outcome_unknown"
    assert "Run the same command again" in output["error"]["message"]
    # Recorded, so the case is no longer listed; the kept decision goes again as it was.
    assert arena.cards == {}

    code, output = _json(command, capsys)

    assert code == 0
    assert output["result"]["items"] == [{"case_id": _CASE_A, "receipt": _receipt("discard", "1")}]
    first, second = fake.decisions()
    assert first.content == second.content
    assert first.headers["idempotency-key"] == second.headers["idempotency-key"]
    assert len(arena.recorded) == 1
    assert fake.reads(f"{_ROOT}/proposals") == 1


def test_a_refused_decision_names_the_case_and_those_recorded_before_it(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    arena = _Arena(_card(_CASE_A, "1"), _card(_CASE_B, "2"))
    routes = arena.routes()
    decide = cast(
        "Callable[[httpx.Request], httpx.Response]", routes[("POST", f"{_ROOT}/decisions")]
    )
    answers: Iterator[Callable[[httpx.Request], httpx.Response]] = iter(
        [
            decide,
            lambda _request: _refusal(
                409,
                "case_review_refused",
                "The review snapshot changed. Reload it before a new decision.",
            ),
        ]
    )
    cloud({**routes, ("POST", f"{_ROOT}/decisions"): lambda request: next(answers)(request)})

    code, output = _json(["confirm", "--application", "example-agent", _CASE_A, _CASE_B], capsys)

    assert code == 2
    assert output["error"]["code"] == "case_review_refused"
    assert output["error"]["message"] == (
        "The review snapshot changed. Reload it before a new decision. (case_review_refused) "
        f"({_CASE_B}) Recorded before it: {_CASE_A}."
    )


def test_an_api_key_is_told_to_sign_in_as_a_person(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", f"{_ROOT}/summary"): httpx.Response(
                403, json={"detail": "A signed-in Cayu Cloud user is required."}
            )
        }
    )

    code, output = _json(["list", "--application", "example-agent"], capsys)

    assert code == 2
    assert output["error"]["category"] == "person_required"
    assert "`cayu cloud login`" in output["error"]["message"]


@pytest.mark.parametrize(
    ("status", "code", "message"),
    [
        (409, "case_review_paused", "This Organization turned case review off."),
        (503, "case_review_unavailable", "Case review is unavailable. Try again later."),
        (503, "case_review_unconfigured", "Case review is not configured for this install."),
        (403, "case_review_refused", "Your membership no longer permits case review."),
        (403, "developer_required", "Only a developer or an admin reviews cases."),
    ],
)
def test_refusals_print_clouds_sentence_and_code(
    cloud, capsys: pytest.CaptureFixture[str], status: int, code: str, message: str
) -> None:
    cloud({("GET", f"{_ROOT}/summary"): _refusal(status, code, message)})

    exit_code, out, err = _text(["list", "--application", "example-agent"], capsys)

    assert exit_code == 2
    assert out == ""
    assert err.splitlines()[-1].startswith(f"Error: {message} ({code})")


def test_a_cloud_without_the_routes_says_it_doesnt_offer_case_review(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud({})

    code, output = _json(["list", "--application", "example-agent"], capsys)

    assert code == 2
    assert output["error"]["category"] == "case_review_unsupported"


def test_decisions_act_on_the_agent_and_reads_dont() -> None:
    changes = cloud_cli._CHANGING_COMMANDS
    assert changes[("cases", "confirm")] == changes[("cases", "discard")] == "agent"
    assert ("cases", "list") not in changes
    assert ("cases", "show") not in changes


def _paged_session_runs(pages: int) -> Callable[[httpx.Request], httpx.Response]:
    """A session with ``pages`` pages of runs, newest first: its first run is on the last."""

    def answer(request: httpx.Request) -> httpx.Response:
        page = int(request.url.params.get("cursor", "0"))
        started = f"2026-12-{9 - page:02d}T08:00:00Z"
        item = {
            "run_id": "run_" + str(page) * 64,
            "session_id": request.url.params["session_id"],
            "agent_name": "support",
            "started_at": started,
        }
        following = str(page + 1) if page + 1 < pages else None
        return httpx.Response(200, json={"items": [item], "next_cursor": following})

    return answer


def test_a_sessions_start_is_its_earliest_run_on_the_last_page(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    fake = cloud(
        {
            ("GET", f"{_ROOT}/summary"): httpx.Response(200, json=_SUMMARY),
            ("GET", f"{_ROOT}/proposals"): httpx.Response(200, json=_page(_card(_CASE_A, "1"))),
            ("GET", _RUNS): _paged_session_runs(2),
        }
    )

    code, out, _ = _text(["list", "--application", "example-agent"], capsys)

    assert code == 0
    assert out.splitlines()[5].endswith("support session started 2026-12-08 08:00:00Z")
    assert fake.reads(_RUNS) == 2


def test_a_session_with_more_runs_than_are_read_says_started_by(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud(
        {
            ("GET", f"{_ROOT}/summary"): httpx.Response(200, json=_SUMMARY),
            ("GET", f"{_ROOT}/proposals"): httpx.Response(200, json=_page(_card(_CASE_A, "1"))),
            ("GET", _RUNS): _paged_session_runs(9),
        }
    )

    code, out, _ = _text(["list", "--application", "example-agent"], capsys)

    assert code == 0
    # Its share of the reads, two pages: the earliest of them, and it started no later.
    assert out.splitlines()[5].endswith("support session started by 2026-12-08 08:00:00Z")


def test_lookups_are_bounded_and_rows_past_the_bound_show_their_session(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cards = [
        _card(f"case-{index:032d}", "1", session_id=f"session-{index:032d}") for index in range(50)
    ]
    fake = cloud(
        {
            ("GET", f"{_ROOT}/summary"): httpx.Response(200, json=_SUMMARY),
            ("GET", f"{_ROOT}/proposals"): httpx.Response(200, json=_page(*cards)),
            ("GET", _RUNS): _paged_session_runs(1),
        }
    )

    code, out, _ = _text(["list", "--application", "example-agent", "--limit", "50"], capsys)

    assert code == 0
    rows = out.splitlines()[5:55]
    assert fake.reads(_RUNS) == 40
    assert rows[39].endswith("support session started 2026-12-09 08:00:00Z")
    assert rows[40].endswith(f"session session-{40:032d}")


def test_a_down_activity_reader_stops_the_lookups(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cards = [
        _card(f"case-{index:032d}", "1", session_id=f"session-{index:032d}") for index in range(5)
    ]
    fake = cloud(
        {
            ("GET", f"{_ROOT}/summary"): httpx.Response(200, json=_SUMMARY),
            ("GET", f"{_ROOT}/proposals"): httpx.Response(200, json=_page(*cards)),
            ("GET", _RUNS): httpx.Response(503, json={"detail": "unavailable"}),
        }
    )

    code, _, _ = _text(["list", "--application", "example-agent"], capsys)

    assert code == 0
    assert fake.reads(_RUNS) == 1


@pytest.mark.parametrize("code", ["case_review_unavailable", "case_review_unconfigured"])
def test_a_refusal_before_the_decision_was_sent_keeps_nothing(
    cloud, capsys: pytest.CaptureFixture[str], code: str
) -> None:
    arena = _Arena(_card(_CASE_A, "1"))
    routes = arena.routes()
    fake = cloud(
        {**routes, ("POST", f"{_ROOT}/decisions"): _refusal(503, code, "Case review is down.")}
    )
    command = ["confirm", "--application", "example-agent", _CASE_A]

    exit_code, output = _json(command, capsys)
    assert exit_code == 2
    assert output["error"]["category"] != "case_review_outcome_unknown"

    # Nothing kept: the next run reads the proposals again for the case's revisions.
    _json(command, capsys)
    assert fake.reads(f"{_ROOT}/proposals") == 2


_CASE_C = "case-" + "3" * 32


def _kept() -> dict[str, dict[str, Any]]:
    """The decisions kept on this computer, by case."""

    (path,) = cloud_cli._agent_homes_directory().glob("case-review/*.json")
    return CaseReviewState(path).decisions()


def _batch(decision: str, *case_ids: str) -> list[str]:
    said = ["--note", "Looks right."] if decision == "confirm" else ["--reason", "Duplicate."]
    return [decision, "--application", "example-agent", *case_ids, *said]


@pytest.mark.parametrize("decision", ["confirm", "discard"])
def test_a_batch_whose_later_answer_was_lost_is_finished_by_the_same_command(
    cloud, capsys: pytest.CaptureFixture[str], decision: str
) -> None:
    arena = _Arena(_card(_CASE_A, "1"), _card(_CASE_B, "2"), lose_calls=[2])
    fake = cloud(arena.routes())
    command = _batch(decision, _CASE_A, _CASE_B)

    code, output = _json(command, capsys)

    assert code == 2
    assert output["error"]["category"] == "case_review_outcome_unknown"
    assert output["error"]["message"].endswith(f"Recorded before it: {_CASE_A}.")
    # Both recorded, so neither is listed any more; A's receipt is kept until B is answered.
    assert arena.cards == {}
    assert set(_kept()) == {_CASE_A, _CASE_B}

    code, output = _json(command, capsys)

    assert code == 0, output
    assert output["result"]["items"] == [
        {"case_id": _CASE_A, "receipt": _receipt(decision, "1")},
        {"case_id": _CASE_B, "receipt": _receipt(decision, "2")},
    ]
    first, second, third = fake.decisions()
    # A was answered from its kept receipt: no second decision was sent for it.
    assert json.loads(first.content)["case_id"] == _CASE_A
    assert second.content == third.content
    assert second.headers["idempotency-key"] == third.headers["idempotency-key"]
    assert len(arena.recorded) == 2
    assert fake.reads(f"{_ROOT}/proposals") == 1
    assert _kept() == {}


class _Killed(BaseException):
    """The process ending between a decision's answer and its being kept."""


def test_a_batch_killed_after_an_answer_was_received_is_finished_by_the_same_command(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    arena = _Arena(_card(_CASE_A, "1"), _card(_CASE_B, "2"))
    fake = cloud(arena.routes())
    command = _batch("confirm", _CASE_A, _CASE_B)
    answer = CaseReviewState.answer_decision

    def killed(*_args: object, **_kwargs: object) -> None:
        raise _Killed

    monkeypatch.setattr(CaseReviewState, "answer_decision", killed)
    with pytest.raises(_Killed):
        main(["cloud", "cases", *command, "--json"])
    capsys.readouterr()
    monkeypatch.setattr(CaseReviewState, "answer_decision", answer)
    # A was recorded but its receipt never kept: its decision is kept unanswered.
    assert set(_kept()) == {_CASE_A}

    code, output = _json(command, capsys)

    assert code == 0, output
    assert [item["receipt"]["decision_id"] for item in output["result"]["items"]] == [
        "1" * 64,
        "2" * 64,
    ]
    first, again, second = fake.decisions()
    # A was sent again under its key, and the case service answered the decision it recorded.
    assert first.headers["idempotency-key"] == again.headers["idempotency-key"]
    assert json.loads(second.content)["case_id"] == _CASE_B
    assert len(arena.recorded) == 2
    assert _kept() == {}


def test_another_decision_says_which_kept_decisions_wait_and_sends_none_of_them(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    arena = _Arena(_card(_CASE_A, "1"), _card(_CASE_B, "2"), _card(_CASE_C, "3"), lose_calls=[2])
    fake = cloud(arena.routes())
    batch = _batch("confirm", _CASE_A, _CASE_B)
    _json(batch, capsys)

    code = main(["cloud", "cases", *_batch("confirm", _CASE_C), "--json"])
    captured = capsys.readouterr()
    output = json.loads(captured.out)

    assert code == 0
    assert output["result"]["items"] == [{"case_id": _CASE_C, "receipt": _receipt("confirm", "3")}]
    finish = shlex.join(["cayu", "cloud", "cases", *batch])
    assert output["earlier_decisions"] == [
        {"case_ids": [_CASE_B], "decision": "confirm", "finish_command": finish}
    ]
    assert f"earlier `confirm` of {_CASE_B} was lost" in captured.err
    assert finish in captured.err
    # Only C was sent; A and B stay kept for the command that finishes them.
    assert [json.loads(request.content)["case_id"] for request in fake.decisions()[2:]] == [_CASE_C]
    assert set(_kept()) == {_CASE_A, _CASE_B}

    code, output = _json(batch, capsys)
    assert code == 0
    assert "earlier_decisions" not in output
    assert _kept() == {}


@pytest.mark.parametrize(
    ("asked", "case_id", "said"),
    [
        (_batch("discard", _CASE_B), _CASE_B, "The answer to an earlier `confirm` of case"),
        (
            _batch("discard", _CASE_A),
            _CASE_A,
            f"was confirmed by an earlier `confirm` (decision {'1' * 64})",
        ),
        (
            ["confirm", "--application", "example-agent", _CASE_B, "--note", "Another note."],
            _CASE_B,
            "The answer to an earlier `confirm` of case",
        ),
    ],
)
def test_a_decision_unlike_the_kept_one_is_refused_with_the_command_that_finishes_it(
    cloud,
    capsys: pytest.CaptureFixture[str],
    asked: list[str],
    case_id: str,
    said: str,
) -> None:
    arena = _Arena(_card(_CASE_A, "1"), _card(_CASE_B, "2"), lose_calls=[2])
    fake = cloud(arena.routes())
    batch = _batch("confirm", _CASE_A, _CASE_B)
    _json(batch, capsys)

    code, output = _json(asked, capsys)

    assert code == 2
    assert output["error"]["category"] == "case_decision_pending"
    message = output["error"]["message"]
    assert said in message
    assert case_id in message
    assert f"`{shlex.join(['cayu', 'cloud', 'cases', *batch])}`" in message
    assert message.endswith("Nothing was decided.")
    assert len(fake.decisions()) == 2
    assert set(_kept()) == {_CASE_A, _CASE_B}


def test_a_kept_decision_refused_before_the_case_service_looked_stays_kept(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    arena = _Arena(_card(_CASE_A, "1"), lose=1)
    routes = arena.routes()
    decide = cast(
        "Callable[[httpx.Request], httpx.Response]", routes[("POST", f"{_ROOT}/decisions")]
    )
    answers: Iterator[Callable[[httpx.Request], httpx.Response]] = iter(
        [
            decide,
            lambda _request: _refusal(503, "case_review_unavailable", "Case review is down."),
            decide,
        ]
    )
    fake = cloud({**routes, ("POST", f"{_ROOT}/decisions"): lambda request: next(answers)(request)})
    command = _batch("confirm", _CASE_A)
    _json(command, capsys)

    code, output = _json(command, capsys)

    assert code == 2
    assert "that decision stays kept" in output["error"]["message"]
    assert set(_kept()) == {_CASE_A}

    code, output = _json(command, capsys)
    assert code == 0
    assert output["result"]["items"] == [{"case_id": _CASE_A, "receipt": _receipt("confirm", "1")}]
    assert len(fake.decisions()) == 3
    assert _kept() == {}


def test_a_kept_decision_the_case_service_proves_unrecorded_is_dropped(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    arena = _Arena(_card(_CASE_A, "1"))
    routes = arena.routes()
    decide = cast(
        "Callable[[httpx.Request], httpx.Response]", routes[("POST", f"{_ROOT}/decisions")]
    )

    def never_reached(_request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    answers: Iterator[Callable[[httpx.Request], httpx.Response]] = iter(
        [
            never_reached,
            lambda _request: _refusal(
                409,
                "case_review_refused",
                "The proposed case changed since you opened it. Reload it before deciding.",
            ),
            decide,
        ]
    )
    fake = cloud({**routes, ("POST", f"{_ROOT}/decisions"): lambda request: next(answers)(request)})
    _json(_batch("confirm", _CASE_A), capsys)

    code, output = _json(_batch("confirm", _CASE_A), capsys)

    assert code == 2
    assert output["error"]["code"] == "case_review_refused"
    assert _kept() == {}

    # Nothing kept blocks another decision on the case: it is read and decided afresh.
    code, output = _json(_batch("discard", _CASE_A), capsys)
    assert code == 0
    assert output["result"]["items"][0]["receipt"]["decision"] == "discard"
    assert "earlier_decisions" not in output
    assert len(fake.decisions()) == 3


def test_each_persons_kept_decisions_and_keys_are_their_own(
    cloud, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    arena = _Arena(_card(_CASE_A, "1"), lose=1)
    fake = cloud(arena.routes())

    def sign_in_as(person: str) -> None:
        # A CLI sign-in through the portal, which names its person and Organization.
        session = CliSession(
            api_url="https://cloud.example",
            access_token="".join(("cayu_cli_", "fake-", person)),
            session_id="cli_" + "0" * 32,
            expires_at=4_000_000_000.0,
            logout_path="/v1/auth/cli/logout",
            authentication="oidc",
            organization_id="org_example",
            user_id=person,
        )
        sign_in = cloud_cli._SignIn(
            api_url="https://cloud.example",
            cli_sessions=CliSessionStore(tmp_path / "cli-session.json"),
            cli_session=session,
        )
        monkeypatch.setattr(cloud_cli, "_cloud_sign_in", lambda *_args, **_kwargs: sign_in)

    command = _batch("confirm", _CASE_A)
    sign_in_as("person-a")
    code, output = _json(command, capsys)
    assert code == 2
    assert output["error"]["category"] == "case_review_outcome_unknown"

    # Another person on this computer finds nothing of the first's kept: their run reads the
    # proposals for itself, and the case recorded meanwhile is no longer among them.
    sign_in_as("person-b")
    code, output = _json(command, capsys)
    assert code == 2
    assert output["error"]["category"] == "case_not_proposed"
    assert len(fake.decisions()) == 1
    assert fake.reads(f"{_ROOT}/proposals") == 2

    # The first person's run sends their kept decision again, under their own key.
    sign_in_as("person-a")
    code, output = _json(command, capsys)
    assert code == 0, output
    assert output["result"]["items"] == [{"case_id": _CASE_A, "receipt": _receipt("confirm", "1")}]
    first, again = fake.decisions()
    assert first.headers["idempotency-key"] == again.headers["idempotency-key"]
    assert len(arena.recorded) == 1


def test_a_cli_sign_in_names_its_person_and_organization_without_asking_cloud() -> None:
    session = CliSession(
        api_url="https://cloud.example",
        access_token="".join(("cayu_cli_", "fake-", "person")),
        session_id="cli_" + "0" * 32,
        expires_at=1.0,
        logout_path="/v1/auth/cli/logout",
        authentication="oidc",
        organization_id="org_example",
        user_id="person-a",
    )
    sign_in = cloud_cli._SignIn(api_url="https://cloud.example", cli_session=session)

    signed_in = cloud_cli._signed_in_as(sign_in, organization=None)

    assert (signed_in.organization_id, signed_in.user_id) == ("org_example", "person-a")
    with pytest.raises(cloud_cli.CloudAuthError) as refused:
        cloud_cli._signed_in_as(sign_in, organization="org_other")
    assert refused.value.category == "organization_unavailable"


@pytest.mark.parametrize(
    ("mission_coverage", "expected_coverage", "expect_warning"),
    [
        (
            {
                "status": "declared_only",
                "release_id": "rel-example-1",
                "eval_target": None,
                "eligible_development_count": 0,
                "eligible_held_out_count": 0,
                "reason": "declared_suite_only",
                "summary": "A mission uses the Release's own tests. It runs 0 cases from review.",
            },
            "Mission coverage: A mission uses the Release's own tests. "
            "It runs 0 cases from review.",
            True,
        ),
        (
            {
                "status": "unchecked",
                "release_id": None,
                "eval_target": None,
                "eligible_development_count": None,
                "eligible_held_out_count": None,
                "reason": "no_selected_release",
                "summary": "Coverage not checked",
            },
            "Mission coverage: Coverage not checked",
            True,
        ),
        (
            {"status": "future_mode", "eligible_development_count": 0},
            "Mission coverage: Coverage not checked",
            True,
        ),
        (
            {
                "status": "checked",
                "eligible_development_count": True,
                "eligible_held_out_count": 2,
            },
            "Mission coverage: Coverage not checked",
            True,
        ),
        (
            {
                "status": "checked",
                "eligible_development_count": -1,
                "eligible_held_out_count": 2,
            },
            "Mission coverage: Coverage not checked",
            True,
        ),
        (
            {
                "status": "checked",
                "release_id": "rel-example-1",
                "eval_target": "default",
                "eligible_development_count": 3,
                "eligible_held_out_count": 2,
                "reason": None,
            },
            "Mission coverage: 3 development, 2 held-out",
            False,
        ),
    ],
)
def test_list_renders_mission_coverage_and_preserves_json(
    cloud,
    capsys: pytest.CaptureFixture[str],
    mission_coverage: dict[str, Any],
    expected_coverage: str,
    expect_warning: bool,
) -> None:
    summary = {**_SUMMARY, "mission_coverage": mission_coverage}
    cloud(
        {
            ("GET", f"{_ROOT}/summary"): httpx.Response(200, json=summary),
            ("GET", f"{_ROOT}/proposals"): httpx.Response(200, json=_page()),
        }
    )

    code, out, err = _text(["list", "--application", "example-agent"], capsys)
    assert code == 0, err
    lines = out.splitlines()
    assert lines[0] == (
        "Cases for Agent example-agent: 2 waiting for review; "
        "14 stored in development, 7 stored in held-out"
    )
    assert lines[1] == expected_coverage
    warning = (
        "Confirmation stores cases. To require them on a mission where supported, use "
        "`cayu cloud compound start --require-confirmed-cases`."
    )
    assert (warning in lines) is expect_warning

    code, payload = _json(["list", "--application", "example-agent"], capsys)
    assert code == 0
    assert payload["result"]["summary"]["mission_coverage"] == mission_coverage


def test_edit_retries_the_same_snapshot_without_deciding(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    receipt = {
        "case_id": _CASE_A,
        "reviewed_revision": _revision("1"),
        "content_revision": _revision("2"),
        "history_revision": _revision("7"),
    }
    calls = 0

    def edit(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ReadTimeout("lost")
        return httpx.Response(200, json=receipt)

    fake = cloud({("POST", f"{_ROOT}/edits"): edit})
    command = [
        "edit",
        "--application",
        "example-agent",
        _CASE_A,
        "--revision",
        _revision("1"),
        "--history-revision",
        _revision("6"),
        "--expected-answer",
        "1.20",
        "--note",
        "Keep decimals",
    ]
    code, output = _json(command, capsys)
    assert code == 2 and output["error"]["category"] == "case_review_outcome_unknown"
    code, output = _json(command, capsys)
    assert code == 0 and output["operation"] == "cases.edit" and output["result"] == receipt
    first, second = fake.decisions()
    assert first.headers["idempotency-key"] == second.headers["idempotency-key"]
    assert first.content == second.content
    assert json.loads(first.content) == {
        "case_id": _CASE_A,
        "content_revision": _revision("1"),
        "history_revision": _revision("6"),
        "expected_answer": "1.20",
        "note": "Keep decimals",
    }
    code, out, _ = _text(command, capsys)
    assert code == 0 and "pending" in out and _revision("2") in out


def test_edited_case_requires_explicit_confirmation_before_any_batch_write(
    cloud, capsys: pytest.CaptureFixture[str]
) -> None:
    edited = dict(_card(_CASE_B, "2"), edited_from_revision=_revision("1"))
    arena = _Arena(_card(_CASE_A, "1"), edited)
    fake = cloud(
        {
            **arena.routes(),
            ("GET", f"{_ROOT}/proposals/{_CASE_B}/{_revision('2')}"): httpx.Response(
                200, json=edited
            ),
        }
    )
    command = ["confirm", "--application", "example-agent", _CASE_B]
    code, output = _json([*command, _CASE_A], capsys)
    assert code == 2 and output["error"]["category"] == "case_revision_required"
    assert not fake.decisions()
    code, _ = _json([*command, "--revision", _revision("2")], capsys)
    assert code == 0
    assert json.loads(fake.decisions()[0].content)["content_revision"] == _revision("2")


def test_discard_after_edit_still_works(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    arena = _Arena(dict(_card(_CASE_A, "2"), edited_from_revision=_revision("1")))
    fake = cloud(arena.routes())
    code, _ = _json(
        ["discard", "--application", "example-agent", _CASE_A, "--reason", "Duplicate."], capsys
    )
    assert code == 0
    assert json.loads(fake.decisions()[0].content)["content_revision"] == _revision("2")


def test_only_edit_is_missing_on_an_older_cloud(cloud, capsys: pytest.CaptureFixture[str]) -> None:
    cloud({})
    code, result = _json(
        [
            "edit",
            "--application",
            "example-agent",
            _CASE_A,
            "--revision",
            _revision("1"),
            "--history-revision",
            _revision("6"),
            "--expected-answer",
            "1.20",
        ],
        capsys,
    )
    assert code == 2 and result["error"]["category"] == "case_edit_unsupported"


def test_private_example_follows_confirmation_only_and_never_enters_recovery(
    cloud, monkeypatch, capsys, tmp_path
):
    import io

    arena = _Arena(_card(_CASE_A, "1"))

    def save(request):
        assert json.loads(request.content) == dict(
            decision_id="1" * 64, wrong_example="private-negative"
        )
        return httpx.Response(
            200, json=dict(status="recorded", decision_id="1" * 64, extra="private-negative")
        )

    fake = cloud({**arena.routes(), ("POST", f"{_ROOT}/wrong-example"): save})
    monkeypatch.setattr("sys.stdin", io.StringIO("private-negative\n"))
    code, out, err = _text(
        ["confirm", "--application", "example-agent", _CASE_A, "--wrong-example-stdin"], capsys
    )
    assert code == 0 and "verified controls" in out, err
    assert "private-negative" not in out + err
    assert b"private-negative" not in fake.decisions()[0].content
    assert len(fake.decisions()) == 2
    for path in tmp_path.rglob("*"):
        if path.is_file():
            assert b"private-negative" not in path.read_bytes()
    monkeypatch.setattr("sys.stdin", io.StringIO("private-negative\n"))
    code, result = _json(
        ["add-wrong-example", "--application", "example-agent", "--decision", "1" * 64], capsys
    )
    assert code == 0 and "private-negative" not in str(result)
    assert arena.calls == 1


def test_confirm_keeps_missing_control_receipt_and_explains_recovery(cloud, capsys):
    arena = _Arena(_card(_CASE_A, "1"))
    cloud(
        {
            **arena.routes(),
            ("POST", f"{_ROOT}/decisions"): httpx.Response(
                200, json=dict(_receipt("confirm"), mission_control="missing_wrong")
            ),
        }
    )
    code, out, err = _text(["confirm", "--application", "example-agent", _CASE_A], capsys)
    assert code == 0, err
    assert "cannot gate a mission" in out
    assert "cases add-wrong-example --application example-agent --decision " + "9" * 64 in out


@pytest.mark.parametrize(
    ("reply", "control", "guidance"),
    [
        (200, "ready", "verified controls"),
        (422, "missing_wrong", "was not attached"),
        (503, "unknown", "could not be verified"),
        ("unavailable", "missing_wrong", "was not attached"),
        ("connect", "missing_wrong", "was not attached"),
        ("lost", "unknown", "could not be verified"),
        ("unmatched", "unknown", "could not be verified"),
    ],
)
def test_confirm_reports_the_result_of_attaching_the_example(
    cloud, monkeypatch, capsys, reply, control, guidance
):
    import io

    receipt = dict(_receipt("confirm"), mission_control="missing_wrong")
    decision = receipt["decision_id"]

    def upload(request):
        if reply == "connect":
            raise httpx.ConnectTimeout("private-negative")
        if reply == "lost":
            raise httpx.ReadTimeout("private-negative")
        if reply == "unavailable":
            return _refusal(503, "case_review_unavailable", "private-negative")
        if reply == "unmatched":
            return httpx.Response(200, json=dict(status="recorded", decision_id="0" * 64))
        if reply == 200:
            return httpx.Response(200, json=dict(status="recorded", decision_id=decision))
        return httpx.Response(reply, json={"detail": "private-negative"})

    fake = cloud(
        {
            ("GET", f"{_ROOT}/proposals/{_CASE_A}/{_revision('1')}"): httpx.Response(
                200, json=_card(_CASE_A, "1")
            ),
            ("POST", f"{_ROOT}/decisions"): httpx.Response(200, json=receipt),
            ("POST", f"{_ROOT}/wrong-example"): upload,
        }
    )
    monkeypatch.setattr("sys.stdin", io.StringIO("private-negative"))
    code, output = _json(
        [
            "confirm",
            "--application",
            "example-agent",
            _CASE_A,
            "--revision",
            _revision("1"),
            "--wrong-example-stdin",
        ],
        capsys,
    )
    assert code == 0 and "private-negative" not in str(output)
    (item,) = output["result"]["items"]
    assert item["receipt"] == dict(receipt, mission_control=control)
    assert guidance in item["mission_guidance"]
    if control == "unknown":
        assert "same wrong example" in item["mission_guidance"]
    if reply != 200:
        assert "confirmation was recorded" in item["mission_guidance"]
        assert (
            f"cases add-wrong-example --application example-agent --decision {decision} < answer.txt"
            in item["mission_guidance"]
        )
    assert len(fake.decisions()) == 2


def test_private_example_failure_does_not_retry_confirmation(cloud, monkeypatch, capsys):
    import io

    arena = _Arena(_card(_CASE_A, "1"))
    cloud(
        {
            **arena.routes(),
            ("POST", f"{_ROOT}/wrong-example"): httpx.Response(
                422, json={"detail": "private-negative"}
            ),
        }
    )
    monkeypatch.setattr("sys.stdin", io.StringIO("private-negative"))
    code, out, err = _text(
        ["confirm", "--application", "example-agent", _CASE_A, "--wrong-example-stdin"], capsys
    )
    assert code == 0 and "Confirmed" in out and "add-wrong-example" in out
    assert "private-negative" not in out + err
    assert arena.calls == 1
    monkeypatch.setattr("sys.stdin", io.StringIO("private-negative"))
    code, result = _json(
        ["add-wrong-example", "--application", "example-agent", "--decision", "1" * 64], capsys
    )
    assert code != 0 and "private-negative" not in str(result)


def test_partial_confirmation_still_shows_missing_example_receipt(cloud, capsys):
    arena = _Arena(_card(_CASE_A, "1"), _card(_CASE_B, "2"))
    replies = iter(
        [
            httpx.Response(200, json=dict(_receipt("confirm"), mission_control="missing_wrong")),
            _refusal(409, "case_review_refused", "The review snapshot changed."),
        ]
    )
    cloud({**arena.routes(), ("POST", f"{_ROOT}/decisions"): lambda _: next(replies)})
    code, output = _json(_batch("confirm", _CASE_A, _CASE_B), capsys)
    assert code == 2
    message = output["error"]["message"]
    assert (
        _CASE_A in message
        and "add-wrong-example --application example-agent --decision " + "9" * 64 in message
    )


def test_auth_ends_after_confirming_without_losing_receipt(cloud, capsys, monkeypatch):
    import io

    from cayu.cli._cloud_auth import CloudAuthError

    def ended(_):
        raise CloudAuthError("login_required", "Sign in again.")

    arena = _Arena(_card(_CASE_A, "1"))
    cloud({**arena.routes(), ("POST", f"{_ROOT}/wrong-example"): ended})
    monkeypatch.setattr("sys.stdin", io.StringIO("private-negative"))
    code, out, err = _text(
        ["confirm", "--application", "example-agent", _CASE_A, "--wrong-example-stdin"], capsys
    )
    assert (
        code == 0
        and "Confirmed" in out
        and "cayu cloud login --api-url https://cloud.example" in out
        and "add-wrong-example" in out
    ), err


def test_retry_example_needs_a_person_and_checks_wire_size(cloud, capsys, monkeypatch):
    import io

    fake = cloud(
        {
            ("POST", f"{_ROOT}/wrong-example"): httpx.Response(
                403, json={"detail": "private-negative"}
            )
        }
    )
    args = ["add-wrong-example", "--application", "example-agent", "--decision", "2" * 64]
    monkeypatch.setattr("sys.stdin", io.StringIO("é" * 12000))
    code, _, err = _text(args, capsys)
    assert code != 0 and "64 KiB" in err and not fake.decisions()
    monkeypatch.setattr("sys.stdin", io.StringIO("private-negative"))
    code, result = _json(args, capsys)
    assert code == 2 and result["error"]["category"] == "person_required"
    assert "private-negative" not in str(result)
    assert "cayu cloud login --api-url https://cloud.example" in result["error"]["message"]

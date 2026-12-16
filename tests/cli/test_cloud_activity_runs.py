"""`cayu cloud activity runs` over Cloud's list of an Agent's runs and their cost."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs

import httpx
import pytest

from cayu.cli import _cloud_api, main
from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_activity_runs import totals
from cayu.cli._cloud_api import CloudApiClient

_RUNS = "/v1/applications/my-agent/activity/runs"
_AGENTS = {"items": [{"id": "my-agent", "name": "My Agent"}]}


def _run(
    run_id: str,
    started_at: str,
    cost: list[tuple[str, str]],
    *,
    complete: bool = True,
    session: str = "session-a",
    **changes: Any,
) -> dict[str, Any]:
    return {
        "generation": "generation-1",
        "run_id": run_id,
        "root_run_id": run_id,
        "parent_run_id": None,
        "session_id": session,
        "agent_name": "support",
        "status": "completed",
        "started_at": started_at,
        "ended_at": None,
        "release_id": "release-1",
        "model_steps": 3,
        "tool_calls": 2,
        "cost": [{"currency": currency, "amount": amount} for currency, amount in cost],
        "cost_complete": complete,
        **changes,
    }


class _Cloud:
    """Cloud's runs route: answers ``pages`` in turn, keyed by the cursor each one follows."""

    def __init__(self, pages: list[list[dict[str, Any]]] | httpx.Response) -> None:
        self.pages = pages
        self.availability = "ready"
        self.queries: list[dict[str, list[str]]] = []
        # Answers each query itself, when a test sets it.
        self.answer: Callable[[dict[str, list[str]]], httpx.Response] | None = None

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/applications":
            return httpx.Response(200, json=_AGENTS)
        assert request.url.path == _RUNS
        query = parse_qs(request.url.query.decode())
        self.queries.append(query)
        if isinstance(self.pages, httpx.Response):
            return self.pages
        if self.answer is not None:
            return self.answer(query)
        index = int(query["cursor"][0].removeprefix("page-")) if "cursor" in query else 0
        last = index == len(self.pages) - 1
        items = self.pages[index]
        following = None if last else f"page-{index + 1}"
        if "limit" in query and int(query["limit"][0]) < len(items):
            # A page cut short goes on from inside it, which this fake only names.
            items, following = items[: int(query["limit"][0])], f"inside-{index}"
        return httpx.Response(
            200,
            json={
                "availability": self.availability,
                "last_synced_at": "2026-12-04T00:00:00+00:00",
                "items": items,
                "next_cursor": following,
            },
        )


@pytest.fixture
def cloud(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[..., _Cloud]:
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "cloud-config.json"))
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)

    def install(pages: list[list[dict[str, Any]]] | httpx.Response) -> _Cloud:
        fake = _Cloud(pages)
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
        return fake

    return install


def _cli(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> tuple[int, str, str]:
    code = main(["cloud", "activity", "runs", "--application", "My Agent", *arguments])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


# Newest first, as Cloud lists them. run-3 started on the 3rd at +09:00, the 2nd in UTC.
_MIXED = [
    [
        _run("run-4", "2026-12-03T22:00:00+00:00", [("USD", "0.50"), ("EUR", "0.10")]),
        _run("run-3", "2026-12-03T08:30:00+09:00", [("USD", "1.25")], complete=False),
    ],
    [
        _run("run-2", "2026-12-02T20:00:00+00:00", [("USD", "0.000001")]),
        _run("run-1", "2026-12-01T23:00:00+00:00", [("EUR", "2.00")]),
    ],
]


def test_runs_follow_every_cursor_and_total_by_day_and_overall(cloud, capsys) -> None:
    fake = cloud(_MIXED)

    code, out, _ = _cli(["--json"], capsys)

    assert code == 0, out
    answer = json.loads(out)
    assert answer["ok"] is True and answer["operation"] == "activity.runs"
    result = answer["result"]
    assert result["schema_version"] == 1
    assert result["application_id"] == "my-agent"
    assert [item["run_id"] for item in result["items"]] == ["run-4", "run-3", "run-2", "run-1"]
    assert result["items"][0] == _MIXED[0][0]
    assert result["pages"] == 2 and result["complete"] is True
    assert result["next_cursor"] is None
    assert result["availability"] == "ready"
    assert [query.get("cursor") for query in fake.queries] == [None, ["page-1"]]
    # Each page is the size Cloud gives when none is asked for.
    assert all("limit" not in query for query in fake.queries)
    assert result["totals"] == {
        "runs": 4,
        "runs_cost_incomplete": 1,
        "cost_complete": False,
        "cost": [
            {"currency": "EUR", "amount": "2.10"},
            {"currency": "USD", "amount": "1.750001"},
        ],
        "runs_within_another": 0,
        "by_day": [
            {
                "day": "2026-12-01",
                "runs": 1,
                "runs_cost_incomplete": 0,
                "cost_complete": True,
                "cost": [{"currency": "EUR", "amount": "2.00"}],
            },
            {
                "day": "2026-12-02",
                "runs": 2,
                "runs_cost_incomplete": 1,
                "cost_complete": False,
                "cost": [{"currency": "USD", "amount": "1.250001"}],
            },
            {
                "day": "2026-12-03",
                "runs": 1,
                "runs_cost_incomplete": 0,
                "cost_complete": True,
                "cost": [
                    {"currency": "EUR", "amount": "0.10"},
                    {"currency": "USD", "amount": "0.50"},
                ],
            },
        ],
    }


def test_the_table_never_calls_a_partial_sum_the_total(cloud, capsys) -> None:
    cloud(_MIXED)

    code, out, _ = _cli([], capsys)

    assert code == 0, out
    lines = out.splitlines()
    assert lines[0].split() == ["STARTED", "SESSION", "AGENT", "STATUS", "STEPS", "TOOLS", "COST"]
    assert lines[1].startswith("2026-12-03 22:00:00Z  session-a  support  completed")
    assert lines[1].endswith("0.50 USD, 0.10 EUR")
    assert lines[2].endswith("at least 1.25 USD")
    assert "2026-12-02  2     1           at least 1.250001 USD" in lines
    assert "2026-12-01  1     0           2.00 EUR" in lines
    assert (
        "Total: 4 runs, at least 2.10 EUR, 1.750001 USD (1 runs without a complete cost)" in lines
    )
    assert "More:" not in out


def test_total_prints_only_the_totals(cloud, capsys) -> None:
    cloud(_MIXED)

    code, out, _ = _cli(["--total"], capsys)

    assert code == 0, out
    assert "STARTED" not in out and "run-4" not in out
    assert out.startswith("By UTC day the run started:\nDAY")
    assert "Total: 4 runs" in out


def test_complete_costs_make_a_plain_total(cloud, capsys) -> None:
    cloud([[_run("run-1", "2026-12-03T10:00:00+00:00", [("USD", "0.10")])]])

    code, out, _ = _cli(["--total"], capsys)

    assert code == 0, out
    assert out.splitlines()[-1] == "Total: 1 runs, 0.10 USD"


def test_limit_stops_with_a_cursor_and_says_so_far(cloud, capsys) -> None:
    fake = cloud(_MIXED)

    code, out, _ = _cli(["--limit", "2", "--json"], capsys)

    assert code == 0, out
    result = json.loads(out)["result"]
    assert [item["run_id"] for item in result["items"]] == ["run-4", "run-3"]
    assert result["complete"] is False and result["next_cursor"] == "page-1"
    assert "limit" not in fake.queries[0] and len(fake.queries) == 1

    code, out, _ = _cli(["--limit", "2"], capsys)
    assert "Total so far: 2 runs" in out
    assert out.splitlines()[-1] == "More: --cursor page-1"

    code, out, _ = _cli(["--cursor", "page-1", "--json"], capsys)
    result = json.loads(out)["result"]
    assert [item["run_id"] for item in result["items"]] == ["run-2", "run-1"]
    assert fake.queries[-1]["cursor"] == ["page-1"]


def test_since_stops_reading_and_until_skips_newer_runs(cloud, capsys) -> None:
    pages = [*_MIXED, [_run("run-0", "2026-11-30T00:00:00+00:00", [("USD", "9")])]]
    fake = cloud(pages)

    code, out, _ = _cli(
        ["--since", "2026-12-02T00:00:00Z", "--until", "2026-12-03T12:00:00Z", "--json"], capsys
    )

    assert code == 0, out
    result = json.loads(out)["result"]
    assert [item["run_id"] for item in result["items"]] == ["run-3", "run-2"]
    assert result["since"] == "2026-12-02T00:00:00+00:00"
    assert result["until"] == "2026-12-03T12:00:00+00:00"
    assert result["complete"] is True and result["next_cursor"] is None
    # run-1 is older than --since, so the third page is never asked for.
    assert len(fake.queries) == 2


def test_session_and_show_are_clouds_filters(cloud, capsys) -> None:
    fake = cloud([[]])

    assert _cli(["--session", "session-a"], capsys)[0] == 0
    assert _cli(["--show", "failed"], capsys)[0] == 0

    assert fake.queries[0]["session_id"] == ["session-a"] and "show" not in fake.queries[0]
    assert fake.queries[1]["show"] == ["failed"] and "session_id" not in fake.queries[1]
    code, out, _ = _cli(["--session", "session-a", "--show", "failed"], capsys)
    assert code == 2 and "not allowed with argument --session" in out
    assert len(fake.queries) == 2


def test_a_session_run_started_by_another_listed_run_is_counted_once() -> None:
    root = _run("run-1", "2026-12-03T10:00:00+00:00", [("USD", "1.50")])
    # Cloud sums a run over the runs it started, so run-1's 1.50 already holds run-2's 0.50.
    child = _run(
        "run-2",
        "2026-12-03T10:01:00+00:00",
        [("USD", "0.50")],
        root_run_id="run-1",
        parent_run_id="run-1",
    )
    grandchild = _run(
        "run-3",
        "2026-12-03T10:02:00+00:00",
        [("USD", "0.25")],
        root_run_id="run-1",
        parent_run_id="run-2",
    )
    # The same run id in another store generation is another run.
    elsewhere = _run(
        "run-4",
        "2026-12-03T10:03:00+00:00",
        [("USD", "2")],
        generation="generation-0",
        root_run_id="run-1",
        parent_run_id="run-1",
    )

    summed = totals([elsewhere, grandchild, child, root])

    assert summed["runs"] == 2 and summed["runs_within_another"] == 2
    assert summed["cost"] == [{"currency": "USD", "amount": "3.50"}]


def test_an_agent_without_runs(cloud, capsys) -> None:
    cloud([[]])

    code, out, _ = _cli([], capsys)
    assert code == 0
    assert out.strip() == "No runs for my-agent."

    code, out, _ = _cli(["--json"], capsys)
    result = json.loads(out)["result"]
    assert result["items"] == [] and result["complete"] is True
    assert result["totals"] == {
        "runs": 0,
        "runs_cost_incomplete": 0,
        "cost_complete": True,
        "cost": [],
        "runs_within_another": 0,
        "by_day": [],
    }


def test_a_reader_that_is_behind_is_named(cloud, capsys) -> None:
    fake = cloud([[]])
    fake.availability = "catching_up"

    code, out, _ = _cli([], capsys)

    assert code == 0
    assert out.startswith("Cloud's reader for my-agent is catching_up: runs it hasn't")


@pytest.mark.parametrize("status", [404, 405])
def test_a_cloud_without_the_route_is_named(cloud, capsys, status: int) -> None:
    cloud(httpx.Response(status, json={"detail": "Not Found"}))

    code, out, _ = _cli(["--json"], capsys)
    assert code == 2
    assert json.loads(out)["error"]["category"] == "activity_runs_unsupported"

    code, _, err = _cli([], capsys)
    assert code == 2
    assert err.strip() == "Error: This Cayu Cloud doesn't list an Agent's runs yet."


def test_a_cloud_that_lists_runs_without_cost_is_named(cloud, capsys) -> None:
    run = _run("run-1", "2026-12-03T10:00:00+00:00", [])
    del run["cost_complete"]
    cloud([[run]])

    code, out, _ = _cli(["--json"], capsys)

    assert code == 2
    error = json.loads(out)["error"]
    assert error["category"] == "activity_runs_cost_unsupported"
    assert "without their cost" in error["message"]


@pytest.mark.parametrize(
    "changes",
    [
        {"cost": [{"currency": "USD", "amount": 0.1}]},
        {"cost": [{"currency": "USD", "amount": "NaN"}]},
        {"cost": [{"currency": "USD", "amount": "-1"}]},
        {"cost": [{"currency": "USD", "amount": "lots"}]},
        {"cost": {"USD": "1"}},
        {"cost_complete": "yes"},
        {"started_at": "2026-12-03T10:00:00"},
    ],
)
def test_a_run_of_the_wrong_shape_is_invalid(cloud, capsys, changes: dict[str, Any]) -> None:
    cloud([[{**_run("run-1", "2026-12-03T10:00:00+00:00", []), **changes}]])

    code, out, _ = _cli(["--json"], capsys)

    assert code == 2
    assert json.loads(out)["error"]["category"] == "api_response_invalid"


def test_a_cursor_that_doesnt_move_on_stops_the_reading(cloud, capsys) -> None:
    cloud(httpx.Response(200, json={"items": [], "next_cursor": "same", "availability": "ready"}))

    code, out, _ = _cli(["--cursor", "same", "--json"], capsys)

    assert code == 2
    assert json.loads(out)["error"]["category"] == "api_response_invalid"


def test_a_limit_inside_a_page_reads_it_again_cut_to_what_is_left(cloud, capsys) -> None:
    fake = cloud(_MIXED)

    code, out, _ = _cli(["--limit", "3", "--json"], capsys)

    assert code == 0, out
    result = json.loads(out)["result"]
    assert [item["run_id"] for item in result["items"]] == ["run-4", "run-3", "run-2"]
    assert result["complete"] is False and result["next_cursor"] == "inside-1"
    assert [query.get("limit") for query in fake.queries] == [None, None, ["1"]]
    assert fake.queries[-1]["cursor"] == ["page-1"]


def test_a_large_limit_is_taken_and_reads_to_the_end(cloud, capsys) -> None:
    fake = cloud(_MIXED)

    code, out, _ = _cli(["--limit", "1000000", "--json"], capsys)

    assert code == 0, out
    result = json.loads(out)["result"]
    assert len(result["items"]) == 4 and result["complete"] is True
    assert all("limit" not in query for query in fake.queries)


@pytest.mark.parametrize("limit", ["0", "-3", "many"])
def test_a_limit_that_is_not_a_positive_number_is_refused(limit: str, cloud, capsys) -> None:
    fake = cloud(_MIXED)

    code, _, _ = _cli(["--limit", limit], capsys)

    assert code == 2 and not fake.queries


def test_pages_that_come_back_to_an_earlier_cursor_stop_the_reading(cloud, capsys) -> None:
    fake = cloud(
        httpx.Response(200, json={"items": [], "next_cursor": "page-1", "availability": "ready"})
    )

    code, out, _ = _cli(["--json"], capsys)

    assert code == 2
    assert "repeat a cursor" in json.loads(out)["error"]["message"]
    assert [query.get("cursor") for query in fake.queries] == [None, ["page-1"]]


def test_a_list_that_changes_between_reads_never_goes_past_the_limit(cloud, capsys) -> None:
    """A newer run arrives between a page and its cut read; the count left is checked again."""

    before = [
        _run(name, f"2026-12-01T0{hour}:00:00+00:00", [])
        for name, hour in (("a", 3), ("b", 2), ("c", 1))
    ]
    newer = _run("new", "2026-12-01T13:00:00+00:00", [])
    answers = {
        (None, None): ([*before], "x"),
        (None, "2"): ([newer, before[0]], "x"),
        ("x", None): (before[1:], "y"),
        ("x", "1"): (before[1:2], "z"),
    }

    def answer(query: dict[str, list[str]]) -> httpx.Response:
        asked = (query.get("cursor", [None])[0], query.get("limit", [None])[0])
        items, following = answers[asked]
        body = {"items": items, "next_cursor": following, "availability": "ready"}
        return httpx.Response(200, json=body)

    fake = cloud([])
    fake.answer = answer

    code, out, _ = _cli(["--until", "2026-12-01T12:00:00Z", "--limit", "2", "--json"], capsys)

    assert code == 0, out
    result = json.loads(out)["result"]
    assert [item["run_id"] for item in result["items"]] == ["a", "b"]
    assert result["next_cursor"] == "z"


def test_a_validation_refusal_is_shown_in_clouds_words(cloud, capsys) -> None:
    detail = [{"loc": ["query", "show"], "msg": "Input should be fake", "type": "enum"}]
    cloud(httpx.Response(422, json={"detail": detail}))

    code, out, _ = _cli(["--json"], capsys)

    assert code == 2
    assert "Input should be fake" in json.loads(out)["error"]["message"]

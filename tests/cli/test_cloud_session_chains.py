"""`cayu cloud sessions chains|chain-check` over Cloud's recorded session chain hashes."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl

import httpx
import pytest

from cayu.cli import _cloud_api, main
from cayu.cli import cloud as cloud_cli
from cayu.cli._cloud_api import CloudApiClient

_CHAINS = "/v1/applications/acme-agent/session-chains"
_AGENTS = httpx.Response(200, json={"items": [{"id": "acme-agent", "name": "Acme Agent"}]})
_PULL = {
    "state": "recording",
    "has_more": False,
    "error": None,
    "attempted_at": "2026-12-03T17:00:00+00:00",
    "read_at": "2026-12-03T17:00:00+00:00",
}


def _point(row: int, session: str, sequence: int, digit: str) -> dict[str, Any]:
    return {
        "id": row,
        "session_id": session,
        "sequence": sequence,
        "chain_hash": digit * 64,
        "recorded_at": "2026-12-03T17:00:00+00:00",
    }


class _Cloud:
    """Cloud's two routes over recorded points, with the Agent's outcome for each point."""

    def __init__(
        self,
        points: list[dict[str, Any]],
        outcomes: dict[tuple[str, int], str] | None = None,
        *,
        pull: dict[str, Any] | None = _PULL,
        page: int = 2,
    ) -> None:
        self.points, self.outcomes, self.pull, self.page = points, outcomes or {}, pull, page
        self.requests: list[httpx.Request] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        query = dict(parse_qsl(request.url.query.decode()))
        if request.url.path == "/v1/applications":
            return _AGENTS
        if request.url.path == _CHAINS:
            after = int(query.get("after", "0"))
            chosen = [
                point
                for point in self.points
                if point["id"] > after
                and ("session_id" not in query or point["session_id"] == query["session_id"])
            ]
            items = chosen[: self.page]
            return httpx.Response(
                200,
                json={
                    "application_id": "acme-agent",
                    "items": items,
                    "next_after": items[-1]["id"] if len(chosen) > self.page else None,
                    "pull": self.pull,
                },
            )
        if request.url.path == f"{_CHAINS}/check":
            key = (query["session_id"], int(query["sequence"]))
            outcome = self.outcomes.get(key, "matches")
            return httpx.Response(
                200,
                json={
                    "application_id": "acme-agent",
                    "session_id": key[0],
                    "sequence": key[1],
                    "outcome": outcome,
                    "recorded": [],
                    "agent": {
                        "holds": True,
                        "sequence": key[1],
                        "chain_hash": "f" * 64,
                        "starts_after_sequence": None,
                        "broken": None,
                    },
                },
            )
        return httpx.Response(404, json={"detail": "Not Found"})


@pytest.fixture
def cloud(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Callable[[_Cloud], _Cloud]:
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "cloud-config.json"))
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)

    def install(fake: _Cloud) -> _Cloud:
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


def _run(command: str, capsys: pytest.CaptureFixture[str], *arguments: str):
    code = main(["cloud", "sessions", command, "--application", "Acme Agent", *arguments])
    captured = capsys.readouterr()
    return code, captured.out


def test_chains_lists_every_recorded_point_page_by_page(cloud, capsys) -> None:
    points = [
        _point(1, "session-a", 2, "a"),
        _point(2, "session-b", 1, "b"),
        _point(3, "session-a", 3, "c"),
    ]
    fake = cloud(_Cloud(points))

    code, out = _run("chains", capsys, "--json")

    assert code == 0
    result = json.loads(out)["result"]
    assert [(item["session_id"], item["sequence"]) for item in result["items"]] == [
        ("session-a", 2),
        ("session-b", 1),
        ("session-a", 3),
    ]
    assert result["pull"]["state"] == "recording"
    pages = [request for request in fake.requests if request.url.path == _CHAINS]
    assert [request.url.params.get("after") for request in pages] == [None, "2"]


def test_chain_check_checks_every_point_and_names_a_session_that_no_longer_matches(
    cloud, capsys
) -> None:
    points = [
        _point(1, "session-a", 2, "a"),
        _point(2, "session-b", 1, "b"),
        _point(3, "session-a", 3, "c"),
    ]
    fake = cloud(_Cloud(points, {("session-a", 2): "differs"}))

    code, out = _run("chain-check", capsys)

    assert code == 5
    assert "Checked 3 recorded points in 2 sessions of acme-agent." in out
    assert "  session-a\n    at #2: hash differs" in out
    assert "session-b" not in out
    checks = [request for request in fake.requests if request.url.path.endswith("/check")]
    assert len(checks) == 3


def test_chain_check_of_an_untouched_agent_is_clean(cloud, capsys) -> None:
    cloud(_Cloud([_point(1, "session-a", 2, "a"), _point(2, "session-a", 2, "a")]))

    code, out = _run("chain-check", capsys, "--json")

    assert code == 0
    result = json.loads(out)["result"]
    # The same point recorded twice is checked once.
    assert (result["checked_points"], result["unmatched"]) == (1, [])


def test_chain_check_says_when_the_agents_cayu_keeps_no_chain(cloud, capsys) -> None:
    cloud(_Cloud([], pull={**_PULL, "state": "no_chain", "read_at": None}))

    code, out = _run("chain-check", capsys)

    assert code == 1
    assert "its Cayu keeps no event chain" in out


def test_a_cloud_without_the_routes_says_so(cloud, capsys) -> None:
    fake = _Cloud([])
    fake_call = fake.__call__

    def without(request: httpx.Request) -> httpx.Response:
        if request.url.path.startswith(_CHAINS):
            return httpx.Response(404, json={"detail": "Not Found"})
        return fake_call(request)

    cloud(without)  # type: ignore[arg-type]

    code, out = _run("chains", capsys, "--json")

    assert code != 0
    assert "session_chains_unsupported" in out

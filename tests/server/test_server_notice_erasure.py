"""Erasing the notices under a key prefix over HTTP: what is shown, who may, what is refused."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")
from fastapi.testclient import TestClient

from cayu import CayuApp
from cayu._notice_erasure_view import NOTICES_PAGE
from cayu.notices import NOTICE_KEY_MAX_BYTES, InMemoryNoticeStore
from cayu.server import AuthContext, ServerConfig, create_server

_PREVIEW, _ERASE = "/api/notices/erasure", "/api/notices/erase"


def _client(notices: Any, *, config: Any = None, inbox_access: Any = None) -> TestClient:
    app = CayuApp(notice_store=notices, enable_logging=False)
    config = config or ServerConfig.local_development()
    return TestClient(create_server(app, config=config, inbox_access=inbox_access))


def _raised(*keys: str) -> InMemoryNoticeStore:
    notices = InMemoryNoticeStore()

    async def seed() -> None:
        for key in keys:
            await notices.raise_notice(key=key, title="A secret", text="Their address")

    asyncio.run(seed())
    return notices


def test_the_notices_under_a_prefix_are_shown_and_erased() -> None:
    notices = _raised("customer-7:", "customer-7:a", "customer-7:b", "customer-70:a")
    asyncio.run(notices.resolve_notice("customer-7:b"))
    with _client(notices) as client:
        shown = client.get(_PREVIEW, params={"prefix": "customer-7:"}).json()
        assert [(one["key"], one["status"]) for one in shown["notices"]] == [
            ("customer-7:", "open"),
            ("customer-7:a", "open"),
            ("customer-7:b", "resolved"),
        ]
        assert "secret" not in str(shown) and "address" not in str(shown)
        body = {"prefix": "customer-7:"}
        assert client.post(_ERASE, json=body).json() == {
            "prefix": "customer-7:",
            "notices_erased": 3,
            "old_copies_may_remain": False,
        }
        assert client.post(_ERASE, json=body).json()["notices_erased"] == 0
        assert client.get(_PREVIEW, params=body).json()["notices"] == []
    assert asyncio.run(notices.get_notice("customer-70:a")) is not None


def test_the_agent_hears_of_an_erasure_also_when_it_was_cut_short(monkeypatch) -> None:
    """Who is told of open questions is told that they are gone."""

    heard: list[int] = []
    monkeypatch.setattr(CayuApp, "_notices_changed", lambda self: heard.append(1))
    notices = _raised("a")
    with _client(notices) as client:
        heard.clear()
        assert client.post(_ERASE, json={"prefix": "a"}).status_code == 200
        assert heard == [1]

        async def cut_short(prefix: str) -> int:
            raise RuntimeError("The store went away.")

        monkeypatch.setattr(notices, "delete_notices_with_prefix", cut_short)
        with pytest.raises(RuntimeError):
            client.post(_ERASE, json={"prefix": "a"})
        assert heard == [1, 1]


def test_a_long_list_comes_in_pages() -> None:
    keys = ["c:", *(f"c:{number:04}" for number in range(NOTICES_PAGE + 1))]
    with _client(_raised(*keys)) as client:
        first = client.get(_PREVIEW, params={"prefix": "c:"}).json()
        rest = client.get(_PREVIEW, params={"prefix": "c:", "after": first["next_notice"]}).json()
    assert [one["key"] for one in (*first["notices"], *rest["notices"])] == keys
    assert rest["next_notice"] is None


def test_what_names_no_prefix_is_refused() -> None:
    notices = _raised("a")
    with _client(notices) as client:
        for prefix in ("", "  ", "a\x00", "\u00e9" * (NOTICE_KEY_MAX_BYTES // 2 + 1)):
            assert client.get(_PREVIEW, params={"prefix": prefix}).status_code == 422
            assert client.post(_ERASE, json={"prefix": prefix}).status_code == 422
        assert client.post(_ERASE, json={}).status_code == 422
        assert client.get(_PREVIEW, params={"prefix": "a", "after": " "}).status_code == 422
    assert asyncio.run(notices.get_notice("a")) is not None


def test_an_application_without_notices_has_none_to_erase() -> None:
    with _client(None) as client:
        assert client.get(_PREVIEW, params={"prefix": "a"}).status_code == 404
        assert client.post(_ERASE, json={"prefix": "a"}).status_code == 404


def test_a_caller_whose_view_is_limited_is_refused() -> None:
    notices = _raised("a")

    async def person(_request: Any) -> AuthContext:
        return AuthContext(subject="ana")

    async def everything(_person: Any, _item: Any) -> bool:
        return True

    config = ServerConfig.protected(person)
    with _client(notices, config=config, inbox_access=everything) as client:
        assert client.get(_PREVIEW, params={"prefix": "a"}).status_code == 403
        assert client.post(_ERASE, json={"prefix": "a"}).status_code == 403
    assert asyncio.run(notices.get_notice("a")) is not None

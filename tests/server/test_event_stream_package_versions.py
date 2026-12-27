"""Event streams behave the same whichever sse-starlette version is installed."""

from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")

import sse_starlette.sse
from fastapi import FastAPI
from fastapi.testclient import TestClient

from cayu.events import Event
from cayu.server._event_stream import EventSourceResponse
from cayu.server.contracts import ApiErrorResponse
from cayu.server.sse import event_to_sse_message


def _app(response_class) -> FastAPI:
    app = FastAPI()

    @app.get("/stream", response_class=response_class, responses={404: {"model": ApiErrorResponse}})
    async def stream():
        async def events():
            yield {"id": "1", "event": "step", "data": "done"}

        return response_class(events())

    return app


def _documented(app: FastAPI) -> list[str]:
    return list(app.openapi()["paths"]["/stream"]["get"]["responses"]["404"]["content"])


def test_a_streaming_route_documents_its_errors_as_json(monkeypatch) -> None:
    # What sse-starlette 5 does; earlier versions leave the class attribute unset.
    monkeypatch.setattr(
        sse_starlette.sse.EventSourceResponse, "media_type", "text/event-stream", raising=False
    )
    assert _documented(_app(sse_starlette.sse.EventSourceResponse)) == ["text/event-stream"]
    assert _documented(_app(EventSourceResponse)) == ["application/json"]


def test_the_stream_still_says_what_it_is() -> None:
    with TestClient(_app(EventSourceResponse)) as client:
        answer = client.get("/stream")
    assert answer.headers["content-type"].startswith("text/event-stream")
    assert "event: step" in answer.text


def test_a_line_break_in_a_session_id_does_not_reach_the_frame_id() -> None:
    event = Event(type="session.started", session_id="a\r\nb", payload={})
    assert event_to_sse_message(event)["id"] == f"ab:{event.id}"

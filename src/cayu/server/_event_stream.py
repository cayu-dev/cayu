"""The response class of the routes that stream server-sent events."""

from __future__ import annotations

import sse_starlette.sse


class EventSourceResponse(sse_starlette.sse.EventSourceResponse):
    """An event stream whose OpenAPI entry is what its route declares.

    FastAPI reads ``media_type`` from the class and documents every ``responses=`` model of
    the route under it. sse-starlette 5 sets it, which would describe the JSON errors of a
    streaming route as event streams, and make the API document depend on the installed
    version. Each response still sends ``text/event-stream``: that is the constructor's default.
    """

    media_type = None


__all__ = ["EventSourceResponse"]

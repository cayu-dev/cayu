"""Untrusted stdio is bounded before the vendor SDK can retain frames."""

from __future__ import annotations

import io
import json
import threading
from contextlib import suppress
from types import SimpleNamespace

import pytest
from tests.external_agent_sdk import codex_sdk_required

from cayu.external_agents import ExternalAgentError
from cayu.external_agents import _codex_transport as transport
from cayu.external_agents._codex_transport import BoundedCodexTransport


class _Router:
    """How the pinned SDK routes a notification, for where the SDK isn't installed."""

    def __init__(self) -> None:
        self._turn_states = {}

    def _notification_login_id(self, notification):
        method, params = notification
        return params.get("loginId") if method == "account/login/completed" else None

    def _notification_turn_id(self, notification):
        turn_id = notification[1].get("turnId")
        return turn_id if isinstance(turn_id, str) else None


class _Sdk:
    def __init__(self) -> None:
        self._router = _Router()

    def _coerce_notification(self, method, params):
        return method, params


def _transport(frames):
    """The SDK's client over what a guest wrote."""

    try:
        from openai_codex.client import CodexClient, CodexConfig
    except ImportError:
        if codex_sdk_required():
            raise
        client = type("Client", (BoundedCodexTransport, _Sdk), {})()
    else:
        client = type("Client", (BoundedCodexTransport, CodexClient), {})(
            CodexConfig(codex_bin="codex")
        )
    data = b"".join(json.dumps(frame).encode() + b"\n" for frame in frames)
    client._proc = SimpleNamespace(
        stdout=SimpleNamespace(buffer=io.BytesIO(data)), kill=lambda: None, wait=lambda: None
    )
    return client


@pytest.mark.parametrize(
    "method,params",
    [
        ("guest/unknown", {"data": "x"}),
        ("guest/unknown", {"turnId": None, "turn": None}),
        # One the SDK knows, without a turn of its own.
        ("thread/goal/updated", {"threadId": "t", "turnId": None, "data": "x"}),
        ("account/login/completed", {"loginId": "l", "turnId": "t", "success": True}),
        # Another turn's.
        ("item/started", {"turnId": "other"}),
        (["not", "a", "name"], {"turnId": "t"}),
    ],
)
def test_notifications_nobody_reads_are_not_kept(monkeypatch, method, params):
    frames = [{"method": method, "params": params}] * 1_000
    client = _transport([*frames, {"id": 1, "result": {}}])
    client.turn_id = "t"
    # More of them than one frame may hold end nothing, and the SDK never sees one.
    monkeypatch.setattr(transport, "_MAX_FRAME_BYTES", 256)
    assert client._read_message() == {"id": 1, "result": {}}


@pytest.mark.parametrize("line", ["one long line", "a turn before it started"])
def test_what_nobody_can_take_yet_is_bounded(monkeypatch, line):
    monkeypatch.setattr(transport, "_MAX_FRAME_BYTES", 256)
    data = "x" * (300 if line == "one long line" else 80)
    client = _transport([{"method": "item/started", "params": {"turnId": "t", "data": data}}] * 10)
    kept = 0
    with pytest.raises(ExternalAgentError, match="size limit"):
        while True:
            client._read_message()
            kept += 1
    assert kept == (0 if line == "one long line" else 1)


def test_the_next_frame_is_read_once_the_adapter_is_done_with_the_last(monkeypatch):
    frame = {"method": "item/started", "params": {"turnId": "t"}}
    client = _transport([frame] * 3)
    client.turn_id = "t"
    unread = SimpleNamespace(first_event=0, next_event=0)
    client._router._turn_states["t"] = unread
    # Only what the transport does before it waits for the next one.
    base = type(client).__mro__[2]
    monkeypatch.setattr(base, "next_turn_notification", lambda *_: None, raising=False)
    read = []

    def reader():
        # Let go, it reads to the end, and drops what is left.
        with suppress(ExternalAgentError):
            for _ in range(3):
                read.append(client._read_message())
                unread.next_event += 1

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    for taken in (1, 2):
        thread.join(timeout=0.1)
        assert len(read) == taken
        # Taken isn't done with: the adapter may still store it.
        unread.first_event += 1
        client.took()
        thread.join(timeout=0.1)
        assert len(read) == taken
        client.next_turn_notification("t")
    # A run that ends without taking the rest lets the reader go.
    client.stop_transport()
    thread.join(timeout=5)
    assert not thread.is_alive()


def test_nothing_is_queued_once_nobody_reads():
    client = _transport([{"method": "item/started", "params": {"turnId": "t"}}] * 1_000)
    client.turn_id = "t"
    client.release()
    with pytest.raises(ExternalAgentError, match="closed before completion"):
        client._read_message()
    assert client.guest_ended


def test_a_guest_cant_fill_memory_with_quota_reports(monkeypatch):
    def report(limit, used, **more):
        window = {"usedPercent": used, "resetsAt": 9, **more}
        limits = {"limitId": limit, "primary": window}
        return {"method": "account/rateLimits/updated", "params": {"rateLimits": limits}}

    monkeypatch.setattr(transport, "_MAX_FRAME_BYTES", 1_000)
    names = [report(f"limit-{index}", 100, padding="x" * 100) for index in range(1_000)]
    client = _transport([report("codex", 100), *names, {"id": 1, "result": {}}])
    client._read_message()
    assert 1 < len(client.used_up_windows()) < 10
    assert client.used_up_windows()[0] == ("primary", 9)
    # A window that has room again is no reason for anything.
    client = _transport([report("codex", 100), report("codex", 3), {"id": 1, "result": {}}])
    client._read_message()
    assert client.used_up_windows() == []


@pytest.mark.parametrize("line", [b"secret invalid JSON\n", b'["secret"]\n', b'"\xffsecret"\n'])
def test_codex_transport_does_not_quote_invalid_guest_frames(line):
    client = BoundedCodexTransport()
    client._proc = SimpleNamespace(stdout=SimpleNamespace(buffer=io.BytesIO(line)))
    with pytest.raises(ExternalAgentError, match="invalid transport frame") as failure:
        client._read_message()
    assert "secret" not in str(failure.value)


def test_codex_stderr_is_drained_in_bounded_chunks_without_retention():
    reads = []

    class Stderr(io.BytesIO):
        def read(self, size=-1):
            reads.append(size)
            assert 0 < size <= 64 * 1024
            return super().read(size)

    stderr = Stderr(b"private capability" * 10_000)
    client = BoundedCodexTransport()
    client._proc = SimpleNamespace(stderr=SimpleNamespace(buffer=stderr))
    client._start_stderr_drain_thread()
    client._stderr_thread.join(timeout=2)
    assert not client._stderr_thread.is_alive()
    assert stderr.tell() == len(stderr.getvalue()) and len(reads) > 2
    assert not hasattr(client, "_stderr_lines")

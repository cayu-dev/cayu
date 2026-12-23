"""Bounds before the pinned SDK parses or queues untrusted guest frames."""

from __future__ import annotations

import json
import threading
from collections import deque
from contextlib import suppress
from typing import Any

from cayu.external_agents.base import ExternalAgentError

_MAX_FRAME_BYTES = 8 * 1024 * 1024
_MAX_TRANSPORT_BYTES = 64 * 1024 * 1024
_MAX_TRANSPORT_MESSAGES = 100_000


def _is_delta(message: dict[str, Any]) -> bool:
    method = message.get("method")
    return isinstance(method, str) and method.lower().endswith("delta")


class BoundedCodexTransport:
    """Mixin for the pinned CodexClient's sole reader and stderr drain.

    Count every frame, including global and pre-initialization notifications.
    Cumulative limits conservatively bound all SDK queues even if a queue is
    never consumed. SDK observations keep their separate recorder limits.
    """

    _proc: Any = None
    _stderr_thread: threading.Thread | None
    _transport_bytes: int = 0
    _transport_messages: int = 0
    # Set when Codex's output ended, which it does only once Codex has exited.
    guest_ended: bool = False
    # Frames kept for `raw_events`, filled by the reader thread. None keeps nothing.
    raw_frames: deque[dict[str, Any]] | None = None
    # The latest report of each metered limit's windows, by limit id and window name,
    # kept for a used-up quota's reset time.
    quota_windows: dict[tuple[str | None, str], dict[str, Any]] | None = None

    def stop_transport(self) -> None:
        """Unblock SDK writes even when guest cleanup reported a failure."""
        if self._proc is not None:
            with suppress(ProcessLookupError):
                self._proc.kill()
            self._proc.wait()

    def _read_message(self) -> dict[str, Any]:
        if self._proc is None or self._proc.stdout is None:
            raise ExternalAgentError("Codex transport is closed.")
        # Read bytes before TextIOWrapper decoding or an unbounded readline.
        line = self._proc.stdout.buffer.readline(_MAX_FRAME_BYTES + 1)
        if len(line) <= _MAX_FRAME_BYTES and not line.endswith(b"\n"):
            # Nothing more is coming: Codex can also end part-way through a frame.
            self.guest_ended = True
        if not line:
            raise ExternalAgentError("Codex transport closed before completion.")
        self._transport_bytes += len(line)
        self._transport_messages += 1
        if (
            len(line) > _MAX_FRAME_BYTES
            or self._transport_bytes > _MAX_TRANSPORT_BYTES
            or self._transport_messages > _MAX_TRANSPORT_MESSAGES
        ):
            raise ExternalAgentError("Codex transport exceeds its observation size limit.")
        try:
            message = json.loads(line)
        except (ValueError, RecursionError):
            raise ExternalAgentError("Codex returned an invalid transport frame.") from None
        if not isinstance(message, dict):
            raise ExternalAgentError("Codex returned an invalid transport frame.")
        # A delta is a piece of an item that `item/completed` carries whole. A secret
        # split across two deltas couldn't be recognized in either.
        if message.get("method") == "account/rateLimits/updated":
            self._keep_quota_windows(message.get("params"))
        if self.raw_frames is not None and not _is_delta(message):
            self.raw_frames.append(message)
        return message

    def _keep_quota_windows(self, params: Any) -> None:
        snapshot = params.get("rateLimits") if isinstance(params, dict) else None
        if not isinstance(snapshot, dict):
            return
        limit_id = snapshot.get("limitId")
        if not isinstance(limit_id, str):
            limit_id = None
        windows = dict(self.quota_windows or {})
        for name in ("primary", "secondary"):
            # An update leaves out (or nulls) the windows it says nothing about.
            if isinstance(window := snapshot.get(name), dict):
                windows[limit_id, name] = window
        # Replaced whole: the adapter reads it from another thread.
        self.quota_windows = windows

    def _start_stderr_drain_thread(self) -> None:
        if self._proc is None or self._proc.stderr is None:
            return
        stderr = self._proc.stderr.buffer

        def discard() -> None:
            # Guest diagnostics are not a governed publication channel. Drain
            # fixed-size chunks so neither giant lines nor secrets are retained.
            try:
                while stderr.read(64 * 1024):
                    pass
            except (OSError, ValueError):
                pass

        self._stderr_thread = threading.Thread(target=discard, daemon=True)
        self._stderr_thread.start()

"""Bounds before the pinned SDK parses or queues untrusted guest frames."""

from __future__ import annotations

import json
import threading
from collections import deque
from collections.abc import Callable
from contextlib import suppress
from typing import Any

from cayu.external_agents.base import ExternalAgentError

# What one line may hold. Without it a guest that never ends its line would be read into
# memory without end. It also bounds the frames kept where the adapter can't take them one
# by one (before Codex answered the start of the turn, and after the turn ended) and the
# used-up limits it named.
_MAX_FRAME_BYTES = 8 * 1024 * 1024


def _is_delta(message: dict[str, Any]) -> bool:
    method = message.get("method")
    return isinstance(method, str) and method.lower().endswith("delta")


class BoundedCodexTransport:
    """Mixin for the pinned CodexClient's sole reader and stderr drain.

    The SDK queues frames without a bound, so this reads the next one only once the
    adapter is done with the last: a guest that writes faster than the run is recorded waits
    on its pipe, and a request waits until the usage before it was stored and checked. A run
    may then be as long as its deadline and budget allow. Notifications the SDK would
    put in any queue but the run's turn's, where nobody reads them, are dropped.
    """

    _proc: Any = None
    _stderr_thread: threading.Thread | None
    # The turn whose notifications the adapter takes, once Codex answered that it started it.
    turn_id: str | None = None
    # Called from the reader thread when a frame was added to `raw_frames`.
    on_raw_frame: Callable[[], None] | None = None
    _released: bool = False
    # How many of its turn's notifications the adapter is done with.
    _done: int = 0
    _withholds: bool = False
    _loose_bytes: int = 0
    _parsed: Any = None
    # Set when Codex's output ended, which it does only once Codex has exited.
    guest_ended: bool = False
    # Frames kept for `raw_events`, filled by the reader thread. None keeps nothing.
    raw_frames: deque[dict[str, Any]] | None = None

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._taken = threading.Condition()
        # When each used-up window of a metered limit resets, by limit id and window name.
        self._used_up: dict[tuple[str | None, str], int] = {}
        self._used_up_bytes = 0

    def next_turn_notification(self, turn_id: str) -> Any:
        with self._taken:
            # Asking for the next, the adapter is done with those it took: they are recorded.
            turn = self._turn(turn_id)
            self._done = 0 if turn is None else turn.first_event
            self._taken.notify_all()
        return super().next_turn_notification(turn_id)  # ty: ignore[unresolved-attribute]

    def withhold_answers(self) -> None:
        """Answer no request from now on: the run ends, and any answer lets Codex go on.

        Even declined, Codex takes its next model step, which somebody pays and nobody records.
        """
        self._withholds = True

    def _write_message(self, payload: dict[str, Any]) -> None:
        if self._withholds and "method" not in payload:
            return
        super()._write_message(payload)  # ty: ignore[unresolved-attribute]

    def took(self) -> None:
        """The adapter took the raw frames, so the reader may go on."""
        with self._taken:
            self._taken.notify_all()

    def release(self) -> None:
        """Let the reader run on: the adapter takes no more frames one by one."""
        with self._taken:
            self._released = True
            self._loose_bytes = 0
            self._taken.notify_all()

    def _has_untaken(self) -> bool:
        if self.raw_frames:
            return True
        turn = self._turn(self.turn_id)
        return turn is not None and turn.next_event > self._done

    def _turn(self, turn_id: str | None) -> Any:
        router = getattr(self, "_router", None)
        return None if router is None else router._turn_states.get(turn_id)

    def stop_transport(self) -> None:
        """Unblock SDK writes even when guest cleanup reported a failure."""
        self.release()
        if self._proc is not None:
            with suppress(ProcessLookupError):
                self._proc.kill()
            self._proc.wait()

    def _read_message(self) -> dict[str, Any]:
        while True:
            message, size = self._read_frame()
            if "method" not in message:
                result = message.get("result")
                turn = result.get("turn") if isinstance(result, dict) else None
                if isinstance(turn, dict) and isinstance(turn.get("id"), str):
                    # Known here first, so what comes next already waits for the adapter.
                    self.turn_id = turn["id"]
                return message
            if "id" in message:
                return message
            turn_id = self._queued_turn(message)
            if self._released or turn_id is None or turn_id != (self.turn_id or turn_id):
                continue
            if self.turn_id is None:
                # The SDK keeps these for the turn whose start Codex hasn't answered yet.
                self._loose_bytes += size
                if self._loose_bytes > _MAX_FRAME_BYTES:
                    raise ExternalAgentError("Codex transport exceeds its observation size limit.")
            return message

    def _queued_turn(self, message: dict[str, Any]) -> str | None:
        """The turn whose queue the SDK puts this notification in, if it is a turn's."""
        method, params = message["method"], message.get("params")
        if not isinstance(method, str):
            return None
        sdk: Any = super()
        notification = sdk._coerce_notification(method, params)
        self._parsed = notification
        router = self._router  # ty: ignore[unresolved-attribute]
        if router._notification_login_id(notification) is not None:
            return None
        return router._notification_turn_id(notification)

    def _coerce_notification(self, method: str, params: Any) -> Any:
        """The notification `_read_message` just returned, which it parsed already."""
        del method, params
        return self._parsed

    def _read_frame(self) -> tuple[dict[str, Any], int]:
        with self._taken:
            self._taken.wait_for(lambda: self._released or not self._has_untaken())
        if self._proc is None or self._proc.stdout is None:
            raise ExternalAgentError("Codex transport is closed.")
        # Read bytes before TextIOWrapper decoding or an unbounded readline.
        line = self._proc.stdout.buffer.readline(_MAX_FRAME_BYTES + 1)
        if len(line) <= _MAX_FRAME_BYTES and not line.endswith(b"\n"):
            # Nothing more is coming: Codex can also end part-way through a frame.
            self.guest_ended = True
        if not line:
            raise ExternalAgentError("Codex transport closed before completion.")
        if len(line) > _MAX_FRAME_BYTES:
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
            self._keep_quota_windows(message.get("params"), len(line))
        if self.raw_frames is not None and not _is_delta(message):
            self._keep_raw_frame(message, len(line))
        return message, len(line)

    def _keep_raw_frame(self, message: dict[str, Any], size: int) -> None:
        assert self.raw_frames is not None
        if self._released:
            # Nothing waits for these; the few a CLI writes as it ends still fit.
            self._loose_bytes += size
            if self._loose_bytes > _MAX_FRAME_BYTES:
                return
        self.raw_frames.append(message)
        if self.on_raw_frame is not None and not self._released:
            self.on_raw_frame()

    def _keep_quota_windows(self, params: Any, size: int) -> None:
        snapshot = params.get("rateLimits") if isinstance(params, dict) else None
        if not isinstance(snapshot, dict):
            return
        limit_id = snapshot.get("limitId")
        if not isinstance(limit_id, str):
            limit_id = None
        with self._taken:
            for name in ("primary", "secondary"):
                # An update leaves out (or nulls) the windows it says nothing about.
                if not isinstance(window := snapshot.get(name), dict):
                    continue
                key = (limit_id, name)
                used, resets_at = window.get("usedPercent"), window.get("resetsAt")
                if type(used) is not int or used < 100 or type(resets_at) is not int:
                    self._used_up.pop(key, None)
                    continue
                if key not in self._used_up:
                    # The guest names the limits, so what naming them took is bounded too.
                    self._used_up_bytes += size
                    if self._used_up_bytes > _MAX_FRAME_BYTES:
                        continue
                self._used_up[key] = resets_at

    def used_up_windows(self) -> list[tuple[str, int]]:
        """The used-up windows of Codex's latest reports: each one's name and reset time."""
        with self._taken:
            return [(name, resets_at) for (_limit, name), resets_at in self._used_up.items()]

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

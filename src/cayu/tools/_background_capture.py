"""A bounded byte buffer shared by the stdout reader and its journal writer."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator


class BackgroundCapture:
    """Offer stdout bytes synchronously from one event loop. Always drain through EOF.

    The background tool owns the consumer. The producer signals finish_complete
    only for complete capture, and abort for any uncertain or truncated suffix.
    """

    __slots__ = ("_buffer", "_complete", "_limit", "_ready", "_remaining")

    def __init__(self, max_bytes: int) -> None:
        if type(max_bytes) is not int or max_bytes <= 0:
            raise ValueError("max_bytes must be a positive integer.")
        self._limit = self._remaining = max_bytes
        self._ready = asyncio.Event()
        self._buffer = bytearray()
        self._complete: bool | None = None

    @property
    def max_bytes(self) -> int:
        return self._limit

    def feed(self, chunk: bytes) -> None:
        if self._complete is not None:
            return
        if type(chunk) is not bytes:
            raise TypeError("Background stdout must be bytes.")
        self._buffer.extend(chunk[: self._remaining])
        self._remaining -= len(chunk)
        if self._remaining < 0:
            self._complete = False
        self._ready.set()

    def finish_complete(self) -> None:
        if self._complete is None:
            self._complete = True
            self._ready.set()

    def abort(self) -> None:
        if self._complete is None:
            self._complete = False
            self._ready.set()

    async def _chunks(self) -> AsyncIterator[bytes]:
        while True:
            await self._ready.wait()
            self._ready.clear()
            if self._buffer:
                chunk = bytes(self._buffer)
                self._buffer.clear()
                yield chunk
            if self._complete is not None and not self._buffer:
                return

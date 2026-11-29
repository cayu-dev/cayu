"""Notices: something an application tells a person about, with no session behind it.

An approval or a question is a session paused on a person. A notice only informs: the
application raises it when it notices something a person should know (its scheduled work
keeps failing, a quota is nearly used up) and resolves it once the condition clears::

    await app.raise_notice("nightly-scan", "Nightly scans are failing", text=last_error)
    ...
    await app.resolve_notice("nightly-scan")

Both are idempotent by ``key``. Raising a notice that is open, or that a person
acknowledged, updates its title, text and severity and keeps it one item. Raising it after
it was resolved, or for the first time, opens a new occurrence: the inbox lists each
occurrence as its own item. Resolving a resolved or unknown notice changes nothing. A
person acknowledges an open occurrence from the inbox (``cayu inbox acknowledge``), which
takes it out of the inbox until the application resolves it and raises it again.

The parts stand alone. :class:`NoticeStore` is the storage contract,
:class:`InMemoryNoticeStore` is a process-local store for tests, and
``SQLiteNoticeStore`` (``cayu.storage.notices_sqlite``) and ``PostgresNoticeStore``
(``cayu.storage.notices_postgres``) keep notices in a table of their own. A
``CayuApp(notice_store=...)`` lists them in its inbox and hands them to the
human-attention receiver; nothing in Runtime requires one.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Collection
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from cayu._validation import require_durable_clean_nonblank, require_durable_nonblank

NoticeSeverity = Literal["info", "warning", "error"]
NoticeStatus = Literal["open", "acknowledged", "resolved"]
NOTICE_SEVERITIES: tuple[NoticeSeverity, ...] = ("info", "warning", "error")
NOTICE_STATUSES: tuple[NoticeStatus, ...] = ("open", "acknowledged", "resolved")
#: Longest notice key, in UTF-8 bytes.
NOTICE_KEY_MAX_BYTES = 512
NOTICE_TITLE_MAX_CHARS = 512
NOTICE_TEXT_MAX_CHARS = 4096
#: The most notices one ``list_notices`` call returns.
NOTICE_PAGE_MAX = 200


class Notice(BaseModel):
    """One notice as the store keeps it: its current occurrence and state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    #: Counts the times the notice opened; a new occurrence is a new inbox item.
    occurrence: int = Field(ge=1)
    status: NoticeStatus
    severity: NoticeSeverity
    title: str
    text: str | None = None
    #: When this occurrence opened.
    raised_at: datetime
    updated_at: datetime
    acknowledged_by: str | None = None
    acknowledged_reason: str | None = None
    acknowledged_at: datetime | None = None
    resolved_at: datetime | None = None


class NoticeConflict(RuntimeError):
    """An acknowledgement named an occurrence that is no longer open."""

    def __init__(self, message: str, notice: Notice | None) -> None:
        super().__init__(message)
        self.notice = notice


def notice_key(value: object) -> str:
    """Validate a notice key the way every store does."""

    if type(value) is not str:
        raise TypeError("key must be a string.")
    value = require_durable_clean_nonblank(value, "key")
    if len(value.encode("utf-8")) > NOTICE_KEY_MAX_BYTES:
        raise ValueError(f"key must not exceed {NOTICE_KEY_MAX_BYTES} UTF-8 bytes.")
    return value


def _text(value: object, field_name: str, limit: int) -> str:
    if type(value) is not str:
        raise TypeError(f"{field_name} must be a string.")
    value = require_durable_nonblank(value, field_name)
    if len(value) > limit:
        raise ValueError(f"{field_name} must not exceed {limit} characters.")
    return value


def _now() -> datetime:
    # Millisecond precision, which every backend keeps.
    now = datetime.now(UTC)
    return now.replace(microsecond=now.microsecond // 1000 * 1000)


def _statuses(statuses: Collection[NoticeStatus]) -> tuple[NoticeStatus, ...]:
    chosen = tuple(dict.fromkeys(statuses))
    if not chosen or any(status not in NOTICE_STATUSES for status in chosen):
        raise ValueError(f"statuses must name some of {', '.join(NOTICE_STATUSES)}.")
    return chosen


class NoticeStore(ABC):
    """Storage contract for notices, keyed by the application's ``key``."""

    @abstractmethod
    async def get_notice(self, key: str) -> Notice | None:
        """The notice's current occurrence, or ``None`` when it was never raised."""

    @abstractmethod
    async def _list(
        self, statuses: tuple[NoticeStatus, ...], after: str | None, limit: int
    ) -> list[Notice]:
        """Notices in ``statuses`` with a key after ``after``, by key."""

    @abstractmethod
    async def _count(self, statuses: tuple[NoticeStatus, ...]) -> int:
        """How many notices are in ``statuses``."""

    @abstractmethod
    async def _change(
        self, key: str, change: Callable[[Notice | None], Notice | None]
    ) -> Notice | None:
        """Apply ``change`` to the stored notice in one transaction.

        ``change`` returns the notice to store, or ``None`` to leave it as it is; the
        result is the stored notice afterwards.
        """

    async def list_notices(
        self,
        *,
        statuses: Collection[NoticeStatus] = ("open",),
        after: str | None = None,
        limit: int = 50,
    ) -> list[Notice]:
        """Notices in ``statuses``, ordered by key, starting after the key ``after``."""

        if type(limit) is not int or not 1 <= limit <= NOTICE_PAGE_MAX:
            raise ValueError(f"limit must be 1 to {NOTICE_PAGE_MAX}.")
        return await self._list(
            _statuses(statuses), None if after is None else notice_key(after), limit
        )

    async def count_notices(self, *, statuses: Collection[NoticeStatus] = ("open",)) -> int:
        return await self._count(_statuses(statuses))

    async def raise_notice(
        self,
        key: str,
        title: str,
        *,
        text: str | None = None,
        severity: NoticeSeverity = "warning",
    ) -> Notice:
        """Open the notice, or update the open or acknowledged occurrence of it."""

        key = notice_key(key)
        title = _text(title, "title", NOTICE_TITLE_MAX_CHARS)
        text = None if text is None else _text(text, "text", NOTICE_TEXT_MAX_CHARS)
        if severity not in NOTICE_SEVERITIES:
            raise ValueError(f"severity must be one of {', '.join(NOTICE_SEVERITIES)}.")

        def change(current: Notice | None) -> Notice | None:
            now = _now()
            if current is not None and current.status != "resolved":
                if (current.title, current.text, current.severity) == (title, text, severity):
                    return None
                return current.model_copy(
                    update={"title": title, "text": text, "severity": severity, "updated_at": now}
                )
            return Notice(
                key=key,
                occurrence=1 if current is None else current.occurrence + 1,
                status="open",
                severity=severity,
                title=title,
                text=text,
                raised_at=now,
                updated_at=now,
            )

        changed = await self._change(key, change)
        assert changed is not None
        return changed

    async def resolve_notice(self, key: str) -> Notice | None:
        """Resolve the notice; ``None`` when it was never raised."""

        def change(current: Notice | None) -> Notice | None:
            if current is None or current.status == "resolved":
                return None
            now = _now()
            return current.model_copy(
                update={"status": "resolved", "resolved_at": now, "updated_at": now}
            )

        return await self._change(notice_key(key), change)

    async def acknowledge_notice(
        self, key: str, occurrence: int, *, by: str | None = None, reason: str | None = None
    ) -> Notice:
        """Record that a person saw this open occurrence; it then leaves the inbox.

        Acknowledging an occurrence that is already acknowledged returns it unchanged.
        Any other occurrence, or a resolved one, raises :class:`NoticeConflict`.
        """

        key = notice_key(key)
        by = None if by is None else _text(by, "by", NOTICE_TITLE_MAX_CHARS)
        reason = None if reason is None else _text(reason, "reason", NOTICE_TEXT_MAX_CHARS)

        def change(current: Notice | None) -> Notice | None:
            if current is None or current.occurrence != occurrence or current.status != "open":
                return None
            now = _now()
            return current.model_copy(
                update={
                    "status": "acknowledged",
                    "acknowledged_by": by,
                    "acknowledged_reason": reason,
                    "acknowledged_at": now,
                    "updated_at": now,
                }
            )

        changed = await self._change(key, change)
        if changed is None or changed.occurrence != occurrence or changed.status != "acknowledged":
            raise NoticeConflict("This notice occurrence is no longer open.", changed)
        return changed

    async def close(self) -> None:  # noqa: B027 - optional hook; stores without resources skip it
        """Release backend resources. The default store holds none."""


class InMemoryNoticeStore(NoticeStore):
    """Process-local store for tests, with the same rules as the durable stores."""

    def __init__(self) -> None:
        self._notices: dict[str, Notice] = {}

    async def get_notice(self, key: str) -> Notice | None:
        return self._notices.get(notice_key(key))

    async def _list(
        self, statuses: tuple[NoticeStatus, ...], after: str | None, limit: int
    ) -> list[Notice]:
        listed = sorted(
            (notice for notice in self._notices.values() if notice.status in statuses),
            key=lambda notice: notice.key.encode("utf-8"),
        )
        if after is not None:
            listed = [n for n in listed if n.key.encode("utf-8") > after.encode("utf-8")]
        return listed[:limit]

    async def _count(self, statuses: tuple[NoticeStatus, ...]) -> int:
        return sum(notice.status in statuses for notice in self._notices.values())

    async def _change(
        self, key: str, change: Callable[[Notice | None], Notice | None]
    ) -> Notice | None:
        changed = change(self._notices.get(key))
        if changed is not None:
            self._notices[key] = changed
        return self._notices.get(key)


__all__ = [
    "NOTICE_KEY_MAX_BYTES",
    "NOTICE_TEXT_MAX_CHARS",
    "NOTICE_TITLE_MAX_CHARS",
    "InMemoryNoticeStore",
    "Notice",
    "NoticeConflict",
    "NoticeSeverity",
    "NoticeStatus",
    "NoticeStore",
]

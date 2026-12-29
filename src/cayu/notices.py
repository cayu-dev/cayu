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

So the notice is itself the record that something was already raised: an application needs
no "already told them" flag. The store keeps one record per key, with who acknowledged it,
when and why, until ``delete_notice`` erases it; read it with ``app.notice_store.get_notice(key)``. An
occurrence that a later one replaced stays readable as it stood, with its text, who
acknowledged or answered it and how it ended::

    earlier = await app.notice_store.list_earlier_notices("nightly-scan", limit=20)

A notice can also name the ``role`` it is for and the ``agent`` it is about, carry a
``link`` to the application's own page, and hold a few typed ``fields``::

    await app.raise_notice(
        f"claim:{claim.id}",
        "Claim ready for review",
        role="analyst",
        link=f"/claims/{claim.id}",
        fields={"claimed": NoticeAmount(claim.amount, "USD"), "due": claim.due},
    )
    waiting = await app.notice_store.list_notices(role="analyst", limit=50)
    by_due_date = sort_notices(waiting, "due")

A role is an address, not an access rule: it doesn't hide the notice from anyone. Like the
text, all four are replaced each time the notice is raised, and one that isn't given is
cleared. An acknowledgement stands when they change, also when the role does; pass
``reopen`` to ask again. Update every worker before you use them: one on a release without
them that raises the notice again leaves the earlier values, until a newer one raises it.

A notice can also ask for an answer, while no session waits::

    notice = await app.raise_notice(
        "limit",
        "Raise the spending limit?",
        question=NoticeQuestion(choices=("Raise it", "Stop"), answer_by=deadline),
    )
    if notice.question_state == "answered":
        decide(notice.answer.text, by=notice.answer.by)

``app.answer_notice`` records the answer, ``resolve_notice`` withdraws the question, and a
question nobody answered by its deadline reads as expired (``NoticeStore.raise_notice``).

The parts stand alone. :class:`NoticeStore` is the storage contract,
:class:`InMemoryNoticeStore` is a process-local store for tests, and
``SQLiteNoticeStore`` (``cayu.storage.notices_sqlite``) and ``PostgresNoticeStore``
(``cayu.storage.notices_postgres``) keep notices in a table of their own. A
``CayuApp(notice_store=...)`` lists them in its inbox and hands them to the
human-attention receiver; nothing in Runtime requires one.

A notice is never refused for being long, since what it reports may be. A stored notice is
one durable record, bounded by ``DURABLE_EVENT_LIMITS``: the size of record Runtime stores
and serves whole on its read surfaces. When a title, text or acknowledgement reason would
take the record past it, the largest of them is cut to fit and ends with a line saying it
was cut and by which limit, and a warning is logged. ``CayuApp`` redacts title, text and
reason before the store sees them, so a cut never keeps part of a configured secret; code
that writes to a ``NoticeStore`` directly passes text that is already redacted. A key is an identifier the stores index and
the inbox carries in item ids, bounded like a session id (``MAX_SESSION_ID_BYTES``).
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from collections.abc import Callable, Collection, Iterable, Mapping
from datetime import UTC, datetime
from hashlib import sha256
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field

from cayu._notice_details import (
    NOTICE_ROLE_MAX_BYTES,
    NoticeAmount,
    NoticeField,
    NoticeFieldType,
    NoticeFieldValue,
    checked_details,
    notice_role,
    sorted_by_field,
    stored_notice_details,
    with_notice_details,
)
from cayu._notice_questions import (
    NoticeAnswer,
    NoticeQuestion,
    NoticeQuestionState,
    question_identity,
    question_state,
    waits_on_person,
)
from cayu._validation import (
    DURABLE_EVENT_LIMITS,
    MAX_SESSION_ID_BYTES,
    require_durable_clean_nonblank,
    require_durable_nonblank,
)

NoticeSeverity = Literal["info", "warning", "error"]
NoticeStatus = Literal["open", "acknowledged", "resolved"]
NOTICE_SEVERITIES: tuple[NoticeSeverity, ...] = ("info", "warning", "error")
NOTICE_STATUSES: tuple[NoticeStatus, ...] = ("open", "acknowledged", "resolved")
#: Longest notice key, in UTF-8 bytes: an identifier the stores index (primary key) and the
#: inbox carries in item ids, bounded like the session ids it carries the same way.
NOTICE_KEY_MAX_BYTES = MAX_SESSION_ID_BYTES
#: Most key prefixes one ``list_notices_with_prefixes`` call reads.
MAX_NOTICE_KEY_PREFIXES = 200
#: Largest stored notice, as compact UTF-8 JSON: one durable record served whole.
NOTICE_RECORD_MAX_BYTES = DURABLE_EVENT_LIMITS.max_bytes
#: Ends a field that was cut; it says only what is true of any field cut here.
_CUT_MARK = (
    f"\n[Cut to fit this notice within Runtime's {NOTICE_RECORD_MAX_BYTES}-byte durable "
    "record limit.]"
)
#: What may be cut to fit a raised notice; the largest goes first.
_CUTTABLE = ("text", "title")
#: Notices one read of :meth:`NoticeStore._open_with_deadline`'s default takes.
_DEADLINE_PAGE = 200
#: How many notices one read brings while erasing those under a prefix.
_ERASURE_PAGE = 200
_LOG = logging.getLogger(__name__)


class Notice(BaseModel):
    """One notice as the store keeps it: its current occurrence and state."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    key: str
    #: Goes up each time the notice opens; a new occurrence is a new inbox item. The first is
    #: 1, or above every occurrence the store has erased (``NoticeStore.delete_notice``).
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
    #: Who ``text`` may be shown to, as whoever raised the notice recorded it, bound to the
    #: text it was recorded for (``bound_text_audience``); read it with
    #: :func:`notice_text_audience`. ``None`` when none was recorded. A store keeps it beside
    #: the notice, never inside its record (``model_dump_json`` leaves it out), so a release
    #: that predates it still reads the notice; a store of your own must persist it too, or
    #: it is lost and the text reads as having no recorded audience.
    text_audience: str | None = Field(default=None, exclude=True)
    #: Who it is for, what it is about, the page to deal with it on, and its values. A store
    #: keeps them beside the record too, as ``stored_notice_details`` writes them and
    #: ``with_notice_details`` reads them, for the same reason as ``text_audience``.
    role: str | None = Field(default=None, exclude=True)
    agent: str | None = Field(default=None, exclude=True)
    link: str | None = Field(default=None, exclude=True)
    fields: tuple[NoticeField, ...] = Field(default=(), exclude=True)
    #: What it asks a person and what they answered, kept beside the record like the
    #: values above; ``question_state`` says what has come of it.
    question: NoticeQuestion | None = Field(default=None, exclude=True)
    answer: NoticeAnswer | None = Field(default=None, exclude=True)
    #: Tells one question from another; a store keeps it with the question.
    question_identity: str | None = Field(default=None, exclude=True)
    #: Why the application resolved it, when it said so.
    resolved_reason: str | None = Field(default=None, exclude=True)
    #: When a later occurrence replaced this one; ``None`` for the current one.
    replaced_at: datetime | None = Field(default=None, exclude=True)

    @property
    def question_state(self) -> NoticeQuestionState | None:
        """``open``, ``answered``, ``withdrawn`` (resolved or replaced without an answer),
        ``expired`` or ``acknowledged`` (by a release without questions); ``None`` when the notice
        asks nothing. A question expires by the clock: nothing writes that down, and
        nothing announces it."""

        return question_state(self, _now())

    @property
    def waits_on_person(self) -> bool:
        """Whether the notice waits on a person now: it is open, and its question, if it
        asks one, hasn't expired. ``status`` alone still says ``open`` after that."""

        return waits_on_person(self, _now())


#: What :func:`notice_text_audience` gives for an audience recorded for other text than the
#: notice now has: a binary that predates audiences rewrote the text, or a cut shortened it.
#: Whoever records audiences must read it as "can't tell who this text is for".
NOTICE_TEXT_AUDIENCE_UNKNOWN = "unknown"


def _text_sha256(text: str | None) -> str | None:
    return None if text is None else sha256(text.encode("utf-8")).hexdigest()


def bound_text_audience(audience: str | None, text: str | None) -> str | None:
    """``audience`` bound to ``text``, as ``Notice.text_audience`` keeps it."""

    if audience is None:
        return None
    return json.dumps(
        {"audience": audience, "text_sha256": _text_sha256(text)},
        sort_keys=True,
        separators=(",", ":"),
    )


def audience_of_text(bound: str | None, text: str | None) -> str | None:
    """The audience ``bound`` (``bound_text_audience``) records for ``text``: ``None`` when
    there is none, :data:`NOTICE_TEXT_AUDIENCE_UNKNOWN` when it was recorded for other text
    or can't be read."""

    if bound is None:
        return None
    try:
        recorded = json.loads(bound)
        audience, digest = recorded["audience"], recorded["text_sha256"]
    except (ValueError, TypeError, KeyError):
        return NOTICE_TEXT_AUDIENCE_UNKNOWN
    if type(audience) is not str or digest != _text_sha256(text):
        return NOTICE_TEXT_AUDIENCE_UNKNOWN
    return audience


def notice_text_audience(notice: Notice) -> str | None:
    """Who ``notice``'s text may be shown to, as its writer recorded it: ``None`` when no
    audience was recorded, :data:`NOTICE_TEXT_AUDIENCE_UNKNOWN` when the one recorded was
    for other text than the notice now has, or can't be read."""

    return audience_of_text(notice.text_audience, notice.text)


class NoticeConflict(RuntimeError):
    """An acknowledgement or answer named an occurrence that no longer takes one, a
    resolution a notice that changed since it was read, or a raise another question than
    the one a person answered. ``notice`` is the notice as it now stands."""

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


def _text(value: object, field_name: str) -> str:
    if type(value) is not str:
        raise TypeError(f"{field_name} must be a string.")
    return require_durable_nonblank(value, field_name)


def _record_bytes(notice: Notice) -> int:
    details = stored_notice_details(notice)
    return len(notice.model_dump_json().encode("utf-8")) + (
        0 if details is None else len(details.encode("utf-8"))
    )


def _fitted(notice: Notice, fields: tuple[str, ...], *, warn: bool = True) -> Notice:
    """``notice`` within ``NOTICE_RECORD_MAX_BYTES``, cutting the largest of ``fields`` first.

    Each field is cut at most once, to the longest prefix that fits, so a short field (an
    acknowledgement's reason) stays whole while a long one (the text) makes room. A field
    cut before keeps one marker.
    """

    remaining = list(fields)
    while _record_bytes(notice) > NOTICE_RECORD_MAX_BYTES:
        present = [field for field in remaining if getattr(notice, field) is not None]
        if not present:
            raise ValueError(
                f"Notice {notice.key!r} can't fit the {NOTICE_RECORD_MAX_BYTES}-byte durable "
                f"record limit even with its {', '.join(fields)} cut. A role, agent, link, "
                "fields, question and answer are never cut."
            )
        field = max(present, key=lambda name: len(getattr(notice, name)))
        remaining.remove(field)
        value = getattr(notice, field).removesuffix(_CUT_MARK)
        # The longest prefix whose record fits; JSON escaping makes size non-linear.
        low, high = 0, len(value)
        while low < high:
            middle = (low + high + 1) // 2
            trial = notice.model_copy(update={field: value[:middle] + _CUT_MARK})
            if _record_bytes(trial) <= NOTICE_RECORD_MAX_BYTES:
                low = middle
            else:
                high = middle - 1
        notice = notice.model_copy(update={field: value[:low] + _CUT_MARK})
        if warn:
            _LOG.warning(
                "Notice %r: its %s was cut to fit the %d-byte durable record limit.",
                notice.key,
                field.removeprefix("acknowledged_").removeprefix("resolved_"),
                NOTICE_RECORD_MAX_BYTES,
            )
    return notice


def _same_stored_text(current: Notice, text: str | None) -> bool:
    """Whether ``text`` (already redacted) would be stored as ``current.text``."""

    if current.text == text:
        return True
    if current.text is None or text is None or not current.text.endswith(_CUT_MARK):
        return False
    try:
        fitted = _fitted(current.model_copy(update={"text": text}), ("text",), warn=False)
    except ValueError:
        return False
    return fitted.text == current.text


def _now() -> datetime:
    return datetime.now(UTC)


def _closed_question(notice: Notice, state: NoticeQuestionState | None) -> str:
    if state == "answered":
        return "This question was already answered."
    if state == "expired":
        return "This question expired before it was answered."
    if state == "withdrawn":
        because = "" if notice.resolved_reason is None else f" {notice.resolved_reason}"
        return f"The application withdrew this question.{because}"
    return "This question was acknowledged without an answer."


def _key_order(key: str) -> bytes:
    # Every store orders keys by their UTF-8 bytes.
    return key.encode("utf-8")


def _prefix_end(prefix: str) -> str:
    """The least string above every key that starts with ``prefix``.

    UTF-8 byte order is code point order, so raising the last code point that can be
    raised (skipping the surrogates, which no key holds) bounds the prefix's run.
    """

    head = prefix
    while head:
        last = ord(head[-1])
        if last < 0x10FFFF:
            following = 0xE000 if 0xD800 <= last + 1 <= 0xDFFF else last + 1
            return head[:-1] + chr(following)
        head = head[:-1]
    raise ValueError("A key prefix made only of the highest code point has no end.")


def _statuses(statuses: Collection[NoticeStatus]) -> tuple[NoticeStatus, ...]:
    chosen = tuple(dict.fromkeys(statuses))
    if not chosen or any(status not in NOTICE_STATUSES for status in chosen):
        raise ValueError(f"statuses must name some of {', '.join(NOTICE_STATUSES)}.")
    return chosen


#: What :meth:`NoticeStore._change` applies to a stored notice.
NoticeChange = Callable[["Notice | None", int], "Notice | None"]


class NoticeStore(ABC):
    """Storage contract for notices, keyed by the application's ``key``."""

    #: Whether the store keeps a notice's role, agent, link and fields, what it asks and
    #: what came of that. A store of your own
    #: that writes ``stored_notice_details`` and reads ``with_notice_details`` sets it; one
    #: that doesn't say so refuses to raise a notice with any of them, rather than lose them.
    keeps_details: ClassVar[bool] = False
    #: Whether the store keeps an occurrence that a later one replaced. A store of your own
    #: that copies the stored notice in the transaction that writes a higher ``occurrence``,
    #: and implements ``_earlier``, sets it.
    keeps_earlier: ClassVar[bool] = False
    #: Whether the bytes of a deleted notice can outlive it outside the store's rows: in
    #: freed space of a database file, or in its log.
    leaves_erased_bytes: ClassVar[bool] = True

    @abstractmethod
    async def get_notice(self, key: str) -> Notice | None:
        """The notice's current occurrence, or ``None`` when it was never raised."""

    async def get_notice_occurrence(self, key: str, occurrence: int) -> Notice | None:
        """One occurrence of the notice, the current one or an earlier one.

        ``None`` when it was never raised, or isn't kept: one replaced before its store kept
        them, or by a process on a release that doesn't. It checks no access: an earlier
        occurrence has its own ``role`` and :func:`notice_text_audience`.
        """

        if type(occurrence) is not int or occurrence < 1:
            raise ValueError("occurrence must be a whole number of at least 1.")
        current = await self.get_notice(key)
        if current is None or current.occurrence < occurrence:
            return None
        if current.occurrence == occurrence:
            return current
        if not self.keeps_earlier:
            return None
        found = await self._earlier(current.key, occurrence + 1, 1)
        return found[0] if found and found[0].occurrence == occurrence else None

    async def list_earlier_notices(
        self, key: str, *, limit: int, before: int | None = None
    ) -> list[Notice]:
        """One page of the occurrences that later ones replaced, newest first.

        Each reads as it stood when it was replaced, with ``replaced_at``. Page with
        ``before``, the last ``occurrence`` you have, until a page is short. Seeing
        the current occurrence gives no access to an earlier one: check its own ``role`` and
        :func:`notice_text_audience`.
        """

        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive whole number.")
        if before is not None and (type(before) is not int or before < 1):
            raise ValueError("before must name an occurrence: a whole number of at least 1.")
        if not self.keeps_earlier:
            raise NotImplementedError(
                f"{type(self).__name__} doesn't keep earlier occurrences "
                "(NoticeStore.keeps_earlier)."
            )
        return await self._earlier(notice_key(key), before, limit)

    async def _earlier(self, key: str, before: int | None, limit: int) -> list[Notice]:
        """The kept occurrences of ``key`` below ``before``, newest first."""

        raise NotImplementedError

    @abstractmethod
    async def _list(
        self, statuses: tuple[NoticeStatus, ...], after: str | None, limit: int
    ) -> list[Notice]:
        """Notices in ``statuses`` with a key after ``after``, by key."""

    @abstractmethod
    async def _count(self, statuses: tuple[NoticeStatus, ...]) -> int:
        """How many notices are in ``statuses``."""

    @abstractmethod
    async def _change(self, key: str, change: NoticeChange) -> Notice | None:
        """Apply ``change`` to the stored notice in one transaction.

        ``change`` gets the stored notice and the occurrence a first one starts at
        (``delete_notice``). It returns the notice to store, or ``None`` to leave it as it
        is; the result is the stored notice afterwards.
        """

    @abstractmethod
    async def delete_notice(self, key: str) -> bool:
        """Erase the notice, whatever its status, and every earlier occurrence of it;
        ``False`` when there is none.

        Unlike ``resolve_notice`` this keeps nothing: neither its text nor what a person
        answered. The store remembers one number for all of them, the highest occurrence it
        erased, in the same transaction and for good, and a key raised for the first time
        starts above it. So an answer still on its way for an erased notice never settles
        one raised later under the same key.
        """

    async def delete_notices_with_prefix(self, prefix: str) -> int:
        """Erase every notice whose key starts with ``prefix``, as ``delete_notice`` does,
        and say how many there were.

        For an application that erases one of its customers or projects for good. Open
        questions go too; an answer that comes later finds nothing. End the prefix where
        the name in your keys ends (``"customer-7:"``), since ``"customer-7"`` also starts
        the keys of customer 70. An empty prefix is refused.

        Each notice goes in a transaction of its own, so a call that was cut short is
        finished by making it again. Stop raising notices under the prefix first: one
        raised during the call can stay.
        """

        if type(prefix) is not str:
            raise TypeError("prefix must be a string.")
        if not prefix.strip():
            raise ValueError("prefix must not be empty: it would erase every notice.")
        # The pages hold only longer keys. A key never starts or ends with a space.
        erased = int(prefix == prefix.strip() and await self.delete_notice(prefix))
        after: str | None = None
        while page := await self.list_notices_with_prefixes(
            (prefix,), limit=_ERASURE_PAGE, statuses=NOTICE_STATUSES, after=after
        ):
            for notice in page:
                # Nothing is erased on the word of a store's own order of keys alone.
                if notice.key.startswith(prefix):
                    erased += await self.delete_notice(notice.key)
            after = page[-1].key
        return erased

    async def list_notices(
        self,
        *,
        limit: int,
        statuses: Collection[NoticeStatus] = ("open",),
        after: str | None = None,
        role: str | None = None,
    ) -> list[Notice]:
        """One page of notices in ``statuses``, ordered by key, after the key ``after``.

        The caller chooses the page size and pages with ``after`` until a page is short.
        ``role`` keeps those raised for exactly that role. The SQLite and PostgreSQL stores
        read them from an index, whatever else the inbox holds.
        """

        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive whole number.")
        chosen = _statuses(statuses)
        after = None if after is None else notice_key(after)
        if role is None:
            return await self._list(chosen, after, limit)
        return await self._list_role(notice_role(role), chosen, after, limit)

    async def _list_role(
        self, role: str, statuses: tuple[NoticeStatus, ...], after: str | None, limit: int
    ) -> list[Notice]:
        """Notices in ``statuses`` raised for ``role`` with a key after ``after``, by key.

        This default pages through every notice in ``statuses``. The durable stores Cayu
        ships read an index instead.
        """

        found: list[Notice] = []
        while True:
            page = await self._list(statuses, after, limit)
            found += [notice for notice in page if notice.role == role]
            if len(page) < limit or len(found) >= limit:
                return found[:limit]
            if after is not None and _key_order(page[-1].key) <= _key_order(after):
                raise RuntimeError("The notice store's pages did not advance by key.")
            after = page[-1].key

    async def _list_prefixed(
        self,
        ranges: tuple[tuple[str, str], ...],
        statuses: tuple[NoticeStatus, ...],
        after: str | None,
        limit: int,
    ) -> list[Notice]:
        """Notices in ``statuses`` with a key after ``after`` and above the start and below
        the end of one of ``ranges``, by key. A start is the prefix itself, and the end
        bounds it in the order of UTF-8; a store that sorts otherwise compares the prefix.

        This default reads one ``_list`` page per range; the stores Cayu ships override it
        with one query. Keys come back in order, so a range's first ``limit`` keys after
        the cursor hold every key of it that can be among the first ``limit`` overall.
        Ranges may overlap, so each notice is kept once.
        """

        found: dict[str, Notice] = {}
        for start, end in ranges:
            cursor = start if after is None or _key_order(after) < _key_order(start) else after
            for notice in await self._list(statuses, cursor, limit):
                if _key_order(notice.key) < _key_order(end):
                    found[notice.key] = notice
        return sorted(found.values(), key=lambda notice: _key_order(notice.key))[:limit]

    async def list_notices_with_prefixes(
        self,
        prefixes: Collection[str],
        *,
        limit: int,
        statuses: Collection[NoticeStatus] = ("open",),
        after: str | None = None,
    ) -> list[Notice]:
        """One page of notices in ``statuses`` whose key starts with one of ``prefixes``
        and is longer than it, ordered by key, after the key ``after``.

        The stores Cayu ships read a page in one query, so a caller looking up a few
        known groups of keys (the flags on the revisions it is about to show, say) makes
        one read instead of one per group. Page with ``after`` until a page is short.
        """

        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive whole number.")
        if isinstance(prefixes, str):
            raise TypeError("prefixes must be a collection of key prefixes, not one string.")
        chosen = tuple(dict.fromkeys(prefixes))
        if not 1 <= len(chosen) <= MAX_NOTICE_KEY_PREFIXES:
            raise ValueError(f"prefixes must name 1 to {MAX_NOTICE_KEY_PREFIXES} key prefixes.")
        for prefix in chosen:
            if type(prefix) is not str or not prefix:
                raise ValueError("Each key prefix must be a nonempty string.")
        ranges = tuple((prefix, _prefix_end(prefix)) for prefix in chosen)
        return await self._list_prefixed(
            ranges, _statuses(statuses), None if after is None else notice_key(after), limit
        )

    async def _open_with_deadline(self) -> list[Notice]:
        """The open notices whose question has a deadline, for :meth:`count_notices`.

        This default pages through every open notice. The durable stores Cayu ships read
        only the rows that hold a deadline."""

        found: list[Notice] = []
        after: str | None = None
        while page := await self._list(("open",), after, _DEADLINE_PAGE):
            found += [n for n in page if n.question is not None and n.question.answer_by]
            if len(page) < _DEADLINE_PAGE:
                break
            after = page[-1].key
        return found

    async def count_notices(self, *, statuses: Collection[NoticeStatus] = ("open",)) -> int:
        """How many notices are in ``statuses``, leaving out the open ones whose question
        expired: nobody can answer those any more. ``list_notices`` still returns them, so
        an application can find what went unanswered."""

        chosen = _statuses(statuses)
        counted = await self._count(chosen)
        if "open" not in chosen or not self.keeps_details:
            return counted
        now = _now()
        waiting = await self._open_with_deadline()
        expired = sum(not waits_on_person(notice, now) for notice in waiting)
        # Two reads: a notice settled between them may be missing from the first.
        return max(0, counted - expired)

    async def raise_notice(
        self,
        key: str,
        title: str,
        *,
        text: str | None = None,
        severity: NoticeSeverity = "warning",
        reopen: int | None = None,
        reopen_if_changed: bool = False,
        text_audience: str | None = None,
        role: str | None = None,
        agent: str | None = None,
        link: str | None = None,
        fields: Mapping[str, NoticeFieldValue] | None = None,
        question: NoticeQuestion | None = None,
    ) -> Notice:
        """Open the notice, or update the open or acknowledged occurrence of it.

        ``reopen`` names an acknowledged occurrence: while the notice is still that
        occurrence, raising opens the next one instead of updating it, in the same
        transaction. So callers that decided at once to ask again open one occurrence.
        With ``reopen_if_changed=True``, raising over an acknowledged occurrence compares
        ``text`` as it would be stored (after redaction) with that occurrence's text in the
        same transaction: the same text leaves the acknowledged occurrence unchanged (title,
        text, times and acknowledgement stay), while another text opens the next occurrence
        and keeps the acknowledged one with its text.
        ``text_audience`` (``Notice.text_audience``) is written with the text, every time,
        bound to the text as stored. ``role``, ``agent``, ``link`` and ``fields`` are
        replaced every time too, and are never cut: they are refused when they leave no
        room in the record.

        With ``question`` the notice asks a person for an answer. One occurrence is one
        question: its title, text, choices, link and fields. Raising the same question
        again keeps its first deadline and returns what came of it: the answer, or that it
        expired. ``reopen`` asks an answered or expired one again. Another question opens
        the next occurrence, except over an answer, which it would erase: that raises
        :class:`NoticeConflict` unless ``reopen`` names the answered occurrence.
        """

        key = notice_key(key)
        title = _text(title, "title")
        text = None if text is None else _text(text, "text")
        if severity not in NOTICE_SEVERITIES:
            raise ValueError(f"severity must be one of {', '.join(NOTICE_SEVERITIES)}.")
        if reopen is not None and (type(reopen) is not int or reopen < 1):
            raise ValueError("reopen must name an occurrence: a whole number of at least 1.")
        if type(reopen_if_changed) is not bool:
            raise TypeError("reopen_if_changed must be a bool.")
        if text_audience is not None and (
            type(text_audience) is not str
            or len(text_audience.encode("utf-8")) > NOTICE_RECORD_MAX_BYTES
        ):
            # Kept beside the record, so bounded as the record is.
            raise ValueError(
                f"text_audience must be text of at most {NOTICE_RECORD_MAX_BYTES} UTF-8 bytes."
            )

        details = checked_details(role=role, agent=agent, link=link, fields=fields)
        if question is not None and type(question) is not NoticeQuestion:
            raise TypeError("question must be a NoticeQuestion.")
        if (any(details.values()) or question is not None) and not self.keeps_details:
            raise NotImplementedError(
                f"{type(self).__name__} doesn't keep a notice's role, agent, link, fields or "
                "question (NoticeStore.keeps_details)."
            )
        identity = question_identity(question, title=title, text=text, details=details)

        def bound(notice: Notice) -> Notice:
            return notice.model_copy(
                update={"text_audience": bound_text_audience(text_audience, notice.text)}
            )

        def updated_occurrence(current: Notice, now: datetime) -> Notice | None:
            updated = bound(
                _fitted(
                    current.model_copy(
                        update={
                            "title": title,
                            "text": text,
                            "severity": severity,
                            **details,
                        }
                    ),
                    _CUTTABLE,
                )
            )
            if updated == current:
                return None
            return updated.model_copy(update={"updated_at": now})

        def change(current: Notice | None, first: int) -> Notice | None:
            now = _now()
            state = None if current is None else question_state(current, now)
            asked_again = (
                current is not None
                and (current.status == "acknowledged" or state == "expired")
                and current.occurrence == reopen
            )
            if current is not None and current.status != "resolved" and not asked_again:
                same = current.question_identity == identity
                if state == "answered" and not same:
                    raise NoticeConflict(
                        "A person answered this notice's question. Resolve the notice once "
                        "the answer is used, or name its occurrence in reopen, to ask "
                        "another.",
                        current,
                    )
                if same and state in ("answered", "expired"):
                    return None
                if same and state != "acknowledged":
                    if reopen_if_changed and current.status == "acknowledged":
                        if _same_stored_text(current, text):
                            return None
                    else:
                        return updated_occurrence(current, now)
            fresh = Notice(
                key=key,
                occurrence=first if current is None else current.occurrence + 1,
                status="open",
                severity=severity,
                title=title,
                text=text,
                raised_at=now,
                updated_at=now,
                question=question,
                question_identity=identity,
                **details,
            )
            return bound(_fitted(fresh, _CUTTABLE))

        changed = await self._change(key, change)
        assert changed is not None
        return changed

    async def resolve_notice(
        self, key: str, *, seen: Notice | None = None, reason: str | None = None
    ) -> Notice | None:
        """Resolve the notice; ``None`` when it was never raised.

        This withdraws a question nobody answered, and ``reason`` says why to whoever
        still tries. An answer stays readable until the notice is raised again.

        ``seen`` is the notice as the caller read it when it decided to resolve it. One that
        was raised again, updated, acknowledged or resolved since is left as it is, checked
        in the same transaction, and :class:`NoticeConflict` raised with it as it now stands.
        """

        reason = None if reason is None else _text(reason, "reason")
        if reason is not None and not self.keeps_details:
            raise NotImplementedError(
                f"{type(self).__name__} doesn't keep why a notice was resolved "
                "(NoticeStore.keeps_details)."
            )
        changed_since = False

        def change(current: Notice | None, first: int) -> Notice | None:
            nonlocal changed_since
            changed_since = seen is not None and current != seen
            if current is None or current.status == "resolved" or changed_since:
                return None
            now = _now()
            resolved = current.model_copy(
                update={
                    "status": "resolved",
                    "resolved_at": now,
                    "resolved_reason": reason,
                    "updated_at": now,
                }
            )
            if reason is None:
                return resolved
            return _fitted(resolved, (*_CUTTABLE, "resolved_reason"))

        notice = await self._change(notice_key(key), change)
        if changed_since:
            raise NoticeConflict("This notice changed since it was read.", notice)
        return notice

    async def acknowledge_notice(
        self, key: str, occurrence: int, *, by: str | None = None, reason: str | None = None
    ) -> Notice:
        """Record that a person saw this open occurrence; it then leaves the inbox.

        Acknowledging an occurrence that is already acknowledged returns it unchanged.
        Any other occurrence, or a resolved one, raises :class:`NoticeConflict`, and so
        does one that asks a question: seeing it is no answer.
        """

        key = notice_key(key)
        by = None if by is None else _text(by, "by")
        reason = None if reason is None else _text(reason, "reason")

        def change(current: Notice | None, first: int) -> Notice | None:
            if current is None or current.occurrence != occurrence:
                return None
            if current.question is not None and (
                current.status == "open" or current.answer is not None
            ):
                raise NoticeConflict(
                    "This notice asks a question, which takes an answer, not an acknowledgement.",
                    current,
                )
            if current.status != "open":
                return None
            now = _now()
            acknowledged = current.model_copy(
                update={
                    "status": "acknowledged",
                    "acknowledged_by": by,
                    "acknowledged_reason": reason,
                    "acknowledged_at": now,
                    "updated_at": now,
                }
            )
            # Who acknowledged is an identity and is never cut. The largest free text makes
            # room: a cut notice's text, and the reason only when it is itself the largest.
            return _fitted(acknowledged, (*_CUTTABLE, "acknowledged_reason"))

        changed = await self._change(key, change)
        if changed is None or changed.occurrence != occurrence or changed.status != "acknowledged":
            raise NoticeConflict("This notice occurrence is no longer open.", changed)
        return changed

    async def answer_notice(
        self, key: str, occurrence: int, text: str, *, by: str | None = None
    ) -> Notice:
        """Record a person's answer to the question this occurrence asks.

        The first answer counts: the same answer again returns it unchanged, and another
        one raises :class:`NoticeConflict`, as does a question that was withdrawn, has
        expired or was replaced; the conflict's ``notice`` holds what was recorded. With
        choices, ``text`` must be one of them, or :class:`ValueError` is raised. The
        deadline is checked in the transaction that writes the answer, by this process's
        clock.
        """

        key = notice_key(key)
        text = _text(text, "text")
        by = None if by is None else _text(by, "by")

        def change(current: Notice | None, first: int) -> Notice | None:
            now = _now()
            if current is None or current.occurrence != occurrence:
                raise NoticeConflict("This notice occurrence is no longer open.", current)
            if current.question is None:
                raise NoticeConflict("This notice asks no question.", current)
            state = question_state(current, now)
            if current.answer is not None and current.answer.text == text:
                return None
            if state != "open":
                raise NoticeConflict(_closed_question(current, state), current)
            choices = current.question.choices
            if choices and text not in choices:
                raise ValueError("The answer must be one of the question's choices.")
            answered = current.model_copy(
                update={
                    "status": "acknowledged",
                    "answer": NoticeAnswer(text=text, by=by, at=now),
                    "acknowledged_by": by,
                    "acknowledged_at": now,
                    "updated_at": now,
                }
            )
            return _fitted(answered, _CUTTABLE)

        changed = await self._change(key, change)
        assert changed is not None
        return changed

    async def close(self) -> None:  # noqa: B027 - optional hook; stores without resources skip it
        """Release backend resources. The default store holds none."""


def sort_notices(
    notices: Iterable[Notice], field: str, *, descending: bool = False
) -> list[Notice]:
    """``notices`` ordered by the field named ``field``.

    Values of different types, or amounts in different currencies, are never compared: the
    amounts come first, one currency after another, then the numbers, the dates and the
    texts, and ``descending`` turns the order around inside each. A notice without the
    field comes last either way. Texts go by code point, and equal values stay in the order
    given.
    """

    return sorted_by_field(
        notices, field, fields=lambda notice: notice.fields, descending=descending
    )


class InMemoryNoticeStore(NoticeStore):
    """Process-local store for tests, with the same rules as the durable stores."""

    keeps_details = True
    keeps_earlier = True
    leaves_erased_bytes = False

    def __init__(self) -> None:
        self._notices: dict[str, Notice] = {}
        self._highest_erased = 0
        self._replaced: dict[str, list[Notice]] = {}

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

    async def _change(self, key: str, change: NoticeChange) -> Notice | None:
        current = self._notices.get(key)
        changed = change(current, self._highest_erased + 1)
        if changed is not None:
            if current is not None and changed.occurrence > current.occurrence:
                replaced = current.model_copy(update={"replaced_at": changed.raised_at})
                self._replaced.setdefault(key, []).append(replaced)
            self._notices[key] = changed
        return self._notices.get(key)

    async def _earlier(self, key: str, before: int | None, limit: int) -> list[Notice]:
        kept = reversed(self._replaced.get(key, []))
        return [n for n in kept if before is None or n.occurrence < before][:limit]

    async def delete_notice(self, key: str) -> bool:
        erased = self._notices.pop(notice_key(key), None)
        if erased is None:
            return False
        self._replaced.pop(erased.key, None)
        self._highest_erased = max(self._highest_erased, erased.occurrence)
        return True


__all__ = [
    "MAX_NOTICE_KEY_PREFIXES",
    "NOTICE_KEY_MAX_BYTES",
    "NOTICE_RECORD_MAX_BYTES",
    "NOTICE_ROLE_MAX_BYTES",
    "NOTICE_TEXT_AUDIENCE_UNKNOWN",
    "InMemoryNoticeStore",
    "Notice",
    "NoticeAmount",
    "NoticeAnswer",
    "NoticeConflict",
    "NoticeField",
    "NoticeFieldType",
    "NoticeFieldValue",
    "NoticeQuestion",
    "NoticeQuestionState",
    "NoticeSeverity",
    "NoticeStatus",
    "NoticeStore",
    "audience_of_text",
    "bound_text_audience",
    "notice_text_audience",
    "sort_notices",
    "stored_notice_details",
    "with_notice_details",
]

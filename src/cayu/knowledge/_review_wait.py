"""Waiting for a person asked about a revision (``KnowledgeChecks(ask_wait=...)``).

A review names a revision and its question's window end, sealed with a key derived from
the application's alias keyring, or its ``CAYU_HUMAN_REVIEW_KEY`` without one (else the
registry's own, for one process), so the wait tool trusts the end
without reading the flag: a model can't make one up or move it.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
from collections.abc import Callable, Iterable, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

from cayu.knowledge._cannot_tell_flags import RECHECK_CANNOT_TELL_REASON
from cayu.knowledge.flags import KnowledgeFlag, current_knowledge_flags, parse_knowledge_flag_key
from cayu.knowledge.records import MAX_KNOWLEDGE_ENTRY_ID_BYTES, KnowledgeRevisionRef
from cayu.notices import NoticeStore

KNOWLEDGE_REVIEW_WAIT_TOOL_NAME = "await_knowledge_review"
#: How the line starts that stands in for a revision's text while a person is asked about
#: it; the review to pass to the wait tool follows.
KNOWLEDGE_REVIEW_PREFIX = (
    "Withheld while a person is asked whether this still holds. If the "
    f"{KNOWLEDGE_REVIEW_WAIT_TOOL_NAME} tool is available, pass it this review to wait for "
    "their answer (several may go in one call), then read the entry again: "
)
_EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
_MICROSECOND = timedelta(microseconds=1)
_LATEST = datetime.max.replace(tzinfo=UTC)
# Hex digits of the seal kept: 128 bits.
_SEAL_CHARS = 32
# Digits of a durable 64-bit integer (a revision; the window's end in microseconds).
_INT_DIGITS = 19
_BASE64 = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_")
# The purpose the seal's key is derived for from the application's key.
_KEY_PURPOSE = "knowledge review wait"
#: Longest review: the entry id in unpadded base64, the revision and the window's end,
#: the seal, 3 dots.
MAX_KNOWLEDGE_REVIEW_CHARS = (
    -(-MAX_KNOWLEDGE_ENTRY_ID_BYTES * 4 // 3) + 2 * _INT_DIGITS + _SEAL_CHARS + 3
)
MAX_KNOWLEDGE_REVIEW_LINE_BYTES = len(KNOWLEDGE_REVIEW_PREFIX.encode()) + MAX_KNOWLEDGE_REVIEW_CHARS


def later(at: datetime, by: timedelta) -> datetime:
    """``at + by``, or the latest time there is when that is past it."""

    try:
        return at + by
    except OverflowError:
        return _LATEST


def bind_application(
    checks: Any,
    keyring: Any,
    clock: Callable[[], datetime] | None,
    *,
    review_key: bytes | None = None,
) -> None:
    """Give ``checks`` (with ``ask_wait``) the app's seal key, from the keyring's active
    key or else ``review_key`` (``CAYU_HUMAN_REVIEW_KEY``), and its clock (``None``: the
    wall clock), the one wakes are due by. Another application's different key or clock
    is refused."""

    if checks.ask_wait is None:
        return
    from cayu.approvals.review import _application_binding_key

    key = _application_binding_key(keyring, review_key, purpose=_KEY_PURPOSE)
    if key is not None:
        if checks._review_keyring and not hmac.compare_digest(checks._review_key, key):
            raise ValueError("These KnowledgeChecks already seal with another app's key.")
        checks._review_key, checks._review_keyring = key, True
    if checks._clock is None:
        checks._clock = clock
    elif checks._clock != clock:
        # ``None`` is the wall clock, on either side.
        raise ValueError("KnowledgeChecks with ask_wait must use the application's clock.")


def _seal(key: bytes, entry_id: str, revision: int, until: int) -> bytes:
    body = json.dumps([entry_id, revision, until]).encode()
    return hmac.new(key, body, hashlib.sha256).hexdigest()[:_SEAL_CHARS].encode()


def review_token(key: bytes, ref: KnowledgeRevisionRef, until: datetime) -> str:
    """The review for ``ref`` whose window ends at ``until``."""

    micros = (until - _EPOCH) // _MICROSECOND
    entry = base64.urlsafe_b64encode(ref.entry_id.encode()).decode().rstrip("=")
    seal = _seal(key, ref.entry_id, ref.revision, micros).decode()
    return f"{entry}.{ref.revision}.{micros}.{seal}"


def read_review_token(key: bytes, token: object) -> tuple[KnowledgeRevisionRef, datetime] | None:
    """The revision and window end ``token`` names, or ``None`` unless it is exactly a
    review ``key`` sealed. Never raises."""

    try:
        return _read(key, token)
    except Exception:
        return None


def _number(part: str) -> int | None:
    canonical = part.isdigit() and len(part) <= _INT_DIGITS and str(int(part)) == part
    return int(part) if canonical else None


def _read(key: bytes, token: object) -> tuple[KnowledgeRevisionRef, datetime] | None:
    if type(token) is not str or len(token) > MAX_KNOWLEDGE_REVIEW_CHARS or not token.isascii():
        return None
    parts = token.split(".")
    if len(parts) != 4:
        return None
    entry, seal = parts[0], parts[3]
    revision, micros = _number(parts[1]), _number(parts[2])
    if revision is None or micros is None or not entry or not set(entry) <= _BASE64:
        return None
    if len(seal) != _SEAL_CHARS or not set(seal) <= set("0123456789abcdef"):
        return None
    raw = base64.urlsafe_b64decode(entry + "=" * (-len(entry) % 4))
    if base64.urlsafe_b64encode(raw).decode().rstrip("=") != entry:
        return None
    entry_id = raw.decode()
    if not hmac.compare_digest(seal.encode(), _seal(key, entry_id, revision, micros)):
        return None
    return KnowledgeRevisionRef(
        entry_id=entry_id, revision=revision
    ), _EPOCH + micros * _MICROSECOND


async def reviews_answered(checks: Any, notices: NoticeStore | None, reviews: object) -> bool:
    """Whether no question ``reviews`` name is still open: each was acknowledged (a
    person answered it or confirmed the entry) or resolved, or replaced by a question
    asked after the review's window ended. A review's end is its question's raise plus
    the ``ask_wait`` it was sealed under, so an open flag raised before that end is the
    question it named, whatever ``ask_wait`` is now. One read for all of them; false
    if a review can't be verified, as for the wait tool, or there is no notice store."""

    if notices is None or type(reviews) is not list or not reviews:
        return False
    asked: set[tuple[KnowledgeRevisionRef, datetime]] = set()
    for review in reviews:
        read = read_review_token(checks._review_key, review)
        if read is None:
            return False
        asked.add(read)
    # The question in any store, in one read: a review names an entry and revision.
    standing = await current_knowledge_flags(notices, [ref for ref, _ in asked])
    return not any(
        flag.reason == RECHECK_CANNOT_TELL_REASON and flag.notice.raised_at < end
        for ref, end in asked
        for flag in standing.get(ref, ())
    )


def asks_for_review(notice_key: str) -> bool:
    """Whether a notice is the flag of a question a review names."""

    parsed = parse_knowledge_flag_key(notice_key)
    return parsed is not None and parsed[1] == RECHECK_CANNOT_TELL_REASON


def awaiting_review(
    checks: Any, flags: Iterable[Mapping[KnowledgeRevisionRef, Iterable[KnowledgeFlag]]]
) -> dict[KnowledgeRevisionRef, str]:
    """The revisions withheld while a person is asked about them, each with its review:
    an open ``recheck_cannot_tell`` flag among ``flags`` whose window hasn't ended by the
    registry's clock. ``checks.ask_wait`` is set."""

    now = checks.now()
    ends: dict[KnowledgeRevisionRef, datetime] = {}
    for source in flags:
        for ref, listed in source.items():
            for flag in listed:
                if flag.reason == RECHECK_CANNOT_TELL_REASON and flag.status == "open":
                    # Several questions can stand on one revision (one per store): the
                    # latest window holds it.
                    end = later(flag.notice.raised_at, checks.ask_wait)
                    ends[ref] = end if ref not in ends else max(ends[ref], end)
    return {
        ref: review_token(checks._review_key, ref, end) for ref, end in ends.items() if end > now
    }

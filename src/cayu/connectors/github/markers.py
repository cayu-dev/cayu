"""Writes that happen once however often a task restarts: a comment, a pull request review, a
reply in a review thread or an issue ending with a hidden marker, looked up first among what
the caller's own login wrote, and a pull request looked up by its head branch."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from itertools import accumulate
from typing import Any, Literal, TypedDict

from cayu.connectors.github._errors import (
    GitHubConflict,
    GitHubError,
    GitHubLookupIncomplete,
    GitHubNotFound,
    GitHubPermissionDenied,
    GitHubRateLimited,
    GitHubUnavailable,
    GitHubWriteRefused,
)
from cayu.connectors.github.client import DEFAULT_MAX_PAGES, GitHubClient
from cayu.connectors.github.pulls import PullComment, PullState, _rest_comment

#: The longest body a marked write sends, in UTF-8 bytes: a little under the 262,144 GitHub
#: takes (its refusal speaks of 65,536 characters, but it counts bytes).
MAX_BODY_BYTES = 262_000
#: The waits before each look for a write whose answer was lost: about 20 seconds in all, past
#: the 15 seconds GitHub's issues listing has been seen to lag a just-filed issue.
_RELOOKUP_WAITS_SECONDS = (1.0, 2.0, 4.0, 8.0, 5.0)
#: How long, in all, they look.
_RELOOKUP_SECONDS = sum(_RELOOKUP_WAITS_SECONDS)
#: The writes one client remembers, newest kept, so it finds them again before its listings do.
_REMEMBERED_WRITES = 1_024
#: What a direct read of a write answers once it was deleted (410) or moved (a redirect).
_GONE = frozenset({301, 302, 307, 308, 410})
#: What ends a GitHub App's login, and no user's: an App connection's markers are trusted only
#: under such a login.
_BOT_SUFFIX = "[bot]"
#: The format's name and version, as each marker starts.
_FORMAT = "cayu-marker"
_VERSION = "v1"
_KEY = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:/=+-]{0,199}")
#: The most characters a marker's encoded data may take.
_MAX_DATA_CHARACTERS = 4_000
#: The trailing marker of a body; a reader skips any version but its own.
_TRAILING = re.compile(r"<!-- cayu-marker (v[0-9]+) (\S+)(?: (\{[^\n]*\}))? -->\Z")
#: Any marker in a body: its data never holds ``-->`` (``-`` and ``>`` are escaped in it), so
#: the first ``} -->`` ends it.
_ANY = re.compile(r"<!-- cayu-marker (v[0-9]+) (\S+?)(?: (\{[^\n]*?\}))? -->")
#: A JSON string as ``json.dumps`` writes it.
_JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
#: What a string in a marker's data never holds as itself: with these escaped, nothing in the
#: data can end the HTML comment (``-->``, ``--!>``) or put ``--`` in it.
_ESCAPED = str.maketrans({character: f"\\u{ord(character):04x}" for character in "-<>!&"})
_CUT_NOTE = "\n\n(cut short: too long for one comment)"
_ELLIPSIS = "…"
#: Follows each ``@`` of model text: GitHub links no mention through it, and it shows nothing.
_ZERO_WIDTH_SPACE = "\u200b"
#: An ``@``, or a character reference GitHub renders as one: decimal, hexadecimal or named. In
#: an HTML block a numeric one needs no semicolon and may have any number of leading zeros.
_AT_SIGN = re.compile(r"@|&#0*64(?![0-9]);?|&#[xX]0*40(?![0-9A-Fa-f]);?|&commat;")
#: What ``open_pull_request_once``'s writes ask their token for: the branch's commit, and the
#: pull request.
_PULL_PERMISSIONS = {"contents": "write", "pull_requests": "write"}
_FILE_MODE = "100644"
#: The modes a file's tree entry may have: a file, an executable and a symlink.
_BLOB_MODES = frozenset({_FILE_MODE, "100755", "120000"})
#: What ``open_pull_request_once`` may do with a branch an earlier run left.
_LEFTOVER = frozenset({"refuse", "continue", "reset"})
#: What ``keep_issue_current`` may do when the issue is closed.
_CLOSED = frozenset({"leave", "reopen", "new"})
#: The name in the marker's data of how many edits ``keep_issue_current`` counted, and, with
#: that count, the key of the comment telling of the next.
_UPDATE = "cayu.update"
#: GitHub's account for the commits it makes for a person, such as a merge from the web.
_WEB_FLOW = "web-flow"
#: The events ``review_once`` submits a review with; a pending review is never posted.
_REVIEW_EVENTS = frozenset({"COMMENT", "APPROVE", "REQUEST_CHANGES"})
#: A review its author hasn't submitted yet: no one else sees it, so it is never the posted one.
_PENDING = "PENDING"
_sleep = asyncio.sleep


class WriteOutcome(StrEnum):
    CREATED = "created"
    FOUND = "found"
    UPDATED = "updated"
    #: A read-only client refused the write; it is in the client's ``refused``.
    REFUSED = "refused"
    #: The change is in its parent already: nothing was written.
    #: Or an issue is as it should be, or was left as it is.
    UNCHANGED = "unchanged"
    #: A closed issue was opened again (``keep_issue_current``).
    REOPENED = "reopened"


@dataclass(frozen=True)
class Marker:
    """What must happen once (``key``), and data the writer keeps with it.

    ``key`` is letters, digits and ``. _ : / = + -``, at most 200 characters, with no ``--``
    and not ending in ``-``; prefix it with the application's name by convention. ``data`` is
    a JSON object, at most 4,000 characters encoded.
    """

    key: str
    data: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not _KEY.fullmatch(self.key) or "--" in self.key or self.key.endswith("-"):
            raise ValueError(f"Not a marker key: {self.key!r}.")
        if len(self._encoded_data()) > _MAX_DATA_CHARACTERS:
            raise ValueError(f"The data of marker {self.key} is over 4,000 characters.")

    @property
    def text(self) -> str:
        """The hidden HTML comment: ``<!-- cayu-marker v1 KEY {data} -->``."""

        data = self._encoded_data()
        return f"<!-- {_FORMAT} {_VERSION} {self.key}{f' {data}' if data else ''} -->"

    def _encoded_data(self) -> str:
        if not self.data:
            return ""
        try:
            encoded = json.dumps(
                dict(self.data), sort_keys=True, separators=(",", ":"), allow_nan=False
            )
        except (TypeError, ValueError) as error:
            raise ValueError(f"The data of marker {self.key} isn't JSON: {error}") from None
        return _JSON_STRING.sub(lambda found: found.group(0).translate(_ESCAPED), encoded)


@dataclass(frozen=True)
class MarkedComment:
    """A comment the trusted login wrote, and its marker."""

    marker: Marker
    comment: PullComment


@dataclass(frozen=True)
class WrittenOnce:
    """What a write-once call did. ``id`` and ``url`` are the comment's, review's or issue's
    (None when ``REFUSED``, or when GitHub's answer carried none); ``number`` is the issue's. An
    issue's ``id``, not its number, links it as a sub-issue. ``duplicates`` are later writes with
    the same marker by the same login, from writers that raced: comments' and reviews' ids,
    issues' numbers. They are reported, never deleted: that would be a second write, which a
    read-only or narrowly bound caller can't make. ``labelled`` is false when the issue lacks
    one of the ``labels`` asked for, and ``assigned`` when it lacks one of the ``assignees``:
    GitHub drops labels the writer can't set and people who can't be assigned, and people
    remove them.
    ``assignment_error`` is the error that stopped a new issue's assignment, which leaves it
    filed but not ``assigned``: the issue and its ``number`` stand, to be kept for ``known=``,
    and assigning it is left to the caller to retry. ``state`` is a pull request's: open, closed
    or merged, and ``draft`` whether it is a draft.

    ``keep_issue_current`` alone sets the rest: ``state`` is then the issue's (open or closed),
    ``duplicates`` are the other open issues, a ``REFUSED`` edit names its issue, ``would`` is
    what a read-only client refused to do, and ``comment_id`` the comment that told of the
    edit. ``commit_to_pull_request_once`` sets ``would`` too, and ``commit``: the sha of the
    commit it added or found, or of the head that needed none."""

    outcome: WriteOutcome
    id: int | None
    url: str | None
    number: int | None = None
    duplicates: tuple[int, ...] = ()
    labelled: bool = True
    assigned: bool = True
    assignment_error: GitHubError | None = None
    state: PullState | None = None
    draft: bool | None = None
    would: WriteOutcome | None = None
    comment_id: int | None = None
    commit: str | None = None


#: Reads an application's earlier marker format from a body, while it moves to this one.
LegacyReader = Callable[[str], Marker | None]
#: A write-once lookup: the matching items, earliest first, and whether the listing was whole.
_Lookup = Callable[[], Awaitable[tuple[list[Mapping[str, Any]], bool]]]
#: What a write-once call writes: the repository, the issue's number (None for a new issue),
#: and the marker's key.
_Target = tuple[str, int | None, str]


def with_marker(body: str, marker: Marker) -> str:
    """``body`` ending with ``marker`` on its own line, within ``MAX_BODY_BYTES`` of UTF-8: an
    over-long body is cut with a note, never inside a character, and the marker still ends
    it."""

    suffix = f"\n\n{marker.text}"
    body = body.rstrip()
    room = MAX_BODY_BYTES - len(suffix.encode())
    encoded = body.encode()
    if len(encoded) > room:
        cut = encoded[: room - len(_CUT_NOTE.encode())].decode("utf-8", "ignore")
        body = cut.rstrip() + _CUT_NOTE
    return body + suffix


def marker_of(body: str) -> Marker | None:
    """The marker a body ends with; None when it ends with none, or with another version's.
    Marker text earlier in the body is never read: a writer's marker is always last. Trailing
    whitespace, such as the ``\\r\\n`` of a body edited on GitHub, is ignored."""

    found = _TRAILING.search(body.rstrip())
    return None if found is None else _marker(found)


def markers_of(body: str) -> tuple[Marker, ...]:
    """Every marker of this format in a body, in order, the trailing one included: for a body
    that marks many things, such as one section per commit, each with its own ``Marker.text``.
    A marker of another version, or one whose data isn't a JSON object, is skipped.

    An earlier marker is as trustworthy as the text around it: read only a trusted author's
    bodies (``trusted_markers`` tells which), and pass anything quoted into one through
    ``plain_text``, which removes comment delimiters, so no one else's marker gets in."""

    found = []
    for matched in _ANY.finditer(body):
        marker = _marker(matched)
        if marker is not None:
            found.append(marker)
    return tuple(found)


def _marker(matched: re.Match[str]) -> Marker | None:
    if matched.group(1) != _VERSION:
        return None
    try:
        data = json.loads(matched.group(3)) if matched.group(3) else {}
        return Marker(matched.group(2), data) if isinstance(data, dict) else None
    except ValueError:
        return None


def trusted_markers(
    comments: Iterable[PullComment], *, login: str, legacy: LegacyReader | None = None
) -> tuple[MarkedComment, ...]:
    """The markers of the comments ``login`` wrote, in the comments' order; any other author's
    are never read. ``legacy`` reads a body that ends with no marker of this format.

    Trust is the comment's author: someone who can edit others' comments on the repository (a
    maintainer) can change or remove a marker in one, and what they leave is read as written.
    Take ``login`` from ``await gh.login()``, never by hand: an App's is ``<slug>[bot]``, which
    no user can be named, while a user may be named the slug alone.
    """

    trusted = _login(login)
    found = []
    for comment in comments:
        if comment.author.casefold() != trusted:
            continue
        marker = _read(comment.body, legacy)
        if marker is not None:
            found.append(MarkedComment(marker, comment))
    return tuple(found)


def plain_text(text: str, *, limit: int | None = None) -> str:
    """Text a model wrote, safer to post: every ``@`` is followed by a zero-width space, so it
    mentions no one (a mention can start a bot's command) while an address or ``@dataclass``
    still reads as written; the HTML comment delimiters ``<!--`` and ``-->`` are removed, so
    nothing is hidden and what a comment held shows as text; it is cut to ``limit`` characters
    with ``…``. Other HTML, such as ``<details>``, is left as it is.

    A character reference to ``@``, such as ``&#64;``, is followed by the same space, as GitHub
    links a mention written with one. References to the characters of a comment delimiter are
    left: they show as text and never open a comment."""

    if limit is not None and limit < 1:
        raise ValueError("limit is at least 1.")
    cleaned = text
    while "<!--" in cleaned or "-->" in cleaned:
        cleaned = cleaned.replace("<!--", "").replace("-->", "")
    # After the delimiters are gone: removing one can join the two halves of a reference.
    cleaned = _AT_SIGN.sub(lambda found: found.group(0) + _ZERO_WIDTH_SPACE, cleaned.strip())
    if limit is None or len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 1].rstrip() + _ELLIPSIS


async def comment_once(
    gh: GitHubClient,
    repository: str,
    number: int,
    body: str,
    marker: Marker,
    *,
    login: str,
    known: int | None = None,
    update: bool = False,
    since: datetime | None = None,
    max_pages: int = DEFAULT_MAX_PAGES,
    legacy: LegacyReader | None = None,
) -> WrittenOnce:
    """Comment on issue or pull request ``number`` once: ``body`` ending with ``marker``.

    The comment is looked for first: ``login``'s comments in the thread's listing, with
    ``known`` (the id an earlier call answered, which the caller kept) and the one this client
    last wrote read directly, as the listing may not show them yet. Of all those with
    ``marker.key``, the earliest is the one. Found, it is left (``FOUND``), or with
    ``update`` edited in place when its body differs (``UPDATED``); else the comment is posted
    (``CREATED``). The others, from writers that raced, are reported in ``duplicates`` and
    left. A listing that
    stopped at ``max_pages`` without finding it raises ``GitHubLookupIncomplete``. A post
    whose answer was lost is looked for again for about 20 seconds, never resent.

    A listing only says where to look. Before posting, the comments listed are counted against
    the ``comments`` the thread itself counts: while the listing shows fewer, one just posted
    may be missing from it, so it is read again for about 20 seconds, and
    ``GitHubLookupIncomplete`` raised if it still does. With ``update``, the comment is read
    directly before its body is compared.

    ``since`` saves reading a long thread: only comments updated since then are looked at
    first, and the whole thread is read before posting. So an older one is found too, whatever
    ``since`` says, and no difference between this clock and GitHub's posts a second one. But
    when a later duplicate is recent enough to be found first, it is taken as the match, and the
    earlier one isn't named.

    One case is not caught: a comment deleted while the thread's pages are being read can keep
    the marked one off them and the count equal, and a second one is posted.
    """

    trusted = await _trusted_login(gh, login)
    path = f"/repos/{repository}/issues/{number}/comments"
    text = with_marker(body, marker)
    # GitHub dates a comment in whole seconds and filters by that: against a fraction, one made
    # later in the same second is left out.
    query = {} if since is None else {"since": _iso(since.replace(microsecond=0))}
    target: _Target = (repository.lower(), number, marker.key)

    def path_of(comment_id: int) -> str:
        return f"/repos/{repository}/issues/comments/{comment_id}"

    def on_thread(item: Mapping[str, Any]) -> bool:
        return str(item.get("issue_url") or "").endswith(f"/issues/{number}")

    def matching(items: Iterable[Any]) -> list[Mapping[str, Any]]:
        return _matching(items, marker, trusted, legacy)

    async def lookup() -> tuple[list[Mapping[str, Any]], bool]:
        page = await gh.list(path, max_pages=max_pages)
        return matching(page.items), page.complete

    async with _one_writer(gh, target):
        page = await gh.list(path, query=query, max_pages=max_pages)
        recalled = await _recalled(gh, target, known, path_of, on_thread, marker, trusted, legacy)
        #: What each comment's own read showed; None for one that is gone.
        direct: dict[int, Mapping[str, Any] | None] = {item["id"]: item for item in recalled}

        async def matches(items: Iterable[Any]) -> list[Mapping[str, Any]]:
            found = _merged(recalled, matching(items))
            while update and found and (first := found[0]["id"]) not in direct:
                # Its text is compared, and the listing's can be old.
                now = await _read_directly(gh, path_of(first))
                ours = now is not None and _matching([now], marker, trusted, legacy)
                direct[first] = now if ours else None
                found = _known_now(found, direct)
            return _known_now(found, direct)

        found = await matches(page.items)
        if not found and since is not None:
            page = await gh.list(path, max_pages=max_pages)
            found = await matches(page.items)
        waits = iter(_RELOOKUP_WAITS_SECONDS)
        while not found:
            _check_complete(page.complete, path, marker)
            # Counted after the listing: a comment made between the two only makes it look again.
            counted = await _comments_on(gh, repository, number)
            if len(page.items) >= counted:
                break
            wait = next(waits, None)
            if wait is None:
                raise GitHubLookupIncomplete(
                    f"The lookup for marker {marker.key} read {len(page.items)} comments from "
                    f"{path}, and the thread counts {counted}; nothing was posted, as the "
                    "comment may be one not listed yet. Call again later.",
                    method="GET",
                    path=path,
                )
            await _sleep(wait)
            page = await gh.list(path, max_pages=max_pages)
            found = await matches(page.items)
        if found:
            first, duplicates = found[0], _ids(found[1:], "id")
            _remember(gh, target, first["id"])
            if not update or _same(first, text):
                return _written(WriteOutcome.FOUND, first, duplicates)
            edited = await _write(gh.patch(path_of(first["id"]), json={"body": text}), lookup=None)
            if edited is None:
                return WrittenOnce(WriteOutcome.REFUSED, None, None, duplicates=duplicates)
            return _written(WriteOutcome.UPDATED, edited, duplicates)
        written = await _write(gh.post(path, json={"body": text}), lookup=lookup)
        if written is None:
            return WrittenOnce(WriteOutcome.REFUSED, None, None)
        _remember(gh, target, written["id"])
    return _written(WriteOutcome.CREATED, written, ())


async def review_once(
    gh: GitHubClient,
    repository: str,
    number: int,
    *,
    marker: Marker,
    login: str,
    commit_id: str,
    event: Literal["COMMENT", "APPROVE", "REQUEST_CHANGES"],
    body: str = "",
    comments: Sequence[Mapping[str, Any]] = (),
    known: int | None = None,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> WrittenOnce:
    """Review pull request ``number`` once: submit a review of ``commit_id`` with ``event``,
    its ``body`` ending with ``marker``, and ``comments`` on lines of the diff, each a mapping
    as GitHub takes it (``path``, ``body``, ``line``, and ``side``, ``start_line``,
    ``start_side`` for a range).

    The review is looked for first, as ``comment_once`` looks for a comment: ``login``'s
    submitted reviews in the pull's listing, with ``known`` (the id an earlier call answered)
    and the one this client last submitted read directly. A review not submitted yet
    (``PENDING``), such as a person's draft on a personal token's slot, never counts. Of those
    with ``marker.key`` the earliest is the one (``FOUND``), the others ``duplicates``;
    else the review is submitted (``CREATED``). A found review is never changed: the key says
    which review it is, whatever this call's event, body or comments. A listing that stopped
    at ``max_pages`` without finding it raises ``GitHubLookupIncomplete``. A review whose
    answer was lost is looked for again for about 20 seconds, never resent: its error is raised
    when it isn't found, and a retry right then can submit a second one, so retry such a
    failure after about a minute. A read-only client looks up and answers ``REFUSED``.

    GitHub refuses a comment on a line outside the diff, a range across hunks, a path the
    pull doesn't change, an approval of one's own pull request or an unknown commit with
    ``GitHubConflict``, and creates nothing: the same key may then submit a review without the
    comments. A pending review of ``login``'s on the pull may make GitHub refuse the review
    too, until it is submitted or discarded.

    A ``position`` (GitHub's older way to place a comment), an event outside the three, an
    empty ``commit_id``, and a ``COMMENT`` or ``REQUEST_CHANGES`` with no body and no comments
    (GitHub refuses that review, which the marker would make look written) raise ``ValueError``
    before any call.

    Not caught: a review submitted by another process, or by one that stopped before keeping
    its id, that the listing doesn't show yet, is submitted again (GitHub has no count of a
    pull's reviews to wait on), and so is one made while the slot wrote as another login. Every
    later call reports the second in ``duplicates``.
    """

    if event not in _REVIEW_EVENTS:
        raise ValueError(f"event is one of {sorted(_REVIEW_EVENTS)}, not {event!r}.")
    if not commit_id.strip():
        raise ValueError("commit_id is the sha of the commit the review is of.")
    if any("position" in comment for comment in comments):
        raise ValueError("A review comment takes line (and side), not position.")
    if event != "APPROVE" and not body.strip() and not comments:
        raise ValueError(f"A {event} review has a body or comments.")
    trusted = await _trusted_login(gh, login)
    path = f"/repos/{repository}/pulls/{number}/reviews"
    target: _Target = (repository.lower(), number, f"review {marker.key}")
    review = {
        "commit_id": commit_id,
        "event": event,
        "body": with_marker(body, marker),
        "comments": [dict(comment) for comment in comments],
    }

    def submitted(items: Iterable[Any]) -> list[Mapping[str, Any]]:
        return [item for item in _matching(items, marker, trusted, None) if _submitted(item)]

    def on_pull(item: Mapping[str, Any]) -> bool:
        return _submitted(item) and _on_pull(item, number)

    async def listed() -> tuple[list[Mapping[str, Any]], bool]:
        page = await gh.list(path, max_pages=max_pages)
        return submitted(page.items), page.complete

    async def found() -> tuple[list[Mapping[str, Any]], bool]:
        matches, complete = await listed()
        recalled = await _recalled(
            gh, target, known, lambda review: f"{path}/{review}", on_pull, marker, trusted, None
        )
        return _merged(recalled, matches), complete

    return await _post_once(
        gh,
        target,
        marker,
        path,
        find=found,
        post=lambda: gh.post(path, json=review),
        relook=listed,
    )


async def reply_once(
    gh: GitHubClient,
    repository: str,
    number: int,
    comment_id: int,
    body: str,
    marker: Marker,
    *,
    login: str,
    known: int | None = None,
    max_pages: int = DEFAULT_MAX_PAGES,
) -> WrittenOnce:
    """Reply once in the review thread of pull request ``number`` that review comment
    ``comment_id`` is in: ``body`` ending with ``marker``.

    The thread's first comment is read, and the reply posted to it: GitHub replies to a
    thread's first comment only. The reply is looked for first, as ``comment_once`` looks for a
    comment: ``login``'s replies in that thread among the pull's review comments, with
    ``known`` (the id an earlier call answered), the one this client last posted there and
    ``comment_id`` itself read directly; so one key may reply once in each of several
    threads. Of those with ``marker.key`` the earliest is the one (``FOUND``), the others
    ``duplicates``; else the reply is posted (``CREATED``). A listing that stopped at
    ``max_pages`` without finding it raises ``GitHubLookupIncomplete``. A reply whose answer
    was lost is looked for again for about 20 seconds, never resent; retry its error after
    about a minute. A read-only client looks up and answers ``REFUSED``.

    Before posting, the review comments listed are counted against the ``review_comments``
    the pull counts: while the listing shows fewer, one just posted may be missing from it, so
    it is read again for about 20 seconds, and the reply then posted. A ``comment_id`` on
    another pull request raises ``GitHubNotFound``. So does a deleted one, unless a reply of
    ``login``'s with the key answers it directly: the thread of a deleted reply can't be told,
    so naming one raises; a listing cut short by ``max_pages`` raises
    ``GitHubLookupIncomplete`` instead. A blank ``body`` raises ``ValueError`` before any
    call. A thread's whole conversation locked, or a body too long, is GitHub's refusal,
    raised. Reply from a
    GitHub App's slot, or from a personal token's with no review of its own pending on the
    pull: GitHub may refuse the reply, or keep it in that draft, unseen.

    Not caught: a reply another process posted that the listing doesn't show after those 20
    seconds, a review comment deleted while the pull's pages of them are read, or a reply made
    while the slot wrote as another login, gets a second reply. Every later call reports it in
    ``duplicates``.
    """

    if not body.strip():
        raise ValueError("A reply has a body.")
    trusted = await _trusted_login(gh, login)
    listing = f"/repos/{repository}/pulls/{number}/comments"

    def path_of(comment: int) -> str:
        return f"/repos/{repository}/pulls/comments/{comment}"

    named = await _read_directly(gh, path_of(comment_id))
    if named is not None and not _on_pull(named, number):
        raise GitHubNotFound(
            f"Review comment {comment_id} isn't on pull request {number} of {repository}; "
            "nothing was posted.",
            method="GET",
            path=path_of(comment_id),
        )
    root = comment_id if named is None else named.get("in_reply_to_id") or comment_id
    thread = {root, comment_id}
    target: _Target = (repository.lower(), number, f"reply {root} {marker.key}")

    def in_thread(item: Mapping[str, Any]) -> bool:
        return _on_pull(item, number) and item.get("in_reply_to_id") in thread

    def replies(items: Iterable[Any]) -> list[Mapping[str, Any]]:
        return [item for item in _matching(items, marker, trusted, None) if in_thread(item)]

    async def listed() -> tuple[list[Mapping[str, Any]], bool]:
        page = await gh.list(listing, max_pages=max_pages)
        return replies(page.items), page.complete

    async def found() -> tuple[list[Mapping[str, Any]], bool]:
        page = await gh.list(listing, max_pages=max_pages)
        recalled = await _recalled(gh, target, known, path_of, in_thread, marker, trusted, None)
        # The comment named may be the marked reply itself: its own read shows it at once.
        recalled = _merged(recalled, replies([] if named is None else [named]))
        matches = _merged(recalled, replies(page.items))
        for wait in _RELOOKUP_WAITS_SECONDS:
            if matches or not page.complete or named is None:
                break
            # Counted after the listing: a comment made between the two only makes it look again.
            if len(page.items) >= await _review_comments_on(gh, repository, number):
                break
            await _sleep(wait)
            page = await gh.list(listing, max_pages=max_pages)
            matches = _merged(recalled, replies(page.items))
        if not matches and named is None:
            # Only a whole listing says no reply is under it.
            _check_complete(page.complete, listing, marker)
            raise GitHubNotFound(
                f"Review comment {comment_id} of {repository} is gone, with no reply marked "
                f"{marker.key} under it; nothing was posted.",
                method="GET",
                path=path_of(comment_id),
            )
        return matches, page.complete

    return await _post_once(
        gh,
        target,
        marker,
        listing,
        find=found,
        post=lambda: gh.post(f"{listing}/{root}/replies", json={"body": with_marker(body, marker)}),
        relook=listed,
    )


async def _post_once(
    gh: GitHubClient,
    target: _Target,
    marker: Marker,
    path: str,
    *,
    find: _Lookup,
    post: Callable[[], Awaitable[Any]],
    relook: _Lookup,
) -> WrittenOnce:
    """``review_once``'s and ``reply_once``'s turn on ``target``: what ``find`` finds, earliest
    first, else what ``post`` writes, a lost answer looked for with ``relook``."""

    async with _one_writer(gh, target):
        found, complete = await find()
        if found:
            _remember(gh, target, found[0]["id"])
            return _written(WriteOutcome.FOUND, found[0], _ids(found[1:], "id"))
        _check_complete(complete, path, marker)
        written = await _write(post(), lookup=relook)
        if written is None:
            return WrittenOnce(WriteOutcome.REFUSED, None, None)
        _remember(gh, target, written["id"])
    return _written(WriteOutcome.CREATED, written, ())


def _submitted(review: Mapping[str, Any]) -> bool:
    return review.get("state") != _PENDING


def _on_pull(item: Mapping[str, Any], number: int) -> bool:
    """Whether a review or review comment is on pull request ``number``."""

    return str(item.get("pull_request_url") or "").endswith(f"/pulls/{number}")


async def _review_comments_on(gh: GitHubClient, repository: str, number: int) -> int:
    """How many review comments pull request ``number`` counts itself."""

    return (await gh.get(f"/repos/{repository}/pulls/{number}"))["review_comments"]


async def file_issue_once(
    gh: GitHubClient,
    repository: str,
    title: str,
    body: str,
    marker: Marker,
    *,
    login: str,
    labels: Iterable[str] = (),
    assignees: Iterable[str] = (),
    known: int | None = None,
    max_pages: int = DEFAULT_MAX_PAGES,
    legacy: LegacyReader | None = None,
) -> WrittenOnce:
    """File an issue once: ``body`` ending with ``marker``, labelled ``labels`` and assigned to
    ``assignees``.

    The issue is looked for first: the issues ``login`` opened, open or closed, through the
    issues listing filtered by creator (not the search API), with ``known`` (the number an
    earlier call answered, which the caller kept) and the one this client last filed read
    directly, as the listing may not show them yet; one deleted or moved is skipped. Of all
    those with ``marker.key``, the earliest is the one (``FOUND``), the others reported in
    ``duplicates``; else the issue is filed (``CREATED``). Labels and assignees only go on a
    new issue: the lookup doesn't depend on them, and ``labelled`` and ``assigned`` say whether
    the issue has them all. Assignees are added once it is filed, as GitHub fails a filing
    naming one who can't be assigned (422) but leaves such a one out of an addition. An
    assignment that fails never loses the filed issue: the issue is read again when the
    assignment may have landed, and the answer is ``CREATED`` with its ``number``, ``assigned``
    as read, and the failure in ``assignment_error`` when it isn't. A listing that stopped at
    ``max_pages`` without finding it raises ``GitHubLookupIncomplete``. A filing whose answer
    was lost is looked for again for about 20 seconds, never resent.

    GitHub's listing shows a just-filed issue only seconds later (3 to 15 have been seen): a
    process that may file the same issue again that soon after another process filed it
    keeps the ``number`` it was answered and passes it as ``known``.
    """

    issues = _MarkedIssues(
        gh,
        repository,
        marker,
        await _trusted_login(gh, login),
        login=login,
        labels=tuple(labels),
        assignees=tuple(assignees),
        max_pages=max_pages,
        legacy=legacy,
    )
    async with _one_writer(gh, issues.target):
        found, complete, _ = await issues.found(known)
        if found:
            first, duplicates = found[0], _ids(found[1:], "number")
            _remember(gh, issues.target, first["number"])
            return _written(WriteOutcome.FOUND, first, duplicates, **issues.kept_all(first))
        _check_complete(complete, issues.path, marker)
        return await issues.file(title, with_marker(body, marker), lookup=issues.listed)


async def keep_issue_current(
    gh: GitHubClient,
    repository: str,
    title: str,
    body: str,
    marker: Marker,
    *,
    login: str,
    closed: Literal["leave", "reopen", "new"],
    comment: str | None = None,
    replaces: Callable[[Marker], bool] | None = None,
    labels: Iterable[str] = (),
    assignees: Iterable[str] = (),
    known: int | None = None,
    max_pages: int = DEFAULT_MAX_PAGES,
    legacy: LegacyReader | None = None,
) -> WrittenOnce:
    """Keep one issue's body ``body``, ending with ``marker``: file the issue (``CREATED``),
    edit its body when the text differs (``UPDATED``), or write nothing (``UNCHANGED``).

    The issue is looked for as ``file_issue_once`` does, so only one ``login`` opened, whose
    body ends with ``marker.key``, is ever edited. Of several, the earliest open one is kept
    and the other open ones are ``duplicates``. ``closed`` says what to do when all are closed:
    ``leave`` writes nothing; ``reopen`` opens the earliest again (``REOPENED``), with the body
    when it differs, even one a person closed; ``new`` files another issue. The answer's
    ``state`` says whether the issue is open.

    The whole body is the caller's: text a person added above the marker is replaced by the
    next call, and one who adds text below the marker hides it, so a new issue is filed. The
    title, ``labels`` and ``assignees`` only go on a new issue. Bodies are compared whole,
    with line endings and trailing whitespace ignored.

    ``replaces`` is asked before a differing body is written, given the marker the issue has
    now, its data as JSON gives it back; answering false writes nothing (``UNCHANGED``). With a
    run's number in the marker's data, an older run says no to a newer one's text.

    ``comment`` is posted on the issue before its body is edited, and only then: not when the
    issue is filed, reopened as it was or unchanged. While the body isn't edited, a later call
    finds that comment, and edits it when its text differs, instead of posting another. For
    that the marker's data also counts the body's edits, under ``cayu.update``, which
    ``replaces`` isn't shown. A comment that fails is raised, and the body isn't edited.

    The listing only says where to look: the issue is read directly before the call answers
    anything about it or writes to it, ``UNCHANGED`` included. Whether another match is open is
    the listing's word, seconds old at times. GitHub takes no condition on an edit, so one made
    between that read and the write is overwritten, and callers in two processes can each file
    an issue or each comment. A write whose answer was lost is looked for for about 20 seconds, never resent, and its error raised when it isn't
    found. A read-only client answers ``REFUSED`` with what it ``would`` do. A listing that
    stopped at ``max_pages`` before an open issue was found raises ``GitHubLookupIncomplete``.
    """

    if closed not in _CLOSED:
        raise ValueError(f"closed is one of {sorted(_CLOSED)}, not {closed!r}.")
    if comment is not None and not comment.strip():
        raise ValueError("comment is the text to post, or None for no comment.")
    # Refused now, not at the edit that would add the count.
    _at_revision(marker, sys.maxsize)
    marker = _at_revision(marker, 0)
    issues = _MarkedIssues(
        gh,
        repository,
        marker,
        await _trusted_login(gh, login),
        login=login,
        labels=tuple(labels),
        assignees=tuple(assignees),
        max_pages=max_pages,
        legacy=legacy,
    )
    told: WrittenOnce | None = None

    async def file() -> WrittenOnce:
        text = with_marker(body, marker)
        before = {item["number"] for item in found}

        async def filed() -> tuple[list[Mapping[str, Any]], bool]:
            listed, complete = await issues.listed()
            # Not an issue there before, nor another writer's with another text.
            ours = [item for item in listed if item["number"] not in before and _same(item, text)]
            return ours, complete

        written = await issues.file(title, text, lookup=filed)
        if written.outcome is WriteOutcome.REFUSED:
            return replace(written, would=WriteOutcome.CREATED)
        return replace(written, state=PullState.OPEN)

    def answer(
        outcome: WriteOutcome, item: Mapping[str, Any], would: WriteOutcome | None = None
    ) -> WrittenOnce:
        others = [other for other in found if _is_open(other) and other["number"] != item["number"]]
        written = _written(
            outcome,
            item,
            _ids(others, "number"),
            **issues.kept_all(item),
            state=PullState.OPEN if _is_open(item) else PullState.CLOSED,
        )
        return replace(written, would=would, comment_id=None if told is None else told.id)

    async with _one_writer(gh, issues.target):
        #: ``read`` are the issues read directly since this call last wrote to them.
        found, complete, read = await issues.found(known)
        while True:
            issue = _kept(found, closed)
            if issue is None or not _is_open(issue):
                # An open one may be on a page not read.
                _check_complete(complete, issues.path, marker, "an open issue with it")
            if issue is None:
                return await file()
            number = issue["number"]
            _remember(gh, issues.target, number)
            if number not in read:
                # What the listing shows can be old: only the issue's own read is acted on.
                read.add(number)
                now = await issues.read(number)
                found = [item for item in found if item["number"] != number]
                found = _merged([] if now is None else [now], found)
                continue
            stored = _read(issue.get("body") or "", legacy) or marker
            revision = _revision(stored)
            same = _same(issue, with_marker(body, _at_revision(marker, revision)))
            opened = _is_open(issue)
            if (opened and same) or (not opened and closed == "leave"):
                return answer(WriteOutcome.UNCHANGED, issue)
            if not same and replaces is not None and not replaces(_at_revision(stored, 0)):
                return answer(WriteOutcome.UNCHANGED, issue)
            if not opened and closed == "new":
                return await file()
            if not same and comment is not None and told is None:
                # Before the edit: until that lands, the body still has the revision this
                # comment is marked with, so a call after a stop finds it.
                told = await comment_once(
                    gh,
                    repository,
                    number,
                    comment,
                    Marker(f"{_UPDATE}:{revision}"),
                    login=login,
                    update=True,
                    max_pages=max_pages,
                )
                read.discard(number)
                continue
            break
        text = with_marker(body, _at_revision(marker, revision if same else revision + 1))
        change = {} if same else {"body": text}
        if not opened:
            change["state"] = "open"
        outcome = WriteOutcome.UPDATED if opened else WriteOutcome.REOPENED

        async def landed() -> tuple[list[Mapping[str, Any]], bool]:
            now = await issues.read(number)
            return ([now] if now is not None and _is_open(now) and _same(now, text) else []), True

        written = await _write(gh.patch(f"{issues.path}/{number}", json=change), lookup=landed)
        if written is None:
            return answer(WriteOutcome.REFUSED, issue, outcome)
        return answer(outcome, written)


@dataclass(frozen=True)
class _MarkedIssues:
    """The issues of ``repository`` that ``marker`` names: how they are found, read and
    filed."""

    gh: GitHubClient
    repository: str
    marker: Marker
    trusted: str
    login: str
    labels: tuple[str, ...]
    assignees: tuple[str, ...]
    max_pages: int
    legacy: LegacyReader | None

    @property
    def path(self) -> str:
        return f"/repos/{self.repository}/issues"

    @property
    def target(self) -> _Target:
        return self.repository.lower(), None, self.marker.key

    async def found(self, known: int | None) -> tuple[list[Mapping[str, Any]], bool, set[int]]:
        """Those listed, with the ones ``known`` and this client's memory name as their own
        read shows them, earliest first; whether the listing was whole; and the numbers of
        those read directly."""

        listed, complete = await self.listed()
        recalled = await _recalled(
            self.gh,
            self.target,
            known,
            lambda number: f"{self.path}/{number}",
            self._here,
            self.marker,
            self.trusted,
            self.legacy,
        )
        return _merged(recalled, listed), complete, {item["number"] for item in recalled}

    async def listed(self) -> tuple[list[Mapping[str, Any]], bool]:
        # GitHub filters by creator, a bot's login included; the author is checked again here.
        creator = self.login.strip()
        query = {"state": "all", "creator": creator, "sort": "created", "direction": "asc"}
        page = await self.gh.list(self.path, query=query, max_pages=self.max_pages)
        issues = [item for item in page.items if _is_issue(item)]
        return _matching(issues, self.marker, self.trusted, self.legacy), page.complete

    async def read(self, number: int) -> Mapping[str, Any] | None:
        """Issue ``number`` read directly; None when it is gone or no longer the marker's."""

        item = await _read_directly(self.gh, f"{self.path}/{number}")
        if item is None or not self._here(item):
            return None
        return item if _matching([item], self.marker, self.trusted, self.legacy) else None

    def _here(self, issue: Mapping[str, Any]) -> bool:
        """An issue still here: not a pull request, nor one moved to another repository."""

        place = f"/{self.repository}/issues/{issue.get('number')}".lower()
        return _is_issue(issue) and str(issue.get("html_url") or "").lower().endswith(place)

    def kept_all(self, issue: Mapping[str, Any]) -> _Kept:
        return {
            "labelled": _named(issue.get("labels"), "name").issuperset(
                label.casefold() for label in self.labels
            ),
            "assigned": _named(issue.get("assignees"), "login").issuperset(
                login.casefold() for login in self.assignees
            ),
        }

    async def file(self, title: str, text: str, *, lookup: _Lookup) -> WrittenOnce:
        """File the issue with the body ``text`` and assign it; ``lookup`` finds one whose
        answer was lost."""

        issue: dict[str, object] = {"title": title, "body": text}
        if self.labels:
            issue["labels"] = list(self.labels)
        written = await _write(self.gh.post(self.path, json=issue), lookup=lookup)
        if written is None:
            return WrittenOnce(WriteOutcome.REFUSED, None, None)
        _remember(self.gh, self.target, written["number"])
        if not self.assignees:
            return _written(WriteOutcome.CREATED, written, (), **self.kept_all(written))
        filed = f"{self.path}/{written['number']}"
        try:
            written = await self.gh.post(
                f"{filed}/assignees", json={"assignees": list(self.assignees)}
            )
        except GitHubError as error:
            written = await _reread(self.gh, filed, error) or written
            kept = self.kept_all(written)
            failed = None if kept["assigned"] else error
            return _written(WriteOutcome.CREATED, written, (), **kept, assignment_error=failed)
        return _written(WriteOutcome.CREATED, written, (), **self.kept_all(written))


def _is_open(issue: Mapping[str, Any]) -> bool:
    return issue.get("state") == "open"


def _kept(found: list[Mapping[str, Any]], closed: str) -> Mapping[str, Any] | None:
    """The issue ``keep_issue_current`` keeps: the earliest open one, else the earliest, or the
    newest when a closed one is followed by a ``new`` one. None when there is none."""

    opened = next((issue for issue in found if _is_open(issue)), None)
    if opened is not None or not found:
        return opened
    return found[-1] if closed == "new" else found[0]


def _same(item: Mapping[str, Any], text: str) -> bool:
    """Whether an item's body is ``text``: one edited on GitHub's site can come back with CRLF
    line endings, and a body keeps the trailing whitespace it was sent with."""

    return _same_text(item.get("body") or "", text)


def _same_text(one: str, other: str) -> bool:
    return one.replace("\r\n", "\n").rstrip() == other.replace("\r\n", "\n").rstrip()


def _revision(marker: Marker) -> int:
    """How many edits ``keep_issue_current`` counted in a body's marker; 0 when it holds no
    count."""

    counted = marker.data.get(_UPDATE)
    return counted if type(counted) is int and counted > 0 else 0


def _at_revision(marker: Marker, revision: int) -> Marker:
    """``marker`` with ``revision`` in its data; 0 leaves it out."""

    data = {name: value for name, value in marker.data.items() if name != _UPDATE}
    return Marker(marker.key, {**data, _UPDATE: revision} if revision else data)


async def open_pull_request_once(
    gh: GitHubClient,
    repository: str,
    *,
    branch: str,
    base: str,
    title: str,
    body: str,
    files: Mapping[str, str | None],
    modes: Mapping[str, str] | None = None,
    keep_modes: bool = False,
    leftover: Literal["refuse", "continue", "reset"] = "refuse",
    draft: bool = False,
    message: str | None = None,
    parent: str | None = None,
) -> WrittenOnce:
    """Open a pull request from ``branch`` into ``base`` once: one commit on ``parent`` (the
    base's head when None) setting ``files``, each path's text, or None to delete it; its
    message is ``message``, else ``title``. ``draft`` opens it as a draft.

    A path's mode is the one ``modes`` gives it (``100644`` a file, ``100755`` an executable,
    ``120000`` a symlink whose text is its target); any other path is ``100644`` unless
    ``keep_modes`` keeps the mode it has in the tree the commit goes on, read one directory at
    a time along the paths. A new path, or one that was a directory, is ``100644``.

    The branch is the key. Its pull requests are looked for first, open, closed or merged: the
    open one, else the newest, is the answer (``FOUND``, with its ``state`` and ``draft``),
    never reopened, and the rest are ``duplicates``. Else the commit is made through the Git
    Data API, the branch created at it and the pull request opened (``CREATED``). A change
    already in the parent writes nothing (``UNCHANGED``). A branch an earlier run left with no
    pull request, whose newest commit puts ``files`` on its one parent, is opened as it is
    (what lies below that parent isn't checked). Any other is ``leftover``'s: ``refuse``
    raises ``GitHubConflict`` and opens nothing; ``continue`` puts ``files`` on the branch's
    head in a commit of its own, keeping what the branch holds (a path to delete that the head
    lacks is deleted already); ``reset`` gives the branch
    exactly the tree ``files`` make on the parent, in a commit whose parents are the branch's
    head and, when the branch doesn't hold it, the parent, and only when every commit the
    branch has beyond the parent is by this client's login (GitHub's ``web-flow`` may have
    committed it); else it raises ``GitHubConflict``. Either moves the branch by a fast-forward,
    never forced, so a push made meanwhile is never lost: GitHub refuses the move, and the
    branch is read again and opened only when it holds the tree that was to be written.
    Deleting a path the parent lacks raises ``GitHubConflict``, and a ``branch`` that is the
    ``base`` raises ``ValueError`` before any call.

    A pull request another writer opened first, into any base, is found again: the branch's
    pull requests are looked for again when its creation is refused or lost, before the branch
    is judged, and a refused pull request is looked for again for about 20 seconds before its
    error is raised. A listing that stopped at its page limit raises
    ``GitHubLookupIncomplete``. A write whose answer was lost is never resent: the branch is
    read back, the pull request looked for again for about 20 seconds; a lost tree or commit
    is raised, and a rerun makes it again, as nothing on GitHub names it yet.

    The writes ask for ``contents: write`` and ``pull_requests: write`` only; a client already
    narrowed (``with_permissions``), such as one adding ``workflows: write`` for files under
    ``.github/workflows/``, is used as it is. A read-only client looks up, and answers
    ``REFUSED`` at the first write.
    """

    if not branch.strip() or not base.strip():
        raise ValueError("branch and base name branches of the repository.")
    if branch == base:
        raise ValueError("A pull request's branch is another than its base.")
    if not title.strip():
        raise ValueError("A pull request has a title.")
    given = _checked_modes(files, modes)
    if leftover not in _LEFTOVER:
        raise ValueError(f"leftover is one of {sorted(_LEFTOVER)}, not {leftover!r}.")
    writer = gh if gh.permissions is not None else gh.with_permissions(_PULL_PERMISSIONS)
    path = f"/repos/{repository}/pulls"
    git = f"/repos/{repository}/git"
    owner = repository.partition("/")[0]
    query = {"head": f"{owner}:{branch}", "state": "all"}
    unnamed = [name for name, text in files.items() if text is not None and name not in given]

    def conflict(why: str) -> GitHubConflict:
        return GitHubConflict(
            f"Branch {branch} of {repository} {why} and no pull request; nothing was opened.",
            method="POST",
            path=f"{git}/refs",
        )

    async def lookup() -> tuple[list[Mapping[str, Any]], bool]:
        page = await gh.list(path, query=query)
        # The head filter is checked again here: GitHub ignores one it can't read.
        pulls = [item for item in page.items if _head(item) == (owner.casefold(), branch)]
        return sorted(pulls, key=_open_then_newest), page.complete

    async def tree_on(commit: str, *, gone_is_deleted: bool = False) -> tuple[str, str]:
        """``commit``'s tree, and the tree ``files`` make on it. With ``gone_is_deleted``, a
        deletion of a path the tree lacks is done already, and left out."""

        based = (await gh.get(f"{git}/commits/{commit}"))["tree"]["sha"]
        kept = await _modes_in(gh, git, based, unnamed) if keep_modes and unnamed else {}
        deleted = [name for name, text in files.items() if text is None]
        there = await _entries_in(gh, git, based, deleted) if gone_is_deleted else {}
        put = {
            name: text
            for name, text in files.items()
            if text is not None or not gone_is_deleted or name in there
        }
        entries = _tree_entries(put, {**kept, **given})
        if not entries:
            return based, based
        made = await writer.post(f"{git}/trees", json={"base_tree": based, "tree": entries})
        return based, made["sha"]

    async def ours(head: str, tree: str) -> bool:
        """Whether the branch's ``head`` is one commit putting ``files`` on its parent:
        ``tree`` on ours, or the tree they make on an older one."""

        commit = await gh.get(f"{git}/commits/{head}")
        parents = [item["sha"] for item in commit.get("parents") or []]
        expected: str | None = tree
        if len(parents) == 1 and parents[0] != parent:
            try:
                expected = (await tree_on(parents[0]))[1]
            except GitHubConflict:
                expected = None
        return len(parents) == 1 and commit["tree"]["sha"] == expected

    async def holds(head: str, on: str) -> bool:
        """Whether ``head`` holds the parent ``on``, after checking every commit it has beyond
        ``on`` is by this client's login: else ``GitHubConflict``."""

        commits, compared = await _commits_beyond(gh, repository, on, head)
        if others := await _other_logins(gh, commits):
            raise conflict(f"has commits by {', '.join(others)}")
        return not compared.get("behind_by")

    async def build_on(head: str, tree: str, on: str) -> None:
        """Put ``files`` on a branch an earlier run left, as ``leftover`` says: ``tree`` is
        what they make on the parent ``on``."""

        if leftover == "reset":
            parents = [head] if await holds(head, on) else [head, on]
            held, wanted = (await gh.get(f"{git}/commits/{head}"))["tree"]["sha"], tree
        else:
            parents = [head]
            held, wanted = await tree_on(head, gone_is_deleted=True)
        # A reset onto a parent the branch lacks writes its commit even when the tree is the
        # wanted one already: without the parent in its history, the pull request's diff
        # would not be the change alone.
        if held == wanted and len(parents) == 1:
            return
        moved = await writer.post(
            f"{git}/commits",
            json={"message": message or title, "tree": wanted, "parents": parents},
        )
        try:
            await writer.patch(f"{git}/refs/heads/{branch}", json={"sha": moved["sha"]})
        except GitHubError as error:
            # Refused, someone moved the branch first; lost, it may have moved.
            if not isinstance(error, GitHubConflict) and not error.ambiguous:
                raise
            now = (await gh.get(f"{git}/ref/heads/{branch}"))["object"]["sha"]
            if now != moved["sha"] and (
                (await gh.get(f"{git}/commits/{now}"))["tree"]["sha"] != wanted
            ):
                raise conflict("moved while it was being written") from None

    async def complete_lookup() -> list[Mapping[str, Any]]:
        found, complete = await lookup()
        if not complete:
            raise GitHubLookupIncomplete(
                f"The lookup for pull requests from {branch} read {path} up to its page "
                "limit; no pull request was opened.",
                method="GET",
                path=path,
            )
        return found

    async with _one_writer(gh, (repository.lower(), None, f"pull:{branch}")):
        found = await complete_lookup()
        if found:
            return _pull_written(WriteOutcome.FOUND, found[0], found[1:])
        if parent is None:
            parent = (await gh.get(f"{git}/ref/heads/{base}"))["object"]["sha"]
        try:
            based, tree = await tree_on(parent)
        except GitHubWriteRefused:
            return WrittenOnce(WriteOutcome.REFUSED, None, None)
        if tree == based:
            return WrittenOnce(WriteOutcome.UNCHANGED, None, None)
        commit = await writer.post(
            f"{git}/commits",
            json={"message": message or title, "tree": tree, "parents": [parent]},
        )
        ref = {"ref": f"refs/heads/{branch}", "sha": commit["sha"]}
        try:
            await writer.post(f"{git}/refs", json=ref)
        except GitHubError as error:
            if not isinstance(error, GitHubConflict) and not error.ambiguous:
                raise
            try:
                head = (await gh.get(f"{git}/ref/heads/{branch}"))["object"]["sha"]
            except GitHubNotFound:
                raise error from None
            # A rival may have opened its pull request from the branch, into another base.
            found = await complete_lookup()
            if found:
                return _pull_written(WriteOutcome.FOUND, found[0], found[1:])
            if head != commit["sha"] and not await ours(head, tree):
                if leftover == "refuse":
                    raise conflict("has other changes") from None
                await build_on(head, tree, parent)
        pull: dict[str, Any] = {"title": title, "head": branch, "base": base, "body": body}
        if draft:
            pull["draft"] = True
        try:
            written = await writer.post(path, json=pull)
        except GitHubError as error:
            # Lost, it may have opened; refused, a rival may have opened it first.
            if not error.ambiguous and not isinstance(error, GitHubConflict):
                raise
            found = await _relooked(lookup, error)
            outcome = WriteOutcome.CREATED if error.ambiguous else WriteOutcome.FOUND
            return _pull_written(outcome, found[0], found[1:])
    return _pull_written(WriteOutcome.CREATED, written, ())


def _checked_modes(
    files: Mapping[str, str | None], modes: Mapping[str, str] | None
) -> dict[str, str]:
    """``modes``, each a mode a file can have, for a path ``files`` sets."""

    if not files:
        raise ValueError("files holds at least one path to set or delete.")
    given = dict(modes or {})
    unknown = sorted(path for path, mode in given.items() if mode not in _BLOB_MODES)
    if unknown:
        raise ValueError(f"A path's mode is one of {sorted(_BLOB_MODES)}: {unknown}.")
    stray = set(given) - {path for path, text in files.items() if text is not None}
    if stray:
        raise ValueError(f"Modes are given only to text files in files: {sorted(stray)}.")
    return given


def _tree_entries(
    files: Mapping[str, str | None], modes: Mapping[str, str]
) -> list[dict[str, str | None]]:
    """``files`` as a new tree's entries, a path without a mode in ``modes`` as ``100644``.
    Deletions come first, so a file can give its place to a directory."""

    entry = {"mode": _FILE_MODE, "type": "blob"}
    gone = [{**entry, "path": path, "sha": None} for path, text in files.items() if text is None]
    return gone + [
        {**entry, "path": path, "mode": modes.get(path, _FILE_MODE), "content": text}
        for path, text in files.items()
        if text is not None
    ]


async def _commits_beyond(
    gh: GitHubClient, repository: str, on: str, head: str
) -> tuple[list[Mapping[str, Any]], Mapping[str, Any]]:
    """Every commit ``head`` has and ``on`` lacks, and GitHub's comparison of the two."""

    compare = f"/repos/{repository}/compare/{on}...{head}"
    compared = await gh.get(compare)
    commits = list(compared.get("commits") or [])
    if (compared.get("total_commits") or 0) > len(commits):
        page = await gh.list(compare, item_key="commits")
        if not page.complete:
            raise GitHubLookupIncomplete(
                f"The commits from {on} to {head} were read up to the page limit; no branch "
                "was moved and no pull request was opened.",
                method="GET",
                path=compare,
            )
        commits = list(page.items)
    return commits, compared


async def _other_logins(gh: GitHubClient, commits: Iterable[Mapping[str, Any]]) -> list[str]:
    """Who made ``commits``, besides this client's login."""

    return sorted({who for item in commits for who in _by(item)} - {_login(await gh.login())})


async def _modes_in(gh: GitHubClient, git: str, tree: str, paths: Iterable[str]) -> dict[str, str]:
    """The mode each of ``paths`` has as a file in ``tree``; a path that isn't a file there is
    left out."""

    found = await _entries_in(gh, git, tree, paths)
    return {
        path: entry["mode"]
        for path, entry in found.items()
        if entry.get("type") == "blob" and entry.get("mode") in _BLOB_MODES
    }


async def _entries_in(
    gh: GitHubClient, git: str, tree: str, paths: Iterable[str]
) -> dict[str, Mapping[str, Any]]:
    """The entry each of ``paths`` has in ``tree`` (a file's or a directory's), read one
    directory at a time along the paths, so a tree too large for GitHub to list whole is read
    as well; a path that isn't there is left out."""

    listed: dict[str, dict[str, Mapping[str, Any]]] = {}

    async def directory(name: str) -> dict[str, Mapping[str, Any]]:
        if name not in listed:
            above, _, last = name.rpartition("/")
            sha: str | None = tree
            if name:
                entry = (await directory(above)).get(last)
                sha = entry.get("sha") if entry and entry.get("type") == "tree" else None
            items = [] if sha is None else (await gh.get(f"{git}/trees/{sha}")).get("tree") or []
            listed[name] = {item["path"]: item for item in items}
        return listed[name]

    found = {}
    for path in paths:
        above, _, name = path.rpartition("/")
        entry = (await directory(above)).get(name)
        if entry:
            found[path] = entry
    return found


def _by(commit: Mapping[str, Any]) -> set[str]:
    """Who made a listed commit: its author's and committer's logins, in lower case (the
    committer left out when it is GitHub's ``web-flow``), or a name with no account."""

    made = commit.get("commit") or {}
    found = set()
    for role in ("author", "committer"):
        login = (commit.get(role) or {}).get("login")
        if role == "committer" and login == _WEB_FLOW:
            continue
        name = (made.get(role) or {}).get("name") or "someone"
        found.add(login.casefold() if isinstance(login, str) else f"{name} (no account)")
    return found


def _head(pull: Mapping[str, Any]) -> tuple[str, object] | None:
    """A pull request's head: its repository's owner, in lower case, and its branch."""

    head = pull.get("head")
    if not isinstance(head, dict) or not isinstance(repository := head.get("repo"), dict):
        return None
    return str(repository.get("full_name") or "").partition("/")[0].casefold(), head.get("ref")


def _open_then_newest(pull: Mapping[str, Any]) -> tuple[bool, int]:
    return pull.get("state") != "open", -(pull.get("number") or 0)


def _pull_written(
    outcome: WriteOutcome, pull: Mapping[str, Any], others: Iterable[Mapping[str, Any]]
) -> WrittenOnce:
    state = (
        PullState.MERGED
        if pull.get("merged_at")
        else PullState.OPEN
        if pull.get("state") == "open"
        else PullState.CLOSED
    )
    draft = pull.get("draft")
    return _written(
        outcome,
        pull,
        _ids(others, "number"),
        state=state,
        draft=draft if isinstance(draft, bool) else None,
    )


async def _reread(gh: GitHubClient, path: str, error: GitHubError) -> Mapping[str, Any] | None:
    """The issue at ``path`` read again after ``error`` stopped a write to it that may have
    landed (``ambiguous``); None when it can't have, or the read fails too."""

    if not error.ambiguous:
        return None
    try:
        issue = await gh.get(path)
    except GitHubError:
        return None
    return issue if isinstance(issue, dict) else None


@asynccontextmanager
async def _one_writer(gh: GitHubClient, target: _Target) -> AsyncIterator[None]:
    """This client's turn to write ``target`` once: its coroutines take turns, so they never
    race each other. Other processes, and other clients, can still race it."""

    locks = gh._write_once.get()
    entry = locks.setdefault(target, [asyncio.Lock(), 0])
    entry[1] += 1
    try:
        async with entry[0]:
            yield
    finally:
        entry[1] -= 1
        if not entry[1]:
            del locks[target]


async def _recalled(
    gh: GitHubClient,
    target: _Target,
    known: int | None,
    path_of: Callable[[int], str],
    belongs: Callable[[Mapping[str, Any]], bool],
    marker: Marker,
    trusted: str,
    legacy: LegacyReader | None,
) -> list[Mapping[str, Any]]:
    """The writes ``known`` names and this client remembers for ``target``, read directly
    (GitHub answers a direct read at once, while its listings lag): those still there, where
    ``belongs`` says, by ``trusted``, with ``marker.key``. One deleted (404, 410), moved
    (a redirect) or no longer this write is skipped, and forgotten."""

    remembered = gh._written_once.get(target)
    recalled = []
    for candidate in dict.fromkeys(item for item in (known, remembered) if item is not None):
        item = await _read_directly(gh, path_of(candidate))
        if item is not None and belongs(item) and _matching([item], marker, trusted, legacy):
            recalled.append(item)
        elif candidate == remembered:
            gh._written_once.pop(target, None)
    return recalled


async def _read_directly(gh: GitHubClient, path: str) -> Mapping[str, Any] | None:
    """The write at ``path``; None when it was deleted (404, 410) or moved (a redirect)."""

    try:
        item = await gh.get(path)
    except GitHubError as error:
        if not isinstance(error, GitHubNotFound) and error.status not in _GONE:
            raise
        return None
    return item if isinstance(item, dict) else None


def _merged(
    direct: list[Mapping[str, Any]], listed: list[Mapping[str, Any]]
) -> list[Mapping[str, Any]]:
    """The writes read directly and the listing's matches, earliest first. One in both is as its
    own read shows it: the listing can be old."""

    merged = {_order(item): item for item in [*listed, *direct]}
    return [merged[key] for key in sorted(merged)]


def _known_now(
    found: list[Mapping[str, Any]], direct: Mapping[int, Mapping[str, Any] | None]
) -> list[Mapping[str, Any]]:
    """The comments ``found``, each as its own read in ``direct`` showed it, without those that
    were gone."""

    now = (direct.get(item["id"], item) for item in found)
    return [item for item in now if item is not None]


async def _comments_on(gh: GitHubClient, repository: str, number: int) -> int:
    """How many comments issue or pull request ``number`` counts itself. A credential for pull
    requests alone may list and post a pull request's comments, but not read it as an issue."""

    try:
        thread = await gh.get(f"/repos/{repository}/issues/{number}")
    except (GitHubPermissionDenied, GitHubNotFound) as error:
        try:
            thread = await gh.get(f"/repos/{repository}/pulls/{number}")
        except GitHubError:
            raise error from None
    return thread["comments"]


def _order(item: Mapping[str, Any]) -> tuple[int, int]:
    """Where a write comes among others: issues by number, comments by id."""

    return item.get("number") or 0, item.get("id") or 0


def _remember(gh: GitHubClient, target: _Target, written: int) -> None:
    remembered: OrderedDict[_Target, int] = gh._written_once
    remembered[target] = written
    remembered.move_to_end(target)
    while len(remembered) > _REMEMBERED_WRITES:
        remembered.popitem(last=False)


async def _write(sending: Awaitable[Any], *, lookup: _Lookup | None) -> Mapping[str, Any] | None:
    """The written item; None when a read-only client refused it. A write whose answer was
    lost (``ambiguous``) is looked for after each of ``_RELOOKUP_WAITS_SECONDS``, as GitHub's
    listings show a new item seconds late: found, it is the written item; never found, the
    write's own error stands, and it is never resent."""

    try:
        return await sending
    except GitHubWriteRefused:
        return None
    except GitHubError as error:
        if not error.ambiguous or lookup is None:
            raise
        return (await _relooked(lookup, error))[0]


async def _relooked(lookup: _Lookup, error: GitHubError) -> list[Mapping[str, Any]]:
    """What ``lookup`` finds at each of the times ``_RELOOKUP_WAITS_SECONDS`` add up to. A look
    that finds GitHub unavailable waits for the next; one rate limited waits for the next that
    is also past GitHub's ``retry_after``, and when none is, nothing more is sent and ``error``
    is raised, naming the wait. A look that fails otherwise, or nothing found by the last,
    raises ``error``, the write's own."""

    # Seconds are counted from the lost write by the waits alone, so a look's own time only
    # adds to them: a look rate limited at ``waited`` sends nothing before ``waited +
    # retry_after`` has passed since its answer.
    waited = 0.0
    not_before = 0.0
    for scheduled in accumulate(_RELOOKUP_WAITS_SECONDS):
        at = max(scheduled, not_before)
        if at <= waited:
            continue
        await _sleep(at - waited)
        waited = at
        try:
            found, _ = await lookup()
        except GitHubRateLimited as limited:
            wait = limited.retry_after or 0.0
            not_before = waited + wait
            if not_before > _RELOOKUP_SECONDS:
                error.add_note(
                    f"GitHub asked for {wait:g} seconds before the next look, which would "
                    f"be past the {_RELOOKUP_SECONDS:g} the write is looked for; look again "
                    "after that wait."
                )
                raise error from limited
            continue
        except GitHubUnavailable:
            # A look GitHub couldn't answer says nothing: the next one looks again.
            continue
        except GitHubError:
            raise error from None
        if found:
            return found
    raise error


def _is_issue(item: Mapping[str, Any]) -> bool:
    return "pull_request" not in item


def _matching(
    items: Iterable[Any], marker: Marker, trusted: str, legacy: LegacyReader | None
) -> list[Mapping[str, Any]]:
    """The items ``trusted`` wrote whose marker has ``marker.key``, earliest first: issues by
    number, comments by id."""

    found = [
        item
        for item in items
        if isinstance(item, dict)
        and (marked := trusted_markers([_rest_comment(item)], login=trusted, legacy=legacy))
        and marked[0].marker.key == marker.key
    ]
    return sorted(found, key=_order)


def _read(body: str, legacy: LegacyReader | None) -> Marker | None:
    marker = marker_of(body)
    if marker is None and legacy is not None:
        return legacy(body)
    return marker


def _check_complete(complete: bool, path: str, marker: Marker, what: str = "it") -> None:
    if not complete:
        raise GitHubLookupIncomplete(
            f"The lookup for marker {marker.key} read {path} up to its page limit without "
            f"finding {what}; nothing was written. Raise max_pages, or pass the id or number an "
            "earlier call answered as known=.",
            method="GET",
            path=path,
        )


class _Kept(TypedDict):
    """Whether a filed issue kept every label and assignee asked for."""

    labelled: bool
    assigned: bool


def _written(
    outcome: WriteOutcome,
    item: Mapping[str, Any],
    duplicates: tuple[int, ...],
    *,
    labelled: bool = True,
    assigned: bool = True,
    assignment_error: GitHubError | None = None,
    state: PullState | None = None,
    draft: bool | None = None,
) -> WrittenOnce:
    number = item.get("number")
    return WrittenOnce(
        outcome,
        item.get("id"),
        item.get("html_url"),
        number=number if isinstance(number, int) else None,
        duplicates=duplicates,
        labelled=labelled,
        assigned=assigned,
        assignment_error=assignment_error,
        state=state,
        draft=draft,
    )


def _named(items: object, key: str) -> set[str]:
    """The ``key`` of each object in a listing of labels or users, in lower case: GitHub
    matches label names and logins ignoring case."""

    found: list[Any] = items if isinstance(items, list) else []
    names = {item.get(key) for item in found if isinstance(item, dict)}
    return {name.casefold() for name in names if isinstance(name, str)}


def _ids(items: Iterable[Mapping[str, Any]], name: str) -> tuple[int, ...]:
    return tuple(item[name] for item in items if isinstance(item.get(name), int))


def _login(login: str) -> str:
    if not login.strip():
        raise ValueError("login is the GitHub login whose markers are trusted.")
    return login.strip().casefold()


async def _trusted_login(gh: GitHubClient, login: str) -> str:
    """``login``, checked against what ``gh`` writes as: on a GitHub App's slot, exactly the
    App's own ``<slug>[bot]``, never a user's bare slug nor another App's bot."""

    trusted = _login(login)
    if await gh._writes_as_app() and (
        not trusted.endswith(_BOT_SUFFIX) or trusted != _login(await gh.login())
    ):
        raise ValueError(
            f"This GitHub App slot writes as its own <slug>[bot], not {login!r}: take "
            "login from `await gh.login()`."
        )
    return trusted


def _iso(moment: datetime) -> str:
    if moment.tzinfo is None:
        raise ValueError("since is a timezone-aware time.")
    return moment.isoformat().replace("+00:00", "Z")

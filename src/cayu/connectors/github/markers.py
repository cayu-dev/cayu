"""Writes that happen once however often a task restarts: a comment or an issue ending with a
hidden marker, looked up first among what the caller's own login wrote, and a pull request
looked up by its head branch."""

from __future__ import annotations

import asyncio
import json
import re
from collections import OrderedDict
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal, TypedDict

from cayu.connectors.github._errors import (
    GitHubConflict,
    GitHubError,
    GitHubLookupIncomplete,
    GitHubNotFound,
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
#: GitHub's account for the commits it makes for a person, such as a merge from the web.
_WEB_FLOW = "web-flow"
_sleep = asyncio.sleep


class WriteOutcome(StrEnum):
    CREATED = "created"
    FOUND = "found"
    UPDATED = "updated"
    #: A read-only client refused the write; it is in the client's ``refused``.
    REFUSED = "refused"
    #: The change is in its parent already: nothing was written.
    UNCHANGED = "unchanged"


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
    """What a write-once call did. ``id`` and ``url`` are the comment's or issue's (None when
    ``REFUSED``, or when GitHub's answer carried none); ``number`` is the issue's. An issue's
    ``id``, not its number, links it as a sub-issue. ``duplicates`` are later writes with the
    same marker by the same login, from writers that raced: comments' ids, issues' numbers. They
    are reported, never deleted: that would be a second write, which a read-only or narrowly
    bound caller can't make. ``labelled`` is false when the issue lacks one of the ``labels``
    asked for, and ``assigned`` when it lacks one of the ``assignees``: GitHub drops labels the
    writer can't set and people who can't be assigned, and people remove them.
    ``assignment_error`` is the error that stopped a new issue's assignment, which leaves it
    filed but not ``assigned``: the issue and its ``number`` stand, to be kept for ``known=``,
    and assigning it is left to the caller to retry. ``state`` is a pull request's: open, closed
    or merged, and ``draft`` whether it is a draft."""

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

    ``since`` reads only comments updated since then, so it is safe only when the marked
    comment can't be older, as for a key naming its own day: an older one, never edited, isn't
    read, and the comment is posted again.
    """

    trusted = await _trusted_login(gh, login)
    path = f"/repos/{repository}/issues/{number}/comments"
    text = with_marker(body, marker)
    query = {} if since is None else {"since": _iso(since)}
    target: _Target = (repository.lower(), number, marker.key)

    async def lookup() -> tuple[list[Mapping[str, Any]], bool]:
        page = await gh.list(path, query=query, max_pages=max_pages)
        return _matching(page.items, marker, trusted, legacy), page.complete

    def on_thread(item: Mapping[str, Any]) -> bool:
        return str(item.get("issue_url") or "").endswith(f"/issues/{number}")

    async with _one_writer(gh, target):
        recalled = await _recalled(
            gh,
            target,
            known,
            lambda comment_id: f"/repos/{repository}/issues/comments/{comment_id}",
            on_thread,
            marker,
            trusted,
            legacy,
        )
        listed, complete = await lookup()
        found = _merged(listed, recalled)
        if found:
            first, duplicates = found[0], _ids(found[1:], "id")
            _remember(gh, target, first["id"])
            if not update or (first.get("body") or "").rstrip() == text:
                return _written(WriteOutcome.FOUND, first, duplicates)
            comment_path = f"/repos/{repository}/issues/comments/{first['id']}"
            edited = await _write(gh.patch(comment_path, json={"body": text}), lookup=None)
            if edited is None:
                return WrittenOnce(WriteOutcome.REFUSED, None, None, duplicates=duplicates)
            return _written(WriteOutcome.UPDATED, edited, duplicates)
        _check_complete(complete, path, marker)
        written = await _write(gh.post(path, json={"body": text}), lookup=lookup)
        if written is None:
            return WrittenOnce(WriteOutcome.REFUSED, None, None)
        _remember(gh, target, written["id"])
    return _written(WriteOutcome.CREATED, written, ())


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

    trusted = await _trusted_login(gh, login)
    labels = tuple(labels)
    assignees = tuple(assignees)
    path = f"/repos/{repository}/issues"
    target: _Target = (repository.lower(), None, marker.key)
    # GitHub filters by creator, a bot's login included; the author is checked again here.
    query = {"state": "all", "creator": login.strip(), "sort": "created", "direction": "asc"}

    async def lookup() -> tuple[list[Mapping[str, Any]], bool]:
        page = await gh.list(path, query=query, max_pages=max_pages)
        issues = [item for item in page.items if _is_issue(item)]
        return _matching(issues, marker, trusted, legacy), page.complete

    def in_repository(issue: Mapping[str, Any]) -> bool:
        """An issue still here: not a pull request, nor one moved to another repository."""

        place = f"/{repository}/issues/{issue.get('number')}".lower()
        return _is_issue(issue) and str(issue.get("html_url") or "").lower().endswith(place)

    def kept_all(issue: Mapping[str, Any]) -> _Kept:
        return {
            "labelled": _named(issue.get("labels"), "name").issuperset(
                label.casefold() for label in labels
            ),
            "assigned": _named(issue.get("assignees"), "login").issuperset(
                login.casefold() for login in assignees
            ),
        }

    async with _one_writer(gh, target):
        recalled = await _recalled(
            gh,
            target,
            known,
            lambda issue_number: f"/repos/{repository}/issues/{issue_number}",
            in_repository,
            marker,
            trusted,
            legacy,
        )
        listed, complete = await lookup()
        found = _merged(listed, recalled)
        if found:
            first, duplicates = found[0], _ids(found[1:], "number")
            _remember(gh, target, first["number"])
            return _written(WriteOutcome.FOUND, first, duplicates, **kept_all(first))
        _check_complete(complete, path, marker)
        issue: dict[str, object] = {"title": title, "body": with_marker(body, marker)}
        if labels:
            issue["labels"] = list(labels)
        written = await _write(gh.post(path, json=issue), lookup=lookup)
        if written is None:
            return WrittenOnce(WriteOutcome.REFUSED, None, None)
        _remember(gh, target, written["number"])
        if not assignees:
            return _written(WriteOutcome.CREATED, written, (), **kept_all(written))
        filed = f"{path}/{written['number']}"
        try:
            written = await gh.post(f"{filed}/assignees", json={"assignees": list(assignees)})
        except GitHubError as error:
            written = await _reread(gh, filed, error) or written
            kept = kept_all(written)
            failed = None if kept["assigned"] else error
            return _written(WriteOutcome.CREATED, written, (), **kept, assignment_error=failed)
    return _written(WriteOutcome.CREATED, written, (), **kept_all(written))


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
    if not files:
        raise ValueError("files holds at least one path to set or delete.")
    if leftover not in _LEFTOVER:
        raise ValueError(f"leftover is one of {sorted(_LEFTOVER)}, not {leftover!r}.")
    given = dict(modes or {})
    unknown = sorted(path for path, mode in given.items() if mode not in _BLOB_MODES)
    if unknown:
        raise ValueError(f"A path's mode is one of {sorted(_BLOB_MODES)}: {unknown}.")
    stray = set(given) - {path for path, text in files.items() if text is not None}
    if stray:
        raise ValueError(f"Modes are given only to text files in files: {sorted(stray)}.")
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
        entries = [
            {"path": name, "mode": _FILE_MODE, "type": "blob", "sha": None}
            if text is None
            else {
                "path": name,
                "mode": given.get(name) or kept.get(name, _FILE_MODE),
                "type": "blob",
                "content": text,
            }
            for name, text in files.items()
            if text is not None or not gone_is_deleted or name in there
        ]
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

        compare = f"/repos/{repository}/compare/{on}...{head}"
        compared = await gh.get(compare)
        commits = list(compared.get("commits") or [])
        if (compared.get("total_commits") or 0) > len(commits):
            page = await gh.list(compare, item_key="commits")
            if not page.complete:
                raise GitHubLookupIncomplete(
                    f"The commits of {branch} beyond its parent were read up to the page "
                    "limit; it was not reset and no pull request was opened.",
                    method="GET",
                    path=compare,
                )
            commits = list(page.items)
        login = _login(await gh.login())
        others = sorted({who for item in commits for who in _by(item)} - {login})
        if others:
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
        try:
            item = await gh.get(path_of(candidate))
        except GitHubError as error:
            if not isinstance(error, GitHubNotFound) and error.status not in _GONE:
                raise
            item = None
        if isinstance(item, dict) and belongs(item) and _matching([item], marker, trusted, legacy):
            recalled.append(item)
        elif candidate == remembered:
            gh._written_once.pop(target, None)
    return recalled


def _merged(
    listed: list[Mapping[str, Any]], recalled: list[Mapping[str, Any]]
) -> list[Mapping[str, Any]]:
    """The listing's matches with the recalled writes it doesn't show yet, earliest first."""

    merged = {_order(item): item for item in [*recalled, *listed]}
    return [merged[key] for key in sorted(merged)]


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
    """What ``lookup`` finds after each of ``_RELOOKUP_WAITS_SECONDS``. A lookup that
    fails, or finds nothing by then, raises ``error``, the write's own."""

    for wait in _RELOOKUP_WAITS_SECONDS:
        await _sleep(wait)
        try:
            found, _ = await lookup()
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


def _check_complete(complete: bool, path: str, marker: Marker) -> None:
    if not complete:
        raise GitHubLookupIncomplete(
            f"The lookup for marker {marker.key} read {path} up to its page limit without "
            "finding it; nothing was written. Raise max_pages, or pass the id or number an "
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

"""A fake GitHub for an application's tests: a ``ConnectionClient`` answering from data.

``FakeGitHub`` takes the place of Cayu Cloud's broker or ``app_connections``, so a test runs the
real ``GitHubClient`` (paging, typed errors, rate limits, read-only mode) against GitHub-shaped
answers. Repositories, pull requests, issues, comments, reviews, check runs, workflow runs,
commits, branches, tags, files and releases are plain objects a test sets up and may change
(``set_file`` puts a file in a commit that exists already: a branch's head, a tag's commit or a
commit's sha); the writes an application makes take effect as GitHub's do, and every call is
recorded in ``requests``.

It answers the REST routes agents use (a repository, pulls (opened, read, edited) and their
files, reviews (submitted with their comments, read) and replies in review threads, merges,
branch updates, compares, commits and their files and pull requests, branches, tags, refs
(created, moved, deleted), file contents, the Git Data API's blobs, trees and commits,
a commit's archive, check runs, workflow runs and their reruns and logs, issues, their events, assignees,
sub-issues and parent, comments, an issue's labels and the repository's, releases and
collaborator permissions). Any other route, query filter or body field raises
``NotImplementedError`` rather than being guessed or ignored, and is kept in ``unanswered``, which
a test asserts is empty in case the application caught the error; ``route()`` adds a route. It
has no GraphQL engine: it answers ``read_pull``'s ``PullRequestCompare`` query and ``list_pulls``'
``PullRequestFacts`` query (and its re-read of mergeability) from the pulls, and
``on_graphql(name, answer)`` answers any other named operation, as the test writes it, or
replaces the fake's own answer. Refusal texts and orders that GitHub's documentation doesn't give were checked
against GitHub itself, and say so where they are made.

It also answers, from the same data, ``read_review_threads``' query (``add_review_thread``) and
``read_pull``'s for the required checks (``Repository.required_checks``); ``forbid_graphql`` makes
either answer as to a credential that may not read it. ``read_commit_checks`` reads the routes.
Pull-request delivery (``cayu.delivery.github``) runs against it too: its routes, and its
mutation that marks a draft ready.
"""

from __future__ import annotations

import base64
import contextlib
import fnmatch
import hashlib
import io
import itertools
import json
import re
import tarfile
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from typing import Any, TypeVar
from urllib.parse import unquote, urlencode

import httpx

from cayu.connections import ConnectionCallError, ConnectionResponse, Query
from cayu.connections.client import checked_headers, query_text
from cayu.connectors.github._graphql import is_mutation
from cayu.connectors.github.checkouts import ARCHIVE_HOST
from cayu.connectors.github.client import (
    API_URL,
    DEFAULT_SLOT,
    GRAPHQL_PATH,
    PERMISSIONS_HEADER,
    RAW_MEDIA_TYPE,
    REPOSITORY_HEADER,
    GitHubClient,
    _parsed_permissions,
)

#: Who the fake's writes are by, unless ``FakeGitHub(login=...)`` names another.
DEFAULT_LOGIN = "cayu-agent[bot]"
#: GitHub's page size when a listing names none, and the most it allows.
DEFAULT_PER_PAGE = 30
MAX_PER_PAGE = 100
#: Where a job's log is redirected: a host ``GitHubClient.text()`` follows.
LOG_URL = "https://pipelines.actions.githubusercontent.com/fake-logs/"
_LOG_PATH = "/fake-logs/"
#: Where an archive read is redirected: the host ``checkout_commit`` downloads from.
ARCHIVE_URL = f"https://{ARCHIVE_HOST}/"
#: Where the fake's error bodies point, as GitHub's point at the call's documentation.
DOCUMENTATION_URL = "https://docs.github.com/rest"
_Item = TypeVar("_Item", bound="Issue")
_PAGING = frozenset({"per_page", "page"})
_PASSED = frozenset({"success", "neutral", "skipped"})
_OPERATION = re.compile(r"^\s*(?:query|mutation)\s+([A-Za-z_][A-Za-z0-9_]*)")
_COMMENT = re.compile(r"#[^\n\r]*")
#: A ``ref(qualifiedName: $variable) { ... }`` field of a GraphQL document, with its alias and
#: the variable a ``compare(headRef: $variable)`` inside it names.
_REF_FIELD = re.compile(
    r"(?:(\w+)\s*:\s*)?\bref\(\s*qualifiedName:\s*\$(\w+)\s*\)\s*\{"
    r"([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}"
)
_COMPARE_HEAD = re.compile(r"compare\(\s*headRef:\s*\$(\w+)\s*\)")
_COMPARE_OPERATION = "PullRequestCompare"
_THREADS_OPERATION = "PullRequestReviewThreads"
_REQUIRED_OPERATION = "PullRequestRequiredChecks"
_READY_OPERATION = "MarkPullRequestReadyForReview"
_PULLS_OPERATION = "PullRequestFacts"
_MERGEABLE_OPERATION = "Mergeable"
#: ``list_pulls``' re-read of mergeability: each ``alias: pullRequest(number: N)`` field.
_PULL_FIELD = re.compile(r"(\w+)\s*:\s*pullRequest\(\s*number:\s*(\d+)\s*\)")
#: How many of a pull's latest reviews a ``PullRequestFacts`` query asks for.
_LAST_REVIEWS = re.compile(r"\breviews\(\s*last:\s*(\d+)")
#: GraphQL's ``mergeable`` for REST's.
_GRAPHQL_MERGEABLE = {True: "MERGEABLE", False: "CONFLICTING", None: "UNKNOWN"}
#: The GraphQL fields ``forbid_graphql`` refuses, and GitHub's words for it.
_FORBIDDABLE = frozenset({"reviewThreads", "isRequired"})
_FORBIDDEN = "Resource not accessible by integration"
_PULL_REF = re.compile(r"refs/pull/(\d+)/head")
#: A hunk's header in a file's patch: where its lines start in the old file and the new, and
#: how many (one when the count is left out).
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@", re.MULTILINE)
#: The state a review is submitted in, by its event.
_SUBMITTED_AS = {
    "COMMENT": "COMMENTED",
    "APPROVE": "APPROVED",
    "REQUEST_CHANGES": "CHANGES_REQUESTED",
}
_PENDING_REVIEW = "PENDING"
_SIDES = frozenset({"LEFT", "RIGHT"})
#: What the fake places a review's comment by.
_REVIEW_COMMENT_FIELDS = frozenset({"path", "body", "line", "side", "start_line", "start_side"})
#: What a merge method may be.
_MERGE_METHODS = frozenset({"merge", "squash", "rebase"})
#: Who commits a merge GitHub makes.
_GITHUB_COMMITTER = ("GitHub", "noreply@github.com")
#: The GitHub account of ``_GITHUB_COMMITTER``, a commit's ``committer`` on GitHub's REST API.
_GITHUB_COMMITTER_LOGIN = "web-flow"
#: The date ``git log`` orders a commit the test gave no date by: before every dated one.
_UNDATED = datetime.min.replace(tzinfo=UTC)
#: A label's colour when none is given.
_LABEL_COLOR = "ededed"
#: The modes of a tree's entries the fake models: a file, an executable, a symlink, a directory.
_DIRECTORY = "040000"
_TREE_MODES = frozenset({"100644", "100755", "120000", _DIRECTORY})
_SUBMODULE = "160000"
#: The most entries the contents route lists of a directory, as GitHub documents.
_MAX_CONTENTS_ENTRIES = 1_000
#: The largest file the contents route answers in its JSON: GitHub's "1 MB or smaller".
_MAX_CONTENTS_BYTES = 1024 * 1024
_COLOR = re.compile(r"[0-9a-fA-F]{6}")


def _iso(when: datetime) -> str:
    return when.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _user(login: str) -> dict[str, Any]:
    return {"login": login, "type": "Bot" if login.endswith("[bot]") else "User"}


def reply(
    status: int = 200, body: Any = None, headers: Mapping[str, str] | None = None
) -> ConnectionResponse:
    """An answer as GitHub gives it: ``body`` as JSON (bytes and text as they are)."""

    if isinstance(body, bytes):
        content = body
    elif isinstance(body, str):
        content = body.encode()
    else:
        content = b"" if body is None else json.dumps(body).encode()
    sent = {"content-type": "application/json; charset=utf-8", **(headers or {})}
    return ConnectionResponse(status, tuple((k.lower(), v) for k, v in sent.items()), content)


def _error(status: int, message: str, **extra: Any) -> ConnectionResponse:
    """An error body shaped as GitHub's: its ``message``, a ``documentation_url`` and the
    ``status`` as a string."""

    shape = {"documentation_url": DOCUMENTATION_URL, "status": str(status)}
    return reply(status, {"message": message, **extra, **shape})


def _invalid(resource: str, field_name: str, code: str = "missing_field") -> ConnectionResponse:
    errors = [{"resource": resource, "code": code, "field": field_name}]
    return _error(422, "Validation Failed", errors=errors)


def _unrequestable(detail: str) -> ConnectionResponse:
    """GitHub's answer to a body its schema refuses: no ``errors``."""

    return _error(422, f"Invalid request.\n\n{detail}")


def _unsupplied(field_name: str) -> ConnectionResponse:
    return _unrequestable(f'"{field_name}" wasn\'t supplied.')


@dataclass(frozen=True)
class Call:
    """One request the fake was sent, whatever it answered."""

    method: str
    path: str
    query: Mapping[str, str]
    headers: Mapping[str, str]
    body: bytes

    def json(self) -> Any:
        return json.loads(self.body) if self.body else None

    @property
    def repository(self) -> str | None:
        """The repository the call named in its ``x-cayu-github-repository`` header."""

        return self.headers.get(REPOSITORY_HEADER)

    @property
    def permissions(self) -> Mapping[str, str] | None:
        """The permissions the call asked its token to be narrowed to
        (``GitHubClient.with_permissions``); None when it asked for the slot's own."""

        named = self.headers.get(PERMISSIONS_HEADER)
        return None if named is None else _parsed_permissions(named)

    @property
    def write(self) -> bool:
        """Whether GitHub would change something: any method but GET and HEAD, except a
        GraphQL query."""

        if self.method in ("GET", "HEAD"):
            return False
        if self.path == GRAPHQL_PATH:
            return is_mutation(str((self.json() or {}).get("query", "")))
        return True


@dataclass
class Comment:
    id: int
    body: str
    author: str
    created_at: datetime
    updated_at: datetime


@dataclass
class ReviewThreadComment(Comment):
    """A comment in a review thread; ``pending`` while its review isn't submitted, when only
    its author sees it."""

    commit_id: str = ""
    pending: bool = False
    #: The review the comment came in: a submitted review's, or the review GitHub makes for a
    #: reply. None for one a test added without a review.
    review_id: int | None = None


@dataclass
class ReviewThread:
    """A review thread on a file. ``line`` is where it is now: GitHub answers null once it is
    ``outdated``, which a test sets with it. ``side`` is the diff's side it is on (``RIGHT`` the
    new file, ``LEFT`` the old); ``start_line`` and ``start_side`` begin a range of lines."""

    id: str
    path: str
    line: int | None = None
    original_line: int | None = None
    resolved: bool = False
    outdated: bool = False
    comments: list[ReviewThreadComment] = field(default_factory=list)
    side: str = field(default="RIGHT", kw_only=True)
    start_line: int | None = field(default=None, kw_only=True)
    start_side: str | None = field(default=None, kw_only=True)


@dataclass
class IssueEvent:
    """An event in an issue's timeline, such as ``labeled`` (with its ``label``). The fake
    records ``labeled`` and ``unlabeled`` for the labels its writes change; a test adds any
    other with ``add_event``."""

    id: int
    event: str
    actor: str
    created_at: datetime
    label: str | None = None


@dataclass
class Label:
    """A repository's label; an issue names it by ``name``, matched ignoring case."""

    id: int
    name: str
    color: str = _LABEL_COLOR
    description: str | None = None


@dataclass
class Issue:
    """An issue; ``PullRequest`` is one too, as on GitHub, sharing its numbers. ``id`` is
    its numeric id (a pull's is its issue's), which ``sub_issues`` lists its children by, in
    the order they were linked; a child may be in any repository of the same owner."""

    number: int
    title: str = ""
    body: str = ""
    author: str = "octocat"
    state: str = "open"
    state_reason: str | None = None
    labels: list[str] = field(default_factory=list)
    assignees: list[str] = field(default_factory=list, kw_only=True)
    comments: list[Comment] = field(default_factory=list)
    events: list[IssueEvent] = field(default_factory=list, kw_only=True)
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime | None = None
    id: int = field(default=0, kw_only=True)
    sub_issues: list[int] = field(default_factory=list, kw_only=True)
    #: Who the author is to the repository: ``OWNER``, ``MEMBER``, ``CONTRIBUTOR``, ...
    author_association: str = field(default="NONE", kw_only=True)


@dataclass
class ChangedFile:
    """A file a commit or pull request changes, as GitHub lists it: ``patch`` is its diff's
    hunks (None for a binary file or one too large to show), ``sha`` its blob after the change,
    and ``previous_filename`` the name a ``renamed`` file had."""

    filename: str
    status: str = "modified"
    patch: str | None = None
    sha: str = ""
    previous_filename: str | None = None


@dataclass
class Review:
    id: int
    author: str
    state: str = "COMMENTED"
    body: str = ""
    commit_id: str = ""
    submitted_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class PullRequest(Issue):
    """``mergeable`` is what GitHub answers once it has computed it; the first
    ``mergeable_unknown_reads`` reads of the pull answer null, as GitHub does after a push.
    ``merge_method`` is that of the merge that merged it.

    ``head_sha`` is the head the test gave (``FakeGitHub.add_pull`` starts it at the head
    branch's newest commit when the test gave none). As on GitHub, where a pull's head follows its head
    branch, every route reads an open pull of the repository's own branch at that branch's
    newest commit whenever the test gave the branch commits (``Repository.branches``), however
    the branch moved; ``head_sha`` is kept as the head the pull had when a route closed or
    merged it, or deleted its branch, as GitHub's pull keeps it."""

    head_sha: str = ""
    head_ref: str = ""
    base: str = "main"
    #: The base branch's commit; empty reads it from the base branch. The pull's files and
    #: merge refuse one other than the base branch's head (``_pull_changes``).
    base_sha: str = field(default="", kw_only=True)
    #: The fork (``owner/name``) the head branch is in; None for a branch of the repository.
    head_repository: str | None = field(default=None, kw_only=True)
    #: The fork in ``head_repository`` was deleted: the pull's ``head.repo`` reads as null, as
    #: GitHub's does.
    head_repository_deleted: bool = field(default=False, kw_only=True)
    draft: bool = False
    mergeable: bool = True
    mergeable_unknown_reads: int = 0
    #: How far the head is behind and ahead of its base when the test gave either no place in
    #: the history; otherwise every route counts it from the history (``_pull_counts``).
    behind_by: int = 0
    ahead_by: int = 1
    #: Branch protection requires the branch to be up to date: only then does a pull that is
    #: behind its base answer ``mergeable_state: "behind"`` (else ``"clean"``), and is a merge
    #: of it refused until the branch is updated.
    requires_up_to_date: bool = False
    committed_at: datetime = field(default_factory=lambda: datetime.now(UTC) - timedelta(hours=1))
    #: Whether every route reads the pull as merged, ``merged_at`` saying when (else its last
    #: update). ``FakeGitHub.add_pull`` sets it for a ``merged_at`` given, and closes a merged
    #: pull; a test changing the pull later sets ``merged`` and ``state`` itself.
    merged: bool = False
    merged_by: str | None = None
    merged_at: datetime | None = field(default=None, kw_only=True)
    merge_commit_sha: str | None = None
    merge_method: str | None = None
    reviews: list[Review] = field(default_factory=list)
    files: list[ChangedFile] = field(default_factory=list, kw_only=True)
    review_threads: list[ReviewThread] = field(default_factory=list, kw_only=True)
    #: The users and the teams (by slug) a review is asked of, and hasn't come from yet.
    requested_reviewers: list[str] = field(default_factory=list, kw_only=True)
    requested_teams: list[str] = field(default_factory=list, kw_only=True)


@dataclass
class CheckRun:
    """A check run; for GitHub Actions its ``id`` is also the job's, whose log ``set_log``
    gives. A rerun supersedes it with a new one, which ``filter=all`` still lists."""

    id: int
    head_sha: str
    name: str
    status: str = "completed"
    conclusion: str | None = "success"
    app_slug: str = "github-actions"
    check_suite_id: int = 0
    output_title: str | None = None
    output_summary: str | None = None
    output_text: str | None = field(default=None, kw_only=True)
    annotations: list[dict[str, Any]] = field(default_factory=list, kw_only=True)
    started_at: datetime | None = field(default=None, kw_only=True)
    completed_at: datetime | None = field(default=None, kw_only=True)
    superseded: bool = False
    details_url: str | None = field(default=None, kw_only=True)
    external_id: str | None = field(default=None, kw_only=True)


@dataclass
class WorkflowRun:
    id: int
    head_sha: str
    name: str = "CI"
    head_branch: str = "main"
    event: str = "pull_request"
    status: str = "completed"
    conclusion: str | None = "success"
    run_attempt: int = 1
    check_suite_id: int = 0
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    # The workflow the run is of; runs of one workflow file share it.
    workflow_id: int | None = None


@dataclass
class CommitStatus:
    """A commit status, as a CI service outside GitHub Actions posts one on a commit."""

    id: int
    sha: str
    context: str
    state: str = "success"
    description: str = ""
    target_url: str | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class Release:
    id: int
    tag_name: str
    name: str = ""
    draft: bool = False
    prerelease: bool = False
    published_at: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class Commit:
    """A commit: ``author`` and ``committer`` are git's names; ``author_login`` and
    ``committer_login`` are the GitHub accounts GitHub matched them to, the REST API's top-level
    ``author`` and ``committer`` (null for none); ``files`` are what it changes, which its own
    read lists (without them, what its tree changes from its first parent's). ``parents`` are
    its own: a branch's list of commits gives its first parent instead
    (``Repository.first_parents``). ``tree`` is the tree a Git Data API commit or a merge was
    made with; any other commit's is its first parent's. Either way the files ``set_file`` gave
    at the commit are put on it (``_tree_of``), and its contents read from it."""

    sha: str
    message: str = ""
    author: str = "octocat"
    author_email: str = "octocat@users.noreply.github.com"
    committer: str = "octocat"
    committer_email: str = "octocat@users.noreply.github.com"
    author_login: str | None = None
    committer_login: str | None = None
    committed_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    parents: list[str] = field(default_factory=list)
    files: list[ChangedFile] = field(default_factory=list)
    tree: str | None = field(default=None, kw_only=True)


@dataclass
class Branch:
    """A branch: its commits, newest first, as a test sets them (``commits[0]`` is its head; a
    commit not in ``Repository.commits`` reads with only its sha). ``add_commit`` puts one on
    top, and a merge puts its commit on top of its base branch. The fake records the list's
    parent links in ``Repository.first_parents`` whenever it adds a branch or a commit and
    before it answers a call, so deleting the branch never changes a commit's ancestry."""

    name: str
    commits: list[str] = field(default_factory=list)
    protected: bool = False


@dataclass(frozen=True)
class Tag:
    name: str
    sha: str


@dataclass
class Repository:
    """A repository. Besides its own ``branches``, a pull request's head branch, the default
    branch and any pull request's base read as branches, at the pull's head and at a commit of
    their own; ``deleted_branches`` are those deleted through the API."""

    full_name: str
    id: int
    default_branch: str = "main"
    private: bool = True
    #: An internal repository, as an enterprise's are: private, with ``visibility: internal``.
    internal: bool = field(default=False, kw_only=True)
    issues: dict[int, Issue] = field(default_factory=dict)
    check_runs: list[CheckRun] = field(default_factory=list)
    workflow_runs: list[WorkflowRun] = field(default_factory=list)
    releases: list[Release] = field(default_factory=list)
    statuses: list[CommitStatus] = field(default_factory=list)
    logs: dict[int, str] = field(default_factory=dict)
    #: Each collaborator's permission (``admin``, ``write``, ``read``); anyone else's is
    #: ``read`` on a public repository and ``none`` on a private one. Only a collaborator can
    #: be assigned an issue.
    permissions: dict[str, str] = field(default_factory=dict)
    commits: dict[str, Commit] = field(default_factory=dict)
    branches: dict[str, Branch] = field(default_factory=dict)
    deleted_branches: set[str] = field(default_factory=set)
    #: Each commit a branch's list of commits has named, with the first parent the list gave
    #: it (the next commit there, the default branch's list winning) over its own; ``None``
    #: when the list gave none, last on it. Deleting the branch keeps them.
    first_parents: dict[str, str | None] = field(default_factory=dict)
    #: Listed in this order: ``add_tag`` puts a new one first.
    tags: list[Tag] = field(default_factory=list)
    #: Blobs' bytes by their sha.
    blobs: dict[str, bytes] = field(default_factory=dict)
    #: Each file's blob sha (its bytes in ``blobs``) by its path and the commit ``set_file``
    #: gave it at.
    contents: dict[tuple[str, str], str] = field(default_factory=dict)
    #: Each tree by its sha: every file under it, by its path, with its mode and blob's sha.
    trees: dict[str, dict[str, tuple[str, str]]] = field(default_factory=dict, kw_only=True)
    #: Each label by its name in lower case.
    labels: dict[str, Label] = field(default_factory=dict, kw_only=True)
    #: The names of the check runs and commit statuses a pull request can't merge without, on
    #: any base branch. Only GraphQL's ``isRequired`` reads it: a merge isn't refused for one.
    required_checks: set[str] = field(default_factory=set, kw_only=True)

    @property
    def pulls(self) -> list[PullRequest]:
        return [item for item in self.issues.values() if isinstance(item, PullRequest)]


@dataclass
class _Fault:
    method: str
    path: str
    times: int
    answer: Callable[[], ConnectionResponse]
    #: The call is served first, and its answer lost.
    lands: bool = False


#: Answers a route ``route()`` adds: from the call and its pattern's groups.
Handler = Callable[[Call, tuple[str, ...]], ConnectionResponse]
GraphQLAnswerer = Callable[[Mapping[str, Any], str], Mapping[str, Any]]


class FakeGitHub:
    """GitHub in memory, behind a connection slot: give it where a ``ConnectionClient`` goes,
    or take ``client()``. Writes are by ``login``; listings answer ``page_size`` items a page
    at most, with GitHub's next-page links, so a test of paging needs only a few items.
    ``listing_lag`` leaves an issue, comment, review or review comment out of its listing until
    it is that old by ``clock``, as GitHub's listings show a new one seconds late; reading it
    directly finds it at once. Times are answered, filtered and sorted in whole seconds, and a
    ``since`` with a fraction leaves out a comment of that second, but no issue, as on GitHub."""

    def __init__(
        self,
        *,
        login: str = DEFAULT_LOGIN,
        slot: str = DEFAULT_SLOT,
        page_size: int = MAX_PER_PAGE,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        listing_lag: timedelta = timedelta(0),
    ) -> None:
        if page_size < 1:
            raise ValueError("page_size is at least 1.")
        self.login = login
        self.slot = slot
        self.page_size = page_size
        self.clock = clock
        self.listing_lag = listing_lag
        #: Each repository by its lowercased ``owner/name``.
        self.repositories: dict[str, Repository] = {}
        #: Logins that are GitHub users besides the fake's own, collaborators and authors.
        self.users: set[str] = set()
        #: Every call, oldest first, including those a fault answered.
        self.requests: list[Call] = []
        #: Every call the fake couldn't answer (an unknown route, query filter, body field or
        #: GraphQL operation), also raised as ``NotImplementedError``. An application may catch
        #: that, so a test asserts this is empty.
        self.unanswered: list[Call] = []
        #: Serves the job logs and archives a read is redirected to; ``GitHubClient`` takes it
        #: from its connection client, so a download never leaves the test.
        self.download_transport = self._download_transport()
        self._ids = itertools.count(1001)
        #: Every id given out, by the fake or a test, so none is given twice.
        self._taken: set[int] = set()
        self._faults: list[_Fault] = []
        self._graphql: dict[str, GraphQLAnswerer] = {}
        self._forbidden: set[str] = set()
        self._routes: list[tuple[str, re.Pattern[str], Callable[[_Served], ConnectionResponse]]]
        self._routes = list(_ROUTES)

    def client(self, **settings: Any) -> GitHubClient:
        """A ``GitHubClient`` on this fake; ``GitHubClient(fake)`` is the same."""

        return GitHubClient(self, self.slot, **settings)

    def listed(self, created_at: datetime) -> bool:
        """Whether an item made at ``created_at`` shows in listings yet (``listing_lag``)."""

        return self.clock() - created_at >= self.listing_lag

    def new_id(self) -> int:
        """An id no object of the fake has: GitHub's ids are unique across a repository's
        objects."""

        while (found := next(self._ids)) in self._taken:
            pass
        self._taken.add(found)
        return found

    def _given_id(self, given: int | None) -> int:
        if given is None:
            return self.new_id()
        if given in self._taken:
            raise ValueError(f"The id {given} is taken.")
        self._taken.add(given)
        return given

    def writes(self) -> list[Call]:
        """Every call that would change something on GitHub, oldest first."""

        return [call for call in self.requests if call.write]

    # ---------------------------------------------------------------- state

    def add_repository(self, full_name: str, **settings: Any) -> Repository:
        repository = Repository(full_name, self.new_id(), **settings)
        self.repositories[full_name.lower()] = repository
        return repository

    def repository(self, full_name: str) -> Repository:
        """The repository named ``full_name`` (owner and name are matched ignoring case, as
        GitHub does), added if it isn't there yet."""

        found = self.repositories.get(full_name.lower())
        return found if found is not None else self.add_repository(full_name)

    def add_issue(self, repository: str, number: int | None = None, **settings: Any) -> Issue:
        return self._add(repository, Issue, number, settings)

    def add_pull(self, repository: str, number: int | None = None, **settings: Any) -> PullRequest:
        """A pull request on ``head_ref`` (by default ``change-N``).

        Without a ``head_sha``, the pull's ``head_sha`` starts at the newest commit of its head
        branch when the test gave that branch commits (in ``head_repository`` for a fork's
        pull), so checks and runs added for ``pull.head_sha`` are the pull's; otherwise it is
        made from the number. An explicit ``head_sha`` is kept as given, but while the pull is
        open every route reads a pull of the repository's own branch at that branch's newest
        commit, not at a differing ``head_sha``."""

        pull = self._add(repository, PullRequest, number, settings)
        found = self.repository(repository)
        pull.head_ref = pull.head_ref or f"change-{pull.number}"
        pull.head_sha = (
            pull.head_sha
            or self._branch_tip(pull.head_repository or repository, pull.head_ref)
            or _made_up_pull_head(found, pull.number)
        )
        pull.merged = pull.merged or pull.merged_at is not None
        if pull.merged:
            pull.state = "closed"
        return pull

    def _branch_tip(self, repository: str, name: str) -> str | None:
        """The newest commit the test gave branch ``name`` of ``repository``; None for no such
        repository or branch, one deleted, or one given no commits."""

        found = self.repositories.get(repository.lower())
        if found is None or name in found.deleted_branches:
            return None
        branch = found.branches.get(name)
        return branch.commits[0] if branch is not None and branch.commits else None

    def add_comment(
        self, repository: str, number: int, body: str, *, author: str = "octocat"
    ) -> Comment:
        now = self.clock()
        comment = Comment(self.new_id(), body, author, now, now)
        self._issue(repository, number).comments.append(comment)
        return comment

    def add_review(self, repository: str, number: int, author: str, **settings: Any) -> Review:
        pull = self._issue(repository, number)
        if not isinstance(pull, PullRequest):
            raise ValueError(f"{repository}#{number} isn't a pull request.")
        settings.setdefault("commit_id", _head(self.repository(repository), pull))
        settings.setdefault("submitted_at", self.clock())
        review = Review(self.new_id(), author, **settings)
        pull.reviews.append(review)
        if review.state != "PENDING" and author in pull.requested_reviewers:
            pull.requested_reviewers.remove(author)
        return review

    def add_review_thread(
        self,
        repository: str,
        number: int,
        path: str,
        body: str,
        *,
        author: str = "octocat",
        **settings: Any,
    ) -> ReviewThread:
        """A review thread on ``path`` of a pull request, opened with a comment of ``body``."""

        settings.setdefault("original_line", settings.get("line"))
        thread = ReviewThread(f"PRRT_{self.new_id()}", path, **settings)
        self.add_thread_comment(repository, number, thread, body, author=author)
        self._pull(repository, number).review_threads.append(thread)
        return thread

    def add_thread_comment(
        self,
        repository: str,
        number: int,
        thread: ReviewThread,
        body: str,
        *,
        author: str = "octocat",
        **settings: Any,
    ) -> ReviewThreadComment:
        """The next comment of ``thread``, on the pull request's head unless ``commit_id`` says."""

        head = _head(self.repository(repository), self._pull(repository, number))
        settings.setdefault("commit_id", head)
        now = self.clock()
        comment = ReviewThreadComment(self.new_id(), body, author, now, now, **settings)
        thread.comments.append(comment)
        return comment

    def add_workflow_run(
        self, repository: str, head_sha: str, *, id: int | None = None, **settings: Any
    ) -> WorkflowRun:
        """A workflow run, with ``id`` when given (a ``ValueError`` if another object has it)."""

        settings.setdefault("created_at", self.clock())
        run = WorkflowRun(self._given_id(id), head_sha, **settings)
        run.check_suite_id = run.check_suite_id or self.new_id()
        self.repository(repository).workflow_runs.append(run)
        return run

    def add_check_run(
        self,
        repository: str,
        head_sha: str,
        name: str,
        *,
        run: WorkflowRun | None = None,
        id: int | None = None,
        **settings: Any,
    ) -> CheckRun:
        """A check run, with ``id`` when given; one of ``run``'s jobs when given (a rerun of
        the run reruns it). A finished one completed now unless ``completed_at`` says when."""

        if run is not None:
            settings["check_suite_id"] = run.check_suite_id
        check = CheckRun(self._given_id(id), head_sha, name, **settings)
        if check.status == "completed" and check.completed_at is None:
            check.completed_at = self.clock()
        self.repository(repository).check_runs.append(check)
        return check

    def add_commit(
        self,
        repository: str,
        sha: str | None = None,
        *,
        branch: str | None = None,
        **settings: Any,
    ) -> Commit:
        """A commit (its sha made up when not given); with ``branch``, that branch moves to it,
        and its old head is its parent unless ``parents`` says otherwise: then the branch's
        history is the commit's own. A branch the test gave no commits that an open pull heads
        starts at that pull's head (``_implicit_history``), as the pushed branch was there."""

        found = self.repository(repository)
        sha = sha or hashlib.sha1(f"{found.full_name}@{self.new_id()}".encode()).hexdigest()
        on = found.branches.setdefault(branch, Branch(branch)) if branch is not None else None
        if on is not None and not on.commits:
            on.commits[:] = _implicit_history(found, on.name)
        if on is not None and on.commits:
            settings.setdefault("parents", [on.commits[0]])
        settings.setdefault("committed_at", self.clock())
        if settings.get("tree") not in (None, *found.trees):
            raise ValueError(f"{repository} has no tree {settings['tree']}.")
        commit = Commit(sha, **settings)
        found.commits[sha] = commit
        if on is not None:
            # The list is the branch's first-parent history: it keeps the old head below the
            # commit only when that is the commit's first parent.
            kept = on.commits if on.commits[:1] == commit.parents[:1] else []
            on.commits[:] = [sha, *kept]
            _record_branches(found)
        return commit

    def add_branch(
        self, repository: str, name: str, commits: Iterable[str] = (), *, protected: bool = False
    ) -> Branch:
        """A branch with ``commits``, newest first: each commit's first parent is the next one
        listed, its other parents (a merge's) its own; the last keeps its own parents."""

        return _put_branch(self.repository(repository), Branch(name, list(commits), protected))

    def add_tag(self, repository: str, name: str, sha: str) -> Tag:
        """A tag at ``sha``, listed first: before every tag added earlier."""

        tag = Tag(name, sha)
        self.repository(repository).tags.insert(0, tag)
        return tag

    def add_blob(self, repository: str, content: bytes) -> str:
        """A blob of ``content``; its sha, git's for those bytes."""

        sha = _blob_sha(content)
        self.repository(repository).blobs[sha] = content
        return sha

    def add_label(
        self,
        repository: str,
        name: str,
        *,
        color: str = _LABEL_COLOR,
        description: str | None = None,
    ) -> Label:
        """A repository label; a ``ValueError`` if one of that name, ignoring case, exists."""

        found = self.repository(repository)
        if name.casefold() in found.labels:
            raise ValueError(f"{repository} has a label {name} already.")
        label = Label(self.new_id(), name, color, description)
        found.labels[name.casefold()] = label
        return label

    def set_file(self, repository: str, path: str, content: bytes, *, ref: str) -> None:
        """A file's bytes (mode ``100644``) in the commit ``ref`` names now (a branch's head, a
        tag's commit or a commit's sha), so in each commit descending from it by parents until
        one changes it; a commit made with its own tree (``Commit.tree``) keeps that tree's
        files, without one added to its history later. A branch only names a commit: one moved
        later reads its new commit's files, and one the test gave no commits names a made-up
        commit its later commits descend from only when it heads an open pull, so give a branch
        its commits before its files. A ``ValueError`` when ``ref`` names no commit yet."""

        found = self.repository(repository)
        sha = _resolve(found, ref)
        if sha is None:
            raise ValueError(
                f"{repository} has no branch, tag or commit {ref} to set {path} at; add it first"
                " (add_branch, add_tag or add_commit)."
            )
        found.contents[(path, sha)] = self.add_blob(repository, content)

    def add_event(
        self,
        repository: str,
        number: int,
        event: str,
        actor: str,
        *,
        label: str | None = None,
        created_at: datetime | None = None,
    ) -> IssueEvent:
        """An event in issue or pull request ``number``'s timeline, such as ``labeled``."""

        when = self.clock() if created_at is None else created_at
        added = IssueEvent(self.new_id(), event, actor, when, label)
        self._issue(repository, number).events.append(added)
        return added

    def add_status(self, repository: str, sha: str, context: str, **settings: Any) -> CommitStatus:
        """A commit status on ``sha``; a later one of the same ``context`` replaces it in the
        commit's combined status."""

        settings.setdefault("created_at", self.clock())
        status = CommitStatus(self.new_id(), sha, context, **settings)
        self.repository(repository).statuses.append(status)
        return status

    def add_release(self, repository: str, tag_name: str, **settings: Any) -> Release:
        settings.setdefault("published_at", self.clock())
        release = Release(self.new_id(), tag_name, **settings)
        self.repository(repository).releases.append(release)
        return release

    def set_log(self, repository: str, job_id: int, text: str) -> None:
        self.repository(repository).logs[job_id] = text

    def finish_update(self, repository: str, number: int) -> Commit:
        """Play GitHub's part after an update-branch: the base branch merged into pull
        ``number``'s head, as GitHub lands it. A merge commit by ``login`` whose first parent is
        the old head and second the base's head becomes the pull's head, and its head branch's
        when that is the repository's own; its tree is the one a merge of the pull would land
        (``_merged_tree``), the pull's side winning a path both changed. An old head the test
        gave no place in the history is stored as it reads (``_placeholder``), so it stays in
        the head's history."""

        found = self.repository(repository)
        pull = self._issue(repository, number)
        if not isinstance(pull, PullRequest):
            raise ValueError(f"#{number} in {repository} is not a pull request.")
        _record_branches(found)
        old_head, base_tip = _head(found, pull), _branch_sha(found, pull.base)
        if not _modelled(found, old_head):
            found.commits[old_head] = _placeholder(found, old_head)
        merged = self.add_commit(
            repository,
            hashlib.sha1(f"update {old_head} {base_tip}".encode()).hexdigest(),
            tree=_merged_tree(found, base_tip, old_head) if base_tip else None,
            branch=pull.head_ref if pull.head_repository is None else None,
            message=f"Merge branch '{pull.base}' into {pull.head_ref}",
            author=self.login,
            author_email=f"{self.login}@users.noreply.github.com",
            committer=_GITHUB_COMMITTER[0],
            committer_email=_GITHUB_COMMITTER[1],
            author_login=self.login,
            committer_login=_GITHUB_COMMITTER_LOGIN,
            parents=[old_head, *([base_tip] if base_tip else [])],
        )
        pull.head_sha, pull.behind_by = merged.sha, 0
        pull.updated_at = self.clock()
        return merged

    def finish_run(self, repository: str, run_id: int, conclusion: str = "success") -> None:
        """Play GitHub's part after a rerun: the run and its unfinished checks complete."""

        found = self.repository(repository)
        run = next(run for run in found.workflow_runs if run.id == run_id)
        run.status, run.conclusion = "completed", conclusion
        for check in found.check_runs:
            if check.check_suite_id == run.check_suite_id and check.status != "completed":
                check.status, check.conclusion = "completed", conclusion
                check.completed_at = self.clock()

    # ------------------------------------------------------------- behaviour

    def fail(
        self,
        method: str = "*",
        path: str = "*",
        *,
        status: int = 502,
        body: Any = None,
        headers: Mapping[str, str] | None = None,
        times: int = 1,
        lands: bool = False,
    ) -> None:
        """The next ``times`` calls matching ``method`` and the glob ``path`` (matched against
        the path without its query) answer ``status`` instead of being served. Of the faults
        set up, the first one set up that matches answers. With ``lands`` a call is served
        first, so a write takes effect and only its answer is lost."""

        answer = body if body is not None else {"message": f"Injected {status}"}
        self._fault(method, path, times, lambda: reply(status, answer, headers), lands=lands)

    def rate_limit(
        self,
        method: str = "*",
        path: str = "*",
        *,
        retry_after: int = 0,
        secondary: bool = False,
        times: int = 1,
    ) -> None:
        """The next ``times`` matching calls hit a rate limit: the primary one (403, none left,
        reset in ``retry_after`` seconds) or a secondary one (403 with ``Retry-After``)."""

        def answer() -> ConnectionResponse:
            if secondary:
                message = "You have exceeded a secondary rate limit. Please wait a few minutes."
                return reply(403, {"message": message}, {"retry-after": str(retry_after)})
            # GitHub's reset is a wall-clock time, whatever the fake's clock says.
            reset = int(time.time()) + retry_after
            limit = {"x-ratelimit-remaining": "0", "x-ratelimit-reset": str(reset)}
            return reply(403, {"message": "API rate limit exceeded."}, limit)

        self._fault(method, path, times, answer)

    def refuse(
        self,
        code: str,
        method: str = "*",
        path: str = "*",
        *,
        status: int | None = None,
        times: int = 1,
    ) -> None:
        """The next ``times`` matching calls fail at the slot's host with ``code``:
        ``upstream_failed`` when GitHub gave no answer (a timeout), or a refusal that never
        reached GitHub (``scope_not_allowed``, ``too_many_calls``, ...)."""

        def answer() -> ConnectionResponse:
            raise ConnectionCallError(
                f"Refused ({code}).", code=code, status=status, retry_after=0.0
            )

        self._fault(method, path, times, answer)

    def route(self, method: str, pattern: str, handler: Handler) -> None:
        """Answer a repository's ``method`` ``/repos/{owner}/{name}/<pattern>`` (a regular
        expression) with ``handler(call, groups)``, ahead of the built-in routes."""

        def answer(served: _Served) -> ConnectionResponse:
            return handler(served.call, served.groups)

        self._routes.insert(0, (method.upper(), re.compile(pattern), answer))

    def on_graphql(self, operation: str, answer: GraphQLAnswerer) -> None:
        """Answer the GraphQL operation named ``operation`` (``query Name(...)``) with
        ``answer(variables, repository)``: the whole answer, ``{"data": ..., "errors": ...}``.
        The operation is the document's first definition, so a document that starts with a
        ``fragment`` isn't answered. An answer given here takes the place of the fake's own
        answer to that operation (``PullRequestCompare``, ``PullRequestFacts``, ...)."""

        self._graphql[operation] = answer

    def forbid_graphql(self, field_name: str) -> None:
        """From now on, answer GraphQL's ``reviewThreads`` or ``isRequired`` as to a credential
        that may not read it: ``FORBIDDEN`` at the field's path. Neither can be null, so what
        holds the field is null in the data, as GraphQL specifies."""

        if field_name not in _FORBIDDABLE:
            raise ValueError(f"FakeGitHub forbids {', '.join(sorted(_FORBIDDABLE))} only.")
        self._forbidden.add(field_name)

    def _download_transport(self) -> httpx.MockTransport:
        def serve(request: httpx.Request) -> httpx.Response:
            if request.url.host == ARCHIVE_HOST:
                owner, name, _, sha = request.url.path.strip("/").split("/")
                return httpx.Response(
                    200, content=_archive(self.repository(f"{owner}/{name}"), sha)
                )
            repository_id, _, job = request.url.path.removeprefix(_LOG_PATH).partition("/")
            logs = next(
                (
                    found.logs
                    for found in self.repositories.values()
                    if str(found.id) == repository_id
                ),
                {},
            )
            text = logs.get(int(job)) if job.isdigit() else None
            return httpx.Response(404) if text is None else httpx.Response(200, text=text)

        return httpx.MockTransport(serve)

    # --------------------------------------------------------- the slot side

    async def request(
        self,
        slot: str,
        method: str,
        path: str,
        *,
        query: Query | None = None,
        headers: Mapping[str, str] | None = None,
        body: bytes = b"",
    ) -> ConnectionResponse:
        if slot != self.slot:
            raise ConnectionCallError(
                f"The slot {slot} isn't configured.", code="connection_unbound"
            )
        sent = checked_headers(path, headers, body)
        flat = {
            name: value if isinstance(value, str) else value[-1]
            for name, value in query_text(query).items()
            if not isinstance(value, list) or value
        }
        call = Call(method.upper(), path, flat, sent, body)
        self.requests.append(call)
        # A test may have set a branch's list of commits directly since the last call.
        for repository in self.repositories.values():
            _record_branches(repository)
        named = _repository_named(path)
        claimed = (call.repository or "").lower()
        if (named is not None and claimed != named.lower()) or (
            path == GRAPHQL_PATH and not claimed
        ):
            raise ConnectionCallError(
                f"{REPOSITORY_HEADER} must name the call's repository.", code="headers_invalid"
            )
        for fault in self._faults:
            if fault.method in ("*", call.method) and fnmatch.fnmatchcase(path, fault.path):
                fault.times -= 1
                if fault.times == 0:
                    self._faults.remove(fault)
                if fault.lands:
                    self._serve(call, named)
                return fault.answer()
        return self._serve(call, named)

    def _serve(self, call: Call, named: str | None) -> ConnectionResponse:
        """The answer to ``call``, about the repository ``named``, that no fault takes."""

        path = call.path
        if path == GRAPHQL_PATH and call.method == "POST":
            return self._answer_graphql(call)
        if named is None:
            raise self.unanswerable(call, f"FakeGitHub doesn't answer {call.method} {path}.")
        repository = self.repositories.get(named.lower())
        if repository is None:
            return _not_found()
        rest = path.removeprefix(f"/repos/{named}").removeprefix("/")
        for route_method, pattern, handler in self._routes:
            matched = pattern.fullmatch(rest)
            if route_method == call.method and matched is not None:
                groups = tuple(unquote(group) for group in matched.groups())
                return handler(_Served(self, repository, call, groups))
        raise self.unanswerable(
            call, f"FakeGitHub doesn't answer {call.method} {path}; add it with route()."
        )

    def unanswerable(self, call: Call, message: str) -> NotImplementedError:
        """The error for a call the fake can't answer, recorded in ``unanswered``."""

        self.unanswered.append(call)
        return NotImplementedError(message)

    # -------------------------------------------------------------- helpers

    def _fault(
        self,
        method: str,
        path: str,
        times: int,
        answer: Callable[[], ConnectionResponse],
        *,
        lands: bool = False,
    ) -> None:
        if times < 1:
            raise ValueError("times is at least 1.")
        self._faults.append(_Fault(method.upper(), path, times, answer, lands))

    def _add(
        self, repository: str, kind: type[Any], number: int | None, settings: dict[str, Any]
    ) -> Any:
        found = self.repository(repository)
        number = number if number is not None else max(found.issues, default=0) + 1
        if number in found.issues:
            raise ValueError(f"{repository}#{number} exists already.")
        settings.setdefault("created_at", self.clock())
        settings["id"] = self._given_id(settings.get("id"))
        item = kind(number, **settings)
        found.issues[number] = item
        item.labels = self._spelled(found, item.labels)
        return item

    def _spelled(self, repository: Repository, names: list[str]) -> list[str]:
        """Each label of ``names`` once, spelled as the repository's label of that name, matched
        ignoring case; one it lacks is added, as GitHub adds a label an issue is given."""

        for name in names:
            if name.casefold() not in repository.labels:
                self.add_label(repository.full_name, name)
        return list(dict.fromkeys(repository.labels[name.casefold()].name for name in names))

    def _issue(self, repository: str, number: int) -> Issue:
        return self.repository(repository).issues[number]

    def _pull(self, repository: str, number: int) -> PullRequest:
        pull = self._issue(repository, number)
        if not isinstance(pull, PullRequest):
            raise ValueError(f"{repository}#{number} isn't a pull request.")
        return pull

    def _answer_graphql(self, call: Call) -> ConnectionResponse:
        document = call.json() or {}
        matched = _OPERATION.match(_COMMENT.sub(" ", str(document.get("query", ""))))
        operation = matched.group(1) if matched else None
        answer = self._graphql.get(operation or "")
        if answer is None and operation == _COMPARE_OPERATION:
            return reply(200, self._compare_refs(document, call.repository or ""))
        if answer is None and operation == _PULLS_OPERATION:
            return reply(200, self._pull_facts(document, call.repository or ""))
        if answer is None and operation == _MERGEABLE_OPERATION:
            return reply(200, self._mergeability(document, call.repository or ""))
        if answer is None and operation == _READY_OPERATION:
            variables = document.get("variables") or {}
            return reply(200, self._mark_ready(call.repository or "", variables))
        if answer is None and operation in (_THREADS_OPERATION, _REQUIRED_OPERATION):
            variables = document.get("variables") or {}
            read = self._threads if operation == _THREADS_OPERATION else self._required
            return reply(200, read(call.repository or "", variables))
        if answer is None and operation is None:
            raise self.unanswerable(
                call,
                "FakeGitHub has no answer for this GraphQL operation; name it "
                "(query Name(...)) and register one with on_graphql().",
            )
        if answer is None:
            raise self.unanswerable(
                call,
                f"FakeGitHub has no answer for the GraphQL operation {operation}; register one "
                f"with on_graphql({operation!r}, ...).",
            )
        return reply(200, dict(answer(document.get("variables") or {}, call.repository or "")))

    def _compare_refs(self, document: Mapping[str, Any], repository: str) -> dict[str, Any]:
        """``read_pull``'s ``PullRequestCompare`` query: each ``ref(qualifiedName:)`` field of
        the document answered from the pulls, with its ``target`` and its ``compare(headRef:)``
        when asked. As checked against GitHub, GraphQL resolves a branch but answers ``null``
        for a pull request's ``refs/pull/N/head``, though a compare takes that ref, a branch or
        a commit as its head."""

        variables = document.get("variables") or {}
        found = self.repositories.get(repository.lower())
        if found is None:
            return _no_repository(repository)
        data: dict[str, Any] = {}
        for alias, name, fields in _REF_FIELD.findall(str(document.get("query", ""))):
            qualified = str(variables.get(name, ""))
            target = _ref_target(found, qualified)
            if target is None:
                data[alias or "ref"] = None
                continue
            answered: dict[str, Any] = {}
            if re.search(r"\btarget\b", fields):
                answered["target"] = {"oid": target}
            head = _COMPARE_HEAD.search(fields)
            if head:
                base = qualified.removeprefix("refs/heads/")
                answered["compare"] = _ref_compare(found, base, str(variables.get(head[1], "")))
            data[alias or "ref"] = answered
        return {"data": {"repository": data}}

    def _pull_facts(self, document: Mapping[str, Any], name: str) -> dict[str, Any]:
        """``list_pulls``' ``PullRequestFacts`` query, answered from the pulls: those in
        ``$states`` (null: all), most recently updated first, a page of ``$first`` from
        ``$cursor``, each with the facts ``read_pull`` reads from the routes (its head's checks
        only when the query asks for its ``statusCheckRollup``). Each counts as a read of its
        mergeability (``PullRequest.mergeable_unknown_reads``)."""

        variables = document.get("variables") or {}
        repository = self.repositories.get(name.lower())
        if repository is None:
            return _no_repository(name)
        text = _COMMENT.sub(" ", str(document.get("query", "")))
        states = variables.get("states")
        pulls = sorted(
            (pull for pull in repository.pulls if states is None or _pull_state(pull) in states),
            key=lambda pull: (_second(pull.updated_at or pull.created_at), pull.number),
            reverse=True,
        )
        page = self._connection(variables, pulls)
        last = _LAST_REVIEWS.search(text)
        page["nodes"] = [
            _pull_node(
                repository,
                pull,
                checks="statusCheckRollup" in text,
                reviews=int(last[1]) if last else None,
            )
            for pull in page["nodes"]
        ]
        listing = {
            "isPrivate": repository.private or repository.internal,
            "defaultBranchRef": {"name": repository.default_branch},
            "pullRequests": page,
        }
        return {"data": {"repository": listing}}

    def _mergeability(self, document: Mapping[str, Any], name: str) -> dict[str, Any]:
        """``list_pulls``' re-read of the mergeability it found unknown: each
        ``alias: pullRequest(number: N)`` field answered with that pull's head and
        mergeability, a read of it like any other; a number of no pull is ``NOT_FOUND``."""

        repository = self.repositories.get(name.lower())
        if repository is None:
            return _no_repository(name)
        data: dict[str, Any] = {}
        errors = []
        for alias, number in _PULL_FIELD.findall(str(document.get("query", ""))):
            pull = repository.issues.get(int(number))
            if not isinstance(pull, PullRequest):
                missing = f"Could not resolve to a PullRequest with the number of {number}."
                errors.append(
                    {"type": "NOT_FOUND", "path": ["repository", alias], "message": missing}
                )
                data[alias] = None
                continue
            mergeable, state = _read_mergeability(repository, pull)
            data[alias] = {
                "headRefOid": _head(repository, pull),
                "mergeable": _GRAPHQL_MERGEABLE[mergeable],
                "mergeStateStatus": state.upper(),
            }
        answer: dict[str, Any] = {"data": {"repository": data}}
        return {**answer, "errors": errors} if errors else answer

    def _mark_ready(self, name: str, variables: Mapping[str, Any]) -> dict[str, Any]:
        """Pull-request delivery's mutation: the pull of that ``node_id`` is a draft no more."""

        node = variables.get("pullRequestId")
        repository = self.repositories.get(name.lower())
        if repository is None:
            return _no_repository(name)
        for pull in repository.pulls:
            if _node_id(repository, pull) == node:
                pull.draft = False
                ready = {"pullRequest": {"id": node, "isDraft": False}}
                return {"data": {"markPullRequestReadyForReview": ready}}
        missing = f"Could not resolve to a node with the global id of '{node}'"
        error = {
            "type": "NOT_FOUND",
            "path": ["markPullRequestReadyForReview"],
            "message": missing,
        }
        return {"data": {"markPullRequestReadyForReview": None}, "errors": [error]}

    def _threads(self, name: str, variables: Mapping[str, Any]) -> dict[str, Any]:
        """``read_review_threads``' query, answered from the pull's ``review_threads``."""

        repository = self.repositories.get(name.lower())
        if repository is None:
            return _no_repository(name)
        number = variables["number"]
        pull = repository.issues.get(number)
        path = ["repository", "pullRequest"]
        if not isinstance(pull, PullRequest):
            missing = f"Could not resolve to a PullRequest with the number of {number}."
            error = {"type": "NOT_FOUND", "path": path, "message": missing}
            return {"data": {"repository": {"pullRequest": None}}, "errors": [error]}
        if "reviewThreads" in self._forbidden:
            error = {"type": "FORBIDDEN", "path": [*path, "reviewThreads"], "message": _FORBIDDEN}
            return {"data": {"repository": {"pullRequest": None}}, "errors": [error]}
        url = _html(repository, "pull", number)
        page = self._connection(
            variables, [_thread_node(url, thread) for thread in pull.review_threads]
        )
        return {"data": {"repository": {"pullRequest": {"reviewThreads": page}}}}

    def _required(self, name: str, variables: Mapping[str, Any]) -> dict[str, Any]:
        """``read_pull``'s query for the required checks: the commit's latest check runs and its
        statuses, each required when ``Repository.required_checks`` names it. A commit with none
        has no rollup."""

        repository = self.repositories.get(name.lower())
        if repository is None:
            return _no_repository(name)
        sha, required = variables["head"], repository.required_checks
        contexts: list[Any] = [
            {"databaseId": check.id, "isRequired": check.name in required}
            for check in repository.check_runs
            if check.head_sha == sha and not check.superseded
        ]
        statuses = dict.fromkeys(s.context for s in repository.statuses if s.sha == sha)
        contexts += [{"context": status, "isRequired": status in required} for status in statuses]
        page = self._connection(variables, contexts)
        errors = []
        if "isRequired" in self._forbidden:
            path = ["repository", "object", "statusCheckRollup", "contexts", "nodes"]
            errors = [
                {"type": "FORBIDDEN", "path": [*path, at, "isRequired"], "message": _FORBIDDEN}
                for at in range(len(page["nodes"]))
            ]
            page["nodes"] = [None] * len(errors)
        rollup = {"contexts": page} if contexts else None
        answer: dict[str, Any] = {"data": {"repository": {"object": {"statusCheckRollup": rollup}}}}
        return {**answer, "errors": errors} if errors else answer

    def _connection(self, variables: Mapping[str, Any], nodes: list[Any]) -> dict[str, Any]:
        """The page of ``nodes`` a query's ``$first`` and ``$cursor`` ask for."""

        start = int(variables.get("cursor") or 0)
        end = start + min(variables["first"], self.page_size)
        info = {"hasNextPage": end < len(nodes), "endCursor": str(end)}
        return {"pageInfo": info, "nodes": nodes[start:end]}

    def _page(
        self,
        call: Call,
        repository: Repository,
        items: list[Any],
        key: str | None = None,
        extra: Mapping[str, Any] | None = None,
        *,
        render: Callable[[Any], Any] | None = None,
    ) -> ConnectionResponse:
        """One page of ``items`` as GitHub answers it, with its next-page link, which names
        the repository by its id as GitHub's do; ``render`` makes each item on the page its
        answer. A ``per_page`` that isn't a positive number reads as GitHub's default, 30, and
        one over 100 as 100."""

        rest = "/".join(call.path.split("/")[4:])
        size = min(_positive(call.query.get("per_page"), DEFAULT_PER_PAGE), self.page_size)
        number = _positive(call.query.get("page"), 1, cap=None)
        chunk = items[(number - 1) * size : number * size]
        if render is not None:
            chunk = [render(item) for item in chunk]

        headers = {}
        if number * size < len(items):
            following = urlencode({**call.query, "page": str(number + 1)})
            headers["link"] = (
                f'<{API_URL}/repositories/{repository.id}/{rest}?{following}>; rel="next"'
            )
        body: Any = (
            chunk if key is None else {**(extra or {}), "total_count": len(items), key: chunk}
        )
        return reply(200, body, headers)


def _no_repository(name: str) -> dict[str, Any]:
    missing = f"Could not resolve to a Repository with the name '{name}'."
    error = {"type": "NOT_FOUND", "path": ["repository"], "message": missing}
    return {"data": {"repository": None}, "errors": [error]}


def _thread_node(url: str, thread: ReviewThread) -> dict[str, Any]:
    """A review thread as GraphQL answers it, with its first comment and its last 100."""

    comments = [
        {
            "fullDatabaseId": str(comment.id),
            "state": "PENDING" if comment.pending else "SUBMITTED",
            "body": comment.body,
            "createdAt": _iso(comment.created_at),
            "updatedAt": _iso(comment.updated_at),
            "url": f"{url}#discussion_r{comment.id}",
            "author": _actor(comment.author),
            "commit": {"oid": comment.commit_id},
        }
        for comment in thread.comments
    ]
    return {
        "id": thread.id,
        "isResolved": thread.resolved,
        "isOutdated": thread.outdated,
        "path": thread.path,
        "line": thread.line,
        "originalLine": thread.original_line,
        "root": {"nodes": comments[:1]},
        "comments": {"totalCount": len(comments), "nodes": comments[-MAX_PER_PAGE:]},
    }


def _actor(login: str) -> dict[str, Any]:
    """A user or an App's bot as GraphQL answers it: it names the bot without its ``[bot]``."""

    return {"__typename": _user(login)["type"], "login": login.removesuffix("[bot]")}


def _pull_state(pull: PullRequest) -> str:
    """A pull's state in GraphQL's words: ``OPEN``, ``CLOSED`` or ``MERGED``."""

    return "MERGED" if pull.merged else pull.state.upper()


def _merged_at(pull: PullRequest) -> str | None:
    """When a merged pull was merged, as every route reads it: ``merged`` says whether it was,
    and ``merged_at`` when, else its last update."""

    if not pull.merged:
        return None
    return _iso(pull.merged_at or pull.updated_at or pull.created_at)


def _pull_node(
    repository: Repository, pull: PullRequest, *, checks: bool, reviews: int | None
) -> dict[str, Any]:
    """A pull as a ``PullRequestFacts`` query reads it: its latest ``reviews`` submitted
    (None: all), and its head's checks when ``checks``."""

    head = _head(repository, pull)
    mergeable, state = _read_mergeability(repository, pull)
    url = _html(repository, "pull", pull.number)
    submitted = [review for review in pull.reviews if review.state != "PENDING"]
    shown = submitted if reviews is None else submitted[max(len(submitted) - reviews, 0) :]
    committed = repository.commits.get(head) or _placeholder(repository, head)
    commit: dict[str, Any] = {"oid": head, "committedDate": _iso(committed.committed_at)}
    if checks:
        commit["statusCheckRollup"] = _rollup(repository, head)
    requested = [{"requestedReviewer": _actor(login)} for login in pull.requested_reviewers]
    requested += [
        {"requestedReviewer": {"__typename": "Team", "slug": team}} for team in pull.requested_teams
    ]
    return {
        "authorAssociation": pull.author_association,
        "number": pull.number,
        "title": pull.title,
        "url": url,
        "state": _pull_state(pull),
        "isDraft": pull.draft,
        "createdAt": _iso(pull.created_at),
        "updatedAt": _iso(pull.updated_at or pull.created_at),
        "mergedAt": _merged_at(pull),
        "mergeable": _GRAPHQL_MERGEABLE[mergeable],
        "mergeStateStatus": state.upper(),
        "baseRefName": pull.base,
        "headRefName": pull.head_ref,
        "headRefOid": head,
        "headRepository": None
        if pull.head_repository_deleted
        else {"nameWithOwner": pull.head_repository or repository.full_name},
        "author": _actor(pull.author),
        "mergedBy": _actor(pull.merged_by) if pull.merged_by else None,
        "labels": {
            "nodes": [{"name": _label_body(repository, name)["name"]} for name in pull.labels]
        },
        "assignees": {"nodes": [_actor(login) for login in pull.assignees]},
        "reviewRequests": {"nodes": requested},
        "reviews": {
            "pageInfo": {"hasPreviousPage": len(shown) < len(submitted)},
            "nodes": [
                {
                    "databaseId": review.id,
                    "state": review.state,
                    "submittedAt": _iso(review.submitted_at),
                    "url": f"{url}#pullrequestreview-{review.id}",
                    "author": _actor(review.author),
                    "commit": {"oid": review.commit_id} if review.commit_id else None,
                }
                for review in shown
            ],
        },
        "commits": {"nodes": [{"commit": commit}]},
    }


def _rollup(repository: Repository, sha: str) -> dict[str, Any] | None:
    """A commit's checks as GraphQL's ``statusCheckRollup`` answers them, the first 100: its
    latest check runs, each with the workflow run of its check suite, and each status
    context's latest status. A commit with none has no rollup."""

    suites = {run.check_suite_id: run for run in repository.workflow_runs if run.check_suite_id}
    contexts = [
        _check_context(repository, check, suites.get(check.check_suite_id))
        for check in repository.check_runs
        if check.head_sha == sha and not check.superseded
    ]
    latest: dict[str, CommitStatus] = {}
    for status in sorted(repository.statuses, key=lambda status: (status.created_at, status.id)):
        if status.sha == sha:
            latest[status.context] = status
    contexts += [
        {
            "__typename": "StatusContext",
            "context": status.context,
            "state": status.state.upper(),
            "targetUrl": status.target_url,
            "createdAt": _iso(status.created_at),
        }
        for status in latest.values()
    ]
    if not contexts:
        return None
    page = {"hasNextPage": len(contexts) > MAX_PER_PAGE}
    return {
        "contexts": {
            "totalCount": len(contexts),
            "pageInfo": page,
            "nodes": contexts[:MAX_PER_PAGE],
        }
    }


def _check_context(
    repository: Repository, check: CheckRun, run: WorkflowRun | None
) -> dict[str, Any]:
    workflow_run = None
    if run is not None:
        workflow_run = {
            "databaseId": run.id,
            "url": _run_body(repository, run)["html_url"],
            "event": run.event,
            "workflow": None if run.workflow_id is None else {"databaseId": run.workflow_id},
        }
    return {
        "__typename": "CheckRun",
        "databaseId": check.id,
        "name": check.name,
        "status": check.status.upper(),
        "conclusion": check.conclusion.upper() if check.conclusion else None,
        "title": check.output_title,
        "detailsUrl": check.details_url,
        "startedAt": _iso(check.started_at) if check.started_at else None,
        "completedAt": _iso(check.completed_at) if check.completed_at else None,
        "externalId": check.external_id,
        "checkSuite": {"app": {"slug": check.app_slug}, "workflowRun": workflow_run},
    }


def _repository_named(path: str) -> str | None:
    parts = path.split("/")
    return "/".join(parts[2:4]) if len(parts) >= 4 and parts[1] == "repos" else None


def _positive(value: str | None, default: int, cap: int | None = MAX_PER_PAGE) -> int:
    number = int(value) if value is not None and value.isdigit() else 0
    if number < 1:
        return default
    return number if cap is None else min(number, cap)


def _when(value: str) -> datetime:
    """A ``since`` time; one with no offset is UTC, as GitHub reads it."""

    when = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return when if when.tzinfo is not None else when.replace(tzinfo=UTC)


def _second(when: datetime) -> datetime:
    """``when`` as GitHub keeps it for its filters and orders: in whole seconds."""

    return when.replace(microsecond=0)


def _sorted(r: _Served, items: Iterable[_Item], *, pulls: bool = False) -> list[_Item]:
    """``items`` in the listing's order. Issues default to newest first; pulls too when sorted
    by ``created``, and oldest first for any other sort, as GitHub documents."""

    key = r.call.query.get("sort", "created")
    if key not in ("created", "updated"):
        raise r.fake.unanswerable(r.call, f"FakeGitHub doesn't sort by {key}.")
    default = "desc" if not pulls or key == "created" else "asc"
    return sorted(
        items,
        key=lambda item: (_second(getattr(item, f"{key}_at") or item.created_at), item.number),
        reverse=r.call.query.get("direction", default) == "desc",
    )


def _html(repository: Repository, kind: str, number: int) -> str:
    return f"https://github.com/{repository.full_name}/{kind}/{number}"


def _label_body(repository: Repository, name: str) -> dict[str, Any]:
    """A label as GitHub answers it; one a test put on an issue directly reads with its name."""

    label = repository.labels.get(name.casefold())
    if label is None:
        return {"name": name, "color": _LABEL_COLOR}
    return {
        "id": label.id,
        "name": label.name,
        "color": label.color,
        "description": label.description,
    }


def _issue_of(fake: FakeGitHub, wanted: int) -> tuple[Repository, Issue] | None:
    """The issue or pull whose ``id`` is ``wanted``, in whichever repository has it: ids are
    unique across the fake, as across GitHub."""

    return next(
        (
            (repository, issue)
            for repository in fake.repositories.values()
            for issue in repository.issues.values()
            if issue.id == wanted
        ),
        None,
    )


def _sub_issues(fake: FakeGitHub, issue: Issue) -> list[tuple[Repository, Issue]]:
    """An issue's sub-issues, each with its repository, in the order they were linked."""

    found = (_issue_of(fake, child) for child in issue.sub_issues)
    return [item for item in found if item is not None]


def _owner(repository: Repository) -> str:
    return repository.full_name.partition("/")[0].casefold()


def _issue_body(fake: FakeGitHub, repository: Repository, issue: Issue) -> dict[str, Any]:
    """An issue, or a pull as the issues routes answer it, with its sub-issues' summary: its
    children in any repository."""

    children = [child for _, child in _sub_issues(fake, issue)]
    completed = sum(child.state == "closed" for child in children)
    return {
        **_item_body(repository, issue),
        "sub_issues_summary": {
            "total": len(children),
            "completed": completed,
            "percent_completed": completed * 100 // len(children) if children else 0,
        },
    }


def _node_id(repository: Repository, issue: Issue) -> str:
    node = base64.b64encode(f"{repository.id}:{issue.id}".encode()).decode().rstrip("=")
    return f"{'PR' if isinstance(issue, PullRequest) else 'I'}_{node}"


def _item_body(repository: Repository, issue: Issue) -> dict[str, Any]:
    kind = "pull" if isinstance(issue, PullRequest) else "issues"
    body: dict[str, Any] = {
        "id": issue.id,
        "node_id": _node_id(repository, issue),
        "number": issue.number,
        "title": issue.title,
        "body": issue.body,
        "state": issue.state,
        "state_reason": issue.state_reason,
        "user": _user(issue.author),
        "author_association": issue.author_association,
        "labels": [_label_body(repository, name) for name in issue.labels],
        "assignee": _user(issue.assignees[0]) if issue.assignees else None,
        "assignees": [_user(login) for login in issue.assignees],
        "comments": len(issue.comments),
        "html_url": _html(repository, kind, issue.number),
        "created_at": _iso(issue.created_at),
        "updated_at": _iso(issue.updated_at or issue.created_at),
    }
    if isinstance(issue, PullRequest):
        body["pull_request"] = {"html_url": body["html_url"]}
    return body


def _pull_body(repository: Repository, pull: PullRequest, *, full: bool) -> dict[str, Any]:
    """A pull as a listing answers it, or (``full``) as its own read does, with mergeability."""

    body = _item_body(repository, pull)
    del body["pull_request"], body["comments"], body["state_reason"]
    fork = pull.head_repository
    head_repository = (
        None
        if pull.head_repository_deleted
        else {"full_name": fork or repository.full_name, "fork": fork is not None}
    )
    body.update(
        draft=pull.draft,
        base={
            "ref": pull.base,
            "sha": pull.base_sha or _branch_sha(repository, pull.base) or "",
            "repo": _repository_body(repository),
        },
        head={"ref": pull.head_ref, "sha": _head(repository, pull), "repo": head_repository},
        merged_at=_merged_at(pull),
        merge_commit_sha=pull.merge_commit_sha,
        requested_reviewers=[_user(login) for login in pull.requested_reviewers],
        requested_teams=[{"slug": team} for team in pull.requested_teams],
    )
    if full:
        mergeable, state = _read_mergeability(repository, pull)
        body.update(
            comments=len(pull.comments),
            review_comments=sum(
                not comment.pending for thread in pull.review_threads for comment in thread.comments
            ),
            merged=pull.merged,
            merged_by=_user(pull.merged_by) if pull.merged_by else None,
            mergeable=mergeable,
            mergeable_state=state,
        )
    return body


def _read_mergeability(repository: Repository, pull: PullRequest) -> tuple[bool | None, str]:
    """A read of a pull's ``mergeable`` and merge state, through REST or GraphQL. GitHub reads
    a closed pull's mergeability as null, and a new head's as null until it has computed it:
    each read counts down ``mergeable_unknown_reads``."""

    unknown = pull.state != "open" or pull.mergeable_unknown_reads > 0
    pull.mergeable_unknown_reads = max(0, pull.mergeable_unknown_reads - 1)
    if unknown:
        return None, "unknown"
    behind = _pull_counts(repository, pull)[0] > 0 and pull.requires_up_to_date
    state = "dirty" if not pull.mergeable else "behind" if behind else "clean"
    return pull.mergeable, "draft" if pull.draft else state


def _comment_body(repository: Repository, number: int, comment: Comment) -> dict[str, Any]:
    return {
        "id": comment.id,
        "body": comment.body,
        "user": _user(comment.author),
        "html_url": f"{_html(repository, 'issues', number)}#issuecomment-{comment.id}",
        "issue_url": f"{API_URL}/repos/{repository.full_name}/issues/{number}",
        "created_at": _iso(comment.created_at),
        "updated_at": _iso(comment.updated_at),
    }


def _check_body(check: CheckRun) -> dict[str, Any]:
    return {
        "id": check.id,
        "name": check.name,
        "head_sha": check.head_sha,
        "status": check.status,
        "conclusion": check.conclusion,
        "started_at": _iso(check.started_at) if check.started_at else None,
        "completed_at": _iso(check.completed_at) if check.completed_at else None,
        "details_url": check.details_url,
        "external_id": check.external_id,
        "app": {"slug": check.app_slug},
        "check_suite": {"id": check.check_suite_id},
        "output": {
            "title": check.output_title,
            "summary": check.output_summary,
            "text": check.output_text,
            "annotations_count": len(check.annotations),
        },
    }


def _repository_body(repository: Repository) -> dict[str, Any]:
    owner, _, name = repository.full_name.partition("/")
    return {
        "id": repository.id,
        "name": name,
        "full_name": repository.full_name,
        "owner": _user(owner),
        "private": repository.private or repository.internal,
        "visibility": "internal"
        if repository.internal
        else "private"
        if repository.private
        else "public",
        "default_branch": repository.default_branch,
        "fork": False,
        "html_url": f"https://github.com/{repository.full_name}",
    }


def _file_body(changed: ChangedFile) -> dict[str, Any]:
    lines = (changed.patch or "").splitlines()
    # A patch is hunks without file headers: every ``+`` and ``-`` line is a changed line.
    added = sum(1 for line in lines if line.startswith("+"))
    removed = sum(1 for line in lines if line.startswith("-"))
    body: dict[str, Any] = {
        "filename": changed.filename,
        "status": changed.status,
        "sha": changed.sha,
        "additions": added,
        "deletions": removed,
        "changes": added + removed,
    }
    if changed.patch is not None:
        body["patch"] = changed.patch
    if changed.previous_filename is not None:
        body["previous_filename"] = changed.previous_filename
    return body


def _placeholder(repository: Repository, sha: str) -> Commit:
    """A commit the test didn't add, as every route reads it: only its sha, with no names, and
    dated by the pull it is the head of (its ``committed_at``)."""

    pull = next((pull for pull in repository.pulls if _head(repository, pull) == sha), None)
    commit = Commit(sha, author="", author_email="", committer="", committer_email="")
    return commit if pull is None else replace(commit, committed_at=pull.committed_at)


def _commit_body(repository: Repository, sha: str) -> dict[str, Any]:
    """A commit as the commits API answers it, without its files; one the test didn't add
    reads as its ``_placeholder``."""

    commit = repository.commits.get(sha) or _placeholder(repository, sha)
    when = _iso(commit.committed_at)
    return {
        "sha": sha,
        "commit": {
            "message": commit.message,
            "author": {"name": commit.author, "email": commit.author_email, "date": when},
            "committer": {"name": commit.committer, "email": commit.committer_email, "date": when},
            "tree": {"sha": _tree_of(repository, sha)},
        },
        "author": None if commit.author_login is None else _user(commit.author_login),
        "committer": None if commit.committer_login is None else _user(commit.committer_login),
        "parents": [{"sha": parent} for parent in _parents(repository, sha)],
        "html_url": f"https://github.com/{repository.full_name}/commit/{sha}",
    }


def _blob_sha(content: bytes) -> str:
    """Git's sha of a blob of ``content``."""

    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


def _raw(r: _Served, content: bytes, item: Mapping[str, Any]) -> ConnectionResponse:
    """A file's or blob's bytes as asked: raw (``RAW_MEDIA_TYPE``), or JSON with ``content`` in
    base64 and ``item``'s fields."""

    if "raw" in r.call.headers.get("accept", ""):
        return reply(200, content, {"content-type": RAW_MEDIA_TYPE})
    encoded = base64.b64encode(content).decode()
    return reply(200, {**item, "size": len(content), "encoding": "base64", "content": encoded})


def _run_body(repository: Repository, run: WorkflowRun) -> dict[str, Any]:
    return {
        "id": run.id,
        "name": run.name,
        "head_sha": run.head_sha,
        "head_branch": run.head_branch,
        "event": run.event,
        "status": run.status,
        "conclusion": run.conclusion,
        "run_attempt": run.run_attempt,
        "check_suite_id": run.check_suite_id,
        "workflow_id": run.workflow_id,
        "html_url": f"https://github.com/{repository.full_name}/actions/runs/{run.id}",
        "created_at": _iso(run.created_at),
    }


@dataclass(frozen=True)
class _Served:
    """One call to a built-in route: the fake, the repository, the call and the route's
    groups."""

    fake: FakeGitHub
    repository: Repository
    call: Call
    groups: tuple[str, ...]

    def filters(self, *allowed: str) -> Mapping[str, str]:
        """The call's query, once the fake answers each of its filters: it never ignores one."""

        unknown = set(self.call.query) - _PAGING - set(allowed)
        if unknown:
            names = ", ".join(sorted(unknown))
            message = f"FakeGitHub doesn't filter {self.call.method} {self.call.path} by {names}."
            raise self.fake.unanswerable(self.call, message)
        return self.call.query

    def asked(self, *allowed: str) -> dict[str, Any]:
        """The call's JSON body, once the fake models each of its fields: it never ignores
        one."""

        answer = self.call.json()
        asked = answer if isinstance(answer, dict) else {}
        unknown = set(asked) - set(allowed)
        if unknown:
            names = ", ".join(sorted(unknown))
            message = f"FakeGitHub doesn't model {names} in {self.call.method} {self.call.path}."
            raise self.fake.unanswerable(self.call, message)
        return asked

    def item(self, kind: type[Issue] = Issue) -> Any:
        """The issue or pull the route's first group numbers, if it is one of ``kind``."""

        found = self.repository.issues.get(int(self.groups[0]))
        return found if isinstance(found, kind) else None

    def page(
        self,
        items: list[Any],
        key: str | None = None,
        extra: Mapping[str, Any] | None = None,
        *,
        render: Callable[[Any], Any] | None = None,
    ) -> ConnectionResponse:
        return self.fake._page(self.call, self.repository, items, key, extra, render=render)


def _not_found() -> ConnectionResponse:
    return _error(404, "Not Found")


def _list_pulls(r: _Served) -> ConnectionResponse:
    query = r.filters("state", "base", "head", "sort", "direction")
    state = query.get("state", "open")
    owner = r.repository.full_name.split("/")[0].lower()
    head = query.get("head")
    if head is not None and ":" not in head:
        raise r.fake.unanswerable(r.call, "FakeGitHub filters pulls by head as owner:branch.")
    pulls = [
        pull
        for pull in r.repository.pulls
        if state in ("all", pull.state)
        and query.get("base", pull.base) == pull.base
        and (
            head is None
            or head.lower().partition(":")[0]
            == (pull.head_repository or owner).split("/")[0].lower()
        )
        and (head is None or head.partition(":")[2] == pull.head_ref)
    ]
    found = _sorted(r, pulls, pulls=True)
    return r.page([_pull_body(r.repository, pull, full=False) for pull in found])


def _get_pull(r: _Served) -> ConnectionResponse:
    pull = r.item(PullRequest)
    return _not_found() if pull is None else reply(200, _pull_body(r.repository, pull, full=True))


def _edit_pull(r: _Served) -> ConnectionResponse:
    """``PATCH`` a pull: its title, body, state and base, which must be a branch."""

    pull = r.item(PullRequest)
    if pull is None:
        return _not_found()
    change = r.asked("title", "body", "state", "base")
    if change.get("state", pull.state) not in ("open", "closed") or (
        pull.merged and change.get("state") == "open"
    ):
        return _invalid("PullRequest", "state", "invalid")
    if "base" in change and _branch_sha(r.repository, change["base"]) is None:
        return _invalid("PullRequest", "base", "invalid")
    pull.title = change.get("title", pull.title)
    pull.body = change.get("body", pull.body)
    _keep_head(r.repository, pull)
    pull.state = change.get("state", pull.state)

    if change.get("base", pull.base) != pull.base:
        pull.base, pull.base_sha = change["base"], ""
    pull.updated_at = r.fake.clock()
    return reply(200, _pull_body(r.repository, pull, full=True))


def _custom(resource: str, message: str) -> ConnectionResponse:
    errors = [{"resource": resource, "code": "custom", "message": message}]
    return _error(422, "Validation Failed", errors=errors)


def _create_pull(r: _Served) -> ConnectionResponse:
    """Open a pull of a branch of the repository (``head``, or ``owner:head``) into ``base``,
    by the fake's login. As GitHub does, it refuses an unknown branch, a head with an open pull
    into ``base`` already, one with no commits ahead of it, and one with no history in common
    with it (each 422). Pulls from a fork aren't modelled."""

    asked = r.asked("title", "head", "base", "body", "draft")
    for required in ("head", "base", "title"):
        if not isinstance(asked.get(required), str) or not asked[required]:
            return _unsupplied(required)
    owner = r.repository.full_name.split("/")[0]
    head_owner, _, head = asked["head"].rpartition(":")
    if head_owner and head_owner.casefold() != owner.casefold():
        raise r.fake.unanswerable(r.call, "FakeGitHub doesn't open pulls from a fork.")
    base = asked["base"]
    for name, branch in (("head", head), ("base", base)):
        if _branch_sha(r.repository, branch) is None:
            return _invalid("PullRequest", name, "invalid")
    if any(
        pull.state == "open"
        and pull.head_repository is None
        and (pull.head_ref, pull.base) == (head, base)
        for pull in r.repository.pulls
    ):
        return _custom("PullRequest", f"A pull request already exists for {owner}:{head}.")
    counts = _counts(r.repository, base, head)
    if counts is None:
        return _custom("PullRequest", f"The {head} branch has no history in common with {base}")
    if counts[1] == 0:
        return _custom("PullRequest", f"No commits between {base} and {head}")
    pull = r.fake.add_pull(
        r.repository.full_name,
        title=asked["title"],
        body=asked.get("body") or "",
        head_ref=head,
        head_sha=_branch_sha(r.repository, head),
        base=base,
        draft=bool(asked.get("draft", False)),
        author=r.fake.login,
        behind_by=counts[0],
        ahead_by=counts[1],
    )
    return reply(201, _pull_body(r.repository, pull, full=True))


def _pull_files(r: _Served) -> ConnectionResponse:
    pull = r.item(PullRequest)
    if pull is None:
        return _not_found()
    r.filters()
    return r.page([_file_body(changed) for changed in _pull_changes(r, pull)])


def _pull_changes(r: _Served, pull: PullRequest) -> list[ChangedFile]:
    """A pull's files: those the test gave; else what its head's tree changes since its merge
    base with its base branch's head, the base a merge lands on (``_land``), none without one.
    A ``base_sha`` other than that head is refused: the fake diffs and merges against the
    base branch only; so is a fork's pull, whose history the fake doesn't model."""

    if pull.files:
        return pull.files
    if pull.head_repository is not None:
        raise r.fake.unanswerable(
            r.call, "FakeGitHub doesn't model a fork's history; give the fork's pull its files."
        )
    base = _branch_sha(r.repository, pull.base)
    if pull.base_sha and pull.base_sha != base:
        raise r.fake.unanswerable(
            r.call,
            f"FakeGitHub diffs and merges a pull against its base branch's head; give branch "
            f"{pull.base} the commit {pull.base_sha} with add_branch instead of base_sha.",
        )
    if base is None:
        return []
    head = _head(r.repository, pull)
    since = _merge_base(r.repository, _ancestry(r.repository, base), _ancestry(r.repository, head))
    return [] if since is None else _changed_files(r.repository, since, head)


def _edit_issue(r: _Served) -> ConnectionResponse:
    """``PATCH`` an issue: its title, body, state and labels."""

    issue = r.item()
    if issue is None:
        return _not_found()
    change = r.asked("title", "body", "state", "state_reason", "labels")
    state = change.get("state", issue.state)
    if state not in ("open", "closed"):
        return _invalid("Issue", "state", "invalid")
    issue.title = change.get("title", issue.title)
    issue.body = change.get("body", issue.body)
    reopened = issue.state == "closed" and state == "open"
    if isinstance(issue, PullRequest):
        _keep_head(r.repository, issue)
    issue.state = state
    issue.state_reason = change.get("state_reason", "reopened" if reopened else issue.state_reason)
    _relabel(r, issue, list(dict.fromkeys(change.get("labels", issue.labels))))
    issue.updated_at = r.fake.clock()
    return reply(200, _issue_body(r.fake, r.repository, issue))


def _merge(r: _Served) -> ConnectionResponse:
    """Merge a pull at ``sha``. As checked against GitHub: a draft is refused first, then a
    closed pull, then one with conflicts (each 405, with GitHub's text), and only then a stale
    ``sha`` (409); a merge while ``mergeable`` still reads null is accepted.

    A pull that is behind under ``requires_up_to_date`` is refused with 405 too, after the
    conflicts and before the ``sha``, as GitHub refuses every merge it can't make before it
    compares the head; that text and that place in the order are unverified against GitHub,
    whose documentation gives only the 405."""

    pull = r.item(PullRequest)
    if pull is None:
        return _not_found()
    asked = r.asked("sha", "merge_method", "commit_title", "commit_message")
    sha = asked.get("sha")
    method = asked.get("merge_method", "merge")
    if method not in _MERGE_METHODS:
        return _invalid("PullRequest", "merge_method", "invalid")
    if pull.draft:
        return _error(405, "Pull Request is still a draft")
    if pull.state != "open":
        return _error(405, "Pull Request is not mergeable")
    if not pull.mergeable:
        return _error(405, "Pull Request has merge conflicts")
    if _pull_counts(r.repository, pull)[0] > 0 and pull.requires_up_to_date:
        return _error(405, "Head branch is out of date. Review and try the merge again.")
    if sha is not None and sha != _head(r.repository, pull):
        return _error(409, "Head branch was modified. Review and try the merge again.")
    given, pull.files = list(pull.files), _pull_changes(r, pull)
    _keep_head(r.repository, pull)
    pull.merge_commit_sha = hashlib.sha1(f"merge {pull.head_sha}".encode()).hexdigest()
    pull.state, pull.merged, pull.merged_by = "closed", True, r.fake.login
    pull.merge_method = method
    pull.merged_at = pull.updated_at = r.fake.clock()
    _land(r, pull, asked, given)
    merged = {"sha": pull.merge_commit_sha, "merged": True}
    return reply(200, {**merged, "message": "Pull Request successfully merged"})


def _land(
    r: _Served, pull: PullRequest, asked: Mapping[str, Any], given: list[ChangedFile]
) -> None:
    """The merge's commit, with the title and message asked for, on top of the base branch:
    its parent is the base's old head, and a merge's second parent is the pull's head, which
    brings the head's commits into the base's history. Without them, a squash's or rebase's
    title is ``"<pull title> (#N)"`` and a merge's ``"Merge pull request #N from
    <owner>/<branch>"`` with the pull's title as its message, as GitHub's defaults; GitHub's
    settings can make them otherwise. A rebase lands as this one commit, not one per commit of
    the head. A merge commit is authored by the login that merged, a squash or rebase by the
    pull's author; GitHub commits each. Its files are those the test ``given`` the pull, else
    what it changes on the base (``_merged_tree``)."""

    head_owner = (pull.head_repository or r.repository.full_name).split("/")[0]
    if pull.merge_method == "merge":
        title = f"Merge pull request #{pull.number} from {head_owner}/{pull.head_ref}"
        message = pull.title
    else:
        title, message = f"{pull.title} (#{pull.number})", pull.body
    title = asked.get("commit_title", title)
    message = asked.get("commit_message", message)
    old_head = _branch_sha(r.repository, pull.base)
    parents = [old_head] if old_head is not None else []
    if pull.base not in r.repository.branches:
        # A base the test gave no commits starts at the head it read at: that of the pull
        # heading it, else a made-up one.
        _put_branch(
            r.repository,
            Branch(pull.base, _implicit_history(r.repository, pull.base) or [*parents]),
        )
    author = pull.author
    tree = _merged_tree(r.repository, old_head, pull.head_sha)
    if pull.merge_method == "merge":
        parents.append(pull.head_sha)
        author = r.fake.login
    r.fake.add_commit(
        r.repository.full_name,
        pull.merge_commit_sha,
        branch=pull.base,
        message=f"{title}\n\n{message}" if message else title,
        author=author,
        author_email=f"{author}@users.noreply.github.com",
        committer=_GITHUB_COMMITTER[0],
        committer_email=_GITHUB_COMMITTER[1],
        author_login=author,
        committer_login=_GITHUB_COMMITTER_LOGIN,
        parents=parents,
        files=given,
        tree=tree,
    )


def _merged_tree(repository: Repository, base: str | None, head: str) -> str:
    """The tree a merge of ``head`` into ``base`` lands: the base's files now with each path the
    head changed since their merge base set to the head's (a path the base already has so is
    unchanged) or removed. Where both sides changed a path the head's side wins, as the pull's
    ``mergeable`` already says whether they conflict. The head's own with no base, and the
    base's own when they have no merge base."""

    if base is None:
        return _tree_of(repository, head)
    since = _merge_base(repository, _ancestry(repository, base), _ancestry(repository, head))
    merged = dict(_entries(repository, base))
    after = _entries(repository, head)
    for changed in [] if since is None else _changed_files(repository, since, head):
        if changed.status == "removed":
            merged.pop(changed.filename, None)
        else:
            merged[changed.filename] = after[changed.filename]
    return _store_tree(repository, merged)


def _update_branch(r: _Served) -> ConnectionResponse:
    """GitHub accepts the update (202) and merges the base in later: the head is unchanged when
    the next read comes, until ``finish_update`` plays GitHub's part. As checked against GitHub, a stale ``expected_head_sha`` is refused first
    (422), then a closed pull or one with conflicts (422), then one that isn't behind (422),
    each with GitHub's text."""

    pull = r.item(PullRequest)
    if pull is None:
        return _not_found()
    expected = r.asked("expected_head_sha").get("expected_head_sha")
    if expected is not None and expected != _head(r.repository, pull):
        return _error(422, "expected head sha didn\u2019t match current head ref.")
    if pull.state != "open" or not pull.mergeable:
        return _error(422, "merge conflict between base and head")
    if _pull_counts(r.repository, pull)[0] == 0:
        return _error(422, "There are no new commits on the base branch.")
    url = f"{API_URL}/repos/{r.repository.full_name}/pulls/{pull.number}"
    return reply(202, {"message": "Updating pull request branch.", "url": url})


def _review_body(repository: Repository, pull: PullRequest, review: Review) -> dict[str, Any]:
    return {
        "id": review.id,
        "user": _user(review.author),
        "state": review.state,
        "body": review.body,
        "commit_id": review.commit_id,
        "submitted_at": _iso(review.submitted_at),
        "html_url": f"{_html(repository, 'pull', pull.number)}#pullrequestreview-{review.id}",
        "pull_request_url": f"{API_URL}/repos/{repository.full_name}/pulls/{pull.number}",
    }


def _review_comment_body(
    repository: Repository, pull: PullRequest, thread: ReviewThread, comment: ReviewThreadComment
) -> dict[str, Any]:
    body = {
        "id": comment.id,
        "pull_request_review_id": comment.review_id,
        "user": _user(comment.author),
        "body": comment.body,
        "path": thread.path,
        "line": None if thread.outdated else thread.line,
        "original_line": thread.original_line,
        "side": thread.side,
        "start_line": None if thread.outdated else thread.start_line,
        "start_side": thread.start_side,
        "commit_id": comment.commit_id,
        "created_at": _iso(comment.created_at),
        "updated_at": _iso(comment.updated_at),
        "html_url": f"{_html(repository, 'pull', pull.number)}#discussion_r{comment.id}",
        "pull_request_url": f"{API_URL}/repos/{repository.full_name}/pulls/{pull.number}",
    }
    if comment is not thread.comments[0]:
        body["in_reply_to_id"] = thread.comments[0].id
    return body


def _list_reviews(r: _Served) -> ConnectionResponse:
    pull = r.item(PullRequest)
    if pull is None:
        return _not_found()
    r.filters()
    reviews = [
        _review_body(r.repository, pull, review)
        for review in pull.reviews
        if r.fake.listed(review.submitted_at)
    ]
    return r.page(reviews)


def _get_review(r: _Served) -> ConnectionResponse:
    pull = r.item(PullRequest)
    review = _review_of(pull, int(r.groups[1]))
    if pull is None or review is None:
        return _not_found()
    return reply(200, _review_body(r.repository, pull, review))


def _review_of(pull: PullRequest | None, wanted: int) -> Review | None:
    reviews = [] if pull is None else pull.reviews
    return next((review for review in reviews if review.id == wanted), None)


def _list_comments_of_review(r: _Served) -> ConnectionResponse:
    """A review's comments, oldest first: those it was submitted with, or a reply's."""

    pull = r.item(PullRequest)
    review = _review_of(pull, int(r.groups[1]))
    if pull is None or review is None:
        return _not_found()
    r.filters()
    return r.page(
        [
            _review_comment_body(r.repository, pull, thread, comment)
            for thread, comment in _thread_comments(pull)
            if comment.review_id == review.id
        ]
    )


def _thread_comments(pull: PullRequest) -> list[tuple[ReviewThread, ReviewThreadComment]]:
    """Every submitted comment of a pull's review threads, oldest first; a pending one is seen
    by its author alone, whom the fake doesn't tell apart, so by no one."""

    found = [
        (thread, comment)
        for thread in pull.review_threads
        for comment in thread.comments
        if not comment.pending
    ]
    return sorted(found, key=lambda item: (_second(item[1].created_at), item[1].id))


def _list_review_comments(r: _Served) -> ConnectionResponse:
    """The comments of a pull's review threads, oldest first; a pending one isn't listed."""

    pull = r.item(PullRequest)
    if pull is None:
        return _not_found()
    r.filters()
    return r.page(
        [
            _review_comment_body(r.repository, pull, thread, comment)
            for thread, comment in _thread_comments(pull)
            if r.fake.listed(comment.created_at)
        ]
    )


def _get_review_comment(r: _Served) -> ConnectionResponse:
    wanted = int(r.groups[0])
    for pull in r.repository.pulls:
        for thread, comment in _thread_comments(pull):
            if comment.id == wanted:
                return reply(200, _review_comment_body(r.repository, pull, thread, comment))
    return _not_found()


def _unresolved(error: str) -> ConnectionResponse:
    """The reviews endpoint's refusal of a review it can't take, as remembered of GitHub and
    not checked against it: rely on the status, not the text."""

    return _error(422, "Unprocessable Entity", errors=[error])


def _pending_review(r: _Served, pull: PullRequest) -> bool:
    login = r.fake.login.casefold()
    return any(
        review.state == _PENDING_REVIEW and review.author.casefold() == login
        for review in pull.reviews
    )


def _create_review(r: _Served) -> ConnectionResponse:
    """Submit a review of the pull, with a thread for each of its ``comments``, all or none:
    everything is checked before anything changes, as GitHub creates a review whole. A comment
    is placed by ``line`` (and ``side``, ``start_line``, ``start_side``) against the patch of
    its file among the pull's files, which a test gives with ``ChangedFile.patch``. Refused
    with 422 (``_unresolved``): an event other than the three, approving or asking changes of
    one's own pull, no body and no comments for anything but an approval, a commit the fake
    doesn't know (one it knows outside the pull is taken), a path the pull doesn't change, a
    line outside its side's hunks, a range across hunks or ending before it starts on its side,
    and a review while the login has one pending.

    Not modelled, so ``NotImplementedError``: a pending review (no ``event``), a comment's
    ``position``, a comment on a file without a patch, and comments on a commit other than the
    pull's head (a review of an older commit without comments is taken). Every review the test
    added is listed and read, a pending one of another login's too, which GitHub shows its
    author alone."""

    pull = r.item(PullRequest)
    if pull is None:
        return _not_found()
    asked = r.asked("commit_id", "body", "event", "comments")
    event = asked.get("event")
    if event is None:
        raise r.fake.unanswerable(
            r.call, "FakeGitHub doesn't model pending reviews; submit one with an event."
        )
    body = asked.get("body") or ""
    comments = asked.get("comments") or []
    if event not in _SUBMITTED_AS:
        return _unresolved(f"Event {event} is not one of {', '.join(sorted(_SUBMITTED_AS))}")
    if event != "COMMENT" and pull.author.casefold() == r.fake.login.casefold():
        verb = "approve" if event == "APPROVE" else "request changes on"
        return _unresolved(f"Can not {verb} your own pull request")
    if event != "APPROVE" and not body.strip() and not comments:
        return _unresolved(f"Body is required when submitting a {event} review")
    if _pending_review(r, pull):
        return _unresolved("User can only have one pending review per pull request")
    head = _head(r.repository, pull)
    commit = asked.get("commit_id") or head
    if commit != head and not _known_commit(r.repository, commit):
        return _unresolved("Commit could not be resolved")
    if commit != head and comments:
        raise r.fake.unanswerable(
            r.call, "FakeGitHub places a review's comments on the pull's head only."
        )
    changed = {item.filename: item for item in _pull_changes(r, pull)} if comments else {}
    threads = []
    for comment in comments:
        placed = _placed(r, changed, comment)
        if isinstance(placed, ConnectionResponse):
            return placed
        threads.append(placed)
    login, repository = r.fake.login, r.repository.full_name
    review = r.fake.add_review(
        repository, pull.number, login, state=_SUBMITTED_AS[event], body=body, commit_id=commit
    )
    for comment, place in zip(comments, threads, strict=True):
        thread = r.fake.add_review_thread(
            repository, pull.number, comment["path"], comment["body"], author=login, **place
        )
        thread.comments[0].review_id = review.id
    return reply(200, _review_body(r.repository, pull, review))


def _placed(
    r: _Served, changed: Mapping[str, ChangedFile], comment: Any
) -> dict[str, Any] | ConnectionResponse:
    """Where a review's ``comment`` goes on the diff, as a thread's settings; GitHub's refusal
    when it can't go there."""

    if not isinstance(comment, dict):
        return _unresolved("A review comment is an object")
    if "position" in comment:
        raise r.fake.unanswerable(
            r.call, "FakeGitHub doesn't model a review comment's position; give its line."
        )
    unknown = set(comment) - _REVIEW_COMMENT_FIELDS
    if unknown:
        names = ", ".join(sorted(unknown))
        raise r.fake.unanswerable(r.call, f"FakeGitHub doesn't model {names} in a review comment.")
    line, start = comment.get("line"), comment.get("start_line")
    side = comment.get("side", "RIGHT")
    start_side = comment.get("start_side", side) if start is not None else None
    if not comment.get("body") or type(line) is not int:
        return _unresolved("A review comment has a body and a line")
    if side not in _SIDES or start_side not in (*_SIDES, None):
        return _unresolved("Side must be LEFT or RIGHT")
    found = changed.get(comment.get("path") or "")
    if found is None:
        return _unresolved("Path could not be resolved")
    if found.patch is None:
        raise r.fake.unanswerable(
            r.call, f"FakeGitHub places no comment on {found.filename}, which has no patch."
        )
    hunk = _hunk_of(found.patch, side, line)
    if hunk is None:
        return _unresolved("Line could not be resolved")
    if start is None and "start_side" in comment:
        return _unresolved("Start side needs a start line")
    if start is not None and (
        type(start) is not int
        or (start_side == side and start >= line)
        or _hunk_of(found.patch, start_side or side, start) != hunk
    ):
        return _unresolved("Start line could not be resolved")
    return {"line": line, "side": side, "start_line": start, "start_side": start_side}


def _hunk_of(patch: str, side: str, line: int) -> int | None:
    """Which hunk of ``patch`` shows ``line`` on ``side`` (``LEFT`` the old file's lines,
    ``RIGHT`` the new's); None when none does."""

    for index, hunk in enumerate(_HUNK.finditer(patch)):
        start, count = hunk.group(1, 2) if side == "LEFT" else hunk.group(3, 4)
        if int(start) <= line < int(start) + (1 if count is None else int(count)):
            return index
    return None


def _reply_in_thread(r: _Served) -> ConnectionResponse:
    """Reply in the review thread whose first comment the route names, in a review GitHub
    makes for the reply (``COMMENTED``, with no body). A reply while the login has a review
    pending is refused 422, a refusal not checked against GitHub: it may instead keep the reply
    in that draft. A reply to a reply isn't modelled: GitHub documents replies to a thread's
    first comment only."""

    pull = r.item(PullRequest)
    if pull is None:
        return _not_found()
    body = r.asked("body").get("body")
    if not body:
        return _invalid("PullRequestReviewComment", "body")
    wanted = int(r.groups[1])
    found = next(
        ((thread, comment) for thread, comment in _thread_comments(pull) if comment.id == wanted),
        None,
    )
    if found is None:
        return _not_found()
    thread, comment = found
    if comment is not thread.comments[0]:
        raise r.fake.unanswerable(
            r.call, "FakeGitHub doesn't model a reply to a reply; reply to the thread's first."
        )
    if _pending_review(r, pull):
        return _unresolved("User can only have one pending review per pull request")
    login, repository = r.fake.login, r.repository.full_name
    review = r.fake.add_review(repository, pull.number, login, state="COMMENTED", body="")
    added = r.fake.add_thread_comment(
        repository, pull.number, thread, body, author=login, review_id=review.id
    )
    return reply(201, _review_comment_body(r.repository, pull, thread, added))


def _request_reviewers(r: _Served) -> ConnectionResponse:
    """Ask users and teams for a review, answering the pull; each is asked once. GitHub refuses
    the pull's author (422)."""

    pull = r.item(PullRequest)
    if pull is None:
        return _not_found()
    asked = r.asked("reviewers", "team_reviewers")
    for requested, names in (
        (pull.requested_reviewers, asked.get("reviewers", [])),
        (pull.requested_teams, asked.get("team_reviewers", [])),
    ):
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            return _error(422, "Invalid request.")
        if requested is pull.requested_reviewers and pull.author in names:
            return _error(422, "Review cannot be requested from pull request author.")
        requested.extend(name for name in dict.fromkeys(names) if name not in requested)
    return reply(201, _pull_body(r.repository, pull, full=False))


def _ref_target(repository: Repository, qualified: str) -> str | None:
    """The commit GraphQL's ``ref(qualifiedName:)`` names: a branch's (``_branch_sha``);
    anything else, ``refs/pull/N/head`` included, is ``None``."""

    if not qualified.startswith("refs/heads/"):
        return None
    return _branch_sha(repository, qualified.removeprefix("refs/heads/"))


def _head(repository: Repository, pull: PullRequest) -> str:
    """A pull's head as GitHub reads it: an open pull of a branch of its own repository, while
    the test gives that branch commits, is at the branch's newest commit; otherwise at
    ``head_sha``."""

    if (
        pull.state == "open"
        and pull.head_repository is None
        and pull.head_ref not in repository.deleted_branches
    ):
        branch = repository.branches.get(pull.head_ref)
        if branch is not None and branch.commits:
            return branch.commits[0]
    return pull.head_sha


def _implicit_history(repository: Repository, name: str) -> list[str]:
    """The history a branch the test gave no commits starts with when it is first moved: the
    head of the open pull of the repository's own that heads it, which its reads already
    answered, stored as it reads (``_placeholder``) when the test gave it no place in the
    history; none when no such pull heads it."""

    pull = _heading_pull(repository, name)
    if pull is None:
        return []
    if not _modelled(repository, pull.head_sha):
        repository.commits[pull.head_sha] = _placeholder(repository, pull.head_sha)
    return [pull.head_sha]


def _heading_pull(repository: Repository, name: str) -> PullRequest | None:
    """The open pull of the repository's own that branch ``name`` heads, while not deleted."""

    if name in repository.deleted_branches:
        return None
    return next(
        (
            pull
            for pull in repository.pulls
            if pull.state == "open" and pull.head_repository is None and pull.head_ref == name
        ),
        None,
    )


def _keep_head(repository: Repository, pull: PullRequest) -> None:
    """Keep the head a pull has now in ``head_sha``, before it closes or merges or its branch
    is deleted, so its branch moving on no longer moves it."""

    pull.head_sha = _head(repository, pull)


def _branch_sha(repository: Repository, name: str) -> str | None:
    """The commit a branch is at: its newest commit; a pull's head branch at the pull's head
    (its open pull's, when one is); the default branch or a pull's base, given no commits, at a
    commit of its own. None for no such branch, or one deleted."""

    if name in repository.deleted_branches:
        return None
    branch = repository.branches.get(name)
    if branch is not None and branch.commits:
        return branch.commits[0]
    pull = _heading_pull(repository, name) or next(
        (
            pull
            for pull in repository.pulls
            if pull.head_ref == name and pull.head_repository is None
        ),
        None,
    )
    if pull is not None:
        return _head(repository, pull)
    if (
        branch is not None
        or name == repository.default_branch
        or any(pull.base == name for pull in repository.pulls)
    ):
        return _made_up_head(repository, name)
    return None


def _made_up_head(repository: Repository, name: str) -> str:
    """The commit a branch the test gave no commits reads at."""

    return hashlib.sha1(f"{repository.full_name}@{name}".encode()).hexdigest()


def _made_up_pull_head(repository: Repository, number: int) -> str:
    """The head of pull ``number`` when the test gave it none and its branch no commits."""

    return hashlib.sha1(f"{repository.full_name}#{number}".encode()).hexdigest()


def _put_branch(repository: Repository, branch: Branch) -> Branch:
    """Put ``branch`` in the repository and record its list of commits (``_record_branches``)."""

    repository.branches[branch.name] = branch
    _record_branches(repository)
    return branch


def _record_branches(repository: Repository) -> None:
    """Record each branch's list of commits, its first-parent history, in
    ``first_parents``: a commit's first parent is the next commit there. The default branch's
    list is recorded last, so it wins where two lists disagree."""

    for branch in sorted(
        repository.branches.values(), key=lambda found: found.name == repository.default_branch
    ):
        repository.first_parents.update(itertools.pairwise(branch.commits))
        for sha in branch.commits[-1:]:
            repository.first_parents.setdefault(sha, None)


def _parents(repository: Repository, sha: str) -> list[str]:
    """A commit's parents: its own, with the first parent a branch's list gave it
    (``first_parents``) in place of its own first; none for one the test didn't add."""

    commit = repository.commits.get(sha)
    own = commit.parents if commit is not None else []
    first = repository.first_parents.get(sha)
    if first is not None:
        own = [first, *own[1:]]
    return list(dict.fromkeys(own))


def _ancestry(repository: Repository, sha: str) -> dict[str, list[str]]:
    """``sha`` and every commit reachable from it by its parents, each with those of its
    parents the fake knows (``_advertised``): a parent it knows nothing else of, such as a
    placeholder, ends the history there, as a commit GitHub doesn't have can't be listed."""

    named = _advertised(repository)
    graph: dict[str, list[str]] = {}
    todo = [sha]
    while todo:
        current = todo.pop()
        if current not in graph:
            graph[current] = [parent for parent in _parents(repository, current) if parent in named]
            todo.extend(graph[current])
    return graph


def _dated(repository: Repository, sha: str) -> datetime:
    commit = repository.commits.get(sha)
    return commit.committed_at if commit is not None else _UNDATED


def _log(repository: Repository, graph: Mapping[str, list[str]], sha: str) -> list[str]:
    """``graph``'s commits from ``sha``, newest first as ``git log`` lists them: none before a
    commit it is a parent of, and of those that may come next the newest by commit date, the
    last parent of the latest commit when dates tie."""

    waiting: dict[str, int] = {}
    for parents in graph.values():
        for parent in parents:
            waiting[parent] = waiting.get(parent, 0) + 1
    ready, order = [sha], []
    while ready:
        at = max(range(len(ready)), key=lambda index: (_dated(repository, ready[index]), index))
        current = ready.pop(at)
        order.append(current)
        for parent in graph[current]:
            waiting[parent] -= 1
            if not waiting[parent]:
                ready.append(parent)
    return order


def _modelled(repository: Repository, sha: str) -> bool:
    """Whether the test gave ``sha``'s place in the history: a stored commit, one on a
    branch's list of commits now or before (``_listed``), or a stored commit's parent."""

    return (
        sha in repository.commits
        or sha in _listed(repository)
        or (
            any(sha in commit.parents for commit in repository.commits.values())
            and _known_commit(repository, sha)
        )
    )


def _listed(repository: Repository) -> set[str]:
    """Every commit on a branch's list of commits, or on one a deleted branch had."""

    return {
        *(sha for branch in repository.branches.values() for sha in branch.commits),
        *repository.first_parents,
    }


def _advertised(repository: Repository) -> set[str]:
    """Every commit the fake names: stored ones, listed ones (``_listed``), each branch's head
    (``_branch_sha``, the made-up heads included), a pull's head, base and merge, a tag's, and
    those a check, workflow run or status is on."""

    names = {
        repository.default_branch,
        *repository.branches,
        *(pull.base for pull in repository.pulls),
        *(pull.head_ref for pull in repository.pulls if pull.head_repository is None),
    }
    return {
        *repository.commits,
        *_listed(repository),
        *(_branch_sha(repository, name) or "" for name in names),
        *(sha for pull in repository.pulls for sha in (_head(repository, pull), pull.base_sha)),
        *(pull.merge_commit_sha or "" for pull in repository.pulls),
        *(tag.sha for tag in repository.tags),
        *(check.head_sha for check in repository.check_runs),
        *(run.head_sha for run in repository.workflow_runs),
        *(status.sha for status in repository.statuses),
    } - {""}


def _known_commit(repository: Repository, sha: str) -> bool:
    """Whether the fake knows a commit ``sha``: one it names (``_advertised``)."""

    return bool(sha) and sha in _advertised(repository)


def _resolve(repository: Repository, ref: str) -> str | None:
    """The commit ``ref`` names, the same on every route: a known commit's sha is that commit,
    even one the test gave no place in the history; else a branch's head or a tag's commit."""

    if _known_commit(repository, ref):
        return ref
    sha = _branch_sha(repository, ref)
    if sha is None:
        sha = next((tag.sha for tag in repository.tags if tag.name == ref), None)
    return sha


def _divergence(
    repository: Repository, base: str, head: str
) -> tuple[dict[str, list[str]], dict[str, list[str]]] | None:
    """The ancestries of the commits ``base`` and ``head`` name, when the test gave both their
    place in the history; else ``None``, and the counts are the pull's (``_counts``)."""

    older, newer = _resolve(repository, base), _resolve(repository, head)
    if older is None or newer is None:
        return None
    if not (_modelled(repository, older) and _modelled(repository, newer)):
        return None
    return _ancestry(repository, older), _ancestry(repository, newer)


def _merge_base(
    repository: Repository, base: Mapping[str, list[str]], head: Mapping[str, list[str]]
) -> str | None:
    """The best common ancestor, as ``git merge-base`` picks it: of the common ancestors that
    no other common ancestor descends from, the newest by commit date (then the greatest sha,
    so a criss-cross merge picks the same one whichever side is the base)."""

    common = base.keys() & head.keys()
    covered: set[str] = set()
    for sha in common:
        todo = list(head[sha])
        while todo:
            parent = todo.pop()
            if parent not in covered:
                covered.add(parent)
                todo.extend(head[parent])
    best = common - covered
    return max(best, key=lambda sha: (_dated(repository, sha), sha)) if best else None


def _counts(repository: Repository, base: str, head: str) -> tuple[int, int] | None:
    """How far ``head`` is behind and ahead of ``base``, the one count every route reports: from
    the histories when the test gave both their place in it (``None`` when they have no common
    ancestor); else the stored ``behind_by`` and ``ahead_by`` of the pull on ``base`` whose
    head is ``head`` (its sha or branch), ``None`` for none. A ref against itself is
    identical."""

    if base == head:
        return 0, 0
    histories = _divergence(repository, base, head)
    if histories is not None:
        older, newer = histories
        if _merge_base(repository, older, newer) is None:
            return None
        return len(older.keys() - newer.keys()), len(newer.keys() - older.keys())
    pull = next(
        (
            pull
            for pull in repository.pulls
            if pull.base == base and head in (_head(repository, pull), pull.head_ref)
        ),
        None,
    )
    return None if pull is None else (pull.behind_by, pull.ahead_by)


def _pull_counts(repository: Repository, pull: PullRequest) -> tuple[int, int]:
    """How far a pull's head is behind and ahead of its base branch, as its compare, its
    ``mergeable_state``, its merge and its update read it (``_counts``); its stored counts when
    the histories have no common ancestor."""

    return _counts(repository, pull.base, _head(repository, pull)) or (
        pull.behind_by,
        pull.ahead_by,
    )


def _ref_compare(repository: Repository, base: str, head: str) -> dict[str, int] | None:
    """GraphQL's compare of branch ``base`` with ``head`` (a commit, branch or pull request
    ref), counted as the REST compare (``_counts``). ``None`` for a pull request ref of no pull,
    a head of no pull on ``base`` outside the history, or histories with no common ancestor."""

    number = _PULL_REF.fullmatch(head)
    if number:
        pull = next((pull for pull in repository.pulls if pull.number == int(number[1])), None)
        if pull is None:
            return None
        head = _head(repository, pull)
    counts = _counts(repository, base, head.removeprefix("refs/heads/"))
    return None if counts is None else {"aheadBy": counts[1], "behindBy": counts[0]}


def _compare(r: _Served) -> ConnectionResponse:
    """``base...head`` as GitHub compares them, counted by ``_counts``: from the best common
    ancestor, the commits only the head reaches (oldest first, paged as GitHub pages them) and
    how many only the base reaches; 404 for histories with no common ancestor. A ref the test
    gave no place in the history, such as a pull's head of no branch, reads the pull's
    ``behind_by`` and ``ahead_by``, without commits."""

    base, head = r.groups
    r.filters()
    counts = _counts(r.repository, base, head)
    histories = _divergence(r.repository, base, head)
    if histories is None:
        if counts is None:
            return _not_found()
        return reply(200, _compared(*counts))
    older, newer = histories
    merge_base = _merge_base(r.repository, older, newer)
    if counts is None or merge_base is None:
        return _error(404, f"No common ancestor between {base} and {head}.")
    tip = _resolve(r.repository, head) or head
    commits = [sha for sha in reversed(_log(r.repository, newer, tip)) if sha not in older]
    about = {
        **_compared(*counts),
        "base_commit": _commit_body(r.repository, _resolve(r.repository, base) or base),
        "merge_base_commit": _commit_body(r.repository, merge_base),
    }
    return r.page([_commit_body(r.repository, sha) for sha in commits], "commits", about)


def _compared(behind: int, ahead: int) -> dict[str, Any]:
    status = {(False, False): "identical", (False, True): "ahead", (True, False): "behind"}
    return {
        "status": status.get((behind > 0, ahead > 0), "diverged"),
        "behind_by": behind,
        "ahead_by": ahead,
        "total_commits": ahead,
    }


def _git_commit_body(repository: Repository, sha: str) -> dict[str, Any]:
    """A commit as the Git Data API answers it, with its tree (``_tree_of``)."""

    listed = _commit_body(repository, sha)
    return {**listed["commit"], "sha": sha, "parents": listed["parents"]}


def _get_commit(r: _Served) -> ConnectionResponse:
    """A git commit the fake knows, by its sha, as ``_commit_body`` reads it."""

    sha = r.groups[0]
    if not _known_commit(r.repository, sha):
        return _not_found()
    return reply(200, _git_commit_body(r.repository, sha))


def _create_commit(r: _Served) -> ConnectionResponse:
    """A commit of a tree the fake has on parents it knows, as the Git Data API makes one: by
    the fake's login unless ``author`` says otherwise, committed by the author unless
    ``committer`` does, at the committer's ``date`` or now. Signatures aren't modelled."""

    asked = r.asked("message", "tree", "parents", "author", "committer")
    tree, parents = asked.get("tree"), asked.get("parents", [])
    for required, value in (("message", asked.get("message")), ("tree", tree)):
        if not isinstance(value, str):
            return _unsupplied(required)
    if not isinstance(parents, list):
        return _unrequestable(f"For 'properties/parents', {json.dumps(parents)} is not an array.")
    if tree not in r.repository.trees:
        return _error(422, "Tree SHA does not exist")
    if not all(isinstance(sha, str) and _known_commit(r.repository, sha) for sha in parents):
        return _error(422, "Parent SHA does not exist or is not a commit object")
    by = {"name": r.fake.login, "email": f"{r.fake.login}@users.noreply.github.com"}
    author = asked.get("author", by)
    committer = asked.get("committer", author)
    for role, person in (("author", author), ("committer", committer)):
        if not (
            isinstance(person, dict)
            and set(person) <= {"name", "email", "date"}
            and all(isinstance(person.get(key), str) for key in ("name", "email"))
        ):
            raise r.fake.unanswerable(r.call, f"FakeGitHub models a {role}'s name, email, date.")
    if author.get("date", committer.get("date")) != committer.get("date"):
        raise r.fake.unanswerable(r.call, "FakeGitHub dates a commit once: by its committer.")
    commit = r.fake.add_commit(
        r.repository.full_name,
        message=asked["message"],
        author=author["name"],
        author_email=author["email"],
        committer=committer["name"],
        committer_email=committer["email"],
        author_login=r.fake.login if author is by else None,
        committer_login=r.fake.login if committer is by else None,
        committed_at=_when(committer["date"]) if "date" in committer else r.fake.clock(),
        parents=list(parents),
        tree=tree,
    )
    return reply(201, _git_commit_body(r.repository, commit.sha))


def _list_checks(r: _Served) -> ConnectionResponse:
    query = r.filters("check_name", "status", "filter")
    sha = _resolve(r.repository, r.groups[0]) or r.groups[0]
    every = query.get("filter", "latest") == "all"
    checks = [
        _check_body(check)
        for check in r.repository.check_runs
        if check.head_sha == sha
        and (every or not check.superseded)
        and query.get("check_name", check.name) == check.name
        and query.get("status", check.status) == check.status
    ]
    return r.page(checks, "check_runs")


def _status_body(status: CommitStatus) -> dict[str, Any]:
    return {
        "id": status.id,
        "context": status.context,
        "state": status.state,
        "description": status.description,
        "target_url": status.target_url,
        "created_at": _iso(status.created_at),
        "updated_at": _iso(status.created_at),
    }


def _list_statuses(r: _Served) -> ConnectionResponse:
    """Every status posted on a commit, newest first: a context has one for each time."""

    r.filters()
    sha = _resolve(r.repository, r.groups[0]) or r.groups[0]
    posted = [status for status in r.repository.statuses if status.sha == sha]
    posted.sort(key=lambda status: (status.created_at, status.id), reverse=True)
    return r.page(posted, render=_status_body)


def _combined_status(r: _Served) -> ConnectionResponse:
    """A commit's combined status: the latest status of each context, newest first, and their
    state as GitHub documents it: ``failure`` when one is ``failure`` or ``error``, else
    ``pending`` when one is pending or there are none, else ``success``."""

    r.filters()
    sha = _resolve(r.repository, r.groups[0]) or r.groups[0]
    latest: dict[str, CommitStatus] = {}
    for status in sorted(r.repository.statuses, key=lambda status: (status.created_at, status.id)):
        if status.sha == sha:
            latest[status.context] = status
    states = {status.state for status in latest.values()}
    if states & {"failure", "error"}:
        state = "failure"
    elif not states or "pending" in states:
        state = "pending"
    else:
        state = "success"
    statuses = [
        _status_body(status)
        for status in sorted(
            latest.values(), key=lambda status: (status.created_at, status.id), reverse=True
        )
    ]
    return r.page(statuses, "statuses", {"state": state, "sha": sha})


def _list_runs(r: _Served) -> ConnectionResponse:
    query = r.filters("head_sha", "branch", "status", "event")
    runs = [
        _run_body(r.repository, run)
        for run in sorted(r.repository.workflow_runs, key=lambda run: (run.created_at, run.id))
        if query.get("head_sha", run.head_sha) == run.head_sha
        and query.get("branch", run.head_branch) == run.head_branch
        and query.get("event", run.event) == run.event
        and query.get("status", run.status) in (run.status, run.conclusion)
    ]
    return r.page(runs[::-1], "workflow_runs")


def _get_run(r: _Served) -> ConnectionResponse:
    run = next((run for run in r.repository.workflow_runs if run.id == int(r.groups[0])), None)
    return _not_found() if run is None else reply(200, _run_body(r.repository, run))


def _rerun(r: _Served) -> ConnectionResponse:
    """A rerun starts the run's next attempt: each job rerun gets a new check run, queued, and
    the one it replaces is listed only with ``filter=all``. ``finish_run`` completes it. A run
    still going, or a rerun of failed jobs when none failed, is refused with 403 and GitHub's
    text, as checked against GitHub."""

    run = next((run for run in r.repository.workflow_runs if run.id == int(r.groups[0])), None)
    if run is None:
        return _not_found()
    r.asked()
    if run.status != "completed":
        return _error(403, "This workflow is already running")
    failed_only = r.call.path.endswith("/rerun-failed-jobs")
    if failed_only and run.conclusion in _PASSED:
        return _error(403, "This workflow run cannot be retried")
    run.run_attempt += 1
    run.status, run.conclusion = "queued", None
    for check in list(r.repository.check_runs):
        if check.check_suite_id != run.check_suite_id or check.superseded:
            continue
        if failed_only and check.conclusion in _PASSED:
            continue
        again = replace(
            check,
            id=r.fake.new_id(),
            status="queued",
            conclusion=None,
            started_at=None,
            completed_at=None,
        )
        check.superseded = True
        r.repository.check_runs.append(again)
    return reply(201, {})


def _job_log(r: _Served) -> ConnectionResponse:
    """A log read answers 302 to a signed download, as GitHub's does, which the fake's
    ``download_transport`` serves."""

    if int(r.groups[0]) not in r.repository.logs:
        return _not_found()
    location = f"{LOG_URL}{r.repository.id}/{r.groups[0]}?sig=fake"
    return reply(302, None, {"location": location})


def _tarball(r: _Served) -> ConnectionResponse:
    """An archive read answers 302 to a signed download, as GitHub's does, which the fake's
    ``download_transport`` serves."""

    sha = _resolve(r.repository, r.groups[0])
    if sha is None:
        return _not_found()
    location = f"{ARCHIVE_URL}{r.repository.full_name}/legacy.tar.gz/{sha}?token=fake"
    return reply(302, None, {"location": location})


def _archive(repository: Repository, sha: str) -> bytes:
    """A commit's files as GitHub archives them: in one directory, with git's modes. What
    ``.gitattributes`` would leave out or change isn't modelled."""

    top = f"{repository.full_name.replace('/', '-')}-{sha[:7]}"
    entries = _entries(repository, sha)
    written = io.BytesIO()
    with tarfile.open(fileobj=written, mode="w:gz") as archive:
        for path in ("", *sorted(_directories(entries))):
            directory = tarfile.TarInfo(f"{top}/{path}".rstrip("/"))
            directory.type, directory.mode = tarfile.DIRTYPE, 0o775
            archive.addfile(directory)
        for path, (mode, blob) in sorted(entries.items()):
            content = repository.blobs[blob]
            file = tarfile.TarInfo(f"{top}/{path}")
            if mode == "120000":
                file.type, file.linkname = tarfile.SYMTYPE, content.decode()
                archive.addfile(file)
                continue
            file.size, file.mode = len(content), 0o775 if mode == "100755" else 0o664
            archive.addfile(file, io.BytesIO(content))
    return written.getvalue()


def _list_issues(r: _Served) -> ConnectionResponse:
    query = r.filters("state", "labels", "since", "creator", "sort", "direction")
    state = query.get("state", "open")
    wanted = [label for label in query.get("labels", "").split(",") if label]
    since = _when(query["since"]) if "since" in query else None
    issues = [
        issue
        for issue in r.repository.issues.values()
        if state in ("all", issue.state)
        and {label.casefold() for label in wanted} <= {label.casefold() for label in issue.labels}
        and query.get("creator", issue.author).casefold() == issue.author.casefold()
        and (since is None or _second(issue.updated_at or issue.created_at) >= _second(since))
        and r.fake.listed(issue.created_at)
    ]
    return r.page([_issue_body(r.fake, r.repository, issue) for issue in _sorted(r, issues)])


def _create_issue(r: _Served) -> ConnectionResponse:
    """File an issue. An assignee who can't be assigned fails the whole call with 422, as
    GitHub's does for a writer with push access (its docs' "silently dropped" is about a
    writer without it); only ``POST .../assignees`` leaves such a one out."""

    asked = r.asked("title", "body", "labels", "assignees")
    if not asked.get("title"):
        return _invalid("Issue", "title")
    assignees = asked.get("assignees", [])
    if any(not _assignable(r, [login]) for login in assignees):
        return _invalid("Issue", "assignees", "invalid")
    issue = r.fake.add_issue(
        r.repository.full_name,
        title=asked["title"],
        body=asked.get("body") or "",
        assignees=_assignable(r, assignees),
        author=r.fake.login,
    )
    _relabel(r, issue, list(dict.fromkeys(asked.get("labels", []))))
    return reply(201, _issue_body(r.fake, r.repository, issue))


def _assignees(r: _Served) -> ConnectionResponse:
    """Assign people to an issue (``POST``) or unassign them (``DELETE``). As GitHub documents,
    one who can't be assigned (here: anyone but a collaborator) is left out silently."""

    issue = r.item()
    if issue is None:
        return _not_found()
    asked = r.asked("assignees").get("assignees")
    if not isinstance(asked, list) or not all(isinstance(login, str) for login in asked):
        return _invalid("Issue", "assignees")
    if r.call.method == "DELETE":
        removed = {login.casefold() for login in asked}
        issue.assignees = [login for login in issue.assignees if login.casefold() not in removed]
    else:
        issue.assignees = list(dict.fromkeys(issue.assignees + _assignable(r, asked)))
    issue.updated_at = r.fake.clock()
    return reply(201 if r.call.method == "POST" else 200, _issue_body(r.fake, r.repository, issue))


def _assignable(r: _Served, logins: Iterable[str]) -> list[str]:
    """The logins that can be assigned an issue: the repository's collaborators, matched
    ignoring case and spelled as the collaborator's login, as GitHub answers them."""

    held = r.repository.permissions
    found = (_collaborator(r.repository, login) for login in logins)
    return list(dict.fromkeys(login for login in found if login and held[login] != "none"))


def _collaborator(repository: Repository, login: str) -> str | None:
    """The collaborator whose login is ``login``, ignoring case as GitHub does; None for
    anyone else."""

    wanted = login.casefold()
    return next((known for known in repository.permissions if known.casefold() == wanted), None)


def _relabel(r: _Served, issue: Issue, labels: list[str]) -> None:
    """Set an issue's labels, each spelled as the repository's label of that name (added if it
    has none, as GitHub adds it), recording a ``labeled`` or ``unlabeled`` event for each change,
    by the fake's login."""

    labels = r.fake._spelled(r.repository, labels)
    for name in labels:
        if name not in issue.labels:
            r.fake.add_event(
                r.repository.full_name, issue.number, "labeled", r.fake.login, label=name
            )
    for name in issue.labels:
        if name not in labels:
            r.fake.add_event(
                r.repository.full_name, issue.number, "unlabeled", r.fake.login, label=name
            )
    issue.labels = labels


def _events(r: _Served) -> ConnectionResponse:
    issue = r.item()
    if issue is None:
        return _not_found()
    r.filters()
    events = [
        {
            "id": event.id,
            "event": event.event,
            "actor": _user(event.actor),
            "created_at": _iso(event.created_at),
            **({"label": {"name": event.label}} if event.label is not None else {}),
        }
        for event in issue.events
    ]
    return r.page(events)


def _get_issue(r: _Served) -> ConnectionResponse:
    issue = r.item()
    return _not_found() if issue is None else reply(200, _issue_body(r.fake, r.repository, issue))


def _list_comments(r: _Served) -> ConnectionResponse:
    issue = r.item()
    if issue is None:
        return _not_found()
    query = r.filters("since")
    since = _when(query["since"]) if "since" in query else None
    comments = [
        _comment_body(r.repository, issue.number, comment)
        for comment in issue.comments
        if (since is None or _second(comment.updated_at) >= since)
        and r.fake.listed(comment.created_at)
    ]
    return r.page(comments)


def _list_repository_comments(r: _Served) -> ConnectionResponse:
    """Every issue's and pull request's comments in the repository, oldest first by default as
    GitHub answers them, or sorted by ``created`` or ``updated`` in a ``direction``."""

    query = r.filters("since", "sort", "direction")
    since = _when(query["since"]) if "since" in query else None
    key = query.get("sort", "created")
    if key not in ("created", "updated"):
        raise r.fake.unanswerable(r.call, f"FakeGitHub doesn't sort comments by {key}.")
    listed = sorted(
        (
            (_second(getattr(comment, f"{key}_at")), comment.id, number, comment)
            for number, issue in r.repository.issues.items()
            for comment in issue.comments
            if (since is None or _second(comment.updated_at) >= since)
            and r.fake.listed(comment.created_at)
        ),
        key=lambda found: found[:2],
        reverse="sort" in query and query.get("direction", "desc") == "desc",
    )
    return r.page([_comment_body(r.repository, number, comment) for *_, number, comment in listed])


def _create_comment(r: _Served) -> ConnectionResponse:
    issue = r.item()
    if issue is None:
        return _not_found()
    body = r.asked("body").get("body")
    if not body:
        return _invalid("IssueComment", "body")
    comment = r.fake.add_comment(r.repository.full_name, issue.number, body, author=r.fake.login)
    issue.updated_at = comment.created_at
    return reply(201, _comment_body(r.repository, issue.number, comment))


def _get_comment(r: _Served) -> ConnectionResponse:
    for issue in r.repository.issues.values():
        for comment in issue.comments:
            if comment.id == int(r.groups[0]):
                return reply(200, _comment_body(r.repository, issue.number, comment))
    return _not_found()


def _edit_comment(r: _Served) -> ConnectionResponse:
    for issue in r.repository.issues.values():
        for comment in issue.comments:
            if comment.id == int(r.groups[0]):
                body = r.asked("body").get("body")
                if not body:
                    return _invalid("IssueComment", "body")
                comment.body, comment.updated_at = body, r.fake.clock()
                return reply(200, _comment_body(r.repository, issue.number, comment))
    return _not_found()


def _labels(r: _Served) -> ConnectionResponse:
    """Add labels (``POST``), set them (``PUT``) or remove one (``DELETE .../labels/NAME``).
    A label list is ``{"labels": [...]}`` or the array itself, and an issue has each label
    once."""

    issue = r.item()
    if issue is None:
        return _not_found()
    if r.call.method == "DELETE":
        removed = r.groups[1].casefold()
        if removed not in {name.casefold() for name in issue.labels}:
            return _error(404, "Label does not exist")
        _relabel(r, issue, [name for name in issue.labels if name.casefold() != removed])
    else:
        given = r.call.json()
        asked = given if isinstance(given, list) else r.asked("labels").get("labels")
        if not isinstance(asked, list) or not all(isinstance(name, str) for name in asked):
            return _invalid("Label", "labels")
        kept = [] if r.call.method == "PUT" else issue.labels
        _relabel(r, issue, list(dict.fromkeys(kept + asked)))
    issue.updated_at = r.fake.clock()
    return reply(200, [_label_body(r.repository, name) for name in issue.labels])


def _list_labels(r: _Served) -> ConnectionResponse:
    r.filters()
    return r.page([_label_body(r.repository, label.name) for label in r.repository.labels.values()])


def _get_label(r: _Served) -> ConnectionResponse:
    label = r.repository.labels.get(r.groups[0].casefold())
    return _not_found() if label is None else reply(200, _label_body(r.repository, label.name))


def _create_label(r: _Served) -> ConnectionResponse:
    """A repository label; 422 ``already_exists`` for a name taken, ignoring case."""

    asked = r.asked("name", "color", "description")
    name = asked.get("name")
    if not isinstance(name, str) or not name:
        return _unsupplied("name")
    if name.casefold() in r.repository.labels:
        return _invalid("Label", "name", "already_exists")
    color = asked.get("color", _LABEL_COLOR)
    if not isinstance(color, str) or not _COLOR.fullmatch(color):
        return _invalid("Label", "color", "invalid")
    label = r.fake.add_label(
        r.repository.full_name,
        name,
        color=color,
        description=asked.get("description"),
    )
    return reply(201, _label_body(r.repository, label.name))


def _parent(fake: FakeGitHub, issue: Issue) -> tuple[Repository, Issue] | None:
    """The issue ``issue`` is a sub-issue of, with its repository: any of the owner's."""

    return next(
        (
            (repository, item)
            for repository in fake.repositories.values()
            for item in repository.issues.values()
            if issue.id in item.sub_issues
        ),
        None,
    )


def _unlinked(reason: str) -> ConnectionResponse:
    return _error(
        422, f"An error occurred while adding the sub-issue to the parent issue. {reason}"
    )


def _add_sub_issue(r: _Served) -> ConnectionResponse:
    """Link an issue, by its ``id``, under this one, answering the parent: one of any
    repository of the same owner, as GitHub's API takes it. GitHub's errors: 404 for no such
    issue (a pull request is none); 422 for a pull as the parent, the issue itself, one of
    another owner, one linked here already, one of its own ancestors, or one with another
    parent, unless ``replace_parent`` moves it here. The text of the refusal across owners is
    the fake's own: GitHub documents the rule, not its words."""

    parent = r.item()
    asked = r.asked("sub_issue_id", "replace_parent")
    wanted = asked.get("sub_issue_id")
    if parent is None:
        return _not_found()
    if "sub_issue_id" not in asked:
        return _unrequestable("Invalid input: object is missing required key: sub_issue_id.")
    if not isinstance(wanted, int) or isinstance(wanted, bool):
        return _unrequestable(
            f"Invalid property /sub_issue_id: `{json.dumps(wanted)}` is not of type `integer`."
        )
    found = _issue_of(r.fake, wanted)
    if found is None or isinstance(found[1], PullRequest):
        return _not_found()
    home, child = found
    if isinstance(parent, PullRequest):
        return _unlinked("Parent may only be an issue")
    if child is parent:
        return _unlinked("Sub issue cannot be the same as the parent issue")
    if _owner(home) != _owner(r.repository):
        return _unlinked("Sub issue must belong to the same repository owner as the parent issue")
    linked = _parent(r.fake, child)
    if linked is not None and linked[1] is parent:
        return _unlinked(
            "Issue may not contain duplicate sub-issues and Sub issue may only have one parent"
        )
    above = _parent(r.fake, parent)
    while above is not None and above[1] is not child:
        above = _parent(r.fake, above[1])
    if above is not None:
        return _unlinked("Sub issue may not create a circular dependency")
    if linked is not None:
        if not asked.get("replace_parent"):
            return _unlinked("Sub issue may only have one parent")
        linked[1].sub_issues.remove(child.id)
    parent.sub_issues.append(child.id)
    parent.updated_at = r.fake.clock()
    return reply(201, _issue_body(r.fake, r.repository, parent))


def _list_sub_issues(r: _Served) -> ConnectionResponse:
    parent = r.item()
    if parent is None:
        return _not_found()
    r.filters()
    children = _sub_issues(r.fake, parent)
    return r.page([_issue_body(r.fake, home, child) for home, child in children])


def _get_parent(r: _Served) -> ConnectionResponse:
    issue = r.item()
    if issue is None:
        return _not_found()
    parent = _parent(r.fake, issue)
    if parent is None:
        return _error(404, "No parent issue found")
    return reply(200, _issue_body(r.fake, *parent))


def _list_releases(r: _Served) -> ConnectionResponse:
    r.filters()
    releases = [
        {
            "id": release.id,
            "tag_name": release.tag_name,
            "name": release.name or release.tag_name,
            "draft": release.draft,
            "prerelease": release.prerelease,
            "published_at": _iso(release.published_at),
        }
        for release in sorted(r.repository.releases, key=lambda release: release.published_at)
    ]
    return r.page(releases[::-1])


def _permission(r: _Served) -> ConnectionResponse:
    """A collaborator's permission. As checked against GitHub, anyone else's is ``read`` on a
    public repository and ``none`` on a private one, and a login that isn't a user is 404."""

    login = r.groups[0]
    if not _is_user(r, login):
        return _error(404, f"{login} is not a user")
    default = "none" if r.repository.private else "read"
    collaborator = _collaborator(r.repository, login)
    login = collaborator or login
    permission = r.repository.permissions[collaborator] if collaborator else default
    role = "" if permission == "none" else permission
    return reply(200, {"permission": permission, "role_name": role, "user": _user(login)})


def _is_user(r: _Served, login: str) -> bool:
    """Whether ``login`` is a user: one of ``users``, the fake's own login, a collaborator, or
    the author of anything in the repository."""

    found = r.repository
    authors = {item.author for item in found.issues.values()}
    authors |= {comment.author for item in found.issues.values() for comment in item.comments}
    authors |= {review.author for pull in found.pulls for review in pull.reviews}
    threads = [thread for pull in found.pulls for thread in pull.review_threads]
    authors |= {comment.author for thread in threads for comment in thread.comments}
    known = r.fake.users | {r.fake.login} | set(found.permissions) | authors
    return login.casefold() in {user.casefold() for user in known}


def _get_repository(r: _Served) -> ConnectionResponse:
    return reply(200, _repository_body(r.repository))


def _list_commits(r: _Served) -> ConnectionResponse:
    """A ref's commits, newest first (``sha``: a branch or commit, by default the default
    branch); 404 for a ref the repository doesn't have, as checked against GitHub."""

    ref = r.filters("sha").get("sha", r.repository.default_branch)
    tip = _resolve(r.repository, ref)
    if tip is None:
        return _not_found()
    history = _log(r.repository, _ancestry(r.repository, tip), tip)
    return r.page(history, render=lambda sha: _commit_body(r.repository, sha))


def _get_full_commit(r: _Served) -> ConnectionResponse:
    """A commit with its files, paged as GitHub pages them (``files`` on every page), by its
    sha or a branch's name; 422 for one the repository doesn't have, as checked against
    GitHub."""

    r.filters()
    ref = r.groups[0]
    sha = _resolve(r.repository, ref)
    if sha is None:
        return _error(422, f"No commit found for SHA: {ref}")
    commit = r.repository.commits.get(sha)
    if commit is not None and commit.files:
        changed = commit.files
    else:
        parents = _parents(r.repository, sha)
        changed = _changed_files(r.repository, parents[0] if parents else None, sha)
    files = [_file_body(found) for found in changed]
    return r.page(files, "files", _commit_body(r.repository, sha))


def _commit_pulls(r: _Served) -> ConnectionResponse:
    """The pull requests a commit is the head or the merge of."""

    r.filters()
    sha = r.groups[0]
    pulls = [
        _pull_body(r.repository, pull, full=False)
        for pull in r.repository.pulls
        if sha in (_head(r.repository, pull), pull.merge_commit_sha)
    ]
    return r.page(pulls)


def _list_tags(r: _Served) -> ConnectionResponse:
    r.filters()
    return r.page([{"name": tag.name, "commit": {"sha": tag.sha}} for tag in r.repository.tags])


def _get_branch(r: _Served) -> ConnectionResponse:
    name = r.groups[0]
    sha = _branch_sha(r.repository, name)
    if sha is None:
        return _error(404, "Branch not found")
    branch = r.repository.branches.get(name)
    protected = branch is not None and branch.protected
    return reply(
        200, {"name": name, "commit": _commit_body(r.repository, sha), "protected": protected}
    )


def _ref_body(name: str, sha: str) -> dict[str, Any]:
    return {"ref": f"refs/heads/{name}", "object": {"sha": sha, "type": "commit"}}


def _get_ref(r: _Served) -> ConnectionResponse:
    sha = _branch_sha(r.repository, r.groups[0])
    return _not_found() if sha is None else reply(200, _ref_body(r.groups[0], sha))


def _delete_ref(r: _Served) -> ConnectionResponse:
    """Delete a branch: 204, or 422 ``Reference does not exist`` for none, as GitHub
    documents."""

    name = r.groups[0]
    if _branch_sha(r.repository, name) is None:
        return _error(422, "Reference does not exist")
    for pull in r.repository.pulls:
        if pull.head_ref == name:
            _keep_head(r.repository, pull)
    r.repository.branches.pop(name, None)
    r.repository.deleted_branches.add(name)
    return reply(204)


def _create_ref(r: _Served) -> ConnectionResponse:
    """A branch at a commit the fake knows (``refs/heads/NAME``; tags aren't modelled): 422
    for a branch that exists or a commit it doesn't know, as GitHub documents."""

    asked = r.asked("ref", "sha")
    ref, sha = asked.get("ref"), asked.get("sha")
    if not isinstance(ref, str):
        return _unsupplied("ref")
    if not isinstance(sha, str):
        return _unsupplied("sha")
    name = ref.removeprefix("refs/heads/")
    if not ref.startswith("refs/"):
        return _error(422, "Reference name must start with 'refs/'.")
    if ref.count("/") < 2:
        return _error(422, "Reference name must contain at least three slash-separated components.")
    if name == ref or not name:
        raise r.fake.unanswerable(r.call, "FakeGitHub creates only named branches (refs/heads/).")
    if _branch_sha(r.repository, name) is not None:
        return _error(422, "Reference already exists")
    if not _known_commit(r.repository, sha):
        return _error(422, "Object does not exist")
    r.repository.deleted_branches.discard(name)
    _put_branch(r.repository, Branch(name, [sha]))
    return reply(201, _ref_body(name, sha))


def _update_ref(r: _Served) -> ConnectionResponse:
    """Move a branch to a commit the fake knows: 422 for no such branch or commit, and for a
    commit that doesn't descend from the branch's head unless ``force`` is set. A fast-forward
    puts the commit's first parents down to the old head on top of the branch's list of
    commits; a forced move or a merge reaching the old head by another parent starts the list
    again at the commit."""

    name = r.groups[0]
    asked = r.asked("sha", "force")
    sha = asked.get("sha")
    if not isinstance(sha, str):
        return _unsupplied("sha")
    old = _branch_sha(r.repository, name)
    if old is None:
        return _error(422, "Reference does not exist")
    branch = r.repository.branches.get(name)
    if branch is not None and branch.protected:
        raise r.fake.unanswerable(r.call, "FakeGitHub doesn't model protection on ref updates.")
    if not _known_commit(r.repository, sha):
        return _error(422, "Object does not exist")
    if old not in _ancestry(r.repository, sha) and not asked.get("force"):
        return _error(422, "Update is not a fast forward")
    chain = [sha]
    while chain[-1] != old and (parents := _parents(r.repository, chain[-1])):
        chain.append(parents[0])
    branch = r.repository.branches.setdefault(name, Branch(name))
    below = (branch.commits or [old])[1:]
    branch.commits[:] = [*chain, *below] if chain[-1] == old else [sha]
    _record_branches(r.repository)
    return reply(200, _ref_body(name, sha))


def _create_blob(r: _Served) -> ConnectionResponse:
    """A blob of ``content``, in ``utf-8`` (the default) or ``base64``; its sha, as ``add_blob``
    makes it."""

    asked = r.asked("content", "encoding")
    content, encoding = asked.get("content"), asked.get("encoding", "utf-8")
    if not isinstance(content, str):
        return _invalid("Blob", "content")
    data = content.encode() if encoding == "utf-8" else None
    if encoding == "base64":
        with contextlib.suppress(ValueError):
            data = base64.b64decode(content, validate=True)
    if data is None:
        # GitHub stores a blob of another encoding, or of malformed base64, as bytes the fake
        # can't tell.
        raise r.fake.unanswerable(r.call, "FakeGitHub decodes a blob only as utf-8 or base64.")
    sha = r.fake.add_blob(r.repository.full_name, data)
    return reply(
        201, {"sha": sha, "url": f"{API_URL}/repos/{r.repository.full_name}/git/blobs/{sha}"}
    )


def _tree_sha(entries: Mapping[str, tuple[str, str]]) -> str:
    """Git's sha of a tree of these files."""

    items: list[tuple[bytes, str, str]] = []
    directories: dict[str, dict[str, tuple[str, str]]] = {}
    for path, (mode, blob) in entries.items():
        name, _, rest = path.partition("/")
        if rest:
            directories.setdefault(name, {})[rest] = (mode, blob)
        else:
            items.append((name.encode(), mode, blob))
    # Git sorts a directory's name as if it ended in "/", and writes its mode without the zero.
    items += [
        (f"{name}/".encode(), _DIRECTORY.lstrip("0"), _tree_sha(under))
        for name, under in directories.items()
    ]
    content = b"".join(
        mode.encode() + b" " + name.rstrip(b"/") + b"\0" + bytes.fromhex(sha)
        for name, mode, sha in sorted(items)
    )
    return hashlib.sha1(b"tree %d\0" % len(content) + content).hexdigest()


def _directories(entries: Mapping[str, tuple[str, str]]) -> set[str]:
    return {
        "/".join(parts[:depth])
        for parts in (path.split("/") for path in entries)
        for depth in range(1, len(parts))
    }


def _under(entries: Mapping[str, tuple[str, str]], directory: str) -> dict[str, tuple[str, str]]:
    """The files under ``directory``, by their paths in it."""

    prefix = f"{directory}/"
    return {path.removeprefix(prefix): e for path, e in entries.items() if path.startswith(prefix)}


def _store_tree(repository: Repository, entries: Mapping[str, tuple[str, str]]) -> str:
    """Keep a tree and each directory in it, so each can be read and named by its sha; one
    kept already, as its sha says, is kept as it is."""

    sha = _tree_sha(entries)
    if sha in repository.trees:
        return sha
    directories: dict[str, dict[str, tuple[str, str]]] = {}
    for path, entry in entries.items():
        parts = path.split("/")
        for depth in range(1, len(parts)):
            directories.setdefault("/".join(parts[:depth]), {})["/".join(parts[depth:])] = entry
    for sub in directories.values():
        repository.trees[_tree_sha(sub)] = sub
    repository.trees[sha] = dict(entries)
    return sha


def _tree_of(repository: Repository, sha: str) -> str:
    """A commit's tree, the one rule every read follows: the tree it was made with
    (``Commit.tree``), else its first parent's (none for a root), with the files ``set_file``
    gave at it put on it. Only the commit and its history say what it holds, so moving a
    branch changes no commit's files."""

    seeded: dict[str, dict[str, str]] = {}
    for (path, at), blob in repository.contents.items():
        seeded.setdefault(at, {})[path] = blob
    chain: dict[str, None] = {}
    tree: str | None = None
    found: str | None = sha
    while found is not None and found not in chain:
        chain[found] = None

        commit = repository.commits.get(found)
        if commit is not None and commit.tree is not None:
            tree = commit.tree
            break
        parents = _parents(repository, found)
        found = parents[0] if parents else None
    if tree is not None and not seeded.keys() & chain.keys():
        return tree
    entries = dict(repository.trees[tree]) if tree is not None else {}
    for at in reversed(chain):
        for path, blob in seeded.get(at, {}).items():
            entries[path] = ("100644", blob)
    return _store_tree(repository, entries)


def _entries(repository: Repository, sha: str | None) -> Mapping[str, tuple[str, str]]:
    """Commit ``sha``'s files (``_tree_of``); none for no commit."""

    return {} if sha is None else repository.trees[_tree_of(repository, sha)]


def _changed_files(repository: Repository, since: str | None, sha: str) -> list[ChangedFile]:
    """The files commit ``sha`` changes since commit ``since`` (none: every file is added), by
    path, as GitHub lists them: each with its blob after the change, a removed one's before
    it. A change of mode alone reads as ``modified``; there are no patches."""

    before, after = _entries(repository, since), _entries(repository, sha)
    files = []
    for path in sorted(before.keys() | after.keys()):
        if path not in after:
            files.append(ChangedFile(path, "removed", sha=before[path][1]))
        elif before.get(path) != after[path]:
            status = "modified" if path in before else "added"
            files.append(ChangedFile(path, status, sha=after[path][1]))
    return files


def _tree_body(repository: Repository, sha: str, *, recursive: bool) -> dict[str, Any]:
    """A tree as GitHub lists it, in git's order: its top level, or (``recursive``) every
    directory and file under it, each directory before what is in it."""

    entries = repository.trees[sha]
    items = [
        (path, _DIRECTORY, "tree", _tree_sha(_under(entries, path)))
        for path in _directories(entries)
    ] + [
        (path, mode, "commit" if mode == _SUBMODULE else "blob", blob)
        for path, (mode, blob) in entries.items()
    ]

    def order(item: tuple[str, str, str, str]) -> tuple[str, ...]:
        # Git sorts a directory's name as if it ended in "/".
        *above, last = item[0].split("/")
        return (*(f"{part}/" for part in above), last + ("/" if item[2] == "tree" else ""))

    tree = []
    for path, mode, kind, found in sorted(items, key=order):
        if recursive or "/" not in path:
            entry: dict[str, Any] = {"path": path, "mode": mode, "type": kind, "sha": found}
            if kind == "blob":
                entry["size"] = len(repository.blobs.get(found, b""))
            tree.append(entry)
    return {"sha": sha, "tree": tree, "truncated": False}


def _get_tree(r: _Served) -> ConnectionResponse:
    """A tree by its sha, or a commit's by the commit's sha or a branch's or tag's name;
    ``recursive`` (any value) lists everything under it."""

    ref = r.groups[0]
    recursive = "recursive" in r.filters("recursive")
    if ref not in r.repository.trees:
        commit = _resolve(r.repository, ref)
        if commit is None:
            return _not_found()
        ref = _tree_of(r.repository, commit)
    return reply(200, _tree_body(r.repository, ref, recursive=recursive))


def _create_tree(r: _Served) -> ConnectionResponse:
    """A tree: ``base_tree``'s files (none without one) with each entry of ``tree`` put on
    them in turn. An entry replaces whatever is at its path; ``sha: null`` deletes a file or
    directory ``base_tree`` has, with everything under it; ``content`` makes a blob; a
    directory (``040000``) names a tree whose files go under its path. ``mode`` alone says what
    an entry is, as on GitHub, which ignores ``type``. Submodules aren't modelled."""

    asked = r.asked("tree", "base_tree")
    given, base = asked.get("tree"), asked.get("base_tree")
    if not isinstance(given, list) or not given or not all(isinstance(e, dict) for e in given):
        return _error(422, "Invalid tree info")
    if base is not None and (not isinstance(base, str) or base not in r.repository.trees):
        return _error(422, "base_tree is not a valid tree oid")
    based = r.repository.trees[base] if base is not None else {}
    entries = dict(based)
    for entry in given:
        unknown = set(entry) - {"path", "mode", "type", "sha", "content"}
        if unknown or entry.get("mode") == _SUBMODULE:
            raise r.fake.unanswerable(
                r.call,
                "FakeGitHub models a tree entry's path, mode, "
                "type, sha and content, and no submodules.",
            )
        path, mode = entry.get("path"), entry.get("mode")
        if not isinstance(path, str) or any(part in ("", ".", "..") for part in path.split("/")):
            return _error(422, "tree.path contains a malformed path component")
        if mode not in _TREE_MODES:
            return _error(422, "Must supply a valid tree.mode")
        kind = "tree" if mode == _DIRECTORY else "blob"
        if ("sha" in entry) == ("content" in entry):
            return _error(
                422,
                "Must supply either tree.sha or tree.content. "
                "Request will be rejected if both are present.",
            )
        sha = entry.get("sha")
        if "content" in entry:
            if kind == "tree" or not isinstance(entry["content"], str):
                return _invalid("Tree", "tree.content", "invalid")
            sha = r.fake.add_blob(r.repository.full_name, entry["content"].encode())
        elif sha is not None and sha not in (
            r.repository.trees if kind == "tree" else r.repository.blobs
        ):
            return _error(422, f"tree.sha {sha} is not a valid {kind}")
        parts = path.split("/")
        above = ("/".join(parts[:depth]) for depth in range(1, len(parts)))
        # GitHub refuses to delete what the base doesn't have, or to put a path under a file.
        if (sha is None and path not in based and path not in _directories(based)) or any(
            directory in entries for directory in above
        ):
            return _error(422, "GitRPC::BadObjectState")
        entries = {
            found: e
            for found, e in entries.items()
            if found != path and not found.startswith(f"{path}/")
        }
        if sha is None:
            continue
        if kind == "tree":
            entries.update({f"{path}/{found}": e for found, e in r.repository.trees[sha].items()})
        else:
            entries[path] = (mode, sha)
    sha = _store_tree(r.repository, entries)
    return reply(201, _tree_body(r.repository, sha, recursive=False))


def _get_blob(r: _Served) -> ConnectionResponse:
    r.filters()
    content = r.repository.blobs.get(r.groups[0])
    if content is None:
        return _not_found()
    return _raw(r, content, {"sha": r.groups[0]})


def _get_contents(r: _Served) -> ConnectionResponse:
    """A file at ``ref`` (by default the default branch): in the tree of the commit it names
    (``_tree_of``), a sha the fake doesn't know naming itself. Asked for GitHub's ``object`` media
    type, a directory lists its entries, and a file over 1 MB has no content, as GitHub
    documents. Symlinks, and a directory asked for otherwise, aren't modelled."""

    path = r.groups[0]
    as_object = "object" in r.call.headers.get("accept", "")
    ref = r.filters("ref").get("ref", r.repository.default_branch)
    commit = _resolve(r.repository, ref)
    entries = _entries(r.repository, commit or ref)
    mode, blob = entries.get(path, ("", ""))
    if not path and commit is None and not entries:
        return _not_found()
    if as_object and (not path or path in _directories(entries)):
        return reply(200, _directory_body(r.repository, path, entries))
    if mode == "120000" or not path or path in _directories(entries):
        raise r.fake.unanswerable(
            r.call, "FakeGitHub doesn't read a symlink's or a directory's contents."
        )
    content = r.repository.blobs.get(blob)
    if content is None:
        return _not_found()
    item = {
        "type": "file",
        "name": path.rsplit("/", 1)[-1],
        "path": path,
        "sha": blob,
    }
    if as_object and len(content) > _MAX_CONTENTS_BYTES:
        return reply(200, {**item, "size": len(content), "encoding": "none", "content": ""})
    return _raw(r, content, item)


def _directory_body(
    repository: Repository, path: str, entries: Mapping[str, tuple[str, str]]
) -> dict[str, Any]:
    """A directory as the ``object`` media type answers it, with what is directly in it."""

    under = _under(entries, path) if path else entries
    above = f"{path}/" if path else ""
    tree = _tree_body(repository, _store_tree(repository, under), recursive=False)
    listed = [
        {
            "type": "dir" if entry["type"] == "tree" else "file",
            "name": entry["path"],
            "path": f"{above}{entry['path']}",
            "sha": entry["sha"],
            "size": entry.get("size", 0),
        }
        for entry in tree["tree"][:_MAX_CONTENTS_ENTRIES]
    ]
    name = path.rsplit("/", 1)[-1]
    found = {"type": "dir", "name": name, "path": path, "sha": tree["sha"], "size": 0}
    return {**found, "entries": listed}


def _create_check_run(r: _Served) -> ConnectionResponse:
    """A check run by the fake's App, in its check suite on the commit, replacing its earlier
    one of the same name in the latest listing. A conclusion completes it, now unless
    ``completed_at`` says when. As GitHub documents, only a GitHub App creates check runs: a
    login without ``[bot]`` is refused 403 (that text is unverified against GitHub)."""

    asked = r.asked(
        "name",
        "head_sha",
        "status",
        "conclusion",
        "output",
        "details_url",
        "external_id",
        "started_at",
        "completed_at",
    )
    if not r.fake.login.endswith("[bot]"):
        return _error(403, "You must authenticate via a GitHub App.")
    for required in ("name", "head_sha"):
        if not asked.get(required):
            return _invalid("CheckRun", required)
    output = asked.get("output") or {}
    unknown = set(output) - {"title", "summary", "text", "annotations"}
    if unknown:
        names = ", ".join(sorted(unknown))
        raise r.fake.unanswerable(
            r.call, f"FakeGitHub doesn't model output {names} of a check run."
        )
    conclusion = asked.get("conclusion")
    status = "completed" if conclusion is not None else asked.get("status", "queued")
    app = r.fake.login.removesuffix("[bot]")
    sha = asked["head_sha"]
    same = [
        check for check in r.repository.check_runs if (check.head_sha, check.app_slug) == (sha, app)
    ]
    suite = same[0].check_suite_id if same else r.fake.new_id()
    for earlier in same:
        if earlier.name == asked["name"]:
            earlier.superseded = True
    started = _when(asked["started_at"]) if asked.get("started_at") else r.fake.clock()
    completed = _when(asked["completed_at"]) if asked.get("completed_at") else r.fake.clock()
    check = CheckRun(
        r.fake.new_id(),
        sha,
        asked["name"],
        status=status,
        conclusion=conclusion,
        app_slug=app,
        check_suite_id=suite,
        output_title=output.get("title"),
        output_summary=output.get("summary"),
        output_text=output.get("text"),
        annotations=list(output.get("annotations") or []),
        started_at=started,
        completed_at=completed if status == "completed" else None,
        details_url=asked.get("details_url"),
        external_id=asked.get("external_id"),
    )
    r.repository.check_runs.append(check)
    return reply(201, _check_body(check))


#: The REST routes the fake answers under ``/repos/{owner}/{name}``: a method, the rest of the
#: path as a regular expression, and how it is answered.
_ROUTES: tuple[tuple[str, re.Pattern[str], Callable[[_Served], ConnectionResponse]], ...] = tuple(
    (method, re.compile(pattern), handler)
    for method, pattern, handler in (
        ("GET", r"", _get_repository),
        ("GET", r"pulls", _list_pulls),
        ("POST", r"pulls", _create_pull),
        ("GET", r"pulls/(\d+)", _get_pull),
        ("PATCH", r"pulls/(\d+)", _edit_pull),
        ("GET", r"pulls/(\d+)/files", _pull_files),
        ("PUT", r"pulls/(\d+)/merge", _merge),
        ("PUT", r"pulls/(\d+)/update-branch", _update_branch),
        ("GET", r"pulls/(\d+)/reviews", _list_reviews),
        ("POST", r"pulls/(\d+)/reviews", _create_review),
        ("GET", r"pulls/(\d+)/reviews/(\d+)", _get_review),
        ("GET", r"pulls/(\d+)/reviews/(\d+)/comments", _list_comments_of_review),
        ("GET", r"pulls/(\d+)/comments", _list_review_comments),
        ("POST", r"pulls/(\d+)/comments/(\d+)/replies", _reply_in_thread),
        ("GET", r"pulls/comments/(\d+)", _get_review_comment),
        ("POST", r"pulls/(\d+)/requested_reviewers", _request_reviewers),
        ("GET", r"compare/(.+)\.\.\.(.+)", _compare),
        ("GET", r"git/commits/([^/]+)", _get_commit),
        ("POST", r"git/commits", _create_commit),
        ("GET", r"git/blobs/([^/]+)", _get_blob),
        ("POST", r"git/blobs", _create_blob),
        ("GET", r"git/trees/(.+)", _get_tree),
        ("POST", r"git/trees", _create_tree),
        ("GET", r"git/ref/heads/(.+)", _get_ref),
        ("POST", r"git/refs", _create_ref),
        ("PATCH", r"git/refs/heads/(.+)", _update_ref),
        ("DELETE", r"git/refs/heads/(.+)", _delete_ref),
        ("GET", r"branches/(.+)", _get_branch),
        ("GET", r"tags", _list_tags),
        ("GET", r"tarball/(.+)", _tarball),
        ("GET", r"contents(?:/|$)(.*)", _get_contents),
        ("GET", r"commits", _list_commits),
        ("GET", r"commits/(.+)/check-runs", _list_checks),
        ("GET", r"commits/(.+)/status", _combined_status),
        ("GET", r"commits/(.+)/statuses", _list_statuses),
        ("GET", r"commits/([^/]+)/pulls", _commit_pulls),
        ("GET", r"commits/(.+)", _get_full_commit),
        ("POST", r"check-runs", _create_check_run),
        ("GET", r"actions/runs", _list_runs),
        ("GET", r"actions/runs/(\d+)", _get_run),
        ("POST", r"actions/runs/(\d+)/rerun", _rerun),
        ("POST", r"actions/runs/(\d+)/rerun-failed-jobs", _rerun),
        ("GET", r"actions/jobs/(\d+)/logs", _job_log),
        ("GET", r"issues", _list_issues),
        ("POST", r"issues", _create_issue),
        ("GET", r"issues/(\d+)", _get_issue),
        ("PATCH", r"issues/(\d+)", _edit_issue),
        ("GET", r"issues/(\d+)/events", _events),
        ("POST", r"issues/(\d+)/assignees", _assignees),
        ("DELETE", r"issues/(\d+)/assignees", _assignees),
        ("GET", r"issues/(\d+)/comments", _list_comments),
        ("POST", r"issues/(\d+)/comments", _create_comment),
        ("GET", r"issues/comments", _list_repository_comments),
        ("GET", r"issues/comments/(\d+)", _get_comment),
        ("PATCH", r"issues/comments/(\d+)", _edit_comment),
        ("POST", r"issues/(\d+)/labels", _labels),
        ("PUT", r"issues/(\d+)/labels", _labels),
        ("DELETE", r"issues/(\d+)/labels/(.+)", _labels),
        ("GET", r"issues/(\d+)/sub_issues", _list_sub_issues),
        ("POST", r"issues/(\d+)/sub_issues", _add_sub_issue),
        ("GET", r"issues/(\d+)/parent", _get_parent),
        ("GET", r"labels", _list_labels),
        ("GET", r"labels/(.+)", _get_label),
        ("POST", r"labels", _create_label),
        ("GET", r"releases", _list_releases),
        ("GET", r"collaborators/([^/]+)/permission", _permission),
    )
)

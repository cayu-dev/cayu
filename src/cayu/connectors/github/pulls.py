"""One pull request's facts as a typed record: its state, head, mergeability, CI checks with
their workflow run attempts, the reviewer App's check kept apart, reviews and comments.
When asked for: its review threads, and which checks are required to merge. Also the checks of
a commit with no pull request, and a pull request's review threads alone."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from typing import Any, TypeVar

from cayu.connectors.github._errors import (
    GitHubConnectionRefused,
    GitHubError,
    GitHubGraphQLFailed,
    GitHubNotFound,
    GitHubPermissionDenied,
    GitHubUnavailable,
)
from cayu.connectors.github._graphql import (
    ErrorFilter,
    GraphQLError,
    errors_under,
    forbidden_under,
)
from cayu.connectors.github.client import GitHubClient, Page

#: How long ``read_pull`` and ``list_pulls`` wait before reading ``mergeable`` again when GitHub
#: hasn't worked it out yet: it starts on the first read, and is usually ready a moment later.
MERGEABLE_WAIT_SECONDS = 2.0
#: A check's conclusions that pass; any other conclusion of a finished check fails.
PASSING_CONCLUSIONS = frozenset({"success", "neutral", "skipped"})
#: What a deleted account's login reads as, in REST's words.
_GHOST_LOGIN = "ghost"
#: Pull requests a ``list_pulls`` page asks GraphQL for (GitHub times out heavier queries), and
#: the most pages it reads.
_LIST_PAGE_SIZE = 20
_DEFAULT_LIST_PAGES = 10
#: The most pull requests GraphQL answers a page.
MAX_LIST_PAGE_SIZE = 100
#: The statuses GitHub answers when it gave up on a query that ran too long (its GraphQL stops
#: one after 10 seconds), which a smaller page can still answer.
_GAVE_UP_STATUSES = frozenset({502, 504})
#: Why a read asked for ``checks=False`` has no checks.
_CHECKS_NOT_READ = "Not read: the read asked for checks=False."
#: The latest reviews ``list_pulls`` reads of each pull request.
_LIST_REVIEWS = 40
#: Check runs a ``read_pull`` page asks for: each can carry 128 KiB of output, under the
#: slot's 5 MiB answer.
_CHECK_RUNS_PAGE = "30"
#: Pull requests the mergeable re-read asks GraphQL for at once.
_MERGEABLE_BATCH = 50
#: The slot's refusal of an answer over its size limit: that one fact is left out.
_TOO_LARGE = "upstream_response_too_large"
#: A GitHub Actions check run's page: its workflow run and job.
_ACTIONS_JOB_URL = re.compile(r"/actions/runs/([0-9]+)/job/[0-9]+")
#: A commit's full sha (SHA-1, or SHA-256 in a repository that uses it).
_FULL_SHA = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_FINISHED = "completed"
_STATUS_FINISHED = frozenset({"success", "failure", "error"})
_GRAPHQL_MERGEABLE: dict[object, bool] = {"MERGEABLE": True, "CONFLICTING": False}
_NODES_PATH = ("repository", "pullRequests", "nodes")
#: The GraphQL errors that mean a fact is missing or this credential can't read it; any other
#: error (a rate limit, a timeout, GitHub's own failure) fails the read.
_MISSING_OR_FORBIDDEN = frozenset({"NOT_FOUND", "FORBIDDEN"})
#: The review states that stand until the reviewer submits another of them; a comment-only
#: review leaves an approval or a request for changes standing, as in GitHub's own decision.
_STANDING_REVIEW_STATES = frozenset({"APPROVED", "CHANGES_REQUESTED", "DISMISSED"})
_COMPARE_QUERY = """
query PullRequestCompare($owner: String!, $name: String!, $base: String!, $head: String!) {
  repository(owner: $owner, name: $name) {
    ref(qualifiedName: $base) { compare(headRef: $head) { aheadBy behindBy } }
  }
}
"""
_PULLS_QUERY = """
query PullRequestFacts(
  $owner: String!, $name: String!, $first: Int!, $cursor: String, $states: [PullRequestState!]
) {
  repository(owner: $owner, name: $name) {
    isPrivate
    defaultBranchRef { name }
    pullRequests(
      first: $first, after: $cursor, states: $states, orderBy: {field: UPDATED_AT, direction: DESC}
    ) {
      pageInfo { hasNextPage endCursor }
      nodes { ...PullRequestFacts }
    }
  }
}
"""
_FACTS_FRAGMENT = """
fragment PullRequestFactsActor on Actor { __typename login }
fragment PullRequestFacts on PullRequest {
  authorAssociation
  number title url state isDraft createdAt updatedAt mergedAt mergeable mergeStateStatus
  baseRefName headRefName headRefOid
  headRepository { nameWithOwner }
  author { ...PullRequestFactsActor }
  mergedBy { ...PullRequestFactsActor }
  labels(first: 100) { nodes { name } }
  assignees(first: 50) { nodes { __typename login } }
  reviewRequests(first: 50) {
    nodes {
      requestedReviewer {
        __typename
        ... on User { login }
        ... on Bot { login }
        ... on Mannequin { login }
        ... on Team { slug }
      }
    }
  }
  reviews(last: %(reviews)d, states: [APPROVED, CHANGES_REQUESTED, COMMENTED, DISMISSED]) {
    pageInfo { hasPreviousPage }
    nodes { databaseId state submittedAt url author { ...PullRequestFactsActor } commit { oid } }
  }
  commits(last: 1) {
    nodes {
      commit {
        oid committedDate%(checks)s
      }
    }
  }
}
"""
_CHECKS_FIELDS = """
        statusCheckRollup {
          contexts(first: 100) {
            totalCount
            pageInfo { hasNextPage }
            nodes {
              __typename
              ... on CheckRun {
                databaseId name status conclusion title detailsUrl startedAt completedAt externalId
                checkSuite { app { slug } workflowRun { databaseId url event workflow { databaseId } } }
              }
              ... on StatusContext { context state targetUrl createdAt }
            }
          }
        }"""
#: Each thread's first comment and its last 100, the most GraphQL answers a page: the first says
#: what the thread is about, and the last whether it was answered.
_THREADS_QUERY = """
query PullRequestReviewThreads(
  $owner: String!, $name: String!, $number: Int!, $first: Int!, $cursor: String
) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      reviewThreads(first: $first, after: $cursor) {
        pageInfo { hasNextPage endCursor }
        nodes {
          id isResolved isOutdated path line originalLine
          root: comments(first: 1) { nodes { ...ReviewThreadComment } }
          comments(last: 100) { totalCount nodes { ...ReviewThreadComment } }
        }
      }
    }
  }
}
fragment ReviewThreadComment on PullRequestReviewComment {
  fullDatabaseId state body createdAt updatedAt url author { __typename login } commit { oid }
}
"""
_THREADS_PATH = ("repository", "pullRequest", "reviewThreads")
#: Read by the commit, not as the pull request's last one, so a head that moves during the read
#: doesn't change whose checks these are.
_REQUIRED_QUERY = """
query PullRequestRequiredChecks(
  $owner: String!, $name: String!, $number: Int!, $head: GitObjectID!, $first: Int!, $cursor: String
) {
  repository(owner: $owner, name: $name) {
    object(oid: $head) {
      ... on Commit {
        statusCheckRollup {
          contexts(first: $first, after: $cursor) {
            pageInfo { hasNextPage endCursor }
            nodes {
              ... on CheckRun { databaseId isRequired(pullRequestNumber: $number) }
              ... on StatusContext { context isRequired(pullRequestNumber: $number) }
            }
          }
        }
      }
    }
  }
}
"""
_REQUIRED_PATH = ("repository", "object", "statusCheckRollup", "contexts")
_sleep = asyncio.sleep
_Value = TypeVar("_Value")


class PullState(StrEnum):
    OPEN = "open"
    CLOSED = "closed"
    MERGED = "merged"


class CheckState(StrEnum):
    """One word for a head commit's CI, over its CI checks (check runs and commit statuses; the
    reviewer App's checks are apart), decided in this order:

    - ``failed``: a finished check concluded other than ``success``, ``neutral`` or ``skipped``
      (``cancelled``, ``timed_out``, a status's ``failure`` or ``error``, and also
      ``action_required``, which waits on a person, and ``stale``, a check GitHub gave up on).
      A cancelled check that a later run of its workflow replaced on this head is left out
      (``PullChecks.superseded``): that run's checks say how the workflow went.
      A failure stands even when some checks weren't read. Each check keeps its
      ``conclusion``, so a caller can tell one waiting on a person from one that broke before
      rerunning it.
    - ``unknown``: some checks weren't read (a check this credential can't see, or more than
      were listed), so one left out might fail.
    - ``none``: no CI check reported on the head. Whether that is green or a wait is the
      caller's rule.
    - ``running``: a check hasn't finished.
    - ``green``: every check finished and passed.
    """

    GREEN = "green"
    FAILED = "failed"
    RUNNING = "running"
    NONE = "none"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class CheckWorkflowRun:
    """The GitHub Actions workflow run a check belongs to. ``attempt`` is the run attempt the
    check ran in (1, 2, ... after each rerun); None where it isn't known: in ``list_pulls``, and
    for a job an earlier attempt ran that a rerun of the failed jobs kept. ``name`` and ``url``
    are empty where they weren't read. ``workflow_id`` is the workflow the run is of, the same
    for every run of one workflow file; None where it wasn't read. ``event`` is what started the
    run (``pull_request``, ``push``, ``workflow_dispatch``, ...); empty where it wasn't read."""

    id: int
    attempt: int | None = None
    name: str = ""
    url: str = ""
    workflow_id: int | None = None
    event: str = ""


@dataclass(frozen=True)
class PullCheck:
    """A check run on the head commit, or a commit status (``app`` None).

    ``status`` is ``completed`` once it finished (else ``queued``, ``in_progress``,
    ``pending``, ...); ``conclusion`` is set only then. A GitHub Actions check run's ``id`` is
    its job's id. ``summary`` is read by ``read_pull`` only.

    ``external_id`` is what the check run's creator stored with it (GitHub returns it as given):
    an application that creates check runs can put its own id there, such as a task's, and find
    its check by it, with no marker. None for a commit status, or a check run without one.

    ``required`` is GitHub's answer to whether the pull request can't merge until this check
    passes. False is GitHub saying it can; None is no answer: the read didn't ask (only
    ``read_pull(required_checks=True)`` does), or couldn't tell, with a ``required_checks`` gap.
    GitHub doesn't document which permission its answer needs. An App without
    ``administration: read`` is told of a check a ruleset requires. For a classic branch
    protection rule, try it with the credential you use before relying on False.
    """

    name: str
    status: str
    conclusion: str | None = None
    app: str | None = None
    id: int | None = None
    workflow_run: CheckWorkflowRun | None = None
    title: str | None = None
    summary: str | None = None
    url: str = ""
    started_at: datetime | None = None
    completed_at: datetime | None = None
    required: bool | None = None
    external_id: str | None = None

    @property
    def finished(self) -> bool:
        return self.status == _FINISHED

    @property
    def failed(self) -> bool:
        return self.finished and self.conclusion not in PASSING_CONCLUSIONS


def _workflow_run(check: PullCheck) -> tuple[tuple[str | None, int, str], int] | None:
    """What a check's run is one of, as the App that ran it, the workflow's id and the event
    that started the run, and the run's id; None where the run, its workflow or its event
    wasn't read."""

    run = check.workflow_run
    if run is None or run.workflow_id is None or not run.event:
        return None
    return (check.app, run.workflow_id, run.event), run.id


@dataclass(frozen=True)
class PullChecks:
    """The head commit's checks: ``ci``, and ``reviewer``, the check runs of the reviewer App
    named to the read, told apart by the App that made them and not by name. ``complete`` is
    false when some checks weren't read (see ``PullRequestFacts.gaps``)."""

    ci: tuple[PullCheck, ...] = ()
    reviewer: tuple[PullCheck, ...] = ()
    complete: bool = True

    @property
    def superseded(self) -> tuple[PullCheck, ...]:
        """The cancelled CI checks of a workflow run that a later run of the same workflow,
        started by the same event, replaced on this head.

        GitHub keeps a cancelled run's checks on the commit beside those of the run that
        replaced it: two events for one push start two runs, and the workflow's concurrency
        group cancels the earlier. Workflow run ids rise, so the later run is the one with
        the higher id. Only ``cancelled`` is left out: the newest run's own cancelled checks
        fail, and so does an earlier run's check that broke. A run another event started
        replaces nothing: a workflow can run other jobs for it, so a manual run that passed
        says nothing of a cancelled pull request run's checks. A check whose run, workflow
        or event wasn't read is never superseded.
        """

        runs = [(check, _workflow_run(check)) for check in self.ci]
        newest: dict[tuple[str | None, int, str], int] = {}
        for _, found in runs:
            if found is not None:
                newest[found[0]] = max(newest.get(found[0], 0), found[1])
        return tuple(
            check
            for check, found in runs
            if found is not None
            and check.finished
            and check.conclusion == "cancelled"
            and found[1] < newest[found[0]]
        )

    @property
    def failed(self) -> tuple[PullCheck, ...]:
        """The CI checks that failed, the ``superseded`` ones left out."""

        superseded = set(self.superseded)
        return tuple(check for check in self.ci if check.failed and check not in superseded)

    @property
    def running(self) -> tuple[PullCheck, ...]:
        return tuple(check for check in self.ci if not check.finished)

    @property
    def failed_names(self) -> tuple[str, ...]:
        return tuple(sorted({check.name for check in self.failed}))

    @property
    def state(self) -> CheckState:
        if self.failed:
            return CheckState.FAILED
        if not self.complete:
            return CheckState.UNKNOWN
        if not self.ci:
            return CheckState.NONE
        if self.running:
            return CheckState.RUNNING
        return CheckState.GREEN


@dataclass(frozen=True)
class PullReview:
    """A submitted review; ``state`` is GitHub's (``APPROVED``, ``CHANGES_REQUESTED``,
    ``COMMENTED``, ``DISMISSED``). ``body`` is None where it wasn't read (``list_pulls``)."""

    id: int | None
    author: str
    state: str
    body: str | None
    commit_id: str | None
    submitted_at: datetime | None
    url: str = ""


@dataclass(frozen=True)
class PullComment:
    """A comment on the pull request's conversation."""

    id: int | None
    author: str
    body: str
    created_at: datetime | None
    updated_at: datetime | None
    url: str = ""


@dataclass(frozen=True)
class PullReviewComment(PullComment):
    """A comment in a review thread; ``commit_id`` is the commit GitHub shows it on, None where
    this credential can't read it."""

    commit_id: str | None = None


@dataclass(frozen=True)
class PullReviewThread:
    """A review thread on a file of the pull request. ``id`` is the node id GraphQL's thread
    mutations take. ``line`` is None once the thread is outdated, or on a comment about the
    whole file; ``original_line`` is where it was written. ``comments`` are oldest first, the
    first being the one that opened the thread; a review not submitted yet isn't in them."""

    id: str
    path: str
    line: int | None
    original_line: int | None
    resolved: bool
    outdated: bool
    comments: tuple[PullReviewComment, ...]


@dataclass(frozen=True)
class FactGap:
    """A fact read in part or not at all, and why: ``fact`` is ``checks``, ``workflow_runs``,
    ``behind_by``, ``head_committed_at``, ``mergeable``, ``reviews`` or ``comments``, or, where
    the read asked for them, ``review_threads`` or ``required_checks``."""

    fact: str
    reason: str


@dataclass(frozen=True)
class PullReviewThreads:
    """A pull request's review threads, in GitHub's order: None when none could be read, which
    ``gaps`` explains, as it does any part that wasn't."""

    threads: tuple[PullReviewThread, ...] | None
    gaps: tuple[FactGap, ...] = ()


@dataclass(frozen=True)
class CommitChecks:
    """The checks of commit ``sha``, and what of them wasn't read (``checks`` and
    ``workflow_runs`` gaps)."""

    sha: str
    checks: PullChecks
    gaps: tuple[FactGap, ...] = ()


@dataclass(frozen=True)
class PullRequestFacts:
    """What GitHub says about one pull request, read once.

    Logins are as GitHub's REST API writes them: a GitHub App's ends in ``[bot]``, a deleted
    account is ``ghost``. ``mergeable`` is None while GitHub hasn't worked it out, even after
    reading it again; a ``dirty`` ``mergeable_state`` is False. ``behind_by``, ``ahead_by``,
    ``comments`` and ``body`` (the description) are None where they weren't read; ``gaps`` says
    what was read in part and why. ``reviews`` and ``comments`` are oldest first.
    ``head_repository`` is the ``owner/name`` the head branch is in, another than
    ``repository`` for a fork's pull request and empty once that fork was deleted;
    ``default_branch`` and ``private`` are the repository's (an internal one is private).
    ``author_association`` is GitHub's word for who the author is to the repository (``OWNER``,
    ``MEMBER``, ``COLLABORATOR``, ``CONTRIBUTOR``, ``NONE``, ...), None where it didn't say.
    ``review_threads`` is None unless the read asked for them and could read them.
    """

    repository: str
    number: int
    title: str
    url: str
    author: str
    state: PullState
    draft: bool
    labels: tuple[str, ...]
    base: str
    head_ref: str
    head_sha: str
    head_committed_at: datetime | None
    created_at: datetime | None
    updated_at: datetime | None
    merged_at: datetime | None
    merged_by: str | None
    assignees: tuple[str, ...]
    requested_reviewers: tuple[str, ...]
    requested_teams: tuple[str, ...]
    mergeable: bool | None
    mergeable_state: str
    behind_by: int | None
    ahead_by: int | None
    checks: PullChecks
    reviews: tuple[PullReview, ...]
    comments: tuple[PullComment, ...] | None
    gaps: tuple[FactGap, ...] = ()
    body: str | None = None
    head_repository: str = ""
    default_branch: str = ""
    private: bool | None = None
    author_association: str | None = None
    review_threads: tuple[PullReviewThread, ...] | None = None

    @property
    def latest_reviews(self) -> tuple[PullReview, ...]:
        """Each reviewer's standing review, as GitHub decides it: their latest that approves,
        requests changes or was dismissed, in submission order. A
        later comment-only review leaves it standing; ``reviews`` has every review."""

        latest = {
            review.author: review
            for review in self.reviews
            if review.state in _STANDING_REVIEW_STATES
        }
        return tuple(sorted(latest.values(), key=self.reviews.index))


@dataclass(frozen=True)
class PullRequestList:
    """A listing's pull requests; ``complete`` is false when ``max_pages`` stopped it."""

    pulls: tuple[PullRequestFacts, ...]
    complete: bool


async def read_pull(
    gh: GitHubClient,
    repository: str,
    number: int,
    *,
    reviewer_app: str | None = None,
    mergeable_wait_seconds: float = MERGEABLE_WAIT_SECONDS,
    comments: bool = True,
    checks: bool = True,
    review_threads: bool = False,
    required_checks: bool = False,
) -> PullRequestFacts:
    """Every fact about pull request ``number`` of ``repository``, through GitHub's REST API.

    An open pull request whose ``mergeable`` GitHub hasn't worked out is read again once after
    ``mergeable_wait_seconds`` (0: never). ``reviewer_app`` is the slug of the GitHub App whose
    check runs are the reviewer's (``PullChecks.reviewer``). The head's commit time, its compare
    with the base (GraphQL's, which carries no files), its check runs, workflow runs and
    statuses are each a fact of their own: one this credential may not read (403) or can't find
    (404) is left out with a ``FactGap``, and the rest stands. So is any fact, reviews and
    comments included, whose answer is over the slot's size limit. Only reads (GET and GraphQL
    queries), so a read-only client reads it all. ``checks=False`` skips the check runs,
    workflow runs and statuses: ``checks`` is then empty and incomplete, with a ``checks`` gap.

    Two facts cost a GraphQL query each (one more per 100 threads or checks), so they are read
    only when asked for. ``review_threads=True`` reads what ``read_review_threads`` does.
    ``required_checks=True`` sets each check's ``required`` (``PullCheck`` says how far to trust
    it). A required check that hasn't reported on the head yet isn't in ``checks`` and nothing
    here names it, so the required checks listed all passing doesn't mean every required check
    passed.
    """

    if number < 1:
        raise ValueError(f"A pull request number is positive: {number}.")
    if required_checks and not checks:
        raise ValueError("required_checks=True needs checks=True.")
    if mergeable_wait_seconds < 0:
        raise ValueError("mergeable_wait_seconds can't be negative.")
    root = f"/repos/{repository}"
    pull = await gh.get(f"{root}/pulls/{number}")
    if pull.get("state") == "open" and pull.get("mergeable") is None and mergeable_wait_seconds:
        await _sleep(mergeable_wait_seconds)
        pull = await gh.get(f"{root}/pulls/{number}")
    head_sha = pull["head"]["sha"]
    base = pull["base"]["ref"]
    base_repository = pull["base"].get("repo") or {}
    (
        compared,
        committed,
        check_runs,
        runs,
        statuses,
        reviews,
        conversation,
        threads,
        required,
    ) = await _all(
        _fact("behind_by", _compare(gh, repository, base, head_sha)),
        _fact("head_committed_at", gh.get(f"{root}/git/commits/{head_sha}")),
        *(_check_reads(gh, root, head_sha) if checks else (_nothing(), _nothing(), _nothing())),
        _fact("reviews", gh.list(f"{root}/pulls/{number}/reviews"), missing=False),
        _fact("comments", gh.list(f"{root}/issues/{number}/comments"), missing=False)
        if comments
        else _nothing(),
        _fact("review_threads", read_review_threads(gh, repository, number))
        if review_threads
        else _nothing(),
        _fact("required_checks", _required(gh, repository, number, head_sha))
        if required_checks
        else _nothing(),
    )
    gaps = [] if checks else [FactGap("checks", _CHECKS_NOT_READ)]
    gaps += _gaps(
        ("behind_by", "", compared),
        ("head_committed_at", "", committed),
        *_check_answers(check_runs, runs, statuses),
        ("reviews", "reviews", reviews),
        ("comments", "comments", conversation),
        ("review_threads", "", threads),
    )
    read_threads = threads if isinstance(threads, PullReviewThreads) else PullReviewThreads(None)
    gaps += read_threads.gaps
    head_checks = _rest_checks(check_runs, runs, statuses, gaps, reviewer_app)
    if required is not None:
        head_checks, unsaid = _with_required(head_checks, required)
        gaps += unsaid
    gaps = _merged(gaps)
    numbers = compared if isinstance(compared, Mapping) else {}
    return PullRequestFacts(
        repository=repository,
        number=int(pull["number"]),
        title=pull.get("title") or "",
        url=pull.get("html_url") or "",
        author=_rest_login(pull.get("user")),
        state=PullState.MERGED
        if pull.get("merged_at")
        else PullState(pull.get("state") or PullState.OPEN),
        draft=bool(pull.get("draft")),
        labels=tuple(label.get("name") or "" for label in pull.get("labels") or ()),
        base=base,
        head_ref=pull["head"].get("ref") or "",
        head_sha=head_sha,
        head_committed_at=_time((committed.get("committer") or {}).get("date"))
        if isinstance(committed, Mapping)
        else None,
        created_at=_time(pull.get("created_at")),
        updated_at=_time(pull.get("updated_at")),
        merged_at=_time(pull.get("merged_at")),
        merged_by=_rest_login(pull["merged_by"]) if pull.get("merged_by") else None,
        assignees=tuple(_rest_login(user) for user in pull.get("assignees") or ()),
        requested_reviewers=tuple(
            _rest_login(user) for user in pull.get("requested_reviewers") or ()
        ),
        requested_teams=tuple(team.get("slug") or "" for team in pull.get("requested_teams") or ()),
        mergeable=_mergeable(pull.get("mergeable"), pull.get("mergeable_state")),
        mergeable_state=(pull.get("mergeable_state") or "unknown").lower(),
        behind_by=_count(numbers.get("behindBy")),
        ahead_by=_count(numbers.get("aheadBy")),
        checks=head_checks,
        reviews=tuple(
            sorted(
                (_rest_review(item) for item in _items(reviews) if item.get("state") != "PENDING"),
                key=_submitted,
            )
        ),
        comments=None
        if conversation is None or isinstance(conversation, FactGap)
        else tuple(_rest_comment(item) for item in _items(conversation)),
        gaps=tuple(gaps),
        body=pull.get("body") or "",
        head_repository=(pull["head"].get("repo") or {}).get("full_name") or "",
        default_branch=base_repository.get("default_branch") or "",
        private=_flag(base_repository.get("private")),
        author_association=pull.get("author_association"),
        review_threads=read_threads.threads,
    )


async def read_commit_checks(
    gh: GitHubClient, repository: str, sha: str, *, reviewer_app: str | None = None
) -> CommitChecks:
    """The checks of a commit, with or without a pull request: the newest on a branch, for
    instance. Read as ``read_pull`` reads its head's, with the same rules: check runs, workflow
    runs and commit statuses through REST, the ``reviewer_app``'s apart, and a ``FactGap`` for
    each part this credential can't read. ``sha`` is the commit's full sha, in lower case;
    anything else is a ``ValueError``, as GitHub finds no workflow runs by a branch's name or a
    short sha, and says nothing of it. A sha of no commit in the repository raises
    ``GitHubConflict`` (GitHub's 422). A repository that isn't found, or a credential GitHub
    doesn't accept (401), raises too."""

    if not _FULL_SHA.fullmatch(sha):
        raise ValueError(
            f"read_commit_checks takes a commit's full sha, not {sha!r}: resolve a branch, a tag "
            "or a short sha first."
        )
    check_runs, runs, statuses = await _all(
        *_check_reads(gh, f"/repos/{repository}", sha, alone=True)
    )
    gaps = _merged(_gaps(*_check_answers(check_runs, runs, statuses)))
    checks = _rest_checks(check_runs, runs, statuses, gaps, reviewer_app)
    return CommitChecks(sha, checks, tuple(gaps))


async def read_review_threads(gh: GitHubClient, repository: str, number: int) -> PullReviewThreads:
    """Every review thread of pull request ``number``, through GraphQL, 100 a page, with each
    thread's first comment and its last 100.

    A page GitHub gave up on (``page_too_slow``) is asked for again at half the size, as in
    ``list_pulls``. What this credential can't read, or what an answer left out, is a
    ``review_threads`` gap; the threads that were read stand. A credential GitHub doesn't accept
    (401), or a pull request or repository that isn't found, raises, as any other error does."""

    nodes, reasons = await _connection(
        gh, _THREADS_QUERY, repository, _THREADS_PATH, {"number": number}
    )
    if nodes is None:
        gap = FactGap("review_threads", "; ".join(reasons) or "GitHub answered no review threads.")
        return PullReviewThreads(None, (gap,))
    threads = []
    unread = 0
    for node in nodes:
        thread, left_out = _thread(node)
        unread += left_out
        if thread is not None:
            threads.append(thread)
    if unread:
        reasons.append(
            f"At least {unread} comment(s) weren't read; of a long thread, only its first and "
            "its last 100 are."
        )
    gaps = (FactGap("review_threads", "; ".join(reasons)),) if reasons else ()
    return PullReviewThreads(tuple(threads), gaps)


async def list_pulls(
    gh: GitHubClient,
    repository: str,
    *,
    states: Collection[PullState] | None = (PullState.OPEN,),
    updated_since: datetime | None = None,
    reviewer_app: str | None = None,
    max_pages: int = _DEFAULT_LIST_PAGES,
    mergeable_wait_seconds: float = MERGEABLE_WAIT_SECONDS,
    checks: bool = True,
    page_size: int = _LIST_PAGE_SIZE,
    min_page_size: int = 1,
) -> PullRequestList:
    """A repository's pull requests in ``states`` (None: all), most recently updated first,
    through one GraphQL query a page of ``page_size`` (20), at most ``max_pages`` pages of it.

    ``updated_since`` (timezone-aware) keeps only those updated after it and stops at the first
    page that reaches past it. GitHub dates an update in whole seconds, so with a fraction of a
    second those updated in that same second are kept too. Open pull requests whose
    ``mergeable`` GitHub hasn't worked out are read again together, once, after ``mergeable_wait_seconds`` (0: never). A check run this
    credential can't read (``FORBIDDEN``) leaves that pull request's checks incomplete, with a
    ``FactGap``; one whose workflow run it can't read (no ``actions: read``) leaves only a
    ``workflow_runs`` gap. ``checks=False`` reads no checks, which makes a page of a busy
    repository several times faster: each pull request's ``checks`` is then empty and
    incomplete, with a ``checks`` gap.

    A page GitHub gave up on (``page_too_slow``) is asked for again at half the size, down to
    ``min_page_size``, once the client's own retries are spent; the smaller size is kept for the
    pages after it, and ``max_pages`` still counts pages of ``page_size``, so a smaller page never
    reads fewer pull requests: the budget is pull requests, not queries, and each size is tried
    as often as the client's ``read_retries`` allow before it is halved (``read_retries=0``
    halves at once). Any other error fails the listing. Not read here: ``behind_by``,
    ``ahead_by``, ``comments``, ``body``, review bodies, check summaries, workflow names and run
    attempts (``read_pull`` reads them).
    """

    if max_pages < 1:
        raise ValueError("max_pages is at least 1.")
    if not 1 <= min_page_size <= page_size <= MAX_LIST_PAGE_SIZE:
        raise ValueError(
            f"page_size and min_page_size are from 1 to {MAX_LIST_PAGE_SIZE}, "
            "min_page_size at most page_size."
        )
    if mergeable_wait_seconds < 0:
        raise ValueError("mergeable_wait_seconds can't be negative.")
    if updated_since is not None and updated_since.tzinfo is None:
        raise ValueError("updated_since is a timezone-aware datetime.")
    owner, _, name = repository.partition("/")
    query = _PULLS_QUERY + pull_facts_fragment(checks=checks)
    variables: dict[str, object] = {
        "owner": owner,
        "name": name,
        "states": None if states is None else [PullState(state).name for state in states],
        "cursor": None,
    }
    pulls: list[PullRequestFacts] = []
    budget = max_pages * page_size
    asked = 0
    size = page_size
    while True:
        variables["first"] = first = min(size, budget - asked)
        try:
            answer = await gh.graphql(
                query, variables, repository=repository, accept=forbidden_under("statusCheckRollup")
            )
        except GitHubError as error:
            if first <= min_page_size or not page_too_slow(error):
                raise
            size = max(first // 2, min_page_size)
            continue
        asked += first
        found = answer.data["repository"]
        listing = found["pullRequests"]
        forbidden = _forbidden_by_node(answer.accepted)
        about = {
            "default_branch": (found.get("defaultBranchRef") or {}).get("name") or "",
            "private": _flag(found.get("isPrivate")),
        }
        page = [
            replace(
                _graphql_pull(
                    repository, node, reviewer_app, forbidden.get(index, (0, 0)), checks=checks
                ),
                **about,
            )
            for index, node in enumerate(listing.get("nodes") or ())
            if node
        ]
        recent = [pull for pull in page if _updated_after(pull, updated_since)]
        pulls.extend(recent)
        info = listing.get("pageInfo") or {}
        complete = not info.get("hasNextPage") or len(recent) < len(page)
        if complete or asked >= budget:
            break
        variables["cursor"] = info.get("endCursor")
    return PullRequestList(await _settled(gh, repository, pulls, mergeable_wait_seconds), complete)


def page_too_slow(error: GitHubError) -> bool:
    """Whether GitHub, or the slot, gave up on a read before answering it whole, so the same
    read asking for less can still answer: a 502 or 504 (GitHub's GraphQL stops a query after
    10 seconds), no answer at all, an answer cut off (a body that isn't JSON) or one over the
    slot's size limit."""

    if isinstance(error, GitHubUnavailable):
        status = error.status
        return status is None or status in _GAVE_UP_STATUSES or 200 <= status < 300
    if isinstance(error, GitHubGraphQLFailed):
        return error.data is None and not error.errors
    return _over_size(error)


def _over_size(error: GitHubError) -> bool:
    return isinstance(error, GitHubConnectionRefused) and error.code == _TOO_LARGE


def pull_facts_fragment(*, checks: bool = True) -> str:
    """The GraphQL fragment ``PullRequestFacts`` (and ``PullRequestFactsActor``, which it uses) that
    ``pull_facts_from_graphql`` reads, for a query of the caller's own that spreads
    ``...PullRequestFacts`` on a pull request, such as one an issue links. ``checks=False``
    leaves out the head's checks."""

    return _FACTS_FRAGMENT % {
        "reviews": _LIST_REVIEWS,
        "checks": _CHECKS_FIELDS if checks else "",
    }


def pull_facts_from_graphql(
    repository: str,
    node: Mapping[str, Any],
    *,
    checks: bool = True,
    reviewer_app: str | None = None,
    accepted: Iterable[GraphQLError] = (),
    at: Sequence[str | int] = (),
) -> PullRequestFacts:
    """A pull request of ``repository`` as ``list_pulls`` answers it, from GraphQL's ``node``
    read through ``pull_facts_fragment(checks=...)``; give the same ``checks``.

    Send the query with ``accept=forbidden_under("statusCheckRollup")``, as ``list_pulls``
    does, and give the answer's ``accepted`` errors and ``at``, the node's path in the answer's
    data (``("repository", "pullRequest")``): a check, or the App that made it, this credential
    can't read then leaves the checks incomplete, and a check's workflow run a ``workflow_runs``
    gap, as in a listing. The repository's ``default_branch`` and ``private`` aren't in the
    fragment, so they are left unknown."""

    forbidden = _forbidden_under(accepted, at) if at else (0, 0)
    return _graphql_pull(repository, node, reviewer_app, forbidden, checks=checks)


def _mergeable(value: object, state: object) -> bool | None:
    """GitHub's ``mergeable``, False when its merge state is ``dirty`` (a conflict)."""

    if isinstance(state, str) and state.lower() == "dirty":
        return False
    return value if isinstance(value, bool) else None


def _split(
    checks: list[PullCheck], reviewer_app: str | None
) -> tuple[list[PullCheck], list[PullCheck]]:
    """CI checks, and the check runs ``reviewer_app`` made."""

    ci = [check for check in checks if reviewer_app is None or check.app != reviewer_app]
    reviewer = [check for check in checks if reviewer_app is not None and check.app == reviewer_app]
    return ci, reviewer


def _merged(gaps: list[FactGap]) -> list[FactGap]:
    """One gap per fact, in the order the facts first appear, its reasons joined: check runs
    and commit statuses are both ``checks``, and one credential can be refused both."""

    reasons: dict[str, list[str]] = {}
    for gap in gaps:
        reasons.setdefault(gap.fact, []).append(gap.reason)
    return [FactGap(fact, "; ".join(said)) for fact, said in reasons.items()]


async def _fact(
    name: str, read: Awaitable[_Value], *, missing: bool = True, alone: bool = False
) -> _Value | FactGap:
    """A fact's read, or the gap it leaves when its answer is over the slot's size limit or,
    when ``missing``, when this credential can't read or find it. ``alone``, with no read of the
    pull request before it to fail on a bad credential (401) or a missing repository (404),
    raises those: only a refusal (403) is a gap."""

    try:
        return await read
    except GitHubError as error:
        if _over_size(error) or (
            missing
            and isinstance(error, GitHubPermissionDenied | GitHubNotFound)
            and (error.status == 403 or not alone)
        ):
            return FactGap(name, error.message)
        raise


def _check_reads(
    gh: GitHubClient, root: str, sha: str, *, alone: bool = False
) -> tuple[Awaitable[Any], ...]:
    """The reads of a commit's check runs, workflow runs and commit statuses."""

    commit = f"{root}/commits/{sha}"
    pages = {"per_page": _CHECK_RUNS_PAGE}
    return (
        _fact(
            "checks",
            gh.list(f"{commit}/check-runs", query=pages, item_key="check_runs"),
            alone=alone,
        ),
        _fact(
            "workflow_runs",
            gh.list(f"{root}/actions/runs", query={"head_sha": sha}, item_key="workflow_runs"),
            alone=alone,
        ),
        _fact("checks", gh.list(f"{commit}/status", item_key="statuses"), alone=alone),
    )


def _check_answers(
    check_runs: object, runs: object, statuses: object
) -> tuple[tuple[str, str, object], ...]:
    """``_check_reads``' answers, as ``_gaps`` takes them."""

    return (
        ("checks", "check runs", check_runs),
        ("workflow_runs", "workflow runs", runs),
        ("checks", "commit statuses", statuses),
    )


def _gaps(*answers: tuple[str, str, object]) -> list[FactGap]:
    """The gaps in these answers, each given with its fact and what it lists: the ones that
    weren't read, then the listings that were cut off."""

    unread = [answer for _, _, answer in answers if isinstance(answer, FactGap)]
    return unread + [
        FactGap(fact, f"GitHub has more {what} than were read.")
        for fact, what, answer in answers
        if isinstance(answer, Page) and not answer.complete
    ]


def _rest_checks(
    check_runs: object,
    runs: object,
    statuses: object,
    gaps: Iterable[FactGap],
    reviewer_app: str | None,
) -> PullChecks:
    """A commit's checks from ``_check_reads``' answers, incomplete with a ``checks`` gap."""

    suites = {run.get("check_suite_id"): run for run in _items(runs) if run.get("check_suite_id")}
    by_id = {run.get("id"): run for run in _items(runs)}
    ci, reviewer = _split(
        [_rest_check_run(item, suites, by_id) for item in _items(check_runs)], reviewer_app
    )
    ci.extend(_status(item) for item in _items(statuses))
    return PullChecks(tuple(ci), tuple(reviewer), all(gap.fact != "checks" for gap in gaps))


async def _connection(
    gh: GitHubClient,
    query: str,
    repository: str,
    path: tuple[str, ...],
    variables: Mapping[str, object],
) -> tuple[list[Mapping[str, Any]] | None, list[str]]:
    """Every node of the GraphQL connection at ``path``, and why any were left out. None when
    none could be read: with no reason, GitHub answered null for the connection itself. An empty
    list is GitHub saying there are none. A 401 raises: it says nothing of a permission."""

    owner, _, name = repository.partition("/")
    sent = {"owner": owner, "name": name, **variables, "cursor": None}
    nodes: list[Mapping[str, Any]] | None = None
    reasons: list[str] = []
    seen: set[object] = set()
    size = MAX_LIST_PAGE_SIZE

    def outcome() -> tuple[list[Mapping[str, Any]] | None, list[str]]:
        return (nodes or None) if reasons else nodes, reasons

    def refused(error: GraphQLError) -> bool:
        # On the way to the connection, or anywhere under it.
        on_path = all(step == at for step, at in zip(error.path, path, strict=False))
        return error.type == "FORBIDDEN" and on_path

    while True:
        try:
            answer = await gh.graphql(
                query, {**sent, "first": size}, repository=repository, accept=refused
            )
        except GitHubError as error:
            if size > 1 and page_too_slow(error):
                size //= 2
                continue
            denied = isinstance(error, GitHubPermissionDenied) and error.status == 403
            if not (denied or _over_size(error)):
                raise
            reasons.append(error.message)
            return outcome()
        found: Any = answer.data
        for step in path:
            found = (found or {}).get(step)
        page: Any = (found or {}).get("nodes")
        if answer.accepted:
            said = "; ".join(dict.fromkeys(error.message for error in answer.accepted))
            reasons.append(f"This credential can't read all of it (FORBIDDEN): {said}")
        elif page is None and (found or nodes is not None):
            reasons.append("GitHub left a page of them out without saying why.")
        elif None in (page or ()):
            reasons.append(f"GitHub left out {page.count(None)} of them without saying why.")
        if not found:
            return outcome()
        nodes = [*(nodes or ()), *(node for node in page or () if node)]
        info = found.get("pageInfo") or {}
        more = info.get("hasNextPage")
        if more is None and not answer.accepted:
            reasons.append("GitHub didn't say whether it has more of them.")
        if not more:
            return outcome()
        cursor = info.get("endCursor")
        if not cursor or cursor in seen:
            reasons.append("GitHub has more, but no new page to read them from.")
            return outcome()
        seen.add(cursor)
        sent["cursor"] = cursor


@dataclass(frozen=True)
class _Required:
    """Whether GitHub requires each check, by a check run's id or a commit status's context,
    and why any weren't answered."""

    by_check: Mapping[int | str, bool] = field(default_factory=dict)
    reasons: Sequence[str] = ()


async def _required(gh: GitHubClient, repository: str, number: int, head_sha: str) -> _Required:
    nodes, reasons = await _connection(
        gh, _REQUIRED_QUERY, repository, _REQUIRED_PATH, {"number": number, "head": head_sha}
    )
    said: dict[int | str, bool] = {
        node.get("databaseId") or node.get("context") or "": node["isRequired"]
        for node in nodes or ()
        if isinstance(node.get("isRequired"), bool)
    }
    return _Required(said, reasons)


def _with_required(
    checks: PullChecks, answer: _Required | FactGap
) -> tuple[PullChecks, list[FactGap]]:
    """The checks with what GitHub said of each. One it said nothing of, such as a check that
    started between the two reads, stays None with a gap: that isn't "not required"."""

    if isinstance(answer, FactGap):
        answer = _Required(reasons=(answer.reason,))
    by_check = answer.by_check

    def marked(found: tuple[PullCheck, ...]) -> tuple[PullCheck, ...]:
        return tuple(
            replace(check, required=by_check.get(check.name if check.id is None else check.id))
            for check in found
        )

    checks = replace(checks, ci=marked(checks.ci), reviewer=marked(checks.reviewer))
    unsaid = sum(check.required is None for check in (*checks.ci, *checks.reviewer))
    reasons = list(answer.reasons)
    if unsaid:
        reasons.append(f"GitHub didn't say whether {unsaid} check(s) are required to merge.")
    return checks, [FactGap("required_checks", reason) for reason in reasons]


async def _compare(
    gh: GitHubClient, repository: str, base: str, head_sha: str
) -> Mapping[str, Any] | FactGap:
    """GraphQL's compare of the base branch with ``head_sha``, the head commit the record
    describes: its ``aheadBy`` and ``behindBy``, without files. The compare names the commit
    itself, which a fork's pull request makes readable in the base repository too, so a head
    that moves during the read leaves these counts about the head the record names; GraphQL
    can't resolve the ``refs/pull/N/head`` ref to a commit (it answers ``null``)."""

    owner, _, name = repository.partition("/")
    answer = await gh.graphql(
        _COMPARE_QUERY,
        {"owner": owner, "name": name, "base": f"refs/heads/{base}", "head": head_sha},
        repository=repository,
        accept=_missing_or_forbidden_under(("repository", "ref")),
    )
    compared = (answer.data["repository"].get("ref") or {}).get("compare")
    if answer.accepted or not isinstance(compared, dict):
        said = "; ".join(error.message for error in answer.accepted)
        return FactGap("behind_by", said or f"GitHub has no compare of {base} with the head.")
    return compared


def _missing_or_forbidden_under(*prefixes: tuple[str, ...]) -> ErrorFilter:
    """Accept a ``NOT_FOUND`` or ``FORBIDDEN`` error under one of ``prefixes``, a fact that is
    missing or this credential can't read; nothing else."""

    accepted = [errors_under(*prefix, types=_MISSING_OR_FORBIDDEN) for prefix in prefixes]
    return lambda error: any(accept(error) for accept in accepted)


async def _nothing() -> None:
    return None


async def _all(*reads: Awaitable[Any]) -> list[Any]:
    """Every read's answer; the first failure raises once all have finished."""

    answers = await asyncio.gather(*reads, return_exceptions=True)
    for answer in answers:
        if isinstance(answer, BaseException):
            raise answer
    return answers


def _items(found: object) -> tuple[Any, ...]:
    return found.items if isinstance(found, Page) else ()


def _rest_check_run(
    item: Mapping[str, Any],
    suites: Mapping[Any, Mapping[str, Any]],
    runs: Mapping[Any, Mapping[str, Any]],
) -> PullCheck:
    output = item.get("output") or {}
    run = suites.get((item.get("check_suite") or {}).get("id"))
    return PullCheck(
        name=item.get("name") or "",
        status=item.get("status") or "",
        conclusion=item.get("conclusion"),
        app=(item.get("app") or {}).get("slug"),
        id=item.get("id"),
        workflow_run=_rest_run(item, run, runs),
        title=output.get("title"),
        summary=output.get("summary"),
        url=item.get("html_url") or item.get("details_url") or "",
        started_at=_time(item.get("started_at")),
        completed_at=_time(item.get("completed_at")),
        external_id=item.get("external_id"),
    )


def _rest_run(
    item: Mapping[str, Any], run: Mapping[str, Any] | None, runs: Mapping[Any, Mapping[str, Any]]
) -> CheckWorkflowRun | None:
    """A check run's workflow run: by its check suite, which is one attempt's, so the attempt is
    the check's; else by the run its page names, a job a rerun kept from an earlier attempt,
    whose attempt isn't known."""

    if run is not None:
        return CheckWorkflowRun(
            int(run["id"]),
            run.get("run_attempt"),
            run.get("name") or "",
            run.get("html_url") or "",
            run.get("workflow_id"),
            run.get("event") or "",
        )
    run_id = _actions_run_id(item.get("details_url"))
    if run_id is None:
        return None
    listed = runs.get(run_id) or {}
    return CheckWorkflowRun(
        run_id,
        None,
        listed.get("name") or "",
        listed.get("html_url") or "",
        listed.get("workflow_id"),
        listed.get("event") or "",
    )


def _actions_run_id(url: object) -> int | None:
    found = _ACTIONS_JOB_URL.search(url) if isinstance(url, str) else None
    return int(found.group(1)) if found else None


def _status_check(context: str, state: str, url: str | None, at: object) -> PullCheck:
    """A commit status as a check: finished once it is ``success``, ``failure`` or ``error``."""

    state = state.lower()
    finished = state in _STATUS_FINISHED
    return PullCheck(
        name=context,
        status=_FINISHED if finished else "pending",
        conclusion=state if finished else None,
        url=url or "",
        started_at=_time(at),
    )


def _status(item: Mapping[str, Any]) -> PullCheck:
    return _status_check(
        item.get("context") or "",
        item.get("state") or "",
        item.get("target_url"),
        item.get("created_at"),
    )


def _rest_review(item: Mapping[str, Any]) -> PullReview:
    return PullReview(
        id=item.get("id"),
        author=_rest_login(item.get("user")),
        state=item.get("state") or "",
        body=item.get("body") or "",
        commit_id=item.get("commit_id"),
        submitted_at=_time(item.get("submitted_at")),
        url=item.get("html_url") or "",
    )


def _rest_comment(item: Mapping[str, Any]) -> PullComment:
    return PullComment(
        id=item.get("id"),
        author=_rest_login(item.get("user")),
        body=item.get("body") or "",
        created_at=_time(item.get("created_at")),
        updated_at=_time(item.get("updated_at")),
        url=item.get("html_url") or "",
    )


def _thread(node: Mapping[str, Any]) -> tuple[PullReviewThread | None, int]:
    """A review thread, None for one only in a review its author hasn't submitted, and how many
    of its comments, at least, weren't read: every thread has one, so none read is one missing."""

    listed = node.get("comments") or {}
    read = [comment for comment in listed.get("nodes") or () if comment]
    ids = {comment.get("fullDatabaseId") for comment in read}
    root = [comment for comment in (node.get("root") or {}).get("nodes") or () if comment]
    read = [comment for comment in root if comment.get("fullDatabaseId") not in ids] + read
    unread = max((_count(listed.get("totalCount")) or len(read) + 1) - len(read), 0)
    submitted = [comment for comment in read if comment.get("state") != "PENDING"]
    if read and not submitted:
        return None, unread
    thread = PullReviewThread(
        id=node.get("id") or "",
        path=node.get("path") or "",
        line=node.get("line"),
        original_line=node.get("originalLine"),
        resolved=bool(node.get("isResolved")),
        outdated=bool(node.get("isOutdated")),
        comments=tuple(_thread_comment(comment) for comment in submitted),
    )
    return thread, unread


def _thread_comment(comment: Mapping[str, Any]) -> PullReviewComment:
    # A BigInt, which GraphQL writes as a string; its databaseId is deprecated.
    number = comment.get("fullDatabaseId")
    return PullReviewComment(
        id=int(number) if number else None,
        author=_graphql_login(comment.get("author")),
        body=comment.get("body") or "",
        created_at=_time(comment.get("createdAt")),
        updated_at=_time(comment.get("updatedAt")),
        url=comment.get("url") or "",
        commit_id=(comment.get("commit") or {}).get("oid"),
    )


def _rest_login(user: Any) -> str:
    return (user.get("login") if isinstance(user, dict) else None) or _GHOST_LOGIN


def _graphql_login(actor: Any) -> str:
    """An actor's login as REST writes it: GraphQL names a GitHub App's bot without ``[bot]``."""

    if not isinstance(actor, dict) or not actor.get("login"):
        return _GHOST_LOGIN
    login = str(actor["login"])
    if actor.get("__typename") == "Bot" and not login.endswith("[bot]"):
        return f"{login}[bot]"
    return login


def _submitted(review: PullReview) -> float:
    return review.submitted_at.timestamp() if review.submitted_at else float("inf")


def _flag(value: object) -> bool | None:
    return value if isinstance(value, bool) else None


def _count(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _time(value: object) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


async def _settled(
    gh: GitHubClient, repository: str, pulls: list[PullRequestFacts], wait: float
) -> tuple[PullRequestFacts, ...]:
    """The pull requests, those open whose ``mergeable`` was unknown read again once, up to
    ``_MERGEABLE_BATCH`` in a query. The answer is taken only for the head the record
    describes: a pull request whose head moved since keeps ``mergeable`` unknown, with a gap."""

    unsettled = [p.number for p in pulls if p.state is PullState.OPEN and p.mergeable is None]
    if not unsettled or not wait:
        return tuple(pulls)
    await _sleep(wait)
    owner, _, name = repository.partition("/")
    found: dict[str, Any] = {}
    for start in range(0, len(unsettled), _MERGEABLE_BATCH):
        fields = " ".join(
            f"p{number}: pullRequest(number: {number}) {{ headRefOid mergeable mergeStateStatus }}"
            for number in unsettled[start : start + _MERGEABLE_BATCH]
        )
        answer = await gh.graphql(
            "query Mergeable($owner: String!, $name: String!) {"
            f" repository(owner: $owner, name: $name) {{ {fields} }} }}",
            {"owner": owner, "name": name},
            repository=repository,
            accept=_under_alias,
        )
        found.update(answer.data["repository"])
    settled = []
    for pull in pulls:
        node = found.get(f"p{pull.number}")
        if node and node.get("headRefOid") != pull.head_sha:
            moved = FactGap(
                "mergeable",
                f"The head moved to {node.get('headRefOid') or 'nothing'} while {pull.head_sha} "
                "was read; its mergeability wasn't taken.",
            )
            pull = replace(pull, gaps=(*pull.gaps, moved))
        elif node:
            pull = replace(
                pull,
                mergeable=_mergeable(
                    _GRAPHQL_MERGEABLE.get(node.get("mergeable")), node.get("mergeStateStatus")
                ),
                mergeable_state=(node.get("mergeStateStatus") or "unknown").lower(),
            )
        settled.append(pull)
    return tuple(settled)


def _under_alias(error: GraphQLError) -> bool:
    """A pull request of the mergeable re-read that is gone or unreadable, which leaves it
    unknown; any other error fails the listing."""

    return (
        error.type in _MISSING_OR_FORBIDDEN
        and error.path[:1] == ("repository",)
        and len(error.path) > 1
    )


def _forbidden_by_node(accepted: Iterable[GraphQLError]) -> dict[int, tuple[int, int]]:
    """For each pull request of a page, by its index: how many of its checks this credential
    can't see, and how many of its checks' workflow runs (they need ``actions: read``). An
    error on a check's workflow run leaves the check read; any other, on the rollup, a check
    or the App that made it (which tells the reviewer's check apart), hides a check."""

    found: dict[int, tuple[int, int]] = {}
    for error in accepted:
        path = error.path
        index = path[3] if path[:3] == _NODES_PATH and len(path) > 3 else None
        if isinstance(index, int):
            found[index] = _counted(found.get(index, (0, 0)), path)
    return found


def _forbidden_under(accepted: Iterable[GraphQLError], at: Sequence[str | int]) -> tuple[int, int]:
    """``_forbidden_by_node``'s counts for the one pull request at the path ``at``."""

    found = (0, 0)
    for error in accepted:
        if len(error.path) > len(at) and tuple(error.path[: len(at)]) == tuple(at):
            found = _counted(found, error.path)
    return found


def _counted(found: tuple[int, int], path: Sequence[str | int]) -> tuple[int, int]:
    hidden, runs = found
    return (hidden, runs + 1) if "workflowRun" in path else (hidden + 1, runs)


def _updated_after(pull: PullRequestFacts, since: datetime | None) -> bool:
    if since is None or pull.updated_at is None:
        return since is None
    # GitHub gives whole seconds: an update dated the second a fraction falls in may be after it.
    second = since.replace(microsecond=0)
    return pull.updated_at > since or (second != since and pull.updated_at == second)


def _graphql_pull(
    repository: str,
    node: Mapping[str, Any],
    reviewer_app: str | None,
    forbidden: tuple[int, int],
    *,
    checks: bool,
) -> PullRequestFacts:
    commits = (node.get("commits") or {}).get("nodes") or [{}]
    commit = (commits[-1] or {}).get("commit") or {}
    # Without checks, what the node may hold of them is no answer to rely on.
    contexts = ((commit.get("statusCheckRollup") or {}).get("contexts") or {}) if checks else {}
    nodes = contexts.get("nodes") or []
    read = [context for context in nodes if context]
    total = contexts.get("totalCount") or 0
    gaps = [] if checks else [FactGap("checks", _CHECKS_NOT_READ)]
    hidden, runs = forbidden
    unreadable = max(hidden, len(nodes) - len(read))
    if unreadable:
        gaps.append(
            FactGap(
                "checks",
                f"{unreadable} check(s) on the head this credential can't read (FORBIDDEN).",
            )
        )
    if (contexts.get("pageInfo") or {}).get("hasNextPage") or total > len(nodes):
        gaps.append(
            FactGap("checks", f"GitHub has {total} checks on the head; {len(nodes)} were read.")
        )
    if runs:
        gaps.append(
            FactGap(
                "workflow_runs",
                f"{runs} check(s)' workflow run this credential can't read (FORBIDDEN; it needs "
                "actions: read).",
            )
        )
    reviews = node.get("reviews") or {}
    if (reviews.get("pageInfo") or {}).get("hasPreviousPage"):
        gaps.append(FactGap("reviews", f"Only the latest {_LIST_REVIEWS} reviews were read."))
    ci, reviewer = _split([_graphql_check(context) for context in read], reviewer_app)
    requested = [
        (request or {}).get("requestedReviewer") or {}
        for request in (node.get("reviewRequests") or {}).get("nodes") or ()
    ]
    state = (node.get("state") or "OPEN").lower()
    return PullRequestFacts(
        repository=repository,
        number=int(node["number"]),
        title=node.get("title") or "",
        url=node.get("url") or "",
        author=_graphql_login(node.get("author")),
        state=PullState(state),
        draft=bool(node.get("isDraft")),
        labels=tuple(
            label["name"] for label in (node.get("labels") or {}).get("nodes") or () if label
        ),
        base=node.get("baseRefName") or "",
        head_ref=node.get("headRefName") or "",
        head_sha=node.get("headRefOid") or commit.get("oid") or "",
        head_committed_at=_time(commit.get("committedDate")),
        created_at=_time(node.get("createdAt")),
        updated_at=_time(node.get("updatedAt")),
        merged_at=_time(node.get("mergedAt")),
        merged_by=_graphql_login(node["mergedBy"]) if node.get("mergedBy") else None,
        assignees=tuple(
            _graphql_login(user) for user in (node.get("assignees") or {}).get("nodes") or ()
        ),
        requested_reviewers=tuple(
            _graphql_login(reviewer) for reviewer in requested if reviewer.get("login")
        ),
        requested_teams=tuple(reviewer["slug"] for reviewer in requested if reviewer.get("slug")),
        mergeable=_mergeable(
            _GRAPHQL_MERGEABLE.get(node.get("mergeable")), node.get("mergeStateStatus")
        ),
        mergeable_state=(node.get("mergeStateStatus") or "unknown").lower(),
        behind_by=None,
        ahead_by=None,
        checks=PullChecks(tuple(ci), tuple(reviewer), all(gap.fact != "checks" for gap in gaps)),
        reviews=tuple(
            sorted(
                (_graphql_review(review) for review in reviews.get("nodes") or () if review),
                key=_submitted,
            )
        ),
        comments=None,
        gaps=tuple(gaps),
        head_repository=(node.get("headRepository") or {}).get("nameWithOwner") or "",
        author_association=node.get("authorAssociation"),
    )


def _graphql_check(context: Mapping[str, Any]) -> PullCheck:
    if context.get("__typename") == "StatusContext":
        return _status_check(
            context.get("context") or "",
            context.get("state") or "",
            context.get("targetUrl"),
            context.get("createdAt"),
        )
    suite = context.get("checkSuite") or {}
    run = suite.get("workflowRun") or {}
    conclusion = context.get("conclusion")
    return PullCheck(
        name=context.get("name") or "",
        status=(context.get("status") or "").lower(),
        conclusion=conclusion.lower() if isinstance(conclusion, str) else None,
        app=(suite.get("app") or {}).get("slug"),
        id=context.get("databaseId"),
        workflow_run=CheckWorkflowRun(
            id=int(run["databaseId"]),
            url=run.get("url") or "",
            workflow_id=(run.get("workflow") or {}).get("databaseId"),
            event=run.get("event") or "",
        )
        if run.get("databaseId")
        else _listed_run(context.get("detailsUrl")),
        title=context.get("title"),
        url=context.get("detailsUrl") or "",
        started_at=_time(context.get("startedAt")),
        completed_at=_time(context.get("completedAt")),
        external_id=context.get("externalId"),
    )


def _listed_run(url: object) -> CheckWorkflowRun | None:
    """The workflow run a check's page names, when its own wasn't readable."""

    run_id = _actions_run_id(url)
    return None if run_id is None else CheckWorkflowRun(run_id)


def _graphql_review(review: Mapping[str, Any]) -> PullReview:
    return PullReview(
        id=review.get("databaseId"),
        author=_graphql_login(review.get("author")),
        state=review.get("state") or "",
        body=None,
        commit_id=(review.get("commit") or {}).get("oid"),
        submitted_at=_time(review.get("submittedAt")),
        url=review.get("url") or "",
    )

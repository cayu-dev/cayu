"""The pull request read model: every fact of one pull request through REST, a listing through
GraphQL, what the check words mean, and a fact that can't be read reported on its own."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from tests.connector_broker_support import Answer, FakeBroker, Refusal, Sent

from cayu.connectors import github
from cayu.connectors.github import pulls as pulls_module
from cayu.connectors.github.pulls import CheckState, CheckWorkflowRun, PullCheck, PullChecks
from cayu.connectors.github.testing import FakeGitHub

REPO = "acme/widgets"
SHA = "a" * 40
ROOT = f"/repos/{REPO}"
REVIEWER = "acme-reviewer"
FORBIDDEN_CHECK = "Resource not accessible by integration"
GRAPHQL = "/graphql"
TOO_LARGE = Refusal(502, "upstream_response_too_large", "The answer is over 5 MiB.")


def _compared(compare: dict[str, int] | None) -> dict[str, Any]:
    """GraphQL's compare of the base branch with the pull request's head."""

    return {"data": {"repository": {"ref": None if compare is None else {"compare": compare}}}}


def _graphql_error(kind: str, *path: str | int) -> dict[str, Any]:
    return {"type": kind, "message": f"{kind} here", "path": list(path)}


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Every wait the read model makes, recorded instead of slept."""

    waited: list[float] = []

    async def record(seconds: float) -> None:
        waited.append(seconds)

    monkeypatch.setattr(pulls_module, "_sleep", record)
    return waited


def _at(day: int, hour: int = 9) -> str:
    return f"2026-11-{day:02d}T{hour:02d}:00:00Z"


def _when(day: int, hour: int = 9) -> datetime:
    return datetime(2026, 11, day, hour, tzinfo=UTC)


def _pull(**overrides: Any) -> dict[str, Any]:
    return {
        "number": 7,
        "title": "Add widgets",
        "html_url": f"https://github.com/{REPO}/pull/7",
        "state": "open",
        "draft": False,
        "user": {"login": "acme-agent[bot]", "type": "Bot"},
        "labels": [{"name": "P0"}, {"name": "review: 4/5"}],
        "base": {"ref": "release/1.x"},
        "head": {"ref": "bot/widgets", "sha": SHA},
        "created_at": _at(10),
        "updated_at": _at(11),
        "merged_at": None,
        "merged_by": None,
        "assignees": [{"login": "ana"}],
        "requested_reviewers": [{"login": "ben"}],
        "requested_teams": [{"slug": "core"}],
        "mergeable": True,
        "mergeable_state": "clean",
        **overrides,
    }


def _check_run(
    run_id: int, name: str, conclusion: str | None, *, app: str = "github-actions", suite: int = 11
) -> dict[str, Any]:
    return {
        "id": run_id,
        "name": name,
        "status": "completed" if conclusion else "in_progress",
        "conclusion": conclusion,
        "app": {"slug": app},
        "check_suite": {"id": suite},
        "html_url": f"https://github.com/{REPO}/runs/{run_id}",
        "started_at": _at(11, 8),
        "completed_at": _at(11, 9) if conclusion else None,
        "output": {"title": None, "summary": None},
    }


def _routes(**changes: Answer | Refusal | Callable[[Sent], Answer]) -> dict[str, Any]:
    """Every GET a full read sends, by path, with GitHub's answers."""

    reviewer_check = _check_run(4, "Review", "success", app=REVIEWER, suite=12)
    reviewer_check["output"] = {"title": "5/5 · ready", "summary": "**Merge readiness: 5/5**"}
    routes: dict[str, Any] = {
        f"{ROOT}/pulls/7": Answer(body=_pull()),
        GRAPHQL: Answer(body=_compared({"aheadBy": 2, "behindBy": 3})),
        f"{ROOT}/git/commits/{SHA}": Answer(body={"committer": {"date": _at(11, 8)}}),
        f"{ROOT}/commits/{SHA}/check-runs": Answer(
            body={
                "total_count": 4,
                "check_runs": [
                    _check_run(1, "test", "failure"),
                    _check_run(2, "lint", "success"),
                    # A workflow job may take the reviewer's name: it is still CI.
                    _check_run(3, REVIEWER, "success"),
                    reviewer_check,
                ],
            }
        ),
        f"{ROOT}/actions/runs": Answer(
            body={
                "workflow_runs": [
                    {
                        "id": 901,
                        "check_suite_id": 11,
                        "run_attempt": 2,
                        "name": "CI",
                        "workflow_id": 77,
                        "event": "pull_request",
                        "html_url": f"https://github.com/{REPO}/actions/runs/901",
                    }
                ]
            }
        ),
        f"{ROOT}/commits/{SHA}/status": Answer(
            body={
                "state": "pending",
                "statuses": [
                    {"context": "ci/legacy", "state": "success", "target_url": None},
                    {"context": "deploy/preview", "state": "pending", "target_url": None},
                ],
            }
        ),
        f"{ROOT}/pulls/7/reviews": Answer(
            body=[
                _review(1, "acme-reviewer[bot]", "COMMENTED", _at(11, 10), body="3/5"),
                _review(2, "ana", "APPROVED", _at(11, 11)),
                _review(3, "acme-reviewer[bot]", "COMMENTED", _at(11, 12), body="4/5"),
                _review(4, "me", "PENDING", None),
            ]
        ),
        f"{ROOT}/issues/7/comments": Answer(
            body=[
                {
                    "id": 50,
                    "user": None,
                    "body": "@acme-reviewer review",
                    "created_at": _at(11, 13),
                    "updated_at": _at(11, 13),
                    "html_url": "https://github.com/c/50",
                }
            ]
        ),
    }
    routes.update(changes)
    return routes


def _review(
    review_id: int, login: str, state: str, at: str | None, *, body: str = ""
) -> dict[str, Any]:
    return {
        "id": review_id,
        "user": {"login": login},
        "state": state,
        "body": body,
        "commit_id": SHA,
        "submitted_at": at,
        "html_url": f"https://github.com/r/{review_id}",
    }


def _rest(routes: Mapping[str, Any]) -> FakeBroker:
    def connector(sent: Sent) -> Answer | Refusal:
        found = routes.get(sent.path)
        if found is None:
            return Answer(status=404, body={"message": "Not Found"})
        return found(sent) if callable(found) else found

    return FakeBroker(connector)


def _read(broker: FakeBroker, **kwargs: Any) -> github.PullRequestFacts:
    gh = github.GitHubClient(broker.client, read_retries=0)
    return asyncio.run(github.read_pull(gh, REPO, 7, **kwargs))


def test_read_pull_answers_every_fact_through_rest() -> None:
    broker = _rest(_routes())
    facts = _read(broker, reviewer_app=REVIEWER)

    assert (facts.number, facts.title, facts.author) == (7, "Add widgets", "acme-agent[bot]")
    assert facts.state is github.PullState.OPEN and not facts.draft
    assert facts.labels == ("P0", "review: 4/5")
    assert (facts.base, facts.head_ref, facts.head_sha) == ("release/1.x", "bot/widgets", SHA)
    assert facts.head_committed_at == _when(11, 8)
    assert (facts.created_at, facts.updated_at, facts.merged_at) == (_when(10), _when(11), None)
    assert facts.assignees == ("ana",) and facts.requested_reviewers == ("ben",)
    assert facts.requested_teams == ("core",)
    assert (facts.mergeable, facts.mergeable_state) == (True, "clean")
    assert (facts.behind_by, facts.ahead_by) == (3, 2)
    assert facts.gaps == ()

    checks = facts.checks
    assert [check.name for check in checks.ci] == [
        "test",
        "lint",
        REVIEWER,
        "ci/legacy",
        "deploy/preview",
    ]
    assert [check.name for check in checks.reviewer] == ["Review"]
    assert checks.reviewer[0].title == "5/5 · ready"
    failed = checks.failed
    assert [check.name for check in failed] == ["test"] and checks.failed_names == ("test",)
    assert failed[0].id == 1 and failed[0].app == "github-actions"
    assert failed[0].workflow_run == github.CheckWorkflowRun(
        901, 2, "CI", f"https://github.com/{REPO}/actions/runs/901", 77, "pull_request"
    )
    assert [check.name for check in checks.running] == ["deploy/preview"]
    assert checks.complete and checks.state is CheckState.FAILED

    assert [(review.id, review.author) for review in facts.reviews] == [
        (1, "acme-reviewer[bot]"),
        (2, "ana"),
        (3, "acme-reviewer[bot]"),
    ]
    # The reviewer's comment-only reviews stand for nothing; ana's approval stands.
    assert [review.id for review in facts.latest_reviews] == [2]
    assert facts.comments is not None
    assert [(comment.author, comment.body) for comment in facts.comments] == [
        ("ghost", "@acme-reviewer review")
    ]

    assert {sent.method for sent in broker.sent if sent.path != GRAPHQL} == {"GET"}
    assert {sent.headers["x-cayu-github-repository"] for sent in broker.sent} == {REPO}
    by_path = {sent.path: sent for sent in broker.sent}
    compare = by_path[GRAPHQL].json()
    assert "query PullRequestCompare" in compare["query"]
    assert compare["variables"]["base"] == "refs/heads/release/1.x"
    assert compare["variables"]["head"] == SHA
    assert by_path[f"{ROOT}/commits/{SHA}/check-runs"].query["per_page"] == "30"
    assert by_path[f"{ROOT}/actions/runs"].query["head_sha"] == SHA


def test_without_a_reviewer_app_every_check_is_ci_and_comments_can_be_left_out() -> None:
    broker = _rest(_routes())
    facts = _read(broker, comments=False)

    assert facts.checks.reviewer == ()
    assert "Review" in [check.name for check in facts.checks.ci]
    assert facts.comments is None
    assert f"{ROOT}/issues/7/comments" not in [sent.path for sent in broker.sent]


def test_a_read_only_client_reads_a_whole_pull() -> None:
    gh = github.GitHubClient(_rest(_routes()).client).read_only_view()
    facts = asyncio.run(github.read_pull(gh, REPO, 7))

    assert facts.number == 7 and gh.refused == ()


def test_read_pull_answers_the_description_fork_and_repository_with_no_extra_read() -> None:
    fake = FakeGitHub()
    fake.add_repository(REPO, default_branch="trunk", private=False)
    fake.add_pull(REPO, 7, body="Adds widgets.", base="trunk", head_repository="ana/widgets")
    fake.add_pull(REPO, 8)

    gh = fake.client()
    forked = asyncio.run(github.read_pull(gh, REPO, 7))
    own = asyncio.run(github.read_pull(gh, REPO, 8, comments=False))

    assert (forked.body, forked.head_repository) == ("Adds widgets.", "ana/widgets")
    assert (forked.default_branch, forked.private) == ("trunk", False)
    assert (own.body, own.head_repository) == ("", REPO)
    assert [call.path for call in fake.requests].count(f"{ROOT}/pulls/7") == 1
    assert not fake.unanswered


def test_read_pull_answers_a_deleted_fork_and_an_internal_repository() -> None:
    fake = FakeGitHub()
    fake.add_repository(REPO, private=False, internal=True)
    fake.add_pull(REPO, 7, head_repository="ana/widgets", head_repository_deleted=True)

    pull = asyncio.run(github.read_pull(fake.client(), REPO, 7, comments=False))

    assert (pull.head_repository, pull.private) == ("", True)
    assert not fake.unanswered


def test_a_payload_without_them_leaves_the_repository_facts_unknown() -> None:
    pull = _read(_rest(_routes()))
    assert (pull.head_repository, pull.default_branch, pull.private) == ("", "", None)


def test_unknown_mergeability_is_read_again_once_after_the_wait(waits: list[float]) -> None:
    answers = iter([_pull(mergeable=None, mergeable_state="unknown"), _pull()])
    broker = _rest(_routes(**{f"{ROOT}/pulls/7": lambda _: Answer(body=next(answers))}))
    facts = _read(broker)

    assert (facts.mergeable, facts.mergeable_state) == (True, "clean")
    assert waits == [github.MERGEABLE_WAIT_SECONDS]
    assert [sent.path for sent in broker.sent].count(f"{ROOT}/pulls/7") == 2


def test_mergeability_still_unknown_after_the_wait_stays_unknown(waits: list[float]) -> None:
    unknown = Answer(body=_pull(mergeable=None, mergeable_state="unknown"))
    broker = _rest(_routes(**{f"{ROOT}/pulls/7": unknown}))
    facts = _read(broker, mergeable_wait_seconds=5)

    assert (facts.mergeable, facts.mergeable_state) == (None, "unknown")
    assert waits == [5]
    assert [sent.path for sent in broker.sent].count(f"{ROOT}/pulls/7") == 2


@pytest.mark.parametrize(
    ("pull", "wait"),
    [
        (_pull(state="closed", mergeable=None), 2.0),
        (_pull(mergeable=None), 0),
    ],
)
def test_a_closed_pull_or_no_wait_is_not_read_again(
    waits: list[float], pull: dict[str, Any], wait: float
) -> None:
    broker = _rest(_routes(**{f"{ROOT}/pulls/7": Answer(body=pull)}))
    facts = _read(broker, mergeable_wait_seconds=wait)

    assert facts.mergeable is None and waits == []


def test_a_merged_pull_reads_as_merged_and_a_dirty_one_as_conflicting() -> None:
    merged = _pull(state="closed", merged_at=_at(12), merged_by={"login": "ana"})
    facts = _read(_rest(_routes(**{f"{ROOT}/pulls/7": Answer(body=merged)})))
    assert facts.state is github.PullState.MERGED
    assert (facts.merged_at, facts.merged_by) == (_when(12), "ana")

    dirty = _pull(mergeable=True, mergeable_state="dirty")
    facts = _read(_rest(_routes(**{f"{ROOT}/pulls/7": Answer(body=dirty)})))
    assert (facts.mergeable, facts.mergeable_state) == (False, "dirty")


def test_a_fact_this_credential_cant_read_is_a_gap_and_the_rest_stands() -> None:
    denied = Answer(status=403, body={"message": FORBIDDEN_CHECK})
    passing = Answer(
        body={"check_runs": [_check_run(1, "test", "success"), _check_run(2, "lint", "success")]}
    )
    routes = _routes(
        **{
            f"{ROOT}/actions/runs": denied,
            f"{ROOT}/commits/{SHA}/status": denied,
            f"{ROOT}/commits/{SHA}/check-runs": passing,
        }
    )
    routes[GRAPHQL] = Answer(body=_compared(None))
    facts = _read(_rest(routes))

    assert [gap.fact for gap in facts.gaps] == ["behind_by", "workflow_runs", "checks"]
    assert FORBIDDEN_CHECK in facts.gaps[1].reason
    assert (facts.behind_by, facts.ahead_by) == (None, None)
    assert all(check.workflow_run is None for check in facts.checks.ci)
    assert not facts.checks.complete
    assert facts.checks.state is CheckState.UNKNOWN
    assert facts.head_committed_at == _when(11, 8)


def test_checks_refused_on_both_routes_leave_one_checks_gap() -> None:
    denied = Answer(status=403, body={"message": FORBIDDEN_CHECK})
    routes = _routes(
        **{
            f"{ROOT}/actions/runs": denied,
            f"{ROOT}/commits/{SHA}/status": denied,
            f"{ROOT}/commits/{SHA}/check-runs": denied,
        }
    )
    facts = _read(_rest(routes))

    assert [gap.fact for gap in facts.gaps] == ["checks", "workflow_runs"]
    checks = facts.gaps[0].reason
    assert "/check-runs:" in checks and "/status:" in checks
    assert facts.checks.state is CheckState.UNKNOWN


def test_a_failure_stands_when_some_checks_were_not_read() -> None:
    routes = _routes(**{f"{ROOT}/commits/{SHA}/status": Answer(status=403, body={})})
    facts = _read(_rest(routes))

    assert not facts.checks.complete and facts.checks.state is CheckState.FAILED


def test_check_runs_on_several_pages_are_all_read() -> None:
    def page(sent: Sent) -> Answer:
        link = f'<https://api.github.com{ROOT}/commits/{SHA}/check-runs?page=2>; rel="next"'
        if sent.query.get("page") == ["2"]:
            return Answer(body={"check_runs": [_check_run(2, "lint", "success")]})
        return Answer(
            body={"check_runs": [_check_run(1, "test", "success")]}, headers={"link": link}
        )

    facts = _read(_rest(_routes(**{f"{ROOT}/commits/{SHA}/check-runs": page})))

    assert [check.name for check in facts.checks.ci][:2] == ["test", "lint"]
    assert facts.checks.complete


@pytest.mark.parametrize(
    ("failure", "error"),
    [
        (Answer(status=500, body={"message": "Server Error"}), github.GitHubUnavailable),
        (
            Answer(status=429, body={"message": "slow down"}, headers={"retry-after": "600"}),
            github.GitHubRateLimited,
        ),
    ],
)
def test_an_outage_or_rate_limit_still_fails_the_read(
    failure: Answer, error: type[github.GitHubError]
) -> None:
    with pytest.raises(error):
        _read(_rest(_routes(**{f"{ROOT}/pulls/7/reviews": failure})))


def test_a_missing_base_branch_is_a_gap_on_the_compare() -> None:
    missing = _compared(None)
    missing["errors"] = [_graphql_error("NOT_FOUND", "repository", "ref")]
    facts = _read(_rest(_routes(**{GRAPHQL: Answer(body=missing)})))

    assert facts.behind_by is None and [gap.fact for gap in facts.gaps] == ["behind_by"]


@pytest.mark.parametrize(
    ("kind", "error"),
    [("INTERNAL", github.GitHubGraphQLFailed), ("RATE_LIMITED", github.GitHubRateLimited)],
)
def test_a_github_failure_on_the_compare_still_fails_the_read(
    kind: str, error: type[github.GitHubError]
) -> None:
    failed = _compared(None)
    failed["errors"] = [_graphql_error(kind, "repository", "ref", "compare")]
    broker = _rest(_routes(**{GRAPHQL: Answer(body=failed)}))
    gh = github.GitHubClient(broker.client, read_retries=0, max_rate_limit_wait_seconds=0)
    with pytest.raises(error):
        asyncio.run(github.read_pull(gh, REPO, 7))


def test_an_answer_over_the_slots_size_limit_is_a_gap_on_that_fact() -> None:
    routes = _routes(
        **{
            GRAPHQL: TOO_LARGE,
            f"{ROOT}/commits/{SHA}/check-runs": TOO_LARGE,
            f"{ROOT}/pulls/7/reviews": TOO_LARGE,
            f"{ROOT}/issues/7/comments": TOO_LARGE,
        }
    )
    facts = _read(_rest(routes))

    assert [gap.fact for gap in facts.gaps] == ["behind_by", "checks", "reviews", "comments"]
    assert "upstream_response_too_large" in facts.gaps[0].reason
    assert (facts.behind_by, facts.reviews, facts.comments) == (None, (), None)
    assert facts.checks.state is CheckState.UNKNOWN
    assert facts.head_committed_at == _when(11, 8)


def test_a_comment_only_review_leaves_an_approval_standing() -> None:
    reviews = Answer(
        body=[
            _review(1, "alice", "APPROVED", _at(11, 10)),
            _review(2, "alice", "COMMENTED", _at(11, 11)),
            _review(3, "bob", "CHANGES_REQUESTED", _at(11, 12)),
            _review(4, "bob", "DISMISSED", _at(11, 13)),
        ]
    )
    facts = _read(_rest(_routes(**{f"{ROOT}/pulls/7/reviews": reviews})))

    assert [review.id for review in facts.reviews] == [1, 2, 3, 4]
    assert [(review.author, review.state) for review in facts.latest_reviews] == [
        ("alice", "APPROVED"),
        ("bob", "DISMISSED"),
    ]


def test_a_job_kept_from_an_earlier_attempt_names_its_run_without_an_attempt() -> None:
    kept = _check_run(5, "build", "success", suite=10)
    kept["details_url"] = f"https://github.com/{REPO}/actions/runs/901/job/5"
    rerun = _check_run(1, "test", "success")
    runs = {f"{ROOT}/commits/{SHA}/check-runs": Answer(body={"check_runs": [kept, rerun]})}
    build, test = _read(_rest(_routes(**runs))).checks.ci[:2]

    assert build.workflow_run == github.CheckWorkflowRun(
        901, None, "CI", f"https://github.com/{REPO}/actions/runs/901", 77, "pull_request"
    )
    assert test.workflow_run is not None and test.workflow_run.attempt == 2


def test_the_pull_itself_missing_fails_the_read() -> None:
    routes = _routes()
    del routes[f"{ROOT}/pulls/7"]
    with pytest.raises(github.GitHubNotFound):
        _read(_rest(routes))


def _ci(name: str, status: str = "completed", conclusion: str | None = "success") -> PullCheck:
    return PullCheck(name=name, status=status, conclusion=conclusion)


@pytest.mark.parametrize(
    ("checks", "state"),
    [
        (PullChecks(), CheckState.NONE),
        (PullChecks(reviewer=(_ci("review", "in_progress", None),)), CheckState.NONE),
        (
            PullChecks((_ci("a"), _ci("b", conclusion="skipped"), _ci("c", conclusion="neutral"))),
            CheckState.GREEN,
        ),
        (PullChecks((_ci("a"), _ci("b", "queued", None))), CheckState.RUNNING),
        (
            PullChecks((_ci("a", conclusion="cancelled"), _ci("b", "queued", None))),
            CheckState.FAILED,
        ),
        (PullChecks((_ci("a", conclusion="stale"),)), CheckState.FAILED),
        (PullChecks((_ci("a", conclusion="action_required"),)), CheckState.FAILED),
        (PullChecks((_ci("a"),), complete=False), CheckState.UNKNOWN),
        (PullChecks(complete=False), CheckState.UNKNOWN),
        (PullChecks((_ci("a", conclusion="timed_out"),), complete=False), CheckState.FAILED),
    ],
)
def test_what_the_check_words_mean(checks: PullChecks, state: CheckState) -> None:
    assert checks.state is state


def _job(
    name: str,
    run: int,
    conclusion: str | None = "success",
    *,
    workflow: int | None = 77,
    event: str = "pull_request",
) -> PullCheck:
    return PullCheck(
        name=name,
        status="completed" if conclusion else "in_progress",
        conclusion=conclusion,
        app="github-actions",
        workflow_run=CheckWorkflowRun(run, workflow_id=workflow, event=event),
    )


def test_a_cancelled_run_replaced_by_a_later_run_of_its_workflow_does_not_fail() -> None:
    # Two events for one push start two runs; the concurrency group cancels the earlier. A
    # matrix job cancelled before it started keeps its unexpanded name, so names can't pair.
    cancelled = (
        _job("test (${{ matrix.python }})", 900, "cancelled"),
        _job("lint", 900, "cancelled"),
    )
    checks = PullChecks((*cancelled, _job("test (3.13)", 901), _job("lint", 901)))

    assert checks.superseded == cancelled
    assert checks.failed == () and checks.failed_names == ()
    assert checks.state is CheckState.GREEN
    assert all(check.failed for check in cancelled)


@pytest.mark.parametrize(
    ("ci", "state", "failed"),
    [
        # The later run decides: still running, or broken.
        ((_job("lint", 900, "cancelled"), _job("lint", 901, None)), CheckState.RUNNING, ()),
        (
            (_job("lint", 900, "cancelled"), _job("lint", 901, "failure")),
            CheckState.FAILED,
            ("lint",),
        ),
        # The newest run's own cancelled check fails, whatever an earlier run did.
        ((_job("lint", 900), _job("lint", 901, "cancelled")), CheckState.FAILED, ("lint",)),
        # Only cancelled is left out: an earlier run's failure stands.
        ((_job("lint", 900, "failure"), _job("lint", 901)), CheckState.FAILED, ("lint",)),
        # Another workflow's later run replaces nothing.
        (
            (_job("lint", 900, "cancelled"), _job("docs", 901, workflow=78)),
            CheckState.FAILED,
            ("lint",),
        ),
        # Nor does a run whose workflow wasn't read.
        (
            (_job("lint", 900, "cancelled", workflow=None), _job("lint", 901, workflow=None)),
            CheckState.FAILED,
            ("lint",),
        ),
        (
            (_job("lint", 900, "cancelled"), _job("lint", 901, workflow=None)),
            CheckState.FAILED,
            ("lint",),
        ),
        # A run another event started can run other jobs, so it replaces nothing.
        (
            (_job("lint", 900, "cancelled"), _job("lint", 901, event="workflow_dispatch")),
            CheckState.FAILED,
            ("lint",),
        ),
        # Nor does a run whose event wasn't read.
        (
            (_job("lint", 900, "cancelled", event=""), _job("lint", 901, event="")),
            CheckState.FAILED,
            ("lint",),
        ),
    ],
)
def test_only_a_later_run_of_the_same_workflow_replaces_a_cancelled_check(
    ci: tuple[PullCheck, ...], state: CheckState, failed: tuple[str, ...]
) -> None:
    checks = PullChecks(ci)

    assert (checks.state, checks.failed_names) == (state, failed)


def test_a_cancelled_check_of_another_app_is_not_replaced_by_an_actions_run() -> None:
    other = PullCheck(
        "lint",
        "completed",
        "cancelled",
        app="buildbot",
        workflow_run=CheckWorkflowRun(900, workflow_id=77, event="pull_request"),
    )

    assert PullChecks((other, _job("lint", 901))).failed_names == ("lint",)


def test_read_pull_refuses_a_bad_number_or_wait() -> None:
    gh = github.GitHubClient(_rest({}).client)
    with pytest.raises(ValueError, match="positive"):
        asyncio.run(github.read_pull(gh, REPO, 0))
    with pytest.raises(ValueError, match="negative"):
        asyncio.run(github.read_pull(gh, REPO, 7, mergeable_wait_seconds=-1))


# The GraphQL listing.


def _actor(login: str, kind: str = "User") -> dict[str, str]:
    return {"__typename": kind, "login": login}


def _context_run(name: str, conclusion: str | None, app: str = "github-actions") -> dict[str, Any]:
    return {
        "__typename": "CheckRun",
        "databaseId": 100 + len(name),
        "name": name,
        "status": "COMPLETED" if conclusion else "IN_PROGRESS",
        "conclusion": conclusion,
        "title": None,
        "detailsUrl": f"https://github.com/{REPO}/actions/runs/901/job/{100 + len(name)}",
        "startedAt": _at(11, 8),
        "completedAt": _at(11, 9) if conclusion else None,
        "checkSuite": {
            "app": {"slug": app},
            "workflowRun": {
                "databaseId": 901,
                "url": "https://run",
                "event": "pull_request",
                "workflow": {"databaseId": 77},
            }
            if app == "github-actions"
            else None,
        },
    }


def _node(number: int, updated: str = _at(11), **overrides: Any) -> dict[str, Any]:
    contexts = overrides.pop(
        "contexts", [_context_run("test", "SUCCESS"), _context_run("Review", "SUCCESS", REVIEWER)]
    )
    return {
        "number": number,
        "title": f"Pull {number}",
        "url": f"https://github.com/{REPO}/pull/{number}",
        "state": "OPEN",
        "isDraft": False,
        "createdAt": _at(10),
        "updatedAt": updated,
        "mergedAt": None,
        "mergeable": "MERGEABLE",
        "mergeStateStatus": "CLEAN",
        "baseRefName": "main",
        "headRefName": f"feature/{number}",
        "headRefOid": SHA,
        "author": _actor("acme-agent", "Bot"),
        "mergedBy": None,
        "labels": {"nodes": [{"name": "P0"}]},
        "assignees": {"nodes": [_actor("ana")]},
        "reviewRequests": {
            "nodes": [
                {"requestedReviewer": _actor("acme-reviewer", "Bot")},
                {"requestedReviewer": {"__typename": "Team", "slug": "core"}},
            ]
        },
        "reviews": {
            "pageInfo": {"hasPreviousPage": False},
            "nodes": [
                {
                    "databaseId": 70,
                    "state": "COMMENTED",
                    "submittedAt": _at(11, 10),
                    "url": "https://github.com/r/70",
                    "author": _actor("acme-reviewer", "Bot"),
                    "commit": {"oid": SHA},
                }
            ],
        },
        "commits": {
            "nodes": [
                {
                    "commit": {
                        "oid": SHA,
                        "committedDate": _at(11, 8),
                        "statusCheckRollup": {
                            "contexts": {
                                "totalCount": len(contexts),
                                "pageInfo": {"hasNextPage": False},
                                "nodes": contexts,
                            }
                        },
                    }
                }
            ]
        },
        **overrides,
    }


def _page(nodes: list[dict[str, Any]], *, more: bool = False, cursor: str = "c1") -> dict[str, Any]:
    return {
        "repository": {
            "pullRequests": {
                "pageInfo": {"hasNextPage": more, "endCursor": cursor},
                "nodes": nodes,
            }
        }
    }


def _graphql(pages: list[dict[str, Any]], mergeable: dict[str, Any] | None = None) -> FakeBroker:
    """GitHub's GraphQL API: the listing's pages in turn, and the mergeable re-read."""

    queue = list(pages)

    def connector(sent: Sent) -> Answer:
        assert (sent.method, sent.path) == ("POST", "/graphql")
        if "query Mergeable" in sent.json()["query"]:
            return Answer(body={"data": {"repository": mergeable or {}}})
        return Answer(body=queue.pop(0))

    return FakeBroker(connector)


def _list(broker: FakeBroker, **kwargs: Any) -> github.PullRequestList:
    gh = github.GitHubClient(broker.client, read_retries=0)
    return asyncio.run(github.list_pulls(gh, REPO, **kwargs))


def _queries(broker: FakeBroker) -> list[dict[str, Any]]:
    return [sent.json() for sent in broker.sent]


def test_list_pulls_reads_open_pulls_with_bot_logins_as_rest_writes_them() -> None:
    broker = _graphql([{"data": _page([_node(7)])}])
    listing = _list(broker, reviewer_app=REVIEWER)

    assert listing.complete
    (pull,) = listing.pulls
    assert pull.author == "acme-agent[bot]"
    assert pull.state is github.PullState.OPEN
    assert pull.requested_reviewers == ("acme-reviewer[bot]",)
    assert pull.requested_teams == ("core",) and pull.assignees == ("ana",)
    assert [(review.author, review.body) for review in pull.reviews] == [
        ("acme-reviewer[bot]", None)
    ]
    assert (pull.mergeable, pull.mergeable_state) == (True, "clean")
    assert pull.head_committed_at == _when(11, 8)
    assert (pull.behind_by, pull.comments) == (None, None)
    assert [check.name for check in pull.checks.ci] == ["test"]
    assert [check.name for check in pull.checks.reviewer] == ["Review"]
    assert pull.checks.ci[0].workflow_run == github.CheckWorkflowRun(
        901, None, "", "https://run", 77, "pull_request"
    )
    assert pull.checks.state is CheckState.GREEN and pull.gaps == ()
    (query,) = _queries(broker)
    assert query["variables"]["states"] == ["OPEN"] and query["variables"]["first"] == 20
    # Small enough for GitHub's timeouts and the slot's 5 MiB: no check summaries or workflow
    # names (only each run's workflow id and event, which tell a replaced run's cancelled
    # checks), and the viewer's own pending review left out.
    assert "summary" not in query["query"]
    assert "databaseId url event workflow { databaseId }" in query["query"]
    assert "states: [APPROVED, CHANGES_REQUESTED, COMMENTED, DISMISSED]" in query["query"]
    assert query["variables"]["owner"] == "acme" and query["variables"]["name"] == "widgets"


def test_list_pulls_reads_forks_and_the_repository_but_no_description() -> None:
    page = _page([_node(7, headRepository={"nameWithOwner": "ana/widgets"}), _node(8)])
    page["repository"].update(isPrivate=True, defaultBranchRef={"name": "trunk"})
    forked, own = _list(_graphql([{"data": page}])).pulls

    assert (forked.head_repository, forked.default_branch, forked.private) == (
        "ana/widgets",
        "trunk",
        True,
    )
    assert (own.head_repository, own.body) == ("", None)


def test_one_forbidden_check_run_leaves_only_that_pulls_checks_unknown() -> None:
    hidden = _node(7, contexts=[_context_run("test", "SUCCESS"), None])
    answer = {
        "data": _page([hidden, _node(9)]),
        "errors": [
            {
                "type": "FORBIDDEN",
                "message": FORBIDDEN_CHECK,
                "path": [
                    "repository",
                    "pullRequests",
                    "nodes",
                    0,
                    "commits",
                    "nodes",
                    0,
                    "commit",
                    "statusCheckRollup",
                    "contexts",
                    "nodes",
                    1,
                ],
            }
        ],
    }
    first, second = _list(_graphql([answer])).pulls

    assert first.checks.state is CheckState.UNKNOWN
    assert [gap.fact for gap in first.gaps] == ["checks"]
    assert "FORBIDDEN" in first.gaps[0].reason
    assert second.checks.state is CheckState.GREEN and second.gaps == ()


def _forbidden(*path: str | int) -> dict[str, Any]:
    nodes = ["repository", "pullRequests", "nodes", 0, "commits", "nodes", 0, "commit"]
    return {"type": "FORBIDDEN", "message": FORBIDDEN_CHECK, "path": [*nodes, *path]}


def test_without_actions_read_the_checks_stand_and_their_runs_are_a_gap() -> None:
    green = _context_run("test", "SUCCESS")
    green["checkSuite"]["workflowRun"] = None
    path = ("statusCheckRollup", "contexts", "nodes", 0, "checkSuite", "workflowRun")
    answer = {"data": _page([_node(7, contexts=[green])]), "errors": [_forbidden(*path)]}
    (pull,) = _list(_graphql([answer])).pulls

    assert pull.checks.complete and pull.checks.state is CheckState.GREEN
    assert [gap.fact for gap in pull.gaps] == ["workflow_runs"]
    assert "actions: read" in pull.gaps[0].reason
    # The check's page still names its run.
    assert pull.checks.ci[0].workflow_run == github.CheckWorkflowRun(901)


def test_a_forbidden_rollup_leaves_the_checks_unknown() -> None:
    node = _node(7)
    node["commits"]["nodes"][0]["commit"]["statusCheckRollup"] = None
    answer = {"data": _page([node]), "errors": [_forbidden("statusCheckRollup")]}
    (pull,) = _list(_graphql([answer])).pulls

    assert pull.checks.state is CheckState.UNKNOWN and [gap.fact for gap in pull.gaps] == ["checks"]


def test_any_other_graphql_error_fails_the_listing() -> None:
    answer = {
        "data": _page([_node(7)]),
        "errors": [{"type": "INTERNAL", "message": "Something went wrong", "path": ["repository"]}],
    }
    with pytest.raises(github.GitHubGraphQLFailed):
        _list(_graphql([answer]))


def test_status_contexts_count_as_ci_and_truncated_checks_as_unknown() -> None:
    contexts = [
        {
            "__typename": "StatusContext",
            "context": "ci/legacy",
            "state": "PENDING",
            "targetUrl": None,
        },
        {"__typename": "StatusContext", "context": "ci/old", "state": "ERROR", "targetUrl": None},
    ]
    node = _node(7, contexts=contexts)
    pull = _list(_graphql([{"data": _page([node])}])).pulls[0]
    assert pull.checks.state is CheckState.FAILED and pull.checks.failed_names == ("ci/old",)

    node = _node(7, contexts=[_context_run("test", "SUCCESS")])
    node["commits"]["nodes"][0]["commit"]["statusCheckRollup"]["contexts"]["totalCount"] = 140
    pull = _list(_graphql([{"data": _page([node])}])).pulls[0]
    assert pull.checks.state is CheckState.UNKNOWN
    assert pull.gaps[0].reason == "GitHub has 140 checks on the head; 1 were read."


def test_a_pull_with_no_ci_reads_none_and_a_deleted_author_ghost() -> None:
    node = _node(7, author=None)
    node["commits"]["nodes"][0]["commit"]["statusCheckRollup"] = None
    pull = _list(_graphql([{"data": _page([node])}])).pulls[0]

    assert pull.checks.state is CheckState.NONE and pull.author == "ghost"


def test_updated_since_stops_at_the_first_page_that_reaches_past_it() -> None:
    pages = [
        {"data": _page([_node(5, _at(15)), _node(4, _at(14))], more=True, cursor="c1")},
        {"data": _page([_node(3, _at(13)), _node(1, _at(11))], more=True, cursor="c2")},
    ]
    broker = _graphql(pages)
    listing = _list(broker, states=None, updated_since=_when(12))

    assert [pull.number for pull in listing.pulls] == [5, 4, 3] and listing.complete
    first, second = _queries(broker)
    assert first["variables"]["states"] is None and first["variables"]["cursor"] is None
    assert second["variables"]["cursor"] == "c1"


def test_max_pages_stops_a_listing_and_says_so() -> None:
    broker = _graphql([{"data": _page([_node(5)], more=True)}])
    listing = _list(broker, max_pages=1)

    assert [pull.number for pull in listing.pulls] == [5] and not listing.complete


def test_unknown_mergeability_in_a_listing_is_read_again_together(waits: list[float]) -> None:
    unknown = {"mergeable": "UNKNOWN", "mergeStateStatus": "UNKNOWN"}
    merged = _node(8, state="MERGED", mergedBy=_actor("ana"), mergedAt=_at(12), **unknown)
    pages = [{"data": _page([_node(7, **unknown), merged, _node(9, **unknown)])}]
    broker = _graphql(
        pages,
        mergeable={
            "p7": {"headRefOid": SHA, "mergeable": "CONFLICTING", "mergeStateStatus": "DIRTY"},
            "p9": {"headRefOid": SHA, "mergeable": "UNKNOWN", "mergeStateStatus": "UNKNOWN"},
        },
    )
    seven, eight, nine = _list(broker).pulls

    assert (seven.mergeable, seven.mergeable_state, seven.gaps) == (False, "dirty", ())
    assert eight.state is github.PullState.MERGED and eight.merged_by == "ana"
    assert eight.mergeable is None and nine.mergeable is None
    assert waits == [github.MERGEABLE_WAIT_SECONDS]
    reread = _queries(broker)[1]["query"]
    assert "p7: pullRequest(number: 7)" in reread and "p9: pullRequest(number: 9)" in reread
    assert "number: 8" not in reread


def test_a_mergeable_reread_of_a_moved_head_is_left_out_with_a_gap(waits: list[float]) -> None:
    unknown = {"mergeable": "UNKNOWN", "mergeStateStatus": "UNKNOWN"}
    moved = "b" * 40
    broker = _graphql(
        [{"data": _page([_node(7, **unknown)])}],
        mergeable={
            "p7": {"headRefOid": moved, "mergeable": "MERGEABLE", "mergeStateStatus": "CLEAN"}
        },
    )

    (pull,) = _list(broker).pulls

    assert (pull.head_sha, pull.mergeable, pull.mergeable_state) == (SHA, None, "unknown")
    assert [(gap.fact, moved in gap.reason) for gap in pull.gaps] == [("mergeable", True)]
    assert "headRefOid" in _queries(broker)[1]["query"]


def test_the_mergeable_reread_asks_for_at_most_fifty_pulls_a_query(waits: list[float]) -> None:
    unknown = {"mergeable": "UNKNOWN", "mergeStateStatus": "UNKNOWN"}
    nodes = [_node(number, **unknown) for number in range(1, 52)]
    broker = _graphql([{"data": _page(nodes)}])
    listing = _list(broker)

    assert len(listing.pulls) == 51 and all(pull.mergeable is None for pull in listing.pulls)
    rereads = [query["query"] for query in _queries(broker)[1:]]
    assert [reread.count("pullRequest(number:") for reread in rereads] == [50, 1]
    assert waits == [github.MERGEABLE_WAIT_SECONDS]


def test_a_pull_gone_before_the_mergeable_reread_stays_unknown(waits: list[float]) -> None:
    unknown = {"mergeable": "UNKNOWN", "mergeStateStatus": "UNKNOWN"}

    def connector(sent: Sent) -> Answer:
        if "query Mergeable" in sent.json()["query"]:
            gone = _graphql_error("NOT_FOUND", "repository", "p7")
            return Answer(body={"data": {"repository": {"p7": None}}, "errors": [gone]})
        return Answer(body={"data": _page([_node(7, **unknown)])})

    (pull,) = _list(FakeBroker(connector)).pulls
    assert pull.mergeable is None


def test_a_github_failure_on_the_mergeable_reread_fails_the_listing(waits: list[float]) -> None:
    unknown = {"mergeable": "UNKNOWN", "mergeStateStatus": "UNKNOWN"}

    def connector(sent: Sent) -> Answer:
        if "query Mergeable" in sent.json()["query"]:
            failed = _graphql_error("INTERNAL", "repository", "p7", "mergeable")
            return Answer(body={"data": {"repository": {"p7": None}}, "errors": [failed]})
        return Answer(body={"data": _page([_node(7, **unknown)])})

    with pytest.raises(github.GitHubGraphQLFailed):
        _list(FakeBroker(connector))


def test_list_pulls_refuses_a_naive_since_or_no_pages() -> None:
    broker = _graphql([])
    with pytest.raises(ValueError, match="timezone-aware"):
        _list(broker, updated_since=datetime(2026, 11, 12))
    with pytest.raises(ValueError, match="max_pages"):
        _list(broker, max_pages=0)
    assert broker.sent == []


def _scripted(answers: list[Any]) -> FakeBroker:
    """A broker answering each call with the next of ``answers``: an ``Answer`` or ``Refusal``
    as it is, anything else as a 200's JSON body."""

    left = list(answers)

    def connector(sent: Sent) -> Answer | Refusal:
        answer = left.pop(0)
        return answer if isinstance(answer, (Answer, Refusal)) else Answer(body=answer)

    return FakeBroker(connector)


def test_read_pull_can_skip_the_checks() -> None:
    broker = _rest(_routes())
    facts = _read(broker, checks=False)

    assert facts.checks == PullChecks((), (), complete=False)
    assert facts.checks.state is CheckState.UNKNOWN
    assert [gap.fact for gap in facts.gaps] == ["checks"]
    paths = [sent.path for sent in broker.sent]
    assert not any(
        "check-runs" in path or "/status" in path or "actions/runs" in path for path in paths
    )
    assert facts.reviews and facts.head_committed_at is not None


def test_list_pulls_can_skip_the_checks() -> None:
    broker = _graphql([{"data": _page([_node(7)])}])
    (pull,) = _list(broker, checks=False).pulls

    (query,) = _queries(broker)
    assert "statusCheckRollup" not in query["query"] and "committedDate" in query["query"]
    assert pull.checks == PullChecks((), (), complete=False)
    assert [gap.fact for gap in pull.gaps] == ["checks"]
    assert pull.head_committed_at == _when(11, 8) and pull.reviews


@pytest.mark.parametrize(
    "failure",
    [
        Answer(status=502, body={"message": "Bad gateway"}),
        Answer(status=504, body={"message": "Gateway timeout"}),
        Answer(body=b'{"data": {"repos'),
        Refusal(502, "upstream_failed"),
        Refusal(502, "upstream_response_too_large"),
    ],
)
def test_a_page_github_gives_up_on_is_asked_for_again_at_half_the_size(
    failure: Answer | Refusal,
) -> None:
    broker = _scripted(
        [
            failure,
            failure,
            {"data": _page([_node(9), _node(8)], more=True, cursor="c1")},
            {"data": _page([_node(7)])},
        ]
    )
    listing = _list(broker, page_size=20, min_page_size=5)

    assert [pull.number for pull in listing.pulls] == [9, 8, 7] and listing.complete
    firsts = [query["variables"]["first"] for query in _queries(broker)]
    assert firsts == [20, 10, 5, 5]
    assert [query["variables"]["cursor"] for query in _queries(broker)] == [None, None, None, "c1"]


@pytest.mark.parametrize(
    "failure",
    [
        Answer(status=500, body={"message": "Server error"}),
        Answer(status=503, body={"message": "Unavailable"}),
        Answer(body={"errors": [{"type": "INTERNAL", "message": "boom"}]}),
        Refusal(403, "scope_not_allowed"),
    ],
)
def test_other_failures_still_fail_the_listing(failure: Answer | Refusal) -> None:
    broker = FakeBroker(lambda _: failure)
    with pytest.raises(github.GitHubError):
        _list(broker)
    assert [query["variables"]["first"] for query in _queries(broker)] == [20]


def test_a_page_that_fails_at_the_floor_fails_the_listing() -> None:
    broker = FakeBroker(lambda _: Answer(status=504, body={"message": "Gateway timeout"}))
    with pytest.raises(github.GitHubUnavailable):
        _list(broker, page_size=4, min_page_size=2)
    assert [query["variables"]["first"] for query in _queries(broker)] == [4, 2]


def test_max_pages_counts_pages_of_the_size_asked_for_after_a_page_is_halved() -> None:
    broker = _scripted(
        [
            Answer(status=502, body={}),
            *[{"data": _page([_node(n)], more=True, cursor=f"c{n}")} for n in (10, 9, 8, 7)],
        ]
    )
    listing = _list(broker, page_size=4, max_pages=2)

    assert [pull.number for pull in listing.pulls] == [10, 9, 8, 7] and not listing.complete
    assert [query["variables"]["first"] for query in _queries(broker)] == [4, 2, 2, 2, 2]


def test_list_pulls_refuses_page_sizes_out_of_range() -> None:
    for sizes in ({"page_size": 0}, {"page_size": 101}, {"page_size": 5, "min_page_size": 6}):
        with pytest.raises(ValueError, match="page_size"):
            _list(_graphql([]), **sizes)


def test_a_query_of_the_callers_own_reads_the_same_record() -> None:
    node = _node(7)
    fragment = github.pull_facts_fragment()
    assert "fragment PullRequestFacts on PullRequest" in fragment
    assert "statusCheckRollup" not in github.pull_facts_fragment(checks=False)
    assert "$" not in fragment

    listed = _list(
        _graphql([{"data": _page([node])}]), reviewer_app=REVIEWER, mergeable_wait_seconds=0
    )
    parsed = github.pull_facts_from_graphql(REPO, node, reviewer_app=REVIEWER)
    assert replace(listed.pulls[0], default_branch="", private=None) == parsed
    skipped = github.pull_facts_from_graphql(REPO, node, checks=False)
    assert skipped.checks.ci == () and [gap.fact for gap in skipped.gaps] == ["checks"]


def test_what_a_page_too_slow_is() -> None:
    def unavailable(status: int | None) -> github.GitHubError:
        return github.GitHubUnavailable("x", method="POST", path="/graphql", status=status)

    assert github.page_too_slow(unavailable(None))
    assert github.page_too_slow(unavailable(502)) and github.page_too_slow(unavailable(504))
    assert github.page_too_slow(unavailable(200))
    assert not github.page_too_slow(unavailable(500)) and not github.page_too_slow(unavailable(503))
    cut = github.GitHubGraphQLFailed("x", errors=(), data=None, method="POST", path="/graphql")
    assert github.page_too_slow(cut)
    failed = github.GitHubGraphQLFailed(
        "x", errors=({"type": "X"},), data=None, method="POST", path="/graphql"
    )
    assert not github.page_too_slow(failed)
    big = github.GitHubConnectionRefused(
        "x", code="upstream_response_too_large", method="POST", path="/graphql"
    )
    assert github.page_too_slow(big)
    assert not github.page_too_slow(github.GitHubNotFound("x", method="GET", path="/"))


def test_the_public_parser_counts_what_the_credential_cant_read_at_its_node() -> None:
    green = _context_run("test", "SUCCESS")
    green["checkSuite"]["workflowRun"] = None
    node = _node(7, contexts=[green, None])
    at = ("repository", "issue", "timelineItems", "nodes", 2, "source")
    commit = ("commits", "nodes", 0, "commit", "statusCheckRollup", "contexts", "nodes")
    accepted = [
        github.GraphQLError("FORBIDDEN", FORBIDDEN_CHECK, (*at, *commit, 1)),
        github.GraphQLError(
            "FORBIDDEN", FORBIDDEN_CHECK, (*at, *commit, 0, "checkSuite", "workflowRun")
        ),
        # Another node's, which this one leaves alone.
        github.GraphQLError("FORBIDDEN", FORBIDDEN_CHECK, (*at[:-2], 3, "source", *commit, 0)),
    ]

    parsed = github.pull_facts_from_graphql(REPO, node, accepted=accepted, at=at)

    assert parsed.checks.state is CheckState.UNKNOWN
    assert [gap.fact for gap in parsed.gaps] == ["checks", "workflow_runs"]
    assert "1 check(s)" in parsed.gaps[0].reason and "1 check(s)'" in parsed.gaps[1].reason
    unplaced = github.pull_facts_from_graphql(REPO, node, accepted=accepted)
    assert [gap.fact for gap in unplaced.gaps] == ["checks"]


def test_halving_keeps_updated_since_and_stops_past_it() -> None:
    answers: list[Any] = [
        Answer(status=504, body={}),
        {"data": _page([_node(5, _at(15)), _node(4, _at(14))], more=True, cursor="c1")},
        {"data": _page([_node(3, _at(13)), _node(1, _at(11))], more=True, cursor="c2")},
    ]
    broker = _scripted(answers)
    listing = _list(broker, states=None, updated_since=_when(12), page_size=4)

    assert [pull.number for pull in listing.pulls] == [5, 4, 3] and listing.complete
    assert [query["variables"]["first"] for query in _queries(broker)] == [4, 2, 2]
    assert [query["variables"]["cursor"] for query in _queries(broker)] == [None, None, "c1"]


@pytest.mark.parametrize(("fraction", "kept"), [(0, [9]), (250_000, [9, 8])])
def test_updated_since_a_fraction_keeps_those_dated_in_its_second(
    fraction: int, kept: list[int]
) -> None:
    nodes = [_node(9, _at(12)), _node(8, _at(11)), _node(7, _at(10))]
    listing = _list(
        _graphql([{"data": _page(nodes, more=True, cursor="c1")}]),
        updated_since=_when(11) + timedelta(microseconds=fraction),
    )
    assert [pull.number for pull in listing.pulls] == kept
    assert listing.complete


def test_each_size_is_retried_by_the_client_before_it_is_halved(waits: list[float]) -> None:
    answers: list[Any] = [Answer(status=502, body={})] * 3 + [{"data": _page([_node(7)])}]
    broker = _scripted(answers)
    gh = github.GitHubClient(broker.client, read_retries=2)
    listing = asyncio.run(github.list_pulls(gh, REPO, page_size=8, mergeable_wait_seconds=0))

    assert [pull.number for pull in listing.pulls] == [7]
    assert [query["variables"]["first"] for query in _queries(broker)] == [8, 8, 8, 4]


def test_a_last_page_smaller_than_the_floor_is_not_halved() -> None:
    answers: list[Any] = [
        Answer(status=502, body={}),
        {"data": _page([_node(9)], more=True, cursor="c1")},
        Answer(status=502, body={}),
        {"data": _page([_node(8)], more=True, cursor="c2")},
        Answer(status=502, body={}),
    ]
    broker = _scripted(answers)
    with pytest.raises(github.GitHubUnavailable):
        _list(broker, page_size=20, min_page_size=8, max_pages=1)
    # Halved to 10, then to the floor of 8; the 2 left of the budget fail below the floor.
    assert [query["variables"]["first"] for query in _queries(broker)] == [20, 10, 10, 8, 2]


# The author's association, and review threads.


def _threads(fake: FakeGitHub, number: int = 7, **client: Any) -> github.PullReviewThreads:
    return asyncio.run(github.read_review_threads(fake.client(**client), REPO, number))


def _with_threads(count: int, **settings: Any) -> FakeGitHub:
    fake = FakeGitHub(**settings)
    fake.add_pull(REPO, 7, head_sha=SHA)
    for number in range(count):
        fake.add_review_thread(REPO, 7, "src/a.py", f"finding {number}", line=number + 1)
    return fake


def _asked_first(fake: FakeGitHub) -> list[int]:
    return [call.json()["variables"]["first"] for call in fake.requests]


def test_the_authors_association_is_read_with_no_extra_request() -> None:
    fake = FakeGitHub()
    fake.add_pull(REPO, 7, author_association="MEMBER")
    fake.add_pull(REPO, 8)
    gh = fake.client()

    assert asyncio.run(github.read_pull(gh, REPO, 7)).author_association == "MEMBER"
    assert asyncio.run(github.read_pull(gh, REPO, 8)).author_association == "NONE"
    # GitHub didn't say: unknown, not NONE.
    assert _read(_rest(_routes())).author_association is None

    broker = _graphql([{"data": _page([_node(7, authorAssociation="CONTRIBUTOR")])}])
    (listed,) = _list(broker).pulls
    assert listed.author_association == "CONTRIBUTOR" and len(broker.sent) == 1
    assert "authorAssociation" in _queries(broker)[0]["query"]


def test_review_threads_are_read_only_when_asked_for_with_one_more_request() -> None:
    fake = _with_threads(1)
    plain = asyncio.run(github.read_pull(fake.client(), REPO, 7))
    without = [(call.method, call.path) for call in fake.requests]
    fake.requests.clear()
    asked = asyncio.run(github.read_pull(fake.client(), REPO, 7, review_threads=True))
    with_threads = [(call.method, call.path) for call in fake.requests]

    assert sorted(without) == sorted(
        [
            ("GET", f"{ROOT}/pulls/7"),
            ("POST", GRAPHQL),
            ("GET", f"{ROOT}/git/commits/{SHA}"),
            ("GET", f"{ROOT}/commits/{SHA}/check-runs"),
            ("GET", f"{ROOT}/actions/runs"),
            ("GET", f"{ROOT}/commits/{SHA}/status"),
            ("GET", f"{ROOT}/pulls/7/reviews"),
            ("GET", f"{ROOT}/issues/7/comments"),
        ]
    )
    assert sorted(with_threads) == sorted([*without, ("POST", GRAPHQL)])
    assert plain.review_threads is None and plain.gaps == ()
    assert asked.review_threads is not None and asked.gaps == ()
    assert replace(asked, review_threads=None) == plain
    assert not fake.writes() and not fake.unanswered


def test_a_review_thread_answers_where_it_is_how_it_stands_and_what_was_said() -> None:
    fake = _with_threads(0)
    opened = fake.add_review_thread(
        REPO, 7, "src/a.py", "Leaks.", author="acme-reviewer[bot]", line=12, resolved=True
    )
    answered = fake.add_thread_comment(REPO, 7, opened, "Fixed.", author="ana", commit_id="b" * 40)
    fake.add_review_thread(REPO, 7, "src/b.py", "Old.", original_line=3, outdated=True)

    found = _threads(fake)

    assert found.gaps == () and found.threads is not None
    first, second = found.threads
    assert (first.id, first.path, first.line, first.original_line) == (
        opened.id,
        "src/a.py",
        12,
        12,
    )
    assert (first.resolved, first.outdated) == (True, False)
    assert [(c.id, c.author, c.body, c.commit_id) for c in first.comments] == [
        (opened.comments[0].id, "acme-reviewer[bot]", "Leaks.", SHA),
        (answered.id, "ana", "Fixed.", "b" * 40),
    ]
    assert first.comments[0].created_at is not None
    assert (second.line, second.original_line, second.outdated) == (None, 3, True)


def test_a_pull_with_no_threads_reads_an_empty_tuple_with_no_gap() -> None:
    assert _threads(_with_threads(0)) == github.PullReviewThreads(())


def test_threads_on_several_pages_are_all_read_in_order() -> None:
    fake = _with_threads(5, page_size=2)
    found = _threads(fake)

    assert found.threads is not None and found.gaps == ()
    assert [thread.comments[0].body for thread in found.threads] == [
        f"finding {number}" for number in range(5)
    ]
    assert [call.json()["variables"]["cursor"] for call in fake.requests] == [None, "2", "4"]


def test_a_long_thread_keeps_its_first_comment_and_its_last_hundred_with_a_gap() -> None:
    fake = _with_threads(1)
    (thread,) = fake.repository(REPO).issues[7].review_threads
    for number in range(1, 101):
        fake.add_thread_comment(REPO, 7, thread, f"reply {number}")
    whole = _threads(fake)
    fake.add_thread_comment(REPO, 7, thread, "reply 101")
    cut = _threads(fake)

    assert whole.threads is not None and whole.gaps == ()
    assert len(whole.threads[0].comments) == 101
    assert cut.threads is not None
    bodies = [comment.body for comment in cut.threads[0].comments]
    assert (bodies[0], bodies[1], bodies[-1]) == ("finding 0", "reply 2", "reply 101")
    assert [gap.fact for gap in cut.gaps] == ["review_threads"]
    assert "At least 1 comment(s) weren't read" in cut.gaps[0].reason


def test_a_review_not_submitted_yet_is_left_out() -> None:
    fake = _with_threads(1)
    pull = fake.repository(REPO).issues[7]
    fake.add_thread_comment(REPO, 7, pull.review_threads[0], "draft", pending=True)
    fake.add_review_thread(REPO, 7, "src/b.py", "draft too").comments[0].pending = True

    found = _threads(fake)

    assert found.threads is not None and found.gaps == ()
    assert [[c.body for c in thread.comments] for thread in found.threads] == [["finding 0"]]


def test_threads_this_credential_cant_read_are_a_gap_and_the_rest_stands() -> None:
    fake = _with_threads(1)
    fake.forbid_graphql("reviewThreads")

    alone = _threads(fake)
    facts = asyncio.run(github.read_pull(fake.client(), REPO, 7, review_threads=True))

    assert alone.threads is None and facts.review_threads is None
    assert alone.gaps == facts.gaps
    assert [gap.fact for gap in facts.gaps] == ["review_threads"]
    assert "Resource not accessible" in facts.gaps[0].reason
    assert facts.behind_by == 0 and facts.checks.complete


_NODE = {
    "id": "PRRT_1",
    "path": "src/a.py",
    "comments": {"totalCount": 1, "nodes": [{"fullDatabaseId": "5", "body": "Leaks."}]},
}


def _answered(*pages: tuple[Any, bool]) -> tuple[list[str] | None, list[str]]:
    """The thread ids and the gaps' facts read from pages of ``nodes``, each with whether a
    ``FORBIDDEN`` error came with it."""

    answers = []
    for at, (nodes, forbidden) in enumerate(pages):
        info = {"hasNextPage": at + 1 < len(pages), "endCursor": f"c{at}"}
        threads = {"reviewThreads": {"pageInfo": info, "nodes": nodes}}
        path = ("repository", "pullRequest", "reviewThreads", "nodes")
        errors = [_graphql_error("FORBIDDEN", *path)] if forbidden else []
        answers.append({"data": {"repository": {"pullRequest": threads}}, "errors": errors})
    fake = _with_threads(0)
    fake.on_graphql("PullRequestReviewThreads", lambda *_: answers.pop(0))
    found = _threads(fake)
    ids = None if found.threads is None else [thread.id for thread in found.threads]
    return ids, [gap.fact for gap in found.gaps]


@pytest.mark.parametrize(
    ("nodes", "forbidden", "ids"),
    [
        (None, False, None),
        (None, True, None),
        ([None], False, None),
        ([None], True, None),
        ([None, _NODE], False, ["PRRT_1"]),
        ([None, _NODE], True, ["PRRT_1"]),
        ([], True, None),
    ],
)
def test_a_page_not_read_whole_is_a_gap_on_the_first_page_and_a_later_one(
    nodes: Any, forbidden: bool, ids: list[str] | None
) -> None:
    gap = ["review_threads"]
    first = {**_NODE, "id": "PRRT_0"}

    assert _answered((nodes, forbidden)) == (ids, gap)
    # What another page answered stands, whichever came first.
    assert _answered(([first], False), (nodes, forbidden)) == (["PRRT_0", *(ids or [])], gap)
    assert _answered((nodes, forbidden), ([first], False)) == ([*(ids or []), "PRRT_0"], gap)
    # An empty page beside it doesn't make the answer whole.
    assert _answered(([], False), (nodes, forbidden)) == (ids, gap)


def test_only_an_empty_answer_reads_as_no_threads() -> None:
    assert _answered(([], False)) == ([], [])
    assert _answered(([_NODE], False), ([], False)) == (["PRRT_1"], [])


@pytest.mark.parametrize(
    ("threads", "ids"),
    [
        (None, None),
        ({"nodes": []}, None),
        ({"nodes": [_NODE]}, ["PRRT_1"]),
        ({"nodes": [_NODE], "pageInfo": {"hasNextPage": True, "endCursor": None}}, ["PRRT_1"]),
    ],
)
def test_an_answer_that_doesnt_say_it_is_whole_leaves_a_gap(
    threads: Any, ids: list[str] | None
) -> None:
    fake = _with_threads(0)
    answer = {"data": {"repository": {"pullRequest": {"reviewThreads": threads}}}}
    fake.on_graphql("PullRequestReviewThreads", lambda *_: answer)
    found = _threads(fake)

    assert (found.threads and [thread.id for thread in found.threads]) == ids
    assert [gap.fact for gap in found.gaps] == ["review_threads"]


@pytest.mark.parametrize("comments", [None, {"totalCount": 1, "nodes": [None]}, {"nodes": []}])
def test_a_thread_whose_comments_were_left_out_is_a_gap(comments: Any) -> None:
    fake = _with_threads(0)
    page = {"pageInfo": {"hasNextPage": False}, "nodes": [{**_NODE, "comments": comments}]}
    answer = {"data": {"repository": {"pullRequest": {"reviewThreads": page}}}}
    fake.on_graphql("PullRequestReviewThreads", lambda *_: answer)
    found = _threads(fake)

    assert found.threads is not None and found.threads[0].comments == ()
    assert [gap.fact for gap in found.gaps] == ["review_threads"]


def test_a_bad_credential_fails_the_threads_read_and_a_refused_one_is_a_gap() -> None:
    fake = _with_threads(3, page_size=2)
    fake.fail("POST", GRAPHQL, status=401)
    with pytest.raises(github.GitHubPermissionDenied) as raised:
        _threads(fake)
    assert raised.value.status == 401

    fake.fail("POST", GRAPHQL, status=403)
    refused = _threads(fake)
    assert refused.threads is None and [gap.fact for gap in refused.gaps] == ["review_threads"]

    fake.rate_limit("POST", GRAPHQL, retry_after=3600)
    with pytest.raises(github.GitHubRateLimited):
        _threads(fake)


def test_a_comments_commit_this_credential_cant_read_is_none_with_a_gap() -> None:
    fake = _with_threads(1)
    answer = fake._threads(REPO, {"number": 7, "first": 100})
    node = answer["data"]["repository"]["pullRequest"]["reviewThreads"]["nodes"][0]
    node["comments"]["nodes"][0]["commit"] = None
    path = ("nodes", 0, "comments", "nodes", 0, "commit")
    refused = _graphql_error("FORBIDDEN", "repository", "pullRequest", "reviewThreads", *path)
    fake.on_graphql("PullRequestReviewThreads", lambda *_: {**answer, "errors": [refused]})

    found = _threads(fake)

    assert found.threads is not None and found.threads[0].comments[0].commit_id is None
    assert [gap.fact for gap in found.gaps] == ["review_threads"]


def test_a_threads_page_github_gives_up_on_is_asked_for_again_at_half_the_size() -> None:
    fake = _with_threads(60)
    fake.fail("POST", GRAPHQL, status=504)
    found = _threads(fake, read_retries=0)

    assert found.threads is not None and len(found.threads) == 60 and found.gaps == ()
    assert _asked_first(fake) == [100, 50, 50]


def test_one_thread_over_the_slots_size_limit_is_a_gap() -> None:
    fake = _with_threads(1)
    fake.refuse("upstream_response_too_large", "POST", GRAPHQL, status=502, times=20)
    found = _threads(fake, read_retries=0)

    assert found.threads is None and [gap.fact for gap in found.gaps] == ["review_threads"]
    assert _asked_first(fake) == [100, 50, 25, 12, 6, 3, 1]


def test_an_outage_or_a_missing_pull_fails_the_threads_read() -> None:
    fake = _with_threads(1)
    fake.fail("POST", GRAPHQL, status=500)
    with pytest.raises(github.GitHubUnavailable):
        _threads(fake, read_retries=0)
    with pytest.raises(github.GitHubGraphQLFailed, match="PullRequest with the number of 9"):
        _threads(fake, 9)
    with pytest.raises(github.GitHubNotFound):
        asyncio.run(github.read_review_threads(fake.client(), "acme/gone", 7))


def test_the_fake_refuses_what_it_cant_model() -> None:
    fake = _with_threads(0)
    fake.add_issue(REPO, 8)
    with pytest.raises(ValueError, match="reviewThreads"):
        fake.forbid_graphql("title")
    with pytest.raises(ValueError, match="isn't a pull request"):
        fake.add_review_thread(REPO, 8, "src/a.py", "Leaks.")


# Which checks are required, and a commit's own checks.


def _with_checks(**settings: Any) -> FakeGitHub:
    """A pull request whose head has CI, the reviewer App's check and a commit status, and a
    repository that requires one of each and a check that hasn't reported."""

    fake = FakeGitHub(**settings)
    fake.add_pull(REPO, 7, head_sha=SHA)
    run = fake.add_workflow_run(REPO, SHA, workflow_id=77)
    fake.add_check_run(REPO, SHA, "test", run=run)
    fake.add_check_run(REPO, SHA, "lint", run=run, conclusion="failure")
    fake.add_check_run(REPO, SHA, "Review", app_slug=REVIEWER)
    fake.add_status(REPO, SHA, "ci/legacy")
    fake.add_status(REPO, SHA, "ci/extra")
    fake.repository(REPO).required_checks = {"test", "Review", "ci/legacy", "never reported"}
    return fake


def _facts(fake: FakeGitHub, **asked: Any) -> github.PullRequestFacts:
    gh = fake.client(read_retries=0)
    return asyncio.run(github.read_pull(gh, REPO, 7, reviewer_app=REVIEWER, **asked))


def _required(facts: github.PullRequestFacts) -> dict[str, bool | None]:
    return {c.name: c.required for c in (*facts.checks.ci, *facts.checks.reviewer)}


def _sent(fake: FakeGitHub) -> list[tuple[str, str]]:
    return sorted((call.method, call.path) for call in fake.requests)


def test_required_checks_are_told_from_the_others_and_an_unreported_one_isnt_named() -> None:
    facts = _facts(_with_checks(), required_checks=True)

    assert facts.gaps == ()
    assert _required(facts) == {
        "test": True,
        "lint": False,
        "ci/legacy": True,
        "ci/extra": False,
        "Review": True,
    }


def test_required_checks_cost_one_request_and_only_when_asked_for() -> None:
    plain_fake, asked_fake = _with_checks(), _with_checks()
    plain, asked = _facts(plain_fake), _facts(asked_fake, required_checks=True)

    assert _sent(plain_fake) == sorted(
        [
            ("GET", f"{ROOT}/pulls/7"),
            ("POST", GRAPHQL),
            ("GET", f"{ROOT}/git/commits/{SHA}"),
            ("GET", f"{ROOT}/commits/{SHA}/check-runs"),
            ("GET", f"{ROOT}/actions/runs"),
            ("GET", f"{ROOT}/commits/{SHA}/status"),
            ("GET", f"{ROOT}/pulls/7/reviews"),
            ("GET", f"{ROOT}/issues/7/comments"),
        ]
    )
    (compare,) = [call for call in plain_fake.requests if call.path == GRAPHQL]
    assert "PullRequestCompare" in compare.json()["query"]
    assert _sent(asked_fake) == sorted([*_sent(plain_fake), ("POST", GRAPHQL)])
    # Not asked is None, and no gap: nothing went unread.
    assert set(_required(plain).values()) == {None} and plain.gaps == ()
    assert asked.checks.state is plain.checks.state is CheckState.FAILED
    assert not asked_fake.writes() and not asked_fake.unanswered


def test_a_credential_that_cant_tell_which_are_required_leaves_none_and_a_gap() -> None:
    fake = _with_checks()
    fake.forbid_graphql("isRequired")
    facts = _facts(fake, required_checks=True)

    assert set(_required(facts).values()) == {None}
    (gap,) = facts.gaps
    assert gap.fact == "required_checks"
    assert "Resource not accessible" in gap.reason and "5 check(s)" in gap.reason
    assert facts.checks.complete and facts.checks.failed_names == ("lint",)


def test_a_check_github_gave_no_answer_for_is_unknown_and_the_others_stand() -> None:
    fake = _with_checks()
    answer = fake._required(REPO, {"head": SHA, "first": 100})
    contexts = answer["data"]["repository"]["object"]["statusCheckRollup"]["contexts"]
    # The status that isn't required started after GitHub answered.
    contexts["nodes"].pop()
    fake.on_graphql("PullRequestRequiredChecks", lambda *_: answer)
    facts = _facts(fake, required_checks=True)

    assert _required(facts)["ci/extra"] is None and _required(facts)["lint"] is False
    assert [gap.fact for gap in facts.gaps] == ["required_checks"]
    assert "1 check(s)" in facts.gaps[0].reason


@pytest.mark.parametrize("found", [None, {"statusCheckRollup": None}])
def test_a_head_graphql_has_no_checks_for_leaves_every_one_unknown(found: Any) -> None:
    fake = _with_checks()
    fake.on_graphql(
        "PullRequestRequiredChecks", lambda *_: {"data": {"repository": {"object": found}}}
    )
    facts = _facts(fake, required_checks=True)

    assert set(_required(facts).values()) == {None}
    assert [gap.fact for gap in facts.gaps] == ["required_checks"]


def test_required_checks_on_several_pages_are_all_read_at_the_head() -> None:
    fake = _with_checks(page_size=2)
    facts = _facts(fake, required_checks=True)
    asked = [call.json() for call in fake.requests if call.path == GRAPHQL]
    pages = [sent["variables"] for sent in asked if "RequiredChecks" in sent["query"]]

    assert None not in _required(facts).values() and facts.gaps == ()
    assert [(page["cursor"], page["head"]) for page in pages] == [
        (None, SHA),
        ("2", SHA),
        ("4", SHA),
    ]


def test_a_head_with_no_checks_has_nothing_unknown() -> None:
    fake = FakeGitHub()
    fake.add_pull(REPO, 7, head_sha=SHA)
    facts = _facts(fake, required_checks=True)

    assert facts.gaps == () and facts.checks.state is CheckState.NONE


def test_required_checks_need_the_checks() -> None:
    fake = _with_checks()
    with pytest.raises(ValueError, match="needs checks=True"):
        _facts(fake, checks=False, required_checks=True)
    assert fake.requests == []


def _commit(fake: FakeGitHub, sha: str = SHA, **asked: Any) -> github.CommitChecks:
    return asyncio.run(github.read_commit_checks(fake.client(), REPO, sha, **asked))


def test_a_commits_checks_read_as_its_pull_requests_do_with_three_requests() -> None:
    fake = _with_checks()
    facts = _facts(fake)
    fake.requests.clear()
    found = _commit(fake, reviewer_app=REVIEWER)

    assert found == github.CommitChecks(SHA, facts.checks)
    assert [check.name for check in found.checks.reviewer] == ["Review"]
    assert _sent(fake) == [
        ("GET", f"{ROOT}/actions/runs"),
        ("GET", f"{ROOT}/commits/{SHA}/check-runs"),
        ("GET", f"{ROOT}/commits/{SHA}/status"),
    ]


def test_a_commit_with_no_pull_request_has_checks_and_keeps_the_rerun_rules() -> None:
    fake = FakeGitHub()
    fake.add_repository(REPO)
    for conclusion in ("cancelled", "success"):
        run = fake.add_workflow_run(REPO, SHA, workflow_id=77, event="push")
        fake.add_check_run(REPO, SHA, "test", run=run, conclusion=conclusion)
    found = _commit(fake)

    assert found.checks.state is CheckState.GREEN and found.gaps == ()
    assert [check.conclusion for check in found.checks.superseded] == ["cancelled"]
    other = _commit(fake, "b" * 40)
    assert other.checks.state is CheckState.NONE and other.gaps == ()


def test_a_commits_checks_this_credential_cant_read_are_unknown_with_a_gap() -> None:
    fake = _with_checks()
    fake.fail("GET", "*/check-runs", status=403)
    fake.fail("GET", "*/actions/runs", status=403)
    found = _commit(fake)

    assert found.checks.state is CheckState.UNKNOWN
    assert [gap.fact for gap in found.gaps] == ["checks", "workflow_runs"]


@pytest.mark.parametrize("name", ["main", "refs/heads/main", SHA[:7], SHA[:39], "A" * 40, ""])
def test_a_commits_checks_need_its_full_sha(name: str) -> None:
    fake = _with_checks()
    with pytest.raises(ValueError, match="full sha"):
        _commit(fake, name)
    assert fake.requests == []


def test_a_sha_of_no_commit_fails_the_read() -> None:
    fake = _with_checks()
    # GitHub's answer for one; the fake doesn't refuse a sha.
    fake.fail(
        "GET", "*/check-runs", status=422, body={"message": f"No commit found for SHA: {SHA}"}
    )
    with pytest.raises(github.GitHubConflict, match="No commit found"):
        _commit(fake)


@pytest.mark.parametrize("part", ["*/check-runs", "*/actions/runs", "*/status"])
def test_a_bad_credential_fails_the_read_of_a_commits_checks(part: str) -> None:
    fake = _with_checks()
    fake.fail("GET", part, status=401)
    with pytest.raises(github.GitHubPermissionDenied) as raised:
        _commit(fake)
    assert raised.value.status == 401


def test_a_missing_repository_fails_the_read_of_a_commits_checks() -> None:
    with pytest.raises(github.GitHubNotFound):
        _commit(FakeGitHub())


@pytest.mark.parametrize("contexts", [None, {"nodes": None}, {"nodes": [None]}])
def test_required_checks_graphql_left_out_are_unknown_with_a_gap(contexts: Any) -> None:
    fake = _with_checks()
    if contexts is not None:
        contexts["pageInfo"] = {"hasNextPage": False}
    found = {"object": {"statusCheckRollup": {"contexts": contexts}}}
    fake.on_graphql("PullRequestRequiredChecks", lambda *_: {"data": {"repository": found}})
    facts = _facts(fake, required_checks=True)

    assert set(_required(facts).values()) == {None}
    assert [gap.fact for gap in facts.gaps] == ["required_checks"]


def test_a_check_runs_external_id_is_read_from_rest_and_graphql() -> None:
    fake = FakeGitHub()
    fake.add_pull(REPO, 7, head_sha=SHA)
    fake.add_check_run(REPO, SHA, "Review", app_slug=REVIEWER, external_id="task-41/review")
    fake.add_status(REPO, SHA, "deploy")

    for checks in (_facts(fake).checks, _commit(fake, reviewer_app=REVIEWER).checks):
        assert [check.external_id for check in checks.reviewer] == ["task-41/review"]
        assert [check.external_id for check in checks.ci] == [None]

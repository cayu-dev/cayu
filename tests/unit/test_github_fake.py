"""The fake GitHub an application's tests import, driven through the real ``GitHubClient``:
paging, writes read back, GitHub's refusals, reruns, injected failures, read-only mode, the
repository header and GraphQL answers."""

from __future__ import annotations

import asyncio
import base64
import json
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest

from cayu.connections import ConnectionCallError, ConnectionResponse
from cayu.connectors import github
from cayu.connectors.github import REPOSITORY_HEADER, testing
from cayu.connectors.github import client as client_module
from cayu.connectors.github import pulls as github_pulls
from cayu.connectors.github.testing import Call, FakeGitHub, reply

REPO = "acme/widgets"
BOT = "acme-keeper[bot]"
run = asyncio.run


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Every wait the client makes, recorded instead of slept."""

    waited: list[float] = []

    async def record(seconds: float) -> None:
        waited.append(seconds)

    monkeypatch.setattr(client_module, "_sleep", record)
    return waited


def _fake(**settings: Any) -> FakeGitHub:
    fake = FakeGitHub(login=BOT, **settings)
    fake.add_repository(REPO)
    return fake


def test_a_listing_is_paged_with_githubs_links_and_read_whole() -> None:
    fake = _fake(page_size=2)
    for number in range(1, 6):
        fake.add_pull(REPO, number, title=f"Change {number}")
    fake.add_pull(REPO, 6, state="closed")

    page = run(fake.client().list(f"/repos/{REPO}/pulls", query={"state": "open"}))

    assert page.complete
    assert [pull["number"] for pull in page.items] == [5, 4, 3, 2, 1]
    assert [call.query.get("page") for call in fake.requests] == [None, "2", "3"]
    assert all(call.query["state"] == "open" for call in fake.requests)


def test_a_query_takes_integers_as_their_decimal_text() -> None:
    fake = _fake(page_size=2)
    for number in range(1, 6):
        fake.add_pull(REPO, number)
    gh = fake.client()

    first = run(gh.get(f"/repos/{REPO}/pulls", query={"per_page": 5}))
    second = run(gh.get(f"/repos/{REPO}/pulls", query={"per_page": [1, 2], "page": 2}))
    page = run(gh.list(f"/repos/{REPO}/pulls", query={"per_page": 1}, max_pages=2))

    assert [pull["number"] for pull in first] == [5, 4]
    assert [pull["number"] for pull in second] == [3, 2]
    assert [pull["number"] for pull in page.items] == [5, 4]
    assert [call.query.get("per_page") for call in fake.requests] == ["5", "2", "1", "1"]
    assert not fake.unanswered


@pytest.mark.parametrize(
    ("query", "refused"),
    [
        (
            {"per_page": 5.0},
            "query['per_page'] must be a string, an integer or a list of them, not float",
        ),
        (
            {"draft": True},
            "query['draft'] must be a string, an integer or a list of them, not bool",
        ),
        ({"labels": ["bug", 3.5]}, "query['labels'][1] must be a string or an integer, not float"),
    ],
)
def test_a_query_value_of_another_type_is_refused_naming_its_key_unsent(
    query: Any, refused: str
) -> None:
    fake = _fake()
    gh = fake.client()

    for read in (gh.get, gh.list):
        with pytest.raises(TypeError) as caught:
            run(read(f"/repos/{REPO}/pulls", query=query))
        assert str(caught.value) == f"{refused}."
    assert fake.requests == []


def test_a_capped_listing_says_it_stopped_early() -> None:
    fake = _fake(page_size=2)
    for number in range(1, 6):
        fake.add_issue(REPO, number)

    page = run(fake.client().list(f"/repos/{REPO}/issues", max_pages=2))

    assert not page.complete
    assert len(page.items) == 4


def test_every_call_names_its_repository_in_the_header() -> None:
    fake = _fake()
    fake.add_pull(REPO, 7)
    fake.on_graphql("Viewer", lambda variables, repository: {"data": {"viewer": {"login": "x"}}})
    gh = fake.client()

    run(gh.get(f"/repos/{REPO}/pulls/7"))
    run(gh.graphql("query Viewer { viewer { login } }", repository=REPO))

    assert [call.repository for call in fake.requests] == [REPO, REPO]
    assert all(call.headers["x-github-api-version"] == "2022-11-28" for call in fake.requests)


def test_a_call_whose_header_names_another_repository_is_refused() -> None:
    fake = _fake()

    with pytest.raises(ConnectionCallError) as refused:
        run(
            fake.request(
                "github", "GET", f"/repos/{REPO}/pulls", headers={REPOSITORY_HEADER: "a/b"}
            )
        )
    with pytest.raises(ConnectionCallError):
        run(fake.request("github", "POST", "/graphql", body=b"{}"))

    assert refused.value.code == "headers_invalid"


def test_a_comment_is_written_under_the_login_and_read_back() -> None:
    fake = _fake()
    fake.add_pull(REPO, 7)
    fake.add_comment(REPO, 7, "Looks risky.", author="alice")
    gh = fake.client()

    posted = run(gh.post(f"/repos/{REPO}/issues/7/comments", json={"body": "Rerunning CI."}))
    comments = run(gh.list(f"/repos/{REPO}/issues/7/comments")).items

    assert [(c["user"]["login"], c["user"]["type"], c["body"]) for c in comments] == [
        ("alice", "User", "Looks risky."),
        (BOT, "Bot", "Rerunning CI."),
    ]
    assert posted["id"] == comments[1]["id"]
    assert posted["html_url"].endswith(f"/issues/7#issuecomment-{posted['id']}")
    assert [(call.method, call.path) for call in fake.writes()] == [
        ("POST", f"/repos/{REPO}/issues/7/comments")
    ]


def test_comments_since_a_time_and_an_edited_comment() -> None:
    now = datetime(2026, 11, 12, 8, 0, tzinfo=UTC)
    clock = [now - timedelta(days=2)]
    fake = _fake(clock=lambda: clock[0])
    fake.add_issue(REPO, 3)
    old = fake.add_comment(REPO, 3, "old")
    clock[0] = now
    fake.add_comment(REPO, 3, "new")
    gh = fake.client()

    since = run(gh.get(f"/repos/{REPO}/issues/3/comments", query={"since": "2026-11-11T00:00:00Z"}))
    run(gh.patch(f"/repos/{REPO}/issues/comments/{old.id}", json={"body": "edited"}))
    again = run(gh.get(f"/repos/{REPO}/issues/3/comments", query={"since": "2026-11-11T00:00:00Z"}))

    assert [comment["body"] for comment in since] == ["new"]
    assert [comment["body"] for comment in again] == ["edited", "new"]


def test_an_issue_is_created_labelled_and_closed() -> None:
    fake = _fake()
    fake.add_pull(REPO, 1)
    gh = fake.client()

    created = run(gh.post(f"/repos/{REPO}/issues", json={"title": "Flaky test", "labels": ["ci"]}))
    number = created["number"]
    run(gh.post(f"/repos/{REPO}/issues/{number}/labels", json={"labels": ["triaged", "ci"]}))
    run(gh.delete(f"/repos/{REPO}/issues/{number}/labels/ci"))
    labelled = run(gh.list(f"/repos/{REPO}/issues", query={"labels": "triaged"})).items
    run(gh.patch(f"/repos/{REPO}/issues/{number}", json={"state": "closed"}))
    still_open = run(gh.list(f"/repos/{REPO}/issues")).items

    assert number == 2
    assert created["user"]["login"] == BOT
    assert [(item["number"], [label["name"] for label in item["labels"]]) for item in labelled] == [
        (2, ["triaged"])
    ]
    assert [(item["number"], "pull_request" in item) for item in still_open] == [(1, True)]


def test_a_label_with_a_slash_is_removed_by_its_encoded_name() -> None:
    fake = _fake()
    fake.add_issue(REPO, 1, author=BOT)
    gh = fake.client()

    run(gh.post(f"/repos/{REPO}/issues/1/labels", json={"labels": ["area/runtime", "ci"]}))
    run(gh.delete(f"/repos/{REPO}/issues/1/labels/area%2Fruntime"))

    assert fake.requests[-1].path == f"/repos/{REPO}/issues/1/labels/area%2Fruntime"
    assert fake.repositories[REPO].issues[1].labels == ["ci"]


def test_issues_are_listed_by_their_creator_ignoring_case() -> None:
    fake = _fake()
    fake.add_issue(REPO, 1, author=BOT)
    fake.add_issue(REPO, 2, author="octocat")
    gh = fake.client()

    def created_by(login: str) -> list[int]:
        query = {"state": "all", "creator": login}
        return [item["number"] for item in run(gh.list(f"/repos/{REPO}/issues", query=query)).items]

    assert created_by(BOT) == [1]
    assert created_by(BOT.upper()) == [1]
    assert created_by("someone-else") == []
    assert not fake.unanswered


def test_listings_show_a_new_item_only_after_the_listing_lag() -> None:
    now = [datetime(2026, 11, 12, 9, tzinfo=UTC)]
    fake = FakeGitHub(login=BOT, clock=lambda: now[0], listing_lag=timedelta(seconds=5))
    fake.add_repository(REPO)
    gh = fake.client()
    issue = run(gh.post(f"/repos/{REPO}/issues", json={"title": "New"}))
    comment = run(gh.post(f"/repos/{REPO}/issues/1/comments", json={"body": "Hi"}))

    def listed() -> tuple[list[int], list[int]]:
        issues = run(gh.list(f"/repos/{REPO}/issues", query={"state": "all"})).items
        comments = run(gh.list(f"/repos/{REPO}/issues/1/comments")).items
        return [item["number"] for item in issues], [item["id"] for item in comments]

    assert listed() == ([], [])
    # A direct read finds both at once.
    assert run(gh.get(f"/repos/{REPO}/issues/{issue['number']}"))["number"] == 1
    read = run(gh.get(f"/repos/{REPO}/issues/comments/{comment['id']}"))
    assert read["issue_url"].endswith(f"/repos/{REPO}/issues/1")
    now[0] += timedelta(seconds=5)
    assert listed() == ([1], [comment["id"]])
    assert not fake.unanswered


def test_an_invalid_write_is_refused_as_github_does() -> None:
    fake = _fake()
    fake.add_issue(REPO, 1)
    gh = fake.client()

    with pytest.raises(github.GitHubConflict) as missing_body:
        run(gh.post(f"/repos/{REPO}/issues/1/comments", json={}))
    with pytest.raises(github.GitHubNotFound):
        run(gh.delete(f"/repos/{REPO}/issues/1/labels/absent"))

    assert missing_body.value.status == 422
    assert missing_body.value.codes == ("missing_field",)
    assert fake.repositories[REPO].issues[1].comments == []


def test_a_merge_at_a_stale_head_is_refused_and_one_at_the_head_merges() -> None:
    fake = _fake()
    pull = fake.add_pull(REPO, 7)
    gh = fake.client()

    with pytest.raises(github.GitHubConflict) as stale:
        run(gh.put(f"/repos/{REPO}/pulls/7/merge", json={"sha": "0" * 40}))
    open_after = run(gh.get(f"/repos/{REPO}/pulls/7"))
    merged = run(gh.put(f"/repos/{REPO}/pulls/7/merge", json={"sha": pull.head_sha}))
    after = run(gh.get(f"/repos/{REPO}/pulls/7"))
    with pytest.raises(github.GitHubError) as again:
        run(gh.put(f"/repos/{REPO}/pulls/7/merge", json={"sha": pull.head_sha}))

    assert stale.value.status == 409
    assert "Head branch was modified" in str(stale.value)
    assert (open_after["state"], open_after["merged"]) == ("open", False)
    assert merged["merged"] is True
    assert (after["state"], after["merged"], after["merged_by"]["login"]) == ("closed", True, BOT)
    assert after["merge_commit_sha"] == merged["sha"]
    assert again.value.status == 405


def test_a_branch_update_checks_the_expected_head_and_github_merges_the_base_in_later() -> None:
    fake = _fake()
    pull = fake.add_pull(REPO, 7, behind_by=3)
    before = pull.head_sha
    gh = fake.client()
    path = f"/repos/{REPO}/pulls/7/update-branch"

    with pytest.raises(github.GitHubConflict) as stale:
        run(gh.put(path, json={"expected_head_sha": "0" * 40}))
    accepted = run(gh.request("PUT", path, json={"expected_head_sha": before}))
    unchanged = run(gh.get(f"/repos/{REPO}/pulls/7"))["head"]["sha"]
    still_behind = run(gh.get(f"/repos/{REPO}/compare/main...{before}"))["behind_by"]
    fake.finish_update(REPO, 7)
    head = run(gh.get(f"/repos/{REPO}/pulls/7"))["head"]["sha"]
    merged = run(gh.get(f"/repos/{REPO}/git/commits/{head}"))
    compared = run(gh.get(f"/repos/{REPO}/compare/main...{head}"))

    assert stale.value.status == 422
    assert accepted.status == 202
    assert (unchanged, still_behind) == (before, 3)
    assert head == pull.head_sha != before
    base_tip = run(gh.get(f"/repos/{REPO}/branches/main"))["commit"]["sha"]
    assert [parent["sha"] for parent in merged["parents"]] == [before, base_tip]
    assert merged["author"]["name"] == BOT
    assert (compared["behind_by"], compared["status"]) == (0, "ahead")
    assert run(gh.get(f"/repos/{REPO}/branches/change-7"))["commit"]["sha"] == head


@pytest.mark.parametrize(
    ("settings", "sha", "status", "text"),
    [
        ({"draft": True, "mergeable": False}, "stale", 405, "Pull Request is still a draft"),
        ({"draft": True, "state": "closed"}, None, 405, "Pull Request is still a draft"),
        ({"state": "closed", "mergeable": False}, None, 405, "Pull Request is not mergeable"),
        ({"mergeable": False}, "stale", 405, "Pull Request has merge conflicts"),
        (
            {"mergeable": False, "behind_by": 1, "requires_up_to_date": True},
            "stale",
            405,
            "Pull Request has merge conflicts",
        ),
        (
            {"behind_by": 1, "requires_up_to_date": True},
            "stale",
            405,
            "Head branch is out of date. Review and try the merge again.",
        ),
        (
            {"behind_by": 1},
            "stale",
            409,
            "Head branch was modified. Review and try the merge again.",
        ),
    ],
)
def test_a_merge_is_refused_in_githubs_order_with_its_body(
    settings: dict[str, Any], sha: str | None, status: int, text: str
) -> None:
    fake = _fake()
    fake.add_pull(REPO, 7, **settings)
    body = json.dumps({"sha": "0" * 40} if sha else {}).encode()

    answer = run(
        fake.request(
            "github",
            "PUT",
            f"/repos/{REPO}/pulls/7/merge",
            headers={REPOSITORY_HEADER: REPO},
            body=body,
        )
    )

    assert answer.status == status
    assert json.loads(answer.body) == {
        "message": text,
        "documentation_url": "https://docs.github.com/rest",
        "status": str(status),
    }


def test_a_merge_while_mergeability_reads_null_is_accepted() -> None:
    fake = _fake()
    pull = fake.add_pull(REPO, 7, mergeable_unknown_reads=5)
    gh = fake.client()

    merged = run(gh.put(f"/repos/{REPO}/pulls/7/merge", json={"sha": pull.head_sha}))
    after = run(gh.get(f"/repos/{REPO}/pulls/7"))

    assert merged["message"] == "Pull Request successfully merged"
    assert (after["mergeable"], after["mergeable_state"]) == (None, "unknown")


@pytest.mark.parametrize(
    ("settings", "expected", "text"),
    [
        ({"mergeable": False}, "stale", "expected head sha didn\u2019t match current head ref."),
        ({"mergeable": False}, None, "merge conflict between base and head"),
        ({"state": "closed"}, None, "merge conflict between base and head"),
        ({"behind_by": 0}, None, "There are no new commits on the base branch."),
    ],
)
def test_a_branch_update_is_refused_in_githubs_order(
    settings: dict[str, Any], expected: str | None, text: str
) -> None:
    fake = _fake()
    fake.add_pull(REPO, 7, **{"behind_by": 2, **settings})
    asked = {"expected_head_sha": "0" * 40} if expected else {}

    with pytest.raises(github.GitHubConflict) as refused:
        run(fake.client().put(f"/repos/{REPO}/pulls/7/update-branch", json=asked))

    assert refused.value.status == 422
    assert f": {text}; see https://docs.github.com/rest" in str(refused.value)


@pytest.mark.parametrize(("private", "default"), [(True, "none"), (False, "read")])
def test_a_permission_is_a_collaborators_or_the_repositorys_default(
    private: bool, default: str
) -> None:
    fake = FakeGitHub(login=BOT)
    fake.add_repository(REPO, private=private, permissions={"alice": "write"})
    fake.users.add("bob")
    gh = fake.client()

    def permission(login: str) -> tuple[str, str]:
        answer = run(gh.get(f"/repos/{REPO}/collaborators/{login}/permission"))
        return answer["permission"], answer["role_name"]

    assert permission("alice") == ("write", "write")
    assert permission("bob") == (default, "" if default == "none" else default)
    with pytest.raises(github.GitHubNotFound, match="ghost is not a user"):
        permission("ghost")


def test_mergeability_is_unknown_on_the_first_read_after_a_push() -> None:
    fake = _fake()
    fake.add_pull(REPO, 7, mergeable=False, mergeable_unknown_reads=1)
    gh = fake.client()

    first = run(gh.get(f"/repos/{REPO}/pulls/7"))
    second = run(gh.get(f"/repos/{REPO}/pulls/7"))

    assert (first["mergeable"], first["mergeable_state"]) == (None, "unknown")
    assert (second["mergeable"], second["mergeable_state"]) == (False, "dirty")


def test_a_rerun_of_failed_jobs_starts_the_next_attempt() -> None:
    fake = _fake()
    pull = fake.add_pull(REPO, 7)
    ci = fake.add_workflow_run(REPO, pull.head_sha, conclusion="failure")
    fake.add_check_run(REPO, pull.head_sha, "lint", run=ci)
    failed = fake.add_check_run(REPO, pull.head_sha, "tests", run=ci, conclusion="failure")
    gh = fake.client()
    checks = f"/repos/{REPO}/commits/{pull.head_sha}/check-runs"

    run(gh.post(f"/repos/{REPO}/actions/runs/{ci.id}/rerun-failed-jobs"))
    runs = run(
        gh.list(
            f"/repos/{REPO}/actions/runs",
            query={"head_sha": pull.head_sha},
            item_key="workflow_runs",
        )
    )
    latest = run(gh.list(checks, item_key="check_runs")).items
    every = run(gh.list(checks, query={"filter": "all"}, item_key="check_runs")).items
    with pytest.raises(github.GitHubPermissionDenied):
        run(gh.post(f"/repos/{REPO}/actions/runs/{ci.id}/rerun-failed-jobs"))
    fake.finish_run(REPO, ci.id, "success")
    finished = run(gh.list(checks, item_key="check_runs")).items
    with pytest.raises(github.GitHubPermissionDenied, match="This workflow run cannot be retried"):
        run(gh.post(f"/repos/{REPO}/actions/runs/{ci.id}/rerun-failed-jobs"))

    [rerun] = runs.items
    assert (rerun["run_attempt"], rerun["status"], rerun["conclusion"]) == (2, "queued", None)
    assert [(c["name"], c["status"]) for c in latest] == [
        ("lint", "completed"),
        ("tests", "queued"),
    ]
    assert failed.id not in {c["id"] for c in latest}
    assert len(every) == 3
    assert {c["conclusion"] for c in finished} == {"success"}


def test_a_jobs_log_is_read_through_its_redirect_without_the_network(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def no_network(*args: object, **kwargs: object) -> httpx.Response:
        raise AssertionError("A test reached the network.")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", no_network)
    fake = _fake()
    fake.set_log(REPO, 42, "line 1\nFAILED test_cache\n")
    gh = github.GitHubClient(fake)

    text = run(gh.text(f"/repos/{REPO}/actions/jobs/42/logs"))

    assert text.endswith("FAILED test_cache\n")
    with pytest.raises(github.GitHubNotFound):
        run(gh.text(f"/repos/{REPO}/actions/jobs/43/logs"))


def test_an_injected_rate_limit_is_waited_out(waits: list[float]) -> None:
    fake = _fake()
    fake.add_pull(REPO, 7)
    fake.rate_limit("GET", "/repos/*/pulls/7", retry_after=0)
    fake.rate_limit("POST", "*/comments", retry_after=5, secondary=True)
    gh = fake.client()

    pull = run(gh.get(f"/repos/{REPO}/pulls/7"))
    run(gh.post(f"/repos/{REPO}/issues/7/comments", json={"body": "hi"}))

    assert pull["number"] == 7
    assert waits == [0.0, 5.0]
    assert [call.method for call in fake.requests] == ["GET", "GET", "POST", "POST"]
    assert len(fake.repositories[REPO].issues[7].comments) == 1


@pytest.mark.parametrize("year", [2020, 2030])
def test_an_injected_rate_limit_resets_in_wall_time_whatever_the_fakes_clock(
    waits: list[float], year: int
) -> None:
    fake = _fake(clock=lambda: datetime(year, 1, 1, tzinfo=UTC))
    fake.add_issue(REPO, 1)
    fake.rate_limit(path=f"/repos/{REPO}/issues/1", retry_after=5)
    gh = fake.client()

    issue = run(gh.get(f"/repos/{REPO}/issues/1"))
    fake.rate_limit(path=f"/repos/{REPO}/issues/1", retry_after=600)
    with pytest.raises(github.GitHubRateLimited) as limited:
        run(gh.get(f"/repos/{REPO}/issues/1"))

    assert issue["number"] == 1
    assert len(waits) == 1 and 3 <= waits[0] <= 5
    assert not limited.value.secondary
    assert limited.value.retry_after is not None and 590 <= limited.value.retry_after <= 600


def test_server_failures_and_timeouts_are_retried_for_reads_only() -> None:
    fake = _fake()
    fake.add_issue(REPO, 1)
    fake.fail("GET", f"/repos/{REPO}/issues/1", status=502)
    fake.refuse("upstream_failed", "GET", f"/repos/{REPO}/issues/1")
    fake.fail("POST", status=500)
    gh = fake.client()

    issue = run(gh.get(f"/repos/{REPO}/issues/1"))
    with pytest.raises(github.GitHubUnavailable) as write:
        run(gh.post(f"/repos/{REPO}/issues/1/comments", json={"body": "hi"}))

    assert issue["number"] == 1
    assert write.value.ambiguous
    assert fake.repositories[REPO].issues[1].comments == []


def test_an_injected_status_and_a_brokers_refusal_reach_the_caller_typed() -> None:
    fake = _fake()
    fake.add_issue(REPO, 1)
    fake.fail("GET", f"/repos/{REPO}/issues/1", status=404, body={"message": "Not Found"})
    fake.refuse("scope_not_allowed", "POST")
    gh = fake.client()

    with pytest.raises(github.GitHubNotFound):
        run(gh.get(f"/repos/{REPO}/issues/1"))
    with pytest.raises(github.GitHubConnectionRefused) as refused:
        run(gh.post(f"/repos/{REPO}/issues", json={"title": "x"}))

    assert refused.value.code == "scope_not_allowed"
    assert run(gh.get(f"/repos/{REPO}/issues/1"))["number"] == 1


def test_a_read_only_client_never_reaches_the_fake() -> None:
    fake = _fake()
    fake.add_pull(REPO, 7)
    gh = fake.client(read_only=True)

    with pytest.raises(github.GitHubWriteRefused):
        run(gh.post(f"/repos/{REPO}/issues/7/comments", json={"body": "hi"}))
    with pytest.raises(github.GitHubWriteRefused):
        run(gh.graphql("mutation Close { closePullRequest { clientMutationId } }", repository=REPO))

    assert fake.requests == []
    assert [write.path for write in gh.refused] == [f"/repos/{REPO}/issues/7/comments", "/graphql"]


def test_graphql_is_answered_per_named_operation() -> None:
    fake = _fake()
    seen: list[tuple[dict[str, Any], str]] = []

    def checks(variables: Any, repository: str) -> dict[str, Any]:
        seen.append((dict(variables), repository))
        rollup = {"statusCheckRollup": None}
        error = {
            "type": "FORBIDDEN",
            "message": "no",
            "path": ["repository", "pullRequest", "statusCheckRollup"],
        }
        return {"data": {"repository": {"pullRequest": rollup}}, "errors": [error]}

    fake.on_graphql("PullChecks", checks)
    fake.on_graphql("Label", lambda variables, repository: {"data": {"addLabelsToLabelable": {}}})
    gh = fake.client()
    query = "# the checks\nquery PullChecks($number: Int!) { repository { pullRequest } }"

    answer = run(
        gh.graphql(
            query,
            {"number": 7},
            repository=REPO,
            accept=github.forbidden_under("statusCheckRollup"),
        )
    )
    with pytest.raises(github.GitHubGraphQLFailed):
        run(gh.graphql(query, {"number": 7}, repository=REPO))
    run(gh.graphql("mutation Label { addLabelsToLabelable { clientMutationId } }", repository=REPO))
    with pytest.raises(NotImplementedError, match="on_graphql"):
        run(gh.graphql("query Unknown { viewer { login } }", repository=REPO))

    assert [error.type for error in answer.accepted] == ["FORBIDDEN"]
    assert seen[0] == ({"number": 7}, REPO)
    assert [call.path for call in fake.writes()] == ["/graphql"]


def test_an_unknown_repository_is_not_found_and_an_unknown_route_is_not_guessed() -> None:
    fake = _fake()
    gh = fake.client()

    with pytest.raises(github.GitHubNotFound):
        run(gh.get("/repos/acme/missing/pulls"))
    with pytest.raises(NotImplementedError, match="route"):
        run(gh.get(f"/repos/{REPO}/deployments"))
    with pytest.raises(NotImplementedError, match="created"):
        run(gh.get(f"/repos/{REPO}/actions/runs", query={"created": ">=2026-11-01"}))

    assert [call.path for call in fake.unanswered] == [
        f"/repos/{REPO}/deployments",
        f"/repos/{REPO}/actions/runs",
    ]


def test_an_unanswered_call_is_kept_even_when_the_application_swallows_it() -> None:
    fake = _fake()

    async def log_or_placeholder() -> str:
        try:
            return await fake.client().text(f"/repos/{REPO}/actions/runs/1/logs")
        except Exception as error:  # an application's fall-back
            return f"(log unavailable: {type(error).__name__})"

    assert run(log_or_placeholder()) == "(log unavailable: NotImplementedError)"
    assert [call.path for call in fake.unanswered] == [f"/repos/{REPO}/actions/runs/1/logs"]


def test_a_write_body_field_the_fake_doesnt_model_is_refused() -> None:
    fake = _fake()
    fake.add_issue(REPO, 1)

    with pytest.raises(NotImplementedError, match="assignees"):
        run(fake.client().patch(f"/repos/{REPO}/issues/1", json={"assignees": ["alice"]}))

    assert len(fake.unanswered) == 1
    assert fake.repositories[REPO].issues[1].state == "open"


def test_compare_status_and_behind_only_under_branch_protection() -> None:
    fake = _fake()
    behind = fake.add_pull(REPO, 1, behind_by=2, ahead_by=0)
    both = fake.add_pull(REPO, 2, behind_by=2, ahead_by=1, requires_up_to_date=True)
    level = fake.add_pull(REPO, 3, ahead_by=0)
    gh = fake.client()

    def status(head: str, base: str = "main") -> str:
        return run(gh.get(f"/repos/{REPO}/compare/{base}...{head}"))["status"]

    assert [status(behind.head_sha), status(both.head_sha), status(level.head_sha)] == [
        "behind",
        "diverged",
        "identical",
    ]
    assert status("main") == "identical"
    assert run(gh.get(f"/repos/{REPO}/pulls/1"))["mergeable_state"] == "clean"
    assert run(gh.get(f"/repos/{REPO}/pulls/2"))["mergeable_state"] == "behind"


def test_owner_and_name_match_ignoring_case_and_a_zero_page_size_is_the_default() -> None:
    fake = FakeGitHub(login=BOT)
    fake.add_repository("Acme/Widgets")
    for number in range(1, 36):
        fake.add_issue("acme/widgets", number)

    page = run(fake.client().list(f"/repos/{REPO}/issues", query={"per_page": "0"}))

    assert page.complete and len(page.items) == 35
    assert [call.query.get("page") for call in fake.requests] == [None, "2"]


def test_a_test_adds_a_route_the_fake_lacks() -> None:
    fake = _fake()

    def deployments(call: Call, groups: tuple[str, ...]) -> ConnectionResponse:
        return reply(200, [{"id": 1, "environment": call.query.get("environment")}])

    fake.route("GET", r"deployments", deployments)
    found = run(fake.client().get(f"/repos/{REPO}/deployments", query={"environment": "prod"}))

    assert found == [{"id": 1, "environment": "prod"}]


def test_a_check_run_listing_reads_a_pulls_head_by_branch_and_reviews_by_author() -> None:
    fake = _fake()
    pull = fake.add_pull(REPO, 7, head_ref="bot/fix-7")
    fake.add_check_run(
        REPO, pull.head_sha, "acme-reviewer", app_slug="acme-reviewer", output_title="5/5"
    )
    fake.add_review(REPO, 7, "acme-reviewer[bot]", state="APPROVED", body="5/5")
    gh = fake.client()

    checks = run(gh.get(f"/repos/{REPO}/commits/bot/fix-7/check-runs"))
    reviews = run(gh.get(f"/repos/{REPO}/pulls/7/reviews"))

    assert [(c["app"]["slug"], c["output"]["title"]) for c in checks["check_runs"]] == [
        ("acme-reviewer", "5/5")
    ]
    assert [(r["user"]["login"], r["commit_id"]) for r in reviews] == [
        ("acme-reviewer[bot]", pull.head_sha)
    ]


def test_a_pull_listing_filters_its_head_by_owner_and_branch() -> None:
    fake = _fake()
    fake.add_pull(REPO, 7, head_ref="fix")
    gh = fake.client()

    def numbers(head: str) -> list[int]:
        return [
            pull["number"] for pull in run(gh.get(f"/repos/{REPO}/pulls", query={"head": head}))
        ]

    assert numbers("acme:fix") == [7]
    assert numbers("ACME:fix") == [7]
    assert numbers("someone-else:fix") == []
    assert numbers("acme:other") == []
    with pytest.raises(NotImplementedError, match="owner:branch"):
        numbers("fix")
    assert len(fake.unanswered) == 1


def test_pulls_sorted_by_update_default_to_oldest_first_and_issues_to_newest() -> None:
    now = datetime(2026, 11, 12, tzinfo=UTC)
    fake = _fake()
    first = fake.add_pull(REPO, 1, updated_at=now)
    fake.add_pull(REPO, 2, updated_at=now - timedelta(days=1))
    gh = fake.client()

    def numbers(path: str, **query: str) -> list[int]:
        return [item["number"] for item in run(gh.get(f"/repos/{REPO}/{path}", query=query))]

    assert numbers("pulls", sort="updated") == [2, 1]
    assert numbers("pulls", sort="updated", direction="desc") == [1, 2]
    assert numbers("pulls") == [2, 1]
    assert numbers("issues", sort="updated") == [1, 2]
    assert first.number == 1


def test_a_write_that_lands_can_lose_its_answer() -> None:
    fake = _fake()
    issue = fake.add_issue(REPO, 5)
    gh = fake.client()
    fake.fail("PATCH", f"/repos/{REPO}/issues/5", status=504, lands=True)

    with pytest.raises(github.GitHubUnavailable) as lost:
        run(gh.patch(f"/repos/{REPO}/issues/5", json={"title": "Landed"}))

    assert (lost.value.status, lost.value.ambiguous, issue.title) == (504, True, "Landed")
    assert run(gh.patch(f"/repos/{REPO}/issues/5", json={"title": "Next"}))["title"] == "Next"


def test_a_reopened_issue_says_so() -> None:
    fake = _fake()
    fake.add_issue(REPO, 5)
    gh = fake.client()

    run(gh.patch(f"/repos/{REPO}/issues/5", json={"state": "closed", "state_reason": "completed"}))
    reopened = run(gh.patch(f"/repos/{REPO}/issues/5", json={"state": "open"}))

    assert (reopened["state"], reopened["state_reason"]) == ("open", "reopened")


def test_a_since_with_no_offset_is_read_as_utc() -> None:
    now = datetime(2026, 11, 12, 8, 0, tzinfo=UTC)
    fake = _fake(clock=lambda: now)
    fake.add_issue(REPO, 1)
    fake.add_comment(REPO, 1, "hi")
    gh = fake.client()

    issues = run(gh.get(f"/repos/{REPO}/issues", query={"since": "2026-11-12T07:59:00"}))
    later = run(gh.get(f"/repos/{REPO}/issues/1/comments", query={"since": "2026-11-12T08:01:00"}))

    assert [issue["number"] for issue in issues] == [1]
    assert later == []


def test_a_since_is_compared_with_whole_seconds() -> None:
    made = datetime(2026, 11, 12, 8, 0, 0, 750_000, tzinfo=UTC)
    fake = _fake(clock=lambda: made)
    fake.add_issue(REPO, 1)
    fake.add_comment(REPO, 1, "hi")
    gh = fake.client()

    def found(path: str, since: str) -> int:
        return len(run(gh.get(f"/repos/{REPO}/{path}", query={"since": since})))

    # Within the second the comment was made in, GitHub leaves it out and keeps the issue.
    for path, within in (("issues/1/comments", 0), ("issues/comments", 0), ("issues", 1)):
        assert found(path, "2026-11-12T08:00:00Z") == 1
        assert found(path, "2026-11-12T08:00:00.250Z") == within
        assert found(path, "2026-11-12T08:00:01Z") == 0


def test_labels_are_added_from_an_array_and_kept_once() -> None:
    fake = _fake()
    fake.add_issue(REPO, 1)
    gh = fake.client()
    path = f"/repos/{REPO}/issues/1/labels"

    added = run(gh.post(path, json=["bug", "bug"]))
    run(gh.put(path, json={"labels": ["ready", "ready"]}))
    run(gh.delete(f"{path}/ready"))

    assert [label["name"] for label in added] == ["bug"]
    assert fake.repositories[REPO].issues[1].labels == []


def test_a_commits_combined_status_takes_each_contexts_latest() -> None:
    now = datetime(2026, 11, 12, tzinfo=UTC)
    fake = _fake()
    pull = fake.add_pull(REPO, 7)
    fake.add_status(REPO, pull.head_sha, "deploy", state="failure", created_at=now)
    fake.add_status(REPO, pull.head_sha, "deploy", state="success", created_at=now + timedelta(1))
    fake.add_status(REPO, pull.head_sha, "lint", state="pending", created_at=now)
    gh = fake.client()

    combined = run(gh.get(f"/repos/{REPO}/commits/{pull.head_sha}/status"))
    empty = run(gh.get(f"/repos/{REPO}/commits/{'0' * 40}/status"))

    assert combined["state"] == "pending"
    assert [(s["context"], s["state"]) for s in combined["statuses"]] == [
        ("deploy", "success"),
        ("lint", "pending"),
    ]
    assert (empty["state"], empty["statuses"]) == ("pending", [])


def test_the_pull_request_read_model_reads_a_pull_from_the_fake() -> None:
    fake = _fake()
    pull = fake.add_pull(REPO, 7, behind_by=2, labels=["ready"], author="acme-agent[bot]")
    ci = fake.add_workflow_run(REPO, pull.head_sha, conclusion="failure")
    fake.add_check_run(REPO, pull.head_sha, "tests", run=ci, conclusion="failure")
    fake.add_status(REPO, pull.head_sha, "deploy", state="success")
    fake.add_review(REPO, 7, "acme-reviewer[bot]", state="APPROVED")
    fake.add_comment(REPO, 7, "Looks risky.", author="alice")

    facts = run(github_pulls.read_pull(fake.client(read_only=True), REPO, 7))

    assert (facts.state, facts.labels, facts.author) == ("open", ("ready",), "acme-agent[bot]")
    assert (facts.behind_by, facts.ahead_by, facts.gaps) == (2, 1, ())
    assert facts.checks.state == "failed"
    assert facts.checks.failed_names == ("tests",)
    assert [review.author for review in facts.reviews] == ["acme-reviewer[bot]"]
    assert [comment.author for comment in facts.comments or ()] == ["alice"]
    assert not fake.unanswered


def test_the_compare_query_resolves_branches_but_not_pull_request_refs() -> None:
    fake = _fake()
    pull = fake.add_pull(REPO, 7, head_ref="fix", behind_by=3, ahead_by=2)
    query = """query PullRequestCompare(
      $base: String!, $head: String!, $branch: String!, $pull: String!
    ) {
      repository(owner: "acme", name: "widgets") {
        ref(qualifiedName: $base) { compare(headRef: $head) { aheadBy behindBy } }
        branch: ref(qualifiedName: $branch) { target { oid } }
        pull: ref(qualifiedName: $pull) { target { oid } }
      }
    }"""

    def compared(head: str) -> dict[str, Any]:
        variables = {"base": "refs/heads/main", "head": head}
        variables |= {"branch": "refs/heads/fix", "pull": "refs/pull/7/head"}
        return run(fake.client().graphql(query, variables, repository=REPO)).data["repository"]

    # As GitHub's GraphQL answers: a pull request's ref doesn't resolve, though a compare takes
    # it, the head commit or the head branch.
    for head in (pull.head_sha, "refs/pull/7/head", "fix"):
        assert compared(head) == {
            "ref": {"compare": {"aheadBy": 2, "behindBy": 3}},
            "branch": {"target": {"oid": pull.head_sha}},
            "pull": None,
        }
    assert compared("b" * 40)["ref"] == {"compare": None}


def test_the_compare_query_takes_the_pull_on_the_compared_base() -> None:
    fake = _fake()
    fake.add_pull(REPO, 7, head_sha="c" * 40, behind_by=1)
    fake.add_pull(REPO, 8, head_sha="c" * 40, base="release", behind_by=4)

    facts = run(github_pulls.read_pull(fake.client(read_only=True), REPO, 8))

    assert (facts.behind_by, facts.ahead_by, facts.gaps) == (4, 1, ())


def test_the_pull_request_listing_reads_its_answer_from_on_graphql() -> None:
    fake = _fake()
    node = {
        "number": 7,
        "title": "Fix the cache",
        "url": f"https://github.com/{REPO}/pull/7",
        "state": "OPEN",
        "isDraft": False,
        "createdAt": "2026-11-12T00:00:00Z",
        "updatedAt": "2026-11-12T00:00:00Z",
        "mergedAt": None,
        "mergeable": "MERGEABLE",
        "mergeStateStatus": "CLEAN",
        "baseRefName": "main",
        "headRefName": "fix",
        "headRefOid": "a" * 40,
        "author": {"__typename": "Bot", "login": "acme-agent"},
        "mergedBy": None,
        "labels": {"nodes": [{"name": "ready"}]},
        "assignees": {"nodes": []},
        "reviewRequests": {"nodes": []},
        "reviews": {"pageInfo": {"hasPreviousPage": False}, "nodes": []},
        "commits": {"nodes": []},
    }
    page = {"pageInfo": {"hasNextPage": False, "endCursor": None}, "nodes": [node]}
    fake.on_graphql(
        "PullRequestFacts",
        lambda variables, repository: {"data": {"repository": {"pullRequests": page}}},
    )

    listed = run(github_pulls.list_pulls(fake.client(), REPO))

    assert listed.complete
    assert [(p.number, p.author, p.labels) for p in listed.pulls] == [
        (7, "acme-agent[bot]", ("ready",))
    ]
    assert not fake.unanswered


def _listed_and_read(facts: github_pulls.PullRequestFacts) -> tuple[Any, ...]:
    """What ``list_pulls`` and ``read_pull`` both read of a pull request."""

    return (
        facts.number,
        facts.title,
        facts.author,
        facts.state,
        facts.draft,
        facts.labels,
        facts.base,
        facts.head_ref,
        facts.head_sha,
        facts.head_committed_at,
        facts.mergeable,
        facts.mergeable_state,
        facts.assignees,
        facts.requested_reviewers,
        facts.requested_teams,
        facts.head_repository,
        facts.default_branch,
        facts.private,
        facts.author_association,
        facts.checks.state,
        facts.checks.complete,
        [(c.name, c.status, c.conclusion, c.app, c.id) for c in facts.checks.ci],
        [(c.name, c.conclusion) for c in facts.checks.reviewer],
        [(r.id, r.author, r.state, r.commit_id, r.submitted_at) for r in facts.reviews],
        [(run.id, run.workflow_id, run.event) for run in _runs(facts)],
    )


def _runs(facts: github_pulls.PullRequestFacts) -> list[github_pulls.CheckWorkflowRun]:
    return [c.workflow_run for c in facts.checks.ci if c.workflow_run is not None]


def test_the_pull_request_listing_is_answered_from_the_pulls_as_read_pull_reads_them() -> None:
    fake = _fake()
    fixed = fake.add_pull(
        REPO,
        7,
        title="Fix the cache",
        author="acme-agent[bot]",
        labels=["ready"],
        assignees=["ana"],
        requested_reviewers=["ben"],
        requested_teams=["core"],
        author_association="MEMBER",
    )
    run_ = fake.add_workflow_run(REPO, fixed.head_sha, workflow_id=11)
    fake.add_check_run(REPO, fixed.head_sha, "test", run=run_, conclusion="failure")
    fake.add_check_run(
        REPO, fixed.head_sha, "lint", run=run_, status="in_progress", conclusion=None
    )
    fake.add_check_run(REPO, fixed.head_sha, "review", app_slug="acme-reviewer")
    fake.add_status(REPO, fixed.head_sha, "deploy", state="pending")
    fake.add_status(REPO, fixed.head_sha, "deploy", state="success")
    fake.add_review(REPO, 7, "cara", state="CHANGES_REQUESTED")
    fake.add_review(REPO, 7, "cara", state="APPROVED")
    fake.add_review(REPO, 7, "dan", state="PENDING")
    fake.add_pull(REPO, 8, draft=True, head_repository="fork/widgets", mergeable=False)
    fake.add_pull(REPO, 9, state="closed")
    gh = fake.client(read_only=True)

    listed = run(github_pulls.list_pulls(gh, REPO, reviewer_app="acme-reviewer"))
    read = {
        number: run(github_pulls.read_pull(gh, REPO, number, reviewer_app="acme-reviewer"))
        for number in (7, 8)
    }

    assert listed.complete
    assert [pull.number for pull in listed.pulls] == [8, 7]
    for pull in listed.pulls:
        assert _listed_and_read(pull) == _listed_and_read(read[pull.number])
    facts = listed.pulls[1]
    assert facts.checks.state is github_pulls.CheckState.FAILED
    assert facts.checks.failed_names == ("test",)
    assert [(r.author, r.state) for r in facts.latest_reviews] == [("cara", "APPROVED")]
    assert (facts.author, facts.labels, facts.requested_teams) == (
        "acme-agent[bot]",
        ("ready",),
        ("core",),
    )
    assert (listed.pulls[0].mergeable, listed.pulls[0].mergeable_state) == (False, "draft")
    assert listed.pulls[0].head_repository == "fork/widgets"
    assert not fake.unanswered


def test_the_pull_request_listing_pages_filters_by_state_and_orders_by_update() -> None:
    fake = _fake(page_size=2)
    start = datetime(2026, 11, 1, tzinfo=UTC)
    for number in range(1, 6):
        fake.add_pull(REPO, number, updated_at=start + timedelta(days=(number * 3) % 5))
    fake.add_pull(REPO, 6, state="closed")
    merged = fake.add_pull(REPO, 7, state="closed")
    merged.merged = True
    gh = fake.client()

    listed = run(github_pulls.list_pulls(gh, REPO, checks=False))
    capped = run(github_pulls.list_pulls(gh, REPO, max_pages=1, page_size=2))
    every = run(github_pulls.list_pulls(gh, REPO, states=None))
    closed = run(github_pulls.list_pulls(gh, REPO, states=[github_pulls.PullState.CLOSED]))
    done = run(github_pulls.list_pulls(gh, REPO, states=[github_pulls.PullState.MERGED]))

    assert [pull.number for pull in listed.pulls] == [3, 1, 4, 2, 5]
    assert listed.complete
    assert all(not pull.checks.complete for pull in listed.pulls)
    queries = [call for call in fake.requests if call.path == "/graphql"]
    assert [json.loads(call.body)["variables"]["cursor"] for call in queries[:3]] == [
        None,
        "2",
        "4",
    ]
    assert ([pull.number for pull in capped.pulls], capped.complete) == ([3, 1], False)
    assert sorted(pull.number for pull in every.pulls) == [1, 2, 3, 4, 5, 6, 7]
    assert [pull.number for pull in closed.pulls] == [6]
    assert [(pull.number, pull.state) for pull in done.pulls] == [
        (7, github_pulls.PullState.MERGED)
    ]
    assert not fake.unanswered


def test_a_pull_reads_as_merged_alike_however_the_test_seeded_it() -> None:
    fake = _fake()
    when = datetime(2026, 11, 1, tzinfo=UTC)
    seeded = [
        fake.add_pull(REPO, 1, merged_at=when),
        fake.add_pull(REPO, 2, merged=True, updated_at=when),
    ]
    set_later = fake.add_pull(REPO, 3, state="closed", updated_at=when)
    set_later.merged = True
    fake.add_pull(REPO, 4, state="closed")
    gh = fake.client()

    listed = run(github_pulls.list_pulls(gh, REPO, states=None, checks=False))
    read = {
        pull.number: run(github_pulls.read_pull(gh, REPO, pull.number)) for pull in listed.pulls
    }

    merged = github_pulls.PullState.MERGED
    states = {pull.number: (pull.state, read[pull.number].state) for pull in listed.pulls}
    assert states == {
        1: (merged, merged),
        2: (merged, merged),
        3: (merged, merged),
        4: (github_pulls.PullState.CLOSED, github_pulls.PullState.CLOSED),
    }
    assert {pull.number: pull.merged_at for pull in listed.pulls} == {
        number: facts.merged_at for number, facts in read.items()
    }
    assert {facts.merged_at for number, facts in read.items() if number != 4} == {when}
    assert [(pull.state, pull.merged) for pull in seeded] == [("closed", True)] * 2
    assert run(gh.list(f"/repos/{REPO}/pulls")).items == ()
    assert not fake.unanswered


def test_the_pull_request_listing_reads_unknown_mergeability_again(
    monkeypatch: pytest.MonkeyPatch, waits: list[float]
) -> None:
    async def record(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(github_pulls, "_sleep", record)
    fake = _fake()
    fake.add_pull(REPO, 7, mergeable_unknown_reads=1)
    fake.add_pull(REPO, 8, mergeable_unknown_reads=2)

    listed = run(github_pulls.list_pulls(fake.client(), REPO, mergeable_wait_seconds=1))

    by_number = {pull.number: pull for pull in listed.pulls}
    assert (by_number[7].mergeable, by_number[7].mergeable_state) == (True, "clean")
    assert (by_number[8].mergeable, by_number[8].mergeable_state) == (None, "unknown")
    operations = [
        json.loads(call.body)["query"].split("(")[0].split()[-1]
        for call in fake.requests
        if call.path == "/graphql"
    ]
    assert operations == ["PullRequestFacts", "Mergeable"]
    assert waits == [1]
    assert not fake.unanswered


def test_the_pull_request_listing_reads_the_latest_reviews_and_first_checks_asked_for() -> None:
    fake = _fake()
    pull = fake.add_pull(REPO, 7)
    for index in range(42):
        fake.add_review(REPO, 7, f"user{index}", state="APPROVED")
    for index in range(101):
        fake.add_check_run(REPO, pull.head_sha, f"check{index}")

    [facts] = run(github_pulls.list_pulls(fake.client(), REPO)).pulls

    assert [review.author for review in facts.reviews] == [f"user{i}" for i in range(2, 42)]
    assert len(facts.checks.ci) == 100 and not facts.checks.complete
    assert {gap.fact for gap in facts.gaps} == {"reviews", "checks"}
    assert facts.checks.state is github_pulls.CheckState.UNKNOWN


def test_the_mergeable_reread_says_a_number_of_no_pull_is_not_found() -> None:
    fake = _fake()
    fake.add_pull(REPO, 7)
    query = (
        "query Mergeable($owner: String!, $name: String!) { repository(owner: $owner, "
        "name: $name) { p7: pullRequest(number: 7) { headRefOid mergeable mergeStateStatus } "
        "p9: pullRequest(number: 9) { headRefOid mergeable mergeStateStatus } } }"
    )

    answer = run(
        fake.client().graphql(
            query, {"owner": "acme", "name": "widgets"}, repository=REPO, accept=lambda e: True
        )
    )

    assert answer.data["repository"]["p7"]["mergeable"] == "MERGEABLE"
    assert answer.data["repository"]["p9"] is None
    assert [(error.type, error.path) for error in answer.accepted] == [
        ("NOT_FOUND", ("repository", "p9"))
    ]


def test_an_empty_query_filter_is_still_refused() -> None:
    fake = _fake()

    with pytest.raises(NotImplementedError, match="by bogus"):
        run(fake.client().get(f"/repos/{REPO}/pulls", query={"bogus": ""}))
    assert run(fake.client().get(f"/repos/{REPO}/pulls", query={"state": []})) == []


def test_a_named_graphql_operation_without_an_answer_is_named_in_the_error() -> None:
    fake = _fake()

    with pytest.raises(NotImplementedError) as caught:
        run(fake.client().graphql("query Viewer { viewer { login } }", repository=REPO))
    with pytest.raises(NotImplementedError, match=r"name it \(query Name"):
        run(fake.client().graphql("{ viewer { login } }", repository=REPO))

    assert str(caught.value) == (
        "FakeGitHub has no answer for the GraphQL operation Viewer; register one with "
        "on_graphql('Viewer', ...)."
    )
    assert len(fake.unanswered) == 2


# A repository's own data: commits, branches, tags, files, check runs it is sent.


def test_a_repository_reads_with_its_default_branch_and_visibility() -> None:
    fake = _fake()
    fake.add_repository("acme/public", default_branch="trunk", private=False)
    fake.add_repository("acme/inner", private=False, internal=True)

    gh = fake.client()
    widgets, public = run(gh.get(f"/repos/{REPO}")), run(gh.get("/repos/acme/public"))
    inner = run(gh.get("/repos/acme/inner"))

    assert (widgets["default_branch"], widgets["private"], widgets["visibility"]) == (
        "main",
        True,
        "private",
    )
    assert (public["full_name"], public["default_branch"], public["private"]) == (
        "acme/public",
        "trunk",
        False,
    )
    assert (public["visibility"], inner["private"], inner["visibility"]) == (
        "public",
        True,
        "internal",
    )


def test_a_pull_names_its_base_commit_repository_and_fork() -> None:
    fake = _fake()
    fake.add_branch(REPO, "main", ["c2" * 20, "c1" * 20])
    fake.add_pull(REPO, 7, head_ref="fix", head_repository="ana/widgets")
    fake.add_pull(REPO, 8, base="release", base_sha="b" * 40)
    fake.add_pull(REPO, 9, head_repository="gone/widgets", head_repository_deleted=True)
    gh = fake.client()

    forked, own = run(gh.get(f"/repos/{REPO}/pulls/7")), run(gh.get(f"/repos/{REPO}/pulls/8"))
    assert run(gh.get(f"/repos/{REPO}/pulls/9"))["head"]["repo"] is None

    assert forked["base"]["sha"] == "c2" * 20 and own["base"]["sha"] == "b" * 40
    assert forked["base"]["repo"]["default_branch"] == "main"
    assert forked["base"]["repo"]["private"] is True
    assert forked["head"]["repo"] == {"full_name": "ana/widgets", "fork": True}
    assert own["head"]["repo"] == {"full_name": REPO, "fork": False}
    by_fork = run(gh.list(f"/repos/{REPO}/pulls", query={"head": "ana:fix"}))
    by_own = run(gh.list(f"/repos/{REPO}/pulls", query={"head": "acme:fix"}))
    assert [pull["number"] for pull in by_fork.items] == [7] and by_own.items == ()


def test_a_pulls_files_are_listed_and_its_base_title_and_state_changed() -> None:
    fake = _fake(page_size=1)
    pull = fake.add_pull(REPO, 7)
    pull.files = [
        testing.ChangedFile("a.py", patch="@@ -1 +1,2 @@\n-x\n+y\n+z"),
        testing.ChangedFile("b.py", "renamed", previous_filename="old.py"),
    ]
    gh = fake.client()

    files = run(gh.list(f"/repos/{REPO}/pulls/7/files")).items
    run(gh.patch(f"/repos/{REPO}/pulls/7", json={"base": "main", "title": "Better"}))

    assert [(item["filename"], item["additions"], item["deletions"]) for item in files] == [
        ("a.py", 2, 1),
        ("b.py", 0, 0),
    ]
    assert files[1]["previous_filename"] == "old.py" and "patch" not in files[1]
    assert (pull.base, pull.title) == ("main", "Better")
    with pytest.raises(github.GitHubConflict):
        run(gh.patch(f"/repos/{REPO}/pulls/7", json={"base": "nowhere"}))
    assert not fake.unanswered


def test_a_patch_counts_every_changed_line_whatever_its_content() -> None:
    fake = _fake()
    pull = fake.add_pull(REPO, 7)
    pull.files = [testing.ChangedFile("a.sql", patch="@@ -1,2 +1,2 @@\n--- old\n+++counter;\n x")]
    files = run(fake.client().list(f"/repos/{REPO}/pulls/7/files")).items
    assert [(item["additions"], item["deletions"], item["changes"]) for item in files] == [
        (1, 1, 2)
    ]


def test_retargeting_a_pull_reads_its_base_from_the_new_branch() -> None:
    fake = _fake()
    fake.add_pull(REPO, 7, base_sha="a" * 40)
    fake.add_branch(REPO, "release", ["b" * 40])
    gh = fake.client()

    retargeted = run(gh.patch(f"/repos/{REPO}/pulls/7", json={"base": "release"}))
    assert retargeted["base"]["ref"] == "release" and retargeted["base"]["sha"] == "b" * 40


def test_a_full_sha_reads_as_a_commit_from_a_pull_branch_or_check() -> None:
    fake = _fake()
    pull = fake.add_pull(REPO, 7, base_sha="a" * 40)
    fake.add_branch(REPO, "release", ["b" * 40])
    fake.add_check_run(REPO, "c" * 40, "tests")
    gh = fake.client()

    for ref, sha in [
        (pull.head_sha, pull.head_sha),
        ("a" * 40, "a" * 40),
        ("b" * 40, "b" * 40),
        ("release", "b" * 40),
        ("c" * 40, "c" * 40),
    ]:
        assert run(gh.get(f"/repos/{REPO}/commits/{ref}"))["sha"] == sha


def test_commits_are_listed_newest_first_and_read_with_their_files() -> None:
    fake = _fake(page_size=2)
    first = fake.add_commit(REPO, "c1" * 20, branch="main", message="Start")
    second = fake.add_commit(
        REPO,
        "c2" * 20,
        branch="main",
        message="Fix it",
        author="Ana",
        files=[testing.ChangedFile(name, "added", "+x") for name in ("a.py", "b.py", "c.py")],
    )
    gh = fake.client()

    listed = run(gh.list(f"/repos/{REPO}/commits", query={"sha": "main"}))
    read = run(gh.get(f"/repos/{REPO}/commits/{second.sha}"))
    files = run(gh.list(f"/repos/{REPO}/commits/{second.sha}", item_key="files"))
    git = run(gh.get(f"/repos/{REPO}/git/commits/{second.sha}"))

    assert [item["sha"] for item in listed.items] == [second.sha, first.sha]
    assert second.parents == [first.sha]
    assert read["commit"]["message"] == "Fix it" and read["commit"]["author"]["name"] == "Ana"
    assert read["parents"] == [{"sha": first.sha}]
    assert [item["filename"] for item in files.items] == ["a.py", "b.py", "c.py"]
    assert (git["message"], git["parents"]) == ("Fix it", [{"sha": first.sha}])
    with pytest.raises(github.GitHubNotFound):
        run(gh.get(f"/repos/{REPO}/commits", query={"sha": "nowhere"}))
    with pytest.raises(github.GitHubConflict) as missing:
        run(gh.get(f"/repos/{REPO}/commits/{'f' * 40}"))
    assert missing.value.status == 422


def test_a_compare_of_histories_lists_the_new_commits_oldest_first() -> None:
    fake = _fake()
    base = fake.add_commit(REPO, "c1" * 20, branch="main")
    fake.add_tag(REPO, "v1.0.0", base.sha)
    later = [fake.add_commit(REPO, branch="main", message=f"Change {n}").sha for n in (1, 2)]
    pull = fake.add_pull(REPO, 7)
    gh = fake.client()

    compared = run(gh.get(f"/repos/{REPO}/compare/{base.sha}...main"))
    fake.add_branch(
        REPO, pull.head_ref, ["d1" * 20, *fake.repository(REPO).branches["main"].commits]
    )
    own = run(gh.list(f"/repos/{REPO}/compare/{base.sha}...{pull.head_ref}", item_key="commits"))
    behind = run(gh.get(f"/repos/{REPO}/compare/main...{base.sha}"))

    assert [item["sha"] for item in compared["commits"]] == later
    assert (compared["status"], compared["ahead_by"], compared["behind_by"]) == ("ahead", 2, 0)
    assert [item["sha"] for item in own.items] == [*later, "d1" * 20]
    assert (behind["status"], behind["behind_by"]) == ("behind", 2)
    with pytest.raises(github.GitHubNotFound):
        run(gh.get(f"/repos/{REPO}/compare/{'f' * 40}...main"))


def test_a_compare_with_a_pull_head_of_no_branch_reads_the_pulls_counts() -> None:
    fake = _fake()
    fake.add_branch(REPO, "main", ["a1" * 20, "a2" * 20])
    pull = fake.add_pull(REPO, 7, head_ref="feat", ahead_by=3, behind_by=1)
    gh = fake.client()

    for head in (pull.head_sha, "feat"):
        compared = run(gh.get(f"/repos/{REPO}/compare/main...{head}"))
        assert (compared["status"], compared["ahead_by"], compared["behind_by"]) == (
            "diverged",
            3,
            1,
        )


def test_a_commits_pull_requests_are_those_it_heads_or_merged() -> None:
    fake = _fake()
    fake.add_pull(REPO, 7)
    merged = fake.add_pull(REPO, 8)
    gh = fake.client()
    run(gh.put(f"/repos/{REPO}/pulls/8/merge", json={"merge_method": "squash"}))

    found = run(gh.get(f"/repos/{REPO}/commits/{merged.merge_commit_sha}/pulls"))
    assert [pull["number"] for pull in found] == [8]
    assert run(gh.get(f"/repos/{REPO}/commits/{'f' * 40}/pulls")) == []


def test_branches_and_refs_read_and_a_deleted_branch_is_gone() -> None:
    fake = _fake()
    fake.add_branch(REPO, "main", ["c1" * 20], protected=True)
    pull = fake.add_pull(REPO, 7, head_ref="feature/x")
    gh = fake.client()

    main = run(gh.get(f"/repos/{REPO}/branches/main"))
    head = run(gh.get(f"/repos/{REPO}/branches/feature/x"))
    ref = run(gh.get(f"/repos/{REPO}/git/ref/heads/feature/x"))
    run(gh.delete(f"/repos/{REPO}/git/refs/heads/feature/x"))

    assert (main["commit"]["sha"], main["protected"]) == ("c1" * 20, True)
    assert (head["commit"]["sha"], head["protected"]) == (pull.head_sha, False)
    assert ref == {
        "ref": "refs/heads/feature/x",
        "object": {"sha": pull.head_sha, "type": "commit"},
    }
    assert fake.repository(REPO).deleted_branches == {"feature/x"}
    with pytest.raises(github.GitHubNotFound) as gone:
        run(gh.get(f"/repos/{REPO}/branches/feature/x"))
    assert "Branch not found" in gone.value.message
    with pytest.raises(github.GitHubConflict):
        run(gh.delete(f"/repos/{REPO}/git/refs/heads/feature/x"))


def test_tags_are_listed_newest_added_first() -> None:
    fake = _fake()
    fake.add_tag(REPO, "v1.0.0", "c1" * 20)
    fake.add_tag(REPO, "v1.1.0", "c2" * 20)

    tags = run(fake.client().get(f"/repos/{REPO}/tags"))

    assert tags == [
        {"name": "v1.1.0", "commit": {"sha": "c2" * 20}},
        {"name": "v1.0.0", "commit": {"sha": "c1" * 20}},
    ]


def test_files_and_blobs_read_as_raw_bytes_or_base64() -> None:
    fake = _fake()
    blob = fake.add_blob(REPO, b"\x89PNG\x00")
    fake.add_commit(REPO, "c1" * 20)
    fake.set_file(REPO, "docs/a.md", b"# A\n", ref="main")
    fake.set_file(REPO, "docs/a.md", b"# Old\n", ref="c1" * 20)
    gh = fake.client()
    raw = github.RAW_MEDIA_TYPE

    at_main = run(gh.request("GET", f"/repos/{REPO}/contents/docs/a.md", accept=raw))
    old = run(
        gh.request("GET", f"/repos/{REPO}/contents/docs/a.md", query={"ref": "c1" * 20}, accept=raw)
    )
    listed = run(gh.get(f"/repos/{REPO}/contents/docs/a.md"))
    blob_bytes = run(gh.request("GET", f"/repos/{REPO}/git/blobs/{blob}", accept=raw))
    blob_json = run(gh.get(f"/repos/{REPO}/git/blobs/{blob}"))

    assert (at_main.body, old.body, blob_bytes.body) == (b"# A\n", b"# Old\n", b"\x89PNG\x00")
    assert base64.b64decode(listed["content"]) == b"# A\n" and listed["path"] == "docs/a.md"
    assert (base64.b64decode(blob_json["content"]), blob_json["sha"]) == (b"\x89PNG\x00", blob)
    assert run(gh.text(f"/repos/{REPO}/contents/docs/a.md")) == "# A\n"
    with pytest.raises(github.GitHubNotFound):
        run(gh.get(f"/repos/{REPO}/contents/missing.md"))
    with pytest.raises(github.GitHubNotFound):
        run(gh.get(f"/repos/{REPO}/git/blobs/{'f' * 40}"))


def test_a_blobs_sha_is_gits() -> None:
    fake = _fake()
    # `git hash-object` of an empty file.
    assert fake.add_blob(REPO, b"") == "e69de29bb2d1d6434b8b29ae775ad8c2e48c5391"


def test_an_app_creates_a_check_run_that_replaces_its_earlier_one() -> None:
    fake = _fake(clock=lambda: datetime(2026, 12, 1, 9, tzinfo=UTC))
    gh = fake.client()
    sha = "a" * 40
    ci = fake.add_check_run(REPO, sha, "tests")
    output = {"title": "1 finding", "summary": "s", "annotations": [{"path": "a.py"}]}

    first = run(gh.post(f"/repos/{REPO}/check-runs", json={"name": "public", "head_sha": sha}))
    second = run(
        gh.post(
            f"/repos/{REPO}/check-runs",
            json={"name": "public", "head_sha": sha, "conclusion": "failure", "output": output},
        )
    )
    listed = run(gh.list(f"/repos/{REPO}/commits/{sha}/check-runs", item_key="check_runs"))

    assert (first["status"], first["completed_at"]) == ("queued", None)
    assert (second["status"], second["completed_at"]) == ("completed", "2026-12-01T09:00:00Z")
    assert second["app"] == {"slug": "acme-keeper"}
    assert second["check_suite"] == first["check_suite"] != {"id": ci.check_suite_id}
    assert [(item["name"], item["conclusion"]) for item in listed.items] == [
        ("tests", "success"),
        ("public", "failure"),
    ]
    [made] = [check for check in fake.repository(REPO).check_runs if check.id == second["id"]]
    assert made.annotations == [{"path": "a.py"}] and made.output_title == "1 finding"
    assert listed.items[0]["completed_at"] == "2026-12-01T09:00:00Z"


def test_a_check_runs_details_url_and_external_id_are_kept() -> None:
    fake = _fake()
    pull = fake.add_pull(REPO, 7)
    url, added_url = "https://ci.example.com/jobs/42", "https://ci.example.com/jobs/43"
    fake.add_check_run(REPO, pull.head_sha, "lint", details_url=added_url, external_id="43")
    gh = fake.client()
    asked = {"name": "deploy", "head_sha": pull.head_sha, "details_url": url, "external_id": "42"}

    made = run(gh.post(f"/repos/{REPO}/check-runs", json=asked))
    listed = run(
        gh.list(f"/repos/{REPO}/commits/{pull.head_sha}/check-runs", item_key="check_runs")
    )

    assert (made["details_url"], made["external_id"]) == (url, "42")
    assert [(item["name"], item["details_url"], item["external_id"]) for item in listed.items] == [
        ("lint", added_url, "43"),
        ("deploy", url, "42"),
    ]
    checks = run(github.read_pull(gh, REPO, 7)).checks.ci
    assert sorted((check.name, check.url) for check in checks) == [
        ("deploy", url),
        ("lint", added_url),
    ]
    assert not fake.unanswered


def test_only_an_app_creates_check_runs() -> None:
    fake = FakeGitHub(login="octocat")
    fake.add_repository(REPO)
    with pytest.raises(github.GitHubPermissionDenied):
        run(fake.client().post(f"/repos/{REPO}/check-runs", json={"name": "x", "head_sha": "a"}))


def test_runs_and_checks_take_an_id_and_no_id_is_given_twice() -> None:
    fake = _fake()
    run_ = fake.add_workflow_run(REPO, "a" * 40, id=5002)
    check = fake.add_check_run(REPO, "a" * 40, "tests", run=run_, id=5003)
    others = [fake.add_check_run(REPO, "a" * 40, f"job {n}").id for n in range(4)]

    assert (run_.id, check.id) == (5002, 5003)
    assert not {5002, 5003} & set(others)
    with pytest.raises(ValueError, match="taken"):
        fake.add_check_run(REPO, "a" * 40, "again", id=5003)
    with pytest.raises(ValueError, match="taken"):
        fake.add_workflow_run(REPO, "a" * 40, id=others[0])


def test_a_merge_lands_its_commit_with_the_title_and_message_asked_for() -> None:
    fake = _fake()
    fake.add_commit(REPO, "c1" * 20, branch="main")
    pull = fake.add_pull(REPO, 7, title="Fix the cache", author="ana")
    pull.files = [testing.ChangedFile("a.py", patch="+x")]
    other = fake.add_pull(REPO, 8, title="Tidy")
    gh = fake.client()

    body = {"merge_method": "squash", "commit_title": "Keep the cache", "commit_message": "Why."}
    run(gh.put(f"/repos/{REPO}/pulls/7/merge", json=body))
    run(gh.put(f"/repos/{REPO}/pulls/8/merge", json={"merge_method": "squash"}))
    commits = fake.repository(REPO).commits

    landed = commits[pull.merge_commit_sha or ""]
    assert (landed.message, landed.author, landed.parents) == (
        "Keep the cache\n\nWhy.",
        "ana",
        ["c1" * 20],
    )
    assert [changed.filename for changed in landed.files] == ["a.py"]
    assert commits[other.merge_commit_sha or ""].message == "Tidy (#8)"
    assert fake.repository(REPO).branches["main"].commits[:2] == [
        other.merge_commit_sha,
        pull.merge_commit_sha,
    ]
    facts = run(github.read_pull(gh, REPO, 7))
    assert facts.state is github.PullState.MERGED
    fake.add_pull(REPO, 9)
    with pytest.raises(github.GitHubConflict):
        run(gh.put(f"/repos/{REPO}/pulls/9/merge", json={"merge_method": "octopus"}))


def _compared(gh: github.GitHubClient, base: str, head: str) -> tuple[str, int, int, str]:
    found = run(gh.get(f"/repos/{REPO}/compare/{base}...{head}"))
    return found["status"], found["ahead_by"], found["behind_by"], found["merge_base_commit"]["sha"]


def test_a_merge_of_diverged_branches_keeps_each_commits_own_ancestry() -> None:
    fake = _fake()
    a, b, c = ("a" * 40, "b" * 40, "c" * 40)
    fake.add_branch(REPO, "main", [b, a])
    fake.add_branch(REPO, "topic", [c, a])
    pull = fake.add_pull(REPO, 7, head_ref="topic", head_sha=c)
    gh = fake.client()

    assert run(github.read_pull(gh, REPO, 7)).behind_by == 1
    run(gh.put(f"/repos/{REPO}/pulls/7/merge", json={"merge_method": "merge"}))
    merge = pull.merge_commit_sha or ""

    assert fake.repository(REPO).commits[merge].parents == [b, c]
    listed = run(gh.list(f"/repos/{REPO}/commits"))
    assert [item["sha"] for item in listed.items] == [merge, c, b, a]
    for head in ("topic", c):
        assert _compared(gh, "main", head) == ("behind", 0, 2, c)
    behind = run(gh.get(f"/repos/{REPO}/compare/{c}...main"))
    assert [item["sha"] for item in behind["commits"]] == [b, merge]
    assert _compared(gh, a, "main") == ("ahead", 3, 0, a)
    assert _compared(gh, b, c) == ("diverged", 1, 1, a)
    assert run(github.read_pull(gh, REPO, 7)).ahead_by == 0


def test_deleting_a_merged_branch_keeps_its_commits_in_the_bases_history() -> None:
    fake = _fake()
    a, b, c, d = ("a" * 40, "b" * 40, "c" * 40, "d" * 40)
    fake.add_branch(REPO, "main", [b, a])
    fake.add_branch(REPO, "topic", [d, c, a])
    fake.add_pull(REPO, 7, head_ref="topic", head_sha=d)
    gh = fake.client()
    run(gh.put(f"/repos/{REPO}/pulls/7/merge", json={}))

    def history() -> tuple[list[str], tuple[str, int, int, str], tuple[str, int, int, str]]:
        listed = run(gh.list(f"/repos/{REPO}/commits")).items
        return [item["sha"] for item in listed], _compared(gh, a, "main"), _compared(gh, b, d)

    merged = history()
    run(gh.delete(f"/repos/{REPO}/git/refs/heads/topic"))

    assert c in merged[0]
    assert history() == merged

    # A one-commit branch's commit stays a merge's second parent after the branch goes.
    e = "e" * 40
    fake.add_branch(REPO, "single", [e])
    fake.add_commit(REPO, "f" * 40, branch="main", parents=[merged[0][0], e])
    run(gh.delete(f"/repos/{REPO}/git/refs/heads/single"))
    assert e in [item["sha"] for item in run(gh.list(f"/repos/{REPO}/commits")).items]


def test_generated_commits_read_with_the_github_accounts_that_made_them() -> None:
    fake = _fake()
    fake.add_commit(REPO, "a" * 40, branch="main", author_login="ana")
    fake.add_pull(REPO, 7, behind_by=1, author="ana")
    fake.add_pull(REPO, 8, author="bo")
    fake.add_pull(REPO, 9, author="bo")
    gh = fake.client()

    before = run(gh.get(f"/repos/{REPO}/pulls/7"))["head"]["sha"]
    updated = fake.finish_update(REPO, 7).sha
    squashed = run(gh.put(f"/repos/{REPO}/pulls/8/merge", json={"merge_method": "squash"}))["sha"]
    merged = run(gh.put(f"/repos/{REPO}/pulls/9/merge", json={"merge_method": "merge"}))["sha"]
    compared = run(gh.get(f"/repos/{REPO}/compare/{before}...{updated}"))["commits"]

    def accounts(read: dict[str, Any]) -> tuple[Any, Any]:
        return read["author"], read["committer"]

    github_bot = {"login": "web-flow", "type": "User"}
    assert accounts(compared[-1]) == ({"login": BOT, "type": "Bot"}, github_bot)
    assert accounts(run(gh.get(f"/repos/{REPO}/commits/{squashed}"))) == (
        {"login": "bo", "type": "User"},
        github_bot,
    )
    assert accounts(run(gh.get(f"/repos/{REPO}/branches/main"))["commit"]) == (
        {"login": BOT, "type": "Bot"},
        github_bot,
    )
    assert run(gh.get(f"/repos/{REPO}/branches/main"))["commit"]["sha"] == merged
    assert accounts(run(gh.get(f"/repos/{REPO}/commits/{'a' * 40}"))) == (
        {"login": "ana", "type": "User"},
        None,
    )


def test_branch_protection_and_the_update_read_the_pulls_history() -> None:
    fake = _fake()
    a, b, c = ("a" * 40, "b" * 40, "c" * 40)
    fake.add_branch(REPO, "main", [b, a])
    fake.add_branch(REPO, "topic", [c, a])
    pull = fake.add_pull(REPO, 7, head_ref="topic", head_sha=c, requires_up_to_date=True)
    gh = fake.client()
    path = f"/repos/{REPO}/pulls/7"

    behind = run(gh.get(path))
    with pytest.raises(github.GitHubError) as refused:
        run(gh.put(f"{path}/merge", json={"sha": c}))
    updated = run(gh.request("PUT", f"{path}/update-branch", json={"expected_head_sha": c}))
    fake.finish_update(REPO, 7)
    after = run(gh.get(path))
    facts = run(github.read_pull(gh, REPO, 7))
    compared = _compared(gh, "main", "topic")
    merged = run(gh.put(f"{path}/merge", json={"sha": pull.head_sha}))

    assert behind["mergeable_state"] == "behind"
    assert refused.value.status == 405
    assert updated.status == 202
    assert after["mergeable_state"] == "clean"
    assert after["head"]["sha"] == pull.head_sha != c
    assert (facts.behind_by, facts.ahead_by) == (0, 2)
    assert compared == ("ahead", 2, 0, b)
    assert merged["merged"] is True


def test_a_pinned_sha_reads_as_itself_after_its_branch_is_recreated() -> None:
    fake = _fake()
    old, new = ("1" * 40, "2" * 40)
    pull = fake.add_pull(REPO, 8, head_ref="topic", head_sha=old, state="closed")
    fake.add_branch(REPO, "topic", [new])
    fake.add_commit(REPO, new, message="Start again")
    gh = fake.client()

    full = run(gh.get(f"/repos/{REPO}/commits/{old}"))
    git = run(gh.get(f"/repos/{REPO}/git/commits/{old}"))

    assert full["sha"] == git["sha"] == old
    assert (full["files"], full["parents"], git["parents"]) == ([], [], [])
    assert full["commit"]["message"] == git["message"] == ""
    assert full["commit"]["committer"] == git["committer"]
    assert git["committer"]["date"] == pull.committed_at.strftime("%Y-%m-%dT%H:%M:%SZ")
    assert run(gh.get(f"/repos/{REPO}/commits/topic"))["sha"] == new


def _routes_agree(gh: github.GitHubClient, number: int) -> tuple[int, int]:
    """A pull's ahead and behind as its compare, its own read and ``read_pull`` report them,
    once they agree, with the commit routes agreeing on its head."""

    pull = run(gh.get(f"/repos/{REPO}/pulls/{number}"))
    head, base = pull["head"]["sha"], pull["base"]["ref"]
    compared = run(gh.get(f"/repos/{REPO}/compare/{base}...{head}"))
    facts = run(github.read_pull(gh, REPO, number))
    full = run(gh.get(f"/repos/{REPO}/commits/{head}"))
    git = run(gh.get(f"/repos/{REPO}/git/commits/{head}"))
    counts = compared["behind_by"], compared["ahead_by"]
    assert (facts.behind_by, facts.ahead_by) == counts
    assert facts.head_sha == full["sha"] == git["sha"] == head
    assert full["parents"] == [{"sha": parent["sha"]} for parent in git["parents"]]
    assert (full["commit"]["author"], full["commit"]["committer"]) == (
        git["author"],
        git["committer"],
    )
    if pull["state"] == "open":
        assert pull["mergeable_state"] == ("behind" if counts[0] else "clean")
        branch = run(gh.get(f"/repos/{REPO}/branches/{pull['head']['ref']}"))
        assert branch["commit"]["sha"] == head
        on_branch = run(gh.get(f"/repos/{REPO}/compare/{base}...{pull['head']['ref']}"))
        assert (on_branch["behind_by"], on_branch["ahead_by"]) == counts
    return counts


def test_every_route_reports_the_same_history() -> None:
    fake = _fake()
    a, b, c, d = ("a" * 40, "b" * 40, "c" * 40, "d" * 40)
    fake.add_branch(REPO, "main", [b, a])
    fake.add_branch(REPO, "diverged", [c, a])
    fake.add_branch(REPO, "behind", [a])
    fake.add_branch(REPO, "merged", [d, b, a])
    up_to_date = {"requires_up_to_date": True}
    fake.add_pull(REPO, 1, head_ref="diverged", head_sha=c, **up_to_date)
    fake.add_pull(REPO, 2, head_ref="behind", head_sha=a, ahead_by=0, **up_to_date)
    fake.add_pull(REPO, 3, head_ref="merged", head_sha=d, **up_to_date)
    # A closed pull whose branch was recreated at a commit outside its head's history.
    fake.add_pull(REPO, 4, head_ref="old", head_sha="e" * 40, state="closed", ahead_by=2)
    fake.add_branch(REPO, "old", [fake.add_commit(REPO, "f" * 40, parents=[b]).sha])
    gh = fake.client()

    assert _routes_agree(gh, 1) == (1, 1)
    assert _routes_agree(gh, 2) == (1, 0)
    run(gh.put(f"/repos/{REPO}/pulls/3/merge", json={"merge_method": "merge"}))
    # The merge commit is only the base's, and moves the other pulls further behind.
    assert _routes_agree(gh, 3) == (1, 0)
    assert _routes_agree(gh, 1) == (3, 1)
    # Outside the history the pull's own counts stand; its branch is another commit's history.
    assert _routes_agree(gh, 4) == (0, 2)
    assert _compared(gh, "main", "old")[1:3] == (1, 2)


def test_an_open_pulls_head_follows_its_branch_however_it_moves() -> None:
    fake = _fake()
    a, b, c, d = ("a" * 40, "b" * 40, "c" * 40, "d" * 40)
    fake.add_branch(REPO, "main", [a])
    fake.add_branch(REPO, "topic", [b, a])
    pull = fake.add_pull(REPO, 7, head_ref="topic", head_sha=b)
    gh = fake.client()
    path = f"/repos/{REPO}/pulls/7"

    pushed = fake.add_commit(REPO, c, branch="topic").sha
    assert run(gh.get(path))["head"]["sha"] == pushed
    assert run(github.read_pull(gh, REPO, 7)).head_sha == pushed
    assert fake.add_review(REPO, 7, "hubot").commit_id == pushed
    assert _routes_agree(gh, 7) == (0, 2)
    assert [item["number"] for item in run(gh.list(f"/repos/{REPO}/commits/{c}/pulls")).items] == [
        7
    ]
    with pytest.raises(github.GitHubConflict) as stale:
        run(gh.put(f"{path}/merge", json={"sha": b}))
    assert stale.value.status == 409
    assert pull.head_sha == b

    # A direct edit of the branch's commits moves the head too.
    fake.repository(REPO).branches["topic"].commits.insert(0, d)
    assert run(github.read_pull(gh, REPO, 7)).head_sha == d
    assert _routes_agree(gh, 7) == (0, 3)

    merged = run(gh.put(f"{path}/merge", json={"sha": d}))
    assert merged["merged"]
    # A merged pull keeps the head it was merged at when its branch moves on.
    fake.add_commit(REPO, "e" * 40, branch="topic")
    assert run(gh.get(path))["head"]["sha"] == pull.head_sha == d


def test_a_pull_added_on_a_branch_without_a_head_starts_at_the_branchs_tip() -> None:
    fake = _fake()
    a, b = ("a" * 40, "b" * 40)
    fake.add_branch(REPO, "main", [a])
    fake.add_branch(REPO, "topic", [b, a])
    pull = fake.add_pull(REPO, 7, head_ref="topic")
    fake.add_check_run(REPO, pull.head_sha, "tests", conclusion="failure")

    facts = run(github.read_pull(fake.client(read_only=True), REPO, 7))

    assert pull.head_sha == facts.head_sha == b
    assert facts.checks.state == "failed"
    assert facts.checks.failed_names == ("tests",)
    # A branch with no commits given, or none at all, keeps the head made from the number.
    fake.add_branch(REPO, "empty")
    assert fake.add_pull(REPO, 8, head_ref="empty").head_sha not in (a, b, "")
    assert fake.add_pull(REPO, 9).head_sha not in (a, b, "")


def test_a_pull_given_a_head_off_its_branch_keeps_it_but_reads_at_the_branch() -> None:
    fake = _fake()
    a, b, c = ("a" * 40, "b" * 40, "c" * 40)
    fake.add_branch(REPO, "topic", [b, a])
    pull = fake.add_pull(REPO, 7, head_ref="topic", head_sha=c)

    assert pull.head_sha == c
    assert run(github.read_pull(fake.client(read_only=True), REPO, 7)).head_sha == b


def test_a_pull_request_is_still_constructed_with_its_head_sha() -> None:
    pull = testing.PullRequest(1, head_sha="abc")
    pull.head_sha = "def"

    assert pull.head_sha == "def"
    assert testing.PullRequest(1, "title").head_sha == ""


def test_the_first_push_to_a_pulls_implicit_branch_keeps_its_old_head_below() -> None:
    fake = _fake()
    fake.add_repository(REPO)
    pull = fake.add_pull(REPO, 7, head_ref="topic")
    old = pull.head_sha
    gh = fake.client()
    assert run(gh.get(f"/repos/{REPO}/branches/topic"))["commit"]["sha"] == old

    new = fake.add_commit(REPO, branch="topic")

    assert new.parents == [old]
    assert run(gh.get(f"/repos/{REPO}/pulls/7"))["head"]["sha"] == new.sha
    compared = run(gh.get(f"/repos/{REPO}/compare/{old}...{new.sha}"))
    assert (compared["ahead_by"], compared["behind_by"]) == (1, 0)
    assert [commit["sha"] for commit in compared["commits"]] == [new.sha]
    assert run(gh.get(f"/repos/{REPO}/commits/{old}"))["sha"] == old


def test_a_merge_into_a_pulls_branch_moves_that_pulls_head() -> None:
    fake = _fake()
    a, b, c = ("a" * 40, "b" * 40, "c" * 40)
    fake.add_branch(REPO, "main", [a])
    fake.add_branch(REPO, "topic", [b, a])
    fake.add_branch(REPO, "sub", [c, b, a])
    fake.add_pull(REPO, 7, head_ref="topic", head_sha=b)
    fake.add_pull(REPO, 8, head_ref="sub", head_sha=c, base="topic")
    gh = fake.client()

    landed = run(gh.put(f"/repos/{REPO}/pulls/8/merge", json={"merge_method": "squash"}))["sha"]

    assert run(gh.get(f"/repos/{REPO}/pulls/7"))["head"]["sha"] == landed
    with pytest.raises(github.GitHubConflict) as stale:
        run(gh.put(f"/repos/{REPO}/pulls/7/merge", json={"sha": b}))
    assert stale.value.status == 409
    assert run(gh.put(f"/repos/{REPO}/pulls/7/merge", json={"sha": landed}))["merged"]


def test_a_pull_keeps_its_last_head_when_its_branch_is_deleted_or_it_closes() -> None:
    fake = _fake()
    a, b, c = ("a" * 40, "b" * 40, "c" * 40)
    fake.add_branch(REPO, "main", [a])
    fake.add_branch(REPO, "topic", [b, a])
    fake.add_branch(REPO, "other", [b, a])
    fake.add_pull(REPO, 7, head_ref="topic", head_sha=b)
    fake.add_pull(REPO, 8, head_ref="other", head_sha=b)
    gh = fake.client()

    fake.add_commit(REPO, c, branch="topic")
    run(gh.delete(f"/repos/{REPO}/git/refs/heads/topic"))
    run(gh.patch(f"/repos/{REPO}/pulls/8", json={"state": "closed"}))
    fake.add_commit(REPO, "d" * 40, branch="other")

    deleted = run(gh.get(f"/repos/{REPO}/pulls/7"))
    assert (deleted["state"], deleted["head"]["sha"]) == ("open", c)
    assert run(gh.get(f"/repos/{REPO}/pulls/8"))["head"]["sha"] == b
    assert run(gh.put(f"/repos/{REPO}/pulls/7/merge", json={"sha": c}))["merged"]


def test_a_criss_cross_merge_picks_the_newest_best_common_ancestor_either_way() -> None:
    fake = _fake()
    start = datetime(2026, 12, 1, tzinfo=UTC)
    root = fake.add_commit(REPO, "a" * 40, branch="x", committed_at=start).sha
    older = fake.add_commit(REPO, "b" * 40, branch="x", committed_at=start + timedelta(1)).sha
    newer = fake.add_commit(
        REPO, "c" * 40, branch="y", parents=[root], committed_at=start + timedelta(2)
    ).sha
    fake.add_commit(
        REPO, "d" * 40, branch="x", parents=[older, newer], committed_at=start + timedelta(3)
    )
    fake.add_commit(
        REPO, "e" * 40, branch="y", parents=[newer, older], committed_at=start + timedelta(4)
    )
    gh = fake.client()

    assert _compared(gh, "x", "y") == ("diverged", 1, 1, newer)
    assert _compared(gh, "y", "x") == ("diverged", 1, 1, newer)


def test_squash_rebase_and_merge_each_land_on_the_bases_old_head() -> None:
    fake = _fake()
    root = "a" * 40
    fake.add_branch(REPO, "main", [root])
    # Each pull's compare after its merge: a squash or rebase leaves the head's own commit off
    # the base, so the head stays ahead; a merge commit brings it in.
    expected = {
        "squash": ("diverged", 1, 1),
        "rebase": ("diverged", 1, 2),
        "merge": ("behind", 0, 3),
    }
    for number, method in enumerate(expected, start=1):
        fake.add_branch(REPO, method, [str(number) * 40, root])
        fake.add_pull(REPO, number, head_ref=method, head_sha=str(number) * 40)
    gh = fake.client()

    for number, (method, (status, ahead, behind)) in enumerate(expected.items(), start=1):
        old_head = run(gh.get(f"/repos/{REPO}/branches/main"))["commit"]["sha"]
        body = {"merge_method": method}
        merged = run(gh.put(f"/repos/{REPO}/pulls/{number}/merge", json=body))["sha"]

        parents = [old_head, str(number) * 40] if method == "merge" else [old_head]
        assert fake.repository(REPO).commits[merged].parents == parents
        assert run(gh.get(f"/repos/{REPO}/branches/main"))["commit"]["sha"] == merged
        merge_base = str(number) * 40 if method == "merge" else root
        assert _compared(gh, "main", method) == (status, ahead, behind, merge_base)
    assert _compared(gh, root, "main")[:3] == ("ahead", 4, 0)


def test_a_branch_list_gives_the_parent_a_commit_names_no_placed_one_for() -> None:
    fake = _fake()
    repository = fake.repository(REPO)
    old, new = "a" * 40, "b" * 40
    for sha in (old, new):
        repository.commits[sha] = testing.Commit(sha, parents=["0" * 40])
    fake.add_branch(REPO, "main", [new, old])
    gh = fake.client()

    assert run(gh.get(f"/repos/{REPO}/commits/{new}"))["parents"] == [{"sha": old}]
    assert _compared(gh, old, "main") == ("ahead", 1, 0, old)


def test_unrelated_histories_have_no_compare() -> None:
    fake = _fake()
    fake.add_branch(REPO, "main", ["a" * 40])
    fake.add_branch(REPO, "orphan", ["b" * 40])

    with pytest.raises(github.GitHubNotFound, match="No common ancestor"):
        run(fake.client().get(f"/repos/{REPO}/compare/main...orphan"))


def test_a_bare_pulls_made_up_commits_read_as_commits() -> None:
    fake = _fake()
    pull = fake.add_pull(REPO, 7)
    gh = fake.client()

    base = run(gh.get(f"/repos/{REPO}/pulls/7"))["base"]["sha"]
    branch = run(gh.get(f"/repos/{REPO}/branches/main"))["commit"]["sha"]

    assert base == branch
    for ref, sha in ((base, base), ("main", base), (pull.head_sha, pull.head_sha)):
        assert run(gh.get(f"/repos/{REPO}/commits/{ref}"))["sha"] == sha
        assert run(gh.get(f"/repos/{REPO}/git/commits/{sha}"))["sha"] == sha
    listed = run(gh.list(f"/repos/{REPO}/commits", query={"sha": "main"}))
    assert [item["sha"] for item in listed.items] == [base]
    run(gh.put(f"/repos/{REPO}/pulls/7/merge", json={"merge_method": "squash"}))
    landed = fake.repository(REPO).commits[pull.merge_commit_sha or ""]
    assert landed.parents == [base]
    assert run(gh.get(f"/repos/{REPO}/commits/{base}"))["sha"] == base
    assert not fake.unanswered


def test_an_issue_is_filed_assigned_and_its_label_changes_are_events() -> None:
    fake = _fake()
    fake.repository(REPO).permissions["ana"] = "write"
    gh = fake.client()

    with pytest.raises(github.GitHubConflict, match="assignees"):
        run(gh.post(f"/repos/{REPO}/issues", json={"title": "x", "assignees": ["ana", "mallory"]}))
    issue = run(
        gh.post(
            f"/repos/{REPO}/issues",
            json={"title": "x", "labels": ["bug"], "assignees": ["ANA"]},
        )
    )
    number = issue["number"]
    run(gh.post(f"/repos/{REPO}/issues/{number}/labels", json={"labels": ["P1"]}))
    run(gh.delete(f"/repos/{REPO}/issues/{number}/labels/bug"))
    fake.add_event(REPO, number, "labeled", "ben", label="later")
    events = run(gh.get(f"/repos/{REPO}/issues/{number}/events"))

    assert [user["login"] for user in issue["assignees"]] == ["ana"]
    assert [
        (event["event"], event["actor"]["login"], event["label"]["name"]) for event in events
    ] == [
        ("labeled", BOT, "bug"),
        ("labeled", BOT, "P1"),
        ("unlabeled", BOT, "bug"),
        ("labeled", "ben", "later"),
    ]


def test_people_are_assigned_and_unassigned() -> None:
    fake = _fake()
    fake.repository(REPO).permissions.update(ana="write", ben="admin")
    issue = fake.add_issue(REPO, 3)
    gh = fake.client()

    run(gh.post(f"/repos/{REPO}/issues/3/assignees", json={"assignees": ["Ana", "mallory"]}))
    run(gh.post(f"/repos/{REPO}/issues/3/assignees", json={"assignees": ["BEN", "ana"]}))
    assert issue.assignees == ["ana", "ben"]
    answered = run(gh.delete(f"/repos/{REPO}/issues/3/assignees", json={"assignees": ["ANA"]}))
    assert issue.assignees == ["ben"] and answered["assignee"]["login"] == "ben"
    permission = run(gh.get(f"/repos/{REPO}/collaborators/Ben/permission"))
    assert (permission["permission"], permission["user"]["login"]) == ("admin", "ben")


def test_a_call_names_the_permissions_it_was_narrowed_to() -> None:
    fake = _fake()
    fake.add_pull(REPO, 7)
    gh = fake.client()

    run(gh.with_permissions({"checks": "write"}).get(f"/repos/{REPO}/pulls/7"))
    run(gh.get(f"/repos/{REPO}/pulls/7"))

    assert [call.permissions for call in fake.requests] == [{"checks": "write"}, None]


def _file(path: str, content: str, mode: str = "100644") -> dict[str, Any]:
    return {"path": path, "mode": mode, "content": content}


def _post_tree(fake: FakeGitHub, entries: list[dict[str, Any]], base: str | None = None) -> Any:
    body: dict[str, Any] = {"tree": entries}
    if base is not None:
        body["base_tree"] = base
    return fake.client().post(f"/repos/{REPO}/git/trees", json=body)


def _tree(fake: FakeGitHub, entries: list[dict[str, Any]], base: str | None = None) -> Any:
    return run(_post_tree(fake, entries, base))


def _refused(call: Any) -> github.GitHubError:
    with pytest.raises(github.GitHubError) as refused:
        run(call)
    return refused.value


def _read(gh: github.GitHubClient, path: str, ref: str | None = None) -> bytes:
    query = {"ref": ref} if ref is not None else None
    found = run(gh.get(f"/repos/{REPO}/contents/{path}", query=query))
    return base64.b64decode(found["content"])


def test_a_tree_overlays_its_base_and_a_null_sha_deletes_a_directory() -> None:
    fake = _fake()
    base = _tree(
        fake, [_file("README.md", "hi"), _file("src/app.py", "app"), _file("src/lib/u.py", "u")]
    )["sha"]
    run_sh = fake.add_blob(REPO, b"#!/bin/sh")
    overlaid = _tree(
        fake,
        [
            {"path": "src", "mode": "100644", "type": "blob", "sha": None},
            {"path": "run.sh", "mode": "100755", "type": "blob", "sha": run_sh},
        ],
        base,
    )

    assert [(item["path"], item["mode"]) for item in overlaid["tree"]] == [
        ("README.md", "100644"),
        ("run.sh", "100755"),
    ]
    assert _tree(fake, [_file("README.md", "hi")], base)["sha"] == base
    both = {"path": "x", "mode": "100644", "sha": run_sh, "content": "x"}
    absent = {"path": "src/absent.py", "mode": "100644", "sha": None}
    for entries, on in (
        ([both], base),
        ([absent], base),
        ([_file("README.md/x", "x")], base),
        ([], base),
        ([_file("x", "x")], "f" * 40),
    ):
        assert _refused(_post_tree(fake, entries, on)).status == 422
    as_object = {"tree": [_file("x", "x")], "base_tree": {"sha": base}}
    assert _refused(fake.client().post(f"/repos/{REPO}/git/trees", json=as_object)).status == 422
    assert not fake.unanswered


def test_a_tree_lists_its_top_level_or_everything_in_gits_order() -> None:
    fake = _fake()
    tree = _tree(
        fake, [_file("a.txt", "1"), _file("a/b.txt", "22"), _file("link", "a.txt", "120000")]
    )
    gh = fake.client()

    top = run(gh.get(f"/repos/{REPO}/git/trees/{tree['sha']}"))
    every = run(gh.get(f"/repos/{REPO}/git/trees/{tree['sha']}", query={"recursive": "0"}))
    directory = every["tree"][1]

    assert [(item["path"], item["type"]) for item in top["tree"]] == [
        ("a.txt", "blob"),
        ("a", "tree"),
        ("link", "blob"),
    ]
    assert [(item["path"], item["mode"], item.get("size")) for item in every["tree"]] == [
        ("a.txt", "100644", 1),
        ("a", "040000", None),
        ("a/b.txt", "100644", 2),
        ("link", "120000", 5),
    ]
    assert [
        item["path"] for item in run(gh.get(f"/repos/{REPO}/git/trees/{directory['sha']}"))["tree"]
    ] == ["b.txt"]
    with pytest.raises(github.GitHubNotFound):
        run(gh.get(f"/repos/{REPO}/git/trees/{'0' * 40}"))


def test_a_commit_needs_a_tree_and_parents_the_fake_has() -> None:
    fake = _fake()
    tree = _tree(fake, [_file("a", "a")])["sha"]
    gh = fake.client()

    def commit(**body: Any) -> Any:
        return gh.post(f"/repos/{REPO}/git/commits", json={"message": "m", **body})

    assert _refused(commit(tree="0" * 40)).status == 422
    assert _refused(commit(tree=tree, parents=["0" * 40])).status == 422
    assert _refused(commit(tree=tree, parents=[tree])).status == 422
    with pytest.raises(NotImplementedError, match="signature"):
        run(commit(tree=tree, signature="-----BEGIN PGP SIGNATURE-----"))
    made = run(commit(tree=tree, author={"name": "Ana", "email": "ana@example.com"}))
    read = run(gh.get(f"/repos/{REPO}/git/commits/{made['sha']}"))

    assert (read["tree"]["sha"], read["parents"]) == (tree, [])
    assert (read["author"]["name"], read["committer"]["name"]) == ("Ana", "Ana")
    assert len(fake.unanswered) == 1


def test_a_ref_is_created_once_and_moves_only_by_fast_forward_unless_forced() -> None:
    fake = _fake()
    fake.add_branch(REPO, "main", ["c2", "c1"])
    fake.add_commit(REPO, "c3", parents=["c1"])
    gh = fake.client()

    def create(ref: str, sha: str) -> Any:
        return gh.post(f"/repos/{REPO}/git/refs", json={"ref": ref, "sha": sha})

    def move(branch: str, sha: str, **body: Any) -> Any:
        return gh.patch(f"/repos/{REPO}/git/refs/heads/{branch}", json={"sha": sha, **body})

    run(create("refs/heads/fix", "c1"))
    for refused in (("refs/heads/fix", "c1"), ("refs/heads/other", "0" * 40), ("heads/y", "c1")):
        assert _refused(create(*refused)).status == 422
    assert run(gh.get(f"/repos/{REPO}/git/ref/heads/fix"))["object"]["sha"] == "c1"
    run(move("fix", "c3"))
    assert fake.repository(REPO).branches["fix"].commits == ["c3", "c1"]
    assert _refused(move("fix", "c2")).status == 422
    assert _refused(move("absent", "c2")).status == 422
    run(move("fix", "c2", force=True))

    assert fake.repository(REPO).branches["fix"].commits == ["c2"]
    assert run(gh.get(f"/repos/{REPO}/compare/main...fix"))["status"] == "identical"


def test_a_pull_is_refused_when_one_exists_or_it_has_no_commits() -> None:
    fake = _fake()
    fake.add_branch(REPO, "main", ["c1"])
    fake.add_branch(REPO, "fix", ["c2", "c1"])
    fake.add_branch(REPO, "level", ["c1"])
    gh = fake.client()

    def open_pull(head: str, base: str = "main") -> Any:
        return gh.post(f"/repos/{REPO}/pulls", json={"title": "t", "head": head, "base": base})

    opened = run(open_pull("acme:fix"))
    duplicate = _refused(open_pull("fix"))
    empty = _refused(open_pull("level"))
    unknown = _refused(open_pull("absent"))

    assert (opened["head"]["ref"], opened["head"]["sha"], opened["user"]["login"]) == (
        "fix",
        "c2",
        BOT,
    )
    assert (duplicate.status, duplicate.codes) == (422, ("custom",))
    assert (empty.status, empty.codes) == (422, ("custom",))
    assert (unknown.status, unknown.codes) == (422, ("invalid",))
    with pytest.raises(NotImplementedError, match="fork"):
        run(open_pull("someone:fix"))
    fake.add_pull(REPO, 9, head_ref="pushed", head_sha="c3", base="other")
    fake.add_commit(REPO, "c3", parents=["c1"])
    assert run(open_pull("pushed"))["head"]["sha"] == "c3"


def test_a_label_is_read_created_once_and_matched_ignoring_case() -> None:
    fake = _fake()
    gh = fake.client()

    with pytest.raises(github.GitHubNotFound):
        run(gh.get(f"/repos/{REPO}/labels/bug"))
    created = run(gh.post(f"/repos/{REPO}/labels", json={"name": "bug", "color": "d73a4a"}))
    taken = _refused(gh.post(f"/repos/{REPO}/labels", json={"name": "BUG"}))
    fake.add_issue(REPO, 1, labels=["Bug", "triage"])

    assert run(gh.get(f"/repos/{REPO}/labels/BUG")) == created
    assert (taken.status, taken.codes) == (422, ("already_exists",))
    assert [label["name"] for label in run(gh.get(f"/repos/{REPO}/labels"))] == ["bug", "triage"]
    assert run(gh.get(f"/repos/{REPO}/issues/1"))["labels"][0] == created
    with pytest.raises(ValueError, match="already"):
        fake.add_label(REPO, "Triage")
    bad = _refused(gh.post(f"/repos/{REPO}/labels", json={"name": "x", "color": "#zz"}))
    assert (bad.status, bad.codes) == (422, ("invalid",))
    run(gh.delete(f"/repos/{REPO}/issues/1/labels/BUG"))
    assert fake.repository(REPO).issues[1].labels == ["triage"]
    filed = run(
        github.file_issue_once(gh, REPO, "t", "b", github.Marker("m"), login=BOT, labels=["BUG"])
    )
    assert filed.labelled
    listed = run(gh.list(f"/repos/{REPO}/issues", query={"labels": "BUG"})).items
    assert [issue["number"] for issue in listed] == [filed.number]


def _main_with_files() -> tuple[FakeGitHub, github.GitHubClient]:
    fake = _fake()
    fake.add_branch(REPO, "main", ["c1"])
    fake.add_commit(REPO, "c1", message="Initial")
    for path, content in (("README.md", b"hello"), ("old.txt", b"old"), ("keep.txt", b"keep")):
        fake.set_file(REPO, path, content, ref="main")
    return fake, fake.client()


def _change_pull(
    fake: FakeGitHub, gh: github.GitHubClient, entries: list[dict[str, Any]], base: str
) -> tuple[Any, Any]:
    """A commit on ``c1`` of ``entries`` put on ``base``, its branch ``change``, and its pull."""

    tree = _tree(fake, entries, base)["sha"]
    commit = run(
        gh.post(
            f"/repos/{REPO}/git/commits",
            json={"message": "Change", "tree": tree, "parents": ["c1"]},
        )
    )
    run(gh.post(f"/repos/{REPO}/git/refs", json={"ref": "refs/heads/change", "sha": commit["sha"]}))
    pull = run(
        gh.post(f"/repos/{REPO}/pulls", json={"title": "Change", "head": "change", "base": "main"})
    )
    return commit, pull


def test_a_change_set_becomes_a_pull_through_the_git_data_api() -> None:
    fake, gh = _main_with_files()

    base = run(gh.get(f"/repos/{REPO}/git/commits/c1"))["tree"]["sha"]
    encoded = base64.b64encode(b"\x00binary").decode()
    blob = run(gh.post(f"/repos/{REPO}/git/blobs", json={"content": encoded, "encoding": "base64"}))
    commit, pull = _change_pull(
        fake,
        gh,
        [
            _file("README.md", "hello, world"),
            {"path": "data.bin", "mode": "100644", "sha": blob["sha"]},
            {"path": "old.txt", "mode": "100644", "sha": None},
        ],
        base,
    )

    assert [_read(gh, path, "change") for path in ("README.md", "keep.txt", "data.bin")] == [
        b"hello, world",
        b"keep",
        b"\x00binary",
    ]
    with pytest.raises(github.GitHubNotFound):
        _read(gh, "old.txt", "change")
    compared = run(gh.get(f"/repos/{REPO}/compare/main...change"))
    assert (compared["ahead_by"], [c["sha"] for c in compared["commits"]]) == (1, [commit["sha"]])
    assert pull["head"]["sha"] == commit["sha"]
    assert _read(gh, "old.txt") == b"old"
    run(gh.patch(f"/repos/{REPO}/git/refs/heads/main", json={"sha": commit["sha"]}))
    assert run(gh.get(f"/repos/{REPO}/git/commits/c1"))["tree"]["sha"] == base
    assert not fake.unanswered


def test_a_merged_git_data_pull_lands_its_files_on_a_base_that_moved() -> None:
    fake, gh = _main_with_files()

    base = run(gh.get(f"/repos/{REPO}/commits/main"))["commit"]["tree"]["sha"]
    deleted = {"path": "old.txt", "mode": "100644", "sha": None}
    _, pull = _change_pull(fake, gh, [_file("README.md", "hello, world"), deleted], base)
    fake.add_commit(REPO, "c2", parents=["c1"], branch="main")
    fake.set_file(REPO, "new.txt", b"new", ref="main")
    run(gh.put(f"/repos/{REPO}/pulls/{pull['number']}/merge", json={}))

    listed = run(gh.get(f"/repos/{REPO}/git/trees/main"))
    assert [item["path"] for item in listed["tree"]] == ["README.md", "keep.txt", "new.txt"]
    assert _read(gh, "README.md") == b"hello, world"
    fake.add_commit(REPO, "c3", branch="main")
    fake.set_file(REPO, "later.txt", b"later", ref="main")
    listed = run(gh.get(f"/repos/{REPO}/git/trees/c3"))
    assert [item["path"] for item in listed["tree"]] == [
        "README.md",
        "keep.txt",
        "later.txt",
        "new.txt",
    ]
    for ref in ("c3", "main"):
        assert _read(gh, "README.md", ref) == b"hello, world"
    with pytest.raises(ValueError, match="no tree"):
        fake.add_commit(REPO, "c4", tree="0" * 40)
    assert not fake.unanswered


def _changed(gh: github.GitHubClient, path: str) -> list[tuple[str, str]]:
    found = run(gh.list(path, item_key="files" if "/commits/" in path else None)).items
    return [(item["filename"], item["status"]) for item in found]


def test_a_git_data_pull_lists_what_its_head_changes_after_a_push() -> None:
    fake, gh = _main_with_files()

    base = run(gh.get(f"/repos/{REPO}/git/commits/c1"))["tree"]["sha"]
    deleted = {"path": "old.txt", "mode": "100644", "sha": None}
    entries = [_file("README.md", "hello, world"), _file("new.txt", "new"), deleted]
    commit, pull = _change_pull(fake, gh, entries, base)
    made = [("README.md", "modified"), ("new.txt", "added"), ("old.txt", "removed")]
    assert _changed(gh, f"/repos/{REPO}/commits/{commit['sha']}") == made
    removed = run(gh.list(f"/repos/{REPO}/pulls/{pull['number']}/files")).items[2]
    assert removed["sha"] == fake.add_blob(REPO, b"old")

    fake.add_commit(REPO, "c2", branch="change")
    fake.set_file(REPO, "pushed.txt", b"pushed", ref="change")

    assert _changed(gh, f"/repos/{REPO}/commits/c2") == [("pushed.txt", "added")]
    assert _changed(gh, f"/repos/{REPO}/pulls/{pull['number']}/files") == sorted(
        [*made, ("pushed.txt", "added")]
    )
    run(gh.put(f"/repos/{REPO}/pulls/{pull['number']}/merge", json={}))
    assert [_read(gh, path) for path in ("README.md", "new.txt", "pushed.txt")] == [
        b"hello, world",
        b"new",
        b"pushed",
    ]
    with pytest.raises(github.GitHubNotFound):
        _read(gh, "old.txt")
    assert len(_changed(gh, f"/repos/{REPO}/pulls/{pull['number']}/files")) == 4
    assert not fake.unanswered


def test_a_branch_moved_between_seeded_commits_reads_its_new_commits_files() -> None:
    fake = _fake()
    fake.add_branch(REPO, "main", ["a" * 40])
    fake.add_commit(REPO, "a" * 40)
    fake.add_commit(REPO, "b" * 40, parents=["a" * 40])
    fake.set_file(REPO, "x.txt", b"old", ref="main")
    fake.set_file(REPO, "y.txt", b"kept", ref="main")
    fake.set_file(REPO, "x.txt", b"new", ref="b" * 40)
    gh = fake.client()

    run(gh.patch(f"/repos/{REPO}/git/refs/heads/main", json={"sha": "b" * 40}))

    assert [_read(gh, "x.txt", ref) for ref in ("main", "b" * 40, "a" * 40)] == [
        b"new",
        b"new",
        b"old",
    ]
    assert _read(gh, "y.txt") == b"kept"
    listed = run(gh.get(f"/repos/{REPO}/git/trees/{'a' * 40}"))["tree"]
    assert [(item["path"], item["sha"]) for item in listed] == [
        ("x.txt", fake.add_blob(REPO, b"old")),
        ("y.txt", fake.add_blob(REPO, b"kept")),
    ]
    run(gh.patch(f"/repos/{REPO}/git/refs/heads/main", json={"sha": "a" * 40, "force": True}))
    assert _read(gh, "x.txt") == b"old"


def test_set_file_needs_a_branch_tag_or_commit_that_exists() -> None:
    fake = _fake()
    for ref in ("feature", "v1", "c1" * 20):
        with pytest.raises(ValueError, match=f"no branch, tag or commit {ref} to set a.txt at"):
            fake.set_file(REPO, "a.txt", b"early", ref=ref)
    assert fake.repository(REPO).contents == {}


def test_files_given_at_a_branch_tag_or_commit_stay_with_that_commit() -> None:
    fake = _fake()
    gh = fake.client()
    fake.add_branch(REPO, "feature", ["c1"])
    fake.add_commit(REPO, "c1")
    fake.add_commit(REPO, "c2", parents=["c1"])
    fake.add_tag(REPO, "v1", "c2")
    fake.set_file(REPO, "a.txt", b"feature", ref="feature")
    fake.set_file(REPO, "b.txt", b"tagged", ref="v1")

    fake.add_commit(REPO, "c3", branch="feature")
    fake.add_branch(REPO, "feature", ["c2", "c1"])

    assert [_read(gh, "a.txt", ref) for ref in ("c1", "c3", "feature")] == [b"feature"] * 3
    assert _read(gh, "b.txt", "v1") == b"tagged"
    with pytest.raises(github.GitHubNotFound):
        _read(gh, "b.txt", "c3")


def test_an_updated_git_data_pull_holds_both_sides_and_merges_them() -> None:

    fake, gh = _main_with_files()

    base = run(gh.get(f"/repos/{REPO}/git/commits/c1"))["tree"]["sha"]
    entries = [_file("feature.txt", "feature"), _file("README.md", "head")]
    _, pull = _change_pull(fake, gh, entries, base)
    fake.add_commit(REPO, "c2", branch="main")
    fake.set_file(REPO, "base.txt", b"base", ref="main")
    fake.set_file(REPO, "README.md", b"base", ref="main")
    run(gh.put(f"/repos/{REPO}/pulls/{pull['number']}/update-branch", json={}))
    updated = fake.finish_update(REPO, pull["number"]).sha
    assert _read(gh, "README.md", updated) == b"head"

    listed = run(gh.get(f"/repos/{REPO}/git/trees/{updated}"))["tree"]
    assert {"base.txt", "feature.txt"} <= {item["path"] for item in listed}
    assert _changed(gh, f"/repos/{REPO}/commits/{updated}") == [("base.txt", "added")]
    run(gh.put(f"/repos/{REPO}/pulls/{pull['number']}/merge", json={}))
    assert [_read(gh, path) for path in ("base.txt", "feature.txt")] == [b"base", b"feature"]
    assert not fake.unanswered


def test_a_merge_commit_lists_only_what_it_changes_on_the_base() -> None:
    fake, gh = _main_with_files()

    base = run(gh.get(f"/repos/{REPO}/git/commits/c1"))["tree"]["sha"]
    entries = [_file("shared.txt", "same"), _file("feature.txt", "f"), _file("README.md", "head")]
    _, pull = _change_pull(fake, gh, entries, base)
    fake.add_commit(REPO, "c2", branch="main")
    fake.set_file(REPO, "shared.txt", b"same", ref="main")
    fake.set_file(REPO, "README.md", b"base", ref="main")
    pulled = f"/repos/{REPO}/pulls/{pull['number']}/files"
    listed = [("README.md", "modified"), ("feature.txt", "added"), ("shared.txt", "added")]
    assert _changed(gh, pulled) == listed

    merged = run(gh.put(f"/repos/{REPO}/pulls/{pull['number']}/merge", json={}))["sha"]

    landed = [("README.md", "modified"), ("feature.txt", "added")]
    assert _changed(gh, f"/repos/{REPO}/commits/{merged}") == landed
    assert [_read(gh, path) for path in ("README.md", "feature.txt", "shared.txt")] == [
        b"head",
        b"f",
        b"same",
    ]
    assert _changed(gh, pulled) == listed
    assert not fake.unanswered


def test_files_given_at_a_pulls_branches_before_they_have_commits_stay_readable() -> None:
    fake = _fake()
    fake.add_pull(REPO, 7, head_ref="feature", head_sha="c1", base="dev")
    fake.set_file(REPO, "x.txt", b"head", ref="feature")
    fake.set_file(REPO, "y.txt", b"base", ref="dev")
    gh = fake.client()

    assert [_read(gh, "x.txt", ref) for ref in ("feature", "c1")] == [b"head", b"head"]
    assert _read(gh, "y.txt", "dev") == b"base"
    listed = run(gh.get(f"/repos/{REPO}/git/trees/c1"))["tree"]
    assert [item["path"] for item in listed] == ["x.txt"]


def test_creating_a_ref_never_moves_files_given_elsewhere_onto_its_commit() -> None:
    fake, gh = _main_with_files()
    pull = fake.add_pull(REPO, 7, head_ref="topic")
    fake.set_file(REPO, "abandoned.txt", b"gone", ref=pull.head_sha)
    run(gh.patch(f"/repos/{REPO}/pulls/7", json={"state": "closed"}))
    run(gh.delete(f"/repos/{REPO}/git/refs/heads/topic"))

    run(gh.post(f"/repos/{REPO}/git/refs", json={"ref": "refs/heads/topic", "sha": "c1"}))
    fake.add_branch(REPO, "topic", ["c1"])

    listed = run(gh.get(f"/repos/{REPO}/git/trees/c1"))["tree"]
    assert [item["path"] for item in listed] == ["README.md", "keep.txt", "old.txt"]
    assert _read(gh, "abandoned.txt", pull.head_sha) == b"gone"


def test_files_given_at_an_open_pulls_branch_reach_the_commits_pushed_on_it() -> None:
    fake, gh = _main_with_files()
    fake.add_pull(REPO, 7, head_ref="topic", state="closed")
    fake.add_pull(REPO, 8, head_ref="topic")
    fake.add_tag(REPO, "topic", "c1")
    fake.set_file(REPO, "a.txt", b"topic", ref="topic")
    assert _read(gh, "a.txt", "topic") == b"topic"

    fake.add_commit(REPO, "t1", branch="topic")

    assert _read(gh, "a.txt", "t1") == b"topic"
    assert "a.txt" not in {
        item["path"] for item in run(gh.get(f"/repos/{REPO}/git/trees/c1"))["tree"]
    }


def test_reads_hash_no_file_given_by_set_file(monkeypatch: pytest.MonkeyPatch) -> None:
    fake, gh = _main_with_files()
    fake.add_commit(REPO, "c2", branch="main")
    hashed: list[bytes] = []
    blob_sha = testing._blob_sha
    monkeypatch.setattr(
        testing, "_blob_sha", lambda content: hashed.append(content) or blob_sha(content)
    )

    assert [_read(gh, "README.md", ref) for ref in ("c1", "c2")] == [b"hello", b"hello"]
    assert hashed == []


def test_a_pull_is_diffed_and_merged_against_its_base_branch_only() -> None:
    fake = _fake()
    fake.add_commit(REPO, "a" * 40)
    fake.add_commit(REPO, "b" * 40, parents=["a" * 40])
    fake.set_file(REPO, "new.txt", b"new", ref="b" * 40)
    fake.add_pull(REPO, 7, base_sha="a" * 40, head_sha="b" * 40)
    gh = fake.client()

    with pytest.raises(NotImplementedError, match="add_branch"):
        run(gh.list(f"/repos/{REPO}/pulls/7/files"))
    with pytest.raises(NotImplementedError, match="add_branch"):
        run(gh.put(f"/repos/{REPO}/pulls/7/merge", json={}))

    fake.add_pull(REPO, 8, head_repository="ana/widgets")
    with pytest.raises(NotImplementedError, match="fork"):
        run(gh.list(f"/repos/{REPO}/pulls/8/files"))

    fake.add_branch(REPO, "main", ["a" * 40])
    assert _changed(gh, f"/repos/{REPO}/pulls/7/files") == [("new.txt", "added")]
    merged = run(gh.put(f"/repos/{REPO}/pulls/7/merge", json={}))["sha"]
    assert _changed(gh, f"/repos/{REPO}/commits/{merged}") == [("new.txt", "added")]
    assert _read(gh, "new.txt") == b"new"


def test_an_issue_is_filed_and_linked_under_a_tracker_then_moved() -> None:

    fake = _fake()
    first, second = fake.add_issue(REPO, 1, title="A"), fake.add_issue(REPO, 2, title="B")
    gh = fake.client()

    written = run(
        github.file_issue_once(gh, REPO, "Child", "Found.", github.Marker("child"), login=BOT)
    )
    filed = run(gh.get(f"/repos/{REPO}/issues/{written.number}"))
    assert written.id == filed["id"]
    link = {"sub_issue_id": written.id}
    linked = run(gh.post(f"/repos/{REPO}/issues/1/sub_issues", json=link))
    parent = run(gh.get(f"/repos/{REPO}/issues/{filed['number']}/parent"))
    children = run(gh.get(f"/repos/{REPO}/issues/1/sub_issues"))
    refused = _refused(gh.post(f"/repos/{REPO}/issues/2/sub_issues", json=link))
    run(gh.post(f"/repos/{REPO}/issues/2/sub_issues", json={**link, "replace_parent": True}))

    assert (linked["number"], linked["sub_issues_summary"]["total"]) == (1, 1)
    assert parent["id"] == first.id
    assert [child["number"] for child in children] == [filed["number"]]
    assert refused.status == 422
    assert (first.sub_issues, second.sub_issues) == ([], [filed["id"]])
    assert run(gh.get(f"/repos/{REPO}/issues/1/sub_issues")) == []
    with pytest.raises(github.GitHubNotFound):
        run(gh.get(f"/repos/{REPO}/issues/1/parent"))
    assert not fake.unanswered


def test_an_issue_answers_its_ids_and_a_sub_issue_link_is_refused_as_github_refuses_it() -> None:
    fake = _fake()
    tracker, child = fake.add_issue(REPO, 1), fake.add_issue(REPO, 2)
    tracker.sub_issues.append(child.id)
    pull = fake.add_pull(REPO, 3)
    gh = fake.client()

    def link(parent: int, wanted: int) -> Any:
        return gh.post(f"/repos/{REPO}/issues/{parent}/sub_issues", json={"sub_issue_id": wanted})

    read, pulled = run(gh.get(f"/repos/{REPO}/issues/1")), run(gh.get(f"/repos/{REPO}/pulls/3"))
    assert (read["id"], read["sub_issues_summary"]["total"]) == (tracker.id, 1)
    assert pulled["id"] == pull.id != tracker.id
    assert read["node_id"].startswith("I_") and pulled["node_id"].startswith("PR_")
    with pytest.raises(ValueError, match="taken"):
        fake.add_issue(REPO, 4, id=tracker.id)
    for parent, wanted in ((1, tracker.id), (1, child.id), (2, tracker.id), (3, child.id)):
        refused = _refused(link(parent, wanted))
        assert (refused.status, refused.codes) == (422, ())
    for parent, wanted in ((1, pull.id), (1, 1)):
        with pytest.raises(github.GitHubNotFound):
            run(link(parent, wanted))
    with pytest.raises(github.GitHubNotFound, match="No parent issue found"):
        run(gh.get(f"/repos/{REPO}/issues/1/parent"))
    assert (tracker.sub_issues, child.sub_issues) == ([child.id], [])


def test_a_sub_issue_links_across_an_owners_repositories_not_across_owners() -> None:
    fake = _fake()
    tracker, other = fake.add_issue(REPO, 1), fake.add_issue(REPO, 2)
    child = fake.add_issue("acme/other", 5, title="Elsewhere")
    stranger = fake.add_issue("mallory/widgets", 6)
    gh = fake.client()

    linked = run(github.link_sub_issue(gh, REPO, 1, child_id=child.id))
    again = run(github.link_sub_issue(gh, REPO, 1, child_id=child.id))
    [listed] = run(gh.get(f"/repos/{REPO}/issues/1/sub_issues"))
    parent = run(gh.get("/repos/acme/other/issues/5/parent"))
    read = run(gh.get(f"/repos/{REPO}/issues/1"))
    assert (linked, again) == (github.WriteOutcome.CREATED, github.WriteOutcome.FOUND)
    assert (listed["id"], listed["html_url"]) == (
        child.id,
        "https://github.com/acme/other/issues/5",
    )
    assert (parent["id"], parent["html_url"]) == (tracker.id, f"https://github.com/{REPO}/issues/1")
    assert read["sub_issues_summary"]["total"] == 1

    # One parent across repositories: a second is refused unless it replaces the first.
    with pytest.raises(github.GitHubConflict):
        run(github.link_sub_issue(gh, REPO, 2, child_id=child.id))
    moved = run(github.link_sub_issue(gh, REPO, 2, child_id=child.id, replace_parent=True))
    assert moved is github.WriteOutcome.CREATED
    assert (tracker.sub_issues, other.sub_issues) == ([], [child.id])

    # A circle through another repository is refused.
    circle = _refused(
        gh.post("/repos/acme/other/issues/5/sub_issues", json={"sub_issue_id": other.id})
    )
    assert circle.status == 422

    # Another owner's issue is refused, and links nothing.
    refused = _refused(
        gh.post(f"/repos/{REPO}/issues/1/sub_issues", json={"sub_issue_id": stranger.id})
    )
    assert (refused.status, "same repository owner" in str(refused)) == (422, True)
    assert tracker.sub_issues == []
    with pytest.raises(github.GitHubNotFound):
        run(gh.get("/repos/mallory/widgets/issues/6/parent"))
    assert not fake.unanswered


def test_git_data_writes_the_fake_doesnt_model_are_unanswered() -> None:
    fake = _fake()
    fake.add_branch(REPO, "main", ["c1"], protected=True)
    tree = _tree(fake, [_file("src/a.py", "a")])["sha"]
    gh = fake.client()
    commit = run(
        gh.post(f"/repos/{REPO}/git/commits", json={"message": "m", "tree": tree, "parents": []})
    )
    run(gh.post(f"/repos/{REPO}/git/refs", json={"ref": "refs/heads/x", "sha": commit["sha"]}))
    late = {"name": "a", "email": "a@x", "date": "2026-01-01T00:00:00Z"}
    calls = [
        gh.patch(f"/repos/{REPO}/git/refs/heads/main", json={"sha": "c1"}),
        gh.post(f"/repos/{REPO}/git/refs", json={"ref": "refs/notes/x", "sha": "c1"}),
        gh.post(
            f"/repos/{REPO}/git/commits",
            json={
                "message": "m",
                "tree": tree,
                "author": late,
                "committer": {**late, "date": "2026-02-01T00:00:00Z"},
            },
        ),
        gh.get(f"/repos/{REPO}/contents/src", query={"ref": "x"}),
        gh.post(f"/repos/{REPO}/git/blobs", json={"content": "x", "encoding": "latin-1"}),
    ]

    for call in calls:
        with pytest.raises(NotImplementedError):
            run(call)

    assert len(fake.unanswered) == len(calls)


def test_the_authors_of_review_thread_comments_are_users() -> None:
    fake = FakeGitHub(login=BOT)
    fake.add_repository(REPO, private=False)
    fake.add_pull(REPO, 1)
    thread = fake.add_review_thread(REPO, 1, "src/a.py", "Leaks.", author="ana")
    fake.add_thread_comment(REPO, 1, thread, "Fixed.", author="ben")

    for login in ("ana", "ben"):
        read = run(fake.client().get(f"/repos/{REPO}/collaborators/{login}/permission"))
        assert read["permission"] == "read"
    with pytest.raises(github.GitHubNotFound):
        run(fake.client().get(f"/repos/{REPO}/collaborators/nobody/permission"))


# Reviews and replies in review threads.

#: Two hunks: the new file's lines 1-4 and 21-23, the old file's 1-3 and 20-21.
PATCH = "@@ -1,3 +1,4 @@\n a\n+b\n c\n d\n@@ -20,2 +21,3 @@\n x\n+y\n z\n"
REVIEWS = f"/repos/{REPO}/pulls/7/reviews"


def _reviewed(**settings: Any) -> FakeGitHub:
    fake = _fake(**settings)
    fake.add_pull(REPO, 7, files=[testing.ChangedFile("app.py", patch=PATCH)])
    return fake


def _review(fake: FakeGitHub, **asked: Any) -> Any:
    asked.setdefault("event", "COMMENT")
    asked.setdefault("body", "Two notes.")
    return run(fake.client().post(REVIEWS, json=asked))


def test_a_review_is_submitted_with_a_thread_for_each_comment_and_read_back() -> None:
    fake = _reviewed()
    pull = fake.repository(REPO).issues[7]
    comments = [
        {"path": "app.py", "line": 2, "body": "Why b?"},
        {"path": "app.py", "line": 23, "start_line": 21, "body": "This block.", "side": "RIGHT"},
        {"path": "app.py", "line": 20, "side": "LEFT", "body": "Kept x?"},
    ]
    review = _review(fake, comments=comments)
    gh = fake.client()

    assert (review["state"], review["user"]["login"], review["commit_id"]) == (
        "COMMENTED",
        BOT,
        pull.head_sha,
    )
    assert review["html_url"].endswith(f"/{REPO}/pull/7#pullrequestreview-{review['id']}")
    assert review["pull_request_url"].endswith(f"/repos/{REPO}/pulls/7")
    assert run(gh.get(REVIEWS)) == [review]
    assert run(gh.get(f"{REVIEWS}/{review['id']}")) == review
    listed = run(gh.get(f"/repos/{REPO}/pulls/7/comments"))
    assert [
        (c["line"], c["start_line"], c["side"], c["start_side"], c["body"]) for c in listed
    ] == [
        (2, None, "RIGHT", None, "Why b?"),
        (23, 21, "RIGHT", "RIGHT", "This block."),
        (20, None, "LEFT", None, "Kept x?"),
    ]
    assert {c["pull_request_review_id"] for c in listed} == {review["id"]}
    assert listed[0]["html_url"].endswith(f"/pull/7#discussion_r{listed[0]['id']}")
    assert run(gh.get(f"{REVIEWS}/{review['id']}/comments")) == listed
    assert run(gh.get(f"/repos/{REPO}/pulls/comments/{listed[1]['id']}")) == listed[1]
    assert run(gh.get(f"/repos/{REPO}/pulls/7"))["review_comments"] == 3


def test_an_approval_needs_no_body_and_an_older_commit_takes_a_review_without_comments() -> None:
    fake = _reviewed()
    fake.add_commit(REPO, "c" * 40)
    approved = _review(fake, event="APPROVE", body="", commit_id="c" * 40)

    assert (approved["state"], approved["commit_id"], approved["body"]) == (
        "APPROVED",
        "c" * 40,
        "",
    )


@pytest.mark.parametrize(
    ("asked", "own"),
    [
        ({"comments": [{"path": "app.py", "line": 10, "body": "Outside."}]}, False),
        ({"comments": [{"path": "app.py", "line": 4, "side": "LEFT", "body": "Old 4."}]}, False),
        (
            {"comments": [{"path": "app.py", "line": 22, "start_line": 3, "body": "Across."}]},
            False,
        ),
        ({"comments": [{"path": "app.py", "line": 2, "start_line": 3, "body": "Back."}]}, False),
        ({"comments": [{"path": "other.py", "line": 2, "body": "Unknown."}]}, False),
        ({"comments": [{"path": "app.py", "line": 2, "body": "Fine."}], "event": "X"}, False),
        ({"event": "APPROVE"}, True),
        ({"event": "REQUEST_CHANGES"}, True),
        ({"body": "  "}, False),
        ({"event": "REQUEST_CHANGES", "body": ""}, False),
        ({"commit_id": "d" * 40}, False),
    ],
)
def test_what_github_refuses_in_a_review_is_refused_and_changes_nothing(
    asked: dict[str, Any], own: bool
) -> None:
    fake = _fake()
    fake.add_pull(
        REPO,
        7,
        author=BOT if own else "octocat",
        files=[testing.ChangedFile("app.py", patch=PATCH)],
    )
    with pytest.raises(github.GitHubConflict) as raised:
        _review(fake, **asked)

    pull = fake.repository(REPO).issues[7]
    assert raised.value.status == 422
    assert (pull.reviews, pull.review_threads) == ([], [])


def test_a_review_while_the_login_has_one_pending_is_refused() -> None:
    fake = _reviewed()
    fake.add_review(REPO, 7, BOT, state="PENDING", body="Draft.")
    with pytest.raises(github.GitHubConflict):
        _review(fake)
    assert len(fake.repository(REPO).issues[7].reviews) == 1


@pytest.mark.parametrize(
    "asked",
    [
        {"event": None},
        {"comments": [{"path": "app.py", "position": 2, "body": "Old way."}]},
        {"comments": [{"path": "app.py", "line": 2, "body": "x", "subject_type": "file"}]},
        {"comments": [{"path": "logo.png", "line": 1, "body": "Binary."}]},
        {"commit_id": "c" * 40, "comments": [{"path": "app.py", "line": 2, "body": "Old."}]},
    ],
)
def test_what_the_fake_doesnt_model_in_a_review_is_unanswered(asked: dict[str, Any]) -> None:
    fake = _fake()
    fake.add_commit(REPO, "c" * 40)
    files = [testing.ChangedFile("app.py", patch=PATCH), testing.ChangedFile("logo.png")]
    fake.add_pull(REPO, 7, files=files)
    asked = {name: value for name, value in {"event": "COMMENT", **asked}.items() if value}
    with pytest.raises(NotImplementedError):
        run(fake.client().post(REVIEWS, json={"body": "Notes.", **asked}))

    assert [call.path for call in fake.unanswered] == [REVIEWS]
    assert fake.repository(REPO).issues[7].reviews == []


def test_a_reply_joins_its_thread_in_a_review_of_its_own() -> None:
    fake = _reviewed()
    root = fake.add_review_thread(REPO, 7, "app.py", "Why b?", line=2).comments[0]
    gh = fake.client()
    replies = f"/repos/{REPO}/pulls/7/comments/{root.id}/replies"
    answer = run(gh.post(replies, json={"body": "Because."}))

    pull = fake.repository(REPO).issues[7]
    assert (answer["in_reply_to_id"], answer["user"]["login"], answer["body"]) == (
        root.id,
        BOT,
        "Because.",
    )
    assert [(r.id, r.state, r.body) for r in pull.reviews] == [
        (answer["pull_request_review_id"], "COMMENTED", "")
    ]
    assert run(gh.get(f"/repos/{REPO}/pulls/7/comments"))[-1] == answer
    with pytest.raises(github.GitHubConflict):
        run(gh.post(replies, json={"body": ""}))
    with pytest.raises(github.GitHubNotFound):
        run(gh.post(f"/repos/{REPO}/pulls/7/comments/999999/replies", json={"body": "?"}))
    with pytest.raises(NotImplementedError):
        run(gh.post(f"/repos/{REPO}/pulls/7/comments/{answer['id']}/replies", json={"body": "!"}))
    fake.unanswered.clear()


def test_a_reply_while_the_login_has_a_review_pending_is_refused() -> None:
    fake = _reviewed()
    root = fake.add_review_thread(REPO, 7, "app.py", "Why b?", line=2).comments[0]
    fake.add_review(REPO, 7, BOT, state="PENDING", body="Draft.")
    with pytest.raises(github.GitHubConflict):
        run(
            fake.client().post(
                f"/repos/{REPO}/pulls/7/comments/{root.id}/replies", json={"body": "Because."}
            )
        )
    assert len(fake.repository(REPO).issues[7].review_threads[0].comments) == 1


def test_the_listing_lag_holds_back_new_reviews_and_review_comments() -> None:
    now = [datetime(2026, 12, 29, 9, tzinfo=UTC)]
    fake = _reviewed(clock=lambda: now[0], listing_lag=timedelta(seconds=5))
    review = _review(fake, comments=[{"path": "app.py", "line": 2, "body": "Why b?"}])
    gh = fake.client()

    assert run(gh.get(REVIEWS)) == []
    assert run(gh.get(f"/repos/{REPO}/pulls/7/comments")) == []
    assert run(gh.get(f"{REVIEWS}/{review['id']}"))["id"] == review["id"]
    now[0] += timedelta(seconds=5)
    assert [item["id"] for item in run(gh.get(REVIEWS))] == [review["id"]]
    assert len(run(gh.get(f"/repos/{REPO}/pulls/7/comments"))) == 1


def test_a_range_across_the_two_sides_of_one_hunk_is_taken() -> None:
    fake = _reviewed()
    across = {"path": "app.py", "line": 2, "start_line": 3, "start_side": "LEFT", "body": "x"}
    review = _review(fake, comments=[across])
    [thread] = fake.repository(REPO).issues[7].review_threads
    assert (thread.start_line, thread.start_side, thread.line, thread.side) == (
        3,
        "LEFT",
        2,
        "RIGHT",
    )
    assert review["state"] == "COMMENTED"
    with pytest.raises(github.GitHubConflict):
        _review(fake, comments=[{"path": "app.py", "line": 2, "start_side": "LEFT", "body": "y"}])

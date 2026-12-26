"""One issue kept up to date: filed, edited only when its text differs, reopened or replaced as
the caller chose, with one comment an edit, through every lost answer, a stop after each write,
raced writers and stale listings, against the fake GitHub."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from cayu.connections import ConnectionResponse
from cayu.connectors import github
from cayu.connectors.github import WriteOutcome
from cayu.connectors.github import markers as markers_module
from cayu.connectors.github.testing import Call, FakeGitHub, Issue, reply

REPO = "acme/widgets"
BOT = "acme-agent[bot]"
SOMEONE = "mallory"
ISSUES = f"/repos/{REPO}/issues"
KEY = "bot/report/v1"
MARKER = github.Marker(KEY)
CLOSED = ("leave", "reopen", "new")
run = asyncio.run

Fakes = Callable[..., FakeGitHub]


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    waited: list[float] = []

    async def record(seconds: float) -> None:
        waited.append(seconds)

    monkeypatch.setattr(markers_module, "_sleep", record)
    return waited


@pytest.fixture
def fakes() -> Iterator[Fakes]:
    made: list[FakeGitHub] = []

    def make(**settings: Any) -> FakeGitHub:
        fake = FakeGitHub(login=BOT, **settings)
        fake.add_repository(REPO)
        made.append(fake)
        return fake

    yield make
    for fake in made:
        assert not fake.unanswered


def _keep(fake: FakeGitHub, body: str = "All green.", **kwargs: Any) -> github.WrittenOnce:
    """A call of a new process, unless ``gh`` is given."""

    gh = kwargs.pop("gh", None) or fake.client(read_retries=0)
    marker = kwargs.pop("marker", MARKER)
    kwargs.setdefault("closed", "leave")
    return run(github.keep_issue_current(gh, REPO, "Report", body, marker, login=BOT, **kwargs))


def _have(fake: FakeGitHub, text: str = "Old.", **settings: Any) -> Issue:
    """An issue there already, by the trusted login and marked unless ``settings`` say."""

    settings.setdefault("body", github.with_marker(text, MARKER))
    settings.setdefault("author", BOT)
    return fake.add_issue(REPO, title="Report", **settings)


def _writes(fake: FakeGitHub) -> list[tuple[str, str]]:
    return [(call.method, call.path.removeprefix(ISSUES)) for call in fake.writes()]


def _said(issue: Issue) -> list[str]:
    """The issue's comments, without their markers."""

    return [comment.body.partition("\n\n<!--")[0] for comment in issue.comments]


def _edited(text: str, times: int = 1) -> str:
    """The body once it was edited to ``text``: its marker counts the edits."""

    return github.with_marker(text, github.Marker(KEY, {"cayu.update": times}))


def _text(issue: Issue) -> str:
    return issue.body.partition("\n\n<!--")[0]


# Created, updated, unchanged.


def test_an_issue_is_filed_then_left_then_edited(fakes: Fakes) -> None:
    fake = fakes()
    filed = _keep(fake)
    assert (filed.outcome, filed.state) == (WriteOutcome.CREATED, github.PullState.OPEN)
    assert filed.number is not None
    issue = fake.repository(REPO).issues[filed.number]
    assert issue.body == github.with_marker("All green.", MARKER)

    same = _keep(fake)
    assert (same.outcome, same.number, same.url) == (
        WriteOutcome.UNCHANGED,
        filed.number,
        filed.url,
    )
    assert _writes(fake) == [("POST", "")]
    # What an unchanged pass costs: the listing, and the issue's own read.
    unchanged = [ISSUES, f"{ISSUES}/{filed.number}"]
    assert [call.path for call in fake.requests[2:]] == unchanged
    assert _keep(fake, known=filed.number).outcome is WriteOutcome.UNCHANGED
    assert [call.path for call in fake.requests[4:]] == unchanged

    edited = _keep(fake, "One red.")
    assert (edited.outcome, edited.id, edited.comment_id) == (WriteOutcome.UPDATED, filed.id, None)
    assert issue.body == _edited("One red.")
    assert _writes(fake)[1:] == [("PATCH", f"/{filed.number}")]
    assert issue.comments == []


@pytest.mark.parametrize(
    "stored",
    [
        github.with_marker("One\n\ntwo", MARKER).replace("\n", "\r\n") + "\r\n",
        github.with_marker("One\n\ntwo", MARKER) + "\n \n",
    ],
    ids=["crlf", "trailing whitespace"],
)
def test_a_body_github_returns_with_other_line_ends_isnt_edited(fakes: Fakes, stored: str) -> None:
    fake = fakes()
    _have(fake, body=stored)
    assert _keep(fake, "One\n\ntwo\n").outcome is WriteOutcome.UNCHANGED
    assert _keep(fake, "One\r\n\r\ntwo").outcome is WriteOutcome.UNCHANGED
    assert fake.writes() == []


def test_a_body_over_githubs_limit_is_cut_once_not_edited_on_every_call(fakes: Fakes) -> None:
    fake = fakes()
    issue = _have(fake)
    long = "é" * github.MAX_BODY_BYTES
    for number in range(12):  # past where the count of edits grows a digit
        _keep(fake, f"{number}{long}", comment="Changed.")
    writes = len(fake.writes())
    assert len(issue.body.encode()) <= github.MAX_BODY_BYTES
    assert _keep(fake, f"11{long}", comment="Changed.").outcome is WriteOutcome.UNCHANGED
    assert len(fake.writes()) == writes


def test_labels_and_title_only_go_on_a_new_issue(fakes: Fakes) -> None:
    fake = fakes()
    fake.repository(REPO).permissions["octocat"] = "write"
    filed = _keep(fake, labels=("report",), assignees=("octocat",))
    assert (filed.labelled, filed.assigned) == (True, True)
    assert filed.number is not None
    issue = fake.repository(REPO).issues[filed.number]
    issue.title, issue.labels = "Renamed by a person", []

    edited = _keep(fake, "New.", labels=("report",), assignees=("octocat",))

    assert (edited.outcome, edited.labelled, edited.assigned) == (WriteOutcome.UPDATED, False, True)
    assert (issue.title, issue.labels) == ("Renamed by a person", [])
    assert fake.writes()[-1].json() == {"body": _edited("New.")}


# Whose issue it is.


def test_another_authors_issue_with_the_marker_is_never_edited(fakes: Fakes) -> None:
    fake = fakes()
    theirs = _have(fake, author=SOMEONE)
    quoting = _have(fake, body=github.with_marker(f"See {MARKER.text}", github.Marker("other")))
    pull = fake.add_pull(REPO, body=theirs.body, author=BOT)
    before = theirs.body, quoting.body, pull.body

    filed = _keep(fake, known=theirs.number)

    assert filed.outcome is WriteOutcome.CREATED
    assert (theirs.body, quoting.body, pull.body) == before
    assert _writes(fake) == [("POST", "")]


def test_text_a_person_added_is_replaced_above_the_marker_and_hides_it_below(fakes: Fakes) -> None:
    fake = fakes()
    issue = _have(fake)
    issue.body = github.with_marker("Old.\n\nA person's note.", MARKER)
    assert _keep(fake, "Old.").outcome is WriteOutcome.UPDATED
    assert _text(issue) == "Old."

    issue.body = noted = issue.body + "\n\nA person's note."
    filed = _keep(fake, "Old.")
    assert (filed.outcome, issue.body) == (WriteOutcome.CREATED, noted)


def test_a_legacy_marker_is_read_and_replaced(fakes: Fakes) -> None:
    fake = fakes()
    issue = _have(fake, body="Old.\n<!-- bot report v1 -->")

    def legacy(body: str) -> github.Marker | None:
        return MARKER if "<!-- bot report v1 -->" in body else None

    assert _keep(fake, "Old.", legacy=legacy).number == issue.number
    assert issue.body == _edited("Old.")


# Closed, and several.


@pytest.mark.parametrize("body", ["Old.", "New."])
@pytest.mark.parametrize("closed", CLOSED)
def test_the_caller_says_what_a_closed_issue_means(fakes: Fakes, closed: str, body: str) -> None:
    fake = fakes()
    issue = _have(fake, state="closed")

    kept = _keep(fake, body, closed=closed)

    if closed == "leave":
        assert (kept.outcome, kept.number) == (WriteOutcome.UNCHANGED, issue.number)
        assert (kept.state, _text(issue)) == (github.PullState.CLOSED, "Old.")
        assert fake.writes() == []
    elif closed == "reopen":
        assert (kept.outcome, kept.number) == (WriteOutcome.REOPENED, issue.number)
        assert (kept.state, issue.state, _text(issue)) == (github.PullState.OPEN, "open", body)
        assert fake.writes()[0].json().keys() == {"state"} | ({"body"} if body == "New." else set())
    else:
        assert (kept.outcome, kept.duplicates) == (WriteOutcome.CREATED, ())
        assert kept.number != issue.number
        assert (issue.state, _text(issue)) == ("closed", "Old.")
        # The new one is then the one kept.
        assert _keep(fake, "Newer.", closed=closed).number == kept.number


@pytest.mark.parametrize("closed", CLOSED)
def test_of_several_the_earliest_open_one_is_kept(fakes: Fakes, closed: str) -> None:
    fake = fakes()
    settled = _have(fake, state="closed")
    kept, raced = _have(fake), _have(fake)

    edited = _keep(fake, "New.", closed=closed)

    assert (edited.outcome, edited.number) == (WriteOutcome.UPDATED, kept.number)
    # A person closes a duplicate to settle it.
    assert edited.duplicates == (raced.number,)
    assert (_text(settled), _text(raced)) == ("Old.", "Old.")


def test_a_closed_choice_is_required_and_checked_before_any_call(fakes: Fakes) -> None:
    fake = fakes()
    with pytest.raises(TypeError, match="closed"):
        github.keep_issue_current(fake.client(), REPO, "Report", "x", MARKER, login=BOT)
    with pytest.raises(ValueError, match="closed is one of"):
        _keep(fake, closed="ignore")
    with pytest.raises(ValueError, match="comment"):
        _keep(fake, comment=" ")
    with pytest.raises(ValueError, match="4,000"):
        _keep(fake, marker=github.Marker(KEY, {"a": "x" * 3_990}))
    assert fake.requests == []


@pytest.mark.parametrize("closed", CLOSED)
def test_a_listing_cut_short_before_an_open_issue_writes_nothing(fakes: Fakes, closed: str) -> None:
    fake = fakes(page_size=1)
    _have(fake, state="closed", created_at=fake.clock() - timedelta(minutes=1))
    _have(fake)
    with pytest.raises(github.GitHubLookupIncomplete, match="an open issue"):
        _keep(fake, "New.", closed=closed, max_pages=1)
    assert fake.writes() == []


# Only what the issue's own read shows is acted on.


def _stale(fake: FakeGitHub, *shown: dict[str, Any]) -> None:
    """Make the listing show ``shown`` on the issues' own fields."""

    listed = [
        {
            **run(fake.client().get(f"{ISSUES}/{change['number']}")),
            **change,
        }
        for change in shown
    ]
    fake.requests.clear()
    fake.route("GET", r"issues", lambda call, groups: reply(200, listed))


def test_a_stale_listing_edits_nothing_that_is_current(fakes: Fakes) -> None:
    fake = fakes()
    issue = _have(fake, "New.")
    _stale(fake, {"number": issue.number, "body": github.with_marker("Old.", MARKER)})
    assert _keep(fake, "New.").outcome is WriteOutcome.UNCHANGED
    assert fake.writes() == []


@pytest.mark.parametrize("closed", CLOSED)
def test_an_issue_open_after_all_isnt_reopened_or_replaced(fakes: Fakes, closed: str) -> None:
    fake = fakes()
    issue = _have(fake)
    _stale(fake, {"number": issue.number, "state": "closed"})
    assert _keep(fake, "Old.", closed=closed).number == issue.number
    assert fake.writes() == []


def test_the_newest_closed_one_is_read_before_another_is_filed(fakes: Fakes) -> None:
    fake = fakes()
    settled, reopened = _have(fake, state="closed"), _have(fake)
    _stale(fake, *({"number": item.number, "state": "closed"} for item in (settled, reopened)))
    assert _keep(fake, "New.", closed="new").number == reopened.number
    assert _writes(fake) == [("PATCH", f"/{reopened.number}")]


def test_an_issue_closed_or_disowned_since_it_was_listed_isnt_edited(fakes: Fakes) -> None:
    fake = fakes()
    issue = _have(fake, state="closed")
    _stale(fake, {"number": issue.number, "state": "open"})
    assert _keep(fake, "New.").outcome is WriteOutcome.UNCHANGED
    assert _keep(fake, "New.", closed="new").outcome is WriteOutcome.CREATED

    gone = fakes()
    unmarked = _have(gone)
    _stale(gone, {"number": unmarked.number})
    unmarked.body = "A person's words."
    assert _keep(gone, "New.").outcome is WriteOutcome.CREATED
    assert unmarked.body == "A person's words."


@pytest.mark.parametrize("named", ["known", "memory", "neither"])
def test_a_report_restored_to_the_text_still_listed_is_written(fakes: Fakes, named: str) -> None:
    fake = fakes()
    issue = _have(fake, "Green.")
    listed = run(fake.client().get(f"{ISSUES}/{issue.number}"))
    gh = fake.client(read_retries=0)
    assert _keep(fake, "Red.", gh=gh).outcome is WriteOutcome.UPDATED
    # The listing is still from before that edit.
    fake.route("GET", r"issues", lambda call, groups: reply(200, [listed]))

    restored = _keep(
        fake,
        "Green.",
        gh=gh if named == "memory" else None,
        known=issue.number if named == "known" else None,
    )

    assert restored.outcome is WriteOutcome.UPDATED
    assert _text(issue) == "Green."


def test_an_unchanged_issue_closed_since_it_was_listed_is_reopened(fakes: Fakes) -> None:
    fake = fakes()
    issue = _have(fake, state="closed")
    _stale(fake, {"number": issue.number, "state": "open"})
    assert _keep(fake, "Old.").state is github.PullState.CLOSED
    assert _keep(fake, "Old.", closed="reopen").outcome is WriteOutcome.REOPENED


# An older report.


def _numbered(fake: FakeGitHub, number: int, **kwargs: Any) -> github.WrittenOnce:
    """A report of run ``number``, which replaces only an earlier run's."""

    return _keep(
        fake,
        f"Run {number}.",
        marker=github.Marker(KEY, {"run": number}),
        replaces=lambda there: there.data.get("run", 0) < number,
        **kwargs,
    )


def test_an_older_report_leaves_a_newer_one(fakes: Fakes) -> None:
    fake = fakes()
    assert _numbered(fake, 2).outcome is WriteOutcome.CREATED
    assert _numbered(fake, 3, comment="Run 3 is in.").outcome is WriteOutcome.UPDATED
    writes = len(fake.writes())
    assert _numbered(fake, 2, comment="Run 2 is in.").outcome is WriteOutcome.UNCHANGED
    fake.repository(REPO).issues[1].state = "closed"
    for closed in CLOSED:
        assert _numbered(fake, 2, closed=closed).outcome is WriteOutcome.UNCHANGED
    assert len(fake.writes()) == writes


def test_replaces_sees_the_callers_own_data(fakes: Fakes) -> None:
    fake = fakes()
    marker = github.Marker(KEY, {"print": "a"})
    _have(fake, body=github.with_marker("Old.", marker))
    seen: list[github.Marker] = []

    def differs(there: github.Marker) -> bool:
        seen.append(there)
        return there.data["print"] != "a"

    _keep(fake, "Newer.", marker=marker, comment="Changed.")
    # The text differs, by a date for instance, but what it says doesn't.
    assert _keep(fake, "Old.", marker=marker, replaces=differs).outcome is WriteOutcome.UNCHANGED
    assert seen == [marker]


# The comment.


def test_a_comment_is_posted_with_each_edit_only(fakes: Fakes) -> None:
    fake = fakes()
    filed = _keep(fake, "Green.", comment="Now green.")
    assert (filed.outcome, filed.comment_id) == (WriteOutcome.CREATED, None)
    assert filed.number is not None
    issue = fake.repository(REPO).issues[filed.number]
    assert _keep(fake, "Green.", comment="Now green.").comment_id is None
    assert issue.comments == []

    red = _keep(fake, "Red.", comment="Now red.")
    assert (red.outcome, red.comment_id) == (WriteOutcome.UPDATED, issue.comments[0].id)
    assert _keep(fake, "Red.", comment="Now red.").comment_id is None
    # Back and forth: the same edit again has a comment of its own, silent ones between or not.
    assert _keep(fake, "Green.").comment_id is None
    _keep(fake, "Red.", comment="Now red.")
    _keep(fake, "Green.", comment="Now green.")
    _keep(fake, "Red.", comment="Now red.")
    assert _said(issue) == ["Now red.", "Now red.", "Now green.", "Now red."]
    issue.state = "closed"
    assert _keep(fake, "Red.", comment="Now red.", closed="reopen").comment_id is None
    assert len(issue.comments) == 4


def test_an_edit_that_failed_after_its_comment_doesnt_comment_again(fakes: Fakes) -> None:
    fake = fakes()
    issue = _have(fake)
    # The process stops between the two, or GitHub refuses the edit.
    fake.fail("PATCH", f"{ISSUES}/{issue.number}", status=403, times=3)
    for body in ("New.", "New.", "Newer."):
        with pytest.raises(github.GitHubPermissionDenied):
            _keep(fake, body, comment=f"It says {body}")
    # One comment, telling of the text to come.
    assert (_said(issue), _text(issue)) == (["It says Newer."], "Old.")

    kept = _keep(fake, "Newer.", comment="It says Newer.")
    assert (kept.outcome, kept.comment_id) == (WriteOutcome.UPDATED, issue.comments[0].id)
    assert (_said(issue), _text(issue)) == (["It says Newer."], "Newer.")


@pytest.mark.parametrize("lag", [6, 300])
def test_a_restart_before_its_comment_is_listed_doesnt_comment_again(
    fakes: Fakes, monkeypatch: pytest.MonkeyPatch, lag: int
) -> None:
    now = [datetime(2026, 11, 12, 9, tzinfo=UTC)]

    async def sleep(seconds: float) -> None:
        now[0] += timedelta(seconds=seconds)

    monkeypatch.setattr(markers_module, "_sleep", sleep)
    fake = fakes(listing_lag=timedelta(seconds=lag), clock=lambda: now[0])
    issue = _have(fake, created_at=now[0] - timedelta(days=1))
    fake.fail("PATCH", f"{ISSUES}/{issue.number}", status=403)
    with pytest.raises(github.GitHubPermissionDenied):
        _keep(fake, "New.", comment="Changed.")

    if lag == 300:  # longer than the call waits
        with pytest.raises(github.GitHubLookupIncomplete, match="nothing was posted"):
            _keep(fake, "New.", comment="Changed.", known=issue.number)
        assert (_said(issue), _text(issue)) == (["Changed."], "Old.")
        now[0] += timedelta(minutes=5)

    kept = _keep(fake, "New.", comment="Changed.", known=issue.number)
    assert (kept.outcome, kept.comment_id) == (WriteOutcome.UPDATED, issue.comments[0].id)
    assert (_said(issue), _text(issue)) == (["Changed."], "New.")


def test_a_silent_edit_after_a_stop_leaves_the_next_comment_its_own(fakes: Fakes) -> None:
    fake = fakes()
    issue = _have(fake)
    fake.fail("PATCH", f"{ISSUES}/{issue.number}", status=403)
    with pytest.raises(github.GitHubPermissionDenied):
        _keep(fake, "New.", comment="Changed.")
    assert _keep(fake, "New.").outcome is WriteOutcome.UPDATED
    _keep(fake, "Newer.", comment="Changed again.")
    assert _said(issue) == ["Changed.", "Changed again."]


def test_a_comment_that_cant_be_posted_stops_the_edit(fakes: Fakes) -> None:
    fake = fakes()
    issue = _have(fake)
    fake.fail("POST", f"{ISSUES}/{issue.number}/comments", status=403)
    with pytest.raises(github.GitHubPermissionDenied):
        _keep(fake, "New.", comment="Changed.")
    assert (_text(issue), issue.comments) == ("Old.", [])
    assert _keep(fake, "New.", comment="Changed.").outcome is WriteOutcome.UPDATED
    assert _said(issue) == ["Changed."]


def test_a_comment_whose_answer_was_lost_is_found_not_posted_again(fakes: Fakes) -> None:
    fake = fakes()
    issue = _have(fake)
    fake.fail("POST", f"{ISSUES}/{issue.number}/comments", lands=True)
    kept = _keep(fake, "New.", comment="Changed.")
    assert (kept.outcome, kept.comment_id) == (WriteOutcome.UPDATED, issue.comments[0].id)
    assert (_said(issue), _text(issue)) == (["Changed."], "New.")


def test_someone_elses_comment_with_its_marker_doesnt_count(fakes: Fakes) -> None:
    fake = fakes()
    issue = _have(fake)
    copied = github.with_marker("Copied", github.Marker("cayu.update:0"))
    fake.add_comment(REPO, issue.number, copied, author=SOMEONE)
    _keep(fake, "New.", comment="Changed.")
    assert _said(issue) == ["Copied", "Changed."]


# Lost answers.


def test_a_filing_whose_answer_was_lost_is_found_not_sent_again(fakes: Fakes) -> None:
    fake = fakes()
    old = _have(fake, "All green.", state="closed")
    fake.fail("POST", ISSUES, lands=True)
    filed = _keep(fake, closed="new")
    # Never the closed one that was there before, though its text is the same.
    assert filed.outcome is WriteOutcome.CREATED
    assert filed.number == old.number + 1
    assert _writes(fake) == [("POST", "")]


def test_a_filing_that_never_landed_raises_and_a_rivals_isnt_taken_for_it(
    fakes: Fakes, waits: list[float]
) -> None:
    fake = fakes()

    def rival(call: Call, groups: Any) -> ConnectionResponse:
        _have(fake, "A rival's.")
        return reply(502, {"message": "Bad gateway"})

    fake.route("POST", r"issues", rival)
    with pytest.raises(github.GitHubUnavailable) as raised:
        _keep(fake)
    assert raised.value.ambiguous is True
    assert sum(waits) == 20.0
    assert _writes(fake) == [("POST", "")]
    assert _keep(fake).outcome is WriteOutcome.UPDATED


@pytest.mark.parametrize("state", ["open", "closed"])
def test_an_edit_whose_answer_was_lost_is_read_back(
    fakes: Fakes, waits: list[float], state: str
) -> None:
    fake = fakes()
    issue = _have(fake, state=state)
    fake.fail("PATCH", f"{ISSUES}/{issue.number}", lands=True)
    kept = _keep(fake, "New.", closed="reopen")
    expected = WriteOutcome.UPDATED if state == "open" else WriteOutcome.REOPENED
    assert (kept.outcome, kept.state) == (expected, github.PullState.OPEN)
    assert _writes(fake) == [("PATCH", f"/{issue.number}")]
    assert waits == [1.0]


def test_an_edit_that_never_landed_raises_and_isnt_sent_again(fakes: Fakes) -> None:
    fake = fakes()
    issue = _have(fake)
    fake.fail("PATCH", f"{ISSUES}/{issue.number}")
    with pytest.raises(github.GitHubUnavailable) as raised:
        _keep(fake, "New.")
    assert raised.value.ambiguous is True
    assert (_writes(fake), _text(issue)) == ([("PATCH", f"/{issue.number}")], "Old.")


# Who may write.


def test_a_read_only_client_says_what_it_would_do(fakes: Fakes) -> None:
    fake = fakes()
    gh = fake.client().read_only_view()
    filed = _keep(fake, gh=gh)
    assert (filed.outcome, filed.would, filed.number) == (
        WriteOutcome.REFUSED,
        WriteOutcome.CREATED,
        None,
    )
    issue = _have(fake)
    edited = _keep(fake, "New.", gh=gh, comment="Changed.")
    assert (edited.outcome, edited.would, edited.number, edited.comment_id) == (
        WriteOutcome.REFUSED,
        WriteOutcome.UPDATED,
        issue.number,
        None,
    )
    assert _keep(fake, "Old.", gh=gh).outcome is WriteOutcome.UNCHANGED
    issue.state = "closed"
    assert _keep(fake, "Old.", gh=gh).would is None
    assert _keep(fake, "Old.", gh=gh, closed="reopen").would is WriteOutcome.REOPENED
    assert _keep(fake, "Old.", gh=gh, closed="new").would is WriteOutcome.CREATED
    assert [(write.method, write.path.removeprefix(ISSUES)) for write in gh.refused] == [
        ("POST", ""),
        ("POST", f"/{issue.number}/comments"),
        ("PATCH", f"/{issue.number}"),
        ("PATCH", f"/{issue.number}"),
        ("POST", ""),
    ]
    assert fake.writes() == []


@pytest.mark.parametrize("there", [False, True])
def test_a_refusal_by_github_is_raised(fakes: Fakes, there: bool) -> None:
    fake = fakes()
    path = f"{ISSUES}/{_have(fake).number}" if there else ISSUES
    fake.fail("PATCH" if there else "POST", path, status=403)
    with pytest.raises(github.GitHubPermissionDenied):
        _keep(fake)
    assert len(fake.writes()) == 1


# Two callers at once.


def test_one_clients_callers_take_turns(fakes: Fakes) -> None:
    fake = fakes()
    gh = fake.client()

    async def both() -> list[github.WrittenOnce]:
        return await asyncio.gather(
            *(
                github.keep_issue_current(
                    gh, REPO, "Report", body, MARKER, login=BOT, closed="leave"
                )
                for body in ("One.", "Two.")
            )
        )

    assert [kept.outcome for kept in run(both())] == [WriteOutcome.CREATED, WriteOutcome.UPDATED]
    assert len(fake.repository(REPO).issues) == 1


def test_two_processes_that_both_file_converge_on_the_earliest(fakes: Fakes) -> None:
    now = [datetime(2026, 11, 12, 9, tzinfo=UTC)]
    fake = fakes(listing_lag=timedelta(seconds=15), clock=lambda: now[0])
    first, second = _keep(fake, "One."), _keep(fake, "Two.")
    assert first.number != second.number
    now[0] += timedelta(minutes=1)
    for body in ("One.", "Two."):
        kept = _keep(fake, body)
        assert (kept.number, kept.duplicates) == (first.number, (second.number,))


def test_a_rivals_edit_while_the_comment_is_posted_is_judged_again(fakes: Fakes) -> None:
    fake = fakes()
    issue = _have(fake)

    def comment(call: Call, groups: Any) -> ConnectionResponse:
        # Run 5 lands while run 4 comments.
        there = github.Marker(KEY, {"run": 5, "cayu.update": 1})
        issue.body = github.with_marker("Run 5.", there)
        made = fake.add_comment(REPO, issue.number, call.json()["body"], author=BOT)
        return reply(201, {"id": made.id, "html_url": ""})

    fake.route("POST", r"issues/(\d+)/comments", comment)
    kept = _numbered(fake, 4, comment="Run 4 is in.")
    assert (kept.outcome, _text(issue)) == (WriteOutcome.UNCHANGED, "Run 5.")
    # The comment is there to see, and the answer names it.
    assert kept.comment_id == issue.comments[0].id


def test_an_edit_between_the_read_and_the_write_is_overwritten(fakes: Fakes) -> None:
    fake = fakes()
    issue = _have(fake)
    rest = fake.client().get(f"{ISSUES}/{issue.number}")
    read = run(rest)

    def rival(call: Call, groups: Any) -> ConnectionResponse:
        issue.body = github.with_marker("A rival's.", MARKER)
        return reply(200, read)

    fake.route("GET", rf"issues/{issue.number}", rival)
    assert _keep(fake, "Mine.").outcome is WriteOutcome.UPDATED
    assert _text(issue) == "Mine."

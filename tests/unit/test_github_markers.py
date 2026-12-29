"""Write once: the marker format and why no value can end it early, reading markers back from
the trusted login only, and a comment or an issue looked up before it is written, through
races, lost answers, dropped labels, page limits and read-only mode, against the fake
GitHub."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Iterator
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from tests.connector_broker_support import FakeBroker, Refusal

from cayu.connections import ConnectionCallError, ConnectionResponse
from cayu.connectors import github
from cayu.connectors.github import markers as markers_module
from cayu.connectors.github.testing import Call, ChangedFile, FakeGitHub, reply

REPO = "acme/widgets"
COURIER = "acme-courier[bot]"
BOT = "acme-agent[bot]"
SOMEONE = "mallory"
COMMENTS = f"/repos/{REPO}/issues/7/comments"
ISSUES = f"/repos/{REPO}/issues"
LABEL = "acme-agent"
run = asyncio.run

Fakes = Callable[..., FakeGitHub]


@pytest.fixture
def now() -> list[datetime]:
    """The fakes' clock, which the helpers' waits move on."""

    return [datetime(2026, 11, 12, 9, tzinfo=UTC)]


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch, now: list[datetime]) -> list[float]:
    """Every wait the helpers make, recorded instead of slept, moving the fakes' clock on."""

    waited: list[float] = []

    async def record(seconds: float) -> None:
        waited.append(seconds)
        now[0] += timedelta(seconds=seconds)

    monkeypatch.setattr(markers_module, "_sleep", record)
    return waited


@pytest.fixture
def fakes(now: list[datetime]) -> Iterator[Fakes]:
    """Fake GitHubs with ``acme/widgets`` and its issue 7, writing as ``login`` on the ``now``
    clock; each must have answered every call it was sent."""

    made: list[FakeGitHub] = []

    def make(login: str = COURIER, **settings: Any) -> FakeGitHub:
        fake = FakeGitHub(login=login, clock=lambda: now[0], **settings)
        fake.add_issue(REPO, 7, title="Digests", author="octocat")
        made.append(fake)
        return fake

    yield make
    for fake in made:
        assert not fake.unanswered


def _comments(fake: FakeGitHub) -> list[Any]:
    return fake.repository(REPO).issues[7].comments


def _comment_once(fake: FakeGitHub, key: str = "courier/digest/1", **kwargs: Any) -> Any:
    gh = kwargs.pop("gh", None) or fake.client(read_retries=0)
    body = kwargs.pop("body", "Today's digest.")
    login = kwargs.pop("login", COURIER)
    return run(github.comment_once(gh, REPO, 7, body, github.Marker(key), login=login, **kwargs))


def _file(fake: FakeGitHub, key: str = "bot/finding/f1", **kwargs: Any) -> Any:
    kwargs.setdefault("labels", (LABEL,))
    gh = kwargs.pop("gh", None) or fake.client(read_retries=0)
    marker = github.Marker(key, {"severity": "P1"})
    return run(
        github.file_issue_once(
            gh, REPO, "Flaky test", "It fails one run in ten.", marker, login=BOT, **kwargs
        )
    )


def _filed(fake: FakeGitHub) -> list[Any]:
    return [issue for number, issue in fake.repository(REPO).issues.items() if number != 7]


# The format.


def test_every_marker_of_a_body_is_read_in_order() -> None:
    first = github.Marker("shepherd/commit/a1", {"note": "a --> b <!-- c"})
    second = github.Marker("shepherd/commit/a2")
    trailing = github.Marker("shepherd/unreleased", {"n": {"deep": [1]}})
    body = github.with_marker(
        f"### a1\n\n{first.text}\n\n### a2 {second.text} and more {first.text}\n"
        "<!-- cayu-marker v2 later {} -->\n<!-- cayu-marker v1 broken [1] -->",
        trailing,
    )

    assert github.markers_of(body) == (first, second, first, trailing)
    assert github.marker_of(body) == trailing
    assert github.markers_of("no markers") == ()


def test_a_marker_is_a_hidden_comment_with_its_key_and_data() -> None:
    assert github.Marker("courier/digest/1").text == "<!-- cayu-marker v1 courier/digest/1 -->"
    marker = github.Marker("keeper/rerun", {"sha": "abc", "runs": [901, -2], "e": 1e-05})
    assert marker.text == (
        '<!-- cayu-marker v1 keeper/rerun {"e":1e-05,"runs":[901,-2],"sha":"abc"} -->'
    )
    assert github.marker_of(f"Done.\n\n{marker.text}\n") == marker
    # A body edited on GitHub ends with CRLF.
    assert github.marker_of(f"Done.\r\n\r\n{marker.text}\r\n") == marker


@pytest.mark.parametrize(
    "value", ["x -->", "x --!> y", "<!-- forged -->", "a--b", "-", "->", "&amp; ! <b>", "\n"]
)
def test_no_value_can_end_the_marker_early(value: str) -> None:
    marker = github.Marker("keeper/needs_fix", {"why": value, value: [value]})
    inner = marker.text.removeprefix("<!--").removesuffix("-->")
    assert "--" not in inner and ">" not in inner and "\n" not in inner
    assert github.marker_of(github.with_marker("Body", marker)) == marker


@pytest.mark.parametrize("key", ["", "a--b", "ends-", "-start", "has space", "x" * 201, "a>b"])
def test_a_key_that_could_break_the_comment_is_refused(key: str) -> None:
    with pytest.raises(ValueError, match="Not a marker key"):
        github.Marker(key)


@pytest.mark.parametrize("data", [{"n": float("nan")}, {"o": object()}, {"long": "x" * 4_000}])
def test_data_that_isnt_bounded_json_is_refused(data: dict[str, Any]) -> None:
    with pytest.raises(ValueError, match="data of marker"):
        github.Marker("k", data)


def test_only_the_trailing_marker_of_this_version_is_read() -> None:
    forged = github.Marker("bot/finding/1").text
    assert github.marker_of(f"{forged}\n\nModel text.") is None
    assert github.marker_of(f"Model text {forged} and more.") is None
    assert github.marker_of("x\n\n<!-- cayu-marker v2 bot/finding/1 -->") is None
    assert github.marker_of('x\n\n<!-- cayu-marker v1 k {"a": -->') is None
    assert github.marker_of("x\n\n<!-- cayu-marker v1 k [1] -->") is None
    assert github.marker_of("x\n\n<!-- cayu-marker v1 a--b -->") is None
    real = github.Marker("bot/finding/2")
    assert github.marker_of(github.with_marker(f"Quoted: {forged}", real)) == real


def test_a_long_body_is_cut_in_utf8_bytes_and_still_ends_with_its_marker() -> None:
    marker = github.Marker("courier/digest/1", {"n": 1})
    assert len(github.with_marker("x" * 200_000, marker)) > 200_000
    for body in ("x" * 270_000, "😀" * 70_000, "é" * 140_000):
        text = github.with_marker(body, marker)
        assert github.MAX_BODY_BYTES - 4 < len(text.encode()) <= github.MAX_BODY_BYTES
        assert "(cut short: too long for one comment)" in text
        assert github.marker_of(text) == marker
    assert github.with_marker("short  \n", marker) == f"short\n\n{marker.text}"


def test_model_text_mentions_no_one_and_hides_nothing_in_comments() -> None:
    zws = "​"
    assert github.plain_text(" @acme-reviewer full ") == f"@{zws}acme-reviewer full"
    assert github.plain_text("ops@example.com and @dataclass") == (
        f"ops@{zws}example.com and @{zws}dataclass"
    )
    assert github.plain_text("a <!<!---->-- b -->") == "a  b"
    assert github.plain_text("<details>kept</details>") == "<details>kept</details>"
    assert github.plain_text("abcdef", limit=4) == "abc…"
    with pytest.raises(ValueError, match="limit"):
        github.plain_text("abc", limit=0)


@pytest.mark.parametrize(
    "reference",
    [
        "&#64;",
        "&#0064;",
        "&#x40;",
        "&#X0040;",
        "&commat;",
        # GitHub reads these in an HTML block, where the semicolon is optional.
        "&#64",
        "&#x40",
        "&#000000000064",
    ],
)
def test_model_text_mentions_no_one_through_a_character_reference(reference: str) -> None:
    zws = "\u200b"
    assert github.plain_text(f"Ask {reference}team now") == f"Ask {reference}{zws}team now"
    assert github.plain_text(f"<p>{reference}team</p>") == f"<p>{reference}{zws}team</p>"
    # Removing a comment delimiter can join a reference's two halves.
    split = f"{reference[:2]}<!--{reference[2:]}team"
    assert github.plain_text(split) == f"{reference}{zws}team"


@pytest.mark.parametrize(
    "text",
    [
        "Fish &amp; chips, R&D, a && b &#38; c",
        # Other characters: 640, U+0400, U+040B and U+0164.
        "&#640; &#x400; &#x40b; &#x164;",
        # Read as text, not as references to an at sign.
        "&amp;#64;team &commat &COMMAT; &#; &#x;",
        # Delimiters written as references show as text and hide nothing.
        "a &lt;!-- b --&gt; c &#60;!&#45;- d",
    ],
)
def test_model_text_without_an_at_sign_is_unchanged(text: str) -> None:
    assert github.plain_text(text) == text


# Reading back, and trust.


def _pull_comment(author: str, body: str, comment_id: int = 1) -> github.PullComment:
    return github.PullComment(comment_id, author, body, None, None)


def test_only_the_trusted_logins_markers_are_read() -> None:
    marker = github.Marker("keeper/rerun/abc", {"runs": [1]})
    comments = [
        _pull_comment(SOMEONE, github.with_marker("Me too", marker), 1),
        _pull_comment("Acme-Courier[bot]", github.with_marker("Mine", marker), 2),
        _pull_comment(COURIER, "No marker", 3),
        # A user may be named after an App's slug: only the [bot] login is the App.
        _pull_comment("acme-courier", github.with_marker("Not the App", marker), 4),
    ]
    found = github.trusted_markers(comments, login=COURIER)
    assert [(item.marker, item.comment.id) for item in found] == [(marker, 2)]
    with pytest.raises(ValueError, match="login"):
        github.trusted_markers(comments, login=" ")


def test_a_legacy_format_is_read_from_the_trusted_login_only() -> None:
    def legacy(body: str) -> github.Marker | None:
        return github.Marker("keeper/introduce") if "<!-- acme-keeper" in body else None

    old = '<!-- acme-keeper {"action": "introduce"} -->'
    comments = [_pull_comment(SOMEONE, old, 1), _pull_comment(COURIER, old, 2)]
    found = github.trusted_markers(comments, login=COURIER, legacy=legacy)
    assert [item.comment.id for item in found] == [2]


def test_an_app_connection_trusts_only_its_bot_login() -> None:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    ).decode()
    app = github.app_connections("1234", pem, permissions={"issues": "write"})
    gh = github.GitHubClient(app)
    with pytest.raises(ValueError, match=r"await gh\.login\(\)"):
        run(github.comment_once(gh, REPO, 7, "x", github.Marker("k"), login="acme-courier"))


def _cloud_slot(connector: str) -> FakeBroker:
    """A Cayu Cloud slot bound to a ``connector`` connection whose account is ``COURIER``, and
    whose calls it refuses."""

    return FakeBroker(
        lambda _: Refusal(422, "path_not_allowed"),
        slots=[{"slot": "github", "connector": connector, "account": {"id": "1", "name": COURIER}}],
    )


def test_a_cloud_github_app_slot_trusts_only_its_own_bot_login() -> None:
    broker = _cloud_slot("github-app")
    gh = github.GitHubClient(broker.client)
    for login in ("acme-digest", BOT):
        with pytest.raises(ValueError, match=r"await gh\.login\(\)"):
            run(github.file_issue_once(gh, REPO, "t", "b", github.Marker("k"), login=login))
    assert broker.sent == []

    with pytest.raises(github.GitHubConnectionRefused):
        run(github.comment_once(gh, REPO, 7, "x", github.Marker("k"), login=COURIER.upper()))
    # The connector and the App's own login come from one read of the listing.
    assert broker.listed == 1
    assert len(broker.sent) == 1


def test_a_local_app_connection_trusts_only_its_own_bot_login(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    pem = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.TraditionalOpenSSL,
        serialization.NoEncryption(),
    ).decode()
    app = github.app_connections("1234", pem, permissions={"issues": "write"})

    async def own_login() -> str:
        return COURIER

    monkeypatch.setattr(app, "login", own_login)
    gh = github.GitHubClient(app)
    with pytest.raises(ValueError, match=r"not 'acme-agent\[bot\]'"):
        run(github.comment_once(gh, REPO, 7, "x", github.Marker("k"), login=BOT))


def test_a_slot_not_a_github_apps_trusts_a_users_login() -> None:
    # Cayu Cloud brokers no GitHub connector but the App's today: "github" stands for any
    # slot that isn't an App's, which trusts its login as given.
    broker = _cloud_slot("github")
    gh = github.GitHubClient(broker.client)
    with pytest.raises(github.GitHubConnectionRefused) as refused:
        run(github.comment_once(gh, REPO, 7, "x", github.Marker("k"), login="octocat"))
    assert refused.value.code == "path_not_allowed"
    assert broker.listed == 1


# Comment once.


def test_a_comment_is_posted_once_and_found_after(fakes: Fakes) -> None:
    fake = fakes()
    first = _comment_once(fake)
    assert first.outcome is github.WriteOutcome.CREATED
    assert _comments(fake)[0].body.endswith("\n\n<!-- cayu-marker v1 courier/digest/1 -->")
    again = _comment_once(fake)
    assert (again.outcome, again.id, again.url) == (
        github.WriteOutcome.FOUND,
        first.id,
        first.url,
    )
    assert len(fake.writes()) == 1


def test_a_trusted_comment_ending_in_crlf_is_found(fakes: Fakes) -> None:
    fake = fakes()
    marked = github.with_marker("Edited on GitHub", github.Marker("courier/digest/1"))
    fake.add_comment(REPO, 7, marked.replace("\n", "\r\n") + "\r\n", author=COURIER)
    assert _comment_once(fake).outcome is github.WriteOutcome.FOUND


def test_another_logins_comment_with_the_marker_doesnt_stop_the_post(fakes: Fakes) -> None:
    fake = fakes()
    marked = github.with_marker("Copied", github.Marker("courier/digest/1"))
    fake.add_comment(REPO, 7, marked, author=SOMEONE)
    assert _comment_once(fake).outcome is github.WriteOutcome.CREATED


def test_marker_text_quoted_inside_a_trusted_comment_doesnt_count(fakes: Fakes) -> None:
    fake = fakes()
    forged = github.Marker("courier/digest/1").text
    body = github.with_marker(f"Model said {forged}", github.Marker("other"))
    fake.add_comment(REPO, 7, body, author=COURIER)
    assert _comment_once(fake).outcome is github.WriteOutcome.CREATED


def test_since_narrows_the_lookup_to_comments_updated_since(fakes: Fakes) -> None:
    fake = fakes()
    _comment_once(fake, since=datetime(2026, 11, 5, tzinfo=UTC))
    assert fake.requests[0].query["since"] == "2026-11-05T00:00:00Z"
    with pytest.raises(ValueError, match="timezone"):
        _comment_once(fake, since=datetime(2026, 11, 5))


@pytest.mark.parametrize("later", [timedelta(0), timedelta(microseconds=500_000)])
def test_a_comment_made_in_the_second_of_since_is_found(
    fakes: Fakes, now: list[datetime], waits: list[float], later: timedelta
) -> None:
    fake = fakes()
    since = now[0] = now[0].replace(microsecond=250_000)
    now[0] += later
    posted = _comment_once(fake, since=since)
    again = _comment_once(fake, since=since)
    assert (again.outcome, again.id) == (github.WriteOutcome.FOUND, posted.id)
    assert (len(fake.writes()), waits) == (1, [])
    # Found by the narrow listing itself: GitHub's filter compares its whole seconds too.
    assert fake.requests[-1].query["since"] == "2026-11-12T09:00:00Z"


def test_since_doesnt_wait_for_the_older_comments_it_left_out(
    fakes: Fakes, now: list[datetime], waits: list[float]
) -> None:
    fake = fakes()
    fake.add_comment(REPO, 7, "Hello.", author="octocat")
    now[0] += timedelta(days=2)
    posted = _comment_once(fake, since=now[0] - timedelta(days=1))
    assert (posted.outcome, waits) == (github.WriteOutcome.CREATED, [])


def test_a_marked_comment_older_than_since_is_still_found(
    fakes: Fakes, now: list[datetime]
) -> None:
    fake = fakes()
    posted = _comment_once(fake)
    # A key older than thought, or this clock ahead of GitHub's.
    again = _comment_once(fake, since=now[0] + timedelta(seconds=30))
    assert (again.outcome, again.id) == (github.WriteOutcome.FOUND, posted.id)
    # A lost answer is looked for whatever the clocks say.
    fake.fail("POST", COMMENTS, lands=True)
    lost = _comment_once(fake, "other", since=now[0] + timedelta(minutes=5))
    assert (lost.outcome, len(_comments(fake))) == (github.WriteOutcome.CREATED, 2)


def test_update_edits_the_found_comment_in_place_only_when_it_differs(fakes: Fakes) -> None:
    fake = fakes()
    first = _comment_once(fake, body="Draft")
    same = _comment_once(fake, body="Draft", update=True)
    assert same.outcome is github.WriteOutcome.FOUND
    _comments(fake)[0].body = _comments(fake)[0].body.replace("\n", "\r\n")
    assert _comment_once(fake, body="Draft", update=True).outcome is github.WriteOutcome.FOUND
    changed = _comment_once(fake, body="Final", update=True)
    assert (changed.outcome, changed.id) == (github.WriteOutcome.UPDATED, first.id)
    assert [(call.method, call.path) for call in fake.writes()] == [
        ("POST", COMMENTS),
        ("PATCH", f"/repos/{REPO}/issues/comments/{first.id}"),
    ]
    assert _comments(fake)[0].body.startswith("Final\n\n")


def test_raced_writers_converge_on_the_earliest_and_see_the_rest(fakes: Fakes) -> None:
    fake = fakes()
    marker = github.Marker("courier/digest/1")
    earliest = fake.add_comment(REPO, 7, github.with_marker("One", marker), author=COURIER)
    later = fake.add_comment(REPO, 7, github.with_marker("Two", marker), author=COURIER)
    found = _comment_once(fake)
    assert (found.outcome, found.id, found.duplicates) == (
        github.WriteOutcome.FOUND,
        earliest.id,
        (later.id,),
    )
    # Reported, never deleted.
    assert fake.writes() == []


class _Yielding:
    """The fake behind a connection that lets other coroutines run before each call, as a
    network round trip does, so writers that don't take turns interleave."""

    def __init__(self, fake: FakeGitHub) -> None:
        self.fake = fake

    async def request(self, *args: Any, **kwargs: Any) -> ConnectionResponse:
        await asyncio.sleep(0)
        return await self.fake.request(*args, **kwargs)


def test_one_clients_writers_take_turns(fakes: Fakes) -> None:
    fake = fakes()
    gh = github.GitHubClient(_Yielding(fake), read_retries=0)

    async def three() -> list[Any]:
        return await asyncio.gather(
            *(
                github.comment_once(gh, REPO, 7, "Digest", github.Marker("k"), login=COURIER)
                for _ in range(3)
            )
        )

    outcomes = sorted(written.outcome for written in run(three()))
    assert outcomes == ["created", "found", "found"]
    assert len(fake.writes()) == 1
    assert gh._write_once.current() == {}


def test_a_lookup_cut_short_by_its_page_limit_writes_nothing(fakes: Fakes) -> None:
    fake = fakes(page_size=2)
    for _ in range(3):
        fake.add_comment(REPO, 7, "Chatter", author=SOMEONE)
    with pytest.raises(github.GitHubLookupIncomplete, match="known=") as raised:
        _comment_once(fake, max_pages=1)
    assert "since" not in str(raised.value)
    assert fake.writes() == []
    # Found on the first page, the limit doesn't matter.
    early = fakes(page_size=2)
    early.add_comment(REPO, 7, github.with_marker("x", github.Marker("k")), author=COURIER)
    for _ in range(3):
        early.add_comment(REPO, 7, "Chatter", author=SOMEONE)
    assert _comment_once(early, "k", max_pages=1).outcome is github.WriteOutcome.FOUND


def _landing_then_lost(fake: FakeGitHub) -> Callable[[Call, Any], ConnectionResponse]:
    """A write that takes effect on GitHub, whose answer is then lost."""

    def handler(call: Call, groups: Any) -> ConnectionResponse:
        document = call.json()
        if groups:
            fake.add_comment(REPO, int(groups[0]), document["body"], author=fake.login)
        else:
            fake.add_issue(
                REPO,
                title=document["title"],
                body=document["body"],
                labels=document.get("labels", []),
                author=fake.login,
            )
        return reply(502, {"message": "Server Error"})

    return handler


def test_a_comment_whose_answer_was_lost_is_looked_up_not_resent(
    fakes: Fakes, waits: list[float]
) -> None:
    fake = fakes()
    fake.route("POST", r"issues/(\d+)/comments", _landing_then_lost(fake))
    written = _comment_once(fake)
    assert (written.outcome, written.id) == (github.WriteOutcome.CREATED, _comments(fake)[0].id)
    assert len(fake.writes()) == 1
    assert waits == [1.0]


def test_a_lost_answer_is_looked_for_until_the_listing_shows_it(
    fakes: Fakes, waits: list[float]
) -> None:
    fake = fakes(BOT, listing_lag=timedelta(seconds=6))
    fake.route("POST", r"issues", _landing_then_lost(fake))
    filed = _file(fake)
    assert (filed.outcome, filed.number) == (github.WriteOutcome.CREATED, _filed(fake)[0].number)
    assert waits == [1.0, 2.0, 4.0]
    assert len(fake.writes()) == 1


def test_a_lost_answer_never_listed_raises_after_about_20_seconds(
    fakes: Fakes, waits: list[float]
) -> None:
    fake = fakes(BOT, listing_lag=timedelta(minutes=5))
    fake.route("POST", r"issues", _landing_then_lost(fake))
    with pytest.raises(github.GitHubUnavailable) as raised:
        _file(fake)
    assert raised.value.ambiguous is True
    assert sum(waits) == 20.0
    assert len(fake.writes()) == 1


def test_a_lost_write_that_didnt_land_raises_without_resending(fakes: Fakes) -> None:
    fake = fakes()
    fake.fail("POST", COMMENTS, status=502)
    with pytest.raises(github.GitHubUnavailable) as raised:
        _comment_once(fake)
    assert raised.value.ambiguous is True
    assert len(fake.writes()) == 1
    assert _comments(fake) == []


def test_a_read_only_client_looks_up_and_reports_the_refused_write(fakes: Fakes) -> None:
    fake = fakes()
    gh = fake.client(read_retries=0).read_only_view()
    written = _comment_once(fake, gh=gh)
    assert (written.outcome, written.id) == (github.WriteOutcome.REFUSED, None)
    assert [call.method for call in fake.requests] == ["GET", "GET"]
    assert gh.refused == (github.RefusedWrite("POST", COMMENTS, REPO),)


def test_a_permission_refusal_on_the_write_is_raised(fakes: Fakes) -> None:
    fake = fakes()
    fake.fail("POST", COMMENTS, status=403, body={"message": "Resource not accessible"})
    with pytest.raises(github.GitHubPermissionDenied):
        _comment_once(fake)


# File an issue once.


def test_an_issue_is_filed_once_through_the_issues_listing(fakes: Fakes) -> None:
    fake = fakes(BOT)
    filed = _file(fake)
    assert (filed.outcome, filed.labelled) == (github.WriteOutcome.CREATED, True)
    assert [issue.labels for issue in _filed(fake)] == [[LABEL]]
    assert filed.number == _filed(fake)[0].number
    lookup = fake.requests[0]
    assert lookup.path == ISSUES
    assert {name: lookup.query[name] for name in ("state", "creator", "sort", "direction")} == {
        "state": "all",
        "creator": BOT,
        "sort": "created",
        "direction": "asc",
    }
    assert "labels" not in lookup.query
    again = _file(fake)
    assert (again.outcome, again.number) == (github.WriteOutcome.FOUND, filed.number)
    assert len(fake.writes()) == 1
    assert all(not call.path.startswith("/search") for call in fake.requests)


def test_an_old_untouched_issue_is_still_found(fakes: Fakes, now: list[datetime]) -> None:
    fake = fakes(BOT)
    # A month before the fakes' clock, not the real one: an issue made after the fakes'
    # clock is not listed yet, so the real clock stops this test a month after that date.
    month_ago = now[0] - timedelta(days=30)
    body = github.with_marker("Filed long ago", github.Marker("bot/finding/f1"))
    old = fake.add_issue(
        REPO, body=body, author=BOT, labels=[LABEL], created_at=month_ago, updated_at=month_ago
    )
    found = _file(fake)
    assert (found.outcome, found.number) == (github.WriteOutcome.FOUND, old.number)
    assert fake.writes() == []


def test_issue_lookup_skips_pull_requests_and_other_authors(fakes: Fakes) -> None:
    fake = fakes(BOT)
    marked = github.with_marker("x", github.Marker("bot/finding/f1"))
    fake.add_issue(REPO, body=marked, author=SOMEONE, labels=[LABEL])
    fake.add_pull(REPO, body=marked, author=BOT, labels=[LABEL])
    assert _file(fake).outcome is github.WriteOutcome.CREATED


def test_the_author_is_checked_even_if_github_ignored_the_creator_filter(fakes: Fakes) -> None:
    fake = fakes(BOT)
    marked = github.with_marker("x", github.Marker("bot/finding/f1"))

    def unfiltered(call: Call, groups: Any) -> ConnectionResponse:
        return reply(200, [{"number": 3, "body": marked, "user": {"login": SOMEONE}}])

    fake.route("GET", r"issues", unfiltered)
    assert _file(fake).outcome is github.WriteOutcome.CREATED


def test_an_issue_filed_without_its_labels_is_found_and_says_so(fakes: Fakes) -> None:
    fake = fakes(BOT)

    def without_labels(call: Call, groups: Any) -> ConnectionResponse:
        document = call.json()
        issue = fake.add_issue(REPO, title=document["title"], body=document["body"], author=BOT)
        return reply(201, {"number": issue.number, "html_url": "", "labels": []})

    fake.route("POST", r"issues", without_labels)
    first = _file(fake)
    assert (first.outcome, first.labelled) == (github.WriteOutcome.CREATED, False)
    second = _file(fake)
    assert (second.outcome, second.number, second.labelled) == (
        github.WriteOutcome.FOUND,
        first.number,
        False,
    )
    assert len(fake.writes()) == 1
    marked = github.with_marker("x", github.Marker("other"))
    fake.add_issue(REPO, body=marked, author=BOT, labels=[LABEL])
    assert _file(fake, "other").labelled is True


def test_an_issue_is_filed_then_assigned_and_says_whom_github_left_out(fakes: Fakes) -> None:
    fake = fakes(BOT)
    fake.repository(REPO).permissions["octocat"] = "write"

    filed = _file(fake, assignees=("octocat",))
    assert (filed.outcome, filed.assigned) == (github.WriteOutcome.CREATED, True)
    assert _filed(fake)[0].assignees == ["octocat"]
    created, assigned = fake.writes()
    assert "assignees" not in created.json()
    assert (assigned.path, assigned.json()) == (
        f"/repos/{REPO}/issues/{filed.number}/assignees",
        {"assignees": ["octocat"]},
    )
    assert _file(fake, assignees=("OctoCat",)).assigned is True

    # GitHub refuses a filing naming one who can't be assigned, and leaves such a one out of
    # an assignment, as the fake does a non-collaborator.
    dropped = _file(fake, "bot/finding/f2", assignees=("octocat", SOMEONE))
    assert (dropped.outcome, dropped.assigned) == (github.WriteOutcome.CREATED, False)
    assert _filed(fake)[1].assignees == ["octocat"]
    again = _file(fake, "bot/finding/f2", assignees=("octocat", SOMEONE))
    assert (again.outcome, again.assigned) == (github.WriteOutcome.FOUND, False)


def test_a_failed_assignment_keeps_the_filed_issue_and_a_retry_files_no_duplicate(
    fakes: Fakes,
) -> None:
    fake = fakes(BOT)
    fake.repository(REPO).permissions["ana"] = "write"
    fake.fail("POST", f"{ISSUES}/*/assignees", status=502)
    # The assignment never landed: the re-read issue has no assignees.
    filed = _file(fake, assignees=("ana",))
    assert (filed.outcome, filed.assigned) == (github.WriteOutcome.CREATED, False)
    assert isinstance(filed.assignment_error, github.GitHubUnavailable)
    assert filed.number == _filed(fake)[0].number
    assert _filed(fake)[0].assignees == []

    # A fresh client, while the listing lags, finds the issue through ``known``.
    fake.route("GET", r"issues$", lambda call, groups: reply(200, []))
    again = _file(fake, assignees=("ana",), known=filed.number)
    assert (again.outcome, again.number, again.assigned, again.assignment_error) == (
        github.WriteOutcome.FOUND,
        filed.number,
        False,
        None,
    )
    assert len(_filed(fake)) == 1


def test_an_assignment_whose_answer_was_lost_is_read_back(fakes: Fakes) -> None:
    fake = fakes(BOT)
    fake.repository(REPO).permissions["ana"] = "write"

    def assign_then_fail(call: Call, groups: Any) -> ConnectionResponse:
        fake.repository(REPO).issues[int(groups[0])].assignees.append("ana")
        return reply(502, {"message": "Bad gateway"})

    fake.route("POST", r"issues/(\d+)/assignees$", assign_then_fail)
    filed = _file(fake, assignees=("ana",))
    assert (filed.outcome, filed.assigned, filed.assignment_error) == (
        github.WriteOutcome.CREATED,
        True,
        None,
    )


def test_an_issue_filed_with_no_assignees_sends_none(fakes: Fakes) -> None:
    fake = fakes(BOT)
    assert _file(fake).assigned is True
    assert "assignees" not in fake.writes()[0].json()


def test_the_earliest_issue_is_found_whatever_its_labels(fakes: Fakes) -> None:
    fake = fakes(BOT)
    marked = github.with_marker("x", github.Marker("bot/finding/f1"))
    earliest = fake.add_issue(REPO, body=marked, author=BOT)
    later = fake.add_issue(REPO, body=marked, author=BOT, labels=[LABEL])
    found = _file(fake)
    assert (found.outcome, found.number, found.duplicates, found.labelled) == (
        github.WriteOutcome.FOUND,
        earliest.number,
        (later.number,),
        False,
    )
    assert [call.method for call in fake.requests] == ["GET"]


def test_an_issue_lookup_fails_closed_at_its_page_limit(fakes: Fakes) -> None:
    fake = fakes(BOT, page_size=1)
    for _ in range(2):
        fake.add_issue(REPO, body="An unmarked issue", author=BOT)
    with pytest.raises(github.GitHubLookupIncomplete, match="max_pages"):
        _file(fake, max_pages=1)
    assert fake.writes() == []


# The listing lags a new write.


def test_a_quick_repeat_on_one_client_finds_its_write_before_the_listing_does(
    fakes: Fakes,
) -> None:
    fake = fakes(BOT, listing_lag=timedelta(seconds=15))
    gh = fake.client(read_retries=0)
    first = _file(fake, gh=gh)
    again = _file(fake, gh=gh)
    assert (again.outcome, again.number) == (github.WriteOutcome.FOUND, first.number)
    courier = fakes(listing_lag=timedelta(seconds=15))
    comments = courier.client(read_retries=0)
    posted = _comment_once(courier, gh=comments)
    assert _comment_once(courier, gh=comments).id == posted.id
    assert len(fake.writes()) == len(courier.writes()) == 1


def test_a_new_process_finds_a_just_filed_issue_by_its_known_number(fakes: Fakes) -> None:
    fake = fakes(BOT, listing_lag=timedelta(seconds=15))
    first = _file(fake)
    # A fresh client: no memory, and the listing doesn't show the issue yet.
    again = _file(fake, known=first.number)
    assert (again.outcome, again.number) == (github.WriteOutcome.FOUND, first.number)
    assert [call.path for call in fake.requests][-2:] == [ISSUES, f"{ISSUES}/{first.number}"]
    assert len(fake.writes()) == 1
    # Without it, that window can file a duplicate, which a later call reports.
    assert _file(fake).outcome is github.WriteOutcome.CREATED


def test_a_recalled_issue_doesnt_hide_an_earlier_one_or_its_duplicates(fakes: Fakes) -> None:
    fake = fakes(BOT)
    marked = github.with_marker("x", github.Marker("bot/finding/f1"))
    earliest = fake.add_issue(REPO, body=marked, author=BOT)
    later = fake.add_issue(REPO, body=marked, author=BOT)
    gh = fake.client(read_retries=0)
    for _ in range(2):  # by known=, then from this client's memory of it
        found = _file(fake, gh=gh, known=later.number)
        assert (found.outcome, found.number, found.duplicates) == (
            github.WriteOutcome.FOUND,
            earliest.number,
            (later.number,),
        )


def test_a_recalled_comment_doesnt_hide_an_earlier_one(fakes: Fakes) -> None:
    fake = fakes()
    marker = github.Marker("courier/digest/1")
    earliest = fake.add_comment(REPO, 7, github.with_marker("early", marker), author=COURIER)
    later = fake.add_comment(REPO, 7, github.with_marker("later", marker), author=COURIER)
    edited = _comment_once(fake, known=later.id, body="replacement", update=True)
    assert (edited.outcome, edited.id, edited.duplicates) == (
        github.WriteOutcome.UPDATED,
        earliest.id,
        (later.id,),
    )
    assert _comments(fake)[1].body.startswith("later")


def test_a_lagging_listing_still_finds_the_recalled_write_and_its_elders(fakes: Fakes) -> None:
    fake = fakes(BOT, listing_lag=timedelta(seconds=15))
    marked = github.with_marker("x", github.Marker("bot/finding/f1"))
    older = fake.add_issue(
        REPO, body=marked, author=BOT, created_at=fake.clock() - timedelta(minutes=1)
    )
    fresh = _file(fake, known=None)
    assert (fresh.outcome, fresh.number) == (github.WriteOutcome.FOUND, older.number)
    newest = fake.add_issue(REPO, body=marked, author=BOT)
    found = _file(fake, known=newest.number)
    assert (found.outcome, found.number, found.duplicates) == (
        github.WriteOutcome.FOUND,
        older.number,
        (newest.number,),
    )


@pytest.mark.parametrize(
    "answer",
    [
        reply(410, {"message": "This issue was deleted"}),
        reply(301, None, {"location": "https://api.github.com/repositories/9/issues/1"}),
        reply(
            200,
            {
                "number": 99,
                "body": github.with_marker("x", github.Marker("bot/finding/f1")),
                "user": {"login": BOT},
                "html_url": "https://github.com/acme/elsewhere/issues/1",
            },
        ),
    ],
    ids=["deleted", "transferred", "elsewhere"],
)
def test_a_known_issue_gone_from_the_repository_is_skipped_and_forgotten(
    fakes: Fakes, answer: ConnectionResponse
) -> None:
    fake = fakes(BOT)
    gh = fake.client(read_retries=0)
    first = _file(fake, gh=gh)
    fake.repository(REPO).issues.pop(first.number)
    fake.route("GET", r"issues/(\d+)", lambda call, groups: answer)
    again = _file(fake, gh=gh, known=99)
    assert again.outcome is github.WriteOutcome.CREATED
    assert gh._written_once == {("acme/widgets", None, "bot/finding/f1"): again.number}


def test_a_known_comment_is_read_directly_and_must_still_be_ours(fakes: Fakes) -> None:
    fake = fakes(listing_lag=timedelta(seconds=15))
    posted = _comment_once(fake)
    assert _comment_once(fake, known=posted.id).outcome is github.WriteOutcome.FOUND
    changed = _comment_once(fake, known=posted.id, body="Edited", update=True)
    assert (changed.outcome, changed.id) == (github.WriteOutcome.UPDATED, posted.id)
    assert len(fake.writes()) == 2


@pytest.mark.parametrize("case", ["other author", "other key", "other thread", "deleted"])
def test_a_known_id_that_isnt_this_write_is_ignored(fakes: Fakes, case: str) -> None:
    fake = fakes()
    fake.add_issue(REPO, 8)
    marker = github.Marker("other" if case == "other key" else "courier/digest/1")
    author = SOMEONE if case == "other author" else COURIER
    comment = fake.add_comment(
        REPO, 8 if case == "other thread" else 7, github.with_marker("x", marker), author=author
    )
    known = comment.id
    if case == "deleted":
        _comments(fake).remove(comment)
    assert _comment_once(fake, known=known).outcome is github.WriteOutcome.CREATED


# A listing only says where to look for a comment.


@pytest.mark.parametrize("since", [None, datetime(2026, 11, 1, tzinfo=UTC)])
def test_a_new_process_waits_for_a_comment_the_thread_counts(
    fakes: Fakes, waits: list[float], since: datetime | None
) -> None:
    fake = fakes(listing_lag=timedelta(seconds=6))
    posted = _comment_once(fake, since=since)
    # A fresh client, without known=.
    again = _comment_once(fake, since=since)
    assert (again.outcome, again.id) == (github.WriteOutcome.FOUND, posted.id)
    assert len(fake.writes()) == 1
    assert waits == [1.0, 2.0, 4.0]


def test_a_comment_counted_but_never_listed_stops_the_post(
    fakes: Fakes, waits: list[float]
) -> None:
    fake = fakes(listing_lag=timedelta(minutes=5))
    _comment_once(fake)
    with pytest.raises(github.GitHubLookupIncomplete, match="counts 1; nothing was posted"):
        _comment_once(fake)
    assert sum(waits) == 20.0
    assert len(fake.writes()) == 1


def test_a_pull_requests_own_count_serves_a_credential_that_cant_read_issues(
    fakes: Fakes, waits: list[float]
) -> None:
    fake = fakes(listing_lag=timedelta(seconds=6))
    pull = fake.add_pull(REPO)
    fake.fail("GET", f"{ISSUES}/{pull.number}", status=403, times=20)

    def comment() -> github.WrittenOnce:
        gh, marker = fake.client(read_retries=0), github.Marker("k")
        return run(github.comment_once(gh, REPO, pull.number, "x", marker, login=COURIER))

    assert comment().id == comment().id
    assert len(pull.comments) == 1
    # An issue has no pull request to ask: the refusal stands.
    fake.fail("GET", f"{ISSUES}/7", status=403)
    with pytest.raises(github.GitHubPermissionDenied):
        _comment_once(fake)


@pytest.mark.parametrize("known", [False, True])
def test_a_comments_own_read_wins_over_the_listings_older_text(fakes: Fakes, known: bool) -> None:
    fake = fakes()
    posted = _comment_once(fake, body="Green")
    listed = run(fake.client().get(COMMENTS))
    _comment_once(fake, body="Red", update=True)
    fake.route("GET", r"issues/(\d+)/comments", lambda call, groups: reply(200, listed))

    restored = _comment_once(fake, body="Green", update=True, known=posted.id if known else None)

    assert (restored.outcome, restored.id) == (github.WriteOutcome.UPDATED, posted.id)
    assert _comments(fake)[0].body.startswith("Green")
    # Deleted since it was listed: there is none to edit.
    _comments(fake).clear()
    assert _comment_once(fake, update=True).outcome is github.WriteOutcome.CREATED


def test_an_issue_whose_answer_was_lost_is_found_not_filed_again(fakes: Fakes) -> None:
    fake = fakes(BOT)
    fake.route("POST", r"issues", _landing_then_lost(fake))
    filed = _file(fake)
    assert (filed.outcome, filed.number) == (github.WriteOutcome.CREATED, _filed(fake)[0].number)
    assert len(fake.writes()) == 1


def test_a_comment_answered_too_large_after_it_landed_is_looked_up_not_resent(
    fakes: Fakes, waits: list[float]
) -> None:
    fake = fakes()

    def landed_then_too_large(call: Call, groups: Any) -> ConnectionResponse:
        fake.add_comment(REPO, int(groups[0]), call.json()["body"], author=fake.login)
        raise ConnectionCallError(
            "The app's answer is over 5242880 bytes.", code="upstream_response_too_large"
        )

    fake.route("POST", r"issues/(\d+)/comments", landed_then_too_large)
    written = _comment_once(fake)
    assert (written.outcome, written.id) == (github.WriteOutcome.CREATED, _comments(fake)[0].id)
    assert len(fake.writes()) == 1
    assert waits == [1.0]


# Open a pull request once.

PULLS = f"/repos/{REPO}/pulls"
GIT = f"/repos/{REPO}/git"
BRANCH = "fixes/abc123"
FIX = {"README.md": "new\n", "bin/check.sh": "#!/bin/sh\nexit 0\n", "old.cfg": None}
NARROWED = {"contents": "write", "pull_requests": "write"}


def _base(fake: FakeGitHub) -> list[str]:
    """``main``'s commits, newest first: ``old.cfg`` added in the second, ``README.md`` in the
    first."""

    older = fake.add_commit(REPO, branch="main").sha
    fake.add_commit(REPO, branch="main")
    fake.set_file(REPO, "old.cfg", b"x = 1\n", ref="main")
    fake.set_file(REPO, "README.md", b"old\n", ref="main")
    return [_head(fake, "main"), older]


def _head(fake: FakeGitHub, branch: str) -> str:
    return fake.repository(REPO).branches[branch].commits[0]


def _open(fake: FakeGitHub, **kwargs: Any) -> Any:
    gh = kwargs.pop("gh", None) or fake.client(read_retries=0)
    kwargs.setdefault("files", FIX)
    kwargs.setdefault("modes", {"bin/check.sh": "100755"})
    return run(
        github.open_pull_request_once(
            gh, REPO, branch=BRANCH, base="main", title="Fix it", body="Why.", **kwargs
        )
    )


def _files(fake: FakeGitHub, ref: str) -> dict[str, tuple[str, str]]:
    """The files at ``ref``: each path's mode and text."""

    tree = run(fake.client().get(f"{GIT}/trees/{ref}", query={"recursive": "1"}))
    blobs = fake.repository(REPO).blobs
    return {
        entry["path"]: (entry["mode"], blobs[entry["sha"]].decode())
        for entry in tree["tree"]
        if entry["type"] == "blob"
    }


def _commit(fake: FakeGitHub, sha: str) -> Any:
    return fake.repository(REPO).commits[sha]


def _written_paths(fake: FakeGitHub) -> list[str]:
    return [call.path.removeprefix(f"/repos/{REPO}/") for call in fake.writes()]


def _interrupted(fake: FakeGitHub, **kwargs: Any) -> None:
    """A run that made the branch, then stopped before opening the pull request."""

    fake.fail("POST", PULLS, status=403, body={"message": "Resource not accessible"})
    with pytest.raises(github.GitHubPermissionDenied):
        _open(fake, **kwargs)
    assert not fake.repository(REPO).pulls


def test_a_pull_request_is_opened_from_one_new_commit(fakes: Fakes) -> None:
    fake = fakes(BOT)
    head, _ = _base(fake)
    opened = _open(fake)
    [pull] = fake.repository(REPO).pulls
    assert opened == github.WrittenOnce(
        github.WriteOutcome.CREATED,
        pull.id,
        f"https://github.com/{REPO}/pull/{pull.number}",
        number=pull.number,
        state=github.PullState.OPEN,
        draft=False,
    )
    assert (pull.title, pull.body, pull.head_ref, pull.base) == ("Fix it", "Why.", BRANCH, "main")
    assert _files(fake, BRANCH) == {
        "README.md": ("100644", "new\n"),
        "bin/check.sh": ("100755", "#!/bin/sh\nexit 0\n"),
    }
    commit = _commit(fake, _head(fake, BRANCH))
    assert (commit.parents, commit.message) == ([head], "Fix it")
    assert _written_paths(fake) == ["git/trees", "git/commits", "git/refs", "pulls"]
    assert _head(fake, "main") == head


def test_a_pull_request_takes_its_parent_and_message_when_given(fakes: Fakes) -> None:
    fake = fakes(BOT)
    _, older = _base(fake)
    opened = _open(fake, files={"notes.txt": "hi\n"}, modes={}, parent=older, message="m")
    assert opened.outcome is github.WriteOutcome.CREATED
    commit = _commit(fake, _head(fake, BRANCH))
    assert (commit.parents, commit.message) == ([older], "m")
    assert _files(fake, BRANCH) == {"notes.txt": ("100644", "hi\n")}
    # Only the parent's head is read: the base's isn't.
    assert not any(call.path.endswith("git/ref/heads/main") for call in fake.requests)


@pytest.mark.parametrize(
    ("settings", "state"),
    [
        ({"state": "open"}, github.PullState.OPEN),
        ({"state": "closed"}, github.PullState.CLOSED),
        (
            {"state": "closed", "merged": True, "merged_at": datetime(2026, 11, 1, tzinfo=UTC)},
            github.PullState.MERGED,
        ),
    ],
)
def test_the_branchs_pull_request_is_found_in_any_state_and_never_reopened(
    fakes: Fakes, settings: dict[str, Any], state: github.PullState
) -> None:
    fake = fakes(BOT)
    _base(fake)
    fake.add_pull(REPO, 40, head_ref="other", author=BOT)
    fake.add_pull(REPO, 42, head_ref=BRANCH, head_repository="mallory/widgets")
    pull = fake.add_pull(REPO, 41, head_ref=BRANCH, author=BOT, **settings)
    found = _open(fake)
    assert (found.outcome, found.number, found.state) == (github.WriteOutcome.FOUND, 41, state)
    assert (found.id, found.duplicates) == (pull.id, ())
    assert fake.writes() == []
    [lookup] = [call for call in fake.requests if call.path == PULLS]
    assert lookup.query == {"head": f"acme:{BRANCH}", "state": "all", "per_page": "100"}


def test_the_open_pull_request_else_the_newest_is_found_and_the_rest_reported(
    fakes: Fakes,
) -> None:
    fake = fakes(BOT)
    _base(fake)
    for number, state in ((50, "closed"), (51, "open"), (52, "closed")):
        fake.add_pull(REPO, number, head_ref=BRANCH, state=state)
    found = _open(fake)
    assert (found.outcome, found.number, found.duplicates) == (
        github.WriteOutcome.FOUND,
        51,
        (52, 50),
    )
    fake.repository(REPO).issues[51].state = "closed"
    newest = _open(fake)
    assert (newest.number, newest.state, newest.duplicates) == (
        52,
        github.PullState.CLOSED,
        (51, 50),
    )
    assert fake.writes() == []


def test_a_change_already_in_the_parent_writes_nothing(fakes: Fakes) -> None:
    fake = fakes(BOT)
    _base(fake)
    unchanged = _open(fake, files={"README.md": "old\n"}, modes={})
    assert unchanged == github.WrittenOnce(github.WriteOutcome.UNCHANGED, None, None)
    assert _written_paths(fake) == ["git/trees"]
    assert BRANCH not in fake.repository(REPO).branches
    assert not fake.repository(REPO).pulls


def test_a_branch_an_interrupted_run_left_is_opened_as_it_is(fakes: Fakes) -> None:
    fake = fakes(BOT)
    _base(fake)
    _interrupted(fake)
    left = _head(fake, BRANCH)
    opened = _open(fake)
    assert opened.outcome is github.WriteOutcome.CREATED
    [pull] = fake.repository(REPO).pulls
    assert (pull.head_ref, _head(fake, BRANCH)) == (BRANCH, left)
    assert not any(call.method == "PATCH" for call in fake.requests)


def test_a_branch_left_on_an_older_parent_is_opened_as_it_is(fakes: Fakes) -> None:
    fake = fakes(BOT)
    head, _ = _base(fake)
    _interrupted(fake)
    left = _head(fake, BRANCH)
    fake.add_commit(REPO, branch="main")
    assert _head(fake, "main") != head
    opened = _open(fake)
    assert opened.outcome is github.WriteOutcome.CREATED
    assert _head(fake, BRANCH) == left
    assert _commit(fake, left).parents == [head]


def _foreign_branch(fake: FakeGitHub, on: str) -> str:
    fake.add_branch(REPO, BRANCH, [on])
    sha = fake.add_commit(REPO, branch=BRANCH).sha
    fake.set_file(REPO, "README.md", b"someone else's\n", ref=BRANCH)
    return sha


def test_a_branch_with_other_changes_raises_and_opens_nothing(fakes: Fakes) -> None:
    fake = fakes(BOT)
    head, _ = _base(fake)
    foreign = _foreign_branch(fake, head)
    with pytest.raises(github.GitHubConflict, match="other changes and no pull request"):
        _open(fake)
    assert not fake.repository(REPO).pulls
    assert _head(fake, BRANCH) == foreign


def test_a_branch_whose_parent_lacks_a_deleted_path_raises(fakes: Fakes) -> None:
    fake = fakes(BOT)
    _, older = _base(fake)
    # ``older`` has no old.cfg, so putting the deletion on it is refused (BadObjectState).
    _foreign_branch(fake, older)
    with pytest.raises(github.GitHubConflict, match="other changes"):
        _open(fake)
    assert not fake.repository(REPO).pulls


@pytest.mark.parametrize("same", [True, False])
def test_a_rival_that_made_the_branch_first_is_opened_only_with_the_same_files(
    fakes: Fakes, same: bool
) -> None:
    fake = fakes(BOT)
    head, _ = _base(fake)
    rival: list[str] = []

    def rival_first(call: Call, groups: Any) -> ConnectionResponse:
        ours = _commit(fake, call.json()["sha"])
        tree = ours.tree if same else _commit(fake, head).tree
        rival.append(fake.add_commit(REPO, parents=[head], tree=tree).sha)
        fake.add_branch(REPO, BRANCH, rival)
        return reply(422, {"message": "Reference already exists"})

    fake.route("POST", r"git/refs$", rival_first)
    if not same:
        with pytest.raises(github.GitHubConflict, match="other changes"):
            _open(fake)
        assert not fake.repository(REPO).pulls
        return
    opened = _open(fake)
    [pull] = fake.repository(REPO).pulls
    assert (opened.outcome, opened.number) == (github.WriteOutcome.CREATED, pull.number)
    assert _head(fake, BRANCH) == rival[0]


@pytest.mark.parametrize(("base", "state"), [("release", "open"), ("main", "closed")])
def test_a_rival_that_won_the_branch_and_opened_into_any_base_is_found(
    fakes: Fakes, base: str, state: str
) -> None:
    fake = fakes(BOT)
    head, _ = _base(fake)
    fake.add_branch(REPO, "release", [head])
    rival: list[int] = []

    def rival_first(call: Call, groups: Any) -> ConnectionResponse:
        # GitHub refuses only an open pull request for the same head and base, so ours
        # would be opened beside this one.
        fake.add_branch(REPO, BRANCH, [call.json()["sha"]])
        rival.append(fake.add_pull(REPO, head_ref=BRANCH, base=base, state=state).number)
        return reply(422, {"message": "Reference already exists"})

    fake.route("POST", r"git/refs$", rival_first)
    found = _open(fake)
    assert (found.outcome, found.number) == (github.WriteOutcome.FOUND, rival[0])
    assert [pull.number for pull in fake.repository(REPO).pulls] == rival
    assert "pulls" not in _written_paths(fake)


def test_a_rival_that_opened_the_pull_request_first_is_found(
    fakes: Fakes, waits: list[float]
) -> None:
    fake = fakes(BOT)
    _base(fake)
    rival: list[int] = []

    def rival_first(call: Call, groups: Any) -> ConnectionResponse:
        rival.append(fake.add_pull(REPO, head_ref=BRANCH, author="someone").number)
        errors = [{"resource": "PullRequest", "code": "custom", "message": "already exists"}]
        return reply(422, {"message": "Validation Failed", "errors": errors})

    fake.route("POST", r"pulls$", rival_first)
    found = _open(fake)
    assert (found.outcome, found.number) == (github.WriteOutcome.FOUND, rival[0])
    assert _written_paths(fake).count("pulls") == 1
    assert waits == [1.0]


def test_a_pull_request_refused_and_never_found_raises_the_refusal(
    fakes: Fakes, waits: list[float]
) -> None:
    fake = fakes(BOT)
    _base(fake)
    fake.fail("POST", PULLS, status=422, body={"message": "Validation Failed"})
    with pytest.raises(github.GitHubConflict):
        _open(fake)
    assert sum(waits) == 20.0
    assert _written_paths(fake).count("pulls") == 1


def test_a_branch_whose_answer_was_lost_is_read_back_not_created_again(fakes: Fakes) -> None:
    fake = fakes(BOT)
    _base(fake)

    def landed_then_lost(call: Call, groups: Any) -> ConnectionResponse:
        fake.add_branch(REPO, BRANCH, [call.json()["sha"]])
        return reply(502, {"message": "Server Error"})

    fake.route("POST", r"git/refs$", landed_then_lost)
    opened = _open(fake)
    assert opened.outcome is github.WriteOutcome.CREATED
    assert _written_paths(fake) == ["git/trees", "git/commits", "git/refs", "pulls"]


def test_a_branch_lost_before_it_landed_raises_without_resending(fakes: Fakes) -> None:
    fake = fakes(BOT)
    _base(fake)
    fake.fail("POST", f"{GIT}/refs", status=502)
    with pytest.raises(github.GitHubUnavailable) as raised:
        _open(fake)
    assert raised.value.ambiguous is True
    assert _written_paths(fake) == ["git/trees", "git/commits", "git/refs"]
    assert BRANCH not in fake.repository(REPO).branches


def test_a_pull_request_whose_answer_was_lost_is_looked_up_not_resent(
    fakes: Fakes, waits: list[float]
) -> None:
    fake = fakes(BOT)
    _base(fake)

    def landed_then_lost(call: Call, groups: Any) -> ConnectionResponse:
        document = call.json()
        fake.add_pull(REPO, head_ref=document["head"], base=document["base"], author=BOT)
        return reply(502, {"message": "Server Error"})

    fake.route("POST", r"pulls$", landed_then_lost)
    opened = _open(fake)
    [pull] = fake.repository(REPO).pulls
    assert (opened.outcome, opened.number) == (github.WriteOutcome.CREATED, pull.number)
    assert _written_paths(fake).count("pulls") == 1
    assert waits == [1.0]


def test_a_read_only_client_looks_up_then_refuses_the_first_write(fakes: Fakes) -> None:
    fake = fakes(BOT)
    _base(fake)
    gh = fake.client(read_retries=0).read_only_view()
    refused = _open(fake, gh=gh)
    assert refused == github.WrittenOnce(github.WriteOutcome.REFUSED, None, None)
    assert fake.writes() == []
    assert gh.refused == (github.RefusedWrite("POST", f"{GIT}/trees", REPO),)
    fake.add_pull(REPO, 60, head_ref=BRANCH)
    assert _open(fake, gh=gh).outcome is github.WriteOutcome.FOUND


def test_the_writes_ask_for_contents_and_pull_requests_only(fakes: Fakes) -> None:
    fake = fakes(BOT)
    _base(fake)
    _open(fake)
    assert {call.method: call.permissions for call in fake.requests if not call.write} == {
        "GET": None
    }
    assert [call.permissions for call in fake.writes()] == [NARROWED] * 4
    # A client narrowed already, such as for workflow files, is used as it is.
    wider = fakes(BOT)
    _base(wider)
    workflows = {**NARROWED, "workflows": "write"}
    gh = wider.client(read_retries=0).with_permissions(workflows)
    _open(wider, gh=gh, files={".github/workflows/ci.yml": "on: push\n"}, modes={})
    assert [call.permissions for call in wider.writes()] == [workflows] * 4


def test_a_pull_request_lookup_fails_closed_at_its_page_limit(fakes: Fakes) -> None:
    fake = fakes(BOT, page_size=1)
    _base(fake)
    for _ in range(github.DEFAULT_MAX_PAGES + 1):
        fake.add_pull(REPO, head_ref=BRANCH, state="closed")
    with pytest.raises(github.GitHubLookupIncomplete, match="page limit"):
        _open(fake)
    assert fake.writes() == []


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        ({"files": {}}, "at least one path"),
        ({"modes": {"old.cfg": "100755"}}, "only to text files"),
        ({"modes": {"missing.sh": "100755"}}, "only to text files"),
        ({"modes": {"README.md": "040000"}}, "mode is one of"),
        ({"leftover": "force"}, "leftover is one of"),
        ({"branch": "main"}, "another than its base"),
        ({"branch": " "}, "branch and base"),
        ({"base": ""}, "branch and base"),
        ({"title": " "}, "title"),
    ],
)
def test_a_pull_request_that_cant_be_made_is_refused_before_any_call(
    fakes: Fakes, settings: dict[str, Any], message: str
) -> None:
    fake = fakes(BOT)
    branch = settings.pop("branch", BRANCH)
    base = settings.pop("base", "main")
    title = settings.pop("title", "t")
    settings.setdefault("files", FIX)
    with pytest.raises(ValueError, match=message):
        run(
            github.open_pull_request_once(
                fake.client(), REPO, branch=branch, base=base, title=title, body="", **settings
            )
        )
    assert fake.requests == []


def test_deleting_a_path_the_parent_lacks_raises_and_opens_nothing(fakes: Fakes) -> None:
    fake = fakes(BOT)
    _base(fake)
    with pytest.raises(github.GitHubConflict):
        _open(fake, files={"missing.cfg": None}, modes={})
    assert _written_paths(fake) == ["git/trees"]
    assert BRANCH not in fake.repository(REPO).branches


def test_one_clients_concurrent_calls_open_one_pull_request(fakes: Fakes) -> None:
    fake = fakes(BOT)
    _base(fake)
    gh = fake.client(read_retries=0)

    async def both() -> list[Any]:
        calls = [
            github.open_pull_request_once(
                gh, REPO, branch=BRANCH, base="main", title="Fix it", body="Why.", files=FIX
            )
            for _ in range(2)
        ]
        return list(await asyncio.gather(*calls))

    first, second = run(both())
    [pull] = fake.repository(REPO).pulls
    assert (first.outcome, second.outcome) == (
        github.WriteOutcome.CREATED,
        github.WriteOutcome.FOUND,
    )
    assert first.number == second.number == pull.number


def test_a_draft_is_opened_as_one_and_found_as_one(fakes: Fakes) -> None:
    fake = fakes(BOT)
    _base(fake)
    opened = _open(fake, draft=True)
    [pull] = fake.repository(REPO).pulls
    assert (opened.outcome, opened.draft, pull.draft) == (github.WriteOutcome.CREATED, True, True)
    [sent] = [call for call in fake.writes() if call.path == PULLS]
    assert sent.json()["draft"] is True
    found = _open(fake)
    assert (found.outcome, found.draft) == (github.WriteOutcome.FOUND, True)
    # Without draft the request names none, as before.
    other = fakes(BOT)
    _base(other)
    _open(other)
    [plain] = [call for call in other.writes() if call.path == PULLS]
    assert "draft" not in plain.json()


def _with_modes(fake: FakeGitHub, files: dict[str, tuple[str, str]]) -> str:
    """A commit on ``main`` adding ``files``, each with its mode, through the Git Data API."""

    gh = fake.client()
    head = _head(fake, "main")
    based = run(gh.get(f"{GIT}/commits/{head}"))["tree"]["sha"]
    entries = [
        {"path": path, "mode": mode, "type": "blob", "content": text}
        for path, (mode, text) in files.items()
    ]
    tree = run(gh.post(f"{GIT}/trees", json={"base_tree": based, "tree": entries}))["sha"]
    return fake.add_commit(REPO, branch="main", tree=tree).sha


@pytest.mark.parametrize("keep", [True, False])
def test_keep_modes_keeps_each_replaced_files_mode(fakes: Fakes, keep: bool) -> None:
    fake = fakes(BOT)
    _base(fake)
    _with_modes(
        fake,
        {
            "bin/check.sh": ("100755", "#!/bin/sh\n"),
            "tools/deep/run.sh": ("100755", "#!/bin/sh\n"),
            "latest": ("120000", "v1"),
        },
    )
    files = {"bin/check.sh": "a\n", "tools/deep/run.sh": "b\n", "latest": "v2", "new.txt": "c\n"}
    _open(fake, files=files, modes={}, keep_modes=keep)
    reads = [call for call in fake.requests if "/git/trees/" in call.path]
    # Read one directory at a time along the paths (the top, bin, tools, tools/deep), never
    # the whole tree.
    assert len(reads) == (4 if keep else 0)
    assert all(not call.query or "recursive" not in call.query for call in reads)
    kept = {path: mode for path, (mode, _) in _files(fake, BRANCH).items() if path in files}
    if keep:
        assert kept == {
            "bin/check.sh": "100755",
            "tools/deep/run.sh": "100755",
            "latest": "120000",
            "new.txt": "100644",
        }
    else:
        assert set(kept.values()) == {"100644"}


def test_modes_name_an_executable_or_a_symlink(fakes: Fakes) -> None:
    fake = fakes(BOT)
    _base(fake)
    _with_modes(fake, {"run.sh": ("100755", "#!/bin/sh\n")})
    files = {"run.sh": "a\n", "current": "releases/2"}
    _open(fake, files=files, modes={"run.sh": "100644", "current": "120000"}, keep_modes=True)
    found = _files(fake, BRANCH)
    assert (found["run.sh"][0], found["current"]) == ("100644", ("120000", "releases/2"))


def _left_by(fake: FakeGitHub, on: str, login: str | None) -> str:
    """A branch an earlier run (``login``'s, or someone with no account's) left on ``on``, with
    another README than ``FIX``'s."""

    fake.add_branch(REPO, BRANCH, [on])
    sha = fake.add_commit(
        REPO, branch=BRANCH, author_login=login, committer_login=login, message="earlier"
    ).sha
    fake.set_file(REPO, "README.md", b"an earlier revision\n", ref=BRANCH)
    fake.set_file(REPO, "earlier.txt", b"kept by continue\n", ref=BRANCH)
    return sha


def test_continue_puts_the_files_on_the_branch_it_finds(fakes: Fakes) -> None:
    fake = fakes(BOT)
    head, _ = _base(fake)
    left = _left_by(fake, head, None)
    opened = _open(fake, leftover="continue")
    assert opened.outcome is github.WriteOutcome.CREATED
    moved = _head(fake, BRANCH)
    assert _commit(fake, moved).parents == [left]
    found = _files(fake, BRANCH)
    assert (found["README.md"], found["earlier.txt"]) == (
        ("100644", "new\n"),
        ("100644", "kept by continue\n"),
    )
    assert "old.cfg" not in found
    [move] = [call for call in fake.writes() if call.method == "PATCH"]
    assert "force" not in move.json()


def test_continue_after_a_stop_before_the_pull_request_opens_writes_no_second_commit(
    fakes: Fakes,
) -> None:
    fake = fakes(BOT)
    head, _ = _base(fake)
    _left_by(fake, head, None)
    _interrupted(fake, leftover="continue")
    moved = _head(fake, BRANCH)
    opened = _open(fake, leftover="continue")
    assert (opened.outcome, _head(fake, BRANCH)) == (github.WriteOutcome.CREATED, moved)
    assert fake.repository(REPO).pulls[0].head_ref == BRANCH


@pytest.mark.parametrize(
    ("login", "message"),
    [("octocat", "has commits by octocat"), (None, r"octocat \(no account\)")],
)
def test_reset_never_moves_a_branch_with_anyone_elses_commits(
    fakes: Fakes, login: str | None, message: str
) -> None:
    fake = fakes(BOT)
    head, _ = _base(fake)
    left = _left_by(fake, head, login)
    with pytest.raises(github.GitHubConflict, match=message):
        _open(fake, leftover="reset")
    assert not fake.repository(REPO).pulls
    assert not any(call.method == "PATCH" for call in fake.requests)
    assert _head(fake, BRANCH) == left


@pytest.mark.parametrize("base_moved", [False, True])
def test_reset_gives_an_own_branch_the_files_on_the_parent_by_a_fast_forward(
    fakes: Fakes, base_moved: bool
) -> None:
    fake = fakes(BOT)
    head, _ = _base(fake)
    left = _left_by(fake, head, BOT)
    if base_moved:
        head = fake.add_commit(REPO, branch="main").sha
        fake.set_file(REPO, "later.txt", b"on main\n", ref="main")
    opened = _open(fake, leftover="reset")
    assert opened.outcome is github.WriteOutcome.CREATED
    reset = _commit(fake, _head(fake, BRANCH))
    assert reset.parents == ([left, head] if base_moved else [left])
    wanted = {
        "README.md": ("100644", "new\n"),
        "bin/check.sh": ("100755", "#!/bin/sh\nexit 0\n"),
        **({"later.txt": ("100644", "on main\n")} if base_moved else {}),
    }
    assert _files(fake, BRANCH) == wanted
    [move] = [call for call in fake.writes() if call.method == "PATCH"]
    assert "force" not in move.json()


def test_reset_after_a_stop_before_the_pull_request_opens_writes_no_second_commit(
    fakes: Fakes,
) -> None:
    fake = fakes(BOT)
    head, _ = _base(fake)
    _left_by(fake, head, BOT)
    _interrupted(fake, leftover="reset")
    moved = _head(fake, BRANCH)
    rerun = _open(fake, leftover="reset")
    assert (rerun.outcome, _head(fake, BRANCH)) == (github.WriteOutcome.CREATED, moved)


def test_reset_puts_the_parent_under_a_branch_that_has_the_tree_but_not_the_parent(
    fakes: Fakes,
) -> None:
    fake = fakes(BOT)
    head, older = _base(fake)
    gh = fake.client()
    # Our earlier commit holds the wanted tree, but on ``older``, which lacks old.cfg.
    wanted = run(gh.get(f"{GIT}/commits/{head}"))["tree"]["sha"]
    entries = [
        {"path": "README.md", "mode": "100644", "type": "blob", "content": "new\n"},
        {"path": "bin/check.sh", "mode": "100755", "type": "blob", "content": FIX["bin/check.sh"]},
        {"path": "old.cfg", "mode": "100644", "type": "blob", "sha": None},
    ]
    tree = run(gh.post(f"{GIT}/trees", json={"base_tree": wanted, "tree": entries}))["sha"]
    left = fake.add_commit(
        REPO, parents=[older], tree=tree, author_login=BOT, committer_login=BOT
    ).sha
    fake.add_branch(REPO, BRANCH, [left])
    opened = _open(fake, leftover="reset")
    assert opened.outcome is github.WriteOutcome.CREATED
    reset = _commit(fake, _head(fake, BRANCH))
    assert (reset.parents, reset.tree) == ([left, head], tree)


def test_continue_counts_a_path_the_head_lacks_as_deleted(fakes: Fakes) -> None:
    fake = fakes(BOT)
    _base(fake)
    _interrupted(fake)
    left = _head(fake, BRANCH)
    # The branch has deleted old.cfg already; this run changes the README again.
    opened = _open(fake, files={**FIX, "README.md": "newer\n"}, leftover="continue")
    assert opened.outcome is github.WriteOutcome.CREATED
    assert _commit(fake, _head(fake, BRANCH)).parents == [left]
    found = _files(fake, BRANCH)
    assert (found["README.md"], "old.cfg" in found) == (("100644", "newer\n"), False)


@pytest.mark.parametrize("same", [True, False])
def test_a_branch_moved_while_it_was_reset_is_opened_only_with_the_same_tree(
    fakes: Fakes, same: bool
) -> None:
    fake = fakes(BOT)
    head, _ = _base(fake)
    left = _left_by(fake, head, BOT)

    def moved_first(call: Call, groups: Any) -> ConnectionResponse:
        ours = _commit(fake, call.json()["sha"])
        tree = ours.tree if same else _commit(fake, head).tree
        fake.add_commit(REPO, branch=BRANCH, parents=[left], tree=tree)
        return reply(422, {"message": "Update is not a fast forward"})

    fake.route("PATCH", r"git/refs/heads/(.+)", moved_first)
    if not same:
        with pytest.raises(github.GitHubConflict, match="moved while it was being written"):
            _open(fake, leftover="reset")
        assert not fake.repository(REPO).pulls
        return
    opened = _open(fake, leftover="reset")
    assert opened.outcome is github.WriteOutcome.CREATED


# A review, and a reply in its thread, once.

PULL = 8
REVIEWS = f"/repos/{REPO}/pulls/{PULL}/reviews"
REVIEW_COMMENTS = f"/repos/{REPO}/pulls/{PULL}/comments"
#: Two hunks: the new file's lines 1-4 and 21-23.
PATCH = "@@ -1,3 +1,4 @@\n a\n+b\n c\n d\n@@ -20,2 +21,3 @@\n x\n+y\n z\n"
NOTE = {"path": "app.py", "line": 2, "body": "Why b?"}


def _pulled(fakes: Fakes, login: str = COURIER, **settings: Any) -> FakeGitHub:
    fake = fakes(login, **settings)
    fake.add_pull(REPO, PULL, files=[ChangedFile("app.py", patch=PATCH)])
    return fake


def _pull_of(fake: FakeGitHub) -> Any:
    return fake.repository(REPO).issues[PULL]


def _head_of(fake: FakeGitHub) -> str:
    return _pull_of(fake).head_sha


def _review_once(fake: FakeGitHub, key: str = "reviewer/abc", **kwargs: Any) -> Any:
    gh = kwargs.pop("gh", None) or fake.client(read_retries=0)
    kwargs.setdefault("login", COURIER)
    kwargs.setdefault("commit_id", _head_of(fake))
    kwargs.setdefault("event", "COMMENT")
    kwargs.setdefault("body", "One note.")
    kwargs.setdefault("comments", [NOTE])
    return run(github.review_once(gh, REPO, PULL, marker=github.Marker(key), **kwargs))


def _reviews(fake: FakeGitHub) -> list[Any]:
    return _pull_of(fake).reviews


def _marked_review(fake: FakeGitHub, key: str, author: str = COURIER, **settings: Any) -> Any:
    body = github.with_marker("Earlier.", github.Marker(key))
    return fake.add_review(REPO, PULL, author, body=body, **settings)


def _thread(fake: FakeGitHub, body: str = "Why b?") -> Any:
    return fake.add_review_thread(REPO, PULL, "app.py", body, line=2)


def _reply_once(fake: FakeGitHub, comment_id: int, key: str = "bot/reply/abc", **kwargs: Any):
    gh = kwargs.pop("gh", None) or fake.client(read_retries=0)
    body = kwargs.pop("body", "Fixed in abc.")
    kwargs.setdefault("login", COURIER)
    return run(github.reply_once(gh, REPO, PULL, comment_id, body, github.Marker(key), **kwargs))


def _replies(thread: Any) -> list[Any]:
    return thread.comments[1:]


def _posts(fake: FakeGitHub, path: str) -> int:
    return sum(call.path == path for call in fake.writes())


def test_a_review_is_submitted_once_with_its_comments_and_found_after(fakes: Fakes) -> None:
    fake = _pulled(fakes)
    written = _review_once(fake)
    [review] = _reviews(fake)
    [thread] = _pull_of(fake).review_threads

    assert (written.outcome, written.id) == (github.WriteOutcome.CREATED, review.id)
    assert written.url is not None and written.url.endswith(f"#pullrequestreview-{review.id}")
    assert github.marker_of(review.body) == github.Marker("reviewer/abc")
    assert (thread.line, thread.comments[0].body, thread.comments[0].review_id) == (
        2,
        "Why b?",
        review.id,
    )
    again = _review_once(fake, body="Another text.", comments=[])
    assert (again.outcome, again.id, again.duplicates) == (github.WriteOutcome.FOUND, review.id, ())
    assert _posts(fake, REVIEWS) == 1


def test_raced_reviews_converge_on_the_earliest_and_report_the_rest(fakes: Fakes) -> None:
    fake = _pulled(fakes)
    first = _marked_review(fake, "reviewer/abc")
    second = _marked_review(fake, "reviewer/abc", state="APPROVED")
    written = _review_once(fake)

    assert (written.outcome, written.id, written.duplicates) == (
        github.WriteOutcome.FOUND,
        first.id,
        (second.id,),
    )
    assert fake.writes() == []


def test_a_lagging_listing_finds_the_review_by_known_or_by_this_clients_memory(
    fakes: Fakes,
) -> None:
    fake = _pulled(fakes, listing_lag=timedelta(seconds=30))
    gh = fake.client(read_retries=0)
    created = _review_once(fake, gh=gh)

    assert _review_once(fake, gh=gh).outcome is github.WriteOutcome.FOUND
    found = _review_once(fake, known=created.id)
    assert (found.outcome, found.id) == (github.WriteOutcome.FOUND, created.id)
    assert _posts(fake, REVIEWS) == 1
    # The documented limit: a new process that kept no id, within the lag, submits again.
    assert _review_once(fake).outcome is github.WriteOutcome.CREATED
    assert len(_reviews(fake)) == 2


def test_a_review_whose_answer_was_lost_is_looked_up_not_resent(
    fakes: Fakes, waits: list[float]
) -> None:
    fake = _pulled(fakes, listing_lag=timedelta(seconds=2))
    fake.fail("POST", REVIEWS, status=502, lands=True)
    written = _review_once(fake)

    [review] = _reviews(fake)
    assert (written.outcome, written.id) == (github.WriteOutcome.CREATED, review.id)
    assert _posts(fake, REVIEWS) == 1
    assert waits == [1.0, 2.0]


def test_a_lost_review_listed_late_raises_and_a_retry_after_the_lag_finds_it(
    fakes: Fakes, waits: list[float], now: list[datetime]
) -> None:
    fake = _pulled(fakes, listing_lag=timedelta(seconds=40))
    fake.fail("POST", REVIEWS, status=502, lands=True)
    with pytest.raises(github.GitHubUnavailable) as raised:
        _review_once(fake)
    assert raised.value.ambiguous is True
    assert sum(waits) == 20.0
    assert len(_reviews(fake)) == 1
    # Retried at once from a new process, it can't see the first yet: the documented limit,
    # and why the docs say to retry after about a minute.
    assert _review_once(fake).outcome is github.WriteOutcome.CREATED
    now[0] += timedelta(minutes=1)
    later = _review_once(fake)
    first, second = _reviews(fake)
    assert (later.outcome, later.id, later.duplicates) == (
        github.WriteOutcome.FOUND,
        first.id,
        (second.id,),
    )


def test_a_lost_review_that_didnt_land_raises_and_a_retry_submits_one(fakes: Fakes) -> None:
    fake = _pulled(fakes)
    fake.fail("POST", REVIEWS, status=502)
    with pytest.raises(github.GitHubUnavailable):
        _review_once(fake)
    assert _reviews(fake) == []
    assert _review_once(fake).outcome is github.WriteOutcome.CREATED
    assert len(_reviews(fake)) == 1
    assert _posts(fake, REVIEWS) == 2


@pytest.fixture
def first_look_unavailable(
    monkeypatch: pytest.MonkeyPatch, waits: list[float], now: list[datetime]
) -> Callable[[FakeGitHub], None]:
    """Arms a fake so that the first look after a lost answer finds GitHub unavailable (503)."""

    def arm(fake: FakeGitHub) -> None:
        armed = [fake]

        async def record(seconds: float) -> None:
            waits.append(seconds)
            now[0] += timedelta(seconds=seconds)
            if armed:
                armed.pop().fail("GET", "*", status=503)

        monkeypatch.setattr(markers_module, "_sleep", record)

    return arm


def test_a_lost_review_is_still_found_when_a_look_finds_github_unavailable(
    fakes: Fakes, waits: list[float], first_look_unavailable: Callable[[FakeGitHub], None]
) -> None:
    fake = _pulled(fakes)
    first_look_unavailable(fake)
    fake.fail("POST", REVIEWS, status=502, lands=True)
    written = _review_once(fake)

    assert (written.outcome, written.id) == (github.WriteOutcome.CREATED, _reviews(fake)[0].id)
    assert waits == [1.0, 2.0]
    assert _posts(fake, REVIEWS) == 1


def test_each_write_once_helper_looks_on_after_a_look_finds_github_unavailable(
    fakes: Fakes, waits: list[float], first_look_unavailable: Callable[[FakeGitHub], None]
) -> None:
    comment = fakes()
    first_look_unavailable(comment)
    comment.fail("POST", COMMENTS, status=502, lands=True)
    assert _comment_once(comment).outcome is github.WriteOutcome.CREATED
    assert waits == [1.0, 2.0]

    issue = fakes(BOT)
    first_look_unavailable(issue)
    issue.fail("POST", ISSUES, status=502, lands=True)
    assert _file(issue).outcome is github.WriteOutcome.CREATED
    assert len(_filed(issue)) == 1

    kept = fakes(BOT)
    first_look_unavailable(kept)
    kept.fail("POST", ISSUES, status=502, lands=True)
    marker = github.Marker("bot/report")
    written = run(
        github.keep_issue_current(
            kept.client(read_retries=0),
            REPO,
            "Report",
            "All green.",
            marker,
            login=BOT,
            closed="leave",
        )
    )
    assert written.outcome is github.WriteOutcome.CREATED
    assert len(_filed(kept)) == 1

    opened = fakes(BOT)
    _base(opened)
    first_look_unavailable(opened)
    opened.fail("POST", PULLS, status=502, lands=True)
    assert _open(opened).outcome is github.WriteOutcome.CREATED
    assert len(opened.repository(REPO).pulls) == 1

    waits.clear()
    replied = _pulled(fakes)
    root = _thread(replied).comments[0]
    first_look_unavailable(replied)
    replied.fail("POST", f"{REVIEW_COMMENTS}/{root.id}/replies", status=502, lands=True)
    assert _reply_once(replied, root.id).outcome is github.WriteOutcome.CREATED
    assert waits == [1.0, 2.0]


@pytest.fixture
def first_look_rate_limited(
    monkeypatch: pytest.MonkeyPatch, waits: list[float], now: list[datetime]
) -> Callable[[FakeGitHub, int], None]:
    """Arms a fake so that the first look after a lost answer hits a secondary rate limit of
    ``retry_after`` seconds."""

    def arm(fake: FakeGitHub, retry_after: int) -> None:
        armed = [fake]

        async def record(seconds: float) -> None:
            waits.append(seconds)
            now[0] += timedelta(seconds=seconds)
            if armed:
                armed.pop().rate_limit("GET", "*", retry_after=retry_after, secondary=True)

        monkeypatch.setattr(markers_module, "_sleep", record)

    return arm


def test_a_rate_limited_look_waits_out_githubs_wait_before_the_next(
    fakes: Fakes, waits: list[float], first_look_rate_limited: Callable[[FakeGitHub, int], None]
) -> None:
    fake = _pulled(fakes, listing_lag=timedelta(seconds=2))
    first_look_rate_limited(fake, 3)
    fake.fail("POST", REVIEWS, status=502, lands=True)
    gh = fake.client(read_retries=0, max_rate_limit_wait_seconds=0)
    written = _review_once(fake, gh=gh)

    assert (written.outcome, written.id) == (github.WriteOutcome.CREATED, _reviews(fake)[0].id)
    # Limited at 1 second for 3, the next look is at 4, not at 3.
    assert waits == [1.0, 3.0]
    assert _posts(fake, REVIEWS) == 1


def test_a_rate_limit_past_the_lookup_sends_nothing_more_and_raises_the_lost_write(
    fakes: Fakes, waits: list[float], first_look_rate_limited: Callable[[FakeGitHub, int], None]
) -> None:
    fake = _pulled(fakes)
    first_look_rate_limited(fake, 120)
    fake.fail("POST", REVIEWS, status=502, lands=True)
    with pytest.raises(github.GitHubUnavailable) as raised:
        _review_once(fake)

    assert raised.value.ambiguous is True
    assert isinstance(raised.value.__cause__, github.GitHubRateLimited)
    assert any("120 seconds" in note for note in raised.value.__notes__)
    assert waits == [1.0]
    calls = [(call.method, call.path) for call in fake.requests]
    assert calls[calls.index(("POST", REVIEWS)) + 1 :] == [("GET", REVIEWS)]


def test_an_empty_review_is_refused_before_any_call(fakes: Fakes) -> None:
    fake = _pulled(fakes)
    for event in ("COMMENT", "REQUEST_CHANGES"):
        with pytest.raises(ValueError, match="has a body or comments"):
            _review_once(fake, event=event, body="  ", comments=[])
    assert fake.requests == []


@pytest.mark.parametrize(
    ("asked", "match"),
    [
        ({"event": "PENDING"}, "event is one of"),
        ({"comments": [{"path": "app.py", "position": 3, "body": "x"}]}, "not position"),
        ({"commit_id": " "}, "commit_id"),
    ],
)
def test_a_review_that_cant_be_submitted_is_refused_before_any_call(
    fakes: Fakes, asked: dict[str, Any], match: str
) -> None:
    fake = _pulled(fakes)
    with pytest.raises(ValueError, match=match):
        _review_once(fake, **asked)
    assert fake.requests == []


def test_a_comment_outside_the_diff_is_refused_whole_and_the_same_key_can_fall_back(
    fakes: Fakes, waits: list[float]
) -> None:
    fake = _pulled(fakes)
    outside = {"path": "app.py", "line": 10, "body": "Not in the diff."}
    with pytest.raises(github.GitHubConflict):
        _review_once(fake, comments=[NOTE, outside])
    assert (_reviews(fake), _pull_of(fake).review_threads) == ([], [])
    assert waits == []

    fallback = _review_once(fake, body="One note.\n\napp.py:10: Not in the diff.", comments=[])
    assert fallback.outcome is github.WriteOutcome.CREATED
    assert len(_reviews(fake)) == 1


def test_a_read_only_client_finds_the_review_or_reports_the_refused_one(fakes: Fakes) -> None:
    fake = _pulled(fakes)
    view = fake.client(read_retries=0).read_only_view()
    refused = _review_once(fake, gh=view)
    assert (refused.outcome, refused.id) == (github.WriteOutcome.REFUSED, None)
    assert view.refused == (github.RefusedWrite("POST", REVIEWS, REPO),)

    created = _review_once(fake)
    found = _review_once(fake, gh=fake.client(read_retries=0).read_only_view())
    assert (found.outcome, found.id) == (github.WriteOutcome.FOUND, created.id)


def test_another_logins_review_with_the_marker_doesnt_stop_the_review(fakes: Fakes) -> None:
    fake = _pulled(fakes)
    _marked_review(fake, "reviewer/abc", author=SOMEONE)
    assert _review_once(fake).outcome is github.WriteOutcome.CREATED


def test_an_app_slot_refuses_any_login_but_its_own_before_a_review_or_reply() -> None:
    broker = _cloud_slot("github-app")
    gh = github.GitHubClient(broker.client)
    marker = github.Marker("k")
    with pytest.raises(ValueError, match=r"await gh\.login\(\)"):
        run(
            github.review_once(
                gh, REPO, PULL, marker=marker, login=BOT, commit_id="a" * 40, event="APPROVE"
            )
        )
    with pytest.raises(ValueError, match=r"await gh\.login\(\)"):
        run(github.reply_once(gh, REPO, PULL, 5, "x", marker, login="acme-courier"))
    assert broker.sent == []


def test_a_comment_and_a_review_sharing_a_key_keep_their_own_memories(fakes: Fakes) -> None:
    fake = fakes(listing_lag=timedelta(seconds=30))
    fake.add_pull(REPO, PULL, files=[ChangedFile("app.py", patch=PATCH)])
    gh = fake.client(read_retries=0)
    marker = github.Marker("bot/abc")
    comment = run(github.comment_once(gh, REPO, PULL, "Noted.", marker, login=COURIER))
    review = _review_once(fake, "bot/abc", gh=gh)

    assert review.outcome is github.WriteOutcome.CREATED
    again = run(github.comment_once(gh, REPO, PULL, "Noted.", marker, login=COURIER))
    assert (again.outcome, again.id) == (github.WriteOutcome.FOUND, comment.id)
    assert _review_once(fake, "bot/abc", gh=gh).id == review.id
    assert len(fake.writes()) == 2


def test_a_dismissed_review_is_found_and_a_pending_one_never_counts(fakes: Fakes) -> None:
    fake = _pulled(fakes)
    dismissed = _marked_review(fake, "reviewer/old", state="DISMISSED")
    assert _review_once(fake, "reviewer/old").id == dismissed.id

    pending = _marked_review(fake, "reviewer/new", state="PENDING")
    with pytest.raises(github.GitHubConflict):
        _review_once(fake, "reviewer/new")
    with pytest.raises(github.GitHubConflict):
        _review_once(fake, "reviewer/new", known=pending.id)
    assert _posts(fake, REVIEWS) == 2
    assert len(_reviews(fake)) == 2


def test_one_clients_concurrent_reviews_submit_one(fakes: Fakes) -> None:
    fake = _pulled(fakes)
    gh = fake.client(read_retries=0)
    marker = github.Marker("reviewer/abc")

    async def both() -> list[Any]:
        calls = [
            github.review_once(
                gh,
                REPO,
                PULL,
                marker=marker,
                login=COURIER,
                commit_id=_head_of(fake),
                event="COMMENT",
                body="One note.",
            )
            for _ in range(2)
        ]
        return await asyncio.gather(*calls)

    first, second = run(both())
    assert {first.outcome, second.outcome} == {
        github.WriteOutcome.CREATED,
        github.WriteOutcome.FOUND,
    }
    assert first.id == second.id
    assert _posts(fake, REVIEWS) == 1


def test_a_reviews_comments_carry_its_id_and_a_replys_empty_review_never_matches(
    fakes: Fakes,
) -> None:
    fake = _pulled(fakes)
    review = _review_once(fake)
    gh = fake.client(read_retries=0)
    [comment] = run(gh.get(REVIEW_COMMENTS))
    assert comment["pull_request_review_id"] == review.id

    replied = _reply_once(fake, comment["id"], key="reviewer/abc")
    assert replied.outcome is github.WriteOutcome.CREATED
    # The reply's own review has no body, so no marker: the review is still the one found.
    found = _review_once(fake)
    assert (found.id, found.duplicates) == (review.id, ())


def test_a_marked_review_on_a_later_page_is_found_and_a_page_limit_writes_nothing(
    fakes: Fakes,
) -> None:
    fake = _pulled(fakes, page_size=2)
    for _ in range(3):
        fake.add_review(REPO, PULL, SOMEONE, body="Looks fine.")
    marked = _marked_review(fake, "reviewer/abc")
    assert _review_once(fake).id == marked.id

    with pytest.raises(github.GitHubLookupIncomplete):
        _review_once(fake, "reviewer/other", max_pages=1)
    assert fake.writes() == []


def test_a_known_review_on_another_pull_is_skipped(fakes: Fakes) -> None:
    fake = _pulled(fakes)
    fake.add_pull(REPO, 9)
    elsewhere = fake.add_review(
        REPO, 9, COURIER, body=github.with_marker("x", github.Marker("reviewer/abc"))
    )
    written = _review_once(fake, known=elsewhere.id)
    assert written.outcome is github.WriteOutcome.CREATED


def test_a_starter_style_reviewer_posts_once_falls_back_and_survives_a_lost_answer(
    fakes: Fakes,
) -> None:
    """A reviewer that builds a new client on every run, keeps no id and keys the review on the
    commit, as an application's review tool does."""

    fake = _pulled(fakes)
    head = _head_of(fake)

    async def post_review(comments: list[dict[str, Any]]) -> dict[str, Any]:
        gh = fake.client(read_retries=0)
        try:
            written = await github.review_once(
                gh,
                REPO,
                PULL,
                marker=github.Marker(f"reviewer:{head}"),
                login=await gh.login(),
                commit_id=head,
                event="COMMENT",
                body="Review.",
                comments=comments,
            )
        except github.GitHubConflict:
            return {"refused": True}
        return {"url": written.url or ""}

    assert run(post_review([{"path": "app.py", "line": 10, "body": "Outside."}])) == {
        "refused": True
    }
    fake.fail("POST", REVIEWS, status=502, lands=True)
    posted = run(post_review([NOTE]))
    assert posted["url"].endswith(f"#pullrequestreview-{_reviews(fake)[0].id}")
    assert run(post_review([NOTE])) == posted
    assert len(_reviews(fake)) == 1


def test_a_reply_is_posted_once_to_its_thread_and_found_after(fakes: Fakes) -> None:
    fake = _pulled(fakes)
    thread = _thread(fake)
    root = thread.comments[0]
    written = _reply_once(fake, root.id)
    [reply] = _replies(thread)

    assert (written.outcome, written.id) == (github.WriteOutcome.CREATED, reply.id)
    assert written.url is not None and written.url.endswith(f"#discussion_r{reply.id}")
    assert github.marker_of(reply.body) == github.Marker("bot/reply/abc")
    assert _reply_once(fake, root.id).outcome is github.WriteOutcome.FOUND
    # Named by the reply instead of the thread's first comment, it is the same thread.
    assert _reply_once(fake, reply.id).id == reply.id
    assert _posts(fake, f"{REVIEW_COMMENTS}/{root.id}/replies") == 1


def test_a_reply_named_by_a_reply_is_posted_to_the_threads_first_comment(fakes: Fakes) -> None:
    fake = _pulled(fakes)
    thread = _thread(fake)
    other = fake.add_thread_comment(REPO, PULL, thread, "Agreed.", author=SOMEONE)
    written = _reply_once(fake, other.id)

    assert written.outcome is github.WriteOutcome.CREATED
    assert [call.path for call in fake.writes()] == [
        f"{REVIEW_COMMENTS}/{thread.comments[0].id}/replies"
    ]
    assert _reply_once(fake, thread.comments[0].id).id == written.id


def test_one_key_replies_once_in_each_thread(fakes: Fakes) -> None:
    fake = _pulled(fakes)
    first, second = _thread(fake, "Why b?"), _thread(fake, "Why y?")
    gh = fake.client(read_retries=0)
    one = _reply_once(fake, first.comments[0].id, gh=gh)
    two = _reply_once(fake, second.comments[0].id, gh=gh)

    assert (one.outcome, two.outcome) == (github.WriteOutcome.CREATED,) * 2
    assert (len(_replies(first)), len(_replies(second))) == (1, 1)
    assert _reply_once(fake, second.comments[0].id, gh=gh).id == two.id


def test_a_lagging_reply_is_found_by_known_memory_or_the_count_and_the_count_gives_up(
    fakes: Fakes, waits: list[float]
) -> None:
    fake = _pulled(fakes, listing_lag=timedelta(seconds=10))
    root = _thread(fake).comments[0]
    gh = fake.client(read_retries=0)
    created = _reply_once(fake, root.id, gh=gh)

    assert _reply_once(fake, root.id, gh=gh).outcome is github.WriteOutcome.FOUND
    assert _reply_once(fake, root.id, known=created.id).id == created.id
    waits.clear()
    # A new process with no id: the pull counts one more comment than it lists, so it looks again.
    found = _reply_once(fake, root.id)
    assert (found.outcome, found.id) == (github.WriteOutcome.FOUND, created.id)
    assert waits == [1.0, 2.0, 4.0, 8.0]

    lagging = _pulled(fakes, listing_lag=timedelta(seconds=40))
    lagging_root = _thread(lagging).comments[0]
    _reply_once(lagging, lagging_root.id)
    waits.clear()
    # Past the count's 20 seconds, the reply is posted again: the documented limit.
    assert _reply_once(lagging, lagging_root.id).outcome is github.WriteOutcome.CREATED
    assert sum(waits) == 20.0


def test_a_reply_whose_answer_was_lost_is_looked_up_not_resent(fakes: Fakes) -> None:
    fake = _pulled(fakes)
    thread = _thread(fake)
    replies = f"{REVIEW_COMMENTS}/{thread.comments[0].id}/replies"
    fake.fail("POST", replies, status=502, lands=True)
    written = _reply_once(fake, thread.comments[0].id)

    [posted] = _replies(thread)
    assert (written.outcome, written.id) == (github.WriteOutcome.CREATED, posted.id)
    assert _posts(fake, replies) == 1


def test_a_refused_reply_is_raised_without_a_second_look(fakes: Fakes, waits: list[float]) -> None:
    fake = _pulled(fakes)
    root = _thread(fake).comments[0]
    fake.add_review(REPO, PULL, COURIER, state="PENDING", body="Draft.")
    with pytest.raises(github.GitHubConflict):
        _reply_once(fake, root.id)
    assert waits == []


def test_a_reply_under_a_deleted_comment_is_found_or_refused_without_a_post(
    fakes: Fakes,
) -> None:
    fake = _pulled(fakes)
    answered, silent = _thread(fake), _thread(fake, "Why y?")
    written = _reply_once(fake, answered.comments[0].id)
    for thread in (answered, silent):
        fake.fail("GET", f"/repos/{REPO}/pulls/comments/{thread.comments[0].id}", status=404)

    assert _reply_once(fake, answered.comments[0].id).id == written.id
    with pytest.raises(github.GitHubNotFound, match="is gone"):
        _reply_once(fake, silent.comments[0].id)
    assert len(fake.writes()) == 1


def test_a_marked_reply_named_directly_is_found_however_the_listing_lags(fakes: Fakes) -> None:
    fake = _pulled(fakes, listing_lag=timedelta(seconds=40), page_size=2)
    root = _thread(fake).comments[0]
    created = _reply_once(fake, root.id)
    for body in ("Chatter.", "More."):
        _thread(fake, body)

    # A new process naming the reply itself: its own read finds it, the listing never does.
    found = _reply_once(fake, created.id)
    assert (found.outcome, found.id) == (github.WriteOutcome.FOUND, created.id)
    cut = _reply_once(fake, created.id, max_pages=1)
    assert (cut.outcome, cut.id) == (github.WriteOutcome.FOUND, created.id)
    assert _posts(fake, f"{REVIEW_COMMENTS}/{root.id}/replies") == 1


def test_a_deleted_comment_with_a_lookup_cut_short_raises_incomplete(fakes: Fakes) -> None:
    fake = _pulled(fakes, page_size=2)
    root = _thread(fake).comments[0]
    for body in ("Chatter.", "More."):
        _thread(fake, body)
    fake.fail("GET", f"/repos/{REPO}/pulls/comments/{root.id}", status=404)
    with pytest.raises(github.GitHubLookupIncomplete):
        _reply_once(fake, root.id, max_pages=1)
    assert fake.writes() == []


def test_a_reply_to_a_comment_on_another_pull_is_refused_without_a_post(fakes: Fakes) -> None:
    fake = _pulled(fakes)
    fake.add_pull(REPO, 9)
    elsewhere = fake.add_review_thread(REPO, 9, "app.py", "Why?", line=1).comments[0]
    with pytest.raises(github.GitHubNotFound, match="isn't on pull request 8"):
        _reply_once(fake, elsewhere.id)
    assert fake.writes() == []


def test_a_reply_ignores_other_logins_other_threads_and_a_blank_body(fakes: Fakes) -> None:
    fake = _pulled(fakes)
    thread, other = _thread(fake), _thread(fake, "Why y?")
    marked = github.with_marker("Done.", github.Marker("bot/reply/abc"))
    fake.add_thread_comment(REPO, PULL, thread, marked, author=SOMEONE)
    elsewhere = _reply_once(fake, other.comments[0].id)
    with pytest.raises(ValueError, match="has a body"):
        _reply_once(fake, thread.comments[0].id, body="  ")

    written = _reply_once(fake, thread.comments[0].id, known=elsewhere.id)
    assert written.outcome is github.WriteOutcome.CREATED
    assert written.id not in (elsewhere.id, thread.comments[1].id)


def test_a_reply_lookup_cut_short_by_its_page_limit_posts_nothing(fakes: Fakes) -> None:
    fake = _pulled(fakes, page_size=2)
    root = _thread(fake).comments[0]
    for body in ("Chatter.", "More."):
        _thread(fake, body)
    with pytest.raises(github.GitHubLookupIncomplete):
        _reply_once(fake, root.id, max_pages=1)
    assert fake.writes() == []

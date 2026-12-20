"""A label that exists and a sub-issue linked, however often the code runs again."""

from __future__ import annotations

import asyncio
from typing import Any

import pytest

from cayu.connections import ConnectionCallError, ConnectionResponse
from cayu.connectors import github
from cayu.connectors.github import WriteOutcome
from cayu.connectors.github import client as client_module
from cayu.connectors.github.testing import FakeGitHub

run = asyncio.run
REPO = "acme/widgets"


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> None:
    async def skip_wait(seconds: float) -> None:
        pass

    monkeypatch.setattr(client_module, "_sleep", skip_wait)


class _Rival(FakeGitHub):
    """A fake where another writer acts just before this client's first ``POST``, or whose
    answer to that ``POST`` is lost."""

    before: Any = None
    lose = False

    async def request(self, slot: str, method: str, path: str, **sent: Any) -> ConnectionResponse:
        first = method == "POST" and not self.writes()
        if first and self.before is not None:
            self.before()
        answer = await super().request(slot, method, path, **sent)
        if first and self.lose:
            raise ConnectionCallError("No answer.", code="upstream_failed")
        return answer


def _fake() -> _Rival:
    fake = _Rival()
    fake.add_repository(REPO)
    return fake


class _Outage(FakeGitHub):
    """A fake whose first ``POST`` lands, and which answers nothing from then on."""

    down = False

    async def request(self, slot: str, method: str, path: str, **sent: Any) -> ConnectionResponse:
        if not self.down:
            answer = await super().request(slot, method, path, **sent)
            self.down = method == "POST"
        if self.down:
            raise ConnectionCallError("No answer.", code="upstream_failed")
        return answer


@pytest.mark.parametrize("what", ["label", "link"])
def test_a_write_lost_in_an_outage_still_says_it_may_have_landed(what: str) -> None:
    fake = _Outage()
    fake.add_repository(REPO)
    parent, child = fake.add_issue(REPO, 1), fake.add_issue(REPO, 2)
    gh = fake.client()

    with pytest.raises(github.GitHubError) as lost:
        if what == "label":
            run(github.ensure_label(gh, REPO, "bug"))
        else:
            run(github.link_sub_issue(gh, REPO, 1, child_id=child.id))

    assert lost.value.ambiguous and lost.value.method == "POST"
    assert "bug" in fake.repository(REPO).labels or parent.sub_issues == [child.id]


# ------------------------------------------------------------------- ensure_label


def test_a_label_is_created_once_and_an_existing_one_left_as_it_is() -> None:
    fake = _fake()
    gh = fake.client()

    first = run(github.ensure_label(gh, REPO, "needs: a/b", color="d73a4a", description="Why"))
    again = run(github.ensure_label(gh, REPO, "Needs: A/B", color="000000"))
    plain = run(github.ensure_label(gh, REPO, "plain"))

    assert (first, again, plain) == ("created", "found", "created")
    labels = fake.repository(REPO).labels
    assert (labels["needs: a/b"].color, labels["needs: a/b"].description) == ("d73a4a", "Why")
    assert [call.json() for call in fake.writes()][1] == {"name": "plain"}
    assert not fake.unanswered


def test_a_label_another_writer_made_first_is_found() -> None:
    fake = _fake()
    fake.before = lambda: fake.add_label(REPO, "bug")
    assert run(github.ensure_label(fake.client(), REPO, "bug")) is WriteOutcome.FOUND


def test_a_label_whose_answer_was_lost_is_looked_for_not_created_again() -> None:
    fake = _fake()
    fake.lose = True
    assert run(github.ensure_label(fake.client(), REPO, "bug")) is WriteOutcome.CREATED
    assert len(fake.writes()) == 1

    fake.refuse("upstream_failed", "POST")
    with pytest.raises(github.GitHubError) as lost:
        run(github.ensure_label(fake.client(), REPO, "never"))
    assert lost.value.ambiguous


def test_a_label_github_refuses_is_raised() -> None:
    fake = _fake()
    gh = fake.client()
    with pytest.raises(github.GitHubConflict, match="color"):
        run(github.ensure_label(gh, REPO, "bug", color="red"))
    with pytest.raises(github.GitHubNotFound):
        run(github.ensure_label(gh, "acme/gone", "bug"))
    for name in (" ", ".."):
        with pytest.raises(ValueError, match="label's name"):
            run(github.ensure_label(gh, REPO, name))


# ----------------------------------------------------------------- link_sub_issue


def test_a_filed_issue_is_linked_under_its_parent_once() -> None:
    fake = _fake()
    gh = fake.client()
    parent = fake.add_issue(REPO, 1)
    filed = run(
        github.file_issue_once(
            gh, REPO, "Child", "Body", github.Marker("acme/child"), login=fake.login
        )
    )
    assert filed.id is not None

    first = run(github.link_sub_issue(gh, REPO, 1, child_id=filed.id))
    again = run(github.link_sub_issue(gh, REPO, 1, child_id=filed.id))

    assert (first, again) == ("created", "found")
    assert parent.sub_issues == [filed.id]
    assert not fake.unanswered


def test_an_issue_under_another_parent_moves_only_when_asked() -> None:
    fake = _fake()
    gh = fake.client()
    parents = [fake.add_issue(REPO, number) for number in (1, 2)]
    child = fake.add_issue(REPO, 3)
    run(github.link_sub_issue(gh, REPO, 1, child_id=child.id))

    with pytest.raises(github.GitHubConflict, match="one parent"):
        run(github.link_sub_issue(gh, REPO, 2, child_id=child.id))
    moved = run(github.link_sub_issue(gh, REPO, 2, child_id=child.id, replace_parent=True))

    assert moved is WriteOutcome.CREATED
    assert [parent.sub_issues for parent in parents] == [[], [child.id]]


def test_a_link_another_writer_made_or_whose_answer_was_lost_is_found() -> None:
    fake = _fake()
    parent, child = fake.add_issue(REPO, 1), fake.add_issue(REPO, 2)
    fake.before = lambda: parent.sub_issues.append(child.id)
    link = github.link_sub_issue(fake.client(), REPO, 1, child_id=child.id)
    assert run(link) is WriteOutcome.FOUND

    fake = _fake()
    parent, child = fake.add_issue(REPO, 1), fake.add_issue(REPO, 2)
    fake.lose = True
    link = github.link_sub_issue(fake.client(), REPO, 1, child_id=child.id)
    assert run(link) is WriteOutcome.CREATED
    assert parent.sub_issues == [child.id] and len(fake.writes()) == 1

    fake.refuse("upstream_failed", "POST")
    other = fake.add_issue(REPO, 3)
    with pytest.raises(github.GitHubError) as lost:
        run(github.link_sub_issue(fake.client(), REPO, 1, child_id=other.id))
    assert lost.value.ambiguous


def test_a_read_only_client_looks_and_writes_nothing() -> None:
    fake = _fake()
    gh = github.GitHubClient(fake, read_only=True)
    fake.add_label(REPO, "bug")
    fake.add_issue(REPO, 1)
    child = fake.add_issue(REPO, 2)

    assert run(github.ensure_label(gh, REPO, "bug")) is WriteOutcome.FOUND
    assert run(github.ensure_label(gh, REPO, "new")) is WriteOutcome.REFUSED
    assert run(github.link_sub_issue(gh, REPO, 1, child_id=child.id)) is WriteOutcome.REFUSED
    assert [write.method for write in gh.refused] == ["POST", "POST"]
    assert not fake.writes()

"""One commit added to an open pull request once: through a push made meanwhile, a lost answer to
each write and a run started again, against the fake GitHub."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest

from cayu.connections import ConnectionResponse
from cayu.connectors import github
from cayu.connectors.github import WriteOutcome, testing
from cayu.connectors.github import markers as markers_module
from cayu.connectors.github.testing import Call, FakeGitHub, PullRequest, reply

REPO = "acme/widgets"
GIT = f"/repos/{REPO}/git"
BOT = "acme-agent[bot]"
BRANCH = "fixes/abc123"
REF = f"{GIT}/refs/heads/{BRANCH}"
FIX = {"README.md": "new\n", "old.cfg": None, "docs/a.md": "A\n"}
ALL_WRITES = ["git/trees", "git/commits", f"git/refs/heads/{BRANCH}"]
run = asyncio.run


@pytest.fixture(autouse=True)
def waits(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    waited: list[float] = []

    async def record(seconds: float) -> None:
        waited.append(seconds)

    monkeypatch.setattr(markers_module, "_sleep", record)
    return waited


@pytest.fixture
def fake() -> Iterator[FakeGitHub]:
    """A repository whose ``main`` has one commit and whose pull request 1 adds one by the bot,
    with ``README.md``, ``old.cfg`` and the executable ``run.sh``."""

    fake = FakeGitHub(login=BOT)
    fake.add_repository(REPO)
    base = fake.add_commit(REPO, branch="main").sha
    fake.add_branch(REPO, BRANCH, [base])
    _push(fake, "Start", {"README.md": "old\n", "old.cfg": "x\n", "run.sh": "one\n"}, by=BOT)
    fake.add_pull(REPO, 1, head_ref=BRANCH, author=BOT)
    yield fake
    assert not fake.unanswered


def _tip(fake: FakeGitHub, branch: str = BRANCH) -> str:
    return fake.repository(REPO).branches[branch].commits[0]


def _push(
    fake: FakeGitHub, message: str, files: dict[str, str | None], *, by: str = "mallory"
) -> str:
    """Another writer's commit on the branch, with ``run.sh`` executable."""

    head = _tip(fake)

    async def push() -> str:
        gh = github.GitHubClient(fake)
        tree = (await gh.get(f"{GIT}/commits/{head}"))["tree"]["sha"]
        entries = [
            {
                "path": path,
                "mode": "100755" if path == "run.sh" else "100644",
                "type": "blob",
                **({"sha": None} if text is None else {"content": text}),
            }
            for path, text in files.items()
        ]
        made = await gh.post(f"{GIT}/trees", json={"base_tree": tree, "tree": entries})
        commit = await gh.post(
            f"{GIT}/commits", json={"message": message, "tree": made["sha"], "parents": [head]}
        )
        await gh.patch(REF, json={"sha": commit["sha"]})
        return commit["sha"]

    sha = run(push())
    made = fake.repository(REPO).commits[sha]
    made.author_login = made.committer_login = by
    fake.requests.clear()
    return sha


def _commit(fake: FakeGitHub, head: str | None = None, **kwargs: Any) -> github.WrittenOnce:
    """A call of a new process, unless ``gh`` is given."""

    gh = kwargs.pop("gh", None) or fake.client(read_retries=0)
    kwargs.setdefault("files", FIX)
    kwargs.setdefault("message", "Fix it")
    return run(github.commit_to_pull_request_once(gh, REPO, 1, head=head or _tip(fake), **kwargs))


def _files(fake: FakeGitHub) -> dict[str, tuple[str, str]]:
    """Each path's mode and text on the branch."""

    tree = run(fake.client().get(f"{GIT}/trees/{_tip(fake)}", query={"recursive": "1"}))
    blobs = fake.repository(REPO).blobs
    return {
        entry["path"]: (entry["mode"], blobs[entry["sha"]].decode())
        for entry in tree["tree"]
        if entry["type"] == "blob"
    }


def _written(fake: FakeGitHub) -> list[str]:
    return [call.path.removeprefix(f"/repos/{REPO}/") for call in fake.writes()]


def _pull(fake: FakeGitHub) -> PullRequest:
    return fake.repository(REPO).pulls[0]


# The commit.


def test_a_commit_goes_on_the_head_by_a_fast_forward(fake: FakeGitHub) -> None:
    head = _tip(fake)
    added = _commit(fake)

    assert (added.outcome, added.number, added.state) == (
        WriteOutcome.CREATED,
        1,
        github.PullState.OPEN,
    )
    assert added.commit == _tip(fake) != head
    made = fake.repository(REPO).commits[added.commit]
    assert (made.message, made.parents) == ("Fix it", [head])
    assert _files(fake) == {
        "README.md": ("100644", "new\n"),
        "docs/a.md": ("100644", "A\n"),
        "run.sh": ("100755", "one\n"),
    }
    assert _written(fake) == ALL_WRITES
    assert all(call.permissions == {"contents": "write"} for call in fake.writes())
    assert "force" not in fake.writes()[-1].json()


@pytest.mark.parametrize(
    ("kwargs", "mode"),
    [({}, "100644"), ({"keep_modes": True}, "100755"), ({"modes": {"run.sh": "120000"}}, "120000")],
)
def test_modes_are_those_of_opening_a_pull_request(
    fake: FakeGitHub, kwargs: dict[str, Any], mode: str
) -> None:
    _commit(fake, files={"run.sh": "two\n"}, **kwargs)
    assert _files(fake)["run.sh"] == (mode, "two\n")


def test_a_file_and_a_directory_take_each_others_place(fake: FakeGitHub) -> None:
    head = _tip(fake)
    files = {"old.cfg/new.cfg": "y\n", "old.cfg": None}
    added = _commit(fake, files=files)
    assert _files(fake)["old.cfg/new.cfg"] == ("100644", "y\n")
    # Found again though the path to delete is a directory now, and nothing is left to do.
    assert _commit(fake, head, files=files).commit == added.commit
    assert _commit(fake, files=files).outcome is WriteOutcome.UNCHANGED
    _commit(fake, files={"old.cfg": "a file again\n"})
    assert _files(fake)["old.cfg"] == ("100644", "a file again\n")


LINK, MODULE = ("120000", "target"), ("160000", "")
TREE = {"a/b/c": "c", "a/b/d": "d", "a/x": "x", "a/y": "y", "z": "z"}


@pytest.mark.parametrize(
    ("before", "files"),
    [
        (TREE, {"a": None}),
        (TREE, {"a": None, "a/x": "x"}),
        (TREE, {"a": None, "a/x": "new"}),
        (TREE, {"a": None, "a/x": "x", "a/y": "new", "a/new": "n"}),
        (TREE, {"a": None, "a/b/c": "c"}),
        (TREE, {"a": None, "a/b": None, "a/b/c": "c"}),
        (TREE, {"a/b": None, "a/b/c": "c", "a/x": "new"}),
        (TREE, {"a": None, "a/x": None, "a/y": "y"}),
        (TREE, {"a": None, "a/b": "a file"}),
        (TREE, {"a": "a file"}),
        (TREE, {"a": "a file", "a/x": None}),
        ({"a/x": "x", "z": "z"}, {"a": None, "a/x": "x"}),
        ({"a/x": "x", "z": "z"}, {"a": None, "a/x": "new"}),
        ({"a": "file", "z": "z"}, {"a": None}),
        ({"a": "file", "z": "z"}, {"a": None, "a/b": "b"}),
        ({"a": "file", "z": "z"}, {"a": None, "a/b/c": "c", "a/b": None}),
        ({"z": "z"}, {"a": None}),
        ({"z": "z"}, {"a": None, "a/b": "b"}),
        ({"z": "z"}, {"a": None, "a/b": None}),
        ({"a": LINK, "z": "z"}, {"a": None}),
        ({"a": LINK, "z": "z"}, {"a": None, "a/b": "b"}),
        ({"a": LINK, "z": "z"}, {"a": "target"}),
        ({"a/link": LINK, "a/x": "x"}, {"a": None, "a/x": "x"}),
        ({"a": MODULE, "z": "z"}, {"a": None}),
        ({"a/module": MODULE, "a/x": "x"}, {"a": None, "a/x": "x"}),
    ],
)
def test_a_deleted_directory_holds_only_the_files_put_under_it(
    fake: FakeGitHub, before: dict[str, Any], files: dict[str, str | None]
) -> None:
    def tree_of(content: dict[str, Any]) -> str:
        entries = {}
        for path, given in content.items():
            mode, text = given if isinstance(given, tuple) else ("100644", given)
            entries[path] = (mode, fake.add_blob(REPO, text.encode()))
        return testing._store_tree(fake.repository(REPO), entries)

    # What is deleted goes with all under it, then the files are put.
    after = {
        path: text
        for path, text in before.items()
        if not any(path == name or path.startswith(f"{name}/") for name in files)
    }
    after |= {path: text for path, text in files.items() if text is not None}
    head = fake.add_commit(REPO, branch=BRANCH, tree=tree_of(before)).sha

    added = _commit(fake, head, files=files)

    trees = [testing._tree_of(fake.repository(REPO), sha) for sha in (head, _tip(fake))]
    assert trees == [tree_of(before), tree_of(after)]
    changed = before != after
    assert added.outcome is (WriteOutcome.CREATED if changed else WriteOutcome.UNCHANGED)
    again = _commit(fake, head, files=files)
    assert again.outcome is (WriteOutcome.FOUND if changed else WriteOutcome.UNCHANGED)
    assert again.commit == added.commit
    assert _commit(fake, files=files).outcome is WriteOutcome.UNCHANGED

    if any(text is None for text in files.values()) and "a/b/c" in before:
        # A commit like it that left a file there isn't it.
        fake.repository(REPO).branches[BRANCH].commits[:] = [head]
        extra = {**after, "a/b/extra": "e"} if "a/b" not in after and "a" not in after else before
        fake.add_commit(REPO, branch=BRANCH, tree=tree_of(extra), message="Fix it")
        with pytest.raises(github.GitHubHeadMoved):
            _commit(fake, head, files=files)


def test_a_tree_is_asked_for_one_file_at_a_time(fake: FakeGitHub) -> None:
    _push(fake, "Add", {"a/x": "x", "a/y": "y"})
    _commit(fake, files={"a": None, "a/y": "y"})
    assert [entry["path"] for entry in fake.writes()[0].json()["tree"]] == ["a/x"]
    # Nothing is asked of a path under one that becomes a file.
    fake.requests.clear()
    _commit(fake, files={"a/y": None, "a": "a file"})
    assert [entry["path"] for entry in fake.writes()[0].json()["tree"]] == ["a"]


def test_a_directory_github_cant_list_whole_isnt_deleted(fake: FakeGitHub) -> None:
    _push(fake, "Add", {"a/x": "x"})
    tree = run(fake.client().get(f"{GIT}/trees/{_tip(fake)}"))["tree"]
    directory = next(entry["sha"] for entry in tree if entry["path"] == "a")
    fake.route(
        "GET",
        rf"git/trees/{directory}",
        lambda call, groups: reply(200, {"sha": directory, "tree": [], "truncated": True}),
    )
    with pytest.raises(github.GitHubLookupIncomplete, match="nothing was pushed"):
        _commit(fake, files={"a": None})
    assert fake.writes() == []


def test_files_already_as_asked_write_nothing(fake: FakeGitHub) -> None:
    same = {"README.md": "old\n", "run.sh": "one\n", "never.txt": None}
    kept = _commit(fake, files=same, keep_modes=True)
    assert (kept.outcome, kept.commit) == (WriteOutcome.UNCHANGED, _tip(fake))
    assert fake.writes() == []
    # Another mode is a change.
    assert _commit(fake, files=same).outcome is WriteOutcome.CREATED


# Run again, and pushes by others.


def test_run_again_it_finds_its_commit_under_later_pushes(fake: FakeGitHub) -> None:
    head = _tip(fake)
    added = _commit(fake)
    writes = len(fake.writes())
    assert _commit(fake, head).outcome is WriteOutcome.FOUND
    assert len(fake.writes()) == writes
    # Undone since: it was made once, and isn't made again.
    _push(fake, "Undo", {"README.md": "old\n"})
    for state in ("open", "closed"):
        _pull(fake).state = state
        _pull(fake).head_sha = _tip(fake)
        found = _commit(fake, head, message="Fix it\r\n")
        assert (found.outcome, found.commit) == (WriteOutcome.FOUND, added.commit)
    assert fake.writes() == []


@pytest.mark.parametrize("pushed", ["other files", "other message", "on another commit", "a merge"])
def test_a_push_that_isnt_this_change_is_a_moved_head(fake: FakeGitHub, pushed: str) -> None:
    head = _tip(fake)
    if pushed == "on another commit":
        _push(fake, "Something else", {"b.txt": "b\n"})
    files = {**FIX, "README.md": "theirs\n"} if pushed == "other files" else FIX
    tip = _push(fake, "Theirs" if pushed == "other message" else "Fix it", files)
    if pushed == "a merge":
        fake.repository(REPO).commits[tip].parents.append(_tip(fake, "main"))
    with pytest.raises(github.GitHubHeadMoved, match="nothing was pushed") as moved:
        _commit(fake, head)
    assert moved.value.head == tip
    assert (_tip(fake), fake.writes()) == (tip, [])


def test_a_head_forced_away_is_a_moved_head(fake: FakeGitHub) -> None:
    head = _tip(fake)
    fresh = fake.add_commit(REPO, branch="main").sha
    fake.repository(REPO).branches[BRANCH].commits[:] = [fresh]
    gone = [f"compare/{head}...{fresh}", f"git/commits/{head}"]
    for path in ("", *gone):  # GitHub still has the old head, or no longer
        if path:
            fake.fail("GET", f"/repos/{REPO}/{path}", status=404)
        with pytest.raises(github.GitHubHeadMoved) as moved:
            _commit(fake, head)
        assert moved.value.head == fresh
    assert fake.writes() == []


@pytest.mark.parametrize("theirs", ["another change", "the same change"])
def test_a_push_made_meanwhile_is_never_lost(fake: FakeGitHub, theirs: str) -> None:
    head = _tip(fake)
    same = theirs == "the same change"
    pushed: list[str] = []

    def meanwhile(call: Call, groups: Any) -> ConnectionResponse:
        fake._routes.pop(0)
        asked = call.json()
        rival = {**asked, "message": asked["message"] if same else "Theirs"}
        pushed.append(fake.add_commit(REPO, branch=BRANCH, **rival).sha)
        return fake._serve(call, REPO)

    fake.route("POST", r"git/commits", meanwhile)
    if same:
        found = _commit(fake)
        assert (found.outcome, found.commit) == (WriteOutcome.FOUND, pushed[0])
    else:
        with pytest.raises(github.GitHubHeadMoved) as moved:
            _commit(fake)
        assert moved.value.head == pushed[0]
    assert _tip(fake) == pushed[0]
    assert fake.repository(REPO).commits[pushed[0]].parents == [head]


def test_a_reset_below_the_head_meanwhile_is_undone(fake: FakeGitHub) -> None:
    head, base = _tip(fake), _tip(fake, "main")

    def reset(call: Call, groups: Any) -> ConnectionResponse:
        fake._routes.pop(0)
        fake.repository(REPO).branches[BRANCH].commits[:] = [base]
        return fake._serve(call, REPO)

    # What the call can't see: GitHub only checks that the branch's commit is below the new one.
    fake.route("POST", r"git/commits", reset)
    added = _commit(fake)
    assert (added.outcome, added.commit) == (WriteOutcome.CREATED, _tip(fake))
    assert fake.repository(REPO).commits[_tip(fake)].parents == [head]


# Refusals and lost answers.


def test_a_move_github_refuses_is_raised_as_it_said(fake: FakeGitHub, waits: list[float]) -> None:
    head = _tip(fake)
    fake.fail("PATCH", REF, status=422, body={"message": "Repository rule violations found"})
    with pytest.raises(github.GitHubConflict, match="rule violations") as refused:
        _commit(fake)
    assert not isinstance(refused.value, github.GitHubHeadMoved)
    fake.fail("PATCH", REF, status=403)
    with pytest.raises(github.GitHubPermissionDenied):
        _commit(fake)
    assert (_tip(fake), sum(waits)) == (head, 0.0)


@pytest.mark.parametrize("lands", [True, False])
@pytest.mark.parametrize("write", ALL_WRITES)
def test_a_lost_answer_never_makes_a_second_commit(
    fake: FakeGitHub, waits: list[float], write: str, lands: bool
) -> None:
    head = _tip(fake)
    moves = write == ALL_WRITES[-1]
    fake.fail("PATCH" if moves else "POST", f"/repos/{REPO}/{write}", lands=lands)
    if moves and lands:
        first = _commit(fake)
        assert (first.outcome, waits) == (WriteOutcome.CREATED, [1.0])
    else:
        with pytest.raises(github.GitHubUnavailable) as lost:
            _commit(fake)
        assert lost.value.ambiguous
        assert (_tip(fake), sum(waits)) == (head, 20.0 if moves else 0.0)
        assert _commit(fake, head).outcome is WriteOutcome.CREATED
    # A new process, still with the head it was made for.
    assert _commit(fake, head).commit == _tip(fake)
    assert fake.repository(REPO).commits[_tip(fake)].parents == [head]


def test_a_lost_move_that_landed_is_found_under_a_later_push(fake: FakeGitHub) -> None:
    head = _tip(fake)

    def lost(call: Call, groups: Any) -> ConnectionResponse:
        fake._routes.pop(0)
        fake._serve(call, REPO)
        fake.add_commit(REPO, branch=BRANCH, message="On top")
        return reply(502, {"message": "Bad gateway"})

    fake.route("PATCH", r"git/refs/heads/(.+)", lost)
    added = _commit(fake)
    assert added.outcome is WriteOutcome.CREATED
    assert fake.repository(REPO).commits[added.commit or ""].parents == [head]
    assert _tip(fake) != added.commit


# Which pull requests, and whose commits.


@pytest.mark.parametrize(
    ("state", "why"),
    [
        ({"state": "closed"}, "is closed"),
        ({"state": "closed", "merged": True}, "is merged"),
        ({"head_repository": "mallory/widgets"}, "comes from mallory/widgets"),
        ({"head_repository": "mallory/w", "head_repository_deleted": True}, "a deleted repository"),
    ],
)
def test_a_pull_request_that_cant_take_it_is_refused(
    fake: FakeGitHub, state: dict[str, Any], why: str
) -> None:
    head = _tip(fake)
    pull = _pull(fake)
    pull.head_sha = head
    for name, value in state.items():
        setattr(pull, name, value)
    if pull.merged:
        pull.merged_at = fake.clock()
    with pytest.raises(github.GitHubConflict, match=why):
        _commit(fake, head)
    assert fake.writes() == []


def test_a_branch_that_is_gone_is_refused(fake: FakeGitHub) -> None:
    head = _tip(fake)
    run(fake.client().delete(REF))
    fake.requests.clear()
    with pytest.raises(github.GitHubConflict, match="lost its branch"):
        _commit(fake, head)
    assert fake.writes() == []


def test_only_own_commits_refuses_anyone_elses(fake: FakeGitHub) -> None:
    own = _commit(fake, only_own_commits=True)
    assert own.outcome is WriteOutcome.CREATED
    # Commits only the base has don't count, nor do those merged in from it by the bot.
    fake.add_commit(REPO, branch="main", author_login="ana")
    run(fake.client().put(f"/repos/{REPO}/pulls/1/update-branch"))
    fake.finish_update(REPO, 1)
    merge = fake.repository(REPO).commits[_tip(fake)]
    assert len(merge.parents) == 2
    merge.author_login, merge.committer_login = BOT, "web-flow"
    assert _commit(fake, files={"a": "1"}, only_own_commits=True).outcome is WriteOutcome.CREATED
    # The same merge made by a person is that person's commit.
    merge.author_login = "ana"
    fake.requests.clear()
    with pytest.raises(github.GitHubConflict, match="has commits by ana"):
        _commit(fake, files={"a": "2"}, only_own_commits=True)
    assert fake.writes() == []
    assert _commit(fake, files={"a": "2"}).outcome is WriteOutcome.CREATED


def test_a_read_only_client_says_what_it_would_do(fake: FakeGitHub) -> None:
    head = _tip(fake)
    gh = fake.client().read_only_view()
    refused = _commit(fake, gh=gh)
    assert (refused.outcome, refused.would, refused.commit) == (
        WriteOutcome.REFUSED,
        WriteOutcome.CREATED,
        None,
    )
    assert [write.path for write in gh.refused] == [f"{GIT}/trees"]
    assert _commit(fake, gh=gh, files={"old.cfg": "x\n"}).outcome is WriteOutcome.UNCHANGED
    assert (_tip(fake), fake.writes()) == (head, [])


def test_one_clients_callers_take_turns(fake: FakeGitHub) -> None:
    gh, head = fake.client(), _tip(fake)

    async def both() -> list[github.WrittenOnce]:
        return await asyncio.gather(
            *(
                github.commit_to_pull_request_once(
                    gh, REPO, 1, head=head, files=FIX, message="Fix it"
                )
                for _ in range(2)
            )
        )

    first, second = run(both())
    assert (first.outcome, second.outcome) == (WriteOutcome.CREATED, WriteOutcome.FOUND)
    assert first.commit == second.commit


@pytest.mark.parametrize(
    ("kwargs", "why"),
    [
        ({"head": "abc123"}, "full sha"),
        ({"message": " "}, "message"),
        ({"files": {}}, "at least one path"),
        ({"modes": {"old.cfg": "100755"}}, "only to text files"),
        ({"modes": {"README.md": "040000"}}, "mode is one of"),
    ],
)
def test_a_commit_that_cant_be_made_is_refused_before_any_call(
    fake: FakeGitHub, kwargs: dict[str, Any], why: str
) -> None:
    with pytest.raises(ValueError, match=why):
        _commit(fake, **kwargs)
    assert fake.requests == []

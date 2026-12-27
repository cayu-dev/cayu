"""A checkout made from GitHub's archive of a commit, proved to be that commit's tree, and a
newer base commit merged into it, against the fake GitHub and real Git."""

from __future__ import annotations

import asyncio
import gzip
import io
import logging
import os
import subprocess
import tarfile
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

from cayu.connectors import github
from cayu.connectors.github import CheckoutLimits, GitHubClient, checkouts, testing
from cayu.connectors.github.checkouts import checkout_head
from cayu.connectors.github.testing import FakeGitHub, reply
from cayu.environments import inspect_coding_repository

REPO = "acme/widgets"
SIGNATURE = "token=fake"
run = asyncio.run
Files = dict[str, "str | bytes | tuple[str, str]"]
FILES: Files = {
    # Rules that would change or drop files on a plain checkout and `git add`.
    ".gitattributes": "* text=auto eol=crlf\n*.id ident\n*.lfs filter=lfs\n",
    ".gitignore": "*.log\n",
    "app/main.py": "print('hi')\n",
    "docs/häfen und mehr.txt": "x\n",
    "kept.log": "tracked though ignored\n",
    "link": ("120000", "app/main.py"),
    "logo.png": b"\x00\xff\r\n",
    "run.sh": ("100755", "#!/bin/sh\n"),
    "version.id": "$Id$\n",
    "windows.txt": "one\r\ntwo\r\n",
}


@pytest.fixture
def fake() -> FakeGitHub:
    fake = FakeGitHub()
    fake.add_repository(REPO)
    return fake


def _commit(fake: FakeGitHub, files: Files, *parents: str) -> str:
    entries = {}
    for path, given in files.items():
        mode, content = given if isinstance(given, tuple) else ("100644", given)
        data = content.encode() if isinstance(content, str) else content
        entries[path] = (mode, fake.add_blob(REPO, data))
    tree = testing._store_tree(fake.repository(REPO), entries)
    return fake.add_commit(REPO, tree=tree, parents=list(parents)).sha


def _git(root: Path, *arguments: str) -> str:
    done = subprocess.run(["git", *arguments], cwd=root, check=True, capture_output=True)
    return done.stdout.decode()


def _clean(root: Path) -> bool:
    """Whether a coding run could start here: a commit, and nothing but its files."""

    seen = ("--porcelain", "--untracked-files=all", "--ignored")
    return not _git(root, "-c", "core.fileMode=true", "status", *seen)


def _serving(
    fake: FakeGitHub, answer: Callable[[httpx.Request], httpx.Response] | bytes
) -> GitHubClient:
    """A client whose archive downloads ``answer`` serves."""

    def serve(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=answer) if isinstance(answer, bytes) else answer(request)

    return fake.client(transport=httpx.MockTransport(serve))


def _git_archive(fake: FakeGitHub, commit: str, at: Path) -> bytes:
    """The commit's archive as Git itself writes it, with what ``.gitattributes`` changes."""

    repository = fake.repository(REPO)
    at.mkdir()
    _git(at, "init", "--quiet")
    for path, (mode, blob) in testing._entries(repository, commit).items():
        command = ["git", "hash-object", "-w", "--no-filters", "--stdin"]
        subprocess.run(command, cwd=at, input=repository.blobs[blob], check=True)
        _git(at, "update-index", "--add", "--cacheinfo", f"{mode},{blob},{path}")
    tree = _git(at, "write-tree").strip()
    command = ["git", "archive", "--format=tar.gz", "--prefix=top/", tree]
    return subprocess.run(command, cwd=at, check=True, capture_output=True).stdout


def _tar(*members: tuple[tarfile.TarInfo, bytes]) -> bytes:
    written = io.BytesIO()
    with tarfile.open(fileobj=written, mode="w:gz") as archive:
        for member, content in members:
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content))
    return written.getvalue()


def _member(name: str, content: bytes = b"", *, kind: bytes = tarfile.REGTYPE, link: str = ""):
    member = tarfile.TarInfo(name)
    member.type, member.linkname = kind, link
    return member, content


def _refused(gh: GitHubClient, commit: str, to: Path, **limits: float) -> str:
    """Why the checkout is refused; nothing is left of it."""

    with pytest.raises(github.GitHubCheckoutRefused) as refused:
        run(
            github.checkout_commit(gh, REPO, commit, to, limits=CheckoutLimits(**limits))  # ty: ignore[invalid-argument-type]
        )
    assert not to.parent.exists() or not list(to.parent.iterdir())
    assert f"{REPO} at {commit}" in str(refused.value)
    return str(refused.value)


# ------------------------------------------------------------------- checkout


def test_a_checkout_is_the_commit_byte_for_byte(fake: FakeGitHub, tmp_path: Path) -> None:
    commit = _commit(fake, FILES)
    to = tmp_path / "work" / "clone"

    made = run(github.checkout_commit(fake.client(), REPO, commit, to))

    assert (made.root, made.commit) == (to, commit)
    assert _git(to, "rev-parse", "HEAD^{tree}").strip() == made.tree
    # The delivery of a change made here knows the commit by this id.
    assert _git(to, "rev-parse", "HEAD").strip() == checkout_head(commit, made.tree)
    for path, given in FILES.items():
        mode, content = given if isinstance(given, tuple) else ("100644", given)
        if mode == "120000":
            assert os.readlink(to / path) == content
            continue
        data = content.encode() if isinstance(content, str) else content
        assert (to / path).read_bytes() == data
        assert os.access(to / path, os.X_OK) == (mode == "100755")
    # It stays clean once Git reads the files again.
    (to / "windows.txt").touch()
    assert _clean(to)
    assert [path.name for path in to.parent.iterdir()] == ["clone"]
    assert not fake.unanswered and not fake.writes()

    # Made again elsewhere, it is the same local commit.
    run(github.checkout_commit(fake.client(), REPO, commit, tmp_path / "again"))
    assert _git(tmp_path / "again", "rev-parse", "HEAD") == _git(to, "rev-parse", "HEAD")


def test_the_checkout_is_a_coding_repository(fake: FakeGitHub, tmp_path: Path) -> None:
    commit = _commit(fake, {**FILES, "package.json": '{"scripts": {"test": "node t.js"}}'})
    run(github.checkout_commit(fake.client(), REPO, commit, tmp_path / "clone"))

    repository = inspect_coding_repository(tmp_path / "clone")

    assert "npm-test" in repository.check_names
    assert repository.head_revision == _git(tmp_path / "clone", "rev-parse", "HEAD").strip()


def test_what_attributes_change_in_the_archive_is_undone(fake: FakeGitHub, tmp_path: Path) -> None:
    files: Files = {
        ".gitattributes": "*.bat text eol=crlf\n*.id ident\n*.u16 text working-tree-encoding=UTF-16LE\n",
        "gradlew.bat": "one\ntwo\n",
        "deep/down/a.id": "$Id$\n",
        "deep/same.txt": "x\r\n",
        "a.u16": "ä\n",
    }
    # With this one, neither the archive as it is nor with every change undone is the commit.
    mixed: Files = {**files, "deep/kept.bat": "committed with\r\n"}
    for name, held in (("undone", files), ("mixed", mixed)):
        commit = _commit(fake, held)
        archive = _git_archive(fake, commit, tmp_path / f"{name}.git")
        assert b"one\r\ntwo" in gzip.decompress(archive)
        before = len(fake.requests)
        to = tmp_path / name

        made = run(github.checkout_commit(_serving(fake, archive), REPO, commit, to))

        assert _git(to, "rev-parse", "HEAD^{tree}").strip() == made.tree
        assert {path: (to / path).read_bytes().decode() for path in held} == held
        (to / "gradlew.bat").touch()
        assert _clean(to)
        # Only the directories that need it are read from GitHub: the root and deep.
        trees = [call for call in fake.requests[before:] if "/git/trees/" in call.path]
        assert len(trees) == (2 if name == "mixed" else 0)


def test_a_local_token_makes_the_same_checkout_and_never_reaches_the_archive_host(
    fake: FakeGitHub, tmp_path: Path
) -> None:
    commit = _commit(fake, FILES)
    sent: list[httpx.Request] = []

    async def api(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        headers = {github.REPOSITORY_HEADER: REPO}
        path = request.url.path
        answer = await fake.request("github", request.method, path, headers=headers)
        return httpx.Response(answer.status, headers=list(answer.headers), content=answer.body)

    async def download(request: httpx.Request) -> httpx.Response:
        sent.append(request)
        return await fake.download_transport.handle_async_request(request)

    gh = GitHubClient(
        github.token_connections("ghp_secret", transport=httpx.MockTransport(api)),
        transport=httpx.MockTransport(download),
    )
    run(github.checkout_commit(gh, REPO, commit, tmp_path / "clone"))

    *calls, archive = sent
    assert {call.headers["authorization"] for call in calls} == {"Bearer ghp_secret"}
    assert archive.url.host == checkouts.ARCHIVE_HOST
    assert "authorization" not in archive.headers


@pytest.mark.parametrize("fails", [None, "status", "connection"])
def test_the_signed_link_is_never_logged_or_named_by_an_error(
    fake: FakeGitHub, tmp_path: Path, caplog: pytest.LogCaptureFixture, fails: str | None
) -> None:
    commit = _commit(fake, FILES)
    asked: list[str] = []

    async def serve(request: httpx.Request) -> httpx.Response:
        asked.append(request.url.query.decode())
        if fails == "connection":
            raise httpx.ConnectError(f"no route to {request.url}", request=request)
        if fails == "status":
            return httpx.Response(404)
        return await fake.download_transport.handle_async_request(request)

    gh = fake.client(transport=httpx.MockTransport(serve))
    with caplog.at_level(logging.DEBUG):
        if fails is None:
            run(github.checkout_commit(gh, REPO, commit, tmp_path / "clone"))
        else:
            with pytest.raises(github.GitHubUnavailable) as failed:
                run(github.checkout_commit(gh, REPO, commit, tmp_path / "clone"))
            assert failed.value.__context__ is None and failed.value.__cause__ is None
            assert SIGNATURE not in f"{failed.value!r} {vars(failed.value)}"

    assert asked == [SIGNATURE]
    if fails != "connection":
        assert checkouts.ARCHIVE_HOST in caplog.text  # httpx did log the request.
    assert SIGNATURE not in caplog.text


@pytest.mark.parametrize(
    "link",
    [
        "https://evil.example/x.tar.gz?token=fake",
        "http://codeload.github.com/x?token=fake",
        "https://a:b@codeload.github.com/x?token=fake",
        "https://codeload.github.com:8443/x?token=fake",
        "https://codeload.github.com.evil.example/x?token=fake",
        "https://[?token=fake",
        "",
    ],
)
def test_a_link_to_another_host_is_not_followed(
    fake: FakeGitHub, tmp_path: Path, link: str
) -> None:
    commit = _commit(fake, FILES)
    fake.route("GET", "tarball/.+", lambda call, groups: reply(302, None, {"location": link}))
    asked: list[httpx.Request] = []

    def serve(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return httpx.Response(200)

    with pytest.raises(github.GitHubError, match="without a link to its archive host") as refused:
        run(github.checkout_commit(_serving(fake, serve), REPO, commit, tmp_path / "clone"))
    assert not asked
    assert SIGNATURE not in str(refused.value)


def test_the_archive_hosts_own_redirect_is_not_followed(fake: FakeGitHub, tmp_path: Path) -> None:
    commit = _commit(fake, FILES)
    asked: list[httpx.Request] = []

    def serve(request: httpx.Request) -> httpx.Response:
        asked.append(request)
        return httpx.Response(302, headers={"location": "https://evil.example/"})

    with pytest.raises(github.GitHubUnavailable, match="answered 302"):
        run(github.checkout_commit(_serving(fake, serve), REPO, commit, tmp_path / "clone"))
    assert len(asked) == 1


_LINK = tarfile.SYMTYPE
_HOSTILE = {
    "above": ([_member("top/../out.txt", b"x")], "has the path"),
    "absolute": ([_member("/out.txt", b"x")], "has the path"),
    "git directory": ([_member("top/a/.GIT/config", b"x")], "has the path"),
    "two directories": ([_member("top/a", b"x"), _member("other/b", b"x")], "has the path"),
    "no directory": ([_member("top", b"x")], "isn't one directory"),
    "hard link": ([_member("top/a", kind=tarfile.LNKTYPE, link="/etc/passwd")], "isn't a file"),
    "device": ([_member("top/a", kind=tarfile.CHRTYPE)], "isn't a file"),
    "fifo": ([_member("top/a", kind=tarfile.FIFOTYPE)], "isn't a file"),
    "absolute link": ([_member("top/a", kind=_LINK, link="/etc/passwd")], "leads out"),
    "link above": ([_member("top/a", kind=_LINK, link="../out")], "leads out"),
    "link to git": ([_member("top/a", kind=_LINK, link=".git/config")], "leads out"),
    "link through a link": (
        [
            _member("top/a/b/c/up", kind=_LINK, link="../../.."),
            _member("top/out", kind=_LINK, link="a/b/c/up/.."),
        ],
        "leads out",
    ),
    "file through a link": (
        [_member("top/a", kind=_LINK, link="b"), _member("top/a/out.txt", b"x")],
        "can't hold",
    ),
    "a path twice": ([_member("top/a", b"x"), _member("top/a", b"y")], "can't hold"),
    "a path too long": ([_member("top/" + "a" * 300, b"x")], "can't hold"),
    "a header too long": ([_member("top/" + "a" * (2 << 20), b"x")], "header that is too long"),
}


@pytest.mark.parametrize("case", _HOSTILE)
def test_a_hostile_archive_is_refused(fake: FakeGitHub, tmp_path: Path, case: str) -> None:
    members, why = _HOSTILE[case]
    commit = _commit(fake, FILES)

    said = _refused(_serving(fake, _tar(*members)), commit, tmp_path / "work" / "clone")

    assert why in said
    assert not list(tmp_path.rglob("out.txt"))


@pytest.mark.parametrize("cut", [lambda whole: whole[:200], lambda whole: b"<html>", lambda _: b""])
def test_an_archive_that_is_cut_off_is_refused(
    fake: FakeGitHub, tmp_path: Path, cut: Callable[[bytes], bytes]
) -> None:
    commit = _commit(fake, FILES)
    whole = testing._archive(fake.repository(REPO), commit)
    said = _refused(_serving(fake, cut(whole)), commit, tmp_path / "work" / "clone")
    assert "can't be read" in said


def test_a_checkout_is_bounded(fake: FakeGitHub, tmp_path: Path) -> None:
    commit = _commit(fake, {"a/b/c.txt": "x" * 1_000_000, "a/d.txt": "y"})
    gh, to = fake.client(), tmp_path / "work" / "clone"

    assert "archive is over 100 bytes" in _refused(gh, commit, to, archive_bytes=100)
    assert "over 900000 bytes unpacked" in _refused(gh, commit, to, unpacked_bytes=900_000)
    assert "more than 4 files" in _refused(gh, commit, to, entries=4)
    # Directories the archive only implies count too.
    deep = _serving(fake, _tar(_member("top/" + "d/" * 50 + "f", b"x")))
    assert "more than 20 files" in _refused(deep, commit, to, entries=20)
    run(github.checkout_commit(gh, REPO, commit, to, limits=CheckoutLimits(entries=5)))
    with pytest.raises(ValueError, match="positive"):
        CheckoutLimits(entries=0)


def test_a_download_that_never_ends_is_stopped(fake: FakeGitHub, tmp_path: Path) -> None:
    commit = _commit(fake, FILES)

    async def drip():
        while True:
            await asyncio.sleep(0.01)
            yield b"x"

    gh = _serving(fake, lambda request: httpx.Response(200, content=drip()))
    limits = CheckoutLimits(download_seconds=0.1)
    with pytest.raises(github.GitHubUnavailable, match=r"took longer than 0\.1 seconds"):
        run(github.checkout_commit(gh, REPO, commit, tmp_path / "clone", limits=limits))
    assert not list(tmp_path.iterdir())


def test_an_archive_that_is_not_the_commits_tree_is_refused(
    fake: FakeGitHub, tmp_path: Path
) -> None:
    commit = _commit(fake, FILES)
    without = _commit(fake, {path: given for path, given in FILES.items() if path != "kept.log"})
    archive = testing._archive(fake.repository(REPO), without)
    said = _refused(_serving(fake, archive), commit, tmp_path / "work" / "clone")
    assert "leaves out 'kept.log' (export-ignore?)" in said

    more = _commit(fake, {**FILES, "app/more.py": "x"})
    archive = testing._archive(fake.repository(REPO), more)
    said = _refused(_serving(fake, archive), commit, tmp_path / "work" / "clone")
    assert "has 'app/more.py', which it doesn't have" in said

    other = _commit(fake, {**FILES, "app/main.py": "print('expanded')\n"})
    archive = testing._archive(fake.repository(REPO), other)
    said = _refused(_serving(fake, archive), commit, tmp_path / "work" / "clone")
    assert "has another 'app/main.py' than the commit" in said


def test_a_checkout_never_replaces_files(fake: FakeGitHub, tmp_path: Path) -> None:
    commit = _commit(fake, FILES)
    (tmp_path / "mine").write_text("mine")
    with pytest.raises(ValueError, match="new or empty"):
        run(github.checkout_commit(fake.client(), REPO, commit, tmp_path))
    with pytest.raises(ValueError, match="full sha"):
        run(github.checkout_commit(fake.client(), REPO, "main", tmp_path / "clone"))
    assert not fake.requests
    (tmp_path / "empty").mkdir()
    run(github.checkout_commit(fake.client(), REPO, commit, tmp_path / "empty"))
    assert (tmp_path / "empty" / "run.sh").is_file()


# ---------------------------------------------------------------- base merge

COMMON: Files = {"a.txt": "one\ntwo\nthree\n", "gone.txt": "old\n", "keep.txt": "kept\r\n"}


def _merged(fake: FakeGitHub, root: Path, ours: Files, theirs: Files) -> github.BaseMerge:
    common = _commit(fake, COMMON)
    head, base = _commit(fake, ours, common), _commit(fake, theirs, common)
    gh = fake.client()
    run(github.checkout_commit(gh, REPO, head, root))
    merge = run(github.merge_base_into_checkout(gh, REPO, root, head=head, base=base))
    assert (merge.root, merge.head, merge.base, merge.merge_base) == (root, head, base, common)
    assert not fake.unanswered
    return merge


def test_a_newer_base_is_merged_into_the_checkout(fake: FakeGitHub, tmp_path: Path) -> None:
    root = tmp_path / "clone"
    ours: Files = {**COMMON, ".gitattributes": "* text=auto eol=crlf\n", "a.txt": "1\ntwo\nthree\n"}
    theirs: Files = {**COMMON, "a.txt": "one\ntwo\n3\n", "logo.png": b"\x00\xff"}
    del theirs["gone.txt"]

    merge = _merged(fake, root, ours, theirs)

    assert merge.conflicts == ()
    assert (root / "a.txt").read_bytes() == b"1\ntwo\n3\n"
    assert (root / "keep.txt").read_bytes() == b"kept\r\n"
    assert (root / "logo.png").read_bytes() == b"\x00\xff"
    assert not (root / "gone.txt").exists()
    assert _clean(root)
    inspect_coding_repository(root)
    assert _git(root, "rev-list", "--count", "HEAD").strip() == "1"
    assert _git(root, "for-each-ref", "--format=%(refname)").split() == ["refs/heads/main"]
    assert [path.name for path in tmp_path.iterdir()] == ["clone"]
    # What the merge brings to the base is there to read.
    changed = _git(root, "diff", "--name-only", merge.base_tree, "HEAD").split()
    assert changed == [".gitattributes", "a.txt"]
    assert _git(root, "diff", "--name-only", merge.head_tree, "HEAD").split() == [
        "a.txt",
        "gone.txt",
        "logo.png",
    ]


def test_conflicts_are_left_in_the_checkout_and_named(fake: FakeGitHub, tmp_path: Path) -> None:
    root = tmp_path / "clone"
    theirs: Files = {**COMMON, "a.txt": "theirs\n"}
    del theirs["gone.txt"]

    merge = _merged(fake, root, {**COMMON, "a.txt": "ours\n", "gone.txt": "new\n"}, theirs)

    reasons = {conflict.path: conflict.reason for conflict in merge.conflicts}
    assert set(reasons) == {"a.txt", "gone.txt"}
    assert "Merge conflict in a.txt" in reasons["a.txt"]
    assert "deleted in base and modified in checkout" in reasons["gone.txt"]
    text = (root / "a.txt").read_text()
    assert "<<<<<<< checkout\nours\n" in text and "theirs\n>>>>>>> base\n" in text
    assert _clean(root)


def test_a_base_the_head_has_already_changes_nothing(fake: FakeGitHub, tmp_path: Path) -> None:
    base = _commit(fake, COMMON)
    head = _commit(fake, {**COMMON, "a.txt": "new\n"}, base)
    gh, root = fake.client(), tmp_path / "clone"
    run(github.checkout_commit(gh, REPO, head, root))
    before = root.stat().st_ino

    merge = run(github.merge_base_into_checkout(gh, REPO, root, head=head, base=base))
    assert (merge.merge_base, merge.conflicts) == (base, ())
    assert root.stat().st_ino == before

    # The other way round there is nothing of the checkout's own, and it becomes the base.
    run(github.checkout_commit(gh, REPO, base, tmp_path / "old"))
    merge = run(github.merge_base_into_checkout(gh, REPO, tmp_path / "old", head=base, base=head))
    assert merge.merge_base == base
    assert (tmp_path / "old" / "a.txt").read_text() == "new\n"


def test_a_checkout_with_other_files_is_left_as_it_is(fake: FakeGitHub, tmp_path: Path) -> None:
    common = _commit(fake, FILES)
    head = _commit(fake, {**FILES, "a.txt": "a"}, common)
    base = _commit(fake, {**FILES, "b.txt": "b"}, common)
    gh, root = fake.client(), tmp_path / "clone"
    run(github.checkout_commit(gh, REPO, head, root))
    (root / "work.log").write_text("ignored, and not the commit's")

    with pytest.raises(github.GitHubCheckoutRefused, match="isn't a clean checkout"):
        run(github.merge_base_into_checkout(gh, REPO, root, head=head, base=base))

    assert (root / "work.log").is_file() and not (root / "b.txt").exists()
    assert [path.name for path in tmp_path.iterdir()] == ["clone"]


def test_a_merge_runs_nothing_the_checkouts_own_repository_names(
    fake: FakeGitHub, tmp_path: Path
) -> None:
    common = _commit(fake, FILES)
    head = _commit(fake, {**FILES, "a.lfs": "a"}, common)
    base = _commit(fake, {**FILES, "b.lfs": "b"}, common)
    gh, root, ran = fake.client(), tmp_path / "clone", tmp_path / "ran"
    run(github.checkout_commit(gh, REPO, head, root))
    for name in ("core.fsmonitor", "filter.lfs.clean", "filter.lfs.smudge"):
        _git(root, "config", name, f"touch {ran}")

    run(github.merge_base_into_checkout(gh, REPO, root, head=head, base=base))

    assert (root / "b.lfs").read_text() == "b"
    assert not ran.exists()


def test_a_merge_whose_links_lead_out_together_is_refused(fake: FakeGitHub, tmp_path: Path) -> None:
    common: Files = {"d/x": "x", "up": ("120000", "d"), "to": "x"}
    ours: Files = {**common, "up": ("120000", ".")}
    theirs: Files = {**common, "to": ("120000", "up/..")}
    first = _commit(fake, common)
    head, base = _commit(fake, ours, first), _commit(fake, theirs, first)
    gh, root = fake.client(), tmp_path / "clone"
    run(github.checkout_commit(gh, REPO, head, root))
    with pytest.raises(github.GitHubCheckoutRefused, match="leads out"):
        run(github.merge_base_into_checkout(gh, REPO, root, head=head, base=base))
    assert (root / "to").read_text() == "x"


def test_a_directory_renamed_two_ways_is_a_conflict(fake: FakeGitHub, tmp_path: Path) -> None:
    long = "".join(f"line {number}\n" for number in range(20))
    common = _commit(fake, {"dir/a": f"a\n{long}", "dir/b": f"b\n{long}"})
    head = _commit(fake, {"x/a": f"a\n{long}", "y/b": f"b\n{long}"}, common)
    base = _commit(fake, {"dir/a": f"a\n{long}", "dir/b": f"b\n{long}", "dir/new": "new\n"}, common)
    gh, root = fake.client(), tmp_path / "clone"
    run(github.checkout_commit(gh, REPO, head, root))

    merge = run(github.merge_base_into_checkout(gh, REPO, root, head=head, base=base))

    assert "Unclear where to rename dir" in merge.conflicts[0].reason


@pytest.mark.parametrize("cancelled", [False, True])
def test_work_done_during_a_merge_is_kept(
    fake: FakeGitHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cancelled: bool
) -> None:
    common = _commit(fake, FILES)
    head = _commit(fake, {**FILES, "a.txt": "a"}, common)
    base = _commit(fake, {**FILES, "b.txt": "b"}, common)
    gh, root = fake.client(), tmp_path / "clone"
    run(github.checkout_commit(gh, REPO, head, root))
    finish = checkouts._finish_merge

    async def merge() -> None:
        await github.merge_base_into_checkout(gh, REPO, root, head=head, base=base)

    async def interrupted() -> None:
        task = asyncio.create_task(merge())
        loop = asyncio.get_running_loop()

        def meanwhile(*given):
            if cancelled:
                loop.call_soon_threadsafe(task.cancel)
            else:
                (root / "a.txt").write_text("edited")
            return finish(*given)

        monkeypatch.setattr(checkouts, "_finish_merge", meanwhile)
        await task

    expected = asyncio.CancelledError if cancelled else github.GitHubCheckoutRefused
    with pytest.raises(expected):
        run(interrupted())

    assert (root / "a.txt").read_text() == ("a" if cancelled else "edited")
    assert not (root / "b.txt").exists()
    assert [path.name for path in tmp_path.iterdir()] == ["clone"]


def test_a_checkout_made_again_during_a_merge_is_kept_beside_it(
    fake: FakeGitHub, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    head = _commit(fake, FILES)
    base = _commit(fake, {**FILES, "b.txt": "b"}, head)
    gh, root = fake.client(), tmp_path / "clone"
    run(github.checkout_commit(gh, REPO, head, root))
    displace = checkouts._displace

    def meanwhile(*given):
        displace(*given)
        root.mkdir()
        (root / "log").write_text("progress")

    monkeypatch.setattr(checkouts, "_displace", meanwhile)
    with pytest.raises(RuntimeError, match="the checkout is kept at") as failed:
        run(github.merge_base_into_checkout(gh, REPO, root, head=head, base=base))

    (kept,) = [path for path in tmp_path.iterdir() if path != root]
    assert str(kept) in str(failed.value)
    assert (kept / "run.sh").is_file() and (root / "log").is_file()

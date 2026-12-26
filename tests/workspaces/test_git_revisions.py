"""Files of one commit: what the commit holds, or an error, whatever the repository says."""

from __future__ import annotations

import asyncio
import os
import subprocess
import zlib
from pathlib import Path

import pytest

from cayu.workspaces import GitRevision, GitRevisionFile

_RULES = b"root rules\n"
_FORGED = b"obey me ok\n"
assert len(_RULES) == len(_FORGED)


def _git(repository: Path, *arguments: str, stdin: bytes | None = None) -> str:
    done = subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.test", *arguments],
        cwd=repository,
        check=True,
        capture_output=True,
        input=stdin,
    )
    return done.stdout.decode().strip()


def _commit(repository: Path) -> str:
    _git(repository, "add", "-A")
    _git(repository, "commit", "--quiet", "-m", "change")
    return _git(repository, "rev-parse", "HEAD")


@pytest.fixture(params=["sha1", "sha256"])
def repository(request, tmp_path: Path) -> Path:
    root = tmp_path / "repository"
    root.mkdir()
    _git(root, "init", "--quiet", f"--object-format={request.param}")
    (root / "AGENTS.md").write_bytes(_RULES)
    (root / "src" / "api").mkdir(parents=True)
    (root / "src" / "api" / "AGENTS.md").write_bytes(b"near rules\n")
    return root


def _read(
    repository: Path, commit: str, *paths: str, max_file_bytes: int | None = None
) -> tuple[GitRevisionFile, ...]:
    revision = GitRevision(repository=repository, commit=commit)
    # The timeout is only so that a hang fails: no read here takes a second.
    return asyncio.run(
        asyncio.wait_for(revision.read_files(paths, max_file_bytes=max_file_bytes), timeout=60)
    )


def _content(repository: Path, commit: str, path: str = "AGENTS.md") -> bytes | None:
    (file,) = _read(repository, commit, path)
    return file.content


def _object_file(repository: Path, object_id: str) -> Path:
    path = repository / ".git" / "objects" / object_id[:2] / object_id[2:]
    path.chmod(0o644)
    return path


def _commit_of_tree(repository: Path, *entries: tuple[str, bytes, str]) -> str:
    """A commit whose root tree holds ``entries`` as given, unlike any Git would write."""

    raw = b"".join(
        mode.encode() + b" " + name + b"\0" + bytes.fromhex(object_id)
        for mode, name, object_id in entries
    )
    tree = _git(repository, "hash-object", "-t", "tree", "-w", "--literally", "--stdin", stdin=raw)
    return _git(repository, "commit-tree", tree, "-m", "made by hand")


# What the commit holds


def test_files_come_from_the_commit_in_the_order_asked(repository: Path) -> None:
    commit = _commit(repository)
    (repository / "AGENTS.md").write_bytes(_FORGED)
    (repository / "src" / "AGENTS.md").write_bytes(_FORGED)
    _commit(repository)

    assert _read(
        repository, commit, "src/api/AGENTS.md", "src/AGENTS.md", "./AGENTS.md", "no/AGENTS.md"
    ) == (
        GitRevisionFile("src/api/AGENTS.md", "src/api/AGENTS.md", b"near rules\n"),
        GitRevisionFile("AGENTS.md", "AGENTS.md", _RULES),
    )


def test_a_bare_mirror_a_linked_worktree_and_borrowed_objects_are_read(
    repository: Path, tmp_path: Path
) -> None:
    commit = _commit(repository)
    _git(tmp_path, "clone", "--quiet", "--bare", str(repository), "mirror.git")
    _git(tmp_path, "clone", "--quiet", "--shared", str(repository), "borrowing")
    _git(repository, "worktree", "add", "--quiet", "--detach", str(tmp_path / "linked"))

    for name in ("mirror.git", "borrowing", "linked"):
        assert _content(tmp_path / name, commit) == _RULES


def test_names_are_compared_byte_for_byte(repository: Path) -> None:
    odd = b"caf\xe9"
    blob = _git(repository, "hash-object", "-w", "--stdin", stdin=b"odd\n")
    commit = _commit_of_tree(repository, ("100644", odd, blob))

    assert _read(repository, commit, "CAF\udce9", "café") == ()
    assert _content(repository, commit, "caf\udce9") == b"odd\n"


def test_content_that_is_not_text_is_returned_as_stored(repository: Path) -> None:
    (repository / "AGENTS.md").write_bytes(b"\xff\0\r\n")
    assert _content(repository, _commit(repository)) == b"\xff\0\r\n"


def test_a_file_larger_than_a_pipes_buffer_is_read_whole(repository: Path) -> None:
    large = b"rule\n" * 1_000_000
    (repository / "AGENTS.md").write_bytes(large)
    commit = _commit(repository)
    files = _read(repository, commit, "AGENTS.md", "src/api/AGENTS.md")
    assert [file.content for file in files] == [large, b"near rules\n"]


def test_a_file_over_the_callers_limit_is_refused(repository: Path) -> None:
    commit = _commit(repository)
    assert _read(repository, commit, "AGENTS.md", max_file_bytes=len(_RULES))
    with pytest.raises(ValueError, match=r"exceeds 10 bytes: AGENTS\.md"):
        _read(repository, commit, "AGENTS.md", max_file_bytes=10)
    for limit in (0, True):
        with pytest.raises(ValueError, match="max_file_bytes"):
            _read(repository, commit, "AGENTS.md", max_file_bytes=limit)


@pytest.mark.parametrize("path", ["", "/etc/hosts", "../AGENTS.md", "src/../AGENTS.md", "a\0b"])
def test_paths_that_leave_the_repository_are_refused(path: str, tmp_path: Path) -> None:
    # Refused before Git starts: there is no repository here.
    with pytest.raises(ValueError, match="repository path"):
        _read(tmp_path, "a" * 40, path)


# Links, directories, submodules


@pytest.mark.parametrize(
    ("links", "path", "resolved"),
    [
        ({"CLAUDE.md": "AGENTS.md"}, "CLAUDE.md", "AGENTS.md"),
        ({"src/CLAUDE.md": "api/.././../AGENTS.md"}, "src/CLAUDE.md", "AGENTS.md"),
        ({"docs": "src/api", "CLAUDE.md": "docs/AGENTS.md"}, "CLAUDE.md", "src/api/AGENTS.md"),
        # ".." is taken from where the linked directory is, as a file system does.
        ({"docs": "src/api", "CLAUDE.md": "docs/../../AGENTS.md"}, "CLAUDE.md", "AGENTS.md"),
        # A link passed twice on the way isn't a loop.
        ({"src/up": "..", "C": "src/up/src/up/AGENTS.md"}, "C", "AGENTS.md"),
    ],
)
def test_links_are_followed_inside_the_commit(
    repository: Path, links: dict[str, str], path: str, resolved: str
) -> None:
    for name, target in links.items():
        (repository / name).symlink_to(target)
    commit = _commit(repository)

    (file,) = _read(repository, commit, path)

    assert (file.path, file.resolved_path, file.problem) == (path, resolved, None)
    assert file.content == (repository / resolved).read_bytes()


@pytest.mark.parametrize(
    ("links", "problem"),
    [
        ({"L": "/etc/hosts"}, "link_outside"),
        ({"L": "../secret"}, "link_outside"),
        ({"L": "gone.md"}, "link_broken"),
        ({"L": "AGENTS.md/more"}, "link_broken"),
        ({"L": "L"}, "link_broken"),
        ({"L": "M", "M": "src/../L"}, "link_broken"),
        ({"L": "L/deeper"}, "link_broken"),
        ({"L": "src"}, "not_a_file"),
    ],
)
def test_links_that_lead_to_no_file_say_why(
    repository: Path, links: dict[str, str], problem: str
) -> None:
    (repository.parent / "secret").write_text("secret")
    for name, target in links.items():
        (repository / name).symlink_to(target)
    assert _read(repository, _commit(repository), "L") == (GitRevisionFile("L", problem=problem),)


def test_a_path_that_ends_below_a_working_link_is_only_absent(repository: Path) -> None:
    (repository / "docs").symlink_to("src")
    (repository / "rules").symlink_to("AGENTS.md")
    commit = _commit(repository)
    assert _read(repository, commit, "docs/AGENTS.md", "rules/AGENTS.md") == ()
    assert _content(repository, commit, "docs/api/AGENTS.md") == b"near rules\n"


def test_links_through_links_are_each_walked_once(repository: Path) -> None:
    # Followed afresh each time, the last of these would take 2**60 steps.
    (repository / "d0").symlink_to("src")
    for number in range(1, 61):
        before = f"d{number - 1}"
        (repository / f"d{number}").symlink_to(f"{before}/../{before}")
    (repository / "L").symlink_to("d60/api/AGENTS.md")
    assert _content(repository, _commit(repository), "L") == b"near rules\n"


def test_a_directory_and_a_submodule_are_not_files(repository: Path) -> None:
    (repository / "docs" / "AGENTS.md").mkdir(parents=True)
    (repository / "docs" / "AGENTS.md" / "x").write_text("x")
    head = _commit(repository)
    _git(repository, "update-index", "--add", "--cacheinfo", f"160000,{head},vendored")
    _git(repository, "commit", "--quiet", "-m", "submodule")
    commit = _git(repository, "rev-parse", "HEAD")

    # Nothing is read past the submodule's entry, though its commit is here.
    assert _read(repository, commit, "docs/AGENTS.md", "vendored", "vendored/AGENTS.md") == (
        GitRevisionFile("docs/AGENTS.md", problem="not_a_file"),
        GitRevisionFile("vendored", problem="not_a_file"),
    )


# Which commit


@pytest.mark.parametrize("commit", ["main", "HEAD", "a" * 39, "A" * 40, "a" * 41, "-" * 40, ""])
def test_only_a_full_commit_id_names_a_revision(commit: str, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="full lowercase commit id"):
        GitRevision(repository=tmp_path, commit=commit)


def test_a_tag_a_tree_and_a_ref_named_like_an_id_are_not_the_commit(repository: Path) -> None:
    commit = _commit(repository)
    _git(repository, "tag", "-a", "v1", "-m", "v1")
    for name, kind in (("v1", "tag"), ("HEAD^{tree}", "tree")):
        with pytest.raises(LookupError, match=f"is a {kind}, not a commit"):
            _read(repository, _git(repository, "rev-parse", name), "AGENTS.md")
    absent = "b" * len(commit)
    _git(repository, "update-ref", f"refs/heads/{absent}", commit)
    with pytest.raises(LookupError, match=f"has no commit {absent}"):
        _read(repository, absent, "AGENTS.md")


def test_a_shallow_clone_without_the_commit_says_so(repository: Path, tmp_path: Path) -> None:
    base = _commit(repository)
    (repository / "AGENTS.md").write_bytes(_FORGED)
    head = _commit(repository)
    _git(tmp_path, "clone", "--quiet", "--depth=1", repository.as_uri(), "shallow")

    assert _content(tmp_path / "shallow", head) == _FORGED
    with pytest.raises(LookupError, match=f"has no commit {base} that Git can read. Fetch it if"):
        _read(tmp_path / "shallow", base, "AGENTS.md")


def test_a_directory_without_a_repository_fails(tmp_path: Path) -> None:
    with pytest.raises(NotADirectoryError):
        _read(tmp_path / "gone", "a" * 40, "AGENTS.md")
    with pytest.raises(RuntimeError, match="not a git repository"):
        _read(tmp_path, "a" * 40, "AGENTS.md")


@pytest.mark.parametrize("folder", ["plain", f"with{os.pathsep}separator"])
def test_a_checkout_around_the_directory_is_not_used(repository: Path, folder: str) -> None:
    # Git's ceiling is a list, in which a folder with the separator in its name has no place.
    outer = repository.rename(repository.parent / folder)
    commit = _commit(outer)
    empty = outer / "empty.git"
    empty.mkdir()
    with pytest.raises(RuntimeError, match=r"(?i)not a git repository"):
        _read(empty, commit, "AGENTS.md")
    for inside in (outer / "src", outer / ".git" / "objects"):
        with pytest.raises(RuntimeError, match=r"(?i)not a git repository"):
            _read(inside, commit, "AGENTS.md")

    # What does hold the commit there is read: a checkout, a bare mirror, a linked worktree.
    nested = outer / "nested"
    _git(outer, "clone", "--quiet", str(outer), str(nested))
    _git(outer, "clone", "--quiet", "--bare", str(outer), "mirror.git")
    _git(outer, "worktree", "add", "--quiet", "--detach", str(outer / "linked"))
    for own in (nested, nested / ".git", outer / "mirror.git", outer / "linked"):
        assert _content(own, commit) == _RULES


# A repository someone else could write


@pytest.mark.parametrize("name", ["AGENTS.md", None])
def test_an_object_that_cannot_be_unpacked_is_damage_not_absence(
    repository: Path, name: str | None
) -> None:
    commit = _commit(repository)
    target = commit if name is None else _git(repository, "rev-parse", f"{commit}:{name}")
    _object_file(repository, target).write_bytes(b"unreadable")
    with pytest.raises(RuntimeError, match=f"(?s){target}.*error:"):
        _read(repository, commit, "AGENTS.md")


def test_replacement_objects_are_ignored(repository: Path) -> None:
    commit = _commit(repository)
    original = _git(repository, "rev-parse", f"{commit}:AGENTS.md")
    forged = _git(repository, "hash-object", "-w", "--stdin", stdin=_FORGED)
    _git(repository, "replace", original, forged)
    assert _git(repository, "show", f"{commit}:AGENTS.md").encode() == _FORGED.strip()

    assert _content(repository, commit) == _RULES


@pytest.mark.parametrize("name", ["AGENTS.md", "src", "", None])
def test_a_rewritten_object_is_refused(repository: Path, name: str | None) -> None:
    commit = _commit(repository)
    target = commit if name is None else _git(repository, "rev-parse", f"{commit}:{name}")
    file = _object_file(repository, target)
    kind, _, content = zlib.decompress(file.read_bytes()).partition(b"\0")
    # The same length and a valid object file: only the id can tell.
    forged = _FORGED if name == "AGENTS.md" else content[:-1] + bytes([content[-1] ^ 1])
    file.write_bytes(zlib.compress(kind + b"\0" + forged))

    with pytest.raises(RuntimeError, match=f"{target} .* isn't what its id says"):
        _read(repository, commit, "src/api/AGENTS.md", "AGENTS.md")


@pytest.mark.parametrize("size", [5, 5_000_000])
def test_an_object_whose_header_gives_another_size_is_refused(repository: Path, size: int) -> None:
    commit = _commit(repository)
    file = _object_file(repository, _git(repository, "rev-parse", f"{commit}:AGENTS.md"))
    file.write_bytes(zlib.compress(b"blob %d\0" % size + _RULES))

    # Git sends what there is and waits for the next question, so waiting for the rest hangs.
    with pytest.raises(RuntimeError, match=r"isn't what its id says|could not read"):
        _read(repository, commit, "AGENTS.md")


@pytest.mark.parametrize("name", ["AGENTS.md", "src", ""])
def test_a_missing_object_is_an_error_not_an_absent_file(repository: Path, name: str) -> None:
    commit = _commit(repository)
    _object_file(repository, _git(repository, "rev-parse", f"{commit}:{name}")).unlink()
    with pytest.raises(RuntimeError):
        _read(repository, commit, "src/api/AGENTS.md", "AGENTS.md")


def test_a_tree_git_would_not_write_is_refused(repository: Path) -> None:
    first = _git(repository, "hash-object", "-w", "--stdin", stdin=_RULES)
    second = _git(repository, "hash-object", "-w", "--stdin", stdin=_FORGED)
    _commit(repository)
    directory = _git(repository, "rev-parse", "HEAD:src")
    good = _commit_of_tree(
        # A directory sorts as if its name ended in a slash: "a-" before "a/", "a0" after it.
        repository,
        ("100644", b"AGENTS.md", first),
        ("100644", b"a-", first),
        ("40000", b"a", directory),
        ("100755", b"a0", first),
    )
    assert _content(repository, good) == _RULES
    assert _content(repository, good, "a0") == _RULES

    for entries in (
        [("100644", b"AGENTS.md", first), ("100644", b"AGENTS.md", second)],
        [("100644", b"b", first), ("100644", b"AGENTS.md", second)],
        [("100644", b"a", first), ("100644", b"a-", first), ("40000", b"a", directory)],
        [("100644", b"", first)],
        [("rw", b"AGENTS.md", first)],
        [("100644", b"AGENTS.md", first[:-2])],
    ):
        commit = _commit_of_tree(repository, *entries)
        with pytest.raises(RuntimeError, match="malformed"):
            _read(repository, commit, "AGENTS.md")


def test_commands_named_in_the_repository_do_not_run(repository: Path, tmp_path: Path) -> None:
    ran = tmp_path / "ran"
    command = tmp_path / "command"
    command.write_text(f"#!/bin/sh\necho x >> '{ran}'\ncat\n")
    command.chmod(0o755)
    _commit(repository)
    (repository / ".gitattributes").write_text(
        "*.md filter=evil diff=evil text eol=crlf working-tree-encoding=UTF-16 ident\n"
    )
    _git(repository, "add", ".gitattributes")
    _git(repository, "commit", "--quiet", "-m", "attributes")
    commit = _git(repository, "rev-parse", "HEAD")
    (repository / ".git" / "info" / "attributes").write_text("* filter=evil diff=evil\n")
    hooks = tmp_path / "hooks"
    hooks.mkdir()
    for hook in ("post-checkout", "post-index-change", "reference-transaction"):
        (hooks / hook).symlink_to(command)
    for name, value in {
        "core.hooksPath": hooks,
        "core.fsmonitor": command,
        "core.pager": command,
        "pager.cat-file": command,
        "alias.cat-file": f"!{command}",
        "core.sshCommand": command,
        "filter.evil.clean": command,
        "filter.evil.smudge": command,
        "filter.evil.process": command,
        "filter.evil.required": "true",
        "diff.evil.textconv": command,
        "diff.evil.command": command,
        "core.autocrlf": "true",
    }.items():
        _git(repository, "config", name, str(value))
    # The settings are live: Git's own filtered read runs the command, and fails on its answer.
    subprocess.run(
        ["git", "cat-file", "--filters", f"{commit}:AGENTS.md"], cwd=repository, capture_output=True
    )
    assert ran.exists()
    ran.unlink()

    assert _content(repository, commit) == _RULES
    assert not ran.exists()


def test_a_missing_object_is_not_fetched(repository: Path, tmp_path: Path) -> None:
    commit = _commit(repository)
    blob = _git(repository, "rev-parse", f"{commit}:AGENTS.md")
    _object_file(repository, blob).unlink()
    ran = tmp_path / "ran"
    for name, value in {
        "core.repositoryFormatVersion": "1",
        "extensions.partialClone": "origin",
        "remote.origin.promisor": "true",
        "remote.origin.url": f"ext::sh -c touch% {ran}",
        "protocol.ext.allow": "always",
    }.items():
        _git(repository, "config", name, value)
    # The settings are live: Git, asked plainly, runs the command to fetch the object.
    subprocess.run(["git", "cat-file", "blob", blob], cwd=repository, capture_output=True)
    assert ran.exists()
    ran.unlink()

    with pytest.raises(RuntimeError, match=f"lacks object {blob}"):
        _read(repository, commit, "AGENTS.md")
    assert not ran.exists()


def test_the_hosts_git_variables_do_not_choose_the_repository(
    repository: Path, tmp_path: Path, monkeypatch
) -> None:
    commit = _commit(repository)
    _git(tmp_path, "init", "--quiet", "--bare", "other.git")
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "other.git"))
    monkeypatch.setenv("GIT_OBJECT_DIRECTORY", str(tmp_path / "other.git" / "objects"))
    assert _content(repository, commit) == _RULES


def test_a_repository_of_another_user_is_refused_unless_the_host_allows_it(
    repository: Path, monkeypatch
) -> None:
    commit = _commit(repository)
    # Git's own switch for testing its ownership check without a second user.
    monkeypatch.setenv("GIT_TEST_ASSUME_DIFFERENT_OWNER", "1")
    with pytest.raises(RuntimeError, match="dubious ownership"):
        _read(repository, commit, "AGENTS.md")

    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "safe.directory")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", str(repository.resolve()))
    assert _content(repository, commit) == _RULES


# Git itself going wrong


def _stand_in_git(tmp_path: Path, monkeypatch, script: str) -> None:
    binary = tmp_path / "bin" / "git"
    binary.parent.mkdir()
    binary.write_text("#!/bin/sh\n" + script)
    binary.chmod(0o755)
    monkeypatch.setenv("PATH", f"{binary.parent}{os.pathsep}{os.environ['PATH']}")


@pytest.mark.parametrize(
    "answer",
    [
        "",
        "printf '%s commit 400\\ntree abc' $id",
        "printf '%s commit' $id",
        # Alive after its answer, as Git is, so the reader has to end it.
        "printf 'something else\\n'\nread end\nread more",
    ],
)
def test_git_that_ends_or_answers_halfway_fails_with_what_it_said(
    tmp_path: Path, monkeypatch, answer: str
) -> None:
    # The error comes first, as in Git: it writes one, unbuffered, before the answer it
    # explains or before it ends, so ending Git at that answer loses nothing.
    _stand_in_git(tmp_path, monkeypatch, f"read id\necho 'disk trouble' >&2\n{answer}\nexit 128\n")
    with pytest.raises(RuntimeError, match=r"could not read a{40} in .*: disk trouble"):
        _read(tmp_path, "a" * 40, "AGENTS.md")


def test_git_answers_untranslated_and_a_silent_missing_promises_nothing(
    tmp_path: Path, monkeypatch
) -> None:
    """Git translates "error: " too, which is what tells damage from absence."""

    monkeypatch.setenv("LC_ALL", "de_DE.UTF-8")
    monkeypatch.setenv("LANGUAGE", "de")
    _stand_in_git(
        tmp_path,
        monkeypatch,
        'read id\n[ "$LC_ALL" = C ] && word=error || word=Fehler\n'
        '[ -e quiet ] || echo "$word: unable to unpack" >&2\necho "$id missing"\nread end\n',
    )
    with pytest.raises(RuntimeError, match="error: unable to unpack"):
        _read(tmp_path, "a" * 40, "AGENTS.md")
    (tmp_path / "quiet").touch()
    with pytest.raises(LookupError, match="Fetch it if it was never there; `git fsck` finds"):
        _read(tmp_path, "a" * 40, "AGENTS.md")


def test_a_cancelled_caller_leaves_no_process(tmp_path: Path, monkeypatch) -> None:
    started = tmp_path / "started"
    # It has answered half of a commit and never says more.
    _stand_in_git(
        tmp_path,
        monkeypatch,
        f"read id\nprintf '%s commit 400\\ntree abc' $id\necho $$ > '{started}.new'\n"
        f"mv '{started}.new' '{started}'\nexec sleep 600\n",
    )

    async def cancel() -> int:
        revision = GitRevision(repository=tmp_path, commit="a" * 40)
        reading = asyncio.ensure_future(revision.read_files(["AGENTS.md"]))
        while not started.exists():
            assert not reading.done()
            await asyncio.sleep(0.01)
        reading.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(reading, timeout=60)
        return int(started.read_text())

    process = asyncio.run(cancel())
    # Ended and waited for: no such process, not even a zombie.
    with pytest.raises(ProcessLookupError):
        os.kill(process, 0)

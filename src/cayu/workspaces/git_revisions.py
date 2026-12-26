"""Read files as one Git commit holds them, whatever the repository says about itself.

A commit id is a hash over everything the commit holds, so each object read here is hashed
and must give the id that named it: the commit, each directory on the way to a file, and the
file. The repository's references, configuration, replacement objects, alternates or
rewritten object files can therefore make a read fail, never make it answer something else.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import os
import secrets
import sys
from collections.abc import AsyncIterator, Iterable
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator

from cayu._host_git import host_git_read_environment, require_commit_id

GitRevisionFileProblem = Literal["link_outside", "link_broken", "not_a_file"]

_DIRECTORY = 0o040000
_LINK = 0o120000
_FILE = 0o100000


@dataclass(frozen=True)
class GitRevisionFile:
    """One path of a commit: its bytes, or why it has none.

    ``resolved_path`` is ``path``, or the file it leads to when the commit holds a link.
    ``problem`` says that a link leads outside the commit's tree (``link_outside``), leads
    nowhere or back to itself (``link_broken``), or that the path is a directory or a
    submodule (``not_a_file``).
    """

    path: str
    resolved_path: str | None = None
    content: bytes | None = None
    problem: GitRevisionFileProblem | None = None


@dataclass(frozen=True)
class _Entry:
    name: bytes
    mode: int
    object_id: str


class GitRevision(BaseModel):
    """One commit of a Git repository on this host.

    ``repository`` is a checkout or a bare repository, a mirror for example, that already
    holds the commit. ``commit`` is its full id: a branch, a tag or a short id is refused,
    since who can write the repository can move it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    repository: Path
    commit: str

    @field_validator("repository")
    @classmethod
    def resolve_repository(cls, value: Path) -> Path:
        return value.expanduser().resolve()

    @field_validator("commit")
    @classmethod
    def validate_commit(cls, value: str) -> str:
        return require_commit_id(value)

    async def read_files(
        self, paths: Iterable[str], *, max_file_bytes: int | None = None
    ) -> tuple[GitRevisionFile, ...]:
        """The files the commit holds at ``paths``, in that order.

        A path the commit doesn't have is left out. A link is followed inside the commit.
        Raise ``LookupError`` when the repository lacks the commit, ``ValueError`` when a
        file is larger than ``max_file_bytes``, and ``RuntimeError`` when Git fails, an object
        is missing or an object isn't what its id says. The content is what the commit
        stores, with no attribute or filter applied.
        """

        if max_file_bytes is not None and (type(max_file_bytes) is not int or max_file_bytes <= 0):
            raise ValueError("max_file_bytes must be a positive integer or None.")
        wanted = [repository_path(path) for path in paths]
        found: list[GitRevisionFile] = []
        async with _open_objects(self.repository) as objects:
            root = _Entry(b"", _DIRECTORY, await objects.root_tree(self.commit))
            for path in wanted:
                names, entry = await _resolve(objects, root, path)
                if entry is None:
                    continue
                if not isinstance(entry, _Entry):
                    found.append(GitRevisionFile(path, problem=entry))
                    continue
                content = await objects.read(entry.object_id, "blob", path, max_file_bytes)
                resolved = b"/".join(names).decode("utf-8", "surrogateescape")
                found.append(GitRevisionFile(path, resolved_path=resolved, content=content))
        return tuple(found)


def repository_path(path: object) -> str:
    """``path`` in its plain form; raise unless it is relative and stays in the repository."""

    if type(path) is not str or not path or "\0" in path:
        raise ValueError("A repository path must be text without NUL.")
    parsed = PurePosixPath(path)
    if parsed.is_absolute() or ".." in parsed.parts:
        raise ValueError(f"A repository path must be relative and stay inside it: {path!r}")
    return parsed.as_posix()


async def _resolve(
    objects: _Objects, root: _Entry, path: str
) -> tuple[list[bytes], _Entry | GitRevisionFileProblem | None]:
    """The file ``path`` leads to in the tree of ``root``, and the names on the way to it."""

    place = [root]
    # What is left to walk; ``None`` ends the target of the link entered last.
    rest: list[bytes | None] = list(reversed(path.encode("utf-8", "surrogateescape").split(b"/")))
    entered: list[tuple[bytes, ...]] = []
    # Where each link walked to its end led, so links that lead through one another over and
    # over are each walked once.
    led_to: dict[tuple[bytes, ...], list[_Entry]] = {}
    while rest:
        name = rest.pop()
        if name is None:
            led_to[entered.pop()] = list(place)
            continue
        if place[-1].mode != _DIRECTORY:
            return [], "link_broken" if entered else None
        if name in (b"", b"."):
            continue
        if name == b"..":
            if len(place) == 1:
                return [], "link_outside"
            place.pop()
            continue
        entry = (await objects.tree(place[-1].object_id)).get(name)
        if entry is None:
            return [], "link_broken" if entered else None
        if entry.mode != _LINK:
            place.append(entry)
            continue
        here = (*(parent.name for parent in place[1:]), name)
        if here in led_to:
            place = list(led_to[here])
            continue
        if here in entered:
            return [], "link_broken"
        target = await objects.read(entry.object_id, "blob", path)
        if target.startswith(b"/"):
            return [], "link_outside"
        entered.append(here)
        rest.append(None)
        rest.extend(reversed(target.split(b"/")))
    if place[-1].mode != _FILE:
        return [], "not_a_file"
    return [entry.name for entry in place[1:]], place[-1]


class _Objects:
    """The verified objects one ``git cat-file --batch`` process answers with."""

    def __init__(
        self, repository: Path, process: asyncio.subprocess.Process, errors: asyncio.Task[bytes]
    ) -> None:
        self._repository = repository
        self._process = process
        self._errors = errors
        self._trees: dict[str, dict[bytes, _Entry]] = {}
        # A name nothing has, asked for after each object, so its answer says where the
        # object's ends. Git sends fewer bytes than it announced when a rewritten object's
        # header gives the wrong size, and then waits. Random, so no content can hold it.
        self._end = secrets.token_hex(32).encode()

    async def root_tree(self, commit: str) -> str:
        content = await self.read(commit, "commit", commit)
        return require_commit_id(content.partition(b"\n")[0].removeprefix(b"tree ").decode())

    async def tree(self, object_id: str) -> dict[bytes, _Entry]:
        known = self._trees.get(object_id)
        if known is None:
            content = await self.read(object_id, "tree", object_id)
            known = self._trees[object_id] = _tree_entries(content, object_id)
        return known

    async def read(
        self, object_id: str, kind: str, label: str, max_bytes: int | None = None
    ) -> bytes:
        """The content of one object, whose id it was checked against."""

        output, stdin = self._process.stdout, self._process.stdin
        assert output is not None and stdin is not None
        # Git that has ended already closes the pipe, and its missing answer says so below.
        with contextlib.suppress(ConnectionError):
            stdin.write(object_id.encode() + b"\n" + self._end + b"\n")
            await stdin.drain()
        answer = (await output.readline()).decode("utf-8", "replace").split()
        if answer == [object_id, "missing"]:
            said = await self._last_words()
            # Git also calls an object missing that it has and can't unpack, after an error.
            if kind == "commit" and "error:" not in said:
                raise LookupError(
                    f"The Git repository {self._repository} has no commit {object_id} that Git "
                    "can read. Fetch it if it was never there; `git fsck` finds a damaged one."
                )
            raise RuntimeError(
                f"The Git repository {self._repository} lacks object {object_id}"
                + (f": {said}" if said else ".")
            )
        if len(answer) != 3 or answer[0] != object_id or not answer[2].isdecimal():
            raise await self._failure(object_id)
        found, size = answer[1], int(answer[2])
        if found != kind:
            error = LookupError if kind == "commit" else RuntimeError
            raise error(f"{object_id} in {self._repository} is a {found}, not a {kind}.")
        if max_bytes is not None and size > max_bytes:
            raise ValueError(f"File exceeds {max_bytes} bytes: {label}")
        end = b"\n" + self._end + b" missing\n"
        try:
            content = (await output.readuntil(end)).removesuffix(end)
        except asyncio.IncompleteReadError:
            raise await self._failure(object_id) from None
        algorithm = hashlib.sha1 if len(object_id) == 40 else hashlib.sha256
        digest = algorithm(f"{kind} {size}\0".encode(), usedforsecurity=False)
        digest.update(content)
        if digest.hexdigest() != object_id:
            raise RuntimeError(
                f"Object {object_id} in the Git repository {self._repository} isn't what its "
                "id says; the repository is damaged or was changed."
            )
        return content

    async def _failure(self, object_id: str) -> RuntimeError:
        said = await self._last_words() or "no answer"
        return RuntimeError(f"Git could not read {object_id} in {self._repository}: {said}")

    async def _last_words(self) -> str:
        """End Git and return what it wrote to its error output.

        Git writes an error, unbuffered, before the answer it explains, so by the time that
        answer was read the error is in the pipe and ending Git doesn't lose it.
        """

        if self._process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                self._process.kill()
        return (await self._errors).decode("utf-8", "replace").strip()


def _tree_entries(content: bytes, object_id: str) -> dict[bytes, _Entry]:
    """A tree's entries by name. One Git wouldn't write, with names repeated or out of order,
    is refused: which of two entries counts would depend on who reads it."""

    entries: dict[bytes, _Entry] = {}
    width, position, previous = len(object_id) // 2, 0, b""
    try:
        while position < len(content):
            end = content.index(b"\0", position)
            mode, _, name = content[position:end].partition(b" ")
            position = end + 1 + width
            # The type is in the upper bits; the rest are a file's permissions.
            entry = _Entry(name, int(mode, 8) & 0o170000, content[end + 1 : position].hex())
            # Git sorts a directory as if its name ended in a slash.
            order = name + b"/" if entry.mode == _DIRECTORY else name
            if not name or name in entries or order <= previous or position > len(content):
                raise ValueError
            entries[name], previous = entry, order
    except ValueError:
        raise RuntimeError(f"Git tree {object_id} is malformed.") from None
    return entries


@contextlib.asynccontextmanager
async def _open_objects(repository: Path) -> AsyncIterator[_Objects]:
    if not repository.is_dir():
        raise NotADirectoryError(f"There is no Git repository directory {repository}.")
    if os.pathsep in str(repository.parent):
        # The ceiling below is a list and can't name this directory, so Git is asked first.
        await _require_own_repository(repository)
    async with _git(repository, "cat-file", "--batch") as (process, errors):
        yield _Objects(repository, process, errors)


async def _require_own_repository(repository: Path) -> None:
    """Refuse a directory Git would answer for from a checkout around it."""

    async with _git(repository, "rev-parse", "--git-dir") as (process, errors):
        assert process.stdout is not None
        answer = (await process.stdout.read()).removesuffix(b"\n")
        said = (await errors).decode("utf-8", "replace").strip()
    if not answer:
        raise RuntimeError(f"Git could not open {repository}: {said or 'no answer'}")
    inside = repository / ".git"
    own = {repository, inside.resolve()}
    if inside.is_file():
        # A linked worktree or a submodule: the file names the directory.
        named = inside.read_bytes().removeprefix(b"gitdir:").strip()
        own.add((repository / os.fsdecode(named)).resolve())
    if (repository / os.fsdecode(answer)).resolve() not in own:
        raise RuntimeError(f"{repository} is not a Git repository, though it lies in one.")


@contextlib.asynccontextmanager
async def _git(
    repository: Path, *arguments: str
) -> AsyncIterator[tuple[asyncio.subprocess.Process, asyncio.Task[bytes]]]:
    """One Git process that only reads, and what it writes to its error output."""

    process = await asyncio.create_subprocess_exec(
        "git",
        "--no-pager",
        *arguments,
        cwd=repository,
        # Objects a partial clone lacks aren't fetched: the repository's configuration names
        # the command that would do it. Git before GIT_NO_LAZY_FETCH obeys the empty list.
        # It looks in this directory only, not in a checkout this one lies in.
        env=host_git_read_environment(
            GIT_ALLOW_PROTOCOL="", GIT_CEILING_DIRECTORIES=str(repository.parent)
        ),
        # An object is read whole, however large the caller lets it be.
        limit=sys.maxsize,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    assert process.stdout is not None and process.stderr is not None
    errors = asyncio.ensure_future(process.stderr.read())
    try:
        yield process, errors
    finally:
        # Killed before anything is awaited, so a cancelled caller leaves no process behind.
        if process.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                process.kill()
        await process.stdout.read()
        await errors
        await process.wait()


__all__ = ["GitRevision", "GitRevisionFile", "GitRevisionFileProblem"]

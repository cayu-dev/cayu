"""A Git checkout of a repository at one commit, made through a connection slot.

A slot carries GitHub's REST API and no Git transport, so nothing here runs ``git fetch`` and
the process holds no token. GitHub is asked for the commit's archive through the slot, answers
with a link signed for that one download, and the link is fetched without a credential.

The archive is untrusted input. It is downloaded only from GitHub's archive host, within
``CheckoutLimits``, and only plain files, directories and symlinks that stay in the checkout are
unpacked. The files are then put in a new repository, and the Git tree they make must have the id
GitHub gives for the commit's tree.

GitHub writes an archive's files as a working tree has them, so ``.gitattributes`` may have changed
their line endings, encoding or ``$Id$``. A file is therefore taken as it is or with those changes
undone, whichever is the one in the commit's tree. The checkout holds the commit's own bytes.
"""

from __future__ import annotations

import errno
import gzip
import os
import secrets
import shutil
import subprocess
import tarfile
import tempfile
import zlib
from asyncio import timeout
from collections.abc import AsyncIterator, Collection, Iterable, Iterator
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, replace
from datetime import datetime
from hashlib import sha1
from pathlib import Path
from typing import IO, Any, cast

import httpx

from cayu._signed_links import SignedURL, open_signed
from cayu._task_wait import run_thread_to_completion
from cayu.connections import DEFAULT_TIMEOUT_SECONDS
from cayu.connectors.github._errors import (
    GitHubCheckoutRefused,
    GitHubError,
    GitHubUnavailable,
)
from cayu.connectors.github.client import GitHubClient
from cayu.connectors.github.pulls import _FULL_SHA

#: Where GitHub redirects an archive read; no other host is followed.
ARCHIVE_HOST = "codeload.github.com"
_GIT_TIMEOUT_SECONDS = 600
_COPY_BYTES = 64 * 1024
#: The most a member's headers may take: tarfile reads them into memory, whatever length the
#: archive gives them.
_MAX_HEADER_BYTES = 1024 * 1024
_DIRECTORY = "040000"
#: Every file is its bytes in Git, whatever attributes the repository's own files give it.
_AS_IT_IS = "* -text -ident !filter !working-tree-encoding\n"
#: The repository's own attributes, but for filters, which archives don't apply here either.
_CHANGES_UNDONE = "* !filter\n"
#: The most directories of a commit read from GitHub to tell which of a file's two forms it has.
_MAX_TREE_READS = 500
#: The same commit always makes the same local commit.
_IDENTITY = {
    f"GIT_{role}_{name}": value
    for role in ("AUTHOR", "COMMITTER")
    for name, value in (
        ("NAME", "Cayu Runtime"),
        ("EMAIL", "runtime@cayu.invalid"),
        ("DATE", "2000-01-01T00:00:00Z"),
    )
}
#: What the local commit of a checkout says. Remote Git delivery finds GitHub's commit by it
#: (``checkout_head``), so a change here leaves checkouts already made undeliverable.
_SOURCE_MESSAGE = "Source at {}"
#: The operating system's words for a path the archive can't have here.
_PATH_ERRORS = frozenset(
    {
        errno.EEXIST,
        errno.EILSEQ,
        errno.EINVAL,
        errno.EISDIR,
        errno.ELOOP,
        errno.ENAMETOOLONG,
        errno.ENOTDIR,
    }
)


@dataclass(frozen=True, kw_only=True)
class CheckoutLimits:
    """What one commit's archive may take: its size as downloaded, its size unpacked (the
    archive's own headers included), its files, links and directories together, and the
    download's time."""

    archive_bytes: int = 512 * 1024 * 1024
    unpacked_bytes: int = 2 * 1024 * 1024 * 1024
    entries: int = 200_000
    download_seconds: float = 600.0

    def __post_init__(self) -> None:
        if min(self.archive_bytes, self.unpacked_bytes, self.entries, self.download_seconds) <= 0:
            raise ValueError("Checkout limits are positive.")


DEFAULT_CHECKOUT_LIMITS = CheckoutLimits()


@dataclass(frozen=True)
class Checkout:
    """A clean checkout at ``root`` of GitHub's ``commit``, whose Git tree is ``tree``. Its
    ``HEAD`` is a local commit of that tree, without history, so its id isn't ``commit``."""

    root: Path
    commit: str
    tree: str


@dataclass(frozen=True)
class MergeConflict:
    """A file the merge left for someone to resolve, and Git's words for why."""

    path: str
    reason: str


@dataclass(frozen=True)
class BaseMerge:
    """A checkout of ``head`` with ``base`` merged in. ``merge_base`` is their common ancestor,
    as GitHub names it; when it is ``base``, there was nothing to bring in and the checkout is
    as it was, not looked at. ``head_tree`` and ``base_tree`` are the two commits' trees; after a
    merge both are in the checkout's repository to compare with. With ``conflicts``, the checkout holds Git's conflict
    markers."""

    root: Path
    head: str
    base: str
    merge_base: str
    head_tree: str
    base_tree: str
    conflicts: tuple[MergeConflict, ...] = ()


class _Refused(Exception):
    """Why a commit can't be a checkout."""


async def checkout_commit(
    gh: GitHubClient,
    repository: str,
    commit: str,
    destination: str | Path,
    *,
    limits: CheckoutLimits = DEFAULT_CHECKOUT_LIMITS,
) -> Checkout:
    """Make ``destination``, a new or empty directory, a clean Git checkout of ``repository`` at
    ``commit`` (a full sha), reading through ``gh``'s slot. It needs ``contents: read``, and
    Git on this host.

    The checkout is made beside ``destination`` and moved there whole, so a failure leaves
    nothing there. ``GitHubCheckoutRefused`` says the commit can't be a checkout however often
    it is tried: over ``limits``, a link out of the checkout, or an archive that isn't the
    commit's tree. ``GitHubUnavailable`` is a download that failed and may be tried again.
    No error names the signed link.
    """

    _require_sha(commit=commit)
    target = Path(destination).absolute()
    if target.is_symlink() or (target.exists() and (not target.is_dir() or any(target.iterdir()))):
        raise ValueError("A checkout's destination is a new or empty directory.")
    tree = await _tree_of(gh, repository, commit)
    async with _staging(target.parent) as staging:
        archive = await _download(gh, repository, commit, staging, limits)
        with _refusals(repository, commit):
            # A name no link in the archive can guess, to lead out of the checkout and back in.
            root = staging / secrets.token_hex(8)
            await run_thread_to_completion(_unpack, archive, root, limits)
            await run_thread_to_completion(_init, root)
            as_it_is = await _prove(gh, repository, root, root, staging, tree)
            await run_thread_to_completion(_finish_checkout, root, tree, commit, not as_it_is)
        root.rename(target)
    return Checkout(target, commit, tree)


async def merge_base_into_checkout(
    gh: GitHubClient,
    repository: str,
    root: str | Path,
    *,
    head: str,
    base: str,
    limits: CheckoutLimits = DEFAULT_CHECKOUT_LIMITS,
) -> BaseMerge:
    """Merge ``base``, a newer commit of the base branch, into the checkout of ``head`` at
    ``root``. Both are full shas on GitHub.

    The files at ``root`` must be exactly ``head``'s, ignored files included; otherwise it is
    refused (``GitHubCheckoutRefused``) and left as it is. Git merges the files of the two
    commits and of their merge base. ``root`` is then replaced by a clean checkout of the
    result, one local commit without history, so a process working in the directory has to open
    it again. A conflict isn't an error: the files have Git's markers and are listed in
    ``conflicts``. It needs Git 2.38 or later on this host, and otherwise fails as
    ``checkout_commit`` does.
    """

    _require_sha(head=head, base=base)
    checkout = Path(root).resolve(strict=True)
    trees = {head: await _tree_of(gh, repository, head), base: await _tree_of(gh, repository, base)}
    compared = await gh.get(
        # Only the first page has the diff, which can be too large for the slot.
        f"/repos/{repository}/compare/{base}...{head}",
        query={"per_page": "1", "page": "2"},
    )
    common = str(compared["merge_base_commit"]["sha"])
    _require_sha(merge_base=common)
    merge = BaseMerge(checkout, head, base, common, trees[head], trees[base])
    if common == base:
        return merge
    trees[common] = await _tree_of(gh, repository, common)
    async with _staging(checkout.parent) as staging:
        merged = staging / secrets.token_hex(8)
        with _refusals(repository, head):
            await run_thread_to_completion(_start_merge, merged, checkout, staging, trees[head])
        for commit in (base, common):
            if commit == head:
                continue
            archive = await _download(gh, repository, commit, staging, limits)
            with _refusals(repository, commit):
                side = staging / secrets.token_hex(8)
                await run_thread_to_completion(_unpack, archive, side, limits)
                await _prove(gh, repository, merged, side, staging, trees[commit])
                await run_thread_to_completion(shutil.rmtree, side)
        with _refusals(repository, head):
            conflicts = await run_thread_to_completion(
                _finish_merge, merged, checkout, merge, trees[common]
            )
            # Beside the checkout, so nothing but a finished merge ever removes it.
            replaced = checkout.with_name(f".{checkout.name}.replaced-{secrets.token_hex(4)}")
            try:
                await run_thread_to_completion(
                    _displace, merged, checkout, replaced, staging, trees[head]
                )
                merged.rename(checkout)
            except BaseException as error:
                _put_back(replaced, checkout, error)
                raise
            await run_thread_to_completion(shutil.rmtree, replaced, True)
    return replace(merge, conflicts=conflicts)


def _require_sha(**commits: str) -> None:
    for name, commit in commits.items():
        if not _FULL_SHA.fullmatch(commit):
            raise ValueError(f"{name} is the full sha of a commit, not {commit!r}.")


async def _tree_of(gh: GitHubClient, repository: str, commit: str) -> str:
    return (await gh.get(f"/repos/{repository}/git/commits/{commit}"))["tree"]["sha"]


@asynccontextmanager
async def _staging(beside: Path) -> AsyncIterator[Path]:
    """A private directory on the checkout's own filesystem, gone afterwards."""

    beside.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix=".cayu-checkout-", dir=beside))
    try:
        yield directory
    finally:
        await run_thread_to_completion(shutil.rmtree, directory, True)


@contextmanager
def _refusals(repository: str, commit: str) -> Iterator[None]:
    try:
        yield
    except _Refused as refused:
        raise GitHubCheckoutRefused(
            f"{repository} at {commit} can't be checked out: {refused}.",
            method="GET",
            path=_archive_path(repository, commit),
        ) from None


# ------------------------------------------------------------------ the download


def _archive_path(repository: str, commit: str) -> str:
    return f"/repos/{repository}/tarball/{commit}"


async def _download(
    gh: GitHubClient, repository: str, commit: str, staging: Path, limits: CheckoutLimits
) -> Path:
    """The commit's archive, fetched from its signed link with no credential."""

    path = _archive_path(repository, commit)
    answer = await gh.request("GET", path, redirect="return")
    try:
        link = SignedURL(answer.header("location") or "")
    except httpx.InvalidURL:
        link = SignedURL("")
    if (
        answer.status < 300
        or link.scheme != "https"
        or link.host != ARCHIVE_HOST
        or link.port not in (None, 443)
        or link.userinfo
    ):
        raise GitHubError(
            f"GitHub answered {answer.status} to GET {path} without a link to its archive host "
            f"({ARCHIVE_HOST}); not followed.",
            method="GET",
            path=path,
            status=answer.status,
            request_id=answer.header("x-github-request-id"),
        )
    archive = staging / f"{commit}.tar.gz"
    status = None
    failure = None
    size = 0
    try:
        async with (
            timeout(limits.download_seconds),
            httpx.AsyncClient(transport=gh._transport, timeout=DEFAULT_TIMEOUT_SECONDS) as client,
        ):
            response = await open_signed(client, link, headers={"accept-encoding": "identity"})
            try:
                status = response.status_code
                if status != 200:
                    failure = f"answered {status}"
                else:
                    with archive.open("wb") as held:
                        async for chunk in response.aiter_bytes():
                            size += len(chunk)
                            if size > limits.archive_bytes:
                                break
                            held.write(chunk)
            finally:
                await response.aclose()
    except httpx.HTTPError as error:
        failure = f"failed ({type(error).__name__})"
    except TimeoutError:
        failure = f"took longer than {limits.download_seconds:g} seconds"
    # Raised outside the handler, so neither its cause nor its context holds the request.
    if failure is not None:
        raise GitHubUnavailable(
            f"The archive download for GET {path} {failure}.",
            method="GET",
            path=path,
            status=status,
        )
    if size > limits.archive_bytes:
        raise GitHubCheckoutRefused(
            f"{repository} at {commit} can't be checked out: its archive is over "
            f"{limits.archive_bytes} bytes.",
            method="GET",
            path=path,
        )
    return archive


# ------------------------------------------------------------------- the archive


class _Bounded:
    """An unpacked archive that refuses to be read past ``limit`` bytes, or past
    ``_MAX_HEADER_BYTES`` for one member's headers."""

    def __init__(self, held: gzip.GzipFile, limit: int) -> None:
        self._held = held
        self._limit = limit
        self._headers_end: int | None = _MAX_HEADER_BYTES

    def next_member(self, source: tarfile.TarFile) -> tarfile.TarInfo | None:
        self._headers_end = max(self.tell(), source.offset) + _MAX_HEADER_BYTES
        member = source.next()
        self._headers_end = None
        # tarfile keeps every member it has read.
        cast("Any", source).members.clear()
        return member

    def tell(self) -> int:
        return self._held.tell()

    def seek(self, position: int) -> int:
        self._check(position)
        return self._held.seek(position)

    def read(self, size: int) -> bytes:
        self._check(self.tell() + size)
        return self._held.read(size)

    def _check(self, position: int) -> None:
        if self._headers_end is not None and position > self._headers_end:
            raise _Refused("its archive has a header that is too long")
        if position > self._limit:
            raise _Refused(f"it is over {self._limit} bytes unpacked")


def _unpack(archive: Path, root: Path, limits: CheckoutLimits) -> None:
    """The archive's one directory, as ``root``."""

    root.mkdir()
    try:
        with (
            gzip.open(archive) as held,
            tarfile.open(
                fileobj=cast("IO[bytes]", bounded := _Bounded(held, limits.unpacked_bytes)),
                mode="r:",
            ) as source,
        ):
            links = _extract(source, bounded, root, limits.entries)
        # Links come last, so no file is ever written through one.
        for path, target in links.items():
            os.symlink(target, root / path)
    except (
        tarfile.TarError,
        gzip.BadGzipFile,
        zlib.error,
        EOFError,
        RecursionError,
        ValueError,
    ) as error:
        raise _Refused(f"its archive can't be read ({type(error).__name__})") from None
    except OSError as error:
        if error.errno not in _PATH_ERRORS:
            raise
        raise _Refused(f"its archive has a path this disk can't hold ({error.strerror})") from None
    _check_links(root, links)
    archive.unlink()


def _extract(source: tarfile.TarFile, bounded: _Bounded, root: Path, most: int) -> dict[str, str]:
    """Write the archive's files and directories; its symlinks' targets, by their paths."""

    links: dict[str, str] = {}
    made: set[str] = set()
    top = None
    entries = 0
    while (member := bounded.next_member(source)) is not None:
        shown = _shown(member.name)
        first, *parts = member.name.split("/")
        top = first if top is None else top
        if first != top or any(
            part in ("", ".", "..") or part.casefold() == ".git" for part in (first, *parts)
        ):
            raise _Refused(f"its archive has the path {shown}")
        entries += 1
        directories = parts if member.isdir() else parts[:-1]
        for depth in range(1, len(directories) + 1):
            directory = "/".join(directories[:depth])
            if directory not in made:
                entries += depth < len(parts)
                if entries > most:
                    break
                (root / directory).mkdir()
                made.add(directory)
        if entries > most:
            raise _Refused(f"it has more than {most} files and directories")
        if member.isdir():
            continue
        path = "/".join(parts)
        if not parts:
            raise _Refused("its archive isn't one directory")
        if member.issym():
            links[path] = member.linkname
        elif member.type in (tarfile.REGTYPE, tarfile.AREGTYPE) and not member.issparse():
            content = source.extractfile(member)
            assert content is not None  # It is a regular file.
            mode = 0o777 if member.mode & 0o100 else 0o666
            with (
                content,
                open(os.open(root / path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode), "wb") as to,
            ):
                shutil.copyfileobj(content, to, _COPY_BYTES)
        else:
            raise _Refused(f"{shown} in its archive isn't a file, a directory or a symlink")
    return links


def _check_links(root: Path, links: Iterable[str]) -> None:
    """Refuse a symlink that leaves ``root``, by its own words or through other links, or that
    leads into its ``.git``."""

    real = os.path.realpath(root)
    for path in links:
        target = os.readlink(root / path)
        written = os.path.normpath(os.path.join(os.path.dirname(path), target))
        followed = os.path.relpath(os.path.realpath(root / path), real)
        if os.path.isabs(target) or any(
            found.split("/")[0].casefold() in ("..", ".git") for found in (written, followed)
        ):
            raise _Refused(f"the symlink {_shown(path)} leads out of the checkout")


def _shown(path: str) -> str:
    return repr(path if len(path) <= 200 else f"{path[:200]}…")


# ----------------------------------------------------------------- the repository


async def _prove(
    gh: GitHubClient, repository: str, held: Path, files: Path, staging: Path, tree: str
) -> bool:
    """Store the archive's ``files`` in the repository ``held`` as GitHub's ``tree``, or refuse
    them. False when some of them aren't on disk as they are in the tree."""

    index = None if files == held else staging / f"{files.name}.index"
    raw = await run_thread_to_completion(_store, held, files, index=index)
    if raw == tree:
        return True
    undone = await run_thread_to_completion(
        _store, held, files, index=staging / f"{files.name}.undone", attributes=_CHANGES_UNDONE
    )
    if undone != tree:
        await _match(gh, repository, held, tree, raw, undone)
    return False


async def _match(
    gh: GitHubClient, repository: str, held: Path, tree: str, raw: str, undone: str
) -> None:
    """Make GitHub's ``tree`` in ``held`` from what the trees ``raw`` and ``undone`` have, a file
    at a time. Only directories that neither has whole are read from GitHub."""

    reads = 0

    async def make(wanted: str, mine: tuple[str | None, ...], above: str) -> None:
        nonlocal reads
        reads += 1
        if reads > _MAX_TREE_READS:
            raise _Refused(f"its archive differs from it in over {_MAX_TREE_READS} directories")
        listed = await gh.get(f"/repos/{repository}/git/trees/{wanted}")
        found = [
            {} if sha is None else await run_thread_to_completion(_entries, held, sha)
            for sha in mine
        ]
        extra = {name for entries in found for name in entries} - {
            entry["path"] for entry in listed["tree"]
        }
        if extra:
            raise _Refused(f"its archive has {_shown(above + min(extra))}, which it doesn't have")
        lines = []
        for entry in listed["tree"]:
            name, mode, kind, sha = (entry[key] for key in ("path", "mode", "type", "sha"))
            forms = [entries.get(name) for entries in found]
            if (mode, sha) not in forms:
                path = _shown(f"{above}{name}")
                if kind == "commit":
                    raise _Refused(f"{path} is a submodule")
                if not any(forms):
                    raise _Refused(f"its archive leaves out {path} (export-ignore?)")
                under = tuple(
                    form[1] if form is not None and form[0] == _DIRECTORY else None
                    for form in forms
                )
                if kind != "tree" or not any(under):
                    raise _Refused(
                        f"its archive has another {path} than the commit (export-subst or Git LFS?)"
                    )
                await make(sha, under, f"{above}{name}/")
            lines.append(f"{mode} {kind} {sha}\t{name}\0")
        made = await run_thread_to_completion(
            _git, held, "mktree", "-z", given="".join(lines).encode("utf-8", "surrogateescape")
        )
        if made.decode().strip() != wanted:
            raise _Refused("its archive isn't the commit's tree")

    await make(tree, (raw, undone), "")


def _entries(repository: Path, tree: str) -> dict[str, tuple[str, str]]:
    """What is directly in ``tree``: each name's mode and id."""

    entries = {}
    for line in _git(repository, "ls-tree", "-z", tree).split(b"\0"):
        about, _, name = line.partition(b"\t")
        if name:
            mode, _, sha = about.decode().split()
            entries[os.fsdecode(name)] = (mode, sha)
    return entries


def _finish_checkout(root: Path, tree: str, commit: str, rewrite: bool) -> None:
    if rewrite:
        _git(root, "read-tree", tree)
        _git(root, "checkout-index", "--all", "--force", "--index")
    _set_head(root, tree, _SOURCE_MESSAGE.format(commit))


def _start_merge(merged: Path, checkout: Path, staging: Path, tree: str) -> None:
    """A new repository at ``merged`` with the files of ``checkout``, whose own ``.git`` is
    never read: whoever worked there could have changed it."""

    merged.mkdir()
    _init(merged)
    _require_clean(merged, checkout, checkout, staging / "head.index", tree)


def _require_clean(merged: Path, files: Path, checkout: Path, index: Path, tree: str) -> None:
    if _store(merged, files, index=index) != tree:
        raise _Refused(
            f"{checkout} isn't a clean checkout of it (a file was changed, added or removed "
            "there); nothing was merged"
        )


def _displace(merged: Path, checkout: Path, replaced: Path, staging: Path, tree: str) -> None:
    """Move ``checkout`` out of the way, once nothing was changed there during the merge."""

    checkout.rename(replaced)
    _require_clean(merged, replaced, checkout, staging / "replaced.index", tree)


def _put_back(replaced: Path, checkout: Path, error: BaseException) -> None:
    """The checkout, back in its place after ``error``; it stays where it is, and the error says
    so, when another process has made a directory with files there."""

    if not replaced.exists():
        return
    try:
        replaced.rename(checkout)
    except OSError:
        kept = f"{checkout} was made again during the merge; the checkout is kept at {replaced}."
        error.add_note(kept)
        if isinstance(error, Exception):
            raise RuntimeError(kept) from error


def _finish_merge(
    merged: Path, checkout: Path, merge: BaseMerge, common: str
) -> tuple[MergeConflict, ...]:
    """Merge the three trees and check the result out at ``merged``."""

    ancestor = _commit(merged, common, "Merge base")
    sides = {"checkout": merge.head_tree, "base": merge.base_tree}
    for name, tree in sides.items():
        side = _commit(merged, tree, name, "-p", ancestor)
        # The names Git's markers and messages give the two sides.
        _git(merged, "update-ref", f"refs/heads/{name}", side)
    # `merge` attributes are read from the head's files, as Git reads them in a merge.
    answer = _git(
        merged,
        "merge-tree",
        "--write-tree",
        "--name-only",
        "--messages",
        "-z",
        *sides,
        work_tree=checkout,
        allowed=(0, 1),  # 1: merged, with conflicts.
    )
    tree, conflicts = _read_merge(answer)
    for name in sides:
        _git(merged, "update-ref", "-d", f"refs/heads/{name}")
    _set_head(merged, tree, f"{merge.head} with {merge.base} merged in")
    _git(merged, "read-tree", "--reset", "-u", "HEAD")
    listed = _git(merged, "ls-files", "--stage", "-z").split(b"\0")
    _check_links(
        merged,
        (os.fsdecode(line.partition(b"\t")[2]) for line in listed if line.startswith(b"120000 ")),
    )
    return conflicts


def _read_merge(answer: bytes) -> tuple[str, tuple[MergeConflict, ...]]:
    """The merged tree and its conflicts, from ``git merge-tree -z``: the tree, each file in
    conflict, an empty field, then each message as its paths' count, its paths, its kind and
    its text. A conflict may have only a message, such as a directory renamed two ways."""

    fields = iter([os.fsdecode(field) for field in answer.split(b"\0")])
    tree = next(fields)
    reasons: dict[str, str] = {}
    for path in fields:
        if not path:
            break
        reasons[path] = ""
    for count in fields:
        if not count:
            break
        paths = [next(fields) for _ in range(int(count))]
        kind, text = next(fields), next(fields).strip()
        if kind.startswith("CONFLICT"):
            for path in [path for path in paths if path in reasons] or paths[:1]:
                reasons[path] = reasons.get(path) or text
    return tree, tuple(MergeConflict(path, text or "conflict") for path, text in reasons.items())


def _init(root: Path) -> None:
    _run(
        root,
        ("init", "--quiet", "--template=", "--initial-branch=main", "--object-format=sha1"),
    )
    (root / ".git" / "info").mkdir(exist_ok=True)
    _attributes(root).write_text(_AS_IT_IS, encoding="utf-8")


def _attributes(repository: Path) -> Path:
    return repository / ".git" / "info" / "attributes"


def _store(
    repository: Path, files: Path, *, index: Path | None = None, attributes: str = _AS_IT_IS
) -> str:
    """Every file under ``files`` stored in ``repository``; the tree they make."""

    _attributes(repository).write_text(attributes, encoding="utf-8")
    try:
        _git(repository, "add", "--force", "--all", work_tree=files, index=index)
    finally:
        _attributes(repository).write_text(_AS_IT_IS, encoding="utf-8")
    return _git(repository, "write-tree", index=index).decode().strip()


def _commit(repository: Path, tree: str, message: str, *options: str) -> str:
    return _git(repository, "commit-tree", tree, *options, "-m", message).decode().strip()


def checkout_head(commit: str, tree: str) -> str:
    """The id of the local commit that a checkout of GitHub's ``commit``, whose tree is
    ``tree``, has as its ``HEAD``: who holds only that id can tell which commit it stands for."""

    who = f"{_IDENTITY['GIT_AUTHOR_NAME']} <{_IDENTITY['GIT_AUTHOR_EMAIL']}>"
    when = int(datetime.fromisoformat(_IDENTITY["GIT_AUTHOR_DATE"]).timestamp())
    content = (
        f"tree {tree}\nauthor {who} {when} +0000\ncommitter {who} {when} +0000\n\n"
        f"{_SOURCE_MESSAGE.format(commit)}\n"
    ).encode()
    return sha1(b"commit %d\0" % len(content) + content, usedforsecurity=False).hexdigest()


def _set_head(repository: Path, tree: str, message: str) -> None:
    _git(repository, "update-ref", "HEAD", _commit(repository, tree, message))


def _git(
    repository: Path,
    *arguments: str,
    work_tree: Path | None = None,
    index: Path | None = None,
    allowed: Collection[int] = (0,),
    given: bytes = b"",
) -> bytes:
    files = repository if work_tree is None else work_tree
    located = (f"--git-dir={repository / '.git'}", f"--work-tree={files}", *arguments)
    environment = {} if index is None else {"GIT_INDEX_FILE": str(index)}
    return _run(files, located, environment, allowed, given)


def _run(
    directory: Path,
    arguments: tuple[str, ...],
    environment: dict[str, str] | None = None,
    allowed: Collection[int] = (0,),
    given: bytes = b"",
) -> bytes:
    """One Git command with nobody's configuration, attributes or hooks."""

    git = shutil.which("git")
    if git is None:
        raise FileNotFoundError("A checkout needs git on PATH.")
    options = (
        "core.hooksPath=/dev/null",
        "core.fsmonitor=false",
        "core.attributesFile=/dev/null",
        "core.autocrlf=false",
    )
    done: subprocess.CompletedProcess[Any] = subprocess.run(
        [git, *(part for option in options for part in ("-c", option)), *arguments],
        cwd=directory,
        env={
            "PATH": os.environ.get("PATH", os.defpath),
            "HOME": os.devnull,
            "GIT_ATTR_NOSYSTEM": "1",
            "GIT_CONFIG_NOSYSTEM": "1",
            "GIT_CONFIG_GLOBAL": os.devnull,
            "GIT_TERMINAL_PROMPT": "0",
            "LC_ALL": "C",
            **_IDENTITY,
            **(environment or {}),
        },
        input=given,
        capture_output=True,
        timeout=_GIT_TIMEOUT_SECONDS,
        check=False,
    )
    if done.returncode not in allowed:
        command = next(part for part in arguments if not part.startswith("-"))
        detail = done.stderr.decode("utf-8", "replace").strip()[:500]
        raise RuntimeError(f"git {command} failed for a checkout: {detail}")
    return done.stdout

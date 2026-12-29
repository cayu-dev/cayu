"""Immutable copies of local folders, stored under the digest of their files."""

from __future__ import annotations

import errno
import hashlib
import os
import re
import stat
import unicodedata
import uuid
from collections.abc import Callable, Container, Iterable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, TypeVar

from cayu._filesystem_lock import cooperative_path_lock
from cayu._task_wait import run_thread_to_completion
from cayu.workspaces.revisions import (
    _deterministic_workspace_manifest_bytes,
    _deterministic_workspace_manifest_revision,
)

if TYPE_CHECKING:
    from cayu.workspaces.local_branches import LocalBranch, LocalBranchList

# The store's folder, which later kinds of entries extend without moving these:
#
#   format-1/                      says that this program's layout is used here
#   revisions/<hex>/manifest.json  the bytes whose sha256 is <hex>
#                   tree/          the files, read-only
#   staging/<kind>-<uuid>/         not published yet, or being deleted
#   locks/                         one file for each staging entry in use
#   branches/                      made with the first branch, see ``local_branches``
#
# Only a rename puts an entry into ``revisions`` or ``branches`` or takes it out, so
# nothing is ever visible there half-made. The locks only tell a leftover of a dead process
# from work in progress. A network disk can drop one while its owner still runs, and some
# container sandboxes don't share them, so no result depends on them: each entry has a
# name of its own, is renamed away before it is deleted, and the files' digest decides
# what a revision is.
_FORMAT = "format-1"
_FOLDERS = ("revisions", "staging", "locks")
_RESERVED = (*_FOLDERS, "branches")
_ID = re.compile(r"sha256:([0-9a-f]{64})")
_STAGED = re.compile(r"(import|branch|seal|delete)-([0-9a-f]{32})")

# The points at which a killed process leaves a different state behind.
_ADD_STEPS = (
    "folder_marked",
    "store_ready",
    "staging_created",
    "file_copied",
    "tree_copied",
    "source_read_again",
    "manifest_written",
    "revision_published",
    "publication_synced",
)
_DELETE_STEPS = ("entry_moved", "move_synced", "files_deleted")
_LEFTOVER_STEPS = ("leftover_moved", "leftover_deleted")

# Missing on Windows, where the module still has to import.
_OPEN = (
    os.O_RDONLY
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_NOFOLLOW", 0)
    | getattr(os, "O_NONBLOCK", 0)
)
_OPEN_FOLDER = _OPEN | getattr(os, "O_DIRECTORY", 0)
_CREATE = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_NOFOLLOW", 0)
)
_READ_BYTES = 1024 * 1024
# What the system reports when an entry was removed or replaced under us.
_REPLACED = {errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.ESTALE}

IgnoreRule = Callable[[str, list[str]], Iterable[str]]
_T = TypeVar("_T")


class LocalRevisionStoreError(RuntimeError):
    """The store refused what was asked, and nothing half-made is visible.

    The message names the reason, such as a link in the folder or a store that a
    newer Cayu wrote. The subclasses are the cases to handle differently.
    """


class LocalRevisionNotFoundError(LocalRevisionStoreError):
    """The store holds no revision, or no branch, with that id."""


class LocalRevisionDamagedError(LocalRevisionStoreError):
    """What is stored under an id is not what the store put there."""


class LocalRevisionRetryError(LocalRevisionStoreError):
    """The folder, an unfinished copy or the store's folder changed meanwhile. Call again."""


@dataclass(frozen=True)
class LocalRevisionFile:
    """One file of a revision. ``git_mode`` is ``100755`` when it is executable, else ``100644``."""

    path: str
    sha256: str
    size_bytes: int
    git_mode: str


@dataclass(frozen=True)
class LocalRevision:
    """One immutable revision. ``path`` is its read-only folder."""

    id: str
    path: Path
    files: tuple[LocalRevisionFile, ...] = field(repr=False)
    _store: LocalRevisionStore = field(repr=False, compare=False)

    async def verify(self) -> None:
        """Read every file again and raise unless they are still the ones the id names."""

        await self._store.open_revision(self.id)


@dataclass(frozen=True)
class LocalRevisionList:
    """The ids a store holds, and the entries beside them that it didn't make."""

    revision_ids: tuple[str, ...]
    unrecognized: tuple[str, ...]


@dataclass(frozen=True)
class LocalRevisionLeftovers:
    """The staging entries ``delete_leftovers`` deleted, and those it left alone."""

    deleted: tuple[str, ...]
    in_use: tuple[str, ...]
    unrecognized: tuple[str, ...]


@dataclass(frozen=True)
class _Folders:
    root: int
    revisions: int
    staging: int

    def sync(self, folder: int, done: str) -> None:
        """Make a rename between ``folder`` and staging last, or say it is ``done``."""

        try:
            os.fsync(folder)
            os.fsync(self.staging)
        except OSError as error:
            error.add_note(f"{done}, but the disk didn't confirm it. Calling again is safe.")
            raise


class _EntryChanged(Exception):
    pass


class _EntryUnsupported(Exception):
    pass


class LocalRevisionStore:
    """Keep immutable, content-named copies of local folders under ``root``.

    The application owns ``root`` and decides what is deleted; the store has no
    limits and removes nothing by itself. Processes may share a root. The store
    needs POSIX file operations, so the constructor raises on Windows.
    """

    def __init__(self, root: str | os.PathLike[str]) -> None:
        if not _platform_supported():
            raise RuntimeError(
                "LocalRevisionStore needs POSIX file operations, which this platform lacks."
            )
        # Absolute from here on, so a later chdir can't move the store. ``..`` stays:
        # after a link it isn't the folder that the text alone suggests.
        self._root = Path(root).absolute()

    @property
    def root(self) -> Path:
        return self._root

    async def add_revision(
        self, folder: str | os.PathLike[str], *, ignore: IgnoreRule | None = None
    ) -> LocalRevision:
        """Copy ``folder`` into the store and return its revision.

        Equal files give the same revision, which is stored once. ``ignore`` has
        the form ``shutil.copytree`` uses: it gets a folder, spelled the way
        ``folder`` was given, and the names in it, and returns the names to leave
        out. It is asked twice for each folder and has to give the same answer. A
        cancelled call still finishes its copy. A disk error is raised as it is.
        The revision may be there already, and calling again is safe.
        """

        given = os.fspath(folder)
        if not given:
            # A Path turns an empty setting into the current folder; the system doesn't.
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), given)
        return await run_thread_to_completion(self._add, Path(given).absolute(), given, ignore)

    async def open_revision(self, revision_id: str) -> LocalRevision:
        """Return a stored revision after checking every file against its id."""

        return await run_thread_to_completion(self._open_revision, _hex(revision_id))

    async def list_revisions(self) -> LocalRevisionList:
        """List the stored ids by name. It doesn't read files; ``open_revision`` does."""

        return await run_thread_to_completion(self._list)

    async def delete_revision(self, revision_id: str) -> bool:
        """Delete a revision, damaged or not. Return whether there was one."""

        return await run_thread_to_completion(self._delete, _hex(revision_id))

    async def delete_leftovers(self) -> LocalRevisionLeftovers:
        """Delete what killed processes left in staging.

        An entry whose lock is held is in use and stays. Some container sandboxes
        don't share these locks, and a network disk can drop one that is held. There, call
        this only when nothing else uses the store: it can take away a copy in progress.
        Its caller gets ``LocalRevisionRetryError``, or the error of its own ``prepare``,
        and can call again.
        An entry that can't be deleted, such as files of another user, doesn't stop
        the others. Its error is raised at the end.
        """

        return await run_thread_to_completion(self._delete_leftovers)

    async def create_branch(
        self,
        branch_id: str,
        *,
        parent: str,
        prepare: Callable[[Path], object] | None = None,
    ) -> LocalBranch:
        """Return the branch ``branch_id``, made from the revision ``parent`` if it is new.

        A branch that exists is opened, never copied afresh: it holds whatever was
        written in it since, and ``prepare`` doesn't run, whichever is passed. With
        another parent it raises ``LocalBranchExistsError``.

        ``prepare(path)`` changes a new branch before anyone else can see it. It runs
        in a worker thread, and again if an earlier call was killed or another process
        makes the same branch, so it may only touch that folder. The folder gets its
        final path afterwards. What ``prepare`` raises reaches the caller, and there
        is no branch.
        """

        from cayu.workspaces import local_branches

        if prepare is not None and not callable(prepare):
            raise TypeError("prepare must be a function that takes the folder's path.")
        name = local_branches.checked_branch_id(branch_id)
        return await run_thread_to_completion(
            local_branches.create_branch, self, name, _hex(parent), prepare
        )

    async def open_branch(self, branch_id: str) -> LocalBranch:
        """Return a branch as it was left. Its files aren't read."""

        from cayu.workspaces import local_branches

        name = local_branches.checked_branch_id(branch_id)
        return await run_thread_to_completion(local_branches.open_branch, self, name)

    async def list_branches(self) -> LocalBranchList:
        """List the branches by name. It doesn't read files; ``open_branch`` does."""

        from cayu.workspaces import local_branches

        return await run_thread_to_completion(local_branches.list_branches, self)

    async def delete_branch(self, branch_id: str) -> bool:
        """Delete a branch and the work in it. Return whether there was one.

        The id is free at once. Files that can't be deleted, such as those of another
        user, stay behind for ``delete_leftovers``, which raises their error. End the
        work in the branch first.
        """

        from cayu.workspaces import local_branches

        name = local_branches.checked_branch_id(branch_id)
        return await run_thread_to_completion(local_branches.delete_branch, self, name)

    def _add(self, folder: Path, given: str, ignore: IgnoreRule | None) -> LocalRevision:
        if folder.is_symlink():
            raise LocalRevisionStoreError(
                f"{folder} is a symbolic link; pass the folder it points to."
            )
        source = os.open(folder, _OPEN_FOLDER)
        try:
            with self._opened(create=True) as folders:
                assert folders is not None
                with self._staged(folders, "import") as name:
                    files = self._copy(folders, name, source, folder, given, ignore)
                    target = _hex(_revision_id(files))
                    self._publish(
                        folders,
                        name,
                        folders.revisions,
                        target,
                        lambda: self._load(folders, target),
                    )
                _reached("revision_published")
                folders.sync(folders.revisions, "The revision is stored")
                _reached("publication_synced")
                return self._revision(target, files)
        finally:
            os.close(source)

    @contextmanager
    def _staged(self, folders: _Folders, kind: str) -> Iterator[str]:
        """Give a name for an unfinished copy, and remove what is left of it."""

        name = f"{kind}-{uuid.uuid4().hex}"
        # The lock comes first: an entry without one belongs to a dead process.
        with self._claim(name):
            try:
                yield name
            except OSError as error:
                if error.errno in _REPLACED and _lstat(folders.staging, name) is None:
                    raise LocalRevisionRetryError(
                        "Another process removed the unfinished copy; call again."
                    ) from error
                raise
            finally:
                # Whatever can't be deleted now is a leftover, not a failure.
                with suppress(OSError, _EntryChanged):
                    _remove(folders.staging, name)

    def _copy(
        self,
        folders: _Folders,
        name: str,
        source: int,
        folder: Path,
        given: str,
        ignore: IgnoreRule | None,
    ) -> tuple[LocalRevisionFile, ...]:
        os.mkdir(name, 0o700, dir_fd=folders.staging)
        staged = os.open(name, _OPEN_FOLDER, dir_fd=folders.staging)
        try:
            _reached("staging_created")
            # Reaching the staging folder would copy the copy into itself.
            store = _identity(os.fstat(folders.staging))
            if _identity(os.fstat(source)) == store:
                raise LocalRevisionStoreError(f"{folder} belongs to the store itself.")
            os.mkdir("tree", 0o700, dir_fd=staged)
            tree = os.open("tree", _OPEN_FOLDER, dir_fd=staged)
            try:
                files = _read_source(source, given, ignore, store, tree)
                _seal_folder(tree)
            finally:
                os.close(tree)
            _reached("tree_copied")
            # Times don't show every write, so the files are compared again. Both
            # passes read the folder opened first, so the path is compared too.
            if _read_source(source, given, ignore, store) != files or not _leads_to(folder, source):
                raise LocalRevisionRetryError(f"{folder} changed while it was copied.")
            _reached("source_read_again")
            _write_file(staged, "manifest.json", (_manifest(files),), 0o444)
            os.fsync(staged)
            _reached("manifest_written")
        finally:
            os.close(staged)
        return files

    @staticmethod
    def _publish(
        folders: _Folders, name: str, into: int, target: str, check: Callable[[], object]
    ) -> None:
        """Rename the copy to ``target``, or ``check`` the entry that is already there.

        ``check`` raises "not found" when that entry is gone again.
        """

        while True:
            if _lstat(into, target) is not None:
                try:
                    check()
                    return
                except LocalRevisionNotFoundError:
                    pass  # Deleted since the look; ours can go in now.
            try:
                # This rename fails on a folder with something in it, but replaces an
                # empty one, hence the look above. Between the two nothing of ours makes
                # an empty folder here: entries come and go whole, by rename.
                os.rename(name, target, src_dir_fd=folders.staging, dst_dir_fd=into)
                return
            except OSError as error:
                if error.errno in {errno.EEXIST, errno.ENOTEMPTY, errno.ENOTDIR}:
                    continue
                # A network disk may repeat a rename that already worked.
                if error.errno == errno.ENOENT and _lstat(into, target) is not None:
                    continue
                raise

    def _open_revision(self, name: str) -> LocalRevision:
        with self._opened(create=False) as folders:
            if folders is None:
                raise _not_found(_label(name))
            return self._revision(name, self._load(folders, name))

    def _load(self, folders: _Folders, name: str) -> tuple[LocalRevisionFile, ...]:
        return _load_entry(
            folders.revisions, name, _label(name), lambda entry: _read_entry(entry, name)
        )

    def _revision(self, name: str, files: tuple[LocalRevisionFile, ...]) -> LocalRevision:
        path = self._root / "revisions" / name / "tree"
        return LocalRevision(id=f"sha256:{name}", path=path, files=files, _store=self)

    def _list(self) -> LocalRevisionList:
        with self._opened(create=False) as folders:
            if folders is None:
                return LocalRevisionList((), ())
            ids, unrecognized = [], []
            for name in sorted(os.listdir(folders.revisions)):
                info = _lstat(folders.revisions, name)
                if info is None:
                    continue
                if _ID.fullmatch(f"sha256:{name}") and stat.S_ISDIR(info.st_mode):
                    ids.append(f"sha256:{name}")
                else:
                    unrecognized.append(name)
            return LocalRevisionList(tuple(ids), tuple(unrecognized))

    def _delete(self, name: str) -> bool:
        with self._opened(create=False) as folders:
            if folders is None:
                return False
            return self._take_out(folders, folders.revisions, name, _label(name))

    def _take_out(self, folders: _Folders, place: int, name: str, label: str) -> bool:
        """Rename an entry away and delete it. Return whether there was one."""

        info = _lstat(place, name)
        if info is not None and not stat.S_ISDIR(info.st_mode):
            raise _damaged(label, "it is not a folder, so it is left alone")
        doomed = f"delete-{uuid.uuid4().hex}"
        with self._claim(doomed):
            try:
                os.rename(name, doomed, src_dir_fd=place, dst_dir_fd=folders.staging)
            except FileNotFoundError:
                # A network disk may repeat a rename that already worked.
                if _lstat(folders.staging, doomed) is None:
                    os.fsync(place)
                    return False
            _reached("entry_moved")
            folders.sync(place, f"The {label} is deleted")
            _reached("move_synced")
            # The entry is gone; files that can't be deleted are leftovers.
            with suppress(OSError, _EntryChanged):
                _remove(folders.staging, doomed)
            _reached("files_deleted")
        return True

    def _delete_leftovers(self) -> LocalRevisionLeftovers:
        deleted, in_use, unrecognized = [], [], []
        failed: OSError | None = None
        with self._opened(create=False) as folders:
            if folders is None:
                return LocalRevisionLeftovers((), (), ())
            for name in sorted(os.listdir(folders.staging)):
                info = _lstat(folders.staging, name)
                if info is None:
                    continue
                match = _STAGED.fullmatch(name)
                if match is None or not stat.S_ISDIR(info.st_mode):
                    unrecognized.append(name)
                    continue
                try:
                    with self._claim(name):
                        gone = self._delete_leftover(folders, name, match[1])
                except BlockingIOError:
                    in_use.append(name)
                    continue
                except OSError as error:
                    failed = failed or error
                    failed.add_note(f"The leftover {name} couldn't be deleted completely.")
                    continue
                if gone is not None:
                    (deleted if gone else in_use).append(name)
            if failed is not None:
                raise failed
        return LocalRevisionLeftovers(tuple(deleted), tuple(in_use), tuple(unrecognized))

    def _delete_leftover(self, folders: _Folders, name: str, kind: str) -> bool | None:
        """Return None when the entry's owner finished first, False when it is still written to."""

        if kind != "delete":
            # Moved first, so an owner that lost its lock can't publish half of it.
            doomed = f"delete-{uuid.uuid4().hex}"
            with self._claim(doomed):
                try:
                    os.rename(name, doomed, src_dir_fd=folders.staging, dst_dir_fd=folders.staging)
                except FileNotFoundError:
                    return None
                os.fsync(folders.staging)
                _reached("leftover_moved")
                gone = _removed(folders.staging, doomed)
        else:
            gone = _removed(folders.staging, name)
        _reached("leftover_deleted")
        return gone

    def _claim(self, name: str):
        """Hold ``name`` against other processes, or raise ``BlockingIOError`` at once."""

        return cooperative_path_lock(
            self._root,
            name,
            lock_directory=self._root / "locks",
            blocking=False,
            remove_on_release=True,
        )

    @contextmanager
    def _opened(self, *, create: bool) -> Iterator[_Folders | None]:
        """Yield the store's open folders, or None when nothing was ever stored here."""

        if create:
            _make_folders(self._root)
        try:
            root = os.open(self._root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        except FileNotFoundError:
            if create:
                raise
            yield None
            return
        opened: list[int] = [root]
        try:
            names = os.listdir(root)
            others = sorted(n for n in names if n.startswith("format-") and n != _FORMAT)
            if others:
                raise LocalRevisionStoreError(
                    f"{self._root} uses {', '.join(others)}, which this version of Cayu "
                    f"doesn't know. It reads {_FORMAT}."
                )
            # Looked up after the listing, which can miss a marker made meanwhile.
            if _lstat(root, _FORMAT) is None:
                foreign = sorted(set(names) & set(_RESERVED))
                if foreign:
                    raise LocalRevisionStoreError(
                        f"{self._root} holds {', '.join(foreign)} but no {_FORMAT}, so it isn't "
                        "a revision store. Choose another folder."
                    )
                if not create:
                    yield None
                    return
            opened.append(_open_or_make(root, _FORMAT, self._root))
            if create:
                _reached("folder_marked")
            for name in _FOLDERS:
                opened.append(_open_or_make(root, name, self._root))
            if create:
                os.fsync(root)
                _reached("store_ready")
            # The work is done in the folders opened first, but locks and callers use the
            # path, so it has to lead to the same store afterwards.
            replaced = f"{self._root} was replaced meanwhile; call again."
            try:
                yield _Folders(root=root, revisions=opened[2], staging=opened[3])
            except OSError as error:
                if error.errno in _REPLACED and not _leads_to(self._root, root):
                    raise LocalRevisionRetryError(replaced) from error
                raise
            if not _leads_to(self._root, root):
                raise LocalRevisionRetryError(replaced)
        finally:
            for descriptor in opened:
                os.close(descriptor)


def _reached(step: str) -> None:
    """Mark a step of ``_ADD_STEPS`` and its siblings. Tests stop a process here."""


def _platform_supported() -> bool:
    needed = {os.open, os.mkdir, os.rename, os.rmdir, os.stat, os.unlink}
    return (
        os.name == "posix"
        and needed <= os.supports_dir_fd
        and os.listdir in os.supports_fd
        and hasattr(os, "O_NOFOLLOW")
        and hasattr(os, "O_DIRECTORY")
    )


def _hex(revision_id: str) -> str:
    match = _ID.fullmatch(revision_id) if isinstance(revision_id, str) else None
    if match is None:
        raise ValueError("A revision id is 'sha256:' and 64 lowercase hexadecimal digits.")
    return match[1]


def _label(name: str) -> str:
    return f"revision sha256:{name}"


def _not_found(label: str) -> LocalRevisionNotFoundError:
    return LocalRevisionNotFoundError(f"The store holds no {label}.")


def _damaged(label: str, problem: str) -> LocalRevisionDamagedError:
    return LocalRevisionDamagedError(f"The {label} is damaged: {problem}.")


def _identity(info: os.stat_result) -> tuple[int, int]:
    return info.st_dev, info.st_ino


def _lstat(folder: int, name: str) -> os.stat_result | None:
    try:
        return os.stat(name, dir_fd=folder, follow_symlinks=False)
    except FileNotFoundError:
        return None


def _leads_to(path: Path, descriptor: int) -> bool:
    """Whether ``path`` still names the open folder, through whatever links it has."""

    try:
        return os.path.samestat(os.stat(path), os.fstat(descriptor))
    except OSError as error:
        if error.errno in _REPLACED:
            return False
        raise


@contextmanager
def _noticing(entry: str) -> Iterator[None]:
    """Tell an entry that was removed or replaced from an error of the disk."""

    try:
        yield
    except OSError as error:
        if error.errno in _REPLACED:
            raise _EntryChanged(f"{entry} is missing or was replaced") from None
        raise


def _revision_id(files: Iterable[LocalRevisionFile]) -> str:
    return _deterministic_workspace_manifest_revision(_manifest(files))


def _manifest(files: Iterable[LocalRevisionFile]) -> bytes:
    return _deterministic_workspace_manifest_bytes(
        [
            {
                "path": file.path,
                "sha256": file.sha256,
                "bytes": file.size_bytes,
                "git_mode": file.git_mode,
            }
            for file in files
        ]
    )


def _read_source(
    source: int,
    folder: str,
    ignore: IgnoreRule | None,
    store: tuple[int, int] | None,
    target: int | None = None,
) -> tuple[LocalRevisionFile, ...]:
    reader = _TreeReader(folder=folder, ignore=ignore, store=store)
    try:
        return reader.read(source, target)
    except _EntryChanged as error:
        raise LocalRevisionRetryError(f"{folder} changed while it was read: {error}.") from None
    except _EntryUnsupported as error:
        raise LocalRevisionStoreError(
            f"{folder} can't be stored: {error}. Remove it or leave it out with ignore."
        ) from None


def _load_entry(folder: int, name: str, label: str, read: Callable[[int], _T]) -> _T:
    """Return what ``read`` finds in an open entry, or say if it is gone or damaged."""

    while True:
        try:
            entry = os.open(name, _OPEN_FOLDER, dir_fd=folder)
        except FileNotFoundError:
            raise _not_found(label) from None
        except OSError as error:
            if error.errno in {errno.ELOOP, errno.ENOTDIR}:
                raise _damaged(label, "it is not a folder") from None
            raise
        found: list[_T] = []
        problem = ""
        try:
            identity = _identity(os.fstat(entry))
            try:
                found.append(read(entry))
            except (_EntryChanged, _EntryUnsupported) as error:
                problem = str(error)
        finally:
            os.close(entry)
        # The open folder can be one that was moved away meanwhile to be deleted.
        # It loses files after its rename, which isn't damage.
        current = _lstat(folder, name)
        if current is None:
            raise _not_found(label)
        if _identity(current) == identity:
            if not found:
                raise _damaged(label, problem)
            return found[0]


def _read_entry(entry: int, name: str, target: int | None = None) -> tuple[LocalRevisionFile, ...]:
    """Return an entry's files if they are the ones ``name`` stands for, else raise.

    With ``target`` they are also copied there, writable.
    """

    with _noticing("an entry"):
        if sorted(os.listdir(entry)) != ["manifest.json", "tree"]:
            raise _EntryUnsupported("it doesn't hold exactly a manifest and a tree")
        tree = os.open("tree", _OPEN_FOLDER, dir_fd=entry)
    try:
        # Not inside _noticing: an error of the target says nothing about the entry.
        files = _TreeReader(added_mode=0o200).read(tree, target)
    finally:
        os.close(tree)
    if _revision_id(files) != f"sha256:{name}":
        raise _EntryUnsupported("its files don't match its id")
    if _read_regular(entry, "manifest.json") != _manifest(files):
        raise _EntryUnsupported("its manifest doesn't match its files")
    return files


def _read_regular(entry: int, name: str) -> bytes:
    with _noticing(name):
        info = os.stat(name, dir_fd=entry, follow_symlinks=False)
        # Checked before it is opened: a folder or a pipe opens too.
        if not stat.S_ISREG(info.st_mode):
            raise _EntryUnsupported(f"{name} is not a file")
        with os.fdopen(_TreeReader._open(entry, name, info, name), "rb") as stream:
            return stream.read()


class _TreeReader:
    """Read the files below an open folder, and copy them when given a target.

    Every entry is opened relative to its open parent without following links,
    so a name replaced meanwhile can't lead anywhere else. ``folder`` is the
    caller's own spelling, for ``ignore`` and messages only. Without it, this
    reads one of the store's own trees, which hold no empty folders. Copies are
    read-only except for ``added_mode``.
    """

    def __init__(
        self,
        *,
        folder: str | None = None,
        ignore: IgnoreRule | None = None,
        store: tuple[int, int] | None = None,
        added_mode: int = 0,
    ) -> None:
        self._folder = folder
        self._ignore = ignore
        self._store = store
        self._added_mode = added_mode
        self._files: list[LocalRevisionFile] = []

    def read(self, source: int, target: int | None) -> tuple[LocalRevisionFile, ...]:
        self._read_folder(source, target, "")
        return tuple(sorted(self._files, key=lambda file: file.path))

    def _read_folder(self, source: int, target: int | None, prefix: str) -> None:
        for name in self._names(source, prefix):
            path = prefix + name
            with _noticing(repr(path)):
                info = os.stat(name, dir_fd=source, follow_symlinks=False)
            if stat.S_ISDIR(info.st_mode):
                if _identity(info) == self._store:
                    raise _EntryUnsupported(f"{path!r} belongs to the store itself")
                child = self._open(source, name, info, path)
                try:
                    self._read_child(child, target, name, path)
                finally:
                    os.close(child)
            elif stat.S_ISREG(info.st_mode):
                child = self._open(source, name, info, path)
                with os.fdopen(child, "rb") as stream:
                    self._read_file(stream, target, name, path)
            else:
                kind = "a symbolic link" if stat.S_ISLNK(info.st_mode) else "a special file"
                raise _EntryUnsupported(f"{path!r} is {kind}")

    def _read_child(self, child: int, target: int | None, name: str, path: str) -> None:
        before = len(self._files)
        if target is None:
            self._read_folder(child, None, f"{path}/")
        else:
            os.mkdir(name, 0o700, dir_fd=target)
            copied = os.open(name, _OPEN_FOLDER, dir_fd=target)
            try:
                self._read_folder(child, copied, f"{path}/")
                if len(self._files) != before:
                    _seal_folder(copied, 0o555 | self._added_mode)
            finally:
                os.close(copied)
        if len(self._files) == before:
            # The digest doesn't cover empty folders, so a revision has none.
            if self._folder is None:
                raise _EntryUnsupported(f"{path!r} is an empty folder")
            if target is not None:
                os.rmdir(name, dir_fd=target)

    def _read_file(self, stream, target: int | None, name: str, path: str) -> None:
        info = os.fstat(stream.fileno())
        if self._folder is not None and info.st_nlink == 0:
            raise _EntryChanged(f"{path!r} was deleted")
        if self._folder is not None and info.st_nlink != 1:
            raise _EntryUnsupported(f"{path!r} is a file with more than one name (a hard link)")
        executable = bool(info.st_mode & 0o111)
        digest = hashlib.sha256()
        size = 0

        def chunks() -> Iterator[bytes]:
            nonlocal size
            while True:
                with _noticing(repr(path)):
                    chunk = stream.read(_READ_BYTES)
                if not chunk:
                    return
                digest.update(chunk)
                size += len(chunk)
                yield chunk

        if target is None:
            for _ in chunks():
                pass
        else:
            mode = 0o555 if executable else 0o444
            _write_file(target, name, chunks(), mode | self._added_mode)
            _reached("file_copied")
        self._files.append(
            LocalRevisionFile(path, digest.hexdigest(), size, "100755" if executable else "100644")
        )

    def _names(self, source: int, prefix: str) -> list[str]:
        with _noticing(repr(prefix or ".")):
            names = sorted(os.listdir(source))
        if self._ignore is not None and self._folder is not None:
            # What copytree passes: the folder as given, and names joined to it.
            folder = os.path.join(self._folder, prefix[:-1]) if prefix else self._folder
            ignored = self._ignore(folder, list(names))
            if isinstance(ignored, str):
                raise TypeError("ignore must return a collection of names, not one string.")
            # Asked with ``in``, as copytree does, so a collection may have its own idea
            # of what it holds. An iterator can be read only once.
            if not isinstance(ignored, Container):
                ignored = set(ignored)
            names = [name for name in names if name not in ignored]
        seen: dict[str, str] = {}
        for name in names:
            try:
                name.encode("utf-8")
            except UnicodeEncodeError:
                raise _EntryUnsupported(f"the name {prefix + name!r} is not UTF-8") from None
            other = seen.setdefault(unicodedata.normalize("NFC", name).casefold(), name)
            if other != name:
                raise _EntryUnsupported(
                    f"{prefix + other!r} and {prefix + name!r} are one name on a disk that "
                    "ignores case"
                )
        return names

    @staticmethod
    def _open(parent: int, name: str, expected: os.stat_result, path: str) -> int:
        flags = _OPEN_FOLDER if stat.S_ISDIR(expected.st_mode) else _OPEN
        with _noticing(repr(path)):
            descriptor = os.open(name, flags, dir_fd=parent)
        opened = os.fstat(descriptor)
        if _identity(opened) != _identity(expected) or stat.S_IFMT(opened.st_mode) != stat.S_IFMT(
            expected.st_mode
        ):
            os.close(descriptor)
            raise _EntryChanged(f"{path!r} was replaced")
        return descriptor


def _write_file(folder: int, name: str, chunks: Iterable[bytes], mode: int) -> None:
    descriptor = os.open(name, _CREATE, 0o600, dir_fd=folder)
    with os.fdopen(descriptor, "wb") as stream:
        for chunk in chunks:
            stream.write(chunk)
        stream.flush()
        os.fchmod(descriptor, mode)
        os.fsync(descriptor)


def _seal_folder(folder: int, mode: int = 0o555) -> None:
    os.fchmod(folder, mode)
    os.fsync(folder)


def _removed(folder: int, name: str) -> bool:
    try:
        _remove(folder, name)
    except _EntryChanged:
        return False
    except OSError as error:
        # Something was added after the listing, by an owner that lost its lock.
        if error.errno in {errno.ENOTEMPTY, errno.EEXIST}:
            return False
        raise
    return True


def _remove(folder: int, name: str, *, nested: bool = False) -> None:
    """Delete one entry and all below it. Another process may be deleting it too.

    What can't be deleted stays, with the folders above it, and doesn't stop the rest.
    The first error is raised at the end, so a return means that nothing is left.
    """

    info = _lstat(folder, name)
    if info is None:
        return

    def remove_name() -> None:
        remove = os.rmdir if stat.S_ISDIR(info.st_mode) else os.unlink
        try:
            remove(name, dir_fd=folder)
        except PermissionError:
            if not nested:
                raise
            # We made this parent writable. A writer that lost its lock
            # can seal it again. Check before visiting any more siblings.
            if not os.fstat(folder).st_mode & 0o200:
                raise _EntryChanged(f"{name!r} is still being written") from None
            # Another cleaner may already have made it writable again.
            # A lasting permission error still propagates.
            remove(name, dir_fd=folder)

    with suppress(FileNotFoundError):
        if not stat.S_ISDIR(info.st_mode):
            remove_name()
            return
        failed: OSError | _EntryChanged | None = None
        others = 0
        descriptor = os.open(name, _OPEN_FOLDER, dir_fd=folder)
        try:
            os.fchmod(descriptor, 0o700)
            for child in os.listdir(descriptor):
                try:
                    _remove(descriptor, child, nested=True)
                except (OSError, _EntryChanged) as error:
                    others += failed is not None
                    failed = failed or error
        finally:
            os.close(descriptor)
        if failed is not None:
            if others:
                failed.add_note(f"{others} more in {name!r} couldn't be deleted either.")
            raise failed
        remove_name()


def _make_folders(path: Path) -> None:
    """Create ``path`` and its missing parents, each one synced into its parent."""

    missing = []
    while not path.exists():
        missing.append(path)
        path = path.parent
    for folder in reversed(missing):
        with suppress(FileExistsError):
            folder.mkdir(mode=0o700)
        parent = os.open(folder.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
        try:
            os.fsync(parent)
        finally:
            os.close(parent)


def _open_or_make(root: int, name: str, path: Path) -> int:
    with suppress(FileExistsError):
        if _lstat(root, name) is None:
            os.mkdir(name, 0o700, dir_fd=root)
    try:
        return os.open(name, _OPEN_FOLDER, dir_fd=root)
    except OSError as error:
        if error.errno in {errno.ELOOP, errno.ENOTDIR}:
            raise LocalRevisionStoreError(f"{path / name} is not a folder.") from None
        raise

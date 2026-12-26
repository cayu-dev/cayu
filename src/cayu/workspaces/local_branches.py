"""Working folders made from a revision, found again by id and kept until deleted."""

from __future__ import annotations

import hashlib
import inspect
import json
import os
import stat
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from cayu._task_wait import run_thread_to_completion
from cayu.workspaces import revision_store
from cayu.workspaces.revision_store import (
    _OPEN,
    _OPEN_FOLDER,
    IgnoreRule,
    LocalRevisionDamagedError,
    LocalRevisionFile,
    LocalRevisionNotFoundError,
    LocalRevisionRetryError,
    LocalRevisionStore,
    LocalRevisionStoreError,
    _EntryUnsupported,
    _Folders,
    _leads_to,
    _load_entry,
    _lstat,
    _manifest,
    _not_found,
    _noticing,
    _open_or_make,
    _read_entry,
    _read_regular,
    _read_source,
    _remove,
    _seal_folder,
    _write_file,
)
from cayu.workspaces.revision_store import _label as _revision_label

# One branch in the store's folder:
#
#   branches/<id>/branch.json  its id and its parent's id
#                 parent.json  the parent's manifest, so the parent may be deleted
#                 tree/        the working folder
#
# Nothing here locks a branch. Two processes that make one id both make a copy, and
# one rename wins; what is written in ``tree`` afterwards is up to the application.
_BRANCHES = "branches"

# The points at which a killed process leaves a different state behind.
_CREATE_STEPS = (
    "branches_ready",
    "staging_created",
    "file_copied",
    "parent_copied",
    "parent_prepared",
    "branch_written",
    "branch_published",
    "branch_synced",
)


class LocalBranchExistsError(LocalRevisionStoreError):
    """The id belongs to a branch with another parent, or differs from its id in spelling only."""


@dataclass(frozen=True)
class LocalBranchChange:
    """One path that differs from the parent.

    ``before`` is None for a created file and ``after`` for a deleted one. A renamed
    file is one deleted and one created. ``modified`` can mean the mode alone.
    """

    path: str
    operation: Literal["created", "modified", "deleted"]
    before: LocalRevisionFile | None
    after: LocalRevisionFile | None


@dataclass(frozen=True)
class LocalBranch:
    """One working folder. ``path`` is an ordinary folder to read, write and run in."""

    id: str
    path: Path
    parent_id: str
    _store: LocalRevisionStore = field(repr=False, compare=False)

    async def changes(self, *, ignore: IgnoreRule | None = None) -> tuple[LocalBranchChange, ...]:
        """Compare the files with the parent's, sorted by path.

        ``ignore`` works as in ``add_revision`` and gets ``str(path)`` and the folders
        below it. A file that was ignored when the parent was added isn't in the parent,
        so one like it here is ``created`` unless it is ignored again. A file of the
        parent that is ignored here is ``deleted``. Empty folders don't count.

        Each file is read once, so the answer is exact only while nobody writes.
        """

        return await run_thread_to_completion(_changes, self, ignore)


@dataclass(frozen=True)
class LocalBranchList:
    """The ids of a store's branches, and the entries beside them that it didn't make."""

    branch_ids: tuple[str, ...]
    unrecognized: tuple[str, ...]


@dataclass(frozen=True)
class _Record:
    id: str
    parent: str
    files: tuple[LocalRevisionFile, ...]


def checked_branch_id(branch_id: str) -> str:
    if (
        not isinstance(branch_id, str)
        or branch_id in {"", ".", ".."}
        or any(character in branch_id for character in "/\0")
        or not _is_utf8(branch_id)
    ):
        raise ValueError("A branch id is the name of one folder, in UTF-8.")
    return branch_id


def create_branch(
    store: LocalRevisionStore,
    branch_id: str,
    parent: str,
    prepare: Callable[[Path], object] | None,
) -> LocalBranch:
    with store._opened(create=False) as folders:
        if folders is None:
            raise _not_found(_revision_label(parent))
        # A branch outlives its parent. Without either, nothing is written.
        make = _lstat(folders.revisions, parent) is not None
        with _branches(store, folders, make=make) as branches:
            if branches is None:
                raise _not_found(_revision_label(parent))
            revision_store._reached("branches_ready")
            if not _exists(branches, branch_id, parent):
                with store._staged(folders, "branch") as name:
                    _make(store, folders, name, branch_id, parent, prepare)
                    store._publish(
                        folders,
                        name,
                        branches,
                        branch_id,
                        lambda: _require(branches, branch_id, parent),
                    )
                revision_store._reached("branch_published")
            # Also for a branch that was there: its maker may have been killed before this.
            folders.sync(branches, "The branch is stored")
            revision_store._reached("branch_synced")
    return _branch(store, branch_id, parent)


def open_branch(store: LocalRevisionStore, branch_id: str) -> LocalBranch:
    with store._opened(create=False) as folders, _branches(store, folders) as branches:
        if branches is None:
            raise _not_found(_label(branch_id))
        record = _load(branches, branch_id)
        if record.id != branch_id:
            raise _not_found(_label(branch_id))
        return _branch(store, branch_id, record.parent)


def list_branches(store: LocalRevisionStore) -> LocalBranchList:
    ids, unrecognized = [], []
    with store._opened(create=False) as folders, _branches(store, folders) as branches:
        if branches is None:
            return LocalBranchList((), ())
        for name in sorted(os.listdir(branches)):
            info = _lstat(branches, name)
            if info is not None:
                known = stat.S_ISDIR(info.st_mode) and _is_utf8(name)
                (ids if known else unrecognized).append(name)
    return LocalBranchList(tuple(ids), tuple(unrecognized))


def delete_branch(store: LocalRevisionStore, branch_id: str) -> bool:
    with store._opened(create=False) as folders, _branches(store, folders) as branches:
        if folders is None or branches is None:
            return False
        try:
            found = _load(branches, branch_id).id == branch_id
        except LocalRevisionNotFoundError:
            found = False
        except (LocalRevisionDamagedError, OSError):
            # Without a record, only the folder's own name says how the id is spelled.
            if branch_id not in os.listdir(branches):
                raise
            found = True
        if not found:
            # An earlier call may have deleted it without the disk confirming it.
            os.fsync(branches)
            return False
        return store._take_out(folders, branches, branch_id, _label(branch_id))


def _changes(branch: LocalBranch, ignore: IgnoreRule | None) -> tuple[LocalBranchChange, ...]:
    store = branch._store

    # Both from one open entry, so the files and the parent are the same branch's.
    def read(entry: int, branches: int) -> tuple[_Record, tuple[LocalRevisionFile, ...]]:
        record = _read_record(entry, branches, branch.id)
        if (record.id, f"sha256:{record.parent}") != (branch.id, branch.parent_id):
            # This branch was deleted and its id used again. The files aren't its own.
            raise _not_found(f"{_label(branch.id)} made from {branch.parent_id}")
        with _noticing("tree"):
            tree = os.open("tree", _OPEN_FOLDER, dir_fd=entry)
        try:
            return record, _read_source(tree, str(branch.path), ignore, None)
        finally:
            os.close(tree)

    with store._opened(create=False) as folders, _branches(store, folders) as branches:
        if branches is None:
            raise _not_found(_label(branch.id))
        record, files = _load_entry(
            branches, branch.id, _label(branch.id), lambda entry: read(entry, branches)
        )
    before = {file.path: file for file in record.files}
    after = {file.path: file for file in files}
    changes = []
    for path in sorted(before.keys() | after.keys()):
        old, new = before.get(path), after.get(path)
        if old != new:
            operation = "created" if old is None else "deleted" if new is None else "modified"
            changes.append(LocalBranchChange(path, operation, old, new))
    return tuple(changes)


def _make(
    store: LocalRevisionStore,
    folders: _Folders,
    name: str,
    branch_id: str,
    parent: str,
    prepare: Callable[[Path], object] | None,
) -> None:
    """Build the whole branch in staging, so that one rename makes it visible."""

    os.mkdir(name, 0o700, dir_fd=folders.staging)
    staged = os.open(name, _OPEN_FOLDER, dir_fd=folders.staging)

    def copy(entry: int) -> tuple[LocalRevisionFile, ...]:
        # From the start again when the parent was deleted and added meanwhile.
        _remove(staged, "tree")
        os.mkdir("tree", 0o700, dir_fd=staged)
        tree = os.open("tree", _OPEN_FOLDER, dir_fd=staged)
        try:
            files = _read_entry(entry, parent, tree)
            _seal_folder(tree, 0o755)
        finally:
            os.close(tree)
        return files

    try:
        revision_store._reached("staging_created")
        files = _load_entry(folders.revisions, parent, _revision_label(parent), copy)
        revision_store._reached("parent_copied")
        if prepare is not None:
            path = store.root / "staging" / name
            if not _leads_to(path, staged):
                raise LocalRevisionRetryError(f"{path} was removed meanwhile; call again.")
            result = prepare(path / "tree")
            if inspect.isawaitable(result):
                if inspect.iscoroutine(result):
                    result.close()
                raise TypeError("prepare must be a plain function, not an async one.")
            info = _lstat(staged, "tree")
            if _lstat(folders.staging, name) is not None and (
                info is None or not stat.S_ISDIR(info.st_mode)
            ):
                raise LocalRevisionStoreError("prepare left no folder at its path.")
            _sync(staged, "tree", _OPEN_FOLDER)
        revision_store._reached("parent_prepared")
        _write_file(staged, "parent.json", (_manifest(files),), 0o444)
        _write_file(staged, "branch.json", (_record_bytes(branch_id, parent),), 0o444)
        os.fsync(staged)
        revision_store._reached("branch_written")
    finally:
        os.close(staged)


def _sync(folder: int, name: str, flags: int) -> None:
    """Sync a file, or a folder and what is below it. Links are left alone."""

    descriptor = os.open(name, flags, dir_fd=folder)
    try:
        if flags == _OPEN_FOLDER:
            for child in os.listdir(descriptor):
                info = _lstat(descriptor, child)
                # A file that is gone by now needs no sync.
                with suppress(FileNotFoundError):
                    if info is not None and stat.S_ISDIR(info.st_mode):
                        _sync(descriptor, child, _OPEN_FOLDER)
                    elif info is not None and stat.S_ISREG(info.st_mode):
                        _sync(descriptor, child, _OPEN)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _exists(branches: int, branch_id: str, parent: str) -> bool:
    try:
        _require(branches, branch_id, parent)
    except LocalRevisionNotFoundError:
        return False
    return True


def _require(branches: int, branch_id: str, parent: str) -> None:
    """Raise unless the branch is there and has that parent."""

    record = _load(branches, branch_id)
    if record.id != branch_id:
        raise LocalBranchExistsError(
            f"This disk can't tell {branch_id!r} from the stored branch {record.id!r}."
        )
    if record.parent != parent:
        raise LocalBranchExistsError(
            f"The {_label(branch_id)} exists with the parent sha256:{record.parent}."
        )


def _load(branches: int, branch_id: str) -> _Record:
    return _load_entry(
        branches,
        branch_id,
        _label(branch_id),
        lambda entry: _read_record(entry, branches, branch_id),
    )


def _read_record(entry: int, branches: int, branch_id: str) -> _Record:
    manifest = _read_regular(entry, "parent.json")
    parent = hashlib.sha256(manifest).hexdigest()
    content = _read_regular(entry, "branch.json")
    try:
        stored = json.loads(content)["id"]
    except (ValueError, KeyError, TypeError):
        raise _EntryUnsupported("branch.json isn't a branch's record") from None
    # Comparing the bytes checks the id's type and that the parent is the recorded one.
    if not isinstance(stored, str) or content != _record_bytes(stored, parent):
        raise _EntryUnsupported("branch.json and parent.json don't belong together")
    # A disk that ignores case or accent forms opens a branch under other spellings too.
    if stored != branch_id and branch_id in os.listdir(branches):
        raise _EntryUnsupported(f"its record is the one of {stored!r}")
    with _noticing("tree"):
        if not stat.S_ISDIR(os.stat("tree", dir_fd=entry, follow_symlinks=False).st_mode):
            raise _EntryUnsupported("tree is not a folder")
    files = tuple(
        LocalRevisionFile(file["path"], file["sha256"], file["bytes"], file["git_mode"])
        for file in json.loads(manifest)
    )
    return _Record(stored, parent, files)


def _record_bytes(branch_id: str, parent: str) -> bytes:
    return json.dumps({"id": branch_id, "parent": f"sha256:{parent}"}).encode()


def _branch(store: LocalRevisionStore, branch_id: str, parent: str) -> LocalBranch:
    path = store.root / _BRANCHES / branch_id / "tree"
    return LocalBranch(id=branch_id, path=path, parent_id=f"sha256:{parent}", _store=store)


def _label(branch_id: str) -> str:
    return f"branch {branch_id!r}"


def _is_utf8(name: str) -> bool:
    try:
        name.encode()
    except UnicodeEncodeError:
        return False
    return True


@contextmanager
def _branches(
    store: LocalRevisionStore, folders: _Folders | None, *, make: bool = False
) -> Iterator[int | None]:
    """Yield the open folder of branches, or None when there is none and it isn't made."""

    if folders is None or (not make and _lstat(folders.root, _BRANCHES) is None):
        yield None
        return
    descriptor = _open_or_make(folders.root, _BRANCHES, store.root)
    try:
        if make:
            os.fsync(folders.root)
        yield descriptor
    finally:
        os.close(descriptor)

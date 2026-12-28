"""Record one revision as a branch's result, after the application's check of its files.

The revision is named by its content and nothing here reads the branch's working folder. A
machine that sees an old state of a shared disk can miss the revision or an earlier result,
which is an error, but it can't record other files than the caller named.
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Awaitable, Callable
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

from cayu._task_wait import run_thread_to_completion
from cayu.workspaces import revision_store
from cayu.workspaces.local_branches import (
    _SEALED,
    LocalBranch,
    LocalBranchChange,
    _branches,
    _compare,
    _label,
    _read_own_record,
    _Record,
    _sealed_bytes,
)
from cayu.workspaces.revision_store import (
    _OPEN_FOLDER,
    LocalRevision,
    LocalRevisionFile,
    LocalRevisionNotFoundError,
    LocalRevisionRetryError,
    _damaged,
    _EntryChanged,
    _EntryUnsupported,
    _Folders,
    _hex,
    _identity,
    _leads_to,
    _load_entry,
    _lstat,
    _not_found,
    _read_entry,
    _revision_id,
    _write_file,
)
from cayu.workspaces.revision_store import _label as _revision_label

# The points at which a killed process leaves a different state behind.
_SEAL_STEPS = (
    "revision_read",
    "revision_checked",
    "revision_synced",
    "seal_written",
    "seal_published",
    "seal_synced",
)


@dataclass(frozen=True)
class LocalBranchDraft:
    """What a branch is about to be sealed as.

    ``path`` is the stored revision's own read-only folder. A check that needs to write
    makes a copy.
    """

    path: Path
    changes: tuple[LocalBranchChange, ...]
    revision_id: str
    parent_id: str


@dataclass(frozen=True)
class LocalBranchSeal:
    """The one revision a branch was sealed as, and how it differs from the parent.

    ``already_sealed`` says that another call recorded it. The files aren't read then,
    and the application may have deleted the revision since.
    """

    revision: LocalRevision
    changes: tuple[LocalBranchChange, ...]
    already_sealed: bool


SealCheck = Callable[[LocalBranchDraft], Awaitable[None] | None]


async def seal_branch(
    branch: LocalBranch, revision_id: str, check: SealCheck | None
) -> LocalBranchSeal:
    if check is not None and not callable(check):
        raise TypeError("check must be a function that takes the draft.")
    sealing = _Sealing(branch, _hex(revision_id))
    try:
        sealed = await run_thread_to_completion(sealing.open)
        if sealed is None:
            if check is not None:
                # A plain function runs in the worker thread, an async one in the caller's loop.
                answer = await run_thread_to_completion(check, sealing.draft)
                if inspect.isawaitable(answer):
                    answer = await answer
                if answer is not None:
                    # A returned False would otherwise pass for a yes.
                    raise TypeError("check must raise to refuse, and return nothing.")
            sealed = await run_thread_to_completion(sealing.record, check is not None)
    except BaseException as error:
        await run_thread_to_completion(
            sealing.held.__exit__, type(error), error, error.__traceback__
        )
        raise
    await run_thread_to_completion(sealing.held.__exit__, None, None, None)
    return sealed


@dataclass
class _Sealing:
    """One attempt. ``held`` has what stays open until the record is written.

    The store, the branch and the revision are opened once, and everything is read and
    written through those open folders. A path is only a name for them, which can come to
    mean something else during a long check, so ``_require_same`` compares the two right
    before each step that others can see.
    """

    branch: LocalBranch
    target: str
    held: ExitStack = field(default_factory=ExitStack)
    draft: LocalBranchDraft = field(init=False)
    _folders: _Folders = field(init=False)
    _branches: int = field(init=False)
    _entry: int = field(init=False)
    _revision: int = field(init=False)
    _files: tuple[LocalRevisionFile, ...] = field(init=False)

    def open(self) -> LocalBranchSeal | None:
        """Read the revision, or return what the branch was already sealed as."""

        branch, store = self.branch, self.branch._store
        folders = self.held.enter_context(store._opened(create=False))
        branches = self.held.enter_context(_branches(store, folders))
        if folders is None or branches is None:
            raise _not_found(_label(branch.id))
        self._folders, self._branches = folders, branches

        attempts: list[int] = []

        def opened(entry: int) -> tuple[_Record, int]:
            attempts.append(entry)
            if len(attempts) > 1:
                # Asked again, because the first entry was replaced by another branch.
                raise self._gone()
            return _read_own_record(entry, branches, branch), self._keep(entry)

        record, self._entry = _load_entry(branches, branch.id, _label(branch.id), opened)
        if record.sealed is not None:
            return self._recorded(record, record.sealed)
        try:
            self._files, self._revision = _load_entry(
                folders.revisions,
                self.target,
                _revision_label(self.target),
                lambda entry: (_read_entry(entry, self.target), self._keep(entry)),
            )
        except LocalRevisionNotFoundError as error:
            raise LocalRevisionNotFoundError(
                f"{error} Store the branch's files with add_revision first, on the machine "
                "that did the work. If another machine has just stored them, this one may "
                "not see it yet: call again."
            ) from None
        revision = store._revision(self.target, self._files)
        self.draft = LocalBranchDraft(
            path=revision.path,
            changes=_compare(record.files, self._files),
            revision_id=revision.id,
            parent_id=branch.parent_id,
        )
        revision_store._reached("revision_read")
        self._require_same(revision=True)
        return None

    def _keep(self, folder: int) -> int:
        kept = os.dup(folder)
        self.held.callback(os.close, kept)
        return kept

    def record(self, checked: bool) -> LocalBranchSeal:
        """Record the revision in the branch, unless another call has recorded one."""

        store, folders = self.branch._store, self._folders
        if checked:
            self._require_same_files()
        revision_store._reached("revision_checked")
        # A check can take long, so another call may have been faster.
        if (sealed := self._sealed_by_another()) is not None:
            return sealed
        self._require_same(revision=True)
        # Whoever stored it may have been killed before this.
        folders.sync(folders.revisions, "The revision is stored")
        revision_store._reached("revision_synced")
        if not self._link_record():
            sealed = self._sealed_by_another()
            if sealed is None:
                raise LocalRevisionRetryError(
                    f"The {_label(self.branch.id)} was sealed meanwhile; call again."
                )
            return sealed
        self._confirm()
        return LocalBranchSeal(
            store._revision(self.target, self._files), self.draft.changes, already_sealed=False
        )

    def _require_same_files(self) -> None:
        """Raise unless the check was given, and left, the files that the id names."""

        self._require_same(revision=True)
        try:
            _read_entry(self._revision, self.target)
        except (_EntryChanged, _EntryUnsupported) as error:
            # Files that are missing because the revision is being deleted aren't damage.
            self._require_same(revision=True)
            raise _damaged(
                _revision_label(self.target),
                f"{error}, since the check ran. A check that needs to write makes its own copy",
            ) from None

    def _link_record(self) -> bool:
        """Write the result into the branch. Return False when another result is there."""

        store, folders = self.branch._store, self._folders
        with store._staged(folders, "seal") as name:
            os.mkdir(name, 0o700, dir_fd=folders.staging)
            staged = os.open(name, _OPEN_FOLDER, dir_fd=folders.staging)
            try:
                _write_file(staged, _SEALED, (_sealed_bytes(self._files),), 0o444)
                os.fsync(staged)
                revision_store._reached("seal_written")
                self._require_same()
                # A link never replaces a file, so the first one stays. No lock decides it.
                try:
                    os.link(_SEALED, _SEALED, src_dir_fd=staged, dst_dir_fd=self._entry)
                except FileExistsError:
                    # A network disk may repeat a link that already worked.
                    ours = os.stat(_SEALED, dir_fd=staged, follow_symlinks=False)
                    there = _lstat(self._entry, _SEALED)
                    if there is None or not os.path.samestat(ours, there):
                        return False
                except FileNotFoundError:
                    self._require_same()
                    raise
            finally:
                os.close(staged)
        revision_store._reached("seal_published")
        return True

    def _sealed_by_another(self) -> LocalBranchSeal | None:
        branch = self.branch
        ours = _identity(os.fstat(self._entry))

        def read(entry: int) -> _Record:
            if _identity(os.fstat(entry)) != ours:
                raise self._gone()
            return _read_own_record(entry, self._branches, branch)

        record = _load_entry(self._branches, branch.id, _label(branch.id), read)
        return None if record.sealed is None else self._recorded(record, record.sealed)

    def _recorded(self, record: _Record, files: tuple[LocalRevisionFile, ...]) -> LocalBranchSeal:
        # Its writer may have been killed before this.
        self._confirm()
        revision = self.branch._store._revision(_hex(_revision_id(files)), files)
        return LocalBranchSeal(revision, _compare(record.files, files), already_sealed=True)

    def _confirm(self) -> None:
        self._folders.sync(self._entry, "The branch is sealed")
        revision_store._reached("seal_synced")
        self._require_same()

    def _require_same(self, *, revision: bool = False) -> None:
        """Raise unless the paths still lead to the store, branch and revision opened first."""

        store = self.branch._store
        if not _leads_to(store.root, self._folders.root):
            raise LocalRevisionRetryError(f"{store.root} was replaced meanwhile; call again.")
        if not _leads_to(self.branch.path.parent, self._entry):
            raise self._gone()
        if revision and not _leads_to(self.draft.path.parent, self._revision):
            raise LocalRevisionRetryError(
                f"The {_revision_label(self.target)} was deleted meanwhile; call again."
            )

    def _gone(self) -> LocalRevisionNotFoundError:
        """The branch was deleted meanwhile, also if its id is used again."""

        return _not_found(f"{_label(self.branch.id)} that was being sealed")

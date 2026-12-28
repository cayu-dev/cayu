"""LocalBranch.seal: the check, killed processes, races and old views of a shared disk."""

from __future__ import annotations

import asyncio
import errno
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import pytest
from tests.workspaces.test_revision_store import (
    _async_test,
    _kill_at,
    _run_together,
    _staging,
    folder,  # noqa: F401
    store,  # noqa: F401
)

from cayu.workspaces import (
    LocalBranch,
    LocalBranchDraft,
    LocalRevisionDamagedError,
    LocalRevisionNotFoundError,
    LocalRevisionRetryError,
    LocalRevisionStore,
    local_branch_seals,
    revision_store,
)

# ruff: noqa: F811
pytestmark = pytest.mark.skipif(os.name == "nt", reason="The store needs POSIX files.")


async def _edited(store: LocalRevisionStore, folder: Path, branch_id: str = "b") -> LocalBranch:
    parent = await store.add_revision(folder)
    branch = await store.create_branch(branch_id, parent=parent.id)
    (branch.path / "prompts/system.md").write_text("Be kind.\n")
    return branch


async def _stored(store: LocalRevisionStore, folder: Path) -> tuple[LocalBranch, str]:
    """An edited branch and the id of the revision made from it."""

    branch = await _edited(store, folder)
    return branch, (await store.add_revision(branch.path)).id


async def _open(store: LocalRevisionStore) -> bool:
    """Whether the branch is unsealed and nothing of an attempt is left."""

    return (await store.open_branch("b")).sealed is None and _staging(store) == []


def _refuse(draft: LocalBranchDraft) -> None:
    raise AssertionError("The check ran.")


@_async_test
async def test_a_seal_is_the_checked_files_under_their_digest(
    store: LocalRevisionStore, folder: Path
) -> None:
    branch = await _edited(store, folder)
    (branch.path / "new").write_text("new")
    (branch.path / "run.sh").unlink()
    revision = await store.add_revision(branch.path)
    drafts: list[LocalBranchDraft] = []

    def check(draft: LocalBranchDraft) -> None:
        drafts.append(draft)
        assert (draft.path / "prompts/system.md").read_text() == "Be kind.\n"
        assert not os.access(draft.path / "new", os.W_OK) or os.geteuid() == 0

    # The branch's folder is never read, so what is written by now doesn't matter.
    (branch.path / "new").write_text("newer")
    (branch.path / "link").symlink_to("/nowhere")
    assert branch.sealed is None
    sealed = await branch.seal(revision.id, check=check)

    assert (sealed.revision, sealed.already_sealed) == (revision, False)
    assert [(c.operation, c.path) for c in sealed.changes] == [
        ("created", "new"),
        ("modified", "prompts/system.md"),
        ("deleted", "run.sh"),
    ]
    draft = drafts[0]
    assert (draft.changes, draft.revision_id) == (sealed.changes, sealed.revision.id)
    assert draft.parent_id == branch.parent_id
    assert (sealed.revision.path / "new").read_text() == "new"
    assert await store.open_revision(sealed.revision.id) == sealed.revision
    assert _staging(store) == os.listdir(store.root / "locks") == []

    # Later calls answer from the record, whatever id they name.
    again = await (await store.open_branch("b")).seal(branch.parent_id, check=_refuse)
    assert again.already_sealed
    assert (again.revision, again.changes) == (sealed.revision, sealed.changes)
    for found in (
        await store.open_branch("b"),
        await store.create_branch("b", parent=branch.parent_id),
    ):
        assert found.sealed == sealed.revision.id


@_async_test
async def test_an_async_check_runs_in_the_callers_loop(
    store: LocalRevisionStore, folder: Path
) -> None:
    branch, revision_id = await _stored(store, folder)
    loop = asyncio.get_running_loop()

    async def refuse(draft: LocalBranchDraft) -> None:
        await asyncio.sleep(0)
        assert asyncio.get_running_loop() is loop
        raise PermissionError(draft.changes[0].path)

    with pytest.raises(PermissionError, match=r"prompts/system\.md"):
        await branch.seal(revision_id, check=refuse)
    assert await _open(store)

    async def accept(draft: LocalBranchDraft) -> None:
        await asyncio.sleep(0)

    assert not (await branch.seal(revision_id, check=accept)).already_sealed


@_async_test
async def test_a_check_that_answers_instead_of_raising_is_refused(
    store: LocalRevisionStore, folder: Path
) -> None:
    branch, revision_id = await _stored(store, folder)

    async def later(draft: LocalBranchDraft) -> bool:
        return False

    for check in (lambda draft: False, lambda draft: True, later):
        with pytest.raises(TypeError, match="must raise to refuse"):
            await branch.seal(revision_id, check=check)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="must be a function"):
        await branch.seal(revision_id, check="prompts/*")  # type: ignore[arg-type]
    assert await _open(store)


@_async_test
async def test_a_check_that_writes_to_the_revision_is_refused(
    store: LocalRevisionStore, folder: Path
) -> None:
    branch, revision_id = await _stored(store, folder)

    def rewrite(draft: LocalBranchDraft) -> None:
        (draft.path / "run.sh").chmod(0o755)
        (draft.path / "run.sh").write_text("changed")

    def add_folder(draft: LocalBranchDraft) -> None:
        draft.path.chmod(0o755)
        (draft.path / "empty").mkdir()

    def add_beside(draft: LocalBranchDraft) -> None:
        (draft.path.parent / "report").touch()

    for check in (rewrite, add_folder, add_beside):
        with pytest.raises(LocalRevisionDamagedError, match="makes its own copy"):
            await branch.seal(revision_id, check=check)
        assert await _open(store)
        with pytest.raises(LocalRevisionDamagedError):
            await branch.seal(revision_id, check=_refuse)
        # As for any damage: delete it and store the files again.
        await store.delete_revision(revision_id)
        assert (await store.add_revision(branch.path)).id == revision_id


@pytest.mark.parametrize("plain", [False, True])
@_async_test
async def test_a_cancelled_check_leaves_the_branch_open(
    store: LocalRevisionStore, folder: Path, plain: bool
) -> None:
    branch, revision_id = await _stored(store, folder)
    loop, started = asyncio.get_running_loop(), asyncio.Event()

    def check_plain(draft: LocalBranchDraft) -> None:
        loop.call_soon_threadsafe(started.set)

    async def check(draft: LocalBranchDraft) -> None:
        started.set()
        await asyncio.Event().wait()

    task = asyncio.create_task(branch.seal(revision_id, check=check_plain if plain else check))
    if plain:
        # Cancelled while the revision is read: the thread finishes, and nothing follows it.
        await asyncio.sleep(0)
    else:
        await started.wait()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not (plain and started.is_set())
    assert await _open(store)
    assert os.listdir(store.root / "locks") == []


@_async_test
async def test_a_check_may_raise_what_a_future_cannot_carry(
    store: LocalRevisionStore, folder: Path
) -> None:
    branch, revision_id = await _stored(store, folder)
    with pytest.raises(RuntimeError, match="StopIteration"):
        await branch.seal(revision_id, check=lambda draft: next(iter(())))
    assert await _open(store)


def test_a_loop_that_shuts_down_waits_for_the_part_that_runs(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    branch, revision_id = asyncio.run(_stored(store, folder))
    recording, staged = threading.Event(), []

    def linger(step: str) -> None:
        if step == "seal_written":
            recording.set()
            # Long enough for the shutdown to clean up, if it doesn't wait.
            time.sleep(0.5)
            staged.append(_staging(store))

    async def fail() -> None:
        await asyncio.to_thread(recording.wait)
        raise ValueError("other work failed")

    async def both() -> None:
        await asyncio.gather(branch.seal(revision_id), fail())

    monkeypatch.setattr(revision_store, "_reached", linger)
    with pytest.raises(ValueError, match="other work failed"):
        asyncio.run(both())
    assert len(staged) == len(staged[0]) == 1
    assert _staging(store) == os.listdir(store.root / "locks") == []
    sealed = asyncio.run(branch.seal(revision_id, check=_refuse))
    asyncio.run(sealed.revision.verify())


@_async_test
async def test_a_store_that_moved_during_the_check_seals_nothing(
    store: LocalRevisionStore, folder: Path, tmp_path: Path
) -> None:
    _, revision_id = await _stored(store, folder)
    other = LocalRevisionStore(tmp_path / "other")
    await other.add_revision(folder)
    link = tmp_path / "link"
    link.symlink_to(store.root)
    seen: list[bool] = []

    def check(draft: LocalBranchDraft) -> None:
        link.unlink()
        link.symlink_to(other.root)
        seen.append(draft.path.exists())

    branch = await LocalRevisionStore(link).open_branch("b")
    with pytest.raises(LocalRevisionRetryError):
        await branch.seal(revision_id, check=check)
    assert seen == [False]
    assert await _open(store)


@_async_test
async def test_a_file_of_the_parent_that_ignore_leaves_out_is_a_deleted_one(
    store: LocalRevisionStore, folder: Path
) -> None:
    branch = await _edited(store, folder)
    (branch.path / ".venv").mkdir()
    (branch.path / ".venv/x").symlink_to("/nowhere")
    revision = await store.add_revision(
        branch.path, ignore=shutil.ignore_patterns(".venv", "run.sh")
    )
    sealed = await branch.seal(revision.id)
    assert [(c.operation, c.path) for c in sealed.changes] == [
        ("modified", "prompts/system.md"),
        ("deleted", "run.sh"),
    ]


@_async_test
async def test_a_seal_needs_neither_its_parent_nor_later_its_revision(
    store: LocalRevisionStore, folder: Path
) -> None:
    branch, revision_id = await _stored(store, folder)
    await store.delete_revision(branch.parent_id)
    sealed = await branch.seal(revision_id)
    await store.delete_revision(sealed.revision.id)
    again = await branch.seal(revision_id, check=_refuse)
    assert (again.already_sealed, again.revision) == (True, sealed.revision)
    with pytest.raises(LocalRevisionNotFoundError):
        await again.revision.verify()


@_async_test
async def test_an_unchanged_branch_is_sealed_as_its_parent(
    store: LocalRevisionStore, folder: Path
) -> None:
    parent = await store.add_revision(folder)
    sealed = await (await store.create_branch("b", parent=parent.id)).seal(parent.id)
    assert (sealed.revision, sealed.changes) == (parent, ())


@_async_test
async def test_a_damaged_record_is_never_taken_for_an_open_branch(
    store: LocalRevisionStore, folder: Path
) -> None:
    branch, revision_id = await _stored(store, folder)
    await branch.seal(revision_id)
    record = branch.path.parent / "sealed.json"
    whole = record.read_bytes()
    stored = json.loads(whole)
    stored["files"][0]["bytes"] += 1
    record.chmod(0o644)
    for content in (b"", b"[]", b'{"files": 1}', json.dumps(stored).encode(), whole + b" "):
        record.write_bytes(content)
        with pytest.raises(LocalRevisionDamagedError, match=r"sealed\.json"):
            await branch.seal(revision_id)
        with pytest.raises(LocalRevisionDamagedError, match=r"sealed\.json"):
            await store.open_branch("b")
    assert await store.delete_branch("b")


# Killed processes, races and lost locks


@_async_test
async def test_seal_steps_are_the_ones_the_code_lists(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    branch, revision_id = await _stored(store, folder)
    reached: list[str] = []
    monkeypatch.setattr(revision_store, "_reached", reached.append)
    await branch.seal(revision_id)
    assert tuple(dict.fromkeys(reached)) == local_branch_seals._SEAL_STEPS


@pytest.mark.parametrize("step", local_branch_seals._SEAL_STEPS)
@_async_test
async def test_seal_killed_at_each_step_is_repeated(
    store: LocalRevisionStore, folder: Path, step: str
) -> None:
    branch, first = await _stored(store, folder)
    (branch.path / "later").write_text("later")
    second = (await store.add_revision(branch.path)).id
    _kill_at(step, store.root, "seal", revision=first)
    recorded = step in {"seal_published", "seal_synced"}

    # Until the record is there, the next call decides.
    checked: list[str] = []
    sealed = await branch.seal(second, check=lambda draft: checked.append(draft.revision_id))
    assert sealed.already_sealed == recorded
    assert sealed.revision.id == (first if recorded else second)
    assert checked == ([] if recorded else [second])
    await sealed.revision.verify()
    leftovers = await store.delete_leftovers()
    assert leftovers.in_use == leftovers.unrecognized == ()
    assert _staging(store) == []


@pytest.mark.parametrize("unlocked", [False, True])
@_async_test
async def test_processes_sealing_one_branch_get_one_result(
    store: LocalRevisionStore, folder: Path, unlocked: bool
) -> None:
    branch = await _edited(store, folder)
    job = {"root": str(store.root), "actions": ["seal"], "unlocked": unlocked, "mark": True}
    jobs = []
    for number in range(6):
        (branch.path / "number").write_text(str(number))
        jobs.append(job | {"revision": (await store.add_revision(branch.path)).id})
    outcomes = _run_together(jobs)
    results = [outcome[1] for child in outcomes for outcome in child]
    assert len({revision for revision, _ in results}) == 1
    made = [i for i, child in enumerate(outcomes) if not child[0][1][1]]
    assert [jobs[i]["revision"] for i in made] == [results[0][0]]
    # One call made it. Several may have asked the check.
    assert sorted(already for _, already in results) == [False] + [True] * 5
    assert 1 <= len((store.root.parent / "checked").read_text()) <= 6
    assert (await store.open_branch("b")).sealed == results[0][0]
    assert _staging(store) == []


@_async_test
async def test_processes_sealing_equal_files_store_them_once(
    store: LocalRevisionStore, folder: Path
) -> None:
    jobs = []
    for number in range(6):
        await _edited(store, folder, str(number))
        jobs.append({"root": str(store.root), "actions": ["seal"], "branch": str(number)})
    outcomes = _run_together(jobs)
    assert len({child[0][1][0] for child in outcomes}) == 1
    assert not any(child[0][1][1] for child in outcomes)
    assert len((await store.list_revisions()).revision_ids) == 2
    assert _staging(store) == []


@pytest.mark.parametrize("unlocked", [False, True])
@_async_test
async def test_processes_making_sealing_and_deleting_never_see_half_a_result(
    store: LocalRevisionStore, folder: Path, unlocked: bool
) -> None:
    parent = await store.add_revision(folder)
    base = {"root": str(store.root), "id": parent.id, "times": 15, "unlocked": unlocked}
    maker, sealer = base | {"actions": ["branch"]}, base | {"actions": ["seal"]}
    deleter = base | {"actions": ["delete-branch", "leftovers"]}
    outcomes = _run_together([maker, maker, sealer, sealer, deleter])
    results = [result for child in outcomes for action, result in child if action == "seal"]
    errors = {result for result in results if isinstance(result, str)}
    assert errors <= {"LocalRevisionRetryError", "LocalRevisionNotFoundError"}
    # Every answer names the same whole revision: the parent with what the maker added.
    revisions = (await store.list_revisions()).revision_ids
    assert {result[0] for result in results if isinstance(result, list)} <= {*revisions}
    assert len(revisions) <= 2
    for revision_id in revisions:
        await store.open_revision(revision_id)
    await store.delete_leftovers()
    assert _staging(store) == []


def _seal_elsewhere(store: LocalRevisionStore, revision_id: str) -> None:
    async def seal() -> None:
        branch = await LocalRevisionStore(store.root).open_branch("b")
        assert not (await branch.seal(revision_id)).already_sealed

    asyncio.run(seal())


@pytest.mark.parametrize("when", ["revision_read", "revision_checked", "seal_written"])
@_async_test
async def test_the_first_record_wins_and_the_other_call_returns_it(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch, when: str
) -> None:
    branch, ours = await _stored(store, folder)
    (branch.path / "theirs").write_text("theirs")
    theirs = (await store.add_revision(branch.path)).id
    seen: list[str] = []

    def overtake(step: str) -> None:
        if step == when and not seen:
            seen.append(step)
            _seal_elsewhere(store, theirs)

    monkeypatch.setattr(revision_store, "_reached", overtake)
    sealed = await branch.seal(ours)
    assert (sealed.already_sealed, sealed.revision.id) == (True, theirs)
    assert "theirs" in [change.path for change in sealed.changes]
    assert _staging(store) == []


@_async_test
async def test_a_link_that_a_disk_repeats_is_still_ours(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    branch, revision_id = await _stored(store, folder)
    link = os.link

    def repeat(*args, **kwargs) -> None:
        link(*args, **kwargs)
        link(*args, **kwargs)

    monkeypatch.setattr(os, "link", repeat)
    assert not (await branch.seal(revision_id)).already_sealed


@pytest.mark.parametrize("recreate", [False, True])
@pytest.mark.parametrize(
    "when", ["revision_read", "revision_checked", "seal_written", "seal_published"]
)
@_async_test
async def test_a_branch_deleted_during_its_seal_has_no_result(
    store: LocalRevisionStore,
    folder: Path,
    monkeypatch: pytest.MonkeyPatch,
    when: str,
    recreate: bool,
) -> None:
    branch, revision_id = await _stored(store, folder)
    seen: list[str] = []

    def delete(step: str) -> None:
        if step == when and not seen:
            seen.append(step)
            other = LocalRevisionStore(store.root)
            assert asyncio.run(other.delete_branch("b"))
            if recreate:
                asyncio.run(other.create_branch("b", parent=branch.parent_id))

    monkeypatch.setattr(revision_store, "_reached", delete)
    with pytest.raises((LocalRevisionNotFoundError, LocalRevisionRetryError)):
        await branch.seal(revision_id)
    assert seen
    if recreate:
        # The new branch of that id has nothing of the old one, its result included.
        found = await store.open_branch("b")
        assert (found.sealed, await found.changes()) == (None, ())
    await store.delete_leftovers()
    assert _staging(store) == []


@pytest.mark.parametrize("step", local_branch_seals._SEAL_STEPS)
@_async_test
async def test_a_path_that_leads_to_another_store_never_gets_a_seal(
    store: LocalRevisionStore,
    folder: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    step: str,
) -> None:
    _, revision_id = await _stored(store, folder)
    other = LocalRevisionStore(tmp_path / "other")
    await _stored(other, folder)
    link = tmp_path / "link"
    link.symlink_to(store.root)

    def move(reached: str) -> None:
        if reached == step and link.readlink() == store.root:
            link.unlink()
            link.symlink_to(other.root)

    branch = await LocalRevisionStore(link).open_branch("b")
    monkeypatch.setattr(revision_store, "_reached", move)
    with pytest.raises(LocalRevisionRetryError):
        await branch.seal(revision_id, check=lambda draft: None)
    assert await _open(other)
    sealed = (await store.open_branch("b")).sealed
    # Moved before the record is written, neither has one. Afterwards the branch asked for has.
    assert (sealed is not None) == (step in {"seal_published", "seal_synced"})


@_async_test
async def test_a_branch_replaced_while_it_is_opened_is_not_sealed_in_its_place(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    branch, revision_id = await _stored(store, folder)
    read, seen = local_branch_seals._read_own_record, []

    def replace(*args):
        record = read(*args)
        if not seen:
            seen.append(record)
            other = LocalRevisionStore(store.root)
            asyncio.run(other.delete_branch("b"))
            asyncio.run(other.create_branch("b", parent=branch.parent_id))
        return record

    monkeypatch.setattr(local_branch_seals, "_read_own_record", replace)
    with pytest.raises(LocalRevisionNotFoundError, match="being sealed"):
        await branch.seal(revision_id)
    assert seen
    assert await _open(store)


@pytest.mark.parametrize("again", [False, True])
@pytest.mark.parametrize("when", ["revision_read", "check", "revision_checked"])
@_async_test
async def test_a_revision_deleted_during_the_check_is_not_recorded(
    store: LocalRevisionStore,
    folder: Path,
    monkeypatch: pytest.MonkeyPatch,
    when: str,
    again: bool,
) -> None:
    branch, revision_id = await _stored(store, folder)
    seen: list[str] = []

    def delete(step: str) -> None:
        if step == when and not seen:
            seen.append(step)
            other = LocalRevisionStore(store.root)
            assert asyncio.run(other.delete_revision(revision_id))
            if again:
                # Equal files, but a check that read the folder in between saw none.
                asyncio.run(other.add_revision(branch.path))

    monkeypatch.setattr(revision_store, "_reached", delete)
    with pytest.raises(LocalRevisionRetryError, match="was deleted meanwhile"):
        await branch.seal(revision_id, check=lambda draft: delete("check"))
    assert seen
    assert await _open(store)


# Another machine's old view of a shared disk


def _names_not_seen(monkeypatch: pytest.MonkeyPatch, *paths: Path) -> Callable[[], None]:
    """Hide what another machine made, as an old listing and an old failed lookup do.

    Only looking is affected. The disk still refuses to put a second entry there. Returns
    a function that ends it.
    """

    look, open_, listdir = os.stat, os.open, os.listdir

    def place(folder: int | str | Path) -> tuple[int, int]:
        info = look(folder)
        return info.st_dev, info.st_ino

    hidden = {(place(path.parent), path.name) for path in paths}

    def check(path, folder: int | None) -> None:
        if isinstance(path, int):
            return
        name = os.fspath(path)
        parent = Path(name).parent if folder is None else folder
        if hidden and (place(parent), os.path.basename(name)) in hidden:
            raise FileNotFoundError(errno.ENOENT, os.strerror(errno.ENOENT), name)

    def old_stat(path, *, dir_fd=None, follow_symlinks=True):
        check(path, dir_fd)
        return look(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    def old_open(path, flags, mode=0o777, *, dir_fd=None):
        if not flags & os.O_CREAT:
            check(path, dir_fd)
        return open_(path, flags, mode, dir_fd=dir_fd)

    def old_listdir(path="."):
        return [name for name in listdir(path) if (place(path), name) not in hidden]

    monkeypatch.setattr(os, "stat", old_stat)
    monkeypatch.setattr(os, "open", old_open)
    monkeypatch.setattr(os, "listdir", old_listdir)
    return hidden.clear


@_async_test
async def test_a_revision_not_seen_yet_is_an_error_that_says_what_to_do(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    branch, revision_id = await _stored(store, folder)
    with pytest.raises(LocalRevisionNotFoundError) as caught:
        await branch.seal(f"sha256:{'0' * 64}", check=_refuse)
    for words in ("0" * 64, "add_revision", "on the machine that did the work", "call again"):
        assert words in str(caught.value)
    for wrong in ("candidate", revision_id[7:]):
        with pytest.raises(ValueError, match="revision id"):
            await branch.seal(wrong)

    path = store.root / "revisions" / revision_id[7:]
    see = _names_not_seen(monkeypatch, path)
    with pytest.raises(LocalRevisionNotFoundError, match="call again"):
        await branch.seal(revision_id, check=_refuse)
    see()
    assert await _open(store)
    assert (await branch.seal(revision_id)).revision.id == revision_id


@_async_test
async def test_an_old_view_of_the_branchs_folder_changes_nothing(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    branch = await _edited(store, folder)
    (branch.path / "new").write_text("new")
    revision = await store.add_revision(branch.path)
    see = _names_not_seen(monkeypatch, branch.path / "new", branch.path / "prompts")
    # What the seal must not do: this machine's own reading lacks files, without an error.
    assert (await store.add_revision(branch.path)).id != revision.id
    sealed = await branch.seal(revision.id)
    see()
    assert sealed.revision == revision
    assert [change.path for change in sealed.changes] == ["new", "prompts/system.md"]
    await sealed.revision.verify()


@pytest.mark.parametrize("same", [False, True])
@pytest.mark.parametrize("when", ["before", "revision_read", "revision_checked", "seal_written"])
@_async_test
async def test_a_record_not_seen_yet_is_never_replaced_or_contradicted(
    store: LocalRevisionStore,
    folder: Path,
    monkeypatch: pytest.MonkeyPatch,
    when: str,
    same: bool,
) -> None:
    """The other machine's link comes first. This one's fails and it still sees no record."""

    branch, ours = await _stored(store, folder)
    (branch.path / "theirs").write_text("theirs")
    theirs = ours if same else (await store.add_revision(branch.path)).id
    record = branch.path.parent / "sealed.json"
    seen: list[str] = []

    def overtake(step: str) -> None:
        if step == when and not seen:
            seen.append(step)
            _seal_elsewhere(store, theirs)
            seen.append(record.read_text())
            see.append(_names_not_seen(monkeypatch, record))

    see: list[Callable[[], None]] = []
    await asyncio.to_thread(overtake, "before")
    monkeypatch.setattr(revision_store, "_reached", overtake)
    assert (await store.open_branch("b")).sealed is None
    for _ in range(2):
        with pytest.raises(LocalRevisionRetryError, match="sealed meanwhile; call again"):
            await branch.seal(ours)
    see[0]()
    assert record.read_text() == seen[1]
    sealed = await branch.seal(ours, check=_refuse)
    assert (sealed.already_sealed, sealed.revision.id) == (True, theirs)
    assert _staging(store) == []


@_async_test
async def test_a_record_of_ours_that_is_not_seen_yet_stays(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    branch, revision_id = await _stored(store, folder)
    see: list[Callable[[], None]] = []

    def hide(step: str) -> None:
        if step == "seal_published" and not see:
            see.append(_names_not_seen(monkeypatch, branch.path.parent / "sealed.json"))

    monkeypatch.setattr(revision_store, "_reached", hide)
    sealed = await branch.seal(revision_id)
    assert (sealed.already_sealed, sealed.revision.id) == (False, revision_id)
    with pytest.raises(LocalRevisionRetryError, match="call again"):
        await branch.seal(branch.parent_id)
    see[0]()
    assert (await branch.seal(branch.parent_id)).revision == sealed.revision


@_async_test
async def test_a_disk_that_does_not_confirm_the_seal_can_be_asked_again(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    branch, revision_id = await _stored(store, folder)
    fsync, failing = os.fsync, []

    def sync(descriptor: int) -> None:
        if failing:
            raise OSError(errno.EIO, "I/O error")
        fsync(descriptor)

    monkeypatch.setattr(os, "fsync", sync)
    monkeypatch.setattr(
        revision_store,
        "_reached",
        lambda step: failing.append(step) if step == "seal_published" else None,
    )
    with pytest.raises(OSError, match="I/O error") as caught:
        await branch.seal(revision_id)
    assert any("The branch is sealed" in note for note in caught.value.__notes__)
    failing.clear()
    assert (await branch.seal(revision_id, check=_refuse)).already_sealed


def test_seal_example_runs(tmp_path: Path) -> None:
    example = Path(__file__).parents[2] / "examples" / "local_branch_seals.py"
    result = subprocess.run(
        [sys.executable, str(example)],
        env={
            "PATH": os.defpath,
            "PYTHONPATH": os.pathsep.join(sys.path),
            "TMPDIR": str(tmp_path),
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout == "refused: tools/run.sh is outside prompts/\nBe kind.\n"

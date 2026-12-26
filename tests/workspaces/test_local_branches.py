"""Branches of LocalRevisionStore: killed processes, races, changes and refusals."""

from __future__ import annotations

import errno
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from tests.workspaces.test_revision_store import (
    _async_test,
    _kill_at,
    _put,
    _run_together,
    _staging,
    folder,  # noqa: F401
    store,  # noqa: F401
)

from cayu.workspaces import (
    LocalBranch,
    LocalBranchExistsError,
    LocalRevisionDamagedError,
    LocalRevisionNotFoundError,
    LocalRevisionRetryError,
    LocalRevisionStore,
    LocalRevisionStoreError,
    local_branches,
    revision_store,
)

# ruff: noqa: F811
pytestmark = pytest.mark.skipif(os.name == "nt", reason="The store needs POSIX files.")
_AS_ROOT = hasattr(os, "geteuid") and os.geteuid() == 0


async def _made(store: LocalRevisionStore, folder: Path) -> LocalBranch:
    return await store.create_branch("b", parent=(await store.add_revision(folder)).id)


async def _changed(branch: LocalBranch, **options) -> list[tuple[str, str]]:
    return [(c.operation, c.path) for c in await branch.changes(**options)]


@_async_test
async def test_a_branch_is_a_writable_copy_that_is_found_again(
    store: LocalRevisionStore, folder: Path
) -> None:
    parent = await store.add_revision(folder)
    branch = await store.create_branch("candidate 7", parent=parent.id)
    assert (branch.id, branch.parent_id) == ("candidate 7", parent.id)
    assert await _changed(branch) == []
    for path in (branch.path, *branch.path.rglob("*")):
        executable = path.is_dir() or path.name == "run.sh"
        assert path.stat().st_mode & 0o777 == (0o755 if executable else 0o644)
    (branch.path / "prompts" / "system.md").write_text("Be kind.\n")
    (branch.path / "new").write_text("new")

    again = LocalRevisionStore(store.root)
    assert await again.open_branch("candidate 7") == branch
    # Creating it again opens it: the work stays and prepare doesn't run.
    ran: list[Path] = []
    assert await again.create_branch("candidate 7", parent=parent.id, prepare=ran.append) == branch
    assert ran == []
    assert await _changed(branch) == [("created", "new"), ("modified", "prompts/system.md")]
    await parent.verify()
    assert (await store.list_branches()).branch_ids == ("candidate 7",)
    assert _staging(store) == os.listdir(store.root / "locks") == []

    other = await store.add_revision(branch.path)
    with pytest.raises(LocalBranchExistsError, match=parent.id):
        await store.create_branch("candidate 7", parent=other.id)
    assert await store.delete_branch("candidate 7")
    assert not await store.delete_branch("candidate 7")
    with pytest.raises(LocalRevisionNotFoundError, match="candidate 7"):
        await store.open_branch("candidate 7")
    # The old handle doesn't answer for a new branch with the same id.
    await store.create_branch("candidate 7", parent=other.id)
    with pytest.raises(LocalRevisionNotFoundError):
        await branch.changes()


@_async_test
async def test_nothing_is_written_without_a_parent(store: LocalRevisionStore, folder: Path) -> None:
    missing = "sha256:" + "0" * 64
    for _ in range(2):
        with pytest.raises(LocalRevisionNotFoundError, match=missing):
            await store.create_branch("b", parent=missing)
        with pytest.raises(LocalRevisionNotFoundError, match="'b'"):
            await store.open_branch("b")
        assert (await store.list_branches()).branch_ids == ()
        assert not await store.delete_branch("b")
        assert not (store.root / "branches").exists()
        await store.add_revision(folder)
    for wrong in ("", ".", "..", "a/b", "/a", "a\0b", os.fsdecode(b"\xff"), None, b"b"):
        with pytest.raises(ValueError, match="branch id"):
            await store.create_branch(wrong, parent=missing)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="branch id"):
            await store.delete_branch(wrong)  # type: ignore[arg-type]
    with pytest.raises(OSError) as long:
        await store.create_branch("b" * 5000, parent=(await store.add_revision(folder)).id)
    assert long.value.errno == errno.ENAMETOOLONG


@_async_test
async def test_a_branch_outlives_its_parent(store: LocalRevisionStore, folder: Path) -> None:
    branch = await _made(store, folder)
    await store.delete_revision(branch.parent_id)
    (branch.path / "run.sh").unlink()
    assert await _changed(await store.open_branch("b")) == [("deleted", "run.sh")]
    assert await store.create_branch("b", parent=branch.parent_id) == branch
    with pytest.raises(LocalRevisionNotFoundError):
        await store.create_branch("c", parent=branch.parent_id)
    assert _staging(store) == []


@_async_test
async def test_a_parent_deleted_or_replaced_during_the_copy(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = await store.add_revision(folder)
    name = parent.id.removeprefix("sha256:")
    others = LocalRevisionStore(store.root)
    add_again = False
    seen = []

    def delete(step: str) -> None:
        if step == "file_copied" and not seen:
            seen.append(step)
            others._delete(name)
            if add_again:
                others._add(folder, str(folder), None)

    monkeypatch.setattr(revision_store, "_reached", delete)
    with pytest.raises(LocalRevisionNotFoundError, match=parent.id):
        await store.create_branch("b", parent=parent.id)
    assert (await store.list_branches()).branch_ids == ()
    await store.add_revision(folder)
    seen.clear()
    add_again = True
    assert await _changed(await store.create_branch("b", parent=parent.id)) == []
    assert _staging(store) == []


@_async_test
async def test_a_damaged_parent_makes_no_branch(store: LocalRevisionStore, folder: Path) -> None:
    kept = await _made(store, folder)
    parent = await store.open_revision(kept.parent_id)
    _put("bytes")(parent.path / "run.sh")
    with pytest.raises(LocalRevisionDamagedError, match=parent.id):
        await store.create_branch("c", parent=parent.id)
    assert (await store.list_branches()).branch_ids == ("b",)
    assert _staging(store) == []
    assert await _changed(kept) == []


# prepare


@_async_test
async def test_prepare_runs_before_the_branch_is_visible(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = await store.add_revision(folder)
    synced: set[int] = set()
    sync = os.fsync

    def record(descriptor: int) -> None:
        synced.add(os.fstat(descriptor).st_ino)
        sync(descriptor)

    def prepare(path: Path) -> None:
        assert (path / "run.sh").read_text() == "#!/bin/sh\n"
        assert not (store.root / "branches" / "b").exists()
        (path / "git" / "objects").mkdir(parents=True)
        (path / "git" / "objects" / "one").write_text("one")
        (path / "link").symlink_to("/absent")
        os.mkfifo(path / "pipe")

    monkeypatch.setattr(os, "fsync", record)
    branch = await store.create_branch("b", parent=parent.id, prepare=prepare)
    made = [branch.path / "git", branch.path / "git" / "objects" / "one", branch.path]
    assert {path.stat().st_ino for path in made} <= synced
    extra = shutil.ignore_patterns("link", "pipe")
    assert await _changed(branch, ignore=extra) == [("created", "git/objects/one")]
    with pytest.raises(LocalRevisionStoreError, match="'link' is a symbolic link"):
        await branch.changes()


@_async_test
async def test_a_prepare_that_fails_leaves_no_branch(
    store: LocalRevisionStore, folder: Path
) -> None:
    parent = await store.add_revision(folder)

    async def later(path: Path) -> None:
        raise AssertionError("never runs")

    def link(path: Path) -> None:
        shutil.rmtree(path)
        path.symlink_to(folder)

    own = FileNotFoundError(errno.ENOENT, "mine")

    def fail(path: Path) -> None:
        (path / "half").write_text("half")
        raise own

    with pytest.raises(FileNotFoundError) as raised:
        await store.create_branch("b", parent=parent.id, prepare=fail)
    assert raised.value is own
    with pytest.raises(TypeError, match="plain function"):
        await store.create_branch("b", parent=parent.id, prepare=later)
    with pytest.raises(TypeError, match="takes the folder"):
        await store.create_branch("b", parent=parent.id, prepare="git init")  # type: ignore[arg-type]
    for remove in (shutil.rmtree, link):
        with pytest.raises(LocalRevisionStoreError, match="left no folder"):
            await store.create_branch("b", parent=parent.id, prepare=remove)
    assert (folder / "run.sh").exists()
    assert (await store.list_branches()).branch_ids == ()
    assert _staging(store) == []


# Killed processes, races and lost locks


@_async_test
async def test_branch_steps_are_the_ones_the_code_lists(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = await store.add_revision(folder)
    reached: list[str] = []
    monkeypatch.setattr(revision_store, "_reached", reached.append)
    await store.create_branch("b", parent=parent.id)
    assert tuple(dict.fromkeys(reached)) == local_branches._CREATE_STEPS
    reached.clear()
    await store.delete_branch("b")
    assert tuple(reached) == revision_store._DELETE_STEPS


@pytest.mark.parametrize("step", local_branches._CREATE_STEPS)
@_async_test
async def test_create_killed_at_each_step_is_repeated(
    store: LocalRevisionStore, folder: Path, step: str
) -> None:
    parent = await store.add_revision(folder)
    _kill_at(step, store.root, "branch", id=parent.id)
    visible = step in {"branch_published", "branch_synced"}
    assert (await store.list_branches()).branch_ids == (("b",) if visible else ())
    if visible:
        assert await _changed(await store.open_branch("b")) == [("created", "prepared")]
        (await store.open_branch("b")).path.joinpath("work").write_text("kept")

    branch = await store.create_branch(
        "b", parent=parent.id, prepare=lambda path: (path / "prepared").touch()
    )
    assert (branch.path / "work").exists() == visible
    assert (branch.path / "prepared").exists()
    leftovers = await store.delete_leftovers()
    assert len(leftovers.deleted) == (not visible and step != "branches_ready")
    assert leftovers.in_use == leftovers.unrecognized == ()
    assert _staging(store) == []
    await parent.verify()


@pytest.mark.parametrize("step", revision_store._DELETE_STEPS)
@_async_test
async def test_delete_of_a_branch_killed_at_each_step_is_repeated(
    store: LocalRevisionStore, folder: Path, step: str
) -> None:
    branch = await _made(store, folder)
    (branch.path / "work").write_text("work")
    _kill_at(step, store.root, "delete-branch")
    assert not await store.delete_branch("b")
    # The id is free, and a new branch has nothing of the old one.
    assert await _changed(await store.create_branch("b", parent=branch.parent_id)) == []
    await store.delete_leftovers()
    assert _staging(store) == []
    assert (await store.list_branches()).branch_ids == ("b",)


@pytest.mark.parametrize("unlocked", [False, True])
@_async_test
async def test_processes_making_one_branch_get_the_same(
    store: LocalRevisionStore, folder: Path, unlocked: bool
) -> None:
    parent = await store.add_revision(folder)
    job = {"root": str(store.root), "id": parent.id, "unlocked": unlocked}
    outcomes = _run_together([job | {"actions": ["branch", "changes"]}] * 6)
    assert outcomes == [[["branch", "b"], ["changes", ["prepared"]]]] * 6
    assert _staging(store) == []


@pytest.mark.parametrize("unlocked", [False, True])
@_async_test
async def test_processes_making_reading_and_deleting_never_see_half_a_branch(
    store: LocalRevisionStore, folder: Path, unlocked: bool
) -> None:
    parent = await store.add_revision(folder)
    base = {"root": str(store.root), "id": parent.id, "times": 20, "unlocked": unlocked}
    maker, reader = base | {"actions": ["branch"]}, base | {"actions": ["changes"]}
    deleter = base | {"actions": ["delete-branch", "leftovers"]}
    outcomes = _run_together([maker, maker, reader, reader, deleter])
    results: dict[str, set[str]] = {}
    for action, result in (outcome for child in outcomes for outcome in child):
        results.setdefault(action, set()).add(json.dumps(result))
    retry, missing = '"LocalRevisionRetryError"', '"LocalRevisionNotFoundError"'
    assert results["changes"] <= {'["prepared"]', retry, missing}
    assert results["branch"] <= ({'"b"', retry} if unlocked else {'"b"'})
    assert results["delete-branch"] <= {"true", "false"}
    await store.delete_leftovers()
    assert _staging(store) == []


@_async_test
async def test_an_old_handle_never_reads_the_branch_that_took_its_id(
    store: LocalRevisionStore, folder: Path
) -> None:
    old = await _made(store, folder)
    await store.delete_branch("b")
    (folder / "more").write_text("more")
    other = await store.add_revision(folder)
    new = await store.create_branch("b", parent=other.id)
    (new.path / "link").symlink_to("more")
    asked = []

    with pytest.raises(LocalRevisionNotFoundError, match=old.parent_id):
        await old.changes(ignore=lambda path, names: asked.append(names) or ())
    assert asked == []


@_async_test
async def test_two_parents_for_one_new_id(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = await store.add_revision(folder)
    (folder / "more").write_text("more")
    second = await store.add_revision(folder)
    other = LocalRevisionStore(store.root)
    seen = []

    def overtake(step: str) -> None:
        if step == "branch_written" and not seen:
            seen.append(step)
            local_branches.create_branch(other, "b", second.id.removeprefix("sha256:"), None)

    monkeypatch.setattr(revision_store, "_reached", overtake)
    with pytest.raises(LocalBranchExistsError, match=second.id):
        await store.create_branch("b", parent=first.id)
    assert (await store.open_branch("b")).parent_id == second.id
    assert _staging(store) == []


@_async_test
async def test_a_copy_taken_from_its_maker_asks_for_another_call(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = await store.add_revision(folder)
    base = {"root": str(store.root), "actions": ["leftovers"], "unlocked": True}

    for when in ("staging_created", "file_copied", "parent_copied", "branch_written"):

        def take(step: str, when: str = when) -> None:
            if step == when and _staging(store):
                _run_together([base])

        # Losing the copy must not read as damage of the parent it is copied from.
        monkeypatch.setattr(revision_store, "_reached", take)
        with pytest.raises(LocalRevisionRetryError):
            await store.create_branch("b", parent=parent.id, prepare=lambda path: None)
        assert (await store.list_branches()).branch_ids == ()
        assert _staging(store) == []


@_async_test
async def test_a_store_replaced_meanwhile_asks_for_another_call(
    store: LocalRevisionStore, folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = await store.add_revision(folder)
    ran: list[Path] = []

    def move(step: str) -> None:
        if step == "parent_copied":
            store.root.rename(tmp_path / "moved")
            store.root.mkdir()

    monkeypatch.setattr(revision_store, "_reached", move)
    with pytest.raises(LocalRevisionRetryError):
        await store.create_branch("b", parent=parent.id, prepare=ran.append)
    assert ran == os.listdir(store.root) == []


# changes


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (lambda p: (p / "run.sh").chmod(0o644), [("modified", "run.sh")]),
        (lambda p: (p / "run.sh").chmod(0o700), []),
        (lambda p: os.utime(p / "run.sh", (0, 0)), []),
        (lambda p: (p / "empty" / "deep").mkdir(parents=True), []),
        (
            lambda p: (p / "run.sh").rename(p / "start.sh"),
            [("deleted", "run.sh"), ("created", "start.sh")],
        ),
        (
            lambda p: (p / "run.sh").rename(p / "RUN.sh"),
            [("created", "RUN.sh"), ("deleted", "run.sh")],
        ),
        (
            lambda p: (p / "prompts/deep/\u00e9.txt").rename(p / "prompts/deep/e\u0301.txt"),
            [("created", "prompts/deep/e\u0301.txt"), ("deleted", "prompts/deep/\u00e9.txt")],
        ),
        (
            lambda p: (
                (p / "run.sh").unlink(),
                (p / "run.sh").mkdir(),
                (p / "run.sh/in").touch(),
            ),
            [("deleted", "run.sh"), ("created", "run.sh/in")],
        ),
        (
            lambda p: (shutil.rmtree(p / "prompts/deep"), (p / "prompts/deep").touch()),
            [("created", "prompts/deep"), ("deleted", "prompts/deep/\u00e9.txt")],
        ),
        (
            lambda p: (shutil.rmtree(p / "prompts"), (p / "run.sh").unlink()),
            [
                ("deleted", "prompts/deep/\u00e9.txt"),
                ("deleted", "prompts/system.md"),
                ("deleted", "run.sh"),
            ],
        ),
    ],
    ids=[
        "executable",
        "other-mode",
        "time",
        "empty-folder",
        "rename",
        "case",
        "accent",
        "file-to-folder",
        "folder-to-file",
        "all",
    ],
)
@_async_test
async def test_changes(
    store: LocalRevisionStore,
    folder: Path,
    change: Callable[[Path], object],
    expected: list[tuple[str, str]],
) -> None:
    branch = await _made(store, folder)
    change(branch.path)
    assert await _changed(branch) == expected


@_async_test
async def test_a_change_has_both_sides(store: LocalRevisionStore, folder: Path) -> None:
    branch = await _made(store, folder)
    (branch.path / "run.sh").chmod(0o644)
    (mode,) = await branch.changes()
    assert mode.before is not None and mode.after is not None
    assert mode.before.sha256 == mode.after.sha256
    assert (mode.before.git_mode, mode.after.git_mode) == ("100755", "100644")
    (branch.path / "run.sh").unlink()
    (branch.path / "new").write_text("new")
    created, deleted = await branch.changes()
    assert created.before is None and created.after is not None and created.after.size_bytes == 3
    assert deleted.after is None and deleted.before == mode.before


@_async_test
async def test_ignore_in_changes(store: LocalRevisionStore, folder: Path) -> None:
    (folder / ".venv").mkdir()
    (folder / ".venv" / "lib").write_text("lib")
    ignore = shutil.ignore_patterns(".venv")
    parent = await store.add_revision(folder, ignore=ignore)
    branch = await store.create_branch("b", parent=parent.id)
    assert not (branch.path / ".venv").exists()
    shutil.copytree(folder / ".venv", branch.path / ".venv")
    assert await _changed(branch) == [("created", ".venv/lib")]
    asked: list[str] = []

    def rule(directory: str, names: list[str]):
        asked.append(directory)
        return ignore(directory, names)

    assert await _changed(branch, ignore=rule) == []
    assert asked == [str(branch.path / part) for part in ("", "prompts", "prompts/deep")]
    # Ignoring a file of the parent doesn't hide it.
    hidden = await _changed(branch, ignore=shutil.ignore_patterns(".venv", "run.sh"))
    assert hidden == [("deleted", "run.sh")]


@_async_test
async def test_names_that_are_one_on_some_disks_are_refused(
    store: LocalRevisionStore, folder: Path
) -> None:
    branch = await _made(store, folder)
    (branch.path / "RUN.sh").write_text("twin")
    if len(os.listdir(branch.path)) == 2:
        pytest.skip("This disk ignores case.")
    with pytest.raises(LocalRevisionStoreError, match="ignores case"):
        await branch.changes()


@pytest.mark.parametrize("how", ["append", "delete", "delete-branch"])
@_async_test
async def test_changes_while_someone_writes(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    branch = await _made(store, folder)
    read = revision_store._TreeReader._read_file

    def write_meanwhile(self, stream, target, name: str, path: str) -> None:
        if path == "prompts/system.md":
            if how == "append":
                with (branch.path / path).open("a") as file:
                    file.write("More.\n")
            elif how == "delete":
                (branch.path / "run.sh").unlink()
            else:
                local_branches.delete_branch(LocalRevisionStore(store.root), "b")
        read(self, stream, target, name, path)

    monkeypatch.setattr(revision_store._TreeReader, "_read_file", write_meanwhile)
    if how == "append":
        # Whatever was read is reported; nothing claims that it is the final state.
        assert await _changed(branch) == [("modified", "prompts/system.md")]
        return
    with pytest.raises((LocalRevisionRetryError, LocalRevisionNotFoundError)):
        await branch.changes()


# Damage, disk errors and files of others


@pytest.mark.parametrize(
    ("part", "kind"),
    [("", kind) for kind in ("link", "pipe", "file", "folder")]
    + [("tree", kind) for kind in ("link", "pipe", "file", "missing")]
    + [
        (part, kind)
        for part in ("branch.json", "parent.json")
        for kind in ("link", "pipe", "folder", "missing", "bytes")
    ],
)
@_async_test
async def test_a_damaged_branch_is_named_and_never_replaced(
    store: LocalRevisionStore, folder: Path, part: str, kind: str
) -> None:
    branch = await _made(store, folder)
    entry = branch.path.parent
    _put(kind)(entry / part)
    before = os.lstat(entry)
    calls = (
        lambda: store.open_branch("b"),
        lambda: store.create_branch("b", parent=branch.parent_id),
        branch.changes,
    )
    for call in calls:
        with pytest.raises(LocalRevisionDamagedError, match="branch 'b'"):
            await call()
    assert os.path.samestat(os.lstat(entry), before)
    assert _staging(store) == []
    listed = await store.list_branches()
    if part == "" and kind != "folder":
        assert (listed.branch_ids, listed.unrecognized) == ((), ("b",))
        with pytest.raises(LocalRevisionDamagedError, match="left alone"):
            await store.delete_branch("b")
        assert os.path.samestat(os.lstat(entry), before)
        return
    assert (listed.branch_ids, listed.unrecognized) == (("b",), ())
    assert await store.delete_branch("b")
    assert (folder / "run.sh").exists()
    assert await _changed(await store.create_branch("b", parent=branch.parent_id)) == []


@_async_test
async def test_a_branch_folder_renamed_by_hand_is_damaged(
    store: LocalRevisionStore, folder: Path
) -> None:
    branch = await _made(store, folder)
    branch.path.parent.rename(store.root / "branches" / "c")
    with pytest.raises(LocalRevisionDamagedError, match="its record is the one of 'b'"):
        await store.open_branch("c")
    assert await store.delete_branch("c")


@_async_test
async def test_ids_a_disk_cannot_tell_apart(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    branch = await _made(store, folder)

    def fold(function):
        # What a disk that ignores case does with the name "B".
        def folded(name, *args, **kwargs):
            return function("b" if name == "B" else name, *args, **kwargs)

        return folded

    for name in ("stat", "open", "rename"):
        monkeypatch.setattr(os, name, fold(getattr(os, name)))
    with pytest.raises(LocalBranchExistsError, match="can't tell 'B' from the stored branch 'b'"):
        await store.create_branch("B", parent=branch.parent_id)
    with pytest.raises(LocalRevisionNotFoundError):
        await store.open_branch("B")
    assert not await store.delete_branch("B")
    (branch.path.parent / "branch.json").unlink()
    with pytest.raises(LocalRevisionDamagedError):
        await store.delete_branch("B")
    assert (await store.list_branches()).branch_ids == ("b",)
    assert await store.delete_branch("b")


@pytest.mark.skipif(_AS_ROOT, reason="Root may delete everything.")
@_async_test
async def test_files_that_cannot_be_deleted_free_the_id_and_stay_as_leftovers(
    store: LocalRevisionStore, folder: Path
) -> None:
    branch = await _made(store, folder)
    # As folders of another user: they can't be opened, so they can't be emptied.
    for name in ("build/a", "build/m", "theirs"):
        (branch.path / name).mkdir(parents=True)
        (branch.path / name / "file").write_text("theirs")
        (branch.path / name).chmod(0)
    for name in ("build/0", "build/b", "build/z", "zz"):
        (branch.path / name).mkdir()
        (branch.path / name / "file").write_text("ours")
    assert await store.delete_branch("b")
    assert (await store.list_branches()).branch_ids == ()
    assert await _changed(await store.create_branch("b", parent=branch.parent_id)) == []

    (stuck,) = _staging(store)
    # Nothing beside them stays, wherever the disk lists it.
    left = store.root / "staging" / stuck
    assert sorted(path.relative_to(left).as_posix() for path in left.rglob("*")) == [
        "tree",
        "tree/build",
        "tree/build/a",
        "tree/build/m",
        "tree/theirs",
    ]
    for name in ("0" * 32, "f" * 32):
        (store.root / "staging" / f"delete-{name}").mkdir()
    with pytest.raises(PermissionError) as raised:
        await store.delete_leftovers()
    notes = "\n".join(raised.value.__notes__)
    # The first error is the one raised, so the disk's order decides about notes further down.
    assert "1 more in 'tree'" in notes and stuck in notes
    # The others are gone, before and after it in the list.
    assert _staging(store) == [stuck]
    for name in ("build/a", "build/m", "theirs"):
        (left / "tree" / name).chmod(0o700)
    assert (await store.delete_leftovers()).deleted == (stuck,)


@pytest.mark.skipif(_AS_ROOT, reason="Root may delete everything.")
@_async_test
async def test_a_half_made_copy_that_cannot_be_cleared_is_not_built_on(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = await store.add_revision(folder)
    others = LocalRevisionStore(store.root)
    seen = []

    def replace_parent(step: str) -> None:
        if step == "file_copied" and not seen:
            seen.append(step)
            (staged,) = _staging(store)
            stuck = store.root / "staging" / staged / "tree" / "stuck"
            stuck.mkdir()
            (stuck / "file").touch()
            stuck.chmod(0)
            others._delete(parent.id.removeprefix("sha256:"))
            others._add(folder, str(folder), None)

    monkeypatch.setattr(revision_store, "_reached", replace_parent)
    with pytest.raises(PermissionError):
        await store.create_branch("b", parent=parent.id)
    assert (await store.list_branches()).branch_ids == ()
    (left,) = _staging(store)
    (store.root / "staging" / left / "tree" / "stuck").chmod(0o700)
    assert (await store.delete_leftovers()).deleted == (left,)
    assert await _changed(await store.create_branch("b", parent=parent.id)) == []


@pytest.mark.skipif(_AS_ROOT, reason="Root may read everything.")
@_async_test
async def test_a_refused_permission_is_not_called_damage(
    store: LocalRevisionStore, folder: Path
) -> None:
    branch = await _made(store, folder)
    for part in ("branch.json", "tree/run.sh"):
        path = branch.path.parent / part
        mode = path.stat().st_mode
        path.chmod(0)
        with pytest.raises(PermissionError):
            await branch.changes()
        path.chmod(mode)
    (branch.path.parent / "branch.json").chmod(0)
    with pytest.raises(PermissionError):
        await store.create_branch("b", parent=branch.parent_id)
    assert await store.delete_branch("b")


@_async_test
async def test_a_failed_disk_is_named_and_calling_again_is_safe(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    parent = await store.add_revision(folder)
    failing = False
    sync, make = os.fsync, os.mkdir

    def fail(descriptor: int) -> None:
        if failing:
            raise OSError(errno.EIO, "synthetic disk error")
        sync(descriptor)

    def fail_at(step: str) -> None:
        nonlocal failing
        failing = step in {"branch_published", "entry_moved"}

    monkeypatch.setattr(os, "fsync", fail)
    monkeypatch.setattr(revision_store, "_reached", fail_at)
    with pytest.raises(OSError, match="synthetic") as created:
        await store.create_branch("b", parent=parent.id)
    assert "branch is stored" in created.value.__notes__[0]
    failing = False
    await store.create_branch("b", parent=parent.id)
    with pytest.raises(OSError, match="synthetic") as deleted:
        await store.delete_branch("b")
    assert "branch 'b' is deleted" in deleted.value.__notes__[0]
    failing = False
    assert not await store.delete_branch("b")

    def full(path, *args, **kwargs) -> None:
        if str(path) == "prompts":
            raise OSError(errno.ENOSPC, "synthetic full disk")
        make(path, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", full)
    with pytest.raises(OSError, match="full disk"):
        await store.create_branch("b", parent=parent.id)
    assert (await store.list_branches()).branch_ids == ()


@_async_test
async def test_unknown_entries_beside_branches_stay(
    store: LocalRevisionStore, folder: Path
) -> None:
    await _made(store, folder)
    branches = store.root / "branches"
    (branches / "note").write_text("note")
    os.mkdir(os.fsencode(branches) + b"/\xff")
    listed = await store.list_branches()
    assert listed.branch_ids == ("b",)
    assert listed.unrecognized == ("note", os.fsdecode(b"\xff"))

    shutil.rmtree(branches)
    branches.symlink_to(folder)
    for call in (store.list_branches(), store.open_branch("b"), store.delete_branch("b")):
        with pytest.raises(LocalRevisionStoreError, match="branches is not a folder"):
            await call
    # Revisions don't depend on it.
    assert len((await store.list_revisions()).revision_ids) == 1


def test_branches_example_runs(tmp_path: Path) -> None:
    example = Path(__file__).parents[2] / "examples" / "local_branches.py"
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
    assert result.stdout == "modified prompts/system.md\ncreated prompts/tools.md\n"

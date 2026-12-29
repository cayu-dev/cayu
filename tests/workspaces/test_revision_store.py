"""LocalRevisionStore: content-named copies, killed processes, races and refusals."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import functools
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

import pytest

from cayu.workspaces import (
    LocalRevisionDamagedError,
    LocalRevisionNotFoundError,
    LocalRevisionRetryError,
    LocalRevisionStore,
    LocalRevisionStoreError,
    LocalWorkspace,
    WorkspaceRevisionObservationLimits,
    revision_store,
)
from cayu.workspaces.revisions import observe_deterministic_workspace

pytestmark = pytest.mark.skipif(os.name == "nt", reason="The store needs POSIX files.")


def _async_test(test: Callable[..., Coroutine[Any, Any, None]]) -> Callable[..., None]:
    @functools.wraps(test)
    def run(*args: Any, **kwargs: Any) -> None:
        asyncio.run(test(*args, **kwargs))

    return run


# One process of a race or a kill: its arguments are a JSON object.
_CHILD = """
import asyncio, contextlib, json, os, signal, sys
from cayu.workspaces import revision_store as module

job = json.loads(sys.argv[1])
store = module.LocalRevisionStore(job["root"])
if job.get("kill"):
    def reached(step):
        if step == job["kill"]:
            os.kill(os.getpid(), signal.SIGKILL)
    module._reached = reached
if job.get("unlocked"):
    module.LocalRevisionStore._claim = lambda self, name: contextlib.nullcontext()

async def once(action):
    if action == "add":
        return (await store.add_revision(job["folder"])).id
    if action == "open":
        return (await store.open_revision(job["id"])).id
    if action == "delete":
        return await store.delete_revision(job["id"])
    if action == "branch":
        def prepare(path):
            (path / "prepared").write_text("yes")
        return (await store.create_branch("b", parent=job["id"], prepare=prepare)).id
    if action == "changes":
        branch = await store.open_branch("b")
        return [change.path for change in await branch.changes()]
    if action == "seal":
        def check(draft):
            if job.get("mark"):
                (store.root.parent / "checked").open("a").write("x")
        branch = await store.open_branch(job.get("branch", "b"))
        revision_id = job.get("revision")
        if revision_id is None:
            try:
                revision_id = (await store.add_revision(branch.path)).id
            except FileNotFoundError as error:
                # Only the branch's own folder may be gone: another process deleted it.
                if error.filename != str(branch.path):
                    raise
                raise module.LocalRevisionNotFoundError("The branch was deleted.") from None
        sealed = await branch.seal(revision_id, check=check)
        return [sealed.revision.id, sealed.already_sealed]
    if action == "delete-branch":
        return await store.delete_branch("b")
    return (await store.delete_leftovers()).deleted

async def main():
    print("ready", flush=True)
    sys.stdin.readline()
    outcomes = []
    for _ in range(job.get("times", 1)):
        for action in job["actions"]:
            try:
                outcomes.append([action, await once(action)])
            except module.LocalRevisionStoreError as error:
                outcomes.append([action, type(error).__name__])
    print(json.dumps(outcomes), flush=True)

asyncio.run(main())
"""


def _start(**job) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", _CHILD, json.dumps(job)],
        env={
            "PATH": os.defpath,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPATH": os.pathsep.join(sys.path),
        },
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _run_together(jobs: list[dict]) -> list[list]:
    children = [_start(**job) for job in jobs]
    try:
        for child in children:
            assert child.stdout is not None
            assert child.stdout.readline() == "ready\n"
        for child in children:
            assert child.stdin is not None
            child.stdin.write("\n")
            child.stdin.flush()
        results = [child.communicate(timeout=120) for child in children]
    finally:
        for child in children:
            if child.poll() is None:
                child.kill()
                child.wait()
    assert [child.returncode for child in children] == [0] * len(children), results
    return [json.loads(stdout) for stdout, _ in results]


def _kill_at(step: str, root: Path, action: str, **job) -> None:
    child = _start(root=str(root), kill=step, actions=[action], **job)
    _, stderr = child.communicate("\n", timeout=60)
    assert child.returncode == -signal.SIGKILL, (step, stderr)


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    folder = tmp_path / "agent"
    (folder / "prompts" / "deep").mkdir(parents=True)
    (folder / "prompts" / "system.md").write_text("Be brief.\n")
    (folder / "prompts" / "deep" / "é.txt").write_text("accent")
    (folder / "run.sh").write_text("#!/bin/sh\n")
    (folder / "run.sh").chmod(0o755)
    return folder


@pytest.fixture
def store(tmp_path: Path):
    root = tmp_path / "stores" / "revisions"
    yield LocalRevisionStore(root)
    # Stored folders are read-only, which would stop pytest from deleting them.
    for directory, _, _ in os.walk(tmp_path):
        os.chmod(directory, 0o700)


def _staging(store: LocalRevisionStore) -> list[str]:
    return sorted(os.listdir(store.root / "staging"))


@_async_test
async def test_equal_files_are_one_read_only_revision(
    store: LocalRevisionStore, folder: Path, tmp_path: Path
) -> None:
    first = await store.add_revision(folder)
    twin = tmp_path / "twin"
    shutil.copytree(folder, twin)
    (twin / "empty" / "nested").mkdir(parents=True)
    second = await store.add_revision(twin)

    assert first == second == await store.open_revision(first.id)
    assert (await store.list_revisions()).revision_ids == (first.id,)
    assert [(file.path, file.git_mode) for file in first.files] == [
        ("prompts/deep/é.txt", "100644"),
        ("prompts/system.md", "100644"),
        ("run.sh", "100755"),
    ]
    assert (first.path / "prompts" / "system.md").read_text() == "Be brief.\n"
    modes = {path.stat().st_mode & 0o222 for path in (first.path, *first.path.rglob("*"))}
    assert modes == {0}
    assert not (second.path / "empty").exists()
    assert _staging(store) == os.listdir(store.root / "locks") == []

    (folder / "prompts" / "system.md").write_text("Be long.\n")
    changed = await store.add_revision(folder)
    assert changed.id != first.id
    await first.verify()


@_async_test
async def test_id_is_the_deterministic_workspace_revision(
    store: LocalRevisionStore, folder: Path
) -> None:
    async def observed() -> str | None:
        observation = await observe_deterministic_workspace(
            LocalWorkspace(folder),
            observer="test",
            limits=WorkspaceRevisionObservationLimits(),
        )
        return observation.revision

    before = await store.add_revision(folder)
    assert before.id == await observed()
    (folder / "run.sh").chmod(0o644)
    after = await store.add_revision(folder)
    assert after.id == await observed() != before.id


@_async_test
async def test_nothing_is_created_by_reading(store: LocalRevisionStore, folder: Path) -> None:
    missing = "sha256:" + "0" * 64
    assert (await store.list_revisions()).revision_ids == ()
    assert not await store.delete_revision(missing)
    assert (await store.delete_leftovers()).deleted == ()
    with pytest.raises(LocalRevisionNotFoundError):
        await store.open_revision(missing)
    assert not store.root.exists()
    for escape in ("0" * 64, "sha256:../../agent", "sha256:" + "A" * 64, None):
        with pytest.raises(ValueError, match="revision id"):
            await store.delete_revision(escape)  # type: ignore[arg-type]
    assert folder.is_dir()


@_async_test
async def test_steps_are_the_ones_the_code_lists(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    reached: list[str] = []
    monkeypatch.setattr(revision_store, "_reached", reached.append)
    revision = await store.add_revision(folder)
    assert tuple(dict.fromkeys(reached)) == revision_store._ADD_STEPS
    reached.clear()
    await store.delete_revision(revision.id)
    assert tuple(reached) == revision_store._DELETE_STEPS
    reached.clear()
    (store.root / "staging" / f"import-{'0' * 32}").mkdir()
    await store.delete_leftovers()
    assert tuple(reached) == revision_store._LEFTOVER_STEPS


@pytest.mark.parametrize("step", revision_store._ADD_STEPS)
@_async_test
async def test_add_killed_at_each_step_is_repeated(
    store: LocalRevisionStore, folder: Path, step: str
) -> None:
    _kill_at(step, store.root, "add", folder=str(folder))
    published = step in {"revision_published", "publication_synced"}
    listed = (await store.list_revisions()).revision_ids
    assert len(listed) == published
    for revision_id in listed:
        await store.open_revision(revision_id)

    revision = await store.add_revision(folder)
    assert (await store.list_revisions()).revision_ids == (revision.id,)
    leftovers = await store.delete_leftovers()
    assert len(leftovers.deleted) == (
        step not in {"folder_marked", "store_ready"} and not published
    )
    assert leftovers.in_use == leftovers.unrecognized == ()
    assert _staging(store) == []
    await revision.verify()


@pytest.mark.parametrize("step", revision_store._DELETE_STEPS)
@_async_test
async def test_delete_killed_at_each_step_is_repeated(
    store: LocalRevisionStore, folder: Path, step: str
) -> None:
    revision = await store.add_revision(folder)
    _kill_at(step, store.root, "delete", id=revision.id)
    with pytest.raises(LocalRevisionNotFoundError):
        await store.open_revision(revision.id)
    assert not await store.delete_revision(revision.id)
    await store.delete_leftovers()
    assert _staging(store) == []
    assert await store.add_revision(folder) == revision


@pytest.mark.parametrize("step", revision_store._LEFTOVER_STEPS)
@_async_test
async def test_deleting_leftovers_killed_at_each_step_is_repeated(
    store: LocalRevisionStore, folder: Path, step: str
) -> None:
    _kill_at("tree_copied", store.root, "add", folder=str(folder))
    _kill_at(step, store.root, "leftovers")
    await store.delete_leftovers()
    assert _staging(store) == []


@pytest.mark.parametrize("locked", [True, False])
@_async_test
async def test_leftovers_of_a_live_copy(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch, locked: bool
) -> None:
    results: list[list] = []

    def delete_meanwhile(step: str) -> None:
        if step == "tree_copied":
            job = {"root": str(store.root), "actions": ["leftovers"], "unlocked": not locked}
            results.extend(_run_together([job]))

    monkeypatch.setattr(revision_store, "_reached", delete_meanwhile)
    if locked:
        # A held lock keeps the copy, so the add is not disturbed.
        await (await store.add_revision(folder)).verify()
        assert results == [[["leftovers", []]]]
    else:
        # A lost lock costs the add, never a wrong revision.
        with pytest.raises(LocalRevisionRetryError):
            await store.add_revision(folder)
        assert len(results[0][0][1]) == 1
        assert (await store.list_revisions()).revision_ids == ()


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("refusal", ["sealed", "writable_again", "permanent"])
def test_cleanup_checks_the_parent_when_removal_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, directory: bool, refusal: str
) -> None:
    entry = tmp_path / "leftover"
    entry.mkdir()
    child = entry / "child"
    if directory:
        child.mkdir()
    else:
        child.write_text("data")

    operation = "rmdir" if directory else "unlink"
    remove = getattr(os, operation)
    attempts = 0

    def refuse(name: str, *, dir_fd: int) -> None:
        nonlocal attempts
        if name == child.name:
            attempts += 1
            if refusal == "permanent" or attempts == 1:
                if refusal != "permanent":
                    os.fchmod(dir_fd, 0o555)
                    if refusal == "writable_again":
                        # Another cleaner got here before the mode check.
                        os.fchmod(dir_fd, 0o700)
                raise PermissionError(errno.EACCES, "synthetic refusal", name)
        remove(name, dir_fd=dir_fd)

    descriptor = os.open(tmp_path, os.O_RDONLY)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(os, operation, refuse)
            if refusal == "permanent":
                with pytest.raises(PermissionError, match="synthetic refusal"):
                    revision_store._removed(descriptor, entry.name)
            else:
                assert revision_store._removed(descriptor, entry.name) == (
                    refusal == "writable_again"
                )
        assert attempts == (1 if refusal == "sealed" else 2)
        assert child.exists() == (refusal != "writable_again")
        assert revision_store._removed(descriptor, entry.name)
    finally:
        os.close(descriptor)


@_async_test
async def test_a_copy_in_use_is_named(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen = []
    other = LocalRevisionStore(store.root)

    def look(step: str) -> None:
        if step == "source_read_again":
            seen.append(other._delete_leftovers())

    monkeypatch.setattr(revision_store, "_reached", look)
    await store.add_revision(folder)
    assert seen[0].deleted == () and len(seen[0].in_use) == 1


@pytest.mark.parametrize("unlocked", [False, True])
@_async_test
async def test_processes_adding_equal_files_make_one_revision(
    store: LocalRevisionStore, folder: Path, unlocked: bool
) -> None:
    job = {
        "root": str(store.root),
        "folder": str(folder),
        "actions": ["add"],
        "times": 5,
        "unlocked": unlocked,
    }
    outcomes = [outcome for child in _run_together([job] * 6) for outcome in child]
    (revision_id,) = (await store.list_revisions()).revision_ids
    assert outcomes == [["add", revision_id]] * 30
    await store.open_revision(revision_id)
    assert _staging(store) == []


@pytest.mark.parametrize("unlocked", [False, True])
@_async_test
async def test_processes_adding_opening_and_deleting_never_see_damage(
    store: LocalRevisionStore, folder: Path, unlocked: bool
) -> None:
    revision = await store.add_revision(folder)
    base = {
        "root": str(store.root),
        "folder": str(folder),
        "id": revision.id,
        "times": 20,
        "unlocked": unlocked,
    }
    adder, opener = base | {"actions": ["add"]}, base | {"actions": ["open"]}
    deleter = base | {"actions": ["delete", "leftovers"]}
    outcomes = _run_together([adder, adder, opener, deleter, deleter])
    results = {(action, str(result)) for child in outcomes for action, result in child}
    allowed = {revision.id, "LocalRevisionNotFoundError"}
    assert {result for action, result in results if action == "open"} <= allowed
    # With working locks no copy is ever taken from its owner.
    allowed = {revision.id, "LocalRevisionRetryError"} if unlocked else {revision.id}
    assert {result for action, result in results if action == "add"} <= allowed
    assert {result for action, result in results if action == "delete"} <= {"True", "False"}

    assert await store.add_revision(folder) == revision
    await store.delete_leftovers()
    assert _staging(store) == []


@pytest.mark.parametrize(
    ("make", "reason"),
    [
        (lambda f: (f / "link").symlink_to("run.sh"), "'link' is a symbolic link"),
        (lambda f: (f / "prompts" / "up").symlink_to("/"), "'prompts/up' is a symbolic link"),
        (lambda f: os.mkfifo(f / "pipe"), "'pipe' is a special file"),
        (lambda f: os.link(f / "run.sh", f / "twin.sh"), "hard link"),
        (lambda f: (f / "RUN.sh").write_text(""), "ignores case"),
        (lambda f: (f / "prompts" / "deep" / "e\u0301.txt").write_text(""), "ignores case"),
        (lambda f: (f / os.fsdecode(b"\xff")).write_text(""), "not UTF-8"),
    ],
    ids=["link", "folder-link", "pipe", "hard-link", "case", "accent", "bytes"],
)
@_async_test
async def test_entries_a_revision_cannot_hold_are_refused_by_name(
    store: LocalRevisionStore, folder: Path, make, reason: str
) -> None:
    before = set(folder.rglob("*"))
    try:
        make(folder)
    except OSError:
        pytest.skip("This disk can't hold the entry.")
    made = [path.name for path in set(folder.rglob("*")) - before]
    if not made:
        pytest.skip("This disk ignores case.")
    with pytest.raises(LocalRevisionStoreError, match=reason) as refusal:
        await store.add_revision(folder)
    assert type(refusal.value) is LocalRevisionStoreError
    assert (await store.list_revisions()).revision_ids == ()
    assert _staging(store) == []

    names = [*made, "run.sh"] if "hard" in reason else made
    await store.add_revision(folder, ignore=lambda _, found: set(found) & set(names))


def _tree(root: Path) -> set[str]:
    return {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize(
    "spell",
    [
        lambda folder: folder,
        lambda folder: str(folder),
        lambda folder: folder.name,
        lambda folder: Path(folder.name),
        lambda folder: f"{folder.name}/",
        lambda folder: f"./{folder.name}//",
        lambda folder: f"../{folder.parent.name}/{folder.name}",
        lambda folder: ".",
    ],
    ids=["path", "text", "name", "name-path", "slash", "dot-slashes", "parent", "dot"],
)
@_async_test
async def test_ignore_is_asked_what_copytree_asks(
    store: LocalRevisionStore,
    folder: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spell: Callable[[Path], str | Path],
) -> None:
    (folder / "prompts" / "local.env").write_text("local")
    (folder / "empty").mkdir()
    given = spell(folder)
    monkeypatch.chdir(folder if given == "." else tmp_path)
    calls: list[tuple[Any, ...]] = []
    below = os.path.join(given, "prompts")

    def rule(directory: str, names: list[str]) -> list[str]:
        calls.append((type(directory), directory, type(names), sorted(names)))
        # A caller's list is its own: emptying it must not hide the files.
        names.clear()
        return ["local.env"] if directory == below else []

    shutil.copytree(given, tmp_path / "copy", ignore=rule)
    asked = sorted(calls, key=lambda call: call[1])
    calls.clear()
    revision = await store.add_revision(given, ignore=rule)

    assert len(asked) >= 3 and len(calls) == 2 * len(asked)
    for one_pass in (calls[: len(asked)], calls[len(asked) :]):
        assert sorted(one_pass, key=lambda call: call[1]) == asked
    assert _tree(revision.path) == _tree(tmp_path / "copy")
    assert "prompts/local.env" not in _tree(revision.path)


class _AnyCase(list):
    def __contains__(self, name: object) -> bool:
        return str(name).lower() in list(self)


@pytest.mark.parametrize(
    "answer",
    [
        lambda: {"run.sh"},
        lambda: ["run.sh", "run.sh", "absent"],
        lambda: ("run.sh",),
        lambda: {"run.sh": 1},
        lambda: [Path("run.sh"), ["run.sh"]],
        lambda: _AnyCase(["readme"]),
        lambda: [],
    ],
    ids=["set", "duplicate-and-absent", "tuple", "dict", "other-types", "own-contains", "none"],
)
@_async_test
async def test_an_answer_of_ignore_means_what_it_means_to_copytree(
    store: LocalRevisionStore, folder: Path, tmp_path: Path, answer: Callable[[], Any]
) -> None:
    (folder / "README").write_text("read me")

    def rule(directory: str, names: list[str]) -> Any:
        return answer()

    shutil.copytree(folder, tmp_path / "copy", ignore=rule)
    revision = await store.add_revision(folder, ignore=rule)
    assert _tree(revision.path) == _tree(tmp_path / "copy")


@_async_test
async def test_ignore_may_answer_with_a_generator_but_not_with_one_string(
    store: LocalRevisionStore, folder: Path
) -> None:
    (folder / "a.pyc").write_text("cache")
    (folder / "b.pyc").write_text("cache")

    def generated(directory: str, names: list[str]):
        # copytree reads it up to the first match only, so the order would matter there.
        return (name for name in reversed(names) if name.endswith(".pyc"))

    revision = await store.add_revision(folder, ignore=generated)
    assert not any(name.endswith(".pyc") for name in _tree(revision.path))
    for wrong in ("run.sh", None):
        with pytest.raises(TypeError):
            await store.add_revision(folder, ignore=lambda directory, names, w=wrong: w)
    assert _staging(store) == []


@pytest.mark.parametrize("error", [LookupError("mine"), FileNotFoundError(errno.ENOENT, "mine")])
@pytest.mark.parametrize("call", [1, 2, -1])
@_async_test
async def test_an_exception_from_ignore_reaches_the_caller(
    store: LocalRevisionStore, folder: Path, error: Exception, call: int
) -> None:
    calls: list[str] = []
    await store.add_revision(folder, ignore=lambda directory, _: calls.append(directory) or [])
    failing = call if call > 0 else len(calls)
    (folder / "new").write_text("new")
    before = await store.list_revisions()
    calls.clear()

    def rule(directory: str, names: list[str]) -> list[str]:
        calls.append(directory)
        if len(calls) == failing:
            raise error
        return []

    with pytest.raises(type(error)) as raised:
        await store.add_revision(folder, ignore=rule)
    assert raised.value is error
    assert await store.list_revisions() == before
    assert _staging(store) == []


@_async_test
async def test_a_linked_or_missing_folder_is_refused(
    store: LocalRevisionStore, folder: Path, tmp_path: Path
) -> None:
    (tmp_path / "alias").symlink_to(folder)
    with pytest.raises(LocalRevisionStoreError, match="symbolic link"):
        await store.add_revision(tmp_path / "alias")
    for missing in (tmp_path / "absent", ""):
        with pytest.raises(FileNotFoundError):
            await store.add_revision(missing)
    assert not store.root.exists()


@_async_test
async def test_the_store_does_not_copy_itself(folder: Path) -> None:
    inside = LocalRevisionStore(folder / "store")
    for source in (folder, folder / "store", folder / "store" / "staging"):
        with pytest.raises(LocalRevisionStoreError, match="store itself"):
            await inside.add_revision(source)
    revision = await inside.add_revision(folder, ignore=shutil.ignore_patterns("store"))
    # A stored revision is an ordinary folder to copy from.
    assert await inside.add_revision(revision.path) == revision
    await inside.delete_revision(revision.id)


@pytest.mark.parametrize("change", ["rewrite", "add", "delete", "mode", "swap"])
@_async_test
async def test_a_folder_that_changes_meanwhile_is_not_stored(
    store: LocalRevisionStore,
    folder: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    (tmp_path / "outside").mkdir()
    (tmp_path / "outside" / "secret").write_text("outside")

    def write(step: str) -> None:
        if step != "tree_copied":
            return
        if change == "rewrite":
            (folder / "prompts" / "system.md").write_text("Be loud.\n\n"[:10])
        elif change == "add":
            (folder / "new").write_text("new")
        elif change == "delete":
            (folder / "run.sh").unlink()
        elif change == "mode":
            (folder / "run.sh").chmod(0o644)
        else:
            shutil.rmtree(folder / "prompts")
            (folder / "prompts").symlink_to(tmp_path / "outside")

    monkeypatch.setattr(revision_store, "_reached", write)
    with pytest.raises(LocalRevisionStoreError):
        await store.add_revision(folder)
    assert (await store.list_revisions()).revision_ids == ()
    assert _staging(store) == []


@pytest.mark.parametrize("how", ["renamed", "gone", "parent-link"])
@_async_test
async def test_a_path_that_leads_to_another_folder_meanwhile_is_not_stored(
    store: LocalRevisionStore,
    folder: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    how: str,
) -> None:
    given = folder
    if how == "parent-link":
        other = tmp_path / "other"
        shutil.copytree(folder, other / folder.name)
        (tmp_path / "current").symlink_to(tmp_path)
        given = tmp_path / "current" / folder.name
        assert (await store.add_revision(given)).id

    def replace(step: str) -> None:
        if step != "tree_copied":
            return
        if how == "parent-link":
            (tmp_path / "current").unlink()
            (tmp_path / "current").symlink_to(other)
            return
        folder.rename(tmp_path / "agent.old")
        if how == "renamed":
            folder.mkdir()
            (folder / "new").write_text("new")

    before = await store.list_revisions()
    monkeypatch.setattr(revision_store, "_reached", replace)
    with pytest.raises(LocalRevisionRetryError, match="changed while"):
        await store.add_revision(given)
    assert await store.list_revisions() == before


@_async_test
async def test_a_relative_folder_is_the_one_named_at_the_call(
    store: LocalRevisionStore, folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    def move(step: str) -> None:
        if step == "tree_copied":
            os.chdir("/")

    monkeypatch.setattr(revision_store, "_reached", move)
    await (await store.add_revision(folder.name)).verify()


@pytest.mark.parametrize("action", ["add", "open", "list", "delete"])
@_async_test
async def test_a_store_replaced_meanwhile_asks_for_another_call(
    store: LocalRevisionStore,
    folder: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    action: str,
) -> None:
    revision = await store.add_revision(folder)
    look = revision_store._lstat
    moved = tmp_path / "moved"

    def move_store(parent: int, name: str):
        if name == revision.id.removeprefix("sha256:") and not moved.exists():
            store.root.rename(moved)
            store.root.mkdir()
        return look(parent, name)

    monkeypatch.setattr(revision_store, "_lstat", move_store)
    call = {
        "add": lambda: store.add_revision(folder),
        "open": lambda: store.open_revision(revision.id),
        "list": store.list_revisions,
        "delete": lambda: store.delete_revision(revision.id),
    }[action]
    with pytest.raises(LocalRevisionRetryError, match="replaced meanwhile"):
        await call()
    # Nothing was left in the new folder, so it can become a store.
    assert await store.add_revision(folder) == revision


@_async_test
async def test_a_revision_deleted_while_it_is_opened_is_not_found(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    revision = await store.add_revision(folder)
    read = revision_store._read_entry

    def read_then_delete(entry: int, name: str):
        files = read(entry, name)
        LocalRevisionStore(store.root)._delete(name)
        return files

    monkeypatch.setattr(revision_store, "_read_entry", read_then_delete)
    with pytest.raises(LocalRevisionNotFoundError):
        await store.open_revision(revision.id)


@pytest.mark.parametrize("damaged", [False, True])
@_async_test
async def test_a_revision_that_appears_after_the_look_is_checked(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch, damaged: bool
) -> None:
    revision = await store.add_revision(folder)
    if damaged:
        _put("bytes")(revision.path / "run.sh")
    look = revision_store._lstat
    looks = []

    def miss_the_first(parent: int, name: str):
        if name == revision.id.removeprefix("sha256:"):
            looks.append(name)
            if len(looks) == 1:
                return None
        return look(parent, name)

    monkeypatch.setattr(revision_store, "_lstat", miss_the_first)
    if damaged:
        with pytest.raises(LocalRevisionDamagedError):
            await store.add_revision(folder)
    else:
        assert await store.add_revision(folder) == revision
    assert len(looks) > 1


@_async_test
async def test_an_entry_replaced_between_check_and_open_is_not_followed(
    store: LocalRevisionStore, folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = tmp_path / "secret"
    secret.write_text("outside")
    checked = os.stat

    def replace_after_check(name, *args, **kwargs):
        info = checked(name, *args, **kwargs)
        if name == "run.sh" and not (folder / name).is_symlink():
            (folder / name).unlink()
            (folder / name).symlink_to(secret)
        return info

    monkeypatch.setattr(os, "stat", replace_after_check)
    with pytest.raises(LocalRevisionRetryError, match=r"run\.sh"):
        await store.add_revision(folder)


def _put(kind: str) -> Callable[[Path], None]:
    """Replace a path by another kind of entry, or change it."""

    def change(path: Path) -> None:
        if kind == "no-permission":
            path.chmod(0)
            return
        if kind == "bytes":
            path.chmod(0o600)
            path.write_text("changed")
            return
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
        if kind == "link":
            path.symlink_to("/")
        elif kind == "pipe":
            os.mkfifo(path)
        elif kind == "folder":
            path.mkdir()
        elif kind == "file":
            path.write_text("a file")

    return change


_DAMAGE: dict[str, tuple[str, Callable[[Path], None]]] = {
    f"{part or 'entry'}-{kind}": (part, _put(kind))
    for part, kinds in {
        "": ("link", "file", "pipe", "folder"),
        "manifest.json": ("link", "folder", "pipe", "missing", "bytes"),
        "tree": ("link", "file", "pipe", "folder", "missing"),
        "tree/run.sh": ("link", "folder", "pipe", "missing", "bytes"),
        "tree/prompts": ("link", "file", "folder", "missing"),
    }.items()
    for kind in kinds
} | {
    "mode": ("tree/run.sh", lambda path: path.chmod(0o444)),
    "extra-file": ("", lambda path: (path / "note").write_text("extra") and None),
    "extra-folder": ("tree", lambda path: (path / "extra").mkdir()),
}


@pytest.mark.parametrize("name", _DAMAGE)
@_async_test
async def test_a_damaged_revision_is_named_and_never_replaced(
    store: LocalRevisionStore, folder: Path, name: str
) -> None:
    revision = await store.add_revision(folder)
    entry = revision.path.parent
    for directory, _, _ in os.walk(entry):
        os.chmod(directory, 0o700)
    part, damage = _DAMAGE[name]
    damage(entry / part)
    before = os.lstat(entry)

    for call in (revision.verify(), store.open_revision(revision.id), store.add_revision(folder)):
        with pytest.raises(LocalRevisionDamagedError, match=revision.id):
            await call
    assert os.path.samestat(os.lstat(entry), before)
    assert _staging(store) == []
    listed = await store.list_revisions()
    if name in {"entry-link", "entry-file", "entry-pipe"}:
        # The store makes folders only, so this isn't its entry to delete.
        assert (listed.revision_ids, listed.unrecognized) == ((), (entry.name,))
        with pytest.raises(LocalRevisionDamagedError, match="left alone"):
            await store.delete_revision(revision.id)
        assert os.path.samestat(os.lstat(entry), before)
        return
    assert (listed.revision_ids, listed.unrecognized) == ((revision.id,), ())
    assert await store.delete_revision(revision.id)
    assert _staging(store) == []
    assert await store.add_revision(folder) == revision


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="Root may read everything."
)
@pytest.mark.parametrize("part", ["", "manifest.json", "tree", "tree/run.sh"])
@_async_test
async def test_a_refused_permission_is_not_called_damage(
    store: LocalRevisionStore, folder: Path, part: str
) -> None:
    revision = await store.add_revision(folder)
    path = revision.path.parent / part
    mode = path.stat().st_mode
    path.chmod(0)
    for call in (revision.verify(), store.open_revision(revision.id), store.add_revision(folder)):
        with pytest.raises(PermissionError):
            await call
    assert (await store.list_revisions()).revision_ids == (revision.id,)
    path.chmod(mode)
    await revision.verify()
    assert await store.delete_revision(revision.id)


@_async_test
async def test_a_disk_error_is_not_called_damage(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    revision = await store.add_revision(folder)
    read = revision_store._TreeReader._read_file

    def fail_in_the_store(self, *args) -> None:
        if self._folder is None:
            raise OSError(errno.EIO, "synthetic disk error")
        read(self, *args)

    monkeypatch.setattr(revision_store._TreeReader, "_read_file", fail_in_the_store)
    for call in (revision.verify(), store.open_revision(revision.id), store.add_revision(folder)):
        with pytest.raises(OSError, match="synthetic"):
            await call
    assert (await store.list_revisions()).revision_ids == (revision.id,)
    assert await store.delete_revision(revision.id)


@_async_test
async def test_a_failed_sync_says_that_the_rename_was_done(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failing = False
    sync = os.fsync

    def fail(descriptor: int) -> None:
        if failing:
            raise OSError(errno.EIO, "synthetic disk error")
        sync(descriptor)

    def fail_after_rename(step: str) -> None:
        nonlocal failing
        failing = step in {"revision_published", "entry_moved"}

    monkeypatch.setattr(os, "fsync", fail)
    monkeypatch.setattr(revision_store, "_reached", fail_after_rename)
    with pytest.raises(OSError, match="synthetic") as added:
        await store.add_revision(folder)
    assert "is stored" in added.value.__notes__[0]
    failing = False
    monkeypatch.setattr(revision_store, "_reached", lambda step: None)
    (revision_id,) = (await store.list_revisions()).revision_ids
    assert (await store.add_revision(folder)).id == revision_id

    monkeypatch.setattr(revision_store, "_reached", fail_after_rename)
    with pytest.raises(OSError, match="synthetic") as deleted:
        await store.delete_revision(revision_id)
    assert "is deleted" in deleted.value.__notes__[0]
    failing = False
    assert not await store.delete_revision(revision_id)
    assert len((await store.delete_leftovers()).deleted) == 1


@pytest.mark.parametrize("code", [errno.ENOSPC, errno.EIO, errno.EACCES])
@_async_test
async def test_an_error_of_the_disk_does_not_blame_another_process(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    await store.add_revision(folder)
    make = os.mkdir

    def refuse(path, *args, **kwargs) -> None:
        if str(path).startswith("import-"):
            raise OSError(code, "synthetic refusal")
        make(path, *args, **kwargs)

    monkeypatch.setattr(os, "mkdir", refuse)
    with pytest.raises(OSError, match="synthetic refusal"):
        await store.add_revision(folder)


@_async_test
async def test_deleting_does_not_follow_links(
    store: LocalRevisionStore, folder: Path, tmp_path: Path
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "keep").write_text("keep")
    revision = await store.add_revision(folder)
    revision.path.chmod(0o700)
    (revision.path / "link").symlink_to(outside)
    assert await store.delete_revision(revision.id)
    revision.path.parent.symlink_to(outside)
    with pytest.raises(LocalRevisionDamagedError, match="left alone"):
        await store.delete_revision(revision.id)
    assert (outside / "keep").read_text() == "keep"


@_async_test
async def test_unknown_entries_are_left_alone_and_named(
    store: LocalRevisionStore, folder: Path
) -> None:
    revision = await store.add_revision(folder)
    known = f"import-{'0' * 32}"
    for name in (f"future-{'0' * 32}", "import-1", f"{known}.bak", ".hidden"):
        (store.root / "staging" / name).mkdir()
    (store.root / "staging" / known).write_text("a file, not a copy")
    (store.root / "revisions" / "future").mkdir()
    before = _staging(store)

    leftovers = await store.delete_leftovers()
    assert leftovers.deleted == leftovers.in_use == ()
    assert list(leftovers.unrecognized) == before == _staging(store)
    listed = await store.list_revisions()
    assert (listed.revision_ids, listed.unrecognized) == ((revision.id,), ("future",))


@_async_test
async def test_a_newer_format_and_a_foreign_folder_are_refused(
    store: LocalRevisionStore, folder: Path, tmp_path: Path
) -> None:
    revision = await store.add_revision(folder)
    (store.root / "format-2").mkdir()
    foreign = tmp_path / "foreign"
    (foreign / "staging" / f"import-{'0' * 32}").mkdir(parents=True)
    marked = tmp_path / "marked"
    marked.mkdir()
    (marked / "format-1").write_text("a file")
    for refused, reason in (
        (store, "format-2"),
        (LocalRevisionStore(foreign), "format-1"),
        (LocalRevisionStore(marked), "format-1 is not a folder"),
    ):
        for call in (
            refused.add_revision(folder),
            refused.open_revision(revision.id),
            refused.list_revisions(),
            refused.delete_revision(revision.id),
            refused.delete_leftovers(),
        ):
            with pytest.raises(LocalRevisionStoreError, match=reason):
                await call
    assert revision.path.is_dir()
    assert os.listdir(marked) == ["format-1"]
    assert os.listdir(foreign) == ["staging"] and len(os.listdir(foreign / "staging")) == 1


@_async_test
async def test_a_store_folder_that_is_a_link_is_refused(
    store: LocalRevisionStore, folder: Path, tmp_path: Path
) -> None:
    await store.add_revision(folder)
    (store.root / "staging").rmdir()
    (tmp_path / "elsewhere").mkdir()
    (store.root / "staging").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(LocalRevisionStoreError, match="not a folder"):
        await store.add_revision(folder)
    assert os.listdir(tmp_path / "elsewhere") == []


@_async_test
async def test_a_cancelled_add_finishes_before_it_returns(
    store: LocalRevisionStore, folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started, go_on = threading.Event(), threading.Event()

    def pause(step: str) -> None:
        if step == "tree_copied":
            started.set()
            go_on.wait(30)

    monkeypatch.setattr(revision_store, "_reached", pause)
    adding = asyncio.create_task(store.add_revision(folder))
    await asyncio.to_thread(started.wait, 30)
    adding.cancel()
    await asyncio.sleep(0)
    assert not adding.done()
    go_on.set()
    with pytest.raises(asyncio.CancelledError):
        await adding
    (revision_id,) = (await store.list_revisions()).revision_ids
    await store.open_revision(revision_id)
    assert _staging(store) == []


_WITHOUT_POSIX = """
import asyncio, os, subprocess, sys, tempfile
for name in ("O_NOFOLLOW", "O_DIRECTORY", "O_CLOEXEC", "O_NONBLOCK", "fchmod"):
    delattr(os, name)
os.supports_dir_fd = set()
os.supports_fd = set()
sys.modules["fcntl"] = None
import cayu
import cayu.workspaces
from cayu.workspaces import LocalRevisionStore
try:
    LocalRevisionStore(sys.argv[1])
except RuntimeError as error:
    print(error)
"""


def test_without_posix_files_only_the_constructor_fails(tmp_path: Path) -> None:
    # What Windows lacks, taken away before the package is imported.
    result = subprocess.run(
        [sys.executable, "-c", _WITHOUT_POSIX, str(tmp_path / "store")],
        env={"PATH": os.defpath, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
    assert "needs POSIX file operations" in result.stdout
    assert not (tmp_path / "store").exists()


def test_example_runs(tmp_path: Path) -> None:
    example = Path(__file__).parents[2] / "examples" / "local_revision_store.py"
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
    assert result.stdout == "Be brief.\n"
    with contextlib.suppress(FileNotFoundError):
        assert list(tmp_path.iterdir()) == []

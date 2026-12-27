"""Random sequences of what a run and other people do, against a model of copy-back.

The rules the model holds every pass to, whatever its policy, patterns and workspaces:

A. Nothing in the source changes before every obstacle that was already there is found.
B. A file is replaced or deleted only on evidence for that very path.
C. A pass that fails changes what the run owns only for paths it really published or deleted.
D. Limits, patterns and policy hold the same for a first pass, a retry and a recovery.
E. An error says what was already changed.

``CAYU_SYNC_SEQUENCES`` runs more of them than CI does; a failure names its seed.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import shutil
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from typing import Any

import pytest

from cayu.environments.bindings import SyncBinding, SyncBindingSourceConflictError
from cayu.runners import LocalRunner
from cayu.workspaces import LocalWorkspace, RunnerWorkspace
from cayu.workspaces.base import WorkspaceContentManifest, matches_list_pattern

SEQUENCES = int(os.environ.get("CAYU_SYNC_SEQUENCES", "60"))
FIRST = int(os.environ.get("CAYU_SYNC_FIRST_SEED", "0"))
MAX_FILE_BYTES = 200
# Few names, so that two people meet at one path, as a file for one and a folder for the other.
NAMES = ("a.txt", "b.txt", "d", "d/x.txt", "d/y.csv", "d/e/z.txt", "a.txt/in.csv", "out.csv")
PATTERNS = ((None, "**/*"), ("**/*", "**/*.csv"), ("**/*.txt", "**/*.csv"), ("**/*.txt", "**/*"))

# A path's file as ("file", content, executable), or a link as ("link", where to).
Entry = tuple[Any, ...]
Tree = dict[str, Entry]


class Injected(Exception):
    pass


def _tree(root: Path) -> Tree:
    found: Tree = {}
    for path in sorted(root.rglob("*")):
        name = path.relative_to(root).as_posix()
        if path.is_symlink():
            found[name] = ("link", os.readlink(path))
        elif path.is_file():
            found[name] = ("file", path.read_text(), bool(path.stat().st_mode & 0o100))
    return found


def _clear(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)


def _make_room(root: Path, name: str) -> Path:
    """Whatever stands at ``name`` or above it goes, as when someone swaps the two."""

    path = root / name
    for parent in reversed(path.relative_to(root).parents[:-1]):
        if (root / parent).is_symlink() or (root / parent).is_file():
            (root / parent).unlink()
    _clear(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


class _Faults:
    """At the call a sequence picked, raises before it or after it was done, or cancels the pass."""

    at: int | None = None
    kind = "before"
    fired = False
    calls = 0

    def arm(self, at: int | None, kind: str = "before") -> None:
        self.at, self.kind, self.fired, self.calls = at, kind, False, 0


_CALLS = (
    "read_bytes",
    "list",
    "require_absent",
    "require_only_files",
    "capture_content_manifest",
    "delete",
    "delete_if_revision",
    "delete_if_revision_with_git_mode",
    "write_bytes",
    "write_bytes_with_git_mode",
    "create_bytes",
    "create_bytes_with_git_mode",
    "replace_bytes",
    "replace_bytes_with_git_mode",
    "prune_empty_directories",
    "read_file_identities",
    "write_tar_bytes",
    "write_tar_stream",
)


def _faulty(workspace: Any, faults: _Faults, running: list[asyncio.Task[Any]]) -> Any:
    def wrap(call: Any) -> Any:
        async def faulty(*args: Any, **options: Any) -> Any:
            faults.calls += 1
            if faults.at != faults.calls:
                return await call(*args, **options)
            faults.fired = True
            if faults.kind == "cancel":
                # The call goes on, and the pass hears its answer before it stops.
                running[-1].cancel()
                return await call(*args, **options)
            if faults.kind == "after":
                await call(*args, **options)
            raise Injected(faults.kind)

        return faulty

    for name in _CALLS:
        if callable(getattr(workspace, name, None)):
            setattr(workspace, name, wrap(getattr(workspace, name)))
    return workspace


class _MeasuredWorkspace(LocalWorkspace):
    """A local directory that measures itself in this process, as a sandbox's does in it."""

    async def capture_content_manifest(
        self, *, max_paths: int, max_file_bytes: int, max_total_bytes: int
    ) -> WorkspaceContentManifest:
        entries = []
        for name, entry in _tree(self.root).items():
            if entry[0] == "file":
                content = entry[1].encode()
                mode = "100755" if entry[2] else "100644"
                entries.append((name, sha256(content).hexdigest(), len(content), mode))
        total = sum(entry[2] for entry in entries)
        if (
            len(entries) > max_paths
            or total > max_total_bytes
            or any(entry[2] > max_file_bytes for entry in entries)
        ):
            raise RuntimeError("Workspace manifest exceeds its limits.")
        return WorkspaceContentManifest(entries=tuple(entries), total_bytes=total)


@dataclass
class _World:
    root: Path
    policy: str
    pattern: str
    copy_back_pattern: str | None
    runner_source: bool
    runner_target: bool
    rng: random.Random
    source_faults: _Faults = field(default_factory=_Faults)
    target_faults: _Faults = field(default_factory=_Faults)
    running: list[asyncio.Task[Any]] = field(default_factory=list)
    written: int = 0
    log: list[str] = field(default_factory=list)

    @property
    def modes(self) -> bool:
        return not self.runner_source  # A runner's workspace can't delete by Git mode.

    @property
    def comes_back(self) -> str:
        return self.copy_back_pattern or self.pattern

    def workspace(self, side: str) -> Any:
        root = self.root / side
        faults = self.source_faults if side == "source" else self.target_faults
        if self.runner_source if side == "source" else self.runner_target:
            made: Any = RunnerWorkspace(LocalRunner(root), cwd=None, workspace_id=side)
        elif side == "source":
            made = LocalWorkspace(root, workspace_id=side)
        else:
            made = _MeasuredWorkspace(root, workspace_id=side)
        return _faulty(made, faults, self.running)

    def binding(self) -> SyncBinding:
        return SyncBinding(
            target_workspace=self.workspace("target"),
            pattern=self.pattern,
            copy_back_pattern=self.copy_back_pattern,
            max_file_bytes=MAX_FILE_BYTES,
            max_total_bytes=20 * MAX_FILE_BYTES,
            source_conflict_policy=self.policy,  # type: ignore[arg-type]
            preserve_git_modes=self.modes,
        )

    def change(self, side: str) -> None:
        """One thing the run (in the target) or someone else (in the source) does."""

        root, rng = self.root / side, self.rng
        name = rng.choice(NAMES)
        kind = rng.choices(
            ("write", "delete", "mode", "large", "link", "folder", "restore"),
            (6, 4, 1, 1 if side == "target" else 0, 2 if side == "source" else 0, 1, 1),
        )[0]
        self.log.append(f"{side}: {kind} {name}")
        path = root / name
        if kind in ("write", "large"):
            self.written += 1
            text = f"{side}-{self.written}"
            _make_room(root, name).write_text(
                text + "x" * (2 * MAX_FILE_BYTES if kind == "large" else 0)
            )
        elif kind == "delete":
            if path.parent.resolve() == path.parent.absolute():
                _clear(path)
        elif kind == "mode":
            if path.is_file() and not path.is_symlink():
                path.chmod(0o755 if not path.stat().st_mode & 0o100 else 0o644)
        elif kind == "link":
            _make_room(root, name).symlink_to(rng.choice(("b.txt", "nowhere", "d")))
        elif kind == "folder":
            _make_room(root, name).mkdir()
        else:
            _make_room(root, name).write_text(f"given {name}")


def _same(world: _World, left: Entry | None, right: Entry | None) -> bool:
    if left is None or right is None or left[0] != "file" or right[0] != "file":
        return left == right
    return left[1] == right[1] and (not world.modes or left[2] == right[2])


@dataclass
class _Model:
    """What the run owns in the source, as it was given or last published each file."""

    owned: Tree
    recovered: bool = False
    # A failed pass may have rewritten a file with the bytes it had, which the source
    # doesn't show: the run may delete such a file, and doesn't have to.
    rewritten: Tree = field(default_factory=dict)
    # What a failed pass sent without an answer: the file, or None for a deletion. A later
    # pass can tell the run's from someone else's only by what was sent.
    unknown: dict[str, Entry | None] = field(default_factory=dict)
    # What the source is known to have taken from a pass. ``overwrite`` compares such a file
    # with nothing, and sends it again.
    published: set[str] = field(default_factory=set)


def _check(
    world: _World,
    model: _Model,
    before: Tree,
    after: Tree,
    target: Tree,
    snapshot: Any,
    error: BaseException | None,
    injected: bool,
) -> list[str]:
    """The rules one pass broke, and what the run owns after it."""

    broken: list[str] = []
    owned = model.owned
    result = {
        name: entry
        for name, entry in target.items()
        if matches_list_pattern(name, world.comes_back)
    }
    changed = {name for name in before.keys() | after.keys() if before.get(name) != after.get(name)}
    run_wrote = {name for name in result if not _same(world, result[name], owned.get(name))}
    run_deleted = {
        name
        for name in owned
        if name not in target and matches_list_pattern(name, world.comes_back)
    }
    may_delete = run_deleted | {name for name in model.rewritten if name not in target}
    too_large = any(len(entry[1]) > MAX_FILE_BYTES for entry in target.values())

    # ``overwrite`` copies back everything when it can't compare the target.
    compared = snapshot is not None and snapshot.metadata["copy_back_scope"] == "changed"

    # A runner's workspace may lose the modes that the rest compares, but it measures them.
    left_alone = {
        name
        for name in result
        if compared and name not in model.published and result[name] == owned.get(name)
    }

    for name in sorted(changed):
        if name in after:
            if not _same(world, after[name], result.get(name)):
                broken.append(f"B: {name} became {after[name]}, not the run's")
            elif (
                (world.policy != "overwrite" or name in left_alone)
                and name not in run_wrote
                and not _same(world, result[name], model.unknown.get(name))
            ):
                broken.append(f"B: {name} was replaced though the run left it alone")
            elif (
                world.policy == "require_revision"
                and name in before
                and name not in owned
                and not _same(world, before[name], after[name])
            ):
                broken.append(f"B: {name} was replaced though it wasn't known to be the run's")
        elif name not in may_delete and not any(p.startswith(f"{name}/") for p in run_wrote):
            broken.append(f"B: {name} was deleted though it wasn't the run's")
        elif world.policy != "overwrite" and not any(
            _same(world, before[name], known.get(name))
            for known in (owned, model.rewritten, model.unknown)
        ):
            broken.append(f"B: {name} was deleted though someone had changed it")

    conflict = isinstance(error, SyncBindingSourceConflictError)
    if error is not None and not injected and changed:
        broken.append(f"A: {sorted(changed)} changed before {error!r}")
    if error is None:
        if injected:
            pass  # Whatever failed was only an optimization.
        if world.policy == "writes_win" and too_large:
            broken.append("D: a result over the limits was copied back")
        # What holds the run's bytes, but may be somebody else's.
        left = {
            name
            for name, entry in model.unknown.items()
            if name not in owned and name not in target and name not in model.rewritten
            if entry is not None and _same(world, before.get(name), entry)
        }
        if not left <= set(snapshot.metadata.get("kept_paths", ())):
            broken.append(f"E: left {sorted(left)} without a word")
        for name in sorted(run_wrote):
            if not _same(world, after.get(name), result[name]):
                broken.append(f"B: the run's {name} didn't come back")
        kept = {
            name
            for name in run_deleted
            if name in before and not _same(world, before[name], owned[name])
        }
        if world.policy == "writes_win":
            # A link above a file hides it: the file isn't there, and the link stays.
            linked = {
                name
                for name in run_deleted
                if any(before.get(p, ("",))[0] == "link" for p in _parents(name))
            }
            # Sent without an answer, so it may be the run's or somebody else's.
            maybe_ours = model.unknown.keys() - owned.keys() - target.keys()
            reported = set(snapshot.metadata["kept_paths"])
            if not kept <= reported <= kept | linked | maybe_ours:
                broken.append(f"E: kept {sorted(kept)} but reported {sorted(reported)}")
        for name in sorted(run_deleted - (kept if world.policy == "writes_win" else set())):
            theirs = name in model.unknown and not _same(
                world, before.get(name), model.unknown[name]
            )
            if after.get(name, ("",))[0] == "file" and name not in result and not theirs:
                broken.append(f"B: the run's deletion of {name} didn't come back")
        if world.policy == "require_revision":
            for name, entry in owned.items():
                now = before.get(name)
                replayed = model.recovered and (
                    _same(world, now, result.get(name)) or (now is None and name in run_deleted)
                )
                if not _same(world, now, entry) and not replayed and name not in model.unknown:
                    broken.append(f"D: someone's change to {name} went unnoticed")
    else:
        notes = " ".join(getattr(error, "__notes__", ()))
        sure, _, unsure = notes.partition("doesn't know whether")
        wrote, _, removed = sure.partition("had deleted")
        said, gone, maybe = (
            {name for name in NAMES if f"'{name}'" in part} for part in (wrote, removed, unsure)
        )
        # Written again with what was there already, which is still a write.
        again = {name for name in result if _same(world, after.get(name), result[name])}
        if conflict:
            applied = set(error.applied_paths)  # type: ignore[attr-defined]
            if any(name in after for name in applied - changed - again) or not (
                changed <= applied | maybe
            ):
                broken.append(f"E: said {sorted(applied)} changed, not {sorted(changed)}")
        else:
            if not said <= changed | again or gone & after.keys():
                broken.append(f"E: {notes!r}, but {sorted(changed)} changed")
            if not changed <= said | gone | maybe:
                broken.append(f"E: no note of {sorted(changed - said - gone - maybe)} on {error!r}")
        if maybe and isinstance(error, asyncio.CancelledError):
            broken.append(f"E: {notes!r}, but every answer came")

        model.published |= (
            said | gone | {n for n in maybe if _same(world, after.get(n), result.get(n))}
        )

    # Rule C, seen by the passes that follow: only what really changed hands did.
    if error is None:
        model.published |= (run_wrote if compared else result.keys()) | run_deleted
        model.rewritten = {}
        model.unknown = {}
        for name in run_deleted:
            owned.pop(name, None)
        # Where the policy doesn't measure, it copies back what the run left alone too.
        owned.update(
            (name, entry)
            for name, entry in result.items()
            if name in run_wrote or _same(world, after.get(name), entry)
        )
    else:
        model.rewritten = {
            name: entry
            for name, entry in (model.rewritten | result).items()
            if name not in changed and _same(world, after.get(name), entry)
            if name in owned or name not in maybe
        }
        for name in changed:
            if name in maybe and name not in owned:
                continue  # The source holds it, which doesn't say whose it is.
            if name in after:
                owned[name] = after[name]
            else:
                owned.pop(name, None)
        model.unknown |= {name: result.get(name) for name in maybe}
    return broken


def _parents(name: str) -> list[str]:
    parts = name.split("/")
    return ["/".join(parts[:end]) for end in range(1, len(parts))]


# Which broken rules, by how they are reported, a policy is known for.
_NOT_HELD = {
    "writes_win": (),
    "overwrite": (
        # It meets a link, a folder or a file in the way only when it writes or deletes that
        # path, after it changed others.
        "A:",
    ),
    "require_revision": (
        # It meets someone's new file in the way only when it writes that path, and a
        # recovered pass checks every file on its way, not before the first change.
        "A:",
    ),
}


async def _sequence(
    seed: int, root: Path, policy: str, *, runners: bool, not_held: tuple[str, ...] = ()
) -> list[str]:
    rng = random.Random(f"{policy}-{seed}")
    copy_back_pattern, pattern = rng.choice(PATTERNS)[::-1]
    if copy_back_pattern == "**/*" and rng.random() < 0.5:
        copy_back_pattern = None
    pattern = pattern or "**/*"
    world = _World(
        root=root,
        policy=policy,
        pattern=pattern,
        copy_back_pattern=copy_back_pattern,
        runner_source=runners and rng.random() < 0.5,
        runner_target=runners and rng.random() < 0.5,
        rng=rng,
    )
    source, target = root / "source", root / "target"
    source.mkdir(parents=True)
    target.mkdir()
    for name in rng.sample(NAMES, 5):
        _make_room(source, name).write_text(f"given {name}")
    binding = world.binding()
    bound = await binding.bind(world.workspace("source"), None, session_id="session")
    model = _Model(owned=_tree(target))
    broken: list[str] = []
    try:
        for _ in range(rng.randint(1, 4)):
            for _ in range(rng.randint(0, 4)):
                world.change(rng.choice(("source", "target", "target")))
            saved = json.loads(json.dumps(binding._completion_finalization_recovery_state(bound)))
            saved_model = _Model(
                dict(model.owned), rewritten=dict(model.rewritten), unknown=dict(model.unknown)
            )
            faults = rng.choice((world.source_faults, world.target_faults))
            if rng.random() < 0.4:
                faults.arm(rng.randint(1, 14), rng.choice(("before", "after", "cancel")))
            before, result = _tree(source), _tree(target)
            error: BaseException | None = None
            snapshot = None
            try:
                world.running.append(asyncio.create_task(binding._copy_back_while_bound(bound)))
                snapshot = await world.running[-1]
            except (Exception, asyncio.CancelledError, BaseExceptionGroup) as raised:
                error = raised
            injected = faults.fired
            faults.arm(None)
            world.log.append(f"pass: {error!r}" + (" injected" if injected else ""))
            broken += _check(world, model, before, _tree(source), result, snapshot, error, injected)
            broken = [rule for rule in broken if not rule.startswith(not_held)]
            if broken:
                break
            if rng.random() < 0.3:
                # Another process goes on, from what was saved before or after that pass.
                if rng.random() < 0.5:
                    saved = json.loads(
                        json.dumps(binding._completion_finalization_recovery_state(bound))
                    )
                else:
                    model = saved_model
                model.recovered = True
                binding.abandon(bound)
                if runners:
                    world.runner_target = not world.runner_target
                world.log.append("recovered")
                binding = world.binding()
                bound = await binding._recover_completion_finalization(
                    world.workspace("source"),
                    None,
                    session_id="session",
                    agent_name=None,
                    environment_name=None,
                    recovery_state=saved,
                )
    finally:
        binding.abandon(bound)
    return (
        [f"seed {seed} {policy} {pattern}->{copy_back_pattern}", *world.log, *broken]
        if (broken)
        else []
    )


@pytest.mark.parametrize("policy", ["writes_win", "require_revision", "overwrite"])
@pytest.mark.parametrize("runners", [False, True], ids=["in-process", "runners"])
def test_random_sequences_keep_the_rules(tmp_path: Path, policy: str, runners: bool) -> None:
    # A runner's workspace starts a process for every call.
    seeds = range(FIRST, FIRST + (max(1, SEQUENCES // 15) if runners else SEQUENCES))
    failures = []
    for seed in seeds:
        root = tmp_path / str(seed)
        failures += [
            asyncio.run(_sequence(seed, root, policy, runners=runners, not_held=_NOT_HELD[policy]))
        ]
        shutil.rmtree(root)
    failures = [failure for failure in failures if failure]
    assert not failures, f"{len(failures)} sequences:\n" + "\n\n".join(
        "\n  ".join(failure) for failure in failures[:8]
    )

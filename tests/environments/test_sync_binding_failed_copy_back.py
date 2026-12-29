"""Every point where a copy-back can stop: what its error says, and what the next one does.

A change to the source is not sent, in flight, or answered. A pass that stops while one is in
flight doesn't look whether it arrived; the pass after it does, before it changes anything."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

from cayu.environments import bindings
from cayu.environments._sync_publication import FileMatch, compare_files
from cayu.environments._sync_staging import SyncBindingStagingCapacity
from cayu.environments.bindings import SyncBinding, SyncBindingSourceConflictError
from cayu.runners import LocalRunner
from cayu.workspaces import LocalWorkspace, RunnerWorkspace
from cayu.workspaces.base import _SYNC_BIND_SEAL_FILENAME, WorkspacePathExcludedError

POLICIES = ("overwrite", "writes_win", "require_revision")
# Either policy sends "a.txt", which the run changed too, before any of these.
CHANGES = {"create": "new.txt", "replace": "m.txt", "delete": "z.txt"}


class _Source(LocalWorkspace):
    """Calls ``stop`` around the one change it was told to stop at."""

    stop: Callable[[Callable[[], Awaitable[Any]]], Awaitable[Any]] | None = None
    path = ""
    reads = 0


def _stopping(name: str) -> Any:
    change = getattr(LocalWorkspace, name)

    async def call(self: _Source, path: str, *args: Any, **options: Any) -> Any:
        stop = self.stop
        if stop is None or path != self.path:
            return await change(self, path, *args, **options)
        self.stop = None
        try:
            return await stop(lambda: change(self, path, *args, **options))
        finally:
            self.reads = 0

    return call


for _name in (
    "write_bytes_with_git_mode",
    "create_bytes_with_git_mode",
    "replace_bytes_with_git_mode",
    "delete",
    "delete_if_revision_with_git_mode",
):
    setattr(_Source, _name, _stopping(_name))


async def _read_bytes(self: _Source, path: str, **options: Any) -> Any:
    self.reads += 1
    return await LocalWorkspace.read_bytes(self, path, **options)


_Source.read_bytes = _read_bytes  # type: ignore[method-assign]


async def _before(change: Callable[[], Awaitable[Any]]) -> Any:
    raise OSError("lost before it arrived")


async def _after(change: Callable[[], Awaitable[Any]]) -> Any:
    await change()
    raise OSError("lost after it arrived")


class _Run:
    """One binding, its run in ``target`` and everybody else in ``source``."""

    def __init__(self, tmp_path: Path, policy: str, **options: Any) -> None:
        self.source_root, self.target_root = tmp_path / "source", tmp_path / "target"
        self.source_root.mkdir()
        self.target_root.mkdir()
        for name in ("a.txt", "m.txt", "z.txt"):
            (self.source_root / name).write_text("given\n")
        self.policy = policy
        self.options = {"max_file_bytes": 1000, "max_total_bytes": 10_000, **options}
        self.source: Any = _Source(self.source_root, workspace_id="source")

    def binding(self) -> SyncBinding:
        return SyncBinding(
            target_workspace=RunnerWorkspace(
                LocalRunner(self.target_root), cwd=None, workspace_id="target"
            ),
            source_conflict_policy=self.policy,  # type: ignore[arg-type]
            **{"preserve_git_modes": isinstance(self.source, LocalWorkspace), **self.options},
        )

    async def start(self) -> None:
        self.running = self.binding()
        self.bound = await self.running.bind(self.source, None, session_id="session")

    async def copy_back(self) -> BaseException | None:
        try:
            self.snapshot = await self.running._copy_back_while_bound(self.bound)
        except (Exception, asyncio.CancelledError) as error:
            return error
        return None

    async def go_on_elsewhere(self) -> None:
        """Another process goes on from the saved state."""

        saved = self.running._completion_finalization_recovery_state(self.bound)
        self.running.abandon(self.bound)
        self.running = self.binding()
        self.bound = await self.running._recover_completion_finalization(
            self.source,
            None,
            session_id="session",
            agent_name=None,
            environment_name=None,
            recovery_state=json.loads(json.dumps(saved)),
        )

    def kept(self) -> list[str]:
        return self.snapshot.metadata.get("kept_paths", [])

    def work(self) -> None:
        for name in ("a.txt", "m.txt", "new.txt"):
            (self.target_root / name).write_text("run\n")
        (self.target_root / "z.txt").unlink()

    @staticmethod
    def files(root: Path) -> dict[str, str]:
        return {
            path.name: path.read_text()
            for path in sorted(root.iterdir())
            if path.name != _SYNC_BIND_SEAL_FILENAME
        }

    def arrived(self) -> bool:
        return self.files(self.source_root) == self.files(self.target_root)


def _run(run: _Run, steps: Callable[[], Awaitable[None]]) -> None:
    async def all_of_it() -> None:
        await run.start()
        try:
            await steps()
        finally:
            run.running.abandon(run.bound)

    asyncio.run(all_of_it())


def _said(error: BaseException | None) -> str:
    return " ".join(getattr(error, "__notes__", ()))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("stop", [_before, _after], ids=["not-arrived", "arrived"])
@pytest.mark.parametrize("elsewhere", [False, True], ids=["same-process", "another-process"])
def test_a_change_without_an_answer(
    tmp_path: Path, policy: str, change: str, stop: Any, elsewhere: bool
) -> None:
    run = _Run(tmp_path, policy)
    path = CHANGES[change]

    async def steps() -> None:
        run.work()
        run.source.stop, run.source.path = stop, path
        error = await run.copy_back()
        # The error doesn't guess, and nothing was read to write it.
        assert f"doesn't know whether its change arrived for 1 source files: '{path}'." in _said(
            error
        )
        assert run.source.reads == 0
        if isinstance(error, SyncBindingSourceConflictError):
            assert "a.txt" in error.applied_paths and path not in error.applied_paths
        else:
            assert "had already written" in _said(error) and "'a.txt'" in _said(error)
        if elsewhere:
            await run.go_on_elsewhere()
        assert await run.copy_back() is None
        assert run.arrived()

    _run(run, steps)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("stop", [_before, _after], ids=["not-arrived", "arrived"])
@pytest.mark.parametrize("elsewhere", [False, True], ids=["same-process", "another-process"])
def test_the_run_goes_on_after_a_change_without_an_answer(
    tmp_path: Path, policy: str, stop: Any, elsewhere: bool
) -> None:
    """Its own write isn't somebody's change, also when it has something else there by now."""

    run = _Run(tmp_path, policy)

    async def steps() -> None:
        for path, then in (("new.txt", None), ("m.txt", "later\n"), ("m.txt", None)):
            (run.target_root / path).write_text(f"for {then}\n")
            run.source.stop, run.source.path = stop, path
            # A recovered binding looks right away when a conditional change fails.
            assert await run.copy_back() is not None or elsewhere
            if elsewhere:
                await run.go_on_elsewhere()
            if then is None:
                (run.target_root / path).unlink()
            else:
                (run.target_root / path).write_text(then)
            assert await run.copy_back() is None
            if path == "new.txt" and stop is _after:
                # It may as well be somebody else's, so it stays and is named.
                assert run.kept() == ["new.txt"]
                (run.source_root / path).unlink()
            else:
                assert run.kept() == []
            assert run.arrived()

    _run(run, steps)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("stop", [_before, _after], ids=["not-arrived", "arrived"])
def test_somebody_else_writes_where_a_change_had_no_answer(
    tmp_path: Path, policy: str, stop: Any
) -> None:
    run = _Run(tmp_path, policy)

    async def steps() -> None:
        # A new file the run has dropped since: theirs isn't the run's to delete.
        (run.target_root / "new.txt").write_text("run\n")
        run.source.stop, run.source.path = stop, "new.txt"
        assert await run.copy_back() is not None
        (run.target_root / "new.txt").unlink()
        (run.source_root / "new.txt").write_text("theirs\n")
        assert await run.copy_back() is None
        assert (run.source_root / "new.txt").read_text() == "theirs\n"

        (run.target_root / "m.txt").write_text("run\n")
        run.source.stop, run.source.path = stop, "m.txt"
        assert await run.copy_back() is not None
        (run.source_root / "m.txt").write_text("theirs\n")
        error = await run.copy_back()
        if policy != "require_revision":
            assert error is None and run.files(run.source_root)["m.txt"] == "run\n"
        else:
            assert isinstance(error, SyncBindingSourceConflictError)
            assert run.files(run.source_root)["m.txt"] == "theirs\n"

    _run(run, steps)


def test_a_link_where_a_deletion_had_no_answer_is_somebodys(tmp_path: Path) -> None:
    run = _Run(tmp_path, "require_revision")

    async def steps() -> None:
        (run.target_root / "z.txt").unlink()
        run.source.stop, run.source.path = _after, "z.txt"
        assert await run.copy_back() is not None
        (run.source_root / "z.txt").symlink_to("a.txt")
        assert isinstance(await run.copy_back(), SyncBindingSourceConflictError)
        assert (run.source_root / "z.txt").is_symlink()

    _run(run, steps)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("change", CHANGES)
@pytest.mark.parametrize("when", ["in-flight", "in-flight-twice", "timeout", "answered"])
def test_a_cancelled_pass_hears_the_answer_first(
    tmp_path: Path, policy: str, change: str, when: str
) -> None:
    run = _Run(tmp_path, policy)
    path = CHANGES[change]

    async def steps() -> None:
        run.work()
        passes: list[asyncio.Task[Any]] = []

        async def cancel(change: Callable[[], Awaitable[Any]]) -> Any:
            if when == "answered":
                result = await change()
                passes[0].cancel()
                return result
            if when == "timeout":
                await asyncio.sleep(0.5)
            else:
                passes[0].cancel()
                await asyncio.sleep(0)
            if when == "in-flight-twice":
                passes[0].cancel()
                await asyncio.sleep(0)
            return await change()

        run.source.stop, run.source.path = cancel, path
        limit = 0.4 if when == "timeout" else None

        async def one_pass() -> None:
            async with asyncio.timeout(None) as running_out:
                if limit is not None:
                    original = run.source.stop

                    async def late(change: Callable[[], Awaitable[Any]]) -> Any:
                        running_out.reschedule(asyncio.get_running_loop().time() + limit)
                        return await original(change)

                    run.source.stop = late
                await run.running._copy_back_while_bound(run.bound)

        passes.append(asyncio.create_task(one_pass()))
        with pytest.raises(TimeoutError if when == "timeout" else asyncio.CancelledError) as raised:
            await passes[0]
        error = raised.value.__cause__ if when == "timeout" else raised.value
        assert f"'{path}'" in _said(error) and "doesn't know" not in _said(error)
        assert run.source.reads == 0
        # The answer came, so a file someone else puts there now isn't the run's.
        if change == "delete":
            (run.source_root / path).write_text("theirs\n")
            assert await run.copy_back() is None
            assert (run.source_root / path).read_text() == "theirs\n"
        else:
            (run.target_root / path).unlink()
            assert await run.copy_back() is None
            assert run.arrived()

    _run(run, steps)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_pass_that_never_sent_anything_says_nothing(tmp_path: Path, policy: str) -> None:
    run = _Run(tmp_path, policy)

    async def steps() -> None:
        run.work()
        (run.target_root / "new.txt").write_text("x" * 2000)
        before = run.files(run.source_root)
        error = await run.copy_back()
        assert error is not None and "SyncBinding had" not in _said(error)
        assert "doesn't know" not in _said(error)
        assert run.files(run.source_root) == before
        # What it didn't send isn't the run's.
        (run.target_root / "new.txt").unlink()
        (run.source_root / "new.txt").write_text("theirs\n")
        assert await run.copy_back() is None
        assert (run.source_root / "new.txt").read_text() == "theirs\n"

    _run(run, steps)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_killed_pass_is_finished_from_the_state_before_it(tmp_path: Path, policy: str) -> None:
    run = _Run(tmp_path, policy)

    async def steps() -> None:
        run.work()
        saved = run.running._completion_finalization_recovery_state(run.bound)
        run.source.stop, run.source.path = _after, "m.txt"
        assert await run.copy_back() is not None
        run.running._completion_finalization_recovery_state = lambda bound: saved  # type: ignore
        await run.go_on_elsewhere()
        assert await run.copy_back() is None
        assert run.arrived()

    _run(run, steps)


@pytest.mark.parametrize("policy", POLICIES)
def test_the_error_waits_for_no_other_sessions_staging(tmp_path: Path, policy: str) -> None:
    capacity = SyncBindingStagingCapacity(max_staged_bytes=1024 * 1024)
    run = _Run(tmp_path, policy, staging_capacity=capacity)

    async def steps() -> None:
        run.work()

        async def everything_is_taken(change: Callable[[], Awaitable[Any]]) -> Any:
            free = capacity.max_staged_bytes - capacity.snapshot().staged_bytes
            taken.append(await capacity._reserve_bytes(free))
            raise OSError("lost before it arrived")

        taken: list[Any] = []
        run.source.stop, run.source.path = everything_is_taken, "m.txt"
        error = await asyncio.wait_for(run.copy_back(), 30)
        assert "doesn't know" in _said(error)
        taken[0].release()
        assert await run.copy_back() is None
        assert run.arrived()

    _run(run, steps)


@pytest.mark.parametrize("arrives", [False, True], ids=["not-arrived", "arrived"])
def test_a_bulk_write_without_an_answer(
    tmp_path: Path, arrives: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every file it carried is in flight at once."""

    run = _Run(tmp_path, "overwrite")
    run.source = RunnerWorkspace(LocalRunner(run.source_root), cwd=None, workspace_id="source")
    write = run.source.write_tar_stream

    async def lost(*args: Any, **options: Any) -> None:
        monkeypatch.undo()
        if arrives:
            await write(*args, **options)
        raise OSError("lost")

    async def steps() -> None:
        run.work()
        (run.target_root / "other.txt").write_text("run\n")
        monkeypatch.setattr(run.source, "write_tar_stream", lost)
        error = await run.copy_back()
        assert "doesn't know whether its change arrived for 4 source files" in _said(error)
        # The run drops both of its new files; somebody else took one of the names.
        (run.target_root / "new.txt").unlink()
        (run.target_root / "other.txt").unlink()
        (run.source_root / "other.txt").write_text("theirs\n")
        assert await run.copy_back() is None
        assert run.files(run.source_root) == {
            "a.txt": "run\n",
            "m.txt": "run\n",
            "other.txt": "theirs\n",
            **({"new.txt": "run\n"} if arrives else {}),
        }
        assert run.kept() == (["new.txt"] if arrives else [])

    _run(run, steps)


def _stop_the_first_change(source: Any, stop: Any) -> None:
    """Whichever way the binding sends it: alone, conditionally or in an archive."""

    stopped = False

    def once(change: Any) -> Any:
        async def call(*args: Any, **options: Any) -> Any:
            nonlocal stopped
            if stopped:
                return await change(*args, **options)
            stopped = True
            return await stop(lambda: change(*args, **options))

        return call

    for name in (
        "write_tar_stream",
        "create_bytes",
        "replace_bytes",
        "delete",
        "delete_if_revision",
        "write_bytes_with_git_mode",
        "create_bytes_with_git_mode",
        "replace_bytes_with_git_mode",
        "delete_if_revision_with_git_mode",
    ):
        if hasattr(source, name):
            setattr(source, name, once(getattr(source, name)))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("sandbox", [False, True], ids=["folder", "sandbox"])
@pytest.mark.parametrize("change", ["replace", "delete"])
@pytest.mark.parametrize("stop", [None, _before, _after], ids=["refused", "not-arrived", "arrived"])
@pytest.mark.parametrize("theirs", [False, True], ids=["alone", "somebody-else-too"])
def test_a_run_undoes_a_change_that_failed(
    tmp_path: Path, policy: str, sandbox: bool, change: str, stop: Any, theirs: bool
) -> None:
    """What the run was given stays known until the source is known to hold something of the
    run's. So a file it put back is still one it left alone, and an edit there stays."""

    run = _Run(tmp_path, policy)
    path = CHANGES[change]
    if sandbox:
        run.source = RunnerWorkspace(LocalRunner(run.source_root), cwd=None, workspace_id="source")

    async def steps() -> None:
        if change == "delete":
            (run.target_root / path).unlink()
        else:
            (run.target_root / path).write_text("run\n")
        if stop is None:
            # The source refuses this one, and a sandbox the whole archive, before any write.
            (run.source_root / "0").mkdir()
            (run.source_root / "0/theirs.txt").write_text("theirs\n")
            (run.target_root / "0").write_text("run\n")
        else:
            _stop_the_first_change(run.source, stop)
        assert await run.copy_back() is not None
        source = run.source_root / path
        if stop is not _after:
            assert source.read_text() == "given\n"
        elif change == "delete":
            assert not source.exists()
        else:
            assert source.read_text() == "run\n"

        (run.target_root / path).write_text("given\n")
        (run.target_root / "0").unlink(missing_ok=True)
        if theirs:
            source.write_text("theirs\n")
        error = await run.copy_back()
        conflict = theirs and policy == "require_revision"
        assert isinstance(error, SyncBindingSourceConflictError) if conflict else error is None
        assert source.read_text() == ("theirs\n" if theirs else "given\n")

    _run(run, steps)


@pytest.mark.parametrize("change", ["create", "replace"])
@pytest.mark.parametrize("stop", [_before, _after], ids=["not-arrived", "arrived"])
@pytest.mark.parametrize(
    "theirs", [None, "RUN" * 100, "theirs"], ids=["alone", "same-size", "other"]
)
def test_a_file_larger_than_one_read_of_the_source(
    tmp_path: Path, change: str, stop: Any, theirs: str | None
) -> None:
    """A read that was cut short isn't taken for a file that never arrived."""

    run = _Run(tmp_path, "overwrite")
    path = CHANGES[change]
    run.source = RunnerWorkspace(
        LocalRunner(run.source_root),
        cwd=None,
        workspace_id="source",
        default_read_limit_bytes=128,
    )

    async def steps() -> None:
        (run.target_root / path).write_text("run" * 100)
        _stop_the_first_change(run.source, stop)
        assert await run.copy_back() is not None
        source = run.source_root / path
        assert (source.exists() and source.stat().st_size == 300) == (stop is _after)

        # The run goes back to what it was given.
        if change == "create":
            (run.target_root / path).unlink()
        else:
            (run.target_root / path).write_text("given\n")
        if theirs is not None:
            source.write_text(theirs)
        assert await run.copy_back() is None
        if theirs is not None:
            assert source.read_text() == theirs
        elif change == "create":
            assert run.kept() == (["new.txt"] if source.exists() else [])
            assert source.exists() == (stop is _after)
        else:
            assert source.read_text() == "given\n"

    _run(run, steps)


@pytest.mark.parametrize(
    "theirs", [None, "GIVEN" * 60, "theirs"], ids=["alone", "same-size", "other"]
)
def test_writes_win_deletes_a_file_larger_than_one_read(tmp_path: Path, theirs: str | None) -> None:
    run = _Run(tmp_path, "writes_win")
    source = run.source_root / "z.txt"
    source.write_text("given" * 60)
    run.source = RunnerWorkspace(
        LocalRunner(run.source_root),
        cwd=None,
        workspace_id="source",
        default_read_limit_bytes=128,
    )

    async def steps() -> None:
        (run.target_root / "z.txt").unlink()
        if theirs is not None:
            source.write_text(theirs)
        assert await run.copy_back() is None
        assert source.exists() == (theirs is not None)
        if theirs is not None:
            assert source.read_text() == theirs

    _run(run, steps)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("elsewhere", [False, True], ids=["same-process", "another-process"])
@pytest.mark.parametrize("stops", [(_after, _before), (_before, _before)], ids=["first", "none"])
def test_two_versions_of_a_new_file_without_an_answer(
    tmp_path: Path, policy: str, elsewhere: bool, stops: tuple[Any, Any]
) -> None:
    """What the source holds may be the earlier version, so it is named and not called theirs."""

    run = _Run(tmp_path, policy)
    source = run.source_root / "new.txt"

    async def steps() -> None:
        for version, stop in zip(("first\n", "second\n"), stops, strict=True):
            (run.target_root / "new.txt").write_text(version)
            _stop_the_first_change(run.source, stop)
            assert await run.copy_back() is not None
        if elsewhere:
            await run.go_on_elsewhere()
        (run.target_root / "new.txt").unlink()
        assert await run.copy_back() is None
        assert source.exists() == (stops[0] is _after)
        assert run.kept() == (["new.txt"] if source.exists() else [])

    _run(run, steps)


@pytest.mark.parametrize("elsewhere", [False, True], ids=["same-process", "another-process"])
@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("first", ["first\n", None], ids=["write", "deletion"])
def test_a_file_put_back_after_two_changes_without_an_answer(
    tmp_path: Path, policy: str, first: str | None, elsewhere: bool
) -> None:
    """The first arrived and the second didn't, so the source still has to get the file back."""

    run = _Run(tmp_path, policy)
    ours, source = run.target_root / "m.txt", run.source_root / "m.txt"

    async def steps() -> None:
        ours.unlink() if first is None else ours.write_text(first)
        _stop_the_first_change(run.source, _after)
        assert await run.copy_back() is not None
        ours.write_text("second\n")
        _stop_the_first_change(run.source, _before)
        assert await run.copy_back() is not None
        if elsewhere:
            await run.go_on_elsewhere()
        ours.write_text("given\n")
        assert await run.copy_back() is None
        assert source.read_text() == "given\n"

    _run(run, steps)


@pytest.mark.parametrize("theirs", [True, False], ids=["theirs", "arrived"])
@pytest.mark.parametrize("elsewhere", [False, True], ids=["same-process", "another-process"])
@pytest.mark.parametrize("keep", ["source", "run"])
def test_a_new_file_changed_after_a_write_without_an_answer(
    tmp_path: Path, theirs: bool, elsewhere: bool, keep: str
) -> None:
    """The source's equal file may be somebody else's, so only the same bytes go there again."""

    run = _Run(tmp_path, "require_revision", pattern="**/*.txt", copy_back_pattern="**/*")
    ours, source = run.target_root / "report.log", run.source_root / "report.log"

    async def steps() -> None:
        async def somebody_makes_it(change: Callable[[], Awaitable[Any]]) -> Any:
            source.write_text("")
            raise OSError("lost before it arrived")

        ours.write_text("")
        _stop_the_first_change(run.source, somebody_makes_it if theirs else _after)
        assert "'report.log'" in _said(await run.copy_back())
        if elsewhere:
            await run.go_on_elsewhere()
        ours.write_text("filled in\n")
        (run.target_root / "a.txt").write_text("run\n")
        error = await run.copy_back()
        assert isinstance(error, SyncBindingSourceConflictError)
        assert error.path == "report.log" and error.applied_paths == ()
        assert source.read_text() == ""
        assert (run.source_root / "a.txt").read_text() == "given\n"
        assert "still in the target workspace 'target'" in str(error)
        assert ours.read_text() == "filled in\n"
        # What the error says to do: one of the two goes elsewhere.
        if keep == "source":
            ours.rename(ours.with_name("report-2.log"))
        else:
            source.rename(tmp_path / "moved.log")
        assert await run.copy_back() is None
        assert (run.source_root / "a.txt").read_text() == "run\n"
        if keep == "source":
            assert source.read_text() == ""
            assert (run.source_root / "report-2.log").read_text() == "filled in\n"
            return
        assert source.read_text() == "filled in\n"
        # The source has answered now, so the file is the run's.
        ours.write_text("more\n")
        assert await run.copy_back() is None
        assert source.read_text() == "more\n"

    _run(run, steps)


@pytest.mark.parametrize("name", [" report.log", "report.log "])
def test_a_file_name_with_a_space_at_its_end_is_a_conflict_like_any(
    tmp_path: Path, name: str
) -> None:
    run = _Run(tmp_path, "require_revision", pattern="**/*.txt", copy_back_pattern="**/*")
    ours, source = run.target_root / name, run.source_root / name

    async def steps() -> None:
        source.write_text("")
        ours.write_text("")
        for _ in range(2):
            error = await run.copy_back()
            assert isinstance(error, SyncBindingSourceConflictError) and error.path == name
        ours.write_text("filled in\n")
        assert isinstance(await run.copy_back(), SyncBindingSourceConflictError)
        assert source.read_text() == ""

    _run(run, steps)


@pytest.mark.parametrize("end", ["cancelled", "excluded"])
def test_a_refused_change_is_answered_however_the_pass_ends(tmp_path: Path, end: str) -> None:
    """An equal file that was in the way isn't taken for the run's by the next pass."""

    run = _Run(tmp_path, "require_revision", pattern="**/*.txt", copy_back_pattern="**/*")
    ours, source = run.target_root / "report.log", run.source_root / "report.log"

    async def steps() -> None:
        async def refused(change: Callable[[], Awaitable[Any]]) -> Any:
            source.write_text("")
            if end == "excluded":
                raise WorkspacePathExcludedError("left out")
            passes[0].cancel()
            await asyncio.sleep(0)
            return await change()

        ours.write_text("")
        _stop_the_first_change(run.source, refused)
        passes = [asyncio.create_task(run.running._copy_back_while_bound(run.bound))]
        # A cancelled pass raises the refusal and the cancellation together.
        ends_with = BaseExceptionGroup if end == "cancelled" else SyncBindingSourceConflictError
        with pytest.raises(ends_with) as raised:
            await passes[0]
        assert "doesn't know" not in _said(raised.value)
        assert isinstance(await run.copy_back(), SyncBindingSourceConflictError)

    _run(run, steps)


def test_checking_a_file_sent_before_holds_no_copy_of_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The transfer reserves room for one whole file at a time, which is the one it writes."""

    run = _Run(tmp_path, "require_revision")
    read = bindings._read_sync_tar_member
    whole: list[str] = []

    def reading(tar: Any, member: Any) -> bytes:
        whole.append(member.name)
        return read(tar, member)

    async def steps() -> None:
        (run.target_root / "new.txt").write_text("run\n")
        _stop_the_first_change(run.source, _after)
        assert await run.copy_back() is not None
        monkeypatch.setattr(bindings, "_read_sync_tar_member", reading)
        assert await run.copy_back() is None
        assert whole == ["new.txt"] and run.arrived()

    _run(run, steps)


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("size", [100, 300], ids=["one-read", "larger-than-one-read"])
@pytest.mark.parametrize("mode", [0o644, 0o755], ids=["same-mode", "other-mode"])
@pytest.mark.parametrize("elsewhere", [False, True], ids=["same-process", "another-process"])
def test_a_file_that_was_there_already_is_never_the_runs_to_delete(
    tmp_path: Path, policy: str, size: int, mode: int, elsewhere: bool
) -> None:
    """The run made the very same file, and nothing was ever written."""

    if policy == "require_revision" and size > 128:
        pytest.skip("This policy needs the revision that one read gives.")
    run = _Run(
        tmp_path,
        policy,
        pattern="**/*.txt",
        copy_back_pattern="**/*",
        preserve_git_modes=policy == "overwrite",
    )
    run.source = RunnerWorkspace(
        LocalRunner(run.source_root),
        cwd=None,
        workspace_id="source",
        default_read_limit_bytes=128,
    )
    theirs = run.source_root / "build.sh"

    def there() -> None:
        theirs.write_text("x" * size)
        theirs.chmod(mode)

    async def lost(change: Callable[[], Awaitable[Any]]) -> Any:
        there()
        raise OSError("lost before it arrived")

    if policy != "require_revision":
        there()  # That policy looks for it before it sends anything.

    async def steps() -> None:
        (run.target_root / "build.sh").write_text("x" * size)
        (run.target_root / "build.sh").chmod(0o644)
        _stop_the_first_change(run.source, lost)
        assert "'build.sh'" in _said(await run.copy_back())
        if elsewhere:
            await run.go_on_elsewhere()
        (run.target_root / "build.sh").unlink()
        assert await run.copy_back() is None
        assert theirs.read_text() == "x" * size and theirs.stat().st_mode & 0o777 == mode
        same = mode == 0o644 or policy != "overwrite"
        assert run.kept() == (["build.sh"] if same else [])

    _run(run, steps)


def test_nothing_known_is_taken_for_a_match() -> None:
    sent = ("a" * 64, 3, "100644")
    for seen, match in (
        (sent, FileMatch.SAME),
        ((None, 3, "100644"), FileMatch.CANT_TELL),
        (("a" * 64, 3, None), FileMatch.CANT_TELL),
        ((None, 4, None), FileMatch.DIFFERENT),
        ((None, 3, "100755"), FileMatch.DIFFERENT),
        (("b" * 64, 3, None), FileMatch.DIFFERENT),
        (None, FileMatch.DIFFERENT),
    ):
        assert compare_files(sent, seen) is match
    # No mode was sent, so none is asked for.
    assert compare_files(("a" * 64, 3, None), ("a" * 64, 3, None)) is FileMatch.SAME
    assert compare_files(None, None) is FileMatch.SAME
    assert compare_files(None, sent) is FileMatch.DIFFERENT
    with pytest.raises(TypeError):
        bool(FileMatch.SAME)


def test_a_file_that_cant_be_read_whole_stays_unsettled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = _Run(tmp_path, "overwrite")
    run.source = RunnerWorkspace(
        LocalRunner(run.source_root),
        cwd=None,
        workspace_id="source",
        default_read_limit_bytes=128,
    )

    async def refuses(*args: Any, **options: Any) -> Any:
        raise RuntimeError("not all of it")

    async def steps() -> None:
        (run.target_root / "m.txt").write_text("run" * 100)
        _stop_the_first_change(run.source, _after)
        assert await run.copy_back() is not None
        (run.target_root / "m.txt").write_text("given\n")
        monkeypatch.setattr(run.source, "read_tar_stream", refuses)
        for _ in range(2):
            error = await run.copy_back()
            assert "can't tell whether its change to 'm.txt' arrived" in str(error)
            assert (run.source_root / "m.txt").read_text() == "run" * 100
        monkeypatch.undo()
        assert await run.copy_back() is None
        assert (run.source_root / "m.txt").read_text() == "given\n"

    _run(run, steps)


def _in_the_way(source: Path, what: str) -> str:
    """Puts something of somebody else's where the run writes ``d/new.txt``."""

    if what == "file-above":
        (source / "d").write_text("theirs\n")
        return "d"
    (source / "d").mkdir()
    if what == "link":
        (source / "d/new.txt").symlink_to("../a.txt")
    elif what == "folder":
        (source / "d/new.txt").mkdir()
        (source / "d/new.txt/theirs.txt").write_text("theirs\n")
        return "d/new.txt/theirs.txt"
    elif what == "empty-folder":
        (source / "d/new.txt").mkdir()
    else:
        (source / "d/new.txt").write_text("theirs\n")
    return "d/new.txt"


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("what", ["file-above", "link", "folder", "empty-folder", "file"])
@pytest.mark.parametrize("sandbox", [False, True], ids=["folder", "sandbox"])
@pytest.mark.parametrize("elsewhere", [False, True], ids=["same-process", "another-process"])
def test_what_is_in_the_way_is_found_before_anything_changes(
    tmp_path: Path, policy: str, what: str, sandbox: bool, elsewhere: bool
) -> None:
    run = _Run(tmp_path, policy)
    if sandbox:
        run.source = RunnerWorkspace(LocalRunner(run.source_root), cwd=None, workspace_id="source")
    replaced = (what == "file" and policy != "require_revision") or (
        what == "empty-folder" and policy == "writes_win"
    )

    async def steps() -> None:
        (run.target_root / "a.txt").write_text("run\n")
        (run.target_root / "d").mkdir()
        (run.target_root / "d/new.txt").write_text("run\n")
        if elsewhere:
            await run.go_on_elsewhere()
        path = _in_the_way(run.source_root, what)
        error = await run.copy_back()
        if replaced:
            assert error is None and (run.source_root / "d/new.txt").read_text() == "run\n"
            return
        assert isinstance(error, SyncBindingSourceConflictError)
        # Under "require_revision" the folder itself is in the way of a new file.
        assert error.path in (path, "d/new.txt") and error.applied_paths == ()
        assert "before any copy-back mutation" in str(error)
        assert (run.source_root / "a.txt").read_text() == "given\n"

    _run(run, steps)


@pytest.mark.parametrize("theirs", ["edited", "deleted", "link-at-a-deleted-file"])
def test_a_recovered_pass_finds_a_conflict_before_anything_changes(
    tmp_path: Path, theirs: str
) -> None:
    run = _Run(tmp_path, "require_revision")

    async def steps() -> None:
        run.work()
        linked = theirs == "link-at-a-deleted-file"
        if not linked:
            (run.target_root / "z.txt").write_text("run\n")
        saved = run.running._completion_finalization_recovery_state(run.bound)
        run.source.stop, run.source.path = _before, "new.txt"
        assert await run.copy_back() is not None
        run.running._completion_finalization_recovery_state = lambda bound: saved  # type: ignore
        await run.go_on_elsewhere()
        if theirs == "edited":
            (run.source_root / "z.txt").write_text("theirs\n")
        else:
            (run.source_root / "z.txt").unlink()
        if linked:
            (run.source_root / "z.txt").symlink_to("a.txt")
        error = await run.copy_back()
        assert isinstance(error, SyncBindingSourceConflictError)
        assert (error.path, error.applied_paths) == ("z.txt", ())
        assert not (run.source_root / "new.txt").exists()

    _run(run, steps)


def test_a_retry_finds_a_new_file_where_the_run_removed_a_directory(tmp_path: Path) -> None:
    run = _Run(tmp_path, "require_revision")
    (run.source_root / "y").mkdir()
    (run.source_root / "y/f").write_text("given\n")

    async def steps() -> None:
        (run.target_root / "y/f").unlink()
        (run.target_root / "y").rmdir()
        (run.target_root / "y").write_text("run\n")
        run.source.stop, run.source.path = _before, "y"
        assert await run.copy_back() is not None
        assert not (run.source_root / "y").exists()
        (run.source_root / "y").write_text("theirs\n")
        (run.target_root / "a.txt").write_text("run\n")
        error = await run.copy_back()
        assert isinstance(error, SyncBindingSourceConflictError)
        assert (error.path, error.applied_paths) == ("y", ())
        assert (run.source_root / "a.txt").read_text() == "given\n"
        assert (run.source_root / "y").read_text() == "theirs\n"

    _run(run, steps)


def test_a_recovered_pass_names_the_file_that_grew_too_large(tmp_path: Path) -> None:
    run = _Run(tmp_path, "require_revision")

    async def steps() -> None:
        (run.target_root / "a.txt").write_text("run\n")
        await run.go_on_elsewhere()
        (run.source_root / "z.txt").write_text("x" * 2000)
        error = await run.copy_back()
        assert isinstance(error, SyncBindingSourceConflictError)
        assert (error.path, error.applied_paths) == ("z.txt", ())

    _run(run, steps)


def test_a_recovered_pass_counts_only_what_it_changed(tmp_path: Path) -> None:
    run = _Run(tmp_path, "require_revision")

    async def steps() -> None:
        run.work()
        saved = run.running._completion_finalization_recovery_state(run.bound)
        run.source.stop, run.source.path = _before, "new.txt"
        assert await run.copy_back() is not None
        run.running._completion_finalization_recovery_state = lambda bound: saved  # type: ignore
        await run.go_on_elsewhere()
        run.source.stop, run.source.path = _before, "z.txt"
        error = await run.copy_back()
        assert isinstance(error, SyncBindingSourceConflictError)
        # The first attempt wrote a.txt and m.txt.
        assert error.applied_paths == ("new.txt",)
        assert "after 1 copy-back mutations and one without an answer" in str(error)

    _run(run, steps)


@pytest.mark.parametrize("sandbox", [False, True], ids=["folder", "sandbox"])
def test_a_link_where_the_run_deleted_a_file_stays_and_is_named(
    tmp_path: Path, sandbox: bool
) -> None:
    run = _Run(tmp_path, "overwrite")
    if sandbox:
        run.source = RunnerWorkspace(LocalRunner(run.source_root), cwd=None, workspace_id="source")

    async def steps() -> None:
        run.work()
        (run.source_root / "z.txt").unlink()
        (run.source_root / "z.txt").symlink_to("a.txt")
        assert await run.copy_back() is None
        assert (run.source_root / "z.txt").is_symlink() and run.kept() == ["z.txt"]
        assert run.snapshot.metadata["deleted_files"] == 0

    _run(run, steps)


def test_a_deletion_that_found_nothing_isnt_called_one(tmp_path: Path) -> None:
    run = _Run(tmp_path, "overwrite")

    async def steps() -> None:
        for name in ("a.txt", "m.txt", "z.txt"):
            (run.target_root / name).unlink()
        (run.source_root / "a.txt").unlink()
        run.source.stop, run.source.path = _before, "z.txt"
        assert _said(await run.copy_back()) == (
            "SyncBinding had deleted, or found already gone, 2 source files: 'a.txt', 'm.txt'; "
            "doesn't know whether its change arrived for 1 source files: 'z.txt'."
        )

    _run(run, steps)


def test_a_replay_reserves_nothing_for_files_it_wont_check(tmp_path: Path) -> None:
    run = _Run(
        tmp_path,
        "require_revision",
        max_file_bytes=256 * 1024 * 1024,
        max_total_bytes=256 * 1024 * 1024,
        staging_capacity=SyncBindingStagingCapacity(max_staged_bytes=2 * 1024 * 1024),
    )

    async def steps() -> None:
        run.work()
        await run.go_on_elsewhere()
        # An earlier attempt got as far as this file, which can't be measured any more.
        (run.source_root / "z.txt").unlink()
        assert await run.copy_back() is None
        assert run.arrived()

    _run(run, steps)

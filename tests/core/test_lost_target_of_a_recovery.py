"""A recovery that finds its target emptied, replaced or gone must leave the source as it is."""

import asyncio
import contextlib
import shutil

import pytest
from tests.core.late_copy_back_support import MARKER, Gate
from tests.core.test_late_copy_back import _after_a_failed_recovery, _recover
from tests.core.test_late_copy_back import workers as workers

from cayu import EventType, SessionStatus
from cayu.environments import SyncBinding
from cayu.sessions import SessionOwesFiles
from cayu.sessions.recovery import IncompleteSessionRecoveryAction
from cayu.workspaces import LocalWorkspace

sqlite = pytest.mark.parametrize("backend", ["sqlite"])


def _source(worker):
    return {
        str(path.relative_to(worker.source)): (path.read_bytes(), path.stat().st_mode)
        for path in worker.source.rglob("*")
        if path.is_file()
    }


def _emptied(target):
    _missing(target)
    target.mkdir()


def _made_anew(target):
    _emptied(target)
    (target / "someone.txt").write_text("of the next process")


def _missing(target):
    shutil.rmtree(target)


async def _completed_turn(workers):
    first, held = workers(), Gate()

    async def dies(*_args, **_kwargs):
        await held()

    first.lifecycle._finalize_binding_with_disposal_checkpoint = dies
    run = asyncio.create_task(first.run())
    await asyncio.wait_for(held.reached.wait(), 30)
    await first.lose_lease()

    async def end():
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)
        await first.close()

    return workers(), end


async def _interrupted_run(workers):
    first = workers()
    await first.interrupt_with_copy_back_owed()
    return workers(), first.close


async def _retried_copy_back(workers):
    first, second = await _after_a_failed_recovery(workers)
    return second, first.close


async def _fails(worker, *, lease_lost):
    # A recovery that can't save a completed turn may raise. Others say it in their result.
    with contextlib.suppress(RuntimeError, FileNotFoundError):
        result = await _recover(worker, lease_lost=lease_lost)
        assert result.actions == (IncompleteSessionRecoveryAction.FAILED,)


@sqlite
@pytest.mark.parametrize("lose", [_emptied, _made_anew, _missing])
@pytest.mark.parametrize("owed_by", [_completed_turn, _interrupted_run, _retried_copy_back])
def test_the_source_stays_as_it_is(workers, owed_by, lose):
    async def scenario():
        worker, end = await owed_by(workers)
        (worker.source / "package").mkdir(exist_ok=True)
        before = _source(worker)
        lose(worker.target)
        for _ in range(2):
            await _fails(worker, lease_lost=owed_by is _completed_turn)
            assert _source(worker) == before
            assert MARKER in await worker.store.load_checkpoint(worker.session_id)
        with pytest.raises(SessionOwesFiles, match="discard_session_sandbox"):
            await worker.resume()
        assert _source(worker) == before
        await worker.app.discard_session_sandbox(worker.session_id, reason="Its disk is gone.")
        assert _source(worker) == before
        assert MARKER not in await worker.store.load_checkpoint(worker.session_id)
        await end()
        await worker.close()

    asyncio.run(scenario())


@sqlite
@pytest.mark.parametrize("left", ["one", "a directory", "none"])
def test_a_run_that_deleted_files_itself(workers, left):
    """With a target bind seal, a run that legitimately deleted every file still copies back."""

    async def scenario():
        opening = workers()
        (opening.source / "other.txt").write_text("other")
        await opening.close()
        first = workers()
        await first.interrupt_with_copy_back_owed()
        (first.target / "other.txt").unlink()
        if left != "one":
            (first.target / "kept.txt").unlink()
        if left == "a directory":
            (first.target / "kept.txt").mkdir()
            (first.target / "kept.txt" / "part.txt").write_text("split up")
        second = workers()
        result = await _recover(second)
        names = {path.name for path in second.source.iterdir()}
        assert result.status is SessionStatus.INTERRUPTED
        if left != "none":
            assert names == {"kept.txt", "answer.txt"}
        else:
            assert names == {"answer.txt"}
        await first.close()
        await second.close()

    asyncio.run(scenario())


@sqlite
def test_legacy_marker_refuses_when_no_copied_file_remains(workers):
    """Without a target bind seal (legacy marker), deleting every copied file is refused."""

    async def scenario():
        opening = workers()
        (opening.source / "other.txt").write_text("other")
        await opening.close()
        first = workers()
        await first.interrupt_with_copy_back_owed()

        def strip_proof(_session, checkpoint):
            copied = dict(checkpoint)
            marker = dict(copied[MARKER])
            binding_state = dict(marker["binding_state"])
            binding_state.pop("target_proof", None)
            marker["binding_state"] = binding_state
            copied[MARKER] = marker
            return copied

        await first.store.transform_checkpoint(first.session_id, strip_proof)
        (first.target / "other.txt").unlink()
        (first.target / "kept.txt").unlink()
        second = workers()
        result = await _recover(second)
        names = {path.name for path in second.source.iterdir()}
        assert result.actions == (IncompleteSessionRecoveryAction.FAILED,)
        assert names == {"kept.txt", "other.txt"}
        assert (second.target / "answer.txt").read_text() == "saved answer"
        events = await second.store.load_events(second.session_id)
        assert any(
            event.type is EventType.ENVIRONMENT_BINDING_FINALIZE_FAILED
            and "deleted or renamed them all" in str(event.payload)
            for event in events
        )
        await first.close()
        await second.close()

    asyncio.run(scenario())


REPORTS = {"copy_back_pattern": "reports/**"}
APART = {"pattern": "**/*.py", "copy_back_pattern": "reports/**"}


@pytest.mark.parametrize("policy", ["overwrite", "require_revision"])
@pytest.mark.parametrize("lost", [False, True])
@pytest.mark.parametrize(
    ("patterns", "given"),
    [
        (REPORTS, ["code.py", "reports/old.csv"]),
        (REPORTS, ["code.py"]),
        (APART, ["code.py", "reports/old.csv"]),
        ({}, ["code.py", "cache/ignored.txt"]),
    ],
    ids=["its only report replaced", "no report given", "patterns apart", "an ignored file"],
)
def test_every_file_that_went_in_shows_the_target(tmp_path, patterns, given, lost, policy):
    """A file that never went in shows nothing, and the source loses only what comes back."""

    for name in ("source", "target"):
        (tmp_path / name).mkdir()
    for name in given:
        (tmp_path / "source" / name).parent.mkdir(exist_ok=True)
        (tmp_path / "source" / name).write_text("given")
    source = LocalWorkspace(
        tmp_path / "source", workspace_id="source", excluded_directory_names=["cache"]
    )
    target = LocalWorkspace(tmp_path / "target", workspace_id="target")

    def binding():
        return SyncBinding(
            target_workspace=target,
            source_conflict_policy=policy,
            max_file_bytes=1024,
            max_total_bytes=4096,
            **patterns,
        )

    def files():
        root = tmp_path / "source"
        return {str(p.relative_to(root)): p.read_text() for p in root.rglob("*") if p.is_file()}

    async def scenario():
        first, second = binding(), binding()
        bound = await first.bind(source, None, session_id="reports")
        (tmp_path / "target" / "reports" / "old.csv").unlink(missing_ok=True)
        saved = first._completion_finalization_recovery_state(bound)
        # Exercise the copied-file fallback used when recovering a legacy marker without target_proof.
        saved.pop("target_proof", None)
        first.abandon(bound)
        if lost:
            _emptied(tmp_path / "target")
            await target.write_bytes("cache/ignored.txt", b"given")
        await target.write_bytes("reports/new.csv", b"new")
        recovered = await second._recover_completion_finalization(
            source,
            None,
            session_id="reports",
            agent_name=None,
            environment_name=None,
            recovery_state=saved,
        )
        before = files()
        if lost:
            with pytest.raises(RuntimeError, match="does hold other files, such as"):
                await second.finalize(recovered, outcome="completed")
            second.abandon(recovered)
            assert files() == before
        else:
            await second.finalize(recovered, outcome="completed")
            if patterns is REPORTS:
                before.pop("reports/old.csv", None)
            assert files() == {**before, "reports/new.csv": "new"}

    asyncio.run(scenario())


@pytest.mark.parametrize("mode", ["live", "recovered_sealed", "recovered_legacy"])
def test_the_target_is_listed_again_only_if_a_recovery_needs_it(tmp_path, monkeypatch, mode):
    for name in ("source", "target"):
        (tmp_path / name).mkdir()
    (tmp_path / "source" / "code.py").write_text("given")
    source, target = (LocalWorkspace(tmp_path / n, workspace_id=n) for n in ("source", "target"))
    listed = []
    listing = target.list

    async def noted(pattern="**/*", **options):
        listed.append(pattern)
        return await listing(pattern, **options)

    async def scenario():
        first = SyncBinding(target_workspace=target, **REPORTS)
        second = SyncBinding(target_workspace=target, **REPORTS)
        bound, binding = await first.bind(source, None, session_id="listed"), first
        if mode != "live":
            saved = first._completion_finalization_recovery_state(bound)
            if mode == "recovered_legacy":
                saved.pop("target_proof", None)
            first.abandon(bound)
            binding = second
            bound = await second._recover_completion_finalization(
                source,
                None,
                session_id="listed",
                agent_name=None,
                environment_name=None,
                recovery_state=saved,
            )
        monkeypatch.setattr(target, "list", noted)
        await binding.finalize(bound, outcome="completed")

    asyncio.run(scenario())
    assert listed == (["reports/**", "**/*"] if mode == "recovered_legacy" else ["reports/**"])


async def _taken_over(binding, source, saved):
    return await binding._recover_completion_finalization(
        source,
        None,
        session_id="recovered",
        agent_name=None,
        environment_name=None,
        recovery_state=saved,
    )


@pytest.mark.parametrize("lost", [False, True])
def test_a_target_with_more_files_than_one_listing_holds(tmp_path, lost):
    for name in ("source", "target"):
        (tmp_path / name).mkdir()
    (tmp_path / "source" / "code.py").write_text("given")
    source, target = (LocalWorkspace(tmp_path / n, workspace_id=n) for n in ("source", "target"))

    async def scenario():
        first, second = (
            SyncBinding(target_workspace=target, max_files=3, **REPORTS) for _ in range(2)
        )
        bound = await first.bind(source, None, session_id="built")
        saved = first._completion_finalization_recovery_state(bound)
        # Exercise the copied-file fallback used when recovering a legacy marker without target_proof.
        saved.pop("target_proof", None)
        first.abandon(bound)
        for number in range(9):
            await target.write_bytes(f"build/{number}.o", b"built")
        await target.write_bytes("reports/new.csv", b"new")
        if lost:
            await target.delete("code.py")
        recovered = await _taken_over(second, source, saved)
        if lost:
            with pytest.raises(RuntimeError, match="has none of the 1 files"):
                await second.finalize(recovered, outcome="completed")
            second.abandon(recovered)
        else:
            await second.finalize(recovered, outcome="completed")
        return sorted((await source.list("**/*")).paths)

    came = [] if lost else ["reports/new.csv"]
    assert asyncio.run(scenario()) == ["code.py", *came]


def test_the_error_says_only_what_was_looked_at(tmp_path):
    """The run renamed its only file to a name that the binding's pattern leaves out."""

    for name in ("source", "target"):
        (tmp_path / name).mkdir()
    (tmp_path / "source" / "main.py").write_text("given")
    source, target = (LocalWorkspace(tmp_path / n, workspace_id=n) for n in ("source", "target"))

    async def scenario():
        first, second = (SyncBinding(target_workspace=target, pattern="**/*.py") for _ in range(2))
        bound = await first.bind(source, None, session_id="renamed")
        saved = first._completion_finalization_recovery_state(bound)
        # Exercise the copied-file fallback used when recovering a legacy marker without target_proof.
        saved.pop("target_proof", None)
        first.abandon(bound)
        (tmp_path / "target" / "main.py").rename(tmp_path / "target" / "main.txt")
        recovered = await _taken_over(second, source, saved)
        with pytest.raises(
            RuntimeError, match="No other file there matches .* copy the run's work out"
        ):
            await second.finalize(recovered, outcome="completed")
        second.abandon(recovered)

    asyncio.run(scenario())
    assert (tmp_path / "source" / "main.py").read_text() == "given"
    assert (tmp_path / "target" / "main.txt").read_text() == "given"


@pytest.mark.parametrize("made", ["a file", "nothing"])
def test_where_nothing_went_in_nothing_can_show_the_target(tmp_path, made):
    """Nothing can be deleted then, so what is there comes back."""

    for name in ("source", "target"):
        (tmp_path / name).mkdir()
    source, target = (LocalWorkspace(tmp_path / n, workspace_id=n) for n in ("source", "target"))

    async def scenario():
        first, second = (SyncBinding(target_workspace=target) for _ in range(2))
        bound = await first.bind(source, None, session_id="empty")
        saved = first._completion_finalization_recovery_state(bound)
        first.abandon(bound)
        if made == "a file":
            await target.write_bytes("made.txt", b"new")
        await source.write_bytes("since.txt", b"of a person")
        recovered = await second._recover_completion_finalization(
            source,
            None,
            session_id="empty",
            agent_name=None,
            environment_name=None,
            recovery_state=saved,
        )
        await second.finalize(recovered, outcome="completed")
        return set((await source.list("**/*")).paths)

    came = {"made.txt"} if made == "a file" else set()
    assert asyncio.run(scenario()) == {"since.txt"} | came

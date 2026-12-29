"""A stopped turn that is copied back later follows ``source_conflict_policy="writes_win"``."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

import pytest
from tests.core import test_stop_during_copy_back as stopped
from tests.core.test_closed_turn_stop_recovery import _another_process, _copied_back, _count, _state
from tests.core.test_recorded_stop_recovery import _identity, _recover

from cayu import EventType, SessionStatus
from cayu.environments import Environment, EnvironmentSpec
from cayu.environments.bindings import SyncBinding
from cayu.runners import LocalRunner
from cayu.sessions.recovery import IncompleteSessionRecoveryAction
from cayu.workspaces import LocalWorkspace, RunnerWorkspace


def _place(root: Path, sync_back: str, runner=None) -> Environment:
    return Environment(
        EnvironmentSpec(name="place", execution_profile_identity=_identity("place")),
        workspace=LocalWorkspace(root / "source", workspace_id="source"),
        runner=runner,
        binding=SyncBinding(
            target_workspace=RunnerWorkspace(
                LocalRunner(root / "target"), cwd=None, workspace_id="target"
            ),
            source_conflict_policy="writes_win",
            copy_back_scope="changed",
            max_total_bytes=4096,
            sync_back=sync_back,
        ),
    )


def _work_in(root: Path):
    def work() -> None:
        (root / "target" / "work.txt").write_text("the turn's work")
        for name in ("given.txt", "edited.txt"):
            (root / "target" / name).unlink(missing_ok=True)

    return work


@pytest.mark.parametrize("left", ["completed", "interrupted"])
def test_recovery_looks_first_and_keeps_what_someone_else_wrote(
    left: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = tmp_path / "source"

    def given() -> None:
        for name in ("given.txt", "edited.txt"):
            (source / name).write_text(f"{name} as given")

    async def scenario() -> None:
        monkeypatch.setattr(stopped, "_place", _place)
        monkeypatch.setattr(stopped, "_work_in", _work_in)
        world, session_id = await stopped._lost(
            tmp_path, left=left, kind="static", sync_back="always"
        )
        # The lost worker of this test cleans up as it closes. A killed one doesn't.
        given()
        (source / "edited.txt").write_text("someone's later edit")
        (source / "work.txt").mkdir()
        (source / "work.txt" / "theirs").write_text("theirs")
        with _another_process():
            app, _ = world.app(_place(tmp_path, "always"))
            result = await _recover(app, session_id)
            assert result.actions[-1] is IncompleteSessionRecoveryAction.FAILED
            refused = await _state(world, [], session_id)
            assert refused["status"] is SessionStatus.INTERRUPTING
            assert _count(refused, EventType.SESSION_INTERRUPTED) == 0
            await app.aclose(timeout_s=0.1)
        assert (source / "given.txt").read_text() == "given.txt as given"
        assert (source / "work.txt" / "theirs").read_text() == "theirs"

        shutil.rmtree(source / "work.txt")
        with _another_process():
            app, _ = world.app(_place(tmp_path, "always"))
            assert stopped._REPAIRED in (await _recover(app, session_id)).actions
            await app.aclose()
        await stopped._assert_recovered(world, session_id, left)
        assert _copied_back(tmp_path)
        assert not (source / "given.txt").exists()
        assert (source / "edited.txt").read_text() == "someone's later edit"
        await world.close()

    source.mkdir()
    (tmp_path / "target").mkdir()
    given()
    # The turn leaves this one alone, which shows recovery that the target is still its own.
    (source / "left.txt").write_text("left alone")
    asyncio.run(asyncio.wait_for(scenario(), 90))

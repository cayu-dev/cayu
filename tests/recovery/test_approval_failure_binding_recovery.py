"""A closed approval's failure is finished before the environment that its process left."""

from __future__ import annotations

import asyncio
import shutil
import sys
from datetime import UTC, datetime, timedelta
from functools import partial

import pytest
from tests.core.test_sleep_until import _collect
from tests.recovery import test_named_check_durable_recovery as fixture
from tests.recovery.test_approval_failure_matrix import (
    _fail_after_the_close,
    _Hook,
    _keep,
    _watch_the_publication,
)
from tests.recovery.test_model_terminal_binding_recovery import _application

from cayu import EventType, Message, RunRequest, SessionStatus
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.sessions import IncompleteSessionRecoveryAction, IncompleteSessionRecoveryRequest
from cayu.tasks import TaskCreate, TaskStatus
from cayu.tools.policy import StaticToolPolicy, ToolPolicyDecision, ToolPolicyResult

pytestmark = pytest.mark.skipif(sys.platform != "linux", reason="The fixture needs Linux")
_SESSION = "approval-failure"
_UNPUBLISHED = ["task_failure", "session_event"]


class _App:
    """The application that owns the sandbox of ``folder``, or one with a ``wrong`` part."""

    def __init__(self, folder, wrong: str | None = None) -> None:
        self.folder = folder
        self._patch = pytest.MonkeyPatch()
        hooks = [_Hook(folder, name, "2" if wrong == "hooks" else "1") for name in ("a", "b")]
        build = partial(fixture.CayuApp, runtime_hooks=[] if wrong == "no_hooks" else hooks)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(fixture, "CayuApp", build)
            if wrong == "agent":
                patch.setattr(fixture.CayuApp.func, "register_agent", lambda *_a, **_o: None)
            if wrong == "environment":
                patch.setattr(
                    fixture.CayuApp.func, "register_environment_factory", lambda *_a, **_o: None
                )
            if wrong == "tool":
                patch.setattr(fixture, "NamedCheck", self._another_check)
            self.app, self.sessions, _ = _application(folder, self._patch)
        self.tasks = self.app.task_store

    @staticmethod
    def _another_check(**options):
        from cayu.tools import NamedCheck

        return NamedCheck(**options | {"description": "Another test"})

    def after(self, hours: int) -> None:
        """Look at the stores ``hours`` later, when a lost recovery's claim is over."""

        self.sessions._ownership_clock = lambda: datetime.now(UTC) + timedelta(hours=hours)

    async def __aenter__(self) -> _App:
        return self

    async def __aexit__(self, *_exc) -> None:
        await self.app.aclose()
        await self.sessions.close()
        await self.tasks.close()
        self._patch.undo()

    async def recover(self, **options):
        return await self.app.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id=_SESSION, **options)
        )

    async def stored(self) -> tuple:
        return (
            await self.sessions.load(_SESSION),
            await self.sessions.load_checkpoint(_SESSION),
            [event.id for event in await self.sessions.load_events(_SESSION)],
            await self.tasks.load_task("linked"),
            self.disposed,
        )

    @property
    def disposed(self) -> bool:
        return (self.folder / "disposed").exists()

    @property
    def hooks(self) -> list[str]:
        file = self.folder / "hooks"
        return file.read_text().split() if file.exists() else []


async def _lose_the_process(folder, monkeypatch, lost: str) -> None:
    """Deny an approval, fail after its close, and lose the process with its sandbox.

    The process that fails cleans its sandbox before it stores the event. With the event
    stored and the sandbox left, a recovery was lost too.
    """

    folder.mkdir()
    (folder / "factory-mode").touch()
    kept = folder.with_name("kept")
    first_lost = lost if lost in _UNPUBLISHED else "session_event"

    def replace_the_folder() -> None:
        assert (kept / "allocated").exists() and not (kept / "disposed").exists()
        # The folder's own path is part of what the application is.
        shutil.rmtree(folder)
        kept.rename(folder)

    async def ask(self, request):
        return ToolPolicyResult(decision=ToolPolicyDecision.REQUIRE_APPROVAL, reason="ask")

    async with _App(folder) as owner:
        with monkeypatch.context() as patch:
            patch.setattr(StaticToolPolicy, "authorize", ask)
            await owner.app.create_task(TaskCreate(task_id="linked", type="work"))
            request = RunRequest(
                agent_name="coding",
                session_id=_SESSION,
                task_id="linked",
                messages=[Message.text("user", "work")],
            )
            paused = [event async for event in owner.app.run(request)]
            [asked] = [
                e.payload for e in paused if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
            ]
            # The pause parked its container; the approval's own run takes another.
            (folder / "allocated").unlink()
            (folder / "disposed").unlink()
            _fail_after_the_close(patch, owner, _SESSION, first_lost, "nothing", kept)
            answer = ToolApprovalRequest(
                session_id=_SESSION,
                approval_id=asked["approval_id"],
                tool_round_id=asked["tool_round_id"],
                tool_call_id=asked["tool_call_id"],
                decision=ToolApprovalDecision.DENY,
            )
            # What this process does after ``lost`` is gone with it, a refusal included.
            stream = _collect(owner.app.resolve_tool_approval(answer))
            await asyncio.gather(stream, return_exceptions=True)
    replace_the_folder()
    if lost in _UNPUBLISHED:
        return

    def keep(point: str) -> None:
        if point == lost and not kept.exists():
            _keep(folder, kept)

    async with _App(folder) as recovering:
        with monkeypatch.context() as patch:
            _watch_the_publication(patch, recovering.app, _SESSION, keep)
            await recovering.recover(inactive_for_seconds=0)
    replace_the_folder()


async def _finish(folder) -> None:
    async with _App(folder) as right:
        right.after(hours=8)
        for _ in range(2):
            await right.recover(inactive_for_seconds=0)
        events = await right.sessions.load_events(_SESSION)
        assert (await right.sessions.load(_SESSION)).status is SessionStatus.FAILED
        assert (await right.tasks.load_task("linked")).status is TaskStatus.FAILED
        [failed] = [e for e in events if e.type is EventType.SESSION_FAILED]
        assert failed.id.startswith("approval-failure:v1:")
        assert [e.type for e in events].count(EventType.TASK_FAILED) == 1
        assert right.hooks == ["coding:a:1", "coding:b:1"]
        assert right.disposed


@pytest.mark.parametrize("wrong", [None, "agent", "environment", "tool", "hooks", "no_hooks"])
@pytest.mark.parametrize("lost", [*_UNPUBLISHED, "first_hook", "second_hook"])
def test_the_failure_is_finished_before_the_saved_binding(lost, wrong, tmp_path, monkeypatch):
    """Whichever application comes first, the failure, its task and its hooks end once."""

    async def scenario() -> None:
        folder = tmp_path / "stores"
        await _lose_the_process(folder, monkeypatch, lost)
        if wrong is not None:
            async with _App(folder, wrong) as other:
                other.after(hours=2)
                before, ran = await other.stored(), other.hooks
                for _ in range(2):
                    await asyncio.gather(
                        other.recover(inactive_for_seconds=0), return_exceptions=True
                    )
                if lost in _UNPUBLISHED:
                    assert await other.stored() == before
                assert other.hooks == ran
        await _finish(folder)

    asyncio.run(scenario())


def test_owed_hooks_do_not_make_the_binding_cleanup_refuse_its_own_claim(tmp_path, monkeypatch):
    """The hooks run under the claim that cleans the binding, never before it is won."""

    async def scenario() -> None:
        folder = tmp_path / "stores"
        await _lose_the_process(folder, monkeypatch, "first_hook")
        async with _App(folder) as right:
            right.after(hours=2)
            before = await right.stored()
            recent = await right.recover(inactive_for_seconds=4 * 3600)
            assert recent.actions == (IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,)
            assert await right.stored() == before
            assert right.hooks == [] and not right.disposed
            right.after(hours=6)
            recovered = await right.recover(inactive_for_seconds=4 * 3600)
            assert IncompleteSessionRecoveryAction.FAILED in recovered.actions
            assert IncompleteSessionRecoveryAction.SKIPPED_ACTIVE not in recovered.actions
        await _finish(folder)

    asyncio.run(scenario())

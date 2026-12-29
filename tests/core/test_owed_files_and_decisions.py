"""A decision outlives files that can't be saved yet, a restart, and a store that fails."""

import asyncio
import contextlib
import inspect
import os
import shutil
import sqlite3
import uuid
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.late_copy_back_support import MARKER, Worker
from tests.core.test_ended_run_lets_go import (
    PAUSED,
    Calls,
    decide,
    from_another_process,
    pause,
    stored,
)
from tests.core.test_late_copy_back import _files
from tests.core.test_late_copy_back import workers as workers
from tests.core.test_owed_files_before_next_turn import _lose, _recover, _turn, _worker
from tests.core.test_owed_files_before_next_turn import source as source
from tests.core.test_owed_files_before_next_turn import tasks as tasks
from tests.core.test_shutdown_cut_runs import _shut_down_when

import cayu.environments.bindings as bindings
from cayu import AgentSpec, EventType, SessionStatus
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.approvals.user_input import UserInputResponse
from cayu.providers import ModelStreamEvent
from cayu.runtime import _early_decision
from cayu.runtime._session_drives import drive_session
from cayu.sessions import PendingActionQuery, SessionOwesFiles
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tasks import (
    TaskCreate,
    TaskHandlerOutcome,
    TaskQuery,
    TaskStatus,
    run_task_worker,
    session_wakes,
)
from cayu.tools import SleepUntilTool

OPEN = {TaskStatus.PENDING, TaskStatus.CLAIMED, TaskStatus.RUNNING, TaskStatus.PAUSED}
WALK = int(os.environ.get("CAYU_OWED_FILES_WALK", "0"))

only_sqlite = pytest.mark.parametrize("backend", ["sqlite"])


@only_sqlite
def test_a_stored_decision_is_carried_out_after_a_restart(workers, source, monkeypatch, caplog):
    caplog.set_level("INFO")

    async def scenario():
        first = _worker(workers)
        await pause(first)
        await first.close()
        second = _worker(workers)
        reached, answer = asyncio.Event(), asyncio.Event()
        append = second.store.append_events

        async def holds(session_id, events):
            if any(event.type is EventType.TOOL_CALL_STARTED for event in events):
                await second.write("late.txt", "of the cut turn")
                reached.set()
                await answer.wait()
                raise RuntimeError("The process is shutting down.")
            return await append(session_id, events)

        second.store.append_events = holds
        source.away = True
        cut = await _shut_down_when(
            second, lambda: drive_session(second.app, decide(second, "approve")), reached, answer
        )
        assert cut
        # The next process has an application of its own, and the lost one no longer answers.
        from_another_process(monkeypatch)
        await second.lose_lease()
        for away in (True, True, False):
            source.away = away
            later = _worker(workers)
            before = (await stored(later))[2]
            async with asyncio.timeout(60):
                while True:
                    await later.app.finish_stored_approvals()
                    # Until its lease ends, the lost run may still be copying.
                    if "still finishing" not in caplog.text:
                        break
                    caplog.clear()
                    await asyncio.sleep(0.2)
            status, _, checkpoint, _ = await stored(later)
            if away:
                assert status is SessionStatus.INTERRUPTED
                for key in ("pending_tool_approval", "approval_resolution_request", MARKER):
                    assert (key in checkpoint) and (key in before)
                assert (later.target / "late.txt").read_text() == "of the cut turn"
                assert "discard_session_sandbox" in caplog.text
            caplog.clear()
            await later.close()
        assert status is SessionStatus.COMPLETED
        assert _files(later) == {
            **PAUSED,
            "late.txt": "of the cut turn",
            "answer.txt": "after of the paused turn",
        }

    asyncio.run(asyncio.wait_for(scenario(), 100))


@only_sqlite
@pytest.mark.parametrize("asks", ["approve", "deny"])
@pytest.mark.parametrize("claimed", [True, False], ids=["claimed", "attached"])
def test_a_tasks_decision_saves_the_files_first(workers, source, monkeypatch, asks, claimed):
    async def scenario():
        first, second = _worker(workers), _worker(workers)
        tasks, jobs = Worker.tasks, TaskQuery(type="job")
        task = await first.app.create_task(TaskCreate(type="job", assigned_agent_name="writer"))

        async def handle(_app, mine, worker_id):
            lease = {"task_worker_id": worker_id, "task_lease_expires_at": mine.lease_expires_at}
            await pause(first, task_id=mine.id, **lease)
            return TaskHandlerOutcome.SESSION_INTERRUPTED

        if claimed:
            options = {"query": jobs, "max_tasks": 1, "reclaim": False}
            work = run_task_worker(first.app, tasks, handle, worker_id="first", **options)
        else:
            work = pause(first, task_id=task.id)
        await _lose(first, source, monkeypatch, work)

        async def authority():
            if not claimed:
                return {}
            named = str(uuid.uuid4())
            claim = await tasks.claim_interrupted_task_continuation(
                "second", jobs, handoff_id=named
            )
            return {
                "task_worker_id": "second",
                "task_handoff_id": claim.task.interrupted_handoff_id,
            }

        source.away = True
        before = (await stored(second))[2]
        mine = await authority()
        for _ in range(2):
            with pytest.raises(SessionOwesFiles):
                await decide(second, asks, **mine)
        now = await stored(second)
        assert now[0] is SessionStatus.INTERRUPTED
        for key in ("pending_tool_approval", "pending_tool_round"):
            assert now[2][key] == before[key]
        assert (second.target / "draft.txt").read_text() == "of the paused turn"
        assert (await tasks.load_task(task.id)).status in OPEN

        source.away = False
        assert (await decide(second, asks, **mine))[-1] is EventType.SESSION_COMPLETED
        written = {"answer.txt": "after of the paused turn"} if asks == "approve" else {}
        assert _files(second) == {**PAUSED, **written}
        assert (await tasks.load_task(task.id)).status is TaskStatus.COMPLETED
        await first.close()
        await second.close()

    asyncio.run(asyncio.wait_for(scenario(), 240))


@only_sqlite
@pytest.mark.parametrize("asks", ["approve", "deny", "answer"])
def test_a_run_lost_during_the_decision_is_not_worth_waiting_for(
    workers, source, monkeypatch, asks
):
    async def scenario():
        first, second = _worker(workers, asks), _worker(workers, asks)
        await _lose(first, source, monkeypatch, pause(first))

        async def still_there(app, session_id):
            """What the store said just before the asking run was lost."""
            return await app._runtime_session_store.load(session_id)

        monkeypatch.setattr(_early_decision, "_asking_run", still_there)
        source.away = True
        with pytest.raises(SessionOwesFiles):
            await decide(second, asks)
        source.away = False
        assert (await decide(second, asks))[-1] is EventType.SESSION_COMPLETED
        assert _files(second)["draft.txt"] == "of the paused turn"
        await first.close()
        await second.close()

    asyncio.run(asyncio.wait_for(scenario(), 100))


def _napper(app):
    """An agent that sleeps for a second and then, once woken, for an hour."""

    def respond(request):
        slept = sum(message.role == "tool" for message in request.messages)
        return [
            ModelStreamEvent.tool_call(
                id=f"nap-{slept}",
                name="sleep_until",
                arguments={"duration_seconds": 3600 if slept else 1},
            ),
            ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
        ]

    app.register_provider(Calls(response_factory=respond, name="naps"))
    app.register_agent(
        AgentSpec(name="napper", model="fake-model", provider_name="naps"),
        tools=[SleepUntilTool()],
    )


@only_sqlite
def test_a_late_delivery_leaves_the_next_sleep_alone(workers, source, monkeypatch):
    async def asleep(worker):
        checkpoint = await worker.store.load_checkpoint(worker.session_id)
        return checkpoint["pending_wake"]["continuation"]["input_id"]

    async def scenario():
        first, second, third = (_worker(workers) for _ in range(3))
        for worker in (first, second, third):
            _napper(worker.app)
        await _lose(first, source, monkeypatch, _turn(first, "napper"))
        await asyncio.sleep(1)
        wake = await asleep(first)
        said, save = [], third.app._session_recovery.save_owed_files

        async def deliver(worker):
            return await session_wakes.deliver_session_wake(
                worker.app, session_id=worker.session_id, wake_id=wake
            )

        async def late(session, **options):
            """Another delivery is through before this one gets to save the files."""
            if not said:
                said.append(await deliver(second))
            return await save(session, **options)

        monkeypatch.setattr(third.app._session_recovery, "save_owed_files", late)
        answer = await deliver(third)
        assert [*said, answer] == [
            session_wakes.SessionWakeOutcome.CONTINUED,
            session_wakes.SessionWakeOutcome.ALREADY_DELIVERED,
        ]
        assert await asleep(third) != wake
        assert _files(third)["draft.txt"] == "of the paused turn"
        for worker in (first, second, third):
            await worker.close()

    asyncio.run(asyncio.wait_for(scenario(), 100))


def _made(root, session_id, asks):
    return _worker(lambda: Worker(str(root / "sessions.sqlite"), root, session_id), asks)


def _relocate_target_proof(value, new_digest: str, dev: int, ino: int) -> bool:
    changed = False
    if isinstance(value, dict):
        proof = value.get("target_proof")
        if isinstance(proof, dict) and proof.get("version") == 1:
            proof["resource_key_digest"] = new_digest
            local = proof.get("local")
            if isinstance(local, dict):
                local["dev"] = dev
                local["ino"] = ino
            changed = True
        for child in value.values():
            if _relocate_target_proof(child, new_digest, dev, ino):
                changed = True
    elif isinstance(value, list):
        for child in value:
            if _relocate_target_proof(child, new_digest, dev, ino):
                changed = True
    return changed


def _copy(root, target):
    import json

    from cayu.environments._sync_target_proof import resource_key_digest
    from cayu.workspaces import LocalWorkspace

    target.mkdir()
    for name in ("source", "target"):
        shutil.copytree(root / name, target / name)
    relocated = target / "target"
    info = os.stat(relocated, follow_symlinks=False)
    new_digest = resource_key_digest(LocalWorkspace(relocated, workspace_id="target").resource_key)
    with (
        contextlib.closing(sqlite3.connect(root / "sessions.sqlite")) as source,
        contextlib.closing(sqlite3.connect(target / "sessions.sqlite")) as copied,
    ):
        source.backup(copied)
        for table, column, key_cols in (
            ("cayu_checkpoints", "state_json", ("session_id",)),
            ("cayu_session_operations", "record_json", ("session_id", "idempotency_key")),
        ):
            cols = ", ".join((*key_cols, column))
            rows = copied.execute(f"SELECT {cols} FROM {table}").fetchall()
            for row in rows:
                raw = row[-1]
                if not raw or "target_proof" not in raw:
                    continue
                payload = json.loads(raw)
                if _relocate_target_proof(payload, new_digest, info.st_dev, info.st_ino):
                    where = " AND ".join(f"{col} = ?" for col in key_cols)
                    copied.execute(
                        f"UPDATE {table} SET {column} = ? WHERE {where}",
                        (json.dumps(payload), *row[:-1]),
                    )
        copied.commit()


@contextlib.contextmanager
def _refusing(store, at, after=None):
    """Refuse the ``at``-th call of ``store``. Yields the names of the calls until then."""

    calls = []

    def wrap(name, original):
        async def call(self, *args, **kwargs):
            if self is not store or (at is not None and len(calls) >= at):
                return await original(self, *args, **kwargs)
            calls.append(name)
            if len(calls) == at:
                raise ConnectionError("The store does not answer.")
            answer = await original(self, *args, **kwargs)
            if after is not None:
                await after(len(calls))
            return answer

        return call

    with pytest.MonkeyPatch.context() as patch:
        for name, member in inspect.getmembers(SQLiteSessionStore, inspect.iscoroutinefunction):
            if not name.startswith("_") and name != "close":
                patch.setattr(SQLiteSessionStore, name, wrap(name, member))
        yield calls


async def _ready(worker, asks):
    """The caller's request, made before the store begins to fail. ``None``: nothing is open."""

    checkpoint = await worker.store.load_checkpoint(worker.session_id)
    if asks == "wake":
        wake = checkpoint.get("pending_wake")
        pending = wake["continuation"] if wake else checkpoint.get("pending_user_input")
        if pending is None:
            return None
        return lambda: session_wakes.deliver_session_wake(
            worker.app, session_id=worker.session_id, wake_id=pending["input_id"]
        )
    found = await worker.store.query_pending_actions(
        PendingActionQuery(session_id=worker.session_id)
    )
    if not found.actions:
        return None
    [waiting] = found.actions
    if asks == "answer":
        stream = lambda: worker.app.resolve_user_input(  # noqa: E731
            UserInputResponse(session_id=worker.session_id, input_id=waiting.input_id, answer="A")
        )
    else:
        stream = lambda: worker.app.resolve_tool_approval(  # noqa: E731
            ToolApprovalRequest(
                session_id=worker.session_id,
                approval_id=waiting.approval_id,
                tool_round_id=waiting.round_id,
                tool_call_id=waiting.tool_call_id,
                decision=ToolApprovalDecision(asks),
            )
        )

    async def send():
        return [event.type async for event in stream()]

    return send


async def _said(call):
    try:
        return str(await asyncio.wait_for(call, 60))[-120:]
    except Exception as error:
        return f"{type(error).__name__}: {str(error)[:200]}"


async def _after_the_claim(worker):
    """Move the clock of ``worker`` past the claim that a lost recovery couldn't give back."""

    checkpoint = await worker.store.load_checkpoint(worker.session_id)
    claim = checkpoint.get("incomplete_session_recovery_claim")
    if claim is not None:
        wait = datetime.fromisoformat(claim["claim_expires_at"]) - datetime.now(UTC)
        wait = max(wait, timedelta())
        worker.store._ownership_clock = lambda: datetime.now(UTC) + wait + timedelta(seconds=1)


async def _state(worker):
    status, _, checkpoint, _ = await stored(worker)
    keys = [key for key in checkpoint if key.startswith("pending_")]
    return status, keys


@only_sqlite
@pytest.mark.parametrize("asks", ["approve", "answer", "wake"])
def test_no_failure_of_the_store_loses_the_files_or_the_decision(
    workers, source, monkeypatch, tmp_path, asks
):
    async def scenario():
        first = _worker(workers, asks)
        await _lose(
            first, source, monkeypatch, _turn(first, "sleeper") if asks == "wake" else pause(first)
        )
        session_id = first.session_id
        if asks == "wake":
            await asyncio.sleep(1)
        settled = []

        async def look(at):
            fields = await load_fields(whole.store, [session_id], [MARKER])
            if not settled and not fields.get(session_id, {}).get(MARKER):
                settled.append(at)

        load_fields = SQLiteSessionStore.load_checkpoint_fields
        _copy(tmp_path, tmp_path / "walk-0")
        whole = _made(tmp_path / "walk-0", session_id, asks)
        send = await _ready(whole, asks)
        with _refusing(whole.store, None, look) as calls:
            await send()
        assert _files(whole)["draft.txt"] == "of the paused turn"
        await whole.close()
        # Up to the calls that open the new run, which are main's own business afterwards.
        last, wrong = min(settled[0] + 10, len(calls)), []
        for at in range(1, last + 1, WALK or 9):
            root = tmp_path / f"walk-{at}"
            _copy(tmp_path, root)
            monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
            worker = _made(root, session_id, asks)
            send = await _ready(worker, asks)
            with _refusing(worker.store, at) as calls:
                said = await _said(send())
            name = "draft.txt"
            kept = any((root / place / name).exists() for place in ("source", "target"))
            then = await _state(worker)
            await worker.lose_lease()
            await worker.app.aclose(timeout_s=1)
            await worker.store.close()
            monkeypatch.setattr(bindings, "_SYNC_RESOURCE_OWNERS", {})
            follow, steps = _made(root, session_id, asks), []
            await _after_the_claim(follow)
            for _ in range(8):
                if (await _state(follow))[0] is SessionStatus.COMPLETED:
                    break
                again = await _ready(follow, asks)
                steps.append(await _said(again() if again else _recover(follow)))
                await asyncio.sleep(0.5)
            end = await _state(follow)
            files = _files(follow)
            if not (kept and name in files and end[0] is SessionStatus.COMPLETED):
                wrong.append((at, calls[-1], said, then, kept, end, sorted(files), steps))
            if WALK:
                print(
                    "WALK", asks, f"{at}/{last}", calls[-1], said, then, end, wrong[-1:], flush=True
                )
            await follow.close()
            shutil.rmtree(root)
        assert not wrong, wrong
        await first.close()

    asyncio.run(scenario())

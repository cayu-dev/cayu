"""create_task_unless_active: a key holds one unfinished task, and any end frees it."""

from __future__ import annotations

import asyncio
import sqlite3
import subprocess
import sys
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from tests.core.task_invocation_fixtures import task_backed_session_invocation
from tests.lost_worker_lease import LOST_WORKER_LEASE_SECONDS, expire_lost_worker_lease

from cayu._resource_access_errors import ResourceAccessDenied
from cayu.applications import CayuApp
from cayu.sessions._access_rules import SessionAccessRule, SessionAccessScope, SessionAccessSelector
from cayu.storage import PostgresTaskStore
from cayu.storage.migrations import SchemaMode
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import (
    AbandonedTaskRestartRequest,
    TaskCreate,
    TaskRetryPolicy,
    TaskSchedulePolicy,
    create_task_once,
    create_task_unless_active,
    retry_lost_task_attempt,
)
from cayu.tasks._active_keys import active_key_row, key_holder
from cayu.tasks.abandoned import reconcile_abandoned_tasks
from cayu.tasks.access import ScopedTaskAccess
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tasks.queries import TaskQuery
from cayu.tasks.records import Task, TaskClaimLost, TaskStatus
from cayu.tasks.retry import TaskRetryAttemptDisposition, TaskRetrySettlementRequest
from cayu.tasks.retry_budgets import TaskEventAlreadyCompleted, TaskRetryBudget, TaskRetryKeyState
from cayu.tasks.store import TaskStore

CHECK = TaskCreate(type="check", input={"asked": "now"})
KEY = "check-now"

OpenStore = Callable[[], TaskStore]
Body = Callable[[OpenStore], Awaitable[None]]


@pytest.fixture(params=["memory", "sqlite", "postgres"])
def run(request: pytest.FixtureRequest, tmp_path: Path) -> Callable[[Body], None]:
    """Run a body with a function that opens the store, again for another connection to it."""

    memory = InMemoryTaskStore()
    dsn = request.getfixturevalue("postgres_test_dsn") if request.param == "postgres" else ""

    def run_body(body: Body) -> None:
        async def scenario() -> None:
            opened: list[SQLiteTaskStore | PostgresTaskStore] = []

            def open_store() -> TaskStore:
                if request.param == "memory":
                    return memory
                opened.append(
                    SQLiteTaskStore(tmp_path / "tasks.db")
                    if request.param == "sqlite"
                    else PostgresTaskStore(dsn, schema_mode=SchemaMode.MIGRATE)
                )
                return opened[-1]

            try:
                await body(open_store)
            finally:
                for store in opened:
                    await store.close()

        asyncio.run(scenario())

    return run_body


async def _claim(store: TaskStore, *, lease_seconds: int = 300) -> Task:
    claimed = await store.claim_task("worker", TaskQuery(type="check"), lease_seconds=lease_seconds)
    assert claimed is not None
    return claimed


async def _complete(store: TaskStore) -> Task:
    claimed = await _claim(store)
    return await store.complete_task(
        claimed.id, {}, worker_id="worker", claim_generation=claimed.claim_generation
    )


async def _fail(store: TaskStore) -> Task:
    claimed = await _claim(store)
    return await store.fail_task(
        claimed.id,
        {"message": "failed"},
        worker_id="worker",
        claim_generation=claimed.claim_generation,
    )


async def _cancel(store: TaskStore) -> Task:
    active = await store.load_active_task(KEY)
    assert active is not None
    return await store.cancel_task(active.id)


def test_a_key_holds_one_task_until_it_ends_however_it_ends(run) -> None:
    async def body(open_store: OpenStore) -> None:
        store = open_store()
        assert await store.load_active_task(KEY) is None
        made = []
        for finish in (_complete, _fail, _cancel):
            first = await create_task_unless_active(store, CHECK, key=KEY)
            assert first.created
            again = await create_task_unless_active(store, CHECK, key=KEY)
            assert (again.created, again.task) == (False, first.task)
            assert (await finish(store)).id == first.task.id
            assert await store.load_active_task(KEY) is None
            made.append(first.task.id)
        last = await create_task_unless_active(store, CHECK, key=KEY)
        assert last.created and len({*made, last.task.id}) == 4
        assert (await create_task_unless_active(store, CHECK, key="another")).created

    run(body)


def test_racing_callers_make_one_task_each_time_the_key_is_free(run) -> None:
    async def body(open_store: OpenStore) -> None:
        stores = [open_store() for _ in range(4)]
        ids = set()
        for _ in range(5):
            answers = await asyncio.gather(
                *(create_task_unless_active(store, CHECK, key=KEY) for store in stores * 2)
            )
            assert sum(answer.created for answer in answers) == 1
            [task_id] = {answer.task.id for answer in answers}
            ids.add(task_id)
            await _complete(stores[0])
        assert len(ids) == 5

    run(body)


def test_the_store_decides_for_a_caller_that_read_the_key_too_early(run, monkeypatch) -> None:
    async def body(open_store: OpenStore) -> None:
        store = open_store()
        first = await create_task_unless_active(store, CHECK, key=KEY)

        async def nothing_yet(key: str) -> None:
            return None

        monkeypatch.setattr(store, "load_active_task", nothing_yet)
        late = await create_task_unless_active(store, CHECK, key=KEY)
        assert (late.created, late.task) == (False, first.task)
        assert len(await store.list_tasks(TaskQuery(type="check"))) == 1

    run(body)


_CALLER = """
import asyncio, sys
from cayu.storage import PostgresTaskStore
from cayu.storage.sqlite import SQLiteTaskStore
from cayu.tasks import TaskCreate, create_task_unless_active

async def main(kind, where):
    store = SQLiteTaskStore(where) if kind == "sqlite" else PostgresTaskStore(where)
    await store.load_active_task("warm-up")
    print("ready", flush=True)
    sys.stdin.readline()
    for number in range(25):
        answer = await create_task_unless_active(store, TaskCreate(type="check"), key=f"k{number}")
        print(answer.task.id, int(answer.created), flush=True)
    await store.close()

asyncio.run(main(*sys.argv[1:]))
"""


@pytest.mark.parametrize("kind", ["sqlite", "postgres"])
def test_two_processes_make_one_task_per_key(kind, request, tmp_path: Path) -> None:
    if kind == "sqlite":
        where = str(tmp_path / "tasks.db")
        store: SQLiteTaskStore | PostgresTaskStore = SQLiteTaskStore(where)
    else:
        where = request.getfixturevalue("postgres_test_dsn")
        store = PostgresTaskStore(where, schema_mode=SchemaMode.MIGRATE)

    async def prepare() -> None:
        await store.load_active_task(KEY)
        await store.close()

    asyncio.run(prepare())
    callers = [
        subprocess.Popen(
            [sys.executable, "-c", _CALLER, kind, where],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
        )
        for _ in range(2)
    ]
    try:
        for caller in callers:
            assert caller.stdout is not None
            assert caller.stdout.readline() == "ready\n"
        for caller in callers:
            assert caller.stdin is not None
            caller.stdin.write("go\n")
            caller.stdin.flush()
        answers = [caller.communicate(timeout=120)[0].split() for caller in callers]
    finally:
        for caller in callers:
            if caller.poll() is None:
                caller.kill()
                caller.wait()
    assert [caller.returncode for caller in callers] == [0, 0]
    one, two = answers
    assert one[::2] == two[::2] and len(set(one[::2])) == 25
    assert all(
        {mine, theirs} == {"0", "1"} for mine, theirs in zip(one[1::2], two[1::2], strict=True)
    )


async def _settle(store: TaskStore, disposition: TaskRetryAttemptDisposition) -> Task | None:
    claimed = await _claim(store)
    assert claimed.retry_series is not None
    settled = await store.settle_task_retry_attempt(
        TaskRetrySettlementRequest(
            task_id=claimed.id,
            worker_id="worker",
            claim_generation=claimed.claim_generation,
            lease_expires_at=claimed.lease_expires_at,
            causal_budget_id=claimed.retry_series.causal_budget_id,
            idempotency_key=f"settle-{claimed.id}",
            disposition=disposition,
            error={"message": "failed"},
        )
    )
    return settled.successor


@pytest.mark.parametrize("child", [False, True])
def test_the_key_passes_to_each_retry_of_a_retry_policy(run, child: bool) -> None:
    async def body(open_store: OpenStore) -> None:
        store = open_store()
        parent = await store.create_task(TaskCreate(type="parent")) if child else None
        request = RETRIED.model_copy(
            update={"parent_task_id": None if parent is None else parent.id}
        )
        first = await create_task_unless_active(store, request, key=KEY)
        second = await _settle(store, TaskRetryAttemptDisposition.RETRYABLE_FAILURE)
        assert second is not None and second.id != first.task.id
        failed = await store.load_task(first.task.id)
        assert failed is not None and failed.status is TaskStatus.FAILED
        held = await create_task_unless_active(store, request, key=KEY)
        assert (held.created, held.task.id) == (False, second.id)
        assert await _settle(store, TaskRetryAttemptDisposition.RETRYABLE_FAILURE) is None
        assert (await create_task_unless_active(store, request, key=KEY)).created

    run(body)


async def _started(store: TaskStore, *, lease_seconds: int = 300) -> Task:
    claimed = await _claim(store, lease_seconds=lease_seconds)
    return await store.mark_claimed_task_execution_started(
        claimed.id, "worker", claimed.lease_expires_at, claim_generation=claimed.claim_generation
    )


async def _fenced(store: TaskStore) -> Task:
    """A started task whose worker was lost, after the store noticed."""

    started = await _started(store, lease_seconds=LOST_WORKER_LEASE_SECONDS)
    await expire_lost_worker_lease(store, started.id)
    await store.reclaim_expired(query=TaskQuery(type="check"))
    fenced = await store.load_task(started.id)
    assert fenced is not None and fenced.status in {TaskStatus.CLAIMED, TaskStatus.RUNNING}
    return fenced


async def _restarted(store: TaskStore) -> None:
    fenced = await _fenced(store)
    assert fenced.lease_expires_at is not None
    await store.restart_abandoned_task(
        AbandonedTaskRestartRequest(
            task_id=fenced.id,
            original_worker_id="worker",
            original_lease_expires_at=fenced.lease_expires_at,
            validator_id="test",
            validator_version="1",
            evidence_id="the-worker-is-gone",
            max_restarts=1,
        )
    )


async def _settled_after_loss(store: TaskStore) -> None:
    await _fenced(store)
    settled = await reconcile_abandoned_tasks(
        store, live_worker_ids=(), validator_id="test", validator_version="1"
    )
    assert [task.status for task in settled] == [TaskStatus.CANCELLED]


async def _lapsed(store: TaskStore, *, started: bool = False, cancel: bool = False) -> None:
    claimed = await (_started if started else _claim)(
        store, lease_seconds=LOST_WORKER_LEASE_SECONDS
    )
    if cancel:
        await store.cancel_task(claimed.id)
    await expire_lost_worker_lease(store, claimed.id)


async def _reclaimed(store: TaskStore) -> None:
    await _lapsed(store)
    [released] = await store.reclaim_expired(query=TaskQuery(type="check"))
    assert released.status is TaskStatus.PENDING


async def _asked_to_cancel(store: TaskStore) -> None:
    started = await _started(store)
    asked = await store.cancel_task(started.id)
    assert asked.status is not TaskStatus.CANCELLED


async def _active_id(store: TaskStore) -> str:
    active = await store.load_active_task(KEY)
    assert active is not None
    return active.id


async def _attached(store: TaskStore) -> str:
    task_id = await _active_id(store)
    binding = await task_backed_session_invocation(store, task_id, "session-1")
    await store.start_task(task_id, session_id=binding.id, session_invocation=binding)
    return task_id


async def _deleted_with_its_session(store: TaskStore) -> str:
    task_id = await _attached(store)
    # Only a task that ended can go, so the key's event has always recorded its end by then.
    with pytest.raises(ValueError, match="quiescent terminal"):
        await store.delete_session_tasks("session-1", task_ids=(task_id,), policy=None)
    assert await _active_id(store) == task_id
    await store.complete_task(task_id, {})
    await store.delete_session_tasks("session-1", task_ids=(task_id,), policy=None)
    return task_id


async def _id_reused(store: TaskStore) -> None:
    task_id = await _deleted_with_its_session(store)
    unrelated = await store.create_task(TaskCreate(type="unrelated", task_id=task_id))
    assert unrelated.status is TaskStatus.PENDING


async def _deleted(store: TaskStore, *, allow_repeat: bool) -> None:
    done = await _complete(store)
    app = CayuApp(task_store=store, enable_logging=False)
    assert await app.delete_task(done.id, allow_repeat=allow_repeat) == (done.id,)


async def _lost_attempt_retried(store: TaskStore) -> None:
    settled = await retry_lost_task_attempt(
        store, await _fenced(store), validator_id="test", validator_version="1", evidence_id="gone"
    )
    assert settled.successor is not None


async def _retries_deleted(store: TaskStore) -> None:
    await _settle(store, TaskRetryAttemptDisposition.RETRYABLE_FAILURE)
    second = await _active_id(store)
    await store.cancel_task(second)
    app = CayuApp(task_store=store, enable_logging=False)
    assert len(await app.delete_task(second)) == 2


RETRIED = CHECK.model_copy(
    update={"retry_policy": TaskRetryPolicy(max_attempts=2, initial_backoff_seconds=0.0)}
)
RESTARTABLE = CHECK.model_copy(update={"restartable": True})
LATER = CHECK.model_copy(update={"available_at": datetime.now(UTC) + timedelta(days=1)})

# What became of the key's task, the request it was made with, and the status in which it
# (or its next attempt) still holds the key; None when the key is free. The guide has the
# same table in words.
STATES: dict[str, tuple[TaskCreate, Callable[[TaskStore], Awaitable[object]], str | None]] = {
    "pending": (CHECK, _active_id, "pending"),
    "scheduled-for-later": (LATER, _active_id, "pending"),
    "claimed-live-lease": (CHECK, _claim, "claimed"),
    "claimed-lapsed-lease": (CHECK, _lapsed, "claimed"),
    "claim-given-back": (CHECK, _reclaimed, "pending"),
    "started-live-lease": (CHECK, _started, "claimed"),
    "started-lapsed-lease": (CHECK, lambda store: _lapsed(store, started=True), "claimed"),
    "worker-lost": (CHECK, _fenced, "claimed"),
    "restarted-after-loss": (RESTARTABLE, _restarted, "pending"),
    "settled-after-loss": (CHECK, _settled_after_loss, None),
    "running-in-a-session": (CHECK, _attached, "running"),
    "cancel-requested-live-lease": (CHECK, _asked_to_cancel, "claimed"),
    "cancel-requested-lapsed-lease": (
        CHECK,
        lambda store: _lapsed(store, started=True, cancel=True),
        "claimed",
    ),
    "paused": (CHECK, lambda store: _hold(store, store.pause_task), "paused"),
    "blocked": (CHECK, lambda store: _hold(store, store.block_task), "blocked"),
    "needs-attention": (
        CHECK,
        lambda store: _hold(store, store.mark_task_needs_attention),
        "needs_attention",
    ),
    "resumed": (CHECK, lambda store: _resumed(store), "pending"),
    "completed": (CHECK, _complete, None),
    "failed": (CHECK, _fail, None),
    "cancelled": (CHECK, _cancel, None),
    "failed-next-attempt-queued": (
        RETRIED,
        lambda store: _settle(store, TaskRetryAttemptDisposition.RETRYABLE_FAILURE),
        "pending",
    ),
    "lost-attempt-retried": (RETRIED, _lost_attempt_retried, "pending"),
    "every-attempt-deleted": (RETRIED, _retries_deleted, None),
    "deleted": (CHECK, lambda store: _deleted(store, allow_repeat=False), None),
    "deleted-repeat-allowed": (CHECK, lambda store: _deleted(store, allow_repeat=True), None),
    "deleted-with-its-session": (CHECK, _deleted_with_its_session, None),
    "deleted-with-its-session-id-reused": (CHECK, _id_reused, None),
}


async def _hold(store: TaskStore, hold: Callable[[str], Awaitable[Task]]) -> None:
    await hold(await _active_id(store))


async def _resumed(store: TaskStore) -> None:
    task_id = await _active_id(store)
    await store.pause_task(task_id)
    await store.resume_task(task_id)


@pytest.mark.parametrize("state", STATES)
def test_what_each_state_of_the_keys_task_means_for_the_next_call(run, state: str) -> None:
    request, reach, holds = STATES[state]

    async def body(open_store: OpenStore) -> None:
        store = open_store()
        first = await create_task_unless_active(store, request, key=KEY)
        await reach(store)
        held = await store.load_active_task(KEY)
        again = await create_task_unless_active(store, CHECK, key=KEY)
        if holds is None:
            assert held is None
            assert again.created and again.task.id != first.task.id
            return
        assert not again.created and again.task == held
        assert held is not None and held.status == holds
        if request is not RETRIED:
            assert held.id == first.task.id

    run(body)


def _unsettled(event_key: str, task_id: str) -> TaskRetryKeyState:
    now = datetime.now(UTC)
    return TaskRetryKeyState(
        retry_key=event_key,
        attempts=1,
        budget=TaskRetryBudget(),
        first_attempt_at=now,
        latest_attempt_at=now,
        latest_task_id=task_id,
    )


def test_every_status_either_holds_the_key_or_frees_it() -> None:
    frees = {"completed", "failed", "cancelled", "dependency_skipped"}
    # The last two belong to task graphs, whose tasks take no key.
    reached = {status for _, _, status in STATES.values() if status is not None}
    holds = reached | {"waiting_dependencies", "waiting_group"}
    # A new status has to be put on one side here and in the guide's table.
    assert frees | holds == set(TaskStatus) and not frees & holds
    task = asyncio.run(InMemoryTaskStore().create_task(CHECK))
    assert task.invocation.event_retry_key is not None
    event = _unsettled(task.invocation.event_retry_key, task.id)
    for status in TaskStatus:
        held = key_holder(KEY, event, task.model_copy(update={"status": status}))
        assert (held is not None) == (status in holds), status


def test_a_missing_record_alone_never_frees_a_key() -> None:
    # An unrelated task under the same ID counts as a missing one.
    unrelated = asyncio.run(
        InMemoryTaskStore().create_task(TaskCreate(type="unrelated", task_id="gone"))
    )
    unsettled = _unsettled("event", "gone")
    settled = unsettled.model_copy(update={"settled_attempts": 1})
    for task in (None, unrelated):
        for event in (None, unsettled):
            with pytest.raises(RuntimeError, match="whose retry_key is ' active:check-now'"):
                key_holder(KEY, event, task)
        assert key_holder(KEY, settled, task) is None


def test_no_retry_key_reaches_the_row_of_a_key(run) -> None:
    async def body(open_store: OpenStore) -> None:
        store = open_store()
        first = await create_task_unless_active(store, CHECK, key=KEY)
        row = active_key_row(KEY)
        with pytest.raises(ValueError, match="retry_key"):
            TaskCreate(type="check", retry_key=row)
        for read in (
            store.load_task_retry_key,
            store.refresh_task_retry_key,
            store.task_event_remaining_seconds,
        ):
            with pytest.raises(ValueError, match="retry_key"):
                await read(row)
        # The nearest name a caller can use is another key, and dropping it keeps this one.
        near = await create_task_once(
            store, TaskCreate(type="near", input={}, retry_key=row.strip())
        )
        assert near.created and near.task is not None
        await store.cancel_task(near.task.id)
        app = CayuApp(task_store=store, enable_logging=False)
        await app.delete_task(near.task.id, allow_repeat=True)
        assert await store.expired_task_event_ids() == []
        assert await store.load_active_task(KEY) == first.task

    run(body)


def test_a_call_that_finds_an_active_task_takes_no_write_lock(tmp_path: Path) -> None:
    async def scenario() -> None:
        path = tmp_path / "tasks.db"
        store = SQLiteTaskStore(path)
        writer = sqlite3.connect(path, isolation_level=None)
        try:
            first = await create_task_unless_active(store, CHECK, key=KEY)
            writer.execute("BEGIN IMMEDIATE")
            again = await create_task_unless_active(store, CHECK, key=KEY)
            assert (again.created, again.task) == (False, first.task)
            writer.execute("ROLLBACK")
        finally:
            writer.close()
            await store.close()

    asyncio.run(scenario())


def test_a_finished_task_cannot_take_its_key_back(run) -> None:
    async def body(open_store: OpenStore) -> None:
        store = open_store()
        first = await create_task_unless_active(store, RESTARTABLE, key=KEY)
        done = await _fail(store)
        newer = await create_task_unless_active(store, CHECK, key=KEY)
        for revive in (
            store.resume_task(done.id),
            store.start_task(done.id),
            store.pause_task(done.id),
            store.restart_task(done.id, "worker", claim_generation=done.claim_generation),
        ):
            with pytest.raises((ValueError, TaskClaimLost)):
                await revive
        assert await store.load_task(first.task.id) == done
        assert await store.load_active_task(KEY) == newer.task

        # Deleting the older task leaves the newer one its key.
        app = CayuApp(task_store=store, enable_logging=False)
        await app.delete_task(done.id, allow_repeat=True)
        assert await store.load_active_task(KEY) == newer.task

    run(body)


@pytest.mark.parametrize("kind", ["sqlite", "postgres"])
def test_a_creation_that_stops_halfway_leaves_nothing(
    kind, request, tmp_path: Path, monkeypatch
) -> None:
    from cayu.storage import tasks_postgres, tasks_sqlite

    module = tasks_sqlite if kind == "sqlite" else tasks_postgres

    def stop(task: Task) -> str:
        raise ConnectionError("lost between the task and its key")

    async def scenario() -> None:
        store = (
            SQLiteTaskStore(tmp_path / "tasks.db")
            if kind == "sqlite"
            else PostgresTaskStore(
                request.getfixturevalue("postgres_test_dsn"), schema_mode=SchemaMode.MIGRATE
            )
        )
        try:
            with monkeypatch.context() as patch:
                patch.setattr(module, "active_key_pointer", stop)
                with pytest.raises(ConnectionError):
                    await create_task_unless_active(store, CHECK, key=KEY)
            assert await store.list_tasks(TaskQuery(type="check")) == []
            assert (await create_task_unless_active(store, CHECK, key=KEY)).created
        finally:
            await store.close()

    asyncio.run(scenario())


def test_a_caller_that_lost_the_answer_finds_its_task_again(run, monkeypatch) -> None:
    async def body(open_store: OpenStore) -> None:
        store = open_store()
        create, made = store.create_task, []

        async def lose_the_answer(request: TaskCreate) -> Task:
            made.append(await create(request))
            raise ConnectionError("the answer was lost")

        with monkeypatch.context() as patch:
            patch.setattr(store, "create_task", lose_the_answer)
            with pytest.raises(ConnectionError):
                await create_task_unless_active(store, CHECK, key=KEY)
        again = await create_task_unless_active(store, CHECK, key=KEY)
        assert (again.created, [again.task]) == (False, made)

    run(body)


def test_another_type_or_input_under_the_key_gets_the_active_task_unchanged(run) -> None:
    async def body(open_store: OpenStore) -> None:
        store = open_store()
        first = await create_task_unless_active(store, CHECK, key=KEY)
        other = TaskCreate(type="report", input={"day": 1}, title="Report")
        answer = await create_task_unless_active(store, other, key=KEY)
        assert (answer.created, answer.task) == (False, first.task)
        assert await store.list_tasks(TaskQuery(type="report")) == []
        await _complete(store)
        assert (await create_task_unless_active(store, other, key=KEY)).task.type == "report"

    run(body)


def test_the_key_and_a_retry_key_of_the_same_name_are_two_keys(run) -> None:
    async def body(open_store: OpenStore) -> None:
        store = open_store()
        keyed = CHECK.model_copy(update={"retry_key": KEY})
        once = await create_task_once(store, keyed)
        active = await create_task_unless_active(store, CHECK, key=KEY)
        assert once.created and active.created
        assert not (await create_task_once(store, keyed)).created
        await _complete(store)
        await _complete(store)
        assert not (await create_task_once(store, keyed)).created
        assert (await create_task_unless_active(store, CHECK, key=KEY)).created

    run(body)


def test_an_event_id_in_the_input_does_not_keep_the_key(run) -> None:
    async def body(open_store: OpenStore) -> None:
        store = open_store()
        request = TaskCreate(type="check", input={"event_id": "delivery-1"})
        for _ in range(4):  # Past the three attempts an event gets by default.
            assert (await create_task_unless_active(store, request, key=KEY)).created
            await _complete(store)
        await store.create_task(request)
        await _complete(store)
        with pytest.raises(TaskEventAlreadyCompleted):
            await store.create_task(request)

    run(body)


def test_a_task_id_must_be_new_and_other_identities_are_refused(run) -> None:
    async def body(open_store: OpenStore) -> None:
        store = open_store()
        named = CHECK.model_copy(update={"task_id": "check-1"})
        assert (await create_task_unless_active(store, named, key=KEY)).task.id == "check-1"
        assert not (await create_task_unless_active(store, named, key=KEY)).created
        await _complete(store)
        with pytest.raises(ValueError, match="already exists"):
            await create_task_unless_active(store, named, key=KEY)
        # The refused request left the key free.
        assert (await create_task_unless_active(store, CHECK, key=KEY)).created
        scheduled = TaskCreate(
            type="check",
            task_id="check-2",
            available_at=datetime.now(UTC),
            schedule_policy=TaskSchedulePolicy(),
        )
        for request, name in (
            (scheduled, "schedule_policy"),
            (TaskCreate(type="check", retry_key="k"), "retry_key"),
            (TaskCreate(type="check", event_id="e"), "event_id"),
            (TaskCreate(type="check", session_id="s"), "session_id"),
        ):
            with pytest.raises(ValueError, match=f"with {name} set"):
                await create_task_unless_active(store, request, key="other")
        for wrong in ("", " check", "k" * 257):
            with pytest.raises(ValueError, match="key"):
                await create_task_unless_active(store, CHECK, key=wrong)

    run(body)


def test_a_caller_bound_to_one_resource_cannot_choose_a_store_wide_key() -> None:
    async def scenario() -> None:
        store = InMemoryTaskStore()
        rule = SessionAccessRule(
            selectors=(SessionAccessSelector(key="tenant", values=("alice",)),)
        )
        scope = SessionAccessScope(read=(rule,), create=(rule,), modify=(rule,))

        async def resolve() -> SessionAccessScope:
            return scope

        access = ScopedTaskAccess(store, admitted=scope, resolve=resolve)
        request = CHECK.model_copy()
        request._active_key = KEY
        with pytest.raises(ResourceAccessDenied):
            await access.create(request, labels={"tenant": "alice"})
        assert await store.load_active_task(KEY) is None

    asyncio.run(scenario())

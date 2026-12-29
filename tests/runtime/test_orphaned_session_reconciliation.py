"""Sessions a lost worker left ``running`` are reconciled, and can be closed.

A Cayu Cloud Agent registers a per-run environment only in the worker process
that runs the session. When a deploy replaces that worker mid-run, the session
stays ``running``: no later process registers its environment, so ordinary
recovery can't take it over, and nothing else ends it. Once its owner is
provably gone (its execution lease lapsed or its process died, or its task
finished), the runtime reconciles it and ``cayu session close`` closes it,
without the environment. A live owner, an unfinished task and recent activity
still keep it.

A run that stopped inside an assistant model call is ended the same way: the
model call is abandoned with the run, with an unknown outcome when it had
reached its provider, and its budget reservations are charged at their reserved
amount. Those tests run on SQLite and PostgreSQL; an in-memory store can't
outlive the worker that crashes.
"""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from uuid import uuid4

import pytest
from tests.lost_worker_lease import end_recovery_claim_soon

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient
from tests.runtime.runtime_budget_support import fake_budget_limit
from tests.runtime.runtime_environment_support import RecordingEnvironmentFactory
from tests.runtime.runtime_provider_support import VersionedFakeProvider
from tests.server.test_server_inbox import _as, _authenticate, _items

from cayu import (
    AgentSpec,
    CayuApp,
    Event,
    EventType,
    Message,
    RunRequest,
    SessionStatus,
    Tool,
    ToolEffect,
    ToolSpec,
)
from cayu.budgets.base import BudgetLimit, BudgetPolicy, BudgetReservation
from cayu.environments import Environment, EnvironmentSpec
from cayu.environments.factory import EnvironmentAllocationScope
from cayu.providers.base import ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.server import ServerConfig, ServerLifecycleConfig, create_server
from cayu.sessions import IncompleteSessionRecoveryAction
from cayu.sessions._model_completion_publication import ModelCompletionStageDisposition
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionIdentity, SessionStatusConflict
from cayu.sessions.requests import InterruptSessionRequest
from cayu.storage import SQLiteSessionStore, open_application_stores
from cayu.tasks import TaskCreate
from cayu.tasks.memory import InMemoryTaskStore
from cayu.tools.policy import ToolPolicy, ToolPolicyDecision, ToolPolicyResult

_ENVIRONMENT = "run-1-slot-1"


# Identities that hold across processes, so a process with the environment may
# continue the session under the profile the worker started it with.
_TOOL = ToolSpec(
    name="record",
    effect=ToolEffect.EXTERNAL,
    execution_profile_identity=ExecutionProfileBehaviorIdentity(
        name="tests:orphan-record", behavior_version="1", implementation_version="1"
    ),
)


class _Crashing(Tool):
    """An external call the worker died inside: its outcome is unknown."""

    spec = _TOOL

    async def run(self, ctx, args):
        os._exit(137)


class _Blocking(Tool):
    spec = _TOOL

    def __init__(self) -> None:
        self.started = asyncio.Event()
        self.release = asyncio.Event()

    async def run(self, ctx, args):
        self.started.set()
        await self.release.wait()
        return "recorded"


class _Slot(RecordingEnvironmentFactory):
    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:orphan-slot", behavior_version="1", implementation_version="1"
        )


class _CrashingSlot(_Slot):
    """The worker died while it set up the session's sandbox."""

    async def create(self, request):
        os._exit(137)


class _CrashingProvider(VersionedFakeProvider):
    """The worker died while the model answered."""

    async def stream(self, request):
        os._exit(137)
        yield  # pragma: no cover


class _BlockingProvider(VersionedFakeProvider):
    """A live worker whose model call is still waiting on the provider."""

    started: asyncio.Event
    release: asyncio.Event

    async def stream(self, request):
        self.started.set()
        await self.release.wait()
        yield ModelStreamEvent.text_delta("done")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


def _budget() -> BudgetPolicy:
    # Each model call reserves its budget before it is dispatched.
    return BudgetPolicy(
        limits=(
            BudgetLimit(
                scope="app",
                max_estimated_cost=Decimal("10"),
                pricing=fake_budget_limit("10").pricing,
                reservation=BudgetReservation(max_input_tokens=1_000_000, max_output_tokens=0),
            ),
        )
    )


def _application(
    store,
    *,
    environment=None,
    tool: Tool | None = None,
    task_store=None,
    provider=None,
    budget_policy: BudgetPolicy | None = None,
):
    app = CayuApp(
        session_store=store,
        task_store=task_store,
        budget_policy=budget_policy,
        enable_logging=False,
    )
    app.register_provider(
        (provider or VersionedFakeProvider)(
            [
                ModelStreamEvent.tool_call(id="call-1", name="record", arguments={}),
                ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
            ]
        ),
        default=True,
    )
    app.register_agent(AgentSpec(name="scanner", model="fake-model"), tools=[tool or _Crashing()])
    if environment is not None:
        app.register_environment_factory(environment.environment.spec, environment)
    return app


def _slot(factory=_Slot):
    identity = ExecutionProfileBehaviorIdentity(
        name="tests:orphan-environment", behavior_version="1", implementation_version="1"
    )
    return factory(
        Environment(EnvironmentSpec(name=_ENVIRONMENT, execution_profile_identity=identity))
    )


def _request(session_id: str) -> RunRequest:
    return RunRequest(
        session_id=session_id,
        agent_name="scanner",
        environment_name=_ENVIRONMENT,
        messages=[Message.text("user", "go")],
    )


def _run_worker() -> None:
    """The scan's worker: it registers the run's environment and dies mid-session."""

    async def scenario() -> None:
        url = os.environ.get("CAYU_ORPHAN_TEST_DATABASE_URL")
        if url is None:
            store = SQLiteSessionStore(os.environ["CAYU_ORPHAN_TEST_STORE"])
        else:
            store = _stores(url, os.environ["CAYU_ORPHAN_TEST_STORE"]).session_store
        where = os.environ["CAYU_ORPHAN_TEST_CRASH"]
        if where == "prepared":
            # The worker died after it prepared the model call, before dispatching it.
            async def die(*args, **kwargs):
                os._exit(137)

            type(store).mark_model_completion_stage_dispatched = die
        app = _application(
            store,
            environment=_slot(_CrashingSlot if where == "setup" else _Slot),
            provider=_CrashingProvider if where == "model" else None,
            budget_policy=_budget() if url is not None else None,
        )
        async for _ in app.run(_request(os.environ["CAYU_ORPHAN_TEST_SESSION"])):
            pass
        raise AssertionError("The worker did not die inside the session.")

    asyncio.run(scenario())


def _run_abandoner() -> None:
    """A sweep without the environment that dies before it releases its recovery claim."""

    import cayu.runtime._recovery_ownership as recovery_ownership

    async def scenario() -> None:
        stores = _stores(
            os.environ["CAYU_ORPHAN_TEST_DATABASE_URL"], os.environ["CAYU_ORPHAN_TEST_STORE"]
        )
        app = _application(stores.session_store, budget_policy=_budget())

        async def die(*args, **kwargs):
            # The claim lapses soon after the process dies, as a real one does after minutes.
            await end_recovery_claim_soon(app, os.environ["CAYU_ORPHAN_TEST_SESSION"])
            os._exit(137)

        recovery_ownership.RecoveryOwnership.cleanup_claim = die
        await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
        raise AssertionError("The sweep did not die before releasing its claim.")

    asyncio.run(scenario())


def _orphan(
    path,
    session_id: str,
    *,
    crash: str = "tool",
    database_url: str | None = None,
    entry: str = "_run_worker",
    module: str = __name__,
) -> None:
    database = {} if database_url is None else {"CAYU_ORPHAN_TEST_DATABASE_URL": database_url}
    child = subprocess.run(
        [sys.executable, "-c", f"from {module} import {entry}; {entry}()"],
        env={
            **os.environ,
            # The worker imports what this process does.
            "PYTHONPATH": os.pathsep.join(path for path in sys.path if path),
            "CAYU_ORPHAN_TEST_STORE": str(path),
            "CAYU_ORPHAN_TEST_SESSION": session_id,
            "CAYU_ORPHAN_TEST_CRASH": crash,
            **database,
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert child.returncode == 137, (child.stdout, child.stderr)


async def _latest_interaction_event(store, session_id: str) -> EventType:
    [latest] = [
        event
        for event in await store.load_events(session_id)
        if event.type.value.startswith("interaction.")
    ][-1:]
    return latest.type


async def _failure(store, session_id: str) -> dict:
    session = await store.load(session_id)
    assert session.status is SessionStatus.FAILED
    [failed] = [
        event
        for event in await store.load_events(session_id)
        if event.type is EventType.SESSION_FAILED
    ]
    assert failed.payload["error_type"] == "SessionAbandoned"
    return failed.payload


@pytest.mark.parametrize("crash", ["tool", "setup"])
def test_reconciliation_ends_a_run_its_lost_worker_left_where_the_environment_isnt(
    tmp_path, crash
) -> None:
    path = tmp_path / "sessions.sqlite"
    _orphan(path, "scan", crash=crash)

    async def scenario() -> None:
        store = SQLiteSessionStore(path)
        # A later Release's web process: the run's environment isn't registered here.
        reader = _application(store, task_store=InMemoryTaskStore())
        assert (await store.load("scan")).status is SessionStatus.RUNNING
        assert (await store.inspect_session_execution("scan")).state == "owner_lost"
        # Attested loss and an unavailable environment do not wait for conversation grace.
        [result] = await reader.reconcile_orphaned_sessions()

        assert result.session_id == "scan"
        assert result.status is SessionStatus.FAILED
        payload = await _failure(store, "scan")
        assert payload["reason"] == "orphaned_session_reconciled"
        unknown = payload.get("tool_effect_outcome_unknown", [])
        if crash == "tool":
            # The worker died inside the external call: its outcome is unknown, and
            # it is never dispatched again.
            assert result.actions == (IncompleteSessionRecoveryAction.ABANDONED_TOOL_EFFECT,)
            assert [call["tool_call_id"] for call in unknown] == ["call-1"]
        else:
            assert result.actions == (IncompleteSessionRecoveryAction.ABANDONED_ORPHANED_RUN,)
            assert unknown == []
        # The run's interaction ended with it.
        assert await _latest_interaction_event(store, "scan") is EventType.INTERACTION_FAILED
        # The run is fenced and nothing holds the session any longer.
        execution = await store.inspect_session_execution("scan")
        assert execution.state == "terminal"
        checkpoint = await store.load_checkpoint("scan")
        assert "incomplete_session_recovery_claim" not in (checkpoint or {})
        # A second pass finds nothing left to do.
        assert await reader.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        await reader.aclose()
        await store.close()

    asyncio.run(scenario())


def test_reconciliation_leaves_a_recovery_item_where_the_environment_is_registered(
    tmp_path,
) -> None:
    path = tmp_path / "sessions.sqlite"
    _orphan(path, "scan")

    store = SQLiteSessionStore(path)
    reader = _application(store, environment=_slot())
    with TestClient(create_server(reader, config=_config())) as client:
        [result] = client.portal.call(
            lambda: reader.reconcile_orphaned_sessions(inactive_for_seconds=0)
        )
        assert IncompleteSessionRecoveryAction.PENDING_TOOL_EFFECT in result.actions
        assert client.portal.call(store.load, "scan").status is SessionStatus.INTERRUPTED
        # A person decides about the call the worker died inside.
        [item] = _items(client, "signer")
        assert (item["kind"], item["session_id"]) == ("recovery", "scan")


def _config() -> ServerConfig:
    # The test drives reconciliation itself.
    return ServerConfig.protected(
        _authenticate,
        lifecycle=ServerLifecycleConfig(orphaned_session_reconcile_interval_seconds=None),
    )


def _close(client, session_id: str, reason: str = "Worker lost."):
    return client.post(
        f"/api/sessions/{session_id}/close", json={"reason": reason}, headers=_as("signer")
    )


@pytest.mark.parametrize("crash", ["tool", "setup"])
def test_close_ends_a_session_its_lost_worker_left_running(tmp_path, crash) -> None:
    path = tmp_path / "sessions.sqlite"
    _orphan(path, "scan", crash=crash)
    store = SQLiteSessionStore(path)
    reader = _application(store)
    # `cayu session close --application` calls this route on the Agent's web process.
    with TestClient(create_server(reader, config=_config())) as client:
        closed = _close(client, "scan")
        assert closed.status_code == 200, closed.text
        body = closed.json()
        assert body["session"]["status"] == "failed"
        assert body["actions"] == ["closed"]
        payload = client.portal.call(_failure, store, "scan")
        assert payload["reason"] == "session_closed"
        assert payload["closed"] is True
        assert payload["metadata"]["reason"] == "Worker lost."
        if crash == "tool":
            [unknown] = payload["tool_effect_outcome_unknown"]
            assert unknown["tool_call_id"] == "call-1"
        latest = client.portal.call(_latest_interaction_event, store, "scan")
        assert latest is EventType.INTERACTION_FAILED
        again = _close(client, "scan")
        assert again.status_code == 200, again.text
        assert again.json()["session"]["status"] == "failed"


def test_close_and_reconciliation_leave_a_live_owner_alone(tmp_path) -> None:
    async def scenario() -> None:
        store = SQLiteSessionStore(tmp_path / "sessions.sqlite")
        blocking = _Blocking()
        writer = _application(store, environment=_slot(), tool=blocking)

        async def run() -> None:
            async for _ in writer.run(_request("live")):
                pass

        running = asyncio.create_task(run())
        try:
            await asyncio.wait_for(blocking.started.wait(), 10)
            reader = _application(store)
            assert await reader.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
            with pytest.raises(SessionStatusConflict, match="nothing shows its owner is gone"):
                await reader.close_session("live", reason="Worker lost.")
            assert (await store.load("live")).status is SessionStatus.RUNNING
            await reader.aclose()
        finally:
            blocking.release.set()
            await asyncio.wait_for(running, 10)
        # Its own run ended it; nothing here did.
        checkpoint = await store.load_checkpoint("live")
        assert "abandoned_session" not in (checkpoint or {})
        assert (await store.load("live")).status is not SessionStatus.FAILED
        await writer.aclose()
        await store.close()

    asyncio.run(scenario())


def test_close_and_reconciliation_leave_a_session_whose_task_runs(tmp_path) -> None:
    path = tmp_path / "sessions.sqlite"
    _orphan(path, "scan")

    async def scenario() -> None:
        store = SQLiteSessionStore(path)
        tasks = InMemoryTaskStore()
        await tasks.create_task(TaskCreate(task_id="scan-job", type="scan", session_id="scan"))
        reader = _application(store, task_store=tasks)
        assert await reader.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        with pytest.raises(SessionStatusConflict, match="task that is not finished"):
            await reader.close_session("scan", reason="Worker lost.")
        assert (await store.load("scan")).status is SessionStatus.RUNNING
        # Once its task ends, the session can be closed.
        await tasks.cancel_task("scan-job")
        closed = await reader.close_session("scan", reason="Worker lost.")
        assert closed.status is SessionStatus.FAILED
        await reader.aclose()
        await store.close()

    asyncio.run(scenario())


async def _running_without_an_owner(store, session_id: str) -> None:
    """A run that recorded no execution owner, as one an older release started."""

    await store.create(
        RunRequest(
            agent_name="scanner", session_id=session_id, messages=[Message.text("user", "go")]
        ),
        identity=SessionIdentity(provider_name="fake", model="fake-model"),
    )
    await store.transition_status(
        session_id, from_statuses={SessionStatus.PENDING}, to_status=SessionStatus.RUNNING
    )


def test_a_running_session_without_an_attested_owner_needs_its_finished_task(tmp_path) -> None:
    async def scenario() -> None:
        store = SQLiteSessionStore(tmp_path / "sessions.sqlite")
        await _running_without_an_owner(store, "legacy")
        tasks = InMemoryTaskStore()
        reader = _application(store, task_store=tasks)
        assert (await store.inspect_session_execution("legacy")).state == "unknown"
        # Nothing proves its owner gone, however long it has been quiet.
        assert await reader.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        with pytest.raises(SessionStatusConflict, match="nothing shows its owner is gone"):
            await reader.close_session("legacy", reason="Worker lost.")
        assert (await store.load("legacy")).status is SessionStatus.RUNNING
        # Its run's task finished, so its run did too.
        await tasks.create_task(TaskCreate(task_id="legacy-job", type="scan", session_id="legacy"))
        await tasks.cancel_task("legacy-job")
        closed = await reader.close_session("legacy", reason="Worker lost.")
        assert closed.status is SessionStatus.FAILED
        await reader.aclose()
        await store.close()

    asyncio.run(scenario())


def test_the_server_reconciles_on_its_schedule(tmp_path) -> None:
    path = tmp_path / "sessions.sqlite"
    _orphan(path, "scan", crash="setup")
    store = SQLiteSessionStore(path)
    reader = _application(store)
    config = ServerConfig.protected(
        _authenticate,
        lifecycle=ServerLifecycleConfig(
            orphaned_session_reconcile_interval_seconds=0.05,
            orphaned_session_inactive_after_seconds=0,
        ),
    )

    async def failed() -> None:
        for _attempt in range(400):
            # The sweep fails the session, then publishes session.failed.
            if (await store.load("scan")).status is SessionStatus.FAILED and any(
                event.type is EventType.SESSION_FAILED for event in await store.load_events("scan")
            ):
                return
            await asyncio.sleep(0.05)
        raise AssertionError("The server did not reconcile the orphaned session.")

    with TestClient(create_server(reader, config=config)) as client:
        client.portal.call(failed)
        payload = client.portal.call(_failure, store, "scan")
        assert payload["reason"] == "orphaned_session_reconciled"


def test_reconciliation_settles_a_lost_model_call_where_the_environment_is_registered(
    tmp_path,
) -> None:
    path = tmp_path / "sessions.sqlite"
    _orphan(path, "scan", crash="model")

    async def scenario() -> None:
        store = SQLiteSessionStore(path)
        reader = _application(store, environment=_slot())
        [result] = await reader.reconcile_orphaned_sessions(inactive_for_seconds=0)
        assert IncompleteSessionRecoveryAction.FAILED not in result.actions, result.message
        assert (await store.load("scan")).status is SessionStatus.INTERRUPTED
        await reader.aclose()
        await store.close()

    asyncio.run(scenario())


def test_close_without_the_environment_refuses_a_stale_pause_id(tmp_path) -> None:
    path = tmp_path / "sessions.sqlite"
    _orphan(path, "scan", crash="setup")

    async def scenario() -> None:
        store = SQLiteSessionStore(path)
        reader = _application(store)
        with pytest.raises(SessionStatusConflict, match="no longer waits"):
            await reader.close_session("scan", reason="Old question.", waiting_on="input-1")
        assert (await store.load("scan")).status is SessionStatus.RUNNING
        await reader.aclose()
        await store.close()

    asyncio.run(scenario())


def test_reconciliation_finishes_an_abandonment_that_stopped_before_its_evidence(
    tmp_path, monkeypatch
) -> None:
    path = tmp_path / "sessions.sqlite"
    _orphan(path, "scan")

    async def scenario() -> None:
        store = SQLiteSessionStore(path)
        reader = _application(store)
        finalization = reader._incomplete_recovery.terminal_finalization
        repair = finalization.repair
        calls = 0

        async def lost_once(**kwargs):
            nonlocal calls
            calls += 1
            if calls == 1:
                # The process stops after the session failed, before session.failed.
                raise RuntimeError("terminal publication lost")
            return await repair(**kwargs)

        monkeypatch.setattr(finalization, "repair", lost_once)
        stopped, finished = await reader.reconcile_orphaned_sessions(inactive_for_seconds=0)
        assert stopped.actions == (IncompleteSessionRecoveryAction.FAILED,)
        # The same sweep finds the failed session still missing its evidence and finishes it.
        assert finished.session_id == "scan"
        assert IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_EVIDENCE in finished.actions
        payload = await _failure(store, "scan")
        assert payload["reason"] == "orphaned_session_reconciled"
        assert await _latest_interaction_event(store, "scan") is EventType.INTERACTION_FAILED
        assert await reader.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        await reader.aclose()
        await store.close()

    asyncio.run(scenario())


def test_a_pruned_abandonment_still_settles_its_open_interaction(tmp_path, monkeypatch) -> None:
    path = tmp_path / "sessions.sqlite"
    _orphan(path, "scan", crash="setup")

    async def scenario() -> None:
        store = SQLiteSessionStore(path)
        stopped = _application(store)

        async def stop(session_id):
            raise RuntimeError("stopped before the interaction settled")

        # The run is released and session.failed is stored; then the process stops.
        monkeypatch.setattr(stopped._session_recovery, "settle_released_open_interaction", stop)
        await stopped.reconcile_orphaned_sessions(inactive_for_seconds=0)
        assert (await _failure(store, "scan"))["reason"] == "orphaned_session_reconciled"

        # Pruning takes session.failed and keeps the beginning of the open interaction.
        await store.prune_events(before=datetime.now(UTC) + timedelta(seconds=1))
        [left] = await store.load_events("scan")
        assert left.type is EventType.INTERACTION_STARTED

        reader = _application(store)
        [finished] = await reader.reconcile_orphaned_sessions(inactive_for_seconds=0)
        assert IncompleteSessionRecoveryAction.FAILED not in finished.actions, finished.message
        assert [event.type for event in await store.load_events("scan")] == [
            EventType.INTERACTION_STARTED,
            EventType.INTERACTION_FAILED,
        ]
        assert await reader.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        await stopped.aclose()
        await reader.aclose()
        await store.close()

    asyncio.run(scenario())


def _stores(database_url: str, sqlite_path):
    return open_application_stores(
        database_url, sqlite_path=sqlite_path, tasks=False, event_watchers=False
    )


@pytest.fixture(params=["sqlite", "postgres"])
def database_url(request, tmp_path):
    """A database of its own for the test: a SQLite file, or a PostgreSQL database."""

    if request.param == "sqlite":
        yield f"sqlite:///{tmp_path / 'cayu.db'}"
        return
    import psycopg
    from psycopg import sql
    from psycopg.conninfo import conninfo_to_dict, make_conninfo

    from cayu.storage import PostgresSessionStore
    from cayu.storage.migrations import SchemaMode

    server = request.getfixturevalue("_postgres_server_dsn")
    database = f"cayu_test_{uuid4().hex}"
    with psycopg.connect(server, autocommit=True) as connection:
        connection.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(database)))
    dsn = make_conninfo(server, dbname=database)

    async def create_schema() -> None:
        creator = PostgresSessionStore(dsn, schema_mode=SchemaMode.CREATE)
        try:
            await creator.ensure_schema()
        finally:
            await creator.close()

    try:
        asyncio.run(create_schema())
        params = conninfo_to_dict(dsn)
        credentials = str(params.get("user", ""))
        if params.get("password"):
            credentials += f":{params['password']}"
        host, port = params.get("host", "localhost"), params.get("port", 5432)
        yield f"postgresql://{credentials}@{host}:{port}/{database}"
    finally:
        with psycopg.connect(server, autocommit=True) as connection:
            connection.execute(
                sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(database))
            )


def _model_orphan(tmp_path, database_url: str) -> None:
    """A worker with a budget died while its model call waited on the provider."""

    _orphan(tmp_path / "cayu.db", "scan", crash="model", database_url=database_url)


async def _lost_model_call(store):
    """The worker's model call, still in flight at its provider."""

    active = await store.load_active_model_completion_stage("scan")
    assert active is not None and active.stage.state == "in_flight"
    assert active.stage.purpose == "assistant-turn"
    assert await store.load_model_completion_stage_dispatch("scan", active.stage.stage_id)
    # It reserved budget before it was dispatched.
    assert active.stage.reservation_ids
    return active.stage


async def _require_abandoned_model_call(stores, stage, payload: dict) -> None:
    """The model call ended with the run: unknown outcome, settled, its budget charged."""

    store = stores.session_store
    [unknown] = payload["model_call_outcome_unknown"]
    assert unknown["stage_id"] == stage.stage_id
    assert unknown["model_step_id"] == stage.logical_step_id
    assert unknown["provider_name"] == "fake"
    assert payload.get("tool_effect_outcome_unknown", []) == []
    assert await store.load_active_model_completion_stage("scan") is None
    settlement = await store.load_model_completion_stage_settlement("scan", stage.stage_id)
    assert settlement.disposition is ModelCompletionStageDisposition.PROVIDER_EFFECT_OUTCOME_UNKNOWN
    # Nothing knows what the provider charged, so each reservation is charged in full.
    for reservation_id in stage.reservation_ids:
        reservation = await stores.budget_ledger.load_reservation(reservation_id)
        assert reservation.status == "reconciled"
    reconciled = [
        event
        for event in await store.load_events("scan")
        if event.type is EventType.BUDGET_RECONCILED
    ]
    assert len(reconciled) == len(stage.reservation_ids)
    assert await _latest_interaction_event(store, "scan") is EventType.INTERACTION_FAILED
    interaction_failures = [
        event
        for event in await store.load_events("scan")
        if event.type is EventType.INTERACTION_FAILED
    ]
    assert len(interaction_failures) == 1
    checkpoint = await store.load_checkpoint("scan")
    assert "incomplete_session_recovery_claim" not in (checkpoint or {})


def test_reconciliation_ends_a_run_its_lost_worker_left_inside_a_model_call(
    tmp_path, database_url
) -> None:
    _model_orphan(tmp_path, database_url)

    async def scenario() -> None:
        stores = _stores(database_url, tmp_path / "cayu.db")
        store = stores.session_store
        reader = _application(store, budget_policy=_budget())
        stage = await _lost_model_call(store)
        assert (await store.inspect_session_execution("scan")).state == "owner_lost"
        [result] = await reader.reconcile_orphaned_sessions()

        assert result.status is SessionStatus.FAILED, result.message
        assert result.actions == (IncompleteSessionRecoveryAction.ABANDONED_ORPHANED_RUN,)
        assert "model call it was making has an unknown outcome" in result.message
        payload = await _failure(store, "scan")
        assert payload["reason"] == "orphaned_session_reconciled"
        await _require_abandoned_model_call(stores, stage, payload)
        assert (await store.inspect_session_execution("scan")).state == "terminal"
        # A second pass finds nothing left to do.
        assert await reader.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        await reader.aclose()
        await stores.close()

    asyncio.run(scenario())


class _ReplacementProvider(VersionedFakeProvider):
    """The provider the application moved to after the run started."""

    name = "replacement"


class _ChangedProvider(VersionedFakeProvider):
    """The same provider with another implementation: a changed execution profile."""

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        return ExecutionProfileBehaviorIdentity(
            name="tests:runtime:versioned-fake-provider",
            behavior_version="2",
            implementation_version="2",
        )


@pytest.mark.parametrize(
    ("provider", "named"),
    [
        (_ReplacementProvider, "provider 'fake' isn't registered"),
        (_ChangedProvider, "The session's execution profile changed."),
    ],
)
def test_close_ends_a_lost_run_that_could_not_continue_here(provider, named, tmp_path) -> None:
    database_url = f"sqlite:///{tmp_path / 'cayu.db'}"
    _model_orphan(tmp_path, database_url)

    async def scenario() -> None:
        stores = _stores(database_url, tmp_path / "cayu.db")
        store = stores.session_store
        # The environment is registered here; the run's provider isn't any more, or changed.
        reader = _application(
            store, environment=_slot(), provider=provider, budget_policy=_budget()
        )
        stage = await _lost_model_call(store)

        result = await reader.close_session("scan", reason="Moved providers.")

        assert result.status is SessionStatus.FAILED, result.message
        assert IncompleteSessionRecoveryAction.CLOSED in result.actions
        assert named in result.message
        payload = await _failure(store, "scan")
        assert (payload["reason"], payload["closed"]) == ("session_closed", True)
        await _require_abandoned_model_call(stores, stage, payload)
        assert (await store.inspect_session_execution("scan")).state == "terminal"
        again = await reader.close_session("scan", reason="Moved providers.")
        assert again.status is SessionStatus.FAILED
        await reader.aclose()
        await stores.close()

    asyncio.run(scenario())


def test_a_model_call_the_lost_run_never_dispatched_is_settled_without_an_effect(
    tmp_path, database_url
) -> None:
    _orphan(tmp_path / "cayu.db", "scan", crash="prepared", database_url=database_url)

    async def scenario() -> None:
        stores = _stores(database_url, tmp_path / "cayu.db")
        store = stores.session_store
        reader = _application(store, budget_policy=_budget())
        active = await store.load_active_model_completion_stage("scan")
        stage = active.stage
        assert await store.load_model_completion_stage_dispatch("scan", stage.stage_id) is None
        assert stage.reservation_ids

        [result] = await reader.reconcile_orphaned_sessions(inactive_for_seconds=0)

        assert result.status is SessionStatus.FAILED, result.message
        assert result.actions == (IncompleteSessionRecoveryAction.ABANDONED_ORPHANED_RUN,)
        assert "unknown outcome" not in result.message
        payload = await _failure(store, "scan")
        assert payload["reason"] == "orphaned_session_reconciled"
        # It never reached the provider, so nothing about it is unknown.
        assert "model_call_outcome_unknown" not in payload
        assert await store.load_active_model_completion_stage("scan") is None
        settlement = await store.load_model_completion_stage_settlement("scan", stage.stage_id)
        assert (
            settlement.disposition is ModelCompletionStageDisposition.FAILED_BEFORE_PROVIDER_EFFECT
        )
        for reservation_id in stage.reservation_ids:
            reservation = await stores.budget_ledger.load_reservation(reservation_id)
            assert reservation.status == "released"
        assert await _latest_interaction_event(store, "scan") is EventType.INTERACTION_FAILED
        assert await reader.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        await reader.aclose()
        await stores.close()

    asyncio.run(scenario())


def test_reconciliation_leaves_an_elected_interruption_for_registered_recovery(
    tmp_path, sqlite_resources
) -> None:
    path = tmp_path / "sessions.sqlite"
    _orphan(path, "scan", crash="prepared")

    async def scenario() -> None:
        async with sqlite_resources as resources:
            store = resources.own(SQLiteSessionStore(path))
            registered = _application(store, environment=_slot())
            reader = _application(store)
            try:
                # Before dispatch, the stop elects the terminal outcome even though the
                # lost worker cannot finish it.
                stop = InterruptSessionRequest(session_id="scan", reason="Stop the job")
                with pytest.raises(TimeoutError):
                    async for _ in registered.interrupt_session(stop):
                        pass
                checkpoint = await store.load_checkpoint("scan")
                marker = checkpoint["pending_session_interrupt"]
                decision = checkpoint["invocation_terminal_decision"]
                assert decision["outcome"] == "interrupted"

                [deferred] = await reader.reconcile_orphaned_sessions(inactive_for_seconds=0)
                assert deferred.status is SessionStatus.INTERRUPTING
                assert (await store.inspect_session_execution("scan")).state == "owner_lost"
                retained = await store.load_checkpoint("scan")
                assert retained["invocation_terminal_decision"] == decision
                assert retained["pending_session_interrupt"] == marker
                assert "abandoned_session" not in retained

                await registered.reconcile_orphaned_sessions(inactive_for_seconds=0)
                assert (await store.load("scan")).status is SessionStatus.INTERRUPTED
                events = await store.load_events("scan")
                assert not any(event.type is EventType.SESSION_FAILED for event in events)
                assert [e.id for e in events if e.type is EventType.SESSION_INTERRUPTED] == [
                    decision["terminal_event_id"]
                ]
                assert [e.id for e in events if e.type is EventType.INTERACTION_INTERRUPTED] == [
                    decision["interaction_event_id"]
                ]
                assert await store.load_active_model_completion_stage("scan") is None
                assert await registered.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
            finally:
                await reader.aclose()
                await registered.aclose()

    asyncio.run(scenario())


def test_close_ends_a_session_its_lost_worker_left_inside_a_model_call(
    tmp_path, database_url
) -> None:
    _model_orphan(tmp_path, database_url)
    stores = _stores(database_url, tmp_path / "cayu.db")
    store = stores.session_store
    reader = _application(store, budget_policy=_budget())
    with TestClient(create_server(reader, config=_config())) as client:
        stage = client.portal.call(_lost_model_call, store)
        closed = _close(client, "scan")
        assert closed.status_code == 200, closed.text
        assert closed.json()["session"]["status"] == "failed"
        assert closed.json()["actions"] == ["closed"]
        payload = client.portal.call(_failure, store, "scan")
        assert payload["reason"] == "session_closed"
        assert payload["metadata"]["reason"] == "Worker lost."
        client.portal.call(_require_abandoned_model_call, stores, stage, payload)
        # A repeated close replays and settles nothing twice.
        again = _close(client, "scan")
        assert again.status_code == 200, again.text
        assert again.json()["session"]["status"] == "failed"
        client.portal.call(_require_abandoned_model_call, stores, stage, payload)
        client.portal.call(stores.close)


def test_a_live_owner_inside_a_model_call_is_left_alone(tmp_path, database_url) -> None:
    async def scenario() -> None:
        stores = _stores(database_url, tmp_path / "cayu.db")
        store = stores.session_store

        class Provider(_BlockingProvider):
            started = asyncio.Event()
            release = asyncio.Event()

        writer = _application(store, environment=_slot(), provider=Provider)

        async def run() -> None:
            async for _ in writer.run(_request("scan")):
                pass

        running = asyncio.create_task(run())
        try:
            await asyncio.wait_for(Provider.started.wait(), 10)
            reader = _application(store)
            assert await reader.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
            with pytest.raises(SessionStatusConflict, match="nothing shows its owner is gone"):
                await reader.close_session("scan", reason="Worker lost.")
            # Even past that check, the store refuses to fence a live owner's run.
            with pytest.raises(SessionStatusConflict, match="owner is live"):
                await reader._incomplete_recovery.abandon_orphaned_without_environment(
                    await store.load("scan"),
                    reason="orphaned_session_reconciled",
                    metadata={},
                    inactive_for_seconds=0,
                )
            assert (await store.load("scan")).status is SessionStatus.RUNNING
            assert await store.load_active_model_completion_stage("scan") is not None
            await reader.aclose()
        finally:
            Provider.release.set()
            await asyncio.wait_for(running, 10)
        # Its own run ended it; nothing here did.
        assert "abandoned_session" not in (await store.load_checkpoint("scan") or {})
        assert (await store.load("scan")).status is SessionStatus.COMPLETED
        await writer.aclose()
        await stores.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("moved_on", ["started", "dispatched"])
def test_model_work_the_lost_run_moved_on_to_before_the_fence_is_left_alone(
    tmp_path, database_url, monkeypatch, moved_on
) -> None:
    _model_orphan(tmp_path, database_url)

    async def scenario() -> None:
        stores = _stores(database_url, tmp_path / "cayu.db")
        store = stores.session_store
        reader = _application(store, budget_policy=_budget())
        stage = await _lost_model_call(store)
        recovery = reader._incomplete_recovery
        check = recovery._orphaned_model_call
        checks = 0

        async def moved_on_after_the_first_check(session, *, unavailable):
            nonlocal checks
            checks += 1
            current = await check(session, unavailable=unavailable)
            if checks > 1:
                return current
            # What the first check saw: the run hadn't started its model call yet,
            # or hadn't dispatched it; it did both before the fence.
            return None if moved_on == "started" else replace(current, dispatched=False)

        monkeypatch.setattr(recovery, "_orphaned_model_call", moved_on_after_the_first_check)
        with pytest.raises(SessionStatusConflict, match="moved on to other model work"):
            await reader.close_session("scan", reason="Worker lost.")
        assert checks == 2
        assert (await store.load("scan")).status is SessionStatus.RUNNING
        checkpoint = await store.load_checkpoint("scan") or {}
        assert "abandoned_session" not in checkpoint
        assert "incomplete_session_recovery_claim" not in checkpoint
        assert await store.load_model_completion_stage_settlement("scan", stage.stage_id) is None
        for reservation_id in stage.reservation_ids:
            reservation = await stores.budget_ledger.load_reservation(reservation_id)
            assert reservation.status == "active"
        await reader.aclose()
        await stores.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("lost", ["budget", "before_settlement", "after_settlement"])
def test_an_abandoned_model_call_settles_once_across_a_lost_acknowledgement(
    tmp_path, database_url, monkeypatch, lost
) -> None:
    _model_orphan(tmp_path, database_url)

    async def scenario() -> None:
        stores = _stores(database_url, tmp_path / "cayu.db")
        store = stores.session_store
        reader = _application(store, budget_policy=_budget())
        stage = await _lost_model_call(store)
        if lost == "budget":
            owner, name = (
                reader._incomplete_recovery._model_completion_recovery,
                "settle_abandoned_dispatch_budget",
            )
        else:
            owner, name = reader._session_recovery, "settle_released_open_interaction"
        original = getattr(owner, name)
        calls = 0

        async def lost_once(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 1 and lost == "before_settlement":
                # The process stopped after the session failed, before the call settled.
                raise RuntimeError("stopped before the model call settled")
            result = await original(*args, **kwargs)
            if calls == 1:
                # The store committed; the acknowledgement was lost.
                raise RuntimeError("acknowledgement lost")
            return result

        monkeypatch.setattr(owner, name, lost_once)
        first = await reader.reconcile_orphaned_sessions(inactive_for_seconds=0)
        assert first and first[0].actions == (IncompleteSessionRecoveryAction.FAILED,)
        if lost == "budget":
            # The budget settled, the claim was released and the session still runs.
            assert (await store.load("scan")).status is SessionStatus.RUNNING
            assert "incomplete_session_recovery_claim" not in (
                await store.load_checkpoint("scan") or {}
            )
            [retried] = await reader.reconcile_orphaned_sessions(inactive_for_seconds=0)
            assert retried.status is SessionStatus.FAILED, retried.message
        elif lost == "before_settlement":
            # The same sweep finished the abandonment.
            [_, finished] = first
            assert finished.session_id == "scan"
        payload = await _failure(store, "scan")
        assert payload["reason"] == "orphaned_session_reconciled"
        await _require_abandoned_model_call(stores, stage, payload)
        # Neither a later sweep nor a close settles anything again.
        assert await reader.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        closed = await reader.close_session("scan", reason="Worker lost.")
        assert closed.status is SessionStatus.FAILED
        await _require_abandoned_model_call(stores, stage, payload)
        await reader.aclose()
        await stores.close()

    asyncio.run(scenario())


def test_an_application_with_the_environment_finishes_an_abandoned_model_call(
    tmp_path, monkeypatch
) -> None:
    database_url = f"sqlite:///{tmp_path / 'cayu.db'}"
    _model_orphan(tmp_path, database_url)

    async def scenario() -> None:
        stores = _stores(database_url, tmp_path / "cayu.db")
        store = stores.session_store
        stage = await _lost_model_call(store)
        without = _application(store, budget_policy=_budget())

        async def stopped(session_id):
            raise RuntimeError("stopped before the model call settled")

        # The application without the environment failed the run and stopped there.
        monkeypatch.setattr(without._session_recovery, "settle_released_open_interaction", stopped)
        await without.reconcile_orphaned_sessions(inactive_for_seconds=0)
        assert (await store.load("scan")).status is SessionStatus.FAILED
        assert await store.load_active_model_completion_stage("scan") is not None
        await without.aclose()

        # One that registers the environment finishes it from the abandonment record.
        with_environment = _application(store, environment=_slot(), budget_policy=_budget())
        [finished] = await with_environment.reconcile_orphaned_sessions(inactive_for_seconds=0)
        assert IncompleteSessionRecoveryAction.FAILED not in finished.actions, finished.message
        await _require_abandoned_model_call(stores, stage, await _failure(store, "scan"))
        assert await with_environment.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        await with_environment.aclose()
        await stores.close()

    asyncio.run(scenario())


@pytest.mark.parametrize("environment_first", [True, False])
def test_an_abandonment_that_died_before_releasing_its_claim_finishes(
    tmp_path, database_url, environment_first
) -> None:
    _model_orphan(tmp_path, database_url)
    stage_holder = {}

    async def before() -> None:
        stores = _stores(database_url, tmp_path / "cayu.db")
        stage_holder["stage"] = await _lost_model_call(stores.session_store)
        await stores.close()

    asyncio.run(before())
    # It failed the session and published session.failed, then died holding its claim.
    _orphan(tmp_path / "cayu.db", "scan", database_url=database_url, entry="_run_abandoner")

    async def scenario() -> None:
        stores = _stores(database_url, tmp_path / "cayu.db")
        store = stores.session_store
        assert (await store.load("scan")).status is SessionStatus.FAILED
        assert await store.load_active_model_completion_stage("scan") is not None
        await asyncio.sleep(1.5)
        orders = [_application(store, environment=_slot(), budget_policy=_budget())]
        orders.append(_application(store, budget_policy=_budget()))
        if not environment_first:
            orders.reverse()
        first, second = orders
        await first.reconcile_orphaned_sessions(inactive_for_seconds=0)
        await _require_abandoned_model_call(
            stores, stage_holder["stage"], await _failure(store, "scan")
        )
        assert await first.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        assert await second.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        closed = await second.close_session("scan", reason="Worker lost.")
        assert closed.status is SessionStatus.FAILED
        await _require_abandoned_model_call(
            stores, stage_holder["stage"], await _failure(store, "scan")
        )
        await first.aclose()
        await second.aclose()
        await stores.close()

    asyncio.run(scenario())


def test_the_server_reconciles_as_soon_as_it_starts(tmp_path) -> None:
    # A Cloud Agent's web process sleeps when nobody uses it and starts again on the
    # next request, such as the next deploy's session check: it reconciles then, not
    # an interval later.
    path = tmp_path / "sessions.sqlite"
    _orphan(path, "scan", crash="setup")
    store = SQLiteSessionStore(path)
    reader = _application(store)
    config = ServerConfig.protected(
        _authenticate,
        lifecycle=ServerLifecycleConfig(
            orphaned_session_reconcile_interval_seconds=3600,
            orphaned_session_inactive_after_seconds=0,
        ),
    )

    with TestClient(create_server(reader, config=config)) as client:
        client.portal.call(_wait_until_failed, store, "scan")
        payload = client.portal.call(_failure, store, "scan")
        assert payload["reason"] == "orphaned_session_reconciled"


async def _wait_until_failed(store, session_id: str) -> None:
    for _attempt in range(200):
        # The sweep fails the session, then publishes session.failed.
        if (await store.load(session_id)).status is SessionStatus.FAILED and any(
            event.type is EventType.SESSION_FAILED for event in await store.load_events(session_id)
        ):
            return
        await asyncio.sleep(0.05)
    raise AssertionError("The orphaned session was not reconciled.")


def test_the_reconciliation_loop_runs_at_once_and_until_stopped(tmp_path) -> None:
    from cayu.runtime.orphaned_sessions import run_orphaned_session_reconciliation

    path = tmp_path / "sessions.sqlite"
    _orphan(path, "scan", crash="setup")

    async def scenario() -> None:
        store = SQLiteSessionStore(path)
        reader = _application(store)
        stop = asyncio.Event()
        loop = asyncio.create_task(
            run_orphaned_session_reconciliation(
                reader, stop, interval_seconds=3600, inactive_for_seconds=0
            )
        )
        await _wait_until_failed(store, "scan")
        assert (await _failure(store, "scan"))["reason"] == "orphaned_session_reconciled"
        stop.set()
        await asyncio.wait_for(loop, 5)
        await reader.aclose()
        await store.close()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("interval", "inactive", "error"),
    [(0, 0, ValueError), (float("inf"), 0, ValueError), (True, 0, TypeError), (1, -1, ValueError)],
)
def test_the_reconciliation_loop_refuses_bad_timing(interval, inactive, error) -> None:
    from cayu.runtime.orphaned_sessions import run_orphaned_session_reconciliation

    app = CayuApp(enable_logging=False)
    with pytest.raises(error):
        asyncio.run(
            run_orphaned_session_reconciliation(
                app, asyncio.Event(), interval_seconds=interval, inactive_for_seconds=inactive
            )
        )


class _WorkerDied(BaseException):
    """Stands in for a killed worker: nothing below it gets to clean up."""


class _ProfileClock:
    def __init__(self, start: datetime) -> None:
        self._now = start

    def __call__(self) -> datetime:
        return self._now

    def advance(self, seconds: float) -> None:
        self._now += timedelta(seconds=seconds)


def _declared_tool_identity(version: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name="tests:orphan-profile-tool",
        behavior_version=version,
        implementation_version=version,
    )


def _profile_tool(
    *,
    identity: ExecutionProfileBehaviorIdentity | None,
    crash: bool,
    effect: ToolEffect = ToolEffect.IDEMPOTENT,
) -> Tool:
    tool_spec = ToolSpec(
        name="record",
        effect=effect,
        max_terminal_payload_bytes=1024,
        execution_profile_identity=identity,
    )

    class _Tool(Tool):
        spec = tool_spec

        async def run(self, ctx, args):
            if crash:
                raise _WorkerDied
            return "recorded"

    return _Tool()


class _DyingVersionedProvider(VersionedFakeProvider):
    """Declared provider whose worker dies during the model call."""

    async def stream(self, request):
        raise _WorkerDied
        yield  # pragma: no cover


class _OpaqueProvider(VersionedFakeProvider):
    """Provider without a declared identity (opaque / process-local)."""

    def __init__(self, events, *, crash: bool = False) -> None:
        super().__init__(events)
        self._crash = crash

    @property
    def execution_profile_identity(self):
        return None

    async def stream(self, request):
        if self._crash:
            raise _WorkerDied
        async for event in super().stream(request):
            yield event


class _OpaqueToolPolicy(ToolPolicy):
    """Custom tool policy without a declared execution_profile_identity."""

    async def authorize(self, request):
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)


def _profile_app(
    store,
    *,
    clock,
    tool: Tool,
    provider,
    tool_policy=None,
    environment=None,
) -> CayuApp:
    app = CayuApp(session_store=store, enable_logging=False, clock=clock)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="scanner", model="fake-model"),
        tools=[tool],
        tool_policy=tool_policy,
    )
    if environment is not None:
        app.register_environment_factory(environment.environment.spec, environment)
    return app


def _tool_call_events() -> list[ModelStreamEvent]:
    return [
        ModelStreamEvent.tool_call(id="call-1", name="record", arguments={}),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


def test_reconciliation_abandons_a_lost_run_with_an_opaque_changed_component(tmp_path) -> None:
    cases = (
        ("opaque_tool", "model", ToolEffect.IDEMPOTENT),
        ("opaque_tool_external", "tool", ToolEffect.EXTERNAL),
        ("opaque_tool_with_environment", "model", ToolEffect.IDEMPOTENT),
        ("opaque_tool_then_declared", "model", ToolEffect.IDEMPOTENT),
        ("opaque_tool_and_declared_provider_changed", "model", ToolEffect.IDEMPOTENT),
        ("opaque_provider", "model", ToolEffect.IDEMPOTENT),
        ("opaque_policy", "model", ToolEffect.IDEMPOTENT),
    )

    async def scenario() -> None:
        clock = _ProfileClock(datetime.now(UTC))
        store = SQLiteSessionStore(tmp_path / "sessions.sqlite", ownership_clock=clock)
        declared = _declared_tool_identity("1")
        try:
            for case, crash_in, effect in cases:
                session_id = f"opaque-{case}-{crash_in}"
                use_env = case == "opaque_tool_with_environment"
                tool1 = _profile_tool(
                    identity=declared if case in {"opaque_provider", "opaque_policy"} else None,
                    crash=crash_in == "tool",
                    effect=effect,
                )
                if case == "opaque_provider":
                    provider1 = _OpaqueProvider(_tool_call_events(), crash=crash_in == "model")
                elif crash_in == "model":
                    provider1 = _DyingVersionedProvider(_tool_call_events())
                else:
                    provider1 = VersionedFakeProvider(_tool_call_events())
                policy1 = _OpaqueToolPolicy() if case == "opaque_policy" else None
                env1 = _slot() if use_env else None
                writer = _profile_app(
                    store,
                    clock=clock,
                    tool=tool1,
                    provider=provider1,
                    tool_policy=policy1,
                    environment=env1,
                )

                request = RunRequest(
                    session_id=session_id,
                    agent_name="scanner",
                    environment_name=_ENVIRONMENT if use_env else None,
                    messages=[Message.text("user", "go")],
                )
                with pytest.raises(_WorkerDied):
                    async for _ in writer.run(request):
                        pass
                assert (await store.load(session_id)).status is SessionStatus.RUNNING, case
                clock.advance(600)
                assert (await store.inspect_session_execution(session_id)).state == "owner_lost"

                tool2 = _profile_tool(
                    identity=(
                        declared
                        if case in {"opaque_tool_then_declared", "opaque_provider", "opaque_policy"}
                        else None
                    ),
                    crash=False,
                    effect=effect,
                )
                if case == "opaque_provider":
                    provider2 = _OpaqueProvider(_tool_call_events())
                elif case == "opaque_tool_and_declared_provider_changed":
                    provider2 = _ChangedProvider(_tool_call_events())
                else:
                    provider2 = VersionedFakeProvider(_tool_call_events())
                policy2 = _OpaqueToolPolicy() if case == "opaque_policy" else None
                env2 = _slot() if use_env else None
                reader = _profile_app(
                    store,
                    clock=clock,
                    tool=tool2,
                    provider=provider2,
                    tool_policy=policy2,
                    environment=env2,
                )

                [result] = await reader.reconcile_orphaned_sessions(inactive_for_seconds=0)

                assert result.session_id == session_id, case
                assert result.status is SessionStatus.FAILED, (case, result.message)
                expected_action = (
                    IncompleteSessionRecoveryAction.ABANDONED_TOOL_EFFECT
                    if crash_in == "tool"
                    else IncompleteSessionRecoveryAction.ABANDONED_ORPHANED_RUN
                )
                assert expected_action in result.actions, (case, result.actions)
                assert "The session's execution profile changed." in result.message, case
                payload = await _failure(store, session_id)
                assert payload["reason"] == "orphaned_session_reconciled", case
                if crash_in == "tool":
                    assert [
                        call["tool_call_id"] for call in payload["tool_effect_outcome_unknown"]
                    ] == ["call-1"]
                assert (
                    await _latest_interaction_event(store, session_id)
                    is EventType.INTERACTION_FAILED
                )
                assert (await store.inspect_session_execution(session_id)).state == "terminal"
                # A second sweep pass does nothing.
                assert await reader.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
                if effect is not ToolEffect.EXTERNAL:
                    deleted = await reader.delete_session(session_id)
                    assert deleted is not None, case
                    assert await store.load(session_id) is None, case

                await reader.aclose()
                await writer.aclose()
        finally:
            await store.close()

    asyncio.run(scenario())


def test_reconciliation_leaves_a_lost_run_running_when_only_declared_components_changed(
    tmp_path,
) -> None:
    changes = ("tool_version", "provider_version", "dropped_tool_identity")

    async def scenario() -> None:
        clock = _ProfileClock(datetime.now(UTC))
        store = SQLiteSessionStore(tmp_path / "sessions.sqlite", ownership_clock=clock)
        v1 = _declared_tool_identity("1")
        v2 = _declared_tool_identity("2")
        try:
            for change in changes:
                session_id = f"declared-{change}"
                writer = _profile_app(
                    store,
                    clock=clock,
                    tool=_profile_tool(identity=v1, crash=False),
                    provider=_DyingVersionedProvider(_tool_call_events()),
                )
                request = RunRequest(
                    session_id=session_id,
                    agent_name="scanner",
                    messages=[Message.text("user", "go")],
                )
                with pytest.raises(_WorkerDied):
                    async for _ in writer.run(request):
                        pass
                assert (await store.load(session_id)).status is SessionStatus.RUNNING, change
                clock.advance(600)
                assert (await store.inspect_session_execution(session_id)).state == "owner_lost"

                changed = _profile_app(
                    store,
                    clock=clock,
                    tool=_profile_tool(
                        identity=(
                            v2
                            if change == "tool_version"
                            else None
                            if change == "dropped_tool_identity"
                            else v1
                        ),
                        crash=False,
                    ),
                    provider=(
                        _ChangedProvider(_tool_call_events())
                        if change == "provider_version"
                        else VersionedFakeProvider(_tool_call_events())
                    ),
                )
                [result] = await changed.reconcile_orphaned_sessions(inactive_for_seconds=0)

                assert result.session_id == session_id, change
                assert result.status is SessionStatus.RUNNING, change
                assert result.actions == (IncompleteSessionRecoveryAction.FAILED,), change
                assert (await store.load(session_id)).status is SessionStatus.RUNNING, change
                assert "abandoned_session" not in (await store.load_checkpoint(session_id) or {})
                assert any(
                    event.type is EventType.SESSION_EXECUTION_PROFILE_REJECTED
                    for event in await store.load_events(session_id)
                ), change

                # A process with the original declared registrations can still recover it.
                original = _profile_app(
                    store,
                    clock=clock,
                    tool=_profile_tool(identity=v1, crash=False),
                    provider=VersionedFakeProvider(_tool_call_events()),
                )
                [recovered] = await original.reconcile_orphaned_sessions(inactive_for_seconds=0)
                assert recovered.status is SessionStatus.INTERRUPTED, (change, recovered.message)
                assert (await store.load(session_id)).status is SessionStatus.INTERRUPTED, change

                await original.aclose()
                await changed.aclose()
                await writer.aclose()
        finally:
            await store.close()

    asyncio.run(scenario())


class _RecoverableSlot(_Slot):
    """Factory declaring a crash-recoverable allocation that can be reaped on retry."""

    def __init__(self, environment, *, die: bool = False) -> None:
        super().__init__(environment)
        self._die = die
        self.reaped: list[str] = []

    def allocation_scope(self, request):
        return EnvironmentAllocationScope(provider="test-slot", adapter_generation="v1")

    async def create_recoverable(self, request, allocation):
        await allocation.prepare({"slot": "1"})
        await allocation.mark_dispatched()
        if self._die:
            raise _WorkerDied
        return await self.create(request)

    async def reap_allocation(self, request, allocation) -> None:
        if await allocation.mark_reaping():
            self.reaped.append(allocation.intent.allocation_id)
            await allocation.mark_reaped()


def test_reconciliation_retries_opaque_abandonment_registered_environment_cleanup(
    tmp_path, monkeypatch
) -> None:
    async def scenario() -> None:
        clock = _ProfileClock(datetime.now(UTC))
        store = SQLiteSessionStore(tmp_path / "sessions.sqlite", ownership_clock=clock)
        try:
            # 1. Worker dies mid-allocation with an opaque tool, leaving a pending
            # allocation for the registered environment.
            identity = ExecutionProfileBehaviorIdentity(
                name="tests:orphan-environment", behavior_version="1", implementation_version="1"
            )
            env_spec = EnvironmentSpec(name=_ENVIRONMENT, execution_profile_identity=identity)
            writer = _profile_app(
                store,
                clock=clock,
                tool=_profile_tool(identity=None, crash=False),
                provider=VersionedFakeProvider(_tool_call_events()),
                environment=_RecoverableSlot(Environment(env_spec), die=True),
            )
            with pytest.raises(_WorkerDied):
                async for _ in writer.run(_request("opaque-env-retry")):
                    pass
            assert (await store.load("opaque-env-retry")).status is SessionStatus.RUNNING
            clock.advance(600)
            assert (await store.inspect_session_execution("opaque-env-retry")).state == "owner_lost"

            env2 = _RecoverableSlot(Environment(env_spec), die=False)
            reader = _profile_app(
                store,
                clock=clock,
                tool=_profile_tool(identity=None, crash=False),
                provider=VersionedFakeProvider(_tool_call_events()),
                environment=env2,
            )
            assert await reader._environment_lifecycle.pending_allocation_names(
                await store.load("opaque-env-retry")
            ) == (_ENVIRONMENT,)

            # Sweep 1 commits abandonment, publishes session.failed and settles the
            # interaction, then fails transiently before _finish reaps the allocation.
            async def transient_finish_error(*args, **kwargs):
                raise RuntimeError("transient environment cleanup failure")

            with monkeypatch.context() as patched:
                patched.setattr(reader._session_abandonment, "_finish", transient_finish_error)
                sweep1 = await reader.reconcile_orphaned_sessions(inactive_for_seconds=0)
                assert any(
                    r.session_id == "opaque-env-retry"
                    and IncompleteSessionRecoveryAction.FAILED in r.actions
                    for r in sweep1
                )

            # Terminal evidence is complete, yet the registered environment still owes cleanup.
            assert (await store.load("opaque-env-retry")).status is SessionStatus.FAILED
            assert (await _failure(store, "opaque-env-retry"))[
                "reason"
            ] == "orphaned_session_reconciled"
            assert (
                await _latest_interaction_event(store, "opaque-env-retry")
                is EventType.INTERACTION_FAILED
            )
            assert env2.reaped == []
            assert await reader._environment_lifecycle.pending_allocation_names(
                await store.load("opaque-env-retry")
            ) == (_ENVIRONMENT,)

            # Sweep 2 retries _finish via the failed-session sweep and reaps the allocation.
            [sweep2] = await reader.reconcile_orphaned_sessions(inactive_for_seconds=0)
            assert sweep2.session_id == "opaque-env-retry"
            assert IncompleteSessionRecoveryAction.FAILED not in sweep2.actions, sweep2.message
            assert len(env2.reaped) == 1
            assert (
                await reader._environment_lifecycle.pending_allocation_names(
                    await store.load("opaque-env-retry")
                )
                == ()
            )
            # Sweep 3 has nothing left to do, and deletion succeeds cleanly.
            assert await reader.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
            assert await reader.delete_session("opaque-env-retry") is not None
            assert await store.load("opaque-env-retry") is None

            # 2. A saved terminal binding reported by prepare_terminal_binding_finalization
            # also causes the failed-session sweep to retry _finish until released.
            writer2 = _profile_app(
                store,
                clock=clock,
                tool=_profile_tool(identity=None, crash=False),
                provider=_DyingVersionedProvider(_tool_call_events()),
                environment=_slot(),
            )
            reader2 = _profile_app(
                store,
                clock=clock,
                tool=_profile_tool(identity=None, crash=False),
                provider=VersionedFakeProvider(_tool_call_events()),
                environment=_slot(),
            )
            with pytest.raises(_WorkerDied):
                async for _ in writer2.run(_request("opaque-binding-retry")):
                    pass
            clock.advance(600)

            binding_pending = True
            real_prepare = reader2._environment_lifecycle.prepare_terminal_binding_finalization
            real_finish = reader2._session_abandonment._finish
            finish_calls = 0

            async def fake_prepare(**kwargs):
                if binding_pending and kwargs["session"].id == "opaque-binding-retry":
                    return object()
                return await real_prepare(**kwargs)

            async def finish_and_release(*args, **kwargs):
                nonlocal binding_pending, finish_calls
                finish_calls += 1
                binding_pending = False
                return await real_finish(*args, **kwargs)

            with monkeypatch.context() as patched:
                patched.setattr(
                    reader2._environment_lifecycle,
                    "prepare_terminal_binding_finalization",
                    fake_prepare,
                )
                with monkeypatch.context() as failing_finish:
                    failing_finish.setattr(
                        reader2._session_abandonment, "_finish", transient_finish_error
                    )
                    await reader2.reconcile_orphaned_sessions(inactive_for_seconds=0)

                assert (await store.load("opaque-binding-retry")).status is SessionStatus.FAILED
                assert (
                    await _latest_interaction_event(store, "opaque-binding-retry")
                    is EventType.INTERACTION_FAILED
                )

                patched.setattr(reader2._session_abandonment, "_finish", finish_and_release)
                [retried] = await reader2.reconcile_orphaned_sessions(inactive_for_seconds=0)
                assert retried.session_id == "opaque-binding-retry"
                assert finish_calls == 1
                assert await reader2.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()

            assert await reader2.delete_session("opaque-binding-retry") is not None
            await reader2.aclose()
            await writer2.aclose()
            await reader.aclose()
            await writer.aclose()
        finally:
            await store.close()

    asyncio.run(scenario())


def test_reconciliation_abandons_opaque_orphan_with_positive_inactivity_window(
    tmp_path, monkeypatch
) -> None:
    async def scenario() -> None:
        clock = _ProfileClock(datetime.now(UTC))
        store = SQLiteSessionStore(tmp_path / "sessions.sqlite", ownership_clock=clock)
        try:
            # 1. Attested store (SQLite): a live owner stays running; an idle-600s lost
            # owner is abandoned on sweep 1 with inactive_for_seconds=60 even though
            # profile rejection refreshes last_activity_at.
            class LiveProvider(_BlockingProvider):
                started = asyncio.Event()
                release = asyncio.Event()

            live_writer = _profile_app(
                store,
                clock=clock,
                tool=_profile_tool(identity=None, crash=False),
                provider=LiveProvider(_tool_call_events()),
            )

            async def run_live() -> None:
                async for _ in live_writer.run(
                    RunRequest(
                        session_id="opaque-window-live",
                        agent_name="scanner",
                        messages=[Message.text("user", "go")],
                    )
                ):
                    pass

            reader = _profile_app(
                store,
                clock=clock,
                tool=_profile_tool(identity=None, crash=False),
                provider=VersionedFakeProvider(_tool_call_events()),
            )
            running = asyncio.create_task(run_live())
            try:
                await asyncio.wait_for(LiveProvider.started.wait(), 10)
                assert await reader.reconcile_orphaned_sessions(inactive_for_seconds=60) == ()
                assert (await store.load("opaque-window-live")).status is SessionStatus.RUNNING
            finally:
                LiveProvider.release.set()
                await asyncio.wait_for(running, 10)
            await live_writer.aclose()

            writer = _profile_app(
                store,
                clock=clock,
                tool=_profile_tool(identity=None, crash=False),
                provider=_DyingVersionedProvider(_tool_call_events()),
            )
            with pytest.raises(_WorkerDied):
                async for _ in writer.run(
                    RunRequest(
                        session_id="opaque-window-sqlite",
                        agent_name="scanner",
                        messages=[Message.text("user", "go")],
                    )
                ):
                    pass
            clock.advance(600)
            [result] = await reader.reconcile_orphaned_sessions(inactive_for_seconds=60)
            assert result.session_id == "opaque-window-sqlite"
            assert result.status is SessionStatus.FAILED, result.message
            assert IncompleteSessionRecoveryAction.ABANDONED_ORPHANED_RUN in result.actions
            assert (await _failure(store, "opaque-window-sqlite"))[
                "reason"
            ] == "orphaned_session_reconciled"
            assert await reader.reconcile_orphaned_sessions(inactive_for_seconds=60) == ()
            assert await reader.delete_session("opaque-window-sqlite") is not None
            await reader.aclose()
            await writer.aclose()
        finally:
            await store.close()

        # 2. Unattested store (no execution-presence attestation, terminal task):
        # owner_gone is True immediately, so the inactivity window alone leaves a
        # 10s-idle run running and admits it at 600s on the first sweep.
        mem_clock = _ProfileClock(datetime.now(UTC))
        mem_store = InMemorySessionStore(ownership_clock=mem_clock)
        tasks = InMemoryTaskStore()
        mem_writer = CayuApp(
            session_store=mem_store, task_store=tasks, enable_logging=False, clock=mem_clock
        )
        mem_writer.register_provider(_DyingVersionedProvider(_tool_call_events()), default=True)
        mem_writer.register_agent(
            AgentSpec(name="scanner", model="fake-model"),
            tools=[_profile_tool(identity=None, crash=False)],
        )
        with pytest.raises(_WorkerDied):
            async for _ in mem_writer.run(
                RunRequest(
                    session_id="opaque-window-memory",
                    agent_name="scanner",
                    messages=[Message.text("user", "go")],
                )
            ):
                pass
        await tasks.create_task(
            TaskCreate(task_id="opaque-task", type="scan", session_id="opaque-window-memory")
        )
        await tasks.cancel_task("opaque-task")
        monkeypatch.setattr(mem_store, "supports_session_execution", False)

        mem_reader = CayuApp(
            session_store=mem_store, task_store=tasks, enable_logging=False, clock=mem_clock
        )
        mem_reader.register_provider(VersionedFakeProvider(_tool_call_events()), default=True)
        mem_reader.register_agent(
            AgentSpec(name="scanner", model="fake-model"),
            tools=[_profile_tool(identity=None, crash=False)],
        )

        mem_clock.advance(10)
        assert await mem_reader.reconcile_orphaned_sessions(inactive_for_seconds=60) == ()
        assert (await mem_store.load("opaque-window-memory")).status is SessionStatus.RUNNING

        mem_clock.advance(600)
        [mem_result] = await mem_reader.reconcile_orphaned_sessions(inactive_for_seconds=60)
        assert mem_result.session_id == "opaque-window-memory"
        assert mem_result.status is SessionStatus.FAILED, mem_result.message
        assert IncompleteSessionRecoveryAction.ABANDONED_ORPHANED_RUN in mem_result.actions
        assert (await _failure(mem_store, "opaque-window-memory"))[
            "reason"
        ] == "orphaned_session_reconciled"
        assert await mem_reader.reconcile_orphaned_sessions(inactive_for_seconds=60) == ()

        # 3. Intervening worker activity during profile validation on an unattested store:
        # a remote worker resumes writing in the same epoch after selection, before
        # abandonment claims the session. The atomic inactivity guard must refuse.
        with pytest.raises(_WorkerDied):
            async for _ in mem_writer.run(
                RunRequest(
                    session_id="opaque-window-race",
                    agent_name="scanner",
                    messages=[Message.text("user", "go")],
                )
            ):
                pass
        await tasks.create_task(
            TaskCreate(task_id="opaque-race-task", type="scan", session_id="opaque-window-race")
        )
        await tasks.cancel_task("opaque-race-task")
        mem_clock.advance(600)

        continuation = mem_reader._incomplete_recovery._execution_profile_continuation
        real_validate = continuation.validate
        injected_activity = False

        async def validate_with_concurrent_worker_write(*args, **kwargs):
            nonlocal injected_activity
            if not injected_activity:
                injected_activity = True
                # Remote worker writes an event in the same epoch, refreshing last_activity_at.
                await mem_store.append_events(
                    "opaque-window-race",
                    [
                        Event(
                            type=EventType.MODEL_TEXT_DELTA,
                            session_id="opaque-window-race",
                            timestamp=mem_clock(),
                            payload={"delta": "still working"},
                        )
                    ],
                )
            return await real_validate(*args, **kwargs)

        with monkeypatch.context() as patched:
            patched.setattr(continuation, "validate", validate_with_concurrent_worker_write)
            [refused] = await mem_reader.reconcile_orphaned_sessions(inactive_for_seconds=60)

        assert injected_activity is True
        assert refused.session_id == "opaque-window-race"
        assert refused.status is SessionStatus.RUNNING
        assert refused.actions == (IncompleteSessionRecoveryAction.FAILED,)
        assert "activity within the last 60 seconds" in refused.message
        assert (await mem_store.load("opaque-window-race")).status is SessionStatus.RUNNING
        assert "abandoned_session" not in (
            await mem_store.load_checkpoint("opaque-window-race") or {}
        )

        # Once the worker truly stays quiet past the window, the next sweep abandons it.
        mem_clock.advance(600)
        [abandoned_after_quiet] = await mem_reader.reconcile_orphaned_sessions(
            inactive_for_seconds=60
        )
        assert abandoned_after_quiet.session_id == "opaque-window-race"
        assert abandoned_after_quiet.status is SessionStatus.FAILED, abandoned_after_quiet.message
        assert IncompleteSessionRecoveryAction.ABANDONED_ORPHANED_RUN in (
            abandoned_after_quiet.actions
        )
        assert (await _failure(mem_store, "opaque-window-race"))[
            "reason"
        ] == "orphaned_session_reconciled"
        assert await mem_reader.reconcile_orphaned_sessions(inactive_for_seconds=60) == ()

        await mem_reader.aclose()
        await mem_writer.aclose()

    asyncio.run(scenario())

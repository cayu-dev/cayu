"""A process that starts carries out the decisions a lost one stored."""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
import multiprocessing
import time
from datetime import UTC, datetime, timedelta
from decimal import Decimal

import httpx
import pytest
from fastapi.testclient import TestClient
from tests.core.session_store_conformance.support import (
    _open_store,
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.standstill_support import within
from tests.core.test_decided_approval_ends import _lose_after
from tests.core.test_finish_tool_approval import (
    NOW,
    REQUEST,
    SESSION,
    _another,
    _decided_then_died,
    _decides_and_dies,
    _Host,
)

import cayu.runtime._execution_profile_continuation as continuation
from cayu import EventType, Message, RunRequest
from cayu.approvals import (
    ToolApprovalDecision,
    ToolApprovalFinishRefusal,
    ToolApprovalFinishRefused,
    ToolApprovalRequest,
)
from cayu.budgets.base import BudgetLimit, BudgetPolicy, BudgetReservation
from cayu.budgets.pricing import ModelPrice, PriceBook
from cayu.cli.worker import _invoke_worker
from cayu.providers.base import ModelStreamEvent
from cayu.runtime._abandoned_session_recovery import _abandoned_execution
from cayu.runtime.orphaned_sessions import run_orphaned_session_reconciliation
from cayu.server import (
    ServerConfig,
    ServerLifecycleConfig,
    create_server,
)
from cayu.server._application import _start_orphaned_session_reconciliation
from cayu.sessions import (
    IncompleteSessionRecoveryRequest,
    InterruptSessionRequest,
    PendingActionQuery,
    SessionStatus,
)
from cayu.sessions._decided_approvals import (
    DECIDED_APPROVAL_FLAG,
    POSTGRES_DECIDED_APPROVALS_SQL,
    SQLITE_DECIDED_APPROVALS_SQL,
)
from cayu.sessions.execution import _ExecutionOwner
from cayu.sessions.pending_action_contracts import PendingActionDecision
from cayu.sessions.pending_actions import (
    pending_action_checkpoint_metrics,
    project_pending_action_checkpoint,
)
from cayu.storage.budget_ledger import SQLiteBudgetLedger
from cayu.tools.base import ToolEffect

__all__ = ["conformance_postgres_dsn", "session_store_case"]

ATTEMPT = "approval_automatic_attempt"
FINISHER = "cayu.runtime._stored_approval_finisher"
FINISH_TASK = "cayu-stored-approval-finish"
durable = pytest.mark.parametrize("session_store_case", ["sqlite", "postgres"], indirect=True)


@pytest.fixture
def sqlite_case(tmp_path):
    return "sqlite", tmp_path, None


async def _start(host, *, passes: float = 60.0) -> None:
    """What ``cayu serve`` and ``cayu worker`` run, for one pass and all it finds."""

    stop = asyncio.Event()
    read = host.app.session_store.list_decided_approvals

    async def reading():
        stop.set()
        return await read()

    host.app.session_store.list_decided_approvals = reading
    await run_orphaned_session_reconciliation(host.app, stop, interval_seconds=passes)
    host.app.session_store.list_decided_approvals = read


async def _cut_off(case, point, how: str) -> None:
    """A process that has taken the decision and ends at ``point``, or whose caller stops."""

    host = _Host(await _open_store(case))
    await host.ask()
    request = await host.request()
    if how == "killed":
        await host.resolve_and_die(request, point)
        return
    reached = asyncio.Event()

    async def decide() -> None:
        async with contextlib.aclosing(host.app.resolve_tool_approval(request)) as events:
            async for event in events:
                if event.type is point:
                    reached.set()
                    await asyncio.Event().wait()

    deciding = asyncio.create_task(decide())
    await reached.wait()
    deciding.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await deciding
    await host.app.aclose()


@durable
@pytest.mark.parametrize("point", [EventType.SESSION_RESUMED, EventType.TOOL_CALL_APPROVED])
@pytest.mark.parametrize("how", ["killed", "cancelled by its caller"])
def test_the_next_process_finishes_what_a_lost_one_left(session_store_case, point, how) -> None:
    async def scenario():
        await _cut_off(session_store_case, point, how)
        host = _another(session_store_case)
        if how == "killed":  # The test's own process lives, so its owner looks alive.
            await host.recover()
        await _start(host)
        session = await host.store.load(SESSION)
        if how == "cancelled by its caller":
            assert host.paid == [] and session.status is SessionStatus.INTERRUPTED
        else:
            assert host.paid == [{"amount": 1}] and session.status is SessionStatus.COMPLETED
            (_, resumed) = await host.events(EventType.SESSION_RESUMED)
            assert resumed.payload["resolved_by"]["subject"] == "ada"
            assert resumed.payload["finished_by"]["subject"] == "cayu:approval-recovery"
        await host.app.aclose()

    asyncio.run(scenario())


@durable
def test_a_killed_process_is_noticed_by_one_that_lives(session_store_case) -> None:
    async def scenario():
        host = _another(session_store_case)
        stop = asyncio.Event()
        loop = asyncio.create_task(
            run_orphaned_session_reconciliation(host.app, stop, interval_seconds=0.3)
        )
        await asyncio.sleep(0.1)
        decider = multiprocessing.get_context("spawn").Process(
            target=_decides_and_dies, args=(session_store_case,)
        )
        decider.start()
        await asyncio.to_thread(decider.join)
        assert decider.exitcode == 9
        async with asyncio.timeout(120):
            while (await host.store.load(SESSION)).status is not SessionStatus.COMPLETED:
                await asyncio.sleep(0.1)
        stop.set()
        await loop
        assert host.paid == [{"amount": 1}]
        await host.app.aclose()

    asyncio.run(scenario())


def test_a_denial_is_finished_too(sqlite_case) -> None:
    async def scenario():
        await _decided_then_died(sqlite_case, "claimed", "deny")
        host = _another(sqlite_case)
        await host.recover()
        await _start(host)
        assert host.paid == []
        (denied,) = await host.events(EventType.TOOL_CALL_APPROVAL_DENIED)
        assert denied.payload["resolved_by"]["subject"] == "ada"
        assert (await host.store.load(SESSION)).status is SessionStatus.COMPLETED
        await host.app.aclose()

    asyncio.run(scenario())


async def _held_elsewhere(host, *, seconds: float) -> None:
    """A process on another host, which nobody here can see die, still ends the paused run."""

    session = await host.store.load(SESSION)
    now = datetime.now(UTC)

    def hold(connection):
        select = "SELECT owner_json FROM cayu_session_execution_owners WHERE session_id = ?"
        ((stored,),) = connection.execute(select, (SESSION,)).fetchall()
        owner = _ExecutionOwner.model_validate_json(stored).model_copy(
            update={
                "owner_id": "another-host",
                "process_identity": None,
                "released": False,
                "run_epoch": session.run_epoch,
                "lease_expires_at": now + timedelta(seconds=seconds),
            }
        )
        connection.execute(
            "UPDATE cayu_session_execution_owners SET owner_json = ? WHERE session_id = ?",
            (owner.model_dump_json(), SESSION),
        )
        connection.commit()

    await host.store._run_write(hold)


@pytest.mark.parametrize("start", ["the method", "a server without passes"])
def test_a_single_start_says_what_an_earlier_run_still_holds(sqlite_case, start, caplog) -> None:
    caplog.set_level(logging.INFO, logger=FINISHER)

    async def scenario():
        await _decided_then_died(sqlite_case, "claimed")
        host = _another(sqlite_case)
        await host.recover()
        await _held_elsewhere(host, seconds=3600)
        before = await host.store.load_checkpoint(SESSION)
        if start == "the method":
            await host.app.finish_stored_approvals()
        else:
            lifecycle = ServerLifecycleConfig(orphaned_session_reconcile_interval_seconds=None)
            await _start_orphaned_session_reconciliation(host.app, lifecycle)
        (left,) = [line for line in caplog.messages if line.startswith("Left")]
        assert SESSION in left and "still finishing" in left
        assert host.paid == [] and await host.store.load_checkpoint(SESSION) == before
        await _held_elsewhere(host, seconds=-1)
        await host.app.finish_stored_approvals()
        assert host.paid == [{"amount": 1}]
        await host.app.aclose()

    asyncio.run(scenario())


class _Lost(Exception):
    pass


@pytest.mark.parametrize("effect", [ToolEffect.IDEMPOTENT, ToolEffect.EXTERNAL])
@pytest.mark.parametrize("processes", [2, 3])
def test_processes_that_start_at_once_run_the_call_once(sqlite_case, effect, processes) -> None:
    async def scenario():
        await _decided_then_died(sqlite_case, "claimed", effect=effect)
        hosts = [_another(sqlite_case, effect=effect) for _ in range(processes)]
        await hosts[0].recover()
        await asyncio.gather(*(host.app.finish_stored_approvals() for host in hosts))
        assert [paid for host in hosts for paid in host.paid] == [{"amount": 1}]
        assert (await hosts[0].store.load(SESSION)).status is SessionStatus.COMPLETED
        for host in hosts:
            await host.app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("effect", [ToolEffect.IDEMPOTENT, ToolEffect.EXTERNAL])
def test_a_finisher_lost_after_any_write_repeats_nothing(tmp_path, effect, capfd) -> None:
    async def lose_after(writes: int, hosts: dict) -> bool:
        case = "sqlite", tmp_path / str(writes), None
        request = await _decided_then_died(case, "claimed", effect=effect)
        first = hosts["first"] = _another(case, effect=effect)
        await first.recover()
        _lose_after(first, writes, case)
        await first.app.finish_stored_approvals()
        others = [_another(case, effect=effect) for _ in range(2)]
        hosts.update(zip(("second", "third"), others, strict=True))
        if first.dead:
            await others[0].recover()
        await asyncio.gather(*(host.app.finish_stored_approvals() for host in others))
        by_hand = hosts["by hand"] = _another(case, effect=effect)
        started = await by_hand.events(EventType.TOOL_CALL_STARTED)
        try:
            await by_hand.finish(request)
        except ToolApprovalFinishRefused as refused:
            assert refused.refusal is ToolApprovalFinishRefusal.ALREADY_STARTED and started
        paid = [paid for host in (first, *others, by_hand) for paid in host.paid]
        # Whoever is left finishes it, unless the lost process may have run it.
        assert paid == [{"amount": 1}] or (paid == [] and started), writes
        for host in (*others, by_hand):
            await host.app.aclose()
        return first.dead

    async def scenario():
        for writes in itertools.count():
            (tmp_path / str(writes)).mkdir()
            hosts: dict = {}
            store = tmp_path / str(writes) / "sessions.sqlite"
            # A round takes half a minute on a loaded machine; one once never ended.
            if not await within(
                300, lose_after(writes, hosts), hosts=hosts, store=store, capfd=capfd
            ):
                break
        assert writes > 5

    asyncio.run(scenario())


def test_a_call_that_ends_its_process_in_setup_is_tried_once(sqlite_case, caplog) -> None:
    caplog.set_level(logging.INFO, logger=FINISHER)

    async def scenario():
        request = await _decided_then_died(sqlite_case, "claimed", factory="static")
        stored = (await _another(sqlite_case).store.load_checkpoint(SESSION))[REQUEST]
        tried = []
        for _ in range(3):
            host = _another(sqlite_case, factory="static")
            await host.recover()
            environments = host.app._get_registered_environment("static")

            async def ends(_request, host=host):
                tried.append(host)
                await host.store.close()
                raise _Lost

            environments.factory.create = ends
            with contextlib.suppress(Exception):
                await _start(host)
        assert len(tried) == 1
        assert "a process that finished it by itself was lost" in caplog.text
        host = _another(sqlite_case, factory="static")
        checkpoint = await host.store.load_checkpoint(SESSION)
        assert checkpoint[ATTEMPT] == {"approval_id": request.approval_id}
        # An older release refuses a stored request with a field it doesn't know.
        assert checkpoint[REQUEST] == stored
        await host.finish(request)
        assert host.paid == [{"amount": 1}]
        assert ATTEMPT not in await host.store.load_checkpoint(SESSION)
        await host.app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("decision", ["approve", "deny"])
@pytest.mark.parametrize("staged", [False, True])
def test_a_start_after_an_update_of_cayu_finishes_it(
    sqlite_case, monkeypatch, decision, staged
) -> None:
    async def scenario():
        # A call with an outside effect has its result stored with its round first.
        effect = ToolEffect.EXTERNAL if staged else ToolEffect.IDEMPOTENT
        point = "staged" if staged else "claimed"
        await _decided_then_died(sqlite_case, point, decision, effect=effect)
        monkeypatch.setattr(continuation, "_runtime_version", lambda: "99.0.0")
        host = _another(sqlite_case, effect=effect)
        waiting = (await host.store.load_checkpoint(SESSION)).get("pending_tool_round") or {}
        assert bool(waiting.get("staged_terminals")) is staged
        # The loop recovers a lost run as a takeover, which accepts another version of Cayu.
        with _abandoned_execution(await host.store.load(SESSION)):
            await host.recover()
        await _start(host)
        assert (await host.store.load(SESSION)).status is SessionStatus.COMPLETED
        # A staged result is published, and its call isn't made again.
        assert host.paid == ([{"amount": 1}] if decision == "approve" and not staged else [])
        await host.app.aclose()

    asyncio.run(scenario())


async def _decide_several(case, names, **options) -> None:
    """One decision a minute, the last name first, each by a process that is lost."""

    for minute, name in enumerate(reversed(names)):
        host = _Host(await _open_store(case), now=NOW + timedelta(minutes=minute), **options)
        next_to_nothing = {"input_tokens": 1, "output_tokens": 0, "total_tokens": 1}
        host.asks[-1] = ModelStreamEvent.completed({"usage": next_to_nothing})
        host.provider._responses[0] = host.asks
        run = RunRequest(
            agent_name="payer", session_id=name, messages=[Message.text("user", "pay")]
        )
        async for _ in host.app.run(run):
            pass
        page = await host.store.query_pending_actions(PendingActionQuery(session_id=name))
        (action,) = page.actions
        request = ToolApprovalRequest(
            session_id=name,
            approval_id=action.approval_id,
            tool_round_id=action.round_id,
            tool_call_id=action.tool_call_id,
            decision=ToolApprovalDecision.APPROVE,
        )
        transition = host.app._runtime_session_store.apply_invocation_lifecycle_command

        async def claimed(command, host=host, transition=transition):
            await transition(command)
            await host.store.close()
            raise _Lost

        host.app._runtime_session_store.apply_invocation_lifecycle_command = claimed
        with pytest.raises(Exception):
            async for _ in host.app.resolve_tool_approval(request):
                pass


async def _recover(host, names) -> None:
    for name in names:
        await host.app.recover_incomplete_session(IncompleteSessionRecoveryRequest(session_id=name))
        assert (await host.store.load(name)).status is SessionStatus.INTERRUPTED


def _record_the_order(host, hang=None) -> list[str]:
    started: list[str] = []
    tool = host.app._agent_registry.registrations["payer"].tools["pay"].tool
    run = type(tool).run

    async def recorded(self, ctx, args):
        started.append(ctx.session_id)
        if hang is not None and ctx.session_id == "c":
            await hang()
        return await run(self, ctx, args)

    tool.run = recorded.__get__(tool)
    return started


def test_the_oldest_decision_starts_first(sqlite_case, caplog) -> None:
    caplog.set_level(logging.INFO, logger=FINISHER)

    async def scenario():
        await _decide_several(sqlite_case, ["a", "b", "c"])
        host = _another(sqlite_case, now=NOW + timedelta(minutes=5))
        host.provider._responses = [host.done] * 3
        await _recover(host, "abc")
        await _start(host)
        begun = [text for text in caplog.messages if text.startswith("Finishing")]
        assert [text[-2] for text in begun] == ["c", "b", "a"]
        for name in "abc":
            assert (await host.store.load(name)).status is SessionStatus.COMPLETED
        await host.app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("interval", [None, 3600.0])
@pytest.mark.parametrize(
    "where", ["before its claim", "in its access rule", "in its environment's setup", "in its call"]
)
def test_one_that_hangs_holds_up_nothing_else(sqlite_case, where, interval, caplog) -> None:
    caplog.set_level(logging.INFO, logger=FINISHER)

    async def prepared():
        await _decide_several(sqlite_case, ["a", "b", "c"], factory="static")
        host = _another(sqlite_case, now=NOW + timedelta(minutes=5), factory="static")
        await _recover(host, "abc")
        await host.app.aclose()

    asyncio.run(prepared())
    host = _another(sqlite_case, now=NOW + timedelta(minutes=5), factory="static")
    host.provider._responses = [host.done] * 2
    _hang_the_oldest(host, where)
    config = ServerConfig.local_development(
        lifecycle=ServerLifecycleConfig(
            orphaned_session_reconcile_interval_seconds=interval,
            interruption_shutdown_grace_seconds=1.0,
        )
    )

    def said(word):
        return {text[-2] for text in caplog.messages if text.startswith(word)}

    def status(name):
        return client.portal.call(host.store.load, name).status

    with TestClient(create_server(host.app, config=config)) as client:
        for _ in range(1200):
            if len(said("Finished")) == 2:
                break
            time.sleep(0.05)
        claimed = where != "before its claim"
        waits = SessionStatus.RUNNING if claimed else SessionStatus.INTERRUPTED
        assert host.paid == [{"amount": 1}] * 2
        assert [status(name) for name in "ab"] == [SessionStatus.COMPLETED] * 2
        # What a person sees of the one that hangs, and that they can end it.
        assert client.get("/api/sessions/c").json()["status"] == status("c") == waits
        assert said("Finishing") - said("Finished") == {"c"}
        if claimed:
            answer = client.post("/api/sessions/c/interrupt", json={"reason": "It hangs."})
            assert answer.status_code == 200, answer.text
            assert status("c") is SessionStatus.INTERRUPTED
        closing = time.monotonic()
    assert time.monotonic() - closing < 60


def _hang_the_oldest(host, where: str) -> None:
    hang = asyncio.Event().wait
    if where == "before its claim":
        load = host.app._runtime_session_store.load

        async def loading(session_id):
            # Only the finisher's own read: the server and this test read it too.
            if session_id == "c" and asyncio.current_task().get_name() == FINISH_TASK:
                await hang()
            return await load(session_id)

        host.app._runtime_session_store.load = loading
    elif where == "in its access rule":
        coordinator = host.app._recovery_coordinator
        require = coordinator._require_participant_execution

        async def requiring(session, context):
            if session.id == "c":
                await hang()
            return await require(session, context)

        coordinator._require_participant_execution = requiring
    elif where == "in its call":
        _record_the_order(host, hang)
    else:
        factory = host.app._get_registered_environment("static").factory
        create = factory.create

        async def creating(request):
            if request.session_id == "c":
                await hang()
            return await create(request)

        factory.create = creating


@pytest.mark.parametrize("reserves", [False, True])
def test_a_budget_used_up_by_them_together_repeats_none(sqlite_case, reserves) -> None:
    price = ModelPrice.fixed(
        provider_name="sequenced",
        model="test",
        input_per_million=Decimal("1"),
        output_per_million=Decimal("1"),
    )
    limit = BudgetLimit(
        scope="app",
        max_estimated_cost=Decimal("1.5"),
        pricing=PriceBook(prices=(price,)),
        allow_unpriced=not reserves,
        reservation=(
            BudgetReservation(max_input_tokens=1, max_output_tokens=1_000_000) if reserves else None
        ),
    )

    async def scenario():
        ledger = SQLiteBudgetLedger(sqlite_case[1] / "sessions.sqlite")
        options = {"budget_policy": BudgetPolicy(limits=(limit,)), "budget_ledger": ledger}
        await _decide_several(sqlite_case, ["a", "b", "c"], **options)
        host = _another(sqlite_case, now=NOW + timedelta(minutes=5), **options)
        million = {"input_tokens": 0, "output_tokens": 1_000_000, "total_tokens": 1_000_000}
        answer = [
            ModelStreamEvent.text_delta("Done."),
            ModelStreamEvent.completed({"usage": million}),
        ]
        host.provider._responses = [list(answer) for _ in range(3)]
        await _recover(host, "abc")
        started = _record_the_order(host)
        await _start(host)
        assert sorted(started) == ["a", "b", "c"]
        # Each request costs 1, and the cap is 1.5. Checked before each request, it stops those
        # that come after it was passed. Reserved before each request, it is never passed.
        requests = len(host.provider.requests)
        assert requests == 1 if reserves else 2 <= requests <= 3
        for name in started:
            last = (await host.store.load_events(name))[-1]
            stopped = last.payload.get("reason") == "limit_reached"
            assert stopped or last.type is EventType.SESSION_COMPLETED
        await _start(host)
        assert len(started) == 3 and len(host.provider.requests) == requests
        await host.app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("act", ["stopped", "closed", "repeated"])
def test_a_person_who_acts_first_is_not_overruled(sqlite_case, act) -> None:
    async def scenario():
        request = await _decided_then_died(sqlite_case, "claimed")
        host, person = _another(sqlite_case), _another(sqlite_case)
        if act != "stopped":
            await host.recover()
        read = host.app.session_store.list_decided_approvals

        async def then_a_person_acts():
            found = await read()
            assert [decided.session_id for decided in found] == [SESSION]
            if act == "closed":
                await person.app.close_session(SESSION, reason="Not needed any more.")
            elif act == "repeated":
                async for _ in person.app.resolve_tool_approval(request):
                    pass
            else:
                stop = InterruptSessionRequest(session_id=SESSION, reason="Wrong supplier.")
                with pytest.raises(TimeoutError):  # Nobody is left to confirm it; recovery does.
                    async for _ in person.app.interrupt_session(stop):
                        pass
                await person.recover()
            return found

        host.app.session_store.list_decided_approvals = then_a_person_acts
        await host.app.finish_stored_approvals()
        assert host.paid == []
        assert person.paid == ([{"amount": 1}] if act == "repeated" else [])
        await host.app.aclose()
        await person.app.aclose()

    asyncio.run(scenario())


@durable
def test_a_waiting_approval_shows_that_it_is_decided(session_store_case) -> None:
    async def scenario():
        host = _Host(await _open_store(session_store_case))
        await host.ask()
        page = await host.store.query_pending_actions(PendingActionQuery(session_id=SESSION))
        assert page.actions[0].decision is None and "decision" not in page.actions[0].model_dump()
        await host.resolve_and_die(await host.request(), "claimed")
        host = _another(session_store_case)
        await host.recover()
        page = await host.store.query_pending_actions(PendingActionQuery(session_id=SESSION))
        decision = page.actions[0].decision
        assert (decision.decision, decision.decided_by, decision.decided_at) == (
            ToolApprovalDecision.APPROVE,
            "ada",
            NOW,
        )
        # The memory store projects the same.
        projected = project_pending_action_checkpoint(await host.store.load_checkpoint(SESSION))
        assert PendingActionDecision.model_validate(projected["stored_decision"]) == decision
        # Over HTTP too, beside one that isn't decided and so has no such field.
        host.provider._responses = [host.asks]
        async for _ in host.app.run(
            RunRequest(agent_name="payer", session_id="b", messages=[Message.text("user", "pay")])
        ):
            pass
        lifecycle = ServerLifecycleConfig(finish_stored_approvals=False)
        server = create_server(host.app, config=ServerConfig.local_development(lifecycle=lifecycle))
        transport = httpx.ASGITransport(app=server)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            answer = await client.get("/api/pending-actions")
        assert answer.status_code == 200, answer.text
        shown = {action["session"]["id"]: action for action in answer.json()["actions"]}
        assert shown[SESSION]["decision"]["decision"] == "approve"
        assert shown[SESSION]["decision"]["decided_by"] == "ada"
        assert "decision" not in shown["b"]
        await host.app.aclose()

    asyncio.run(scenario())


def test_a_decision_an_older_release_stored_is_left_and_said(sqlite_case, caplog) -> None:
    caplog.set_level(logging.INFO, logger=FINISHER)

    async def scenario():
        await _decided_then_died(sqlite_case, "claimed")
        host = _another(sqlite_case)
        await host.recover()

        def older(_session, checkpoint, _now):
            return {key: value for key, value in checkpoint.items() if key != REQUEST}

        await host.store.transform_checkpoint_with_store_time(SESSION, older)
        kept = await host.store.load_checkpoint(SESSION)

        def unmarked(connection):  # As that release stored it.
            flags = pending_action_checkpoint_metrics(kept)[2] & ~DECIDED_APPROVAL_FLAG
            connection.execute("UPDATE cayu_checkpoints SET pending_action_flags = ?", (flags,))
            connection.commit()

        await host.store._run_write(unmarked)
        assert await host.store.list_decided_approvals() == []
        stop = asyncio.Event()
        loop = asyncio.create_task(
            run_orphaned_session_reconciliation(host.app, stop, interval_seconds=0.2)
        )
        async with asyncio.timeout(60):  # The second pass meets it.
            while "stored without a copy" not in caplog.text:
                await asyncio.sleep(0.05)
        await asyncio.sleep(1)
        stop.set()
        await loop
        assert caplog.text.count("stored without a copy") == 1
        assert host.paid == [] and await host.store.load_checkpoint(SESSION) == kept
        await host.app.aclose()

    asyncio.run(scenario())


def test_a_store_that_cannot_list_them_has_none_finished(sqlite_case, caplog) -> None:
    async def scenario():
        request = await _decided_then_died(sqlite_case, "claimed")
        host = _another(sqlite_case)
        await host.recover()

        async def cannot():
            raise NotImplementedError

        host.app.session_store.list_decided_approvals = cannot
        stop, passes = asyncio.Event(), []
        reconcile = host.app.reconcile_orphaned_sessions

        async def counted(**options):
            passes.append(await reconcile(**options))
            if len(passes) == 3:
                stop.set()
            return passes[-1]

        host.app.reconcile_orphaned_sessions = counted
        await run_orphaned_session_reconciliation(host.app, stop, interval_seconds=0.05)
        # The passes met it, and it is still there for a person.
        assert host.app._session_abandonment.decided_approvals and host.paid == []
        await host.finish(request)
        assert host.paid == [{"amount": 1}]
        await host.app.aclose()

    asyncio.run(scenario())


MANY = 3000


@durable
def test_a_start_reads_one_statement_on_the_index(session_store_case) -> None:
    kind = session_store_case[0]

    async def scenario():
        host = _Host(await _open_store(session_store_case))
        await host.ask()
        if kind == "sqlite":

            def plan(connection):
                rows = connection.execute(f"EXPLAIN QUERY PLAN {SQLITE_DECIDED_APPROVALS_SQL}")
                return " ".join(str(row[3]) for row in rows)

            text = await host.store._run_read(plan)
            assert "USING INDEX idx_cayu_checkpoints_pending_action_counts" in text or (
                "USING COVERING INDEX idx_cayu_checkpoints_pending_action_counts" in text
            )
            assert "SEARCH cayu_sessions" in text and "SCAN cayu_sessions" not in text
        else:
            async with host.store._ready_connection() as connection, connection.cursor() as cur:
                await cur.execute(
                    "SELECT column_name FROM information_schema.columns "
                    "WHERE table_name = 'cayu_sessions' AND is_generated = 'NEVER'"
                )
                names = [row[0] for row in await cur.fetchall()]
                values = [
                    "'other-' || n" if name in ("id", "instance_id") else name for name in names
                ]
                await cur.execute(
                    f"INSERT INTO cayu_sessions ({', '.join(names)}) SELECT {', '.join(values)} "
                    f"FROM cayu_sessions, generate_series(1, {MANY}) AS n"
                )
                await cur.execute(
                    "INSERT INTO cayu_checkpoints (session_id, state, updated_at) "
                    "SELECT id, '{}'::jsonb, updated_at FROM cayu_sessions WHERE id LIKE 'other-%'"
                )
                await cur.execute("ANALYZE cayu_checkpoints")
                await cur.execute("ANALYZE cayu_sessions")
                await cur.execute(f"EXPLAIN {POSTGRES_DECIDED_APPROVALS_SQL}")
                text = " ".join(str(row[0]) for row in await cur.fetchall())
            assert "idx_cayu_checkpoints_pending_control_action" in text, text
            assert "Seq Scan" not in text, text
        assert await host.store.list_decided_approvals() == []
        await host.app.aclose()

    asyncio.run(scenario())


def test_an_idle_server_reads_once_more_and_never_again(sqlite_case) -> None:
    async def reads(finish: bool) -> tuple[int, int]:
        host = _another(sqlite_case)
        counted, passes = [0], [0]
        for name in ("_run_read", "_run_write"):
            run = getattr(host.store, name)

            async def counting(statement, run=run):
                counted[0] += 1
                return await run(statement)

            setattr(host.store, name, counting)
        reconcile = host.app.reconcile_orphaned_sessions
        stop = asyncio.Event()

        async def one_pass(**options):
            passes[0] += 1
            if passes[0] == 4:
                stop.set()
            return await reconcile(**options)

        host.app.reconcile_orphaned_sessions = one_pass
        await run_orphaned_session_reconciliation(
            host.app, stop, interval_seconds=0.01, finish_stored_approvals=finish
        )
        await host.app.aclose()
        return counted[0], passes[0]

    async def scenario():
        host = _Host(await _open_store(sqlite_case))
        await host.ask()
        await host.app.aclose()
        without, passes = await reads(False)
        assert await reads(True) == (without + 1, passes)

    asyncio.run(scenario())


@pytest.mark.parametrize("interval", [None, 3600.0])
@pytest.mark.parametrize("finish", [True, False])
def test_a_server_finishes_it_when_it_starts_unless_told_not_to(
    sqlite_case, interval, finish
) -> None:
    async def prepared():
        await _decided_then_died(sqlite_case, "claimed")
        host = _another(sqlite_case)
        await host.recover()
        await host.app.aclose()

    asyncio.run(prepared())
    host = _another(sqlite_case)
    config = ServerConfig.local_development(
        lifecycle=ServerLifecycleConfig(
            orphaned_session_reconcile_interval_seconds=interval, finish_stored_approvals=finish
        )
    )
    with TestClient(create_server(host.app, config=config)) as client:
        for _ in range(600 if finish else 20):
            session = client.portal.call(host.store.load, SESSION)
            if session.status is SessionStatus.COMPLETED:
                break
            time.sleep(0.05)
    assert (session.status is SessionStatus.COMPLETED) is finish
    assert host.paid == ([{"amount": 1}] if finish else [])


def test_a_worker_finishes_it_when_it_starts(sqlite_case) -> None:
    async def scenario():
        await _decided_then_died(sqlite_case, "claimed")
        host = _another(sqlite_case)
        await host.recover()

        async def until_finished(app, stop):
            async with asyncio.timeout(60):
                while (await host.store.load(SESSION)).status is not SessionStatus.COMPLETED:
                    await asyncio.sleep(0.05)

        await _invoke_worker(
            until_finished,
            host.app,
            name="payer",
            shutdown_grace_seconds=5,
            orphaned_session_reconcile_interval_seconds=600,
        )
        assert host.paid == [{"amount": 1}]

    asyncio.run(scenario())

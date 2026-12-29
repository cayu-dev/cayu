"""Only a run that the shutdown itself cut off is finished by the next process.

A call that its caller stopped waits for a person, whatever else happened to the process.
"""

from __future__ import annotations

import asyncio
import contextlib
import itertools
import logging
from collections.abc import Callable
from typing import Any

import httpx
import pytest
from tests.core.session_store_conformance.support import (
    _open_store,
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_finish_tool_approval import SESSION, _another, _decided_then_died, _Host

from cayu import EventType
from cayu.cli.project import close_project_app
from cayu.runtime import _session_drives
from cayu.runtime._session_drives import drive_session
from cayu.runtime.orphaned_sessions import run_orphaned_session_reconciliation
from cayu.server import ServerConfig, ServerLifecycleConfig, create_server
from cayu.sessions import SessionStatus

__all__ = ["conformance_postgres_dsn", "session_store_case"]

durable = pytest.mark.parametrize("session_store_case", ["sqlite", "postgres"], indirect=True)
STAYS = asyncio.Event  # What never ends by itself.


@pytest.fixture
def sqlite_case(tmp_path):
    return "sqlite", tmp_path, None


def _hold_the_claims_answer(host) -> tuple[asyncio.Event, asyncio.Event]:
    """The claim is stored, and its answer arrives only when the test lets it."""

    stored, answer = asyncio.Event(), asyncio.Event()
    apply = host.app._runtime_session_store.apply_invocation_lifecycle_command

    async def held(command):
        result = await apply(command)
        stored.set()
        await answer.wait()
        return result

    host.app._runtime_session_store.apply_invocation_lifecycle_command = held
    return stored, answer


def _hang_in_setup(host) -> asyncio.Event:
    """The call is claimed, and its environment's setup never ends."""

    entered = asyncio.Event()

    async def hangs(_request):
        entered.set()
        await STAYS().wait()

    host.app._get_registered_environment("static").factory.create = hangs
    return entered


async def _asked(case, *, hang: bool = True) -> tuple[_Host, asyncio.Event]:
    host = _Host(await _open_store(case), factory="static" if hang else None)
    await host.ask()
    return host, _hang_in_setup(host) if hang else asyncio.Event()


async def _why_it_stopped(host) -> str:
    async with asyncio.timeout(60):
        while (await host.store.load(SESSION)).status is not SessionStatus.INTERRUPTED:
            await asyncio.sleep(0.02)
        while len(stops := await host.events(EventType.SESSION_INTERRUPTED)) < 2:
            await asyncio.sleep(0.02)
    return stops[-1].payload["reason"]


async def _paid_by_the_next_process(case, factory="static") -> list:
    host = _another(case, factory=factory)
    await host.recover()
    await host.app.finish_stored_approvals()
    await host.app.aclose()
    return host.paid


@contextlib.asynccontextmanager
async def _served(host, entered):
    """A server that has taken the decision over HTTP; ends with its shutdown."""

    lifecycle = ServerLifecycleConfig(
        orphaned_session_reconcile_interval_seconds=None,
        interruption_shutdown_grace_seconds=0.5,
        knowledge_publication_shutdown_grace_seconds=0.1,
    )
    server = create_server(host.app, config=ServerConfig.local_development(lifecycle=lifecycle))
    client = httpx.AsyncClient(transport=httpx.ASGITransport(app=server), base_url="http://test")
    async with server.router.lifespan_context(server), client:
        listed = await client.get("/api/pending-actions")
        assert listed.status_code == 200, listed.text
        (action,) = listed.json()["actions"]
        body = {
            "session_id": action["session"]["id"],
            "approval_id": action["approval_id"],
            "tool_round_id": action["round_id"],
            "tool_call_id": action["tool_call_id"],
            "decision": "approve",
        }
        request = asyncio.create_task(client.post("/api/tool-approvals/resolve", json=body))
        async with asyncio.timeout(60):
            await entered.wait()
        try:
            yield request
        except BaseException:
            request.cancel()
            raise
    request.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await request


def _driver() -> asyncio.Task:
    (drive,) = _session_drives._DRIVES
    return drive.task


async def _disconnect(request) -> None:
    request.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await request


@durable
@pytest.mark.parametrize("client", ["stays", "left before", "leaves during"])
def test_a_shutdown_cuts_off_a_decision_made_over_http(session_store_case, client) -> None:
    async def scenario():
        host, entered = await _asked(session_store_case)
        leaving = None
        async with _served(host, entered) as request:
            if client == "left before":
                await _disconnect(request)
                await asyncio.sleep(0.1)
                # The client only listened: what the person decided goes on.
                assert (await host.store.load(SESSION)).status is SessionStatus.RUNNING
            elif client == "leaves during":

                async def leave():
                    while host.app.lifecycle_state == "open":
                        await asyncio.sleep(0.01)
                    await _disconnect(request)
                    assert not _driver().done()

                leaving = asyncio.create_task(leave())
        if leaving is not None:
            await leaving
        assert await _why_it_stopped(host) == "application_shutdown"
        assert await _paid_by_the_next_process(session_store_case) == [{"amount": 1}]

    asyncio.run(scenario())


@pytest.mark.parametrize("when", ["before", "during its grace", "with the cut", "without a cut"])
def test_another_cancellation_of_that_run_wins(sqlite_case, monkeypatch, when) -> None:
    async def scenario():
        host, entered = await _asked(sqlite_case)
        if when == "without a cut":  # What the end of the event loop does.
            monkeypatch.setattr(
                "cayu.server._application.cut_off_drives", lambda _app: asyncio.sleep(0)
            )
        async with _served(host, entered):
            driver = _driver()
            if when == "before":
                driver.cancel()
            elif when == "during its grace":

                async def later():
                    while host.app.lifecycle_state == "open":
                        await asyncio.sleep(0.01)
                    driver.cancel()

                other = asyncio.create_task(later())
            elif when == "with the cut":

                async def together():
                    while not driver.cancelling():
                        await asyncio.sleep(0)
                    driver.cancel()

                other = asyncio.create_task(together())
        if when == "without a cut":
            driver.cancel()
        elif when != "before":
            await other
        assert await _why_it_stopped(host) == "event_stream_closed"
        assert await _paid_by_the_next_process(sqlite_case) == []

    asyncio.run(scenario())


@pytest.mark.parametrize("shutdown", ["none", "during", "after"])
@pytest.mark.parametrize("how", ["cancels", "runs out of time", "closes", "breaks out"])
def test_what_its_caller_stopped_waits_for_a_person(sqlite_case, how, shutdown) -> None:
    async def scenario():
        inside = how in {"cancels", "runs out of time"}
        host, entered = await _asked(sqlite_case, hang=inside)
        request, go, limit = await host.request(), asyncio.Event(), asyncio.timeout(None)

        async def call() -> None:
            stream = host.app.resolve_tool_approval(request)
            if inside:  # It waits in the run itself, else between two of its events.
                with contextlib.suppress(TimeoutError):
                    async with limit:
                        async for _ in stream:
                            pass
                return
            async for event in stream:
                if event.type is EventType.SESSION_RESUMED:
                    entered.set()
                    await go.wait()
                    break
            if how == "closes":
                await stream.aclose()

        calling = asyncio.create_task(call())
        await entered.wait()
        closing = None
        if shutdown != "none":
            grace = 60.0 if shutdown == "during" else 0.2
            closing = asyncio.create_task(close_project_app(host.app, timeout_s=grace))
            while host.app.lifecycle_state == "open":
                await asyncio.sleep(0)
            if shutdown == "after":
                await closing
                # Closing an application stops no caller: this run goes on.
                assert (await host.store.load(SESSION)).status is SessionStatus.RUNNING
        if how == "cancels":
            calling.cancel()
        elif how == "runs out of time":
            limit.reschedule(asyncio.get_running_loop().time())
        go.set()
        with contextlib.suppress(asyncio.CancelledError):
            await calling
        assert await _why_it_stopped(host) == "event_stream_closed"
        if closing is not None:
            await closing
        assert await _paid_by_the_next_process(sqlite_case, "static" if inside else None) == []

    asyncio.run(scenario())


def test_the_end_of_a_callers_own_event_loop_proves_nothing(sqlite_case) -> None:
    async def scenario():
        host, entered = await _asked(sqlite_case)
        request = await host.request()

        async def call() -> None:
            async for _ in host.app.resolve_tool_approval(request):
                pass

        calling.append(asyncio.create_task(call()))
        await entered.wait()
        await close_project_app(host.app, timeout_s=0.2)

    calling: list = []
    asyncio.run(scenario())  # Its end cancels the call.
    assert calling[0].cancelled()
    assert asyncio.run(_paid_by_the_next_process(sqlite_case)) == []


def test_a_shutdown_cuts_off_what_a_process_finishes_by_itself(sqlite_case) -> None:
    async def scenario():
        await _decided_then_died(sqlite_case, "claimed", factory="static")
        host = _another(sqlite_case, factory="static")
        await host.recover()
        entered = _hang_in_setup(host)
        loop = asyncio.create_task(run_orphaned_session_reconciliation(host.app, asyncio.Event()))
        async with asyncio.timeout(60):
            await entered.wait()
        loop.cancel()  # As a server does, before it closes the application.
        with contextlib.suppress(asyncio.CancelledError):
            await loop
        await close_project_app(host.app, timeout_s=0.2)
        assert not _session_drives._DRIVES
        # It was the one automatic attempt, and the shutdown doesn't use it up.
        assert await _paid_by_the_next_process(sqlite_case) == [{"amount": 1}]

    asyncio.run(scenario())


@durable
@pytest.mark.parametrize("who", ["over http", "by itself"])
@pytest.mark.parametrize("another", [None, "before the cut", "after the cut"])
def test_a_claim_under_way_belongs_to_the_run_that_is_cut_off(
    session_store_case, who, another
) -> None:
    """The run's epoch is known only when the claim answers, after the shutdown's cut."""

    async def answer_after_the_cut(answer) -> None:
        driver = _driver()
        if another == "before the cut":
            driver.cancel()
        else:
            while not driver.cancelling():
                await asyncio.sleep(0)
            if another == "after the cut":
                driver.cancel()
        await asyncio.sleep(0.05)
        assert not driver.done()
        answer.set()

    async def scenario():
        if who == "over http":
            host, _ = await _asked(session_store_case, hang=False)
            stored, answer = _hold_the_claims_answer(host)
            async with _served(host, stored):
                answering = asyncio.create_task(answer_after_the_cut(answer))
                if another == "before the cut":
                    await answering
        else:
            await _decided_then_died(session_store_case, "claimed")
            host = _another(session_store_case)
            await host.recover()
            stored, answer = _hold_the_claims_answer(host)
            finishing = asyncio.create_task(host.app.finish_stored_approvals())
            async with asyncio.timeout(60):
                await stored.wait()
            answering = asyncio.create_task(answer_after_the_cut(answer))
            if another == "before the cut":
                await answering
            await close_project_app(host.app, timeout_s=0.2)
            await finishing
        await answering
        assert host.paid == []
        stopped = "application_shutdown" if another is None else "event_stream_closed"
        assert await _why_it_stopped(host) == stopped
        paid = await _paid_by_the_next_process(session_store_case, None)
        assert paid == ([{"amount": 1}] if another is None else [])

    asyncio.run(scenario())


async def _decide(case, who) -> tuple[_Host, Callable[[], asyncio.Task[Any]]]:
    """A process, and what makes it carry out the decision: a server's stream, or itself."""

    if who == "by itself":
        await _decided_then_died(case, "claimed")
        host = _another(case)
        await host.recover()
        return host, lambda: asyncio.create_task(host.app.finish_stored_approvals())
    host = _Host(await _open_store(case))
    await host.ask()
    stream = host.app.resolve_tool_approval(await host.request())

    async def pump() -> None:
        async with contextlib.aclosing(stream) as events:
            async for _ in events:
                pass

    return host, lambda: drive_session(host.app, pump())


async def _shut_down_when(host, start, reached: asyncio.Event, answer: asyncio.Event) -> bool:
    """Shut down while something waits. False: the decision was carried out before that."""

    running, waiting = start(), asyncio.create_task(reached.wait())
    await asyncio.wait({running, waiting}, return_when=asyncio.FIRST_COMPLETED)
    waiting.cancel()
    if not reached.is_set():
        await running
        return False
    (drive,) = _session_drives._DRIVES
    closing = asyncio.create_task(close_project_app(host.app, timeout_s=0.05))
    while not closing.done() and not drive.cut_off:
        await asyncio.sleep(0.005)
    answer.set()
    await closing
    if not drive.cut_off:  # The end of the event loop does this.
        drive.task.cancel()
    await asyncio.gather(running, drive.task, return_exceptions=True)
    return True


async def _next_process(case) -> _Host:
    host = _another(case)
    await host.recover()
    await host.app.finish_stored_approvals()
    return host


@pytest.mark.parametrize("who", ["over http", "by itself"])
@pytest.mark.parametrize("held", ["refused", "answer lost"])
def test_a_shutdown_at_any_write_of_a_decision_loses_and_repeats_nothing(
    tmp_path, who, held
) -> None:
    async def shut_down_at(number: int) -> bool:
        """Whether the call had started by then."""

        case = "sqlite", tmp_path / str(number), None
        case[1].mkdir()
        first, start = await _decide(case, who)
        writes, reached, answer = itertools.count(1), asyncio.Event(), asyncio.Event()
        write = first.store._run_write

        async def hold(*args, **kwargs):
            if next(writes) != number:
                return await write(*args, **kwargs)
            if held == "answer lost":
                await write(*args, **kwargs)
            reached.set()
            await answer.wait()
            raise RuntimeError(held)

        first.store._run_write = hold
        assert await _shut_down_when(first, start, reached, answer)
        del first.store._run_write
        started = bool(await first.events(EventType.TOOL_CALL_STARTED))
        assert await _why_it_stopped(first) == "application_shutdown"
        assert "approval_resolution_request" in await first.store.load_checkpoint(SESSION)
        second = await _next_process(case)
        paid = [*first.paid, *second.paid]
        waits = "pending_tool_approval" in await second.store.load_checkpoint(SESSION)
        assert paid == [{"amount": 1}] or (paid == [] and started and waits), number
        await second.app.aclose()
        return started

    async def scenario():
        # From there on the call may have run, and nothing repeats it.
        for number in itertools.count(1):
            async with asyncio.timeout(300):
                if await shut_down_at(number):
                    break
        assert number > 5

    asyncio.run(scenario())


@pytest.mark.parametrize("who", ["over http", "by itself"])
def test_a_shutdown_at_any_read_before_the_claim(tmp_path, who) -> None:
    async def shut_down_at(number: int) -> bool:
        case = "sqlite", tmp_path / str(number), None
        case[1].mkdir()
        first, start = await _decide(case, who)
        before = await first.store.load(SESSION)
        reads, reached, answer = itertools.count(1), asyncio.Event(), asyncio.Event()
        read = first.store._run_read

        async def hold(*args, **kwargs):
            if _session_drives._DRIVE.get() is not None and next(reads) == number:
                reached.set()
                await answer.wait()
            return await read(*args, **kwargs)

        first.store._run_read = hold
        assert await _shut_down_when(first, start, reached, answer)
        del first.store._run_read
        kept = await first.store.load_checkpoint(SESSION)
        claimed = (await first.store.load(SESSION)).run_epoch > before.run_epoch
        second = await _next_process(case)
        paid = [*first.paid, *second.paid]
        # A person's decision is lost with its request, and the approval still waits.
        decided = "approval_resolution_request" in kept
        assert decided is (claimed or who == "by itself"), number
        assert paid == ([{"amount": 1}] if decided else []), number
        await second.app.aclose()
        return claimed

    async def scenario():
        for number in itertools.count(1):
            async with asyncio.timeout(300):
                if await shut_down_at(number):
                    break
        assert number > 5

    asyncio.run(scenario())


@pytest.mark.parametrize("who", ["over http", "by itself"])
@pytest.mark.parametrize("claim", ["refused", "taken by another", "taken, answer lost"])
def test_a_shutdown_while_the_claim_waits(sqlite_case, who, claim, caplog) -> None:
    """The store never answers again here, unlike a single write that fails."""

    caplog.set_level(logging.INFO, logger="cayu.runtime._stored_approval_finisher")

    async def scenario():
        first, start = await _decide(sqlite_case, who)
        reached, answer = asyncio.Event(), asyncio.Event()
        store = first.app._runtime_session_store
        apply = store.apply_invocation_lifecycle_command

        async def held(command):
            if claim == "taken, answer lost" and not reached.is_set():
                await apply(command)
            reached.set()
            await answer.wait()
            if claim != "taken by another":
                raise RuntimeError(claim)
            return await apply(command)

        request = None if who == "by itself" else await first.request()
        store.apply_invocation_lifecycle_command = held
        other, cut = _another(sqlite_case), asyncio.Event()

        async def compete() -> None:
            await reached.wait()
            if claim == "taken by another" and request is None:
                await other.app.finish_stored_approvals()
            elif claim == "taken by another":
                async for _ in other.app.resolve_tool_approval(request):
                    pass
            cut.set()

        competitor = asyncio.create_task(compete())
        assert await _shut_down_when(first, start, cut, answer)
        await competitor
        store.apply_invocation_lifecycle_command = apply
        second = await _next_process(sqlite_case)
        paid = [*first.paid, *other.paid, *second.paid]
        waits = "pending_tool_approval" in await second.store.load_checkpoint(SESSION)
        lost = "a process that finished it by itself was lost" in caplog.text
        if (who, claim) == ("over http", "refused"):
            assert (paid, waits, lost) == ([], True, False)  # Nobody has decided it.
        elif (who, claim) == ("by itself", "taken, answer lost"):
            # Nothing could be stored after the claim: the same as a process that was killed.
            assert (paid, waits, lost) == ([], True, True)
        else:
            assert (paid, waits, lost) == ([{"amount": 1}], False, False)
        for host in (other, second):
            await host.app.aclose()

    asyncio.run(scenario())


def test_the_proof_is_for_one_run_of_one_session(sqlite_case) -> None:
    async def scenario():
        host, _entered = await _asked(sqlite_case)
        session = await host.store.load(SESSION)
        proven = {}

        async def run() -> None:
            _session_drives.decision_under_way(SESSION)
            identity = (session.instance_id, session.run_epoch)
            host.app._session_control.note_admitted_run(SESSION, identity)
            try:
                await STAYS().wait()
            except asyncio.CancelledError:
                proof = _session_drives.cut_off_by_shutdown
                for name, changed in {
                    "its own": {},
                    "a session it started": {"id": "child"},
                    "a session made again": {"instance_id": "another"},
                    "the next run": {"run_epoch": session.run_epoch + 1},
                }.items():
                    proven[name] = proof(session.model_copy(update=changed))
                asyncio.current_task().uncancel()  # As a run does that goes on.
                asyncio.current_task().cancel()
                asyncio.current_task().cancel()
                proven["stopped by another too"] = proof(session)

        with contextlib.suppress(asyncio.CancelledError):
            task = drive_session(host.app, run(), whole=True)
            await asyncio.sleep(0)
            await _session_drives.cut_off_drives(host.app)
            await task
        assert [name for name, holds in proven.items() if holds] == ["its own"]
        assert len(proven) == 5
        await host.app.aclose()

    asyncio.run(scenario())

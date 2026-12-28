"""A decided approval can always be brought to an end, wherever its process died.

The process is lost after every write between the stored decision and the resumed session, for
each decision and kind of round. Finishing it, or else the same request again, then completes
the session, and no call runs twice.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
from datetime import timedelta

import pytest
from tests.core.session_store_conformance.support import (
    _new_postgres_store,
    _open_store,
    _public_authority_alias_codec,
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_finish_tool_approval import (
    DECISION,
    NOW,
    SESSION,
    SQLiteSessionStore,
    _Delegating,
    _Died,
    _says,
)

from cayu import EventType, SessionStatus
from cayu.approvals import ToolApprovalFinishRefusal, ToolApprovalFinishRefused
from cayu.providers.base import ModelStreamEvent
from cayu.sessions.queries import SessionQuery

__all__ = ["conformance_postgres_dsn", "session_store_case"]

LATER = timedelta(minutes=2)
# What was decided, and how late the decision and its repeat come. It expires in a minute.
DECISIONS = {
    "approve": ("approve", timedelta(), timedelta()),
    "deny": ("deny", timedelta(), timedelta()),
    "approve after it expired": ("approve", LATER, LATER),
    "deny after it expired": ("deny", LATER, LATER),
    "approve before it expired": ("approve", timedelta(), LATER),
    "deny before it expired": ("deny", timedelta(), LATER),
    # Another process's clock is behind.
    "approve after it expired, then a slow clock": ("approve", LATER, timedelta()),
}
CALLS = {
    "pay": ("pay", {"amount": 1}),
    "subagent": ("subagent", {"agent": "child", "task": "work"}),
}
ROUNDS = {
    "a call": (["pay"], ["pay"]),
    "a subagent": (["subagent"], ["subagent"]),
    "a subagent and a sibling": (["subagent", "pay"], ["subagent", "pay"]),
    "a sibling and a subagent that needs no approval": (["pay", "subagent"], ["pay"]),
}
# Written through the runtime's store, and through the application's own.
RUNTIME_WRITES = (
    "apply_invocation_lifecycle_command",
    "publish_session_operation",
    "transform_checkpoint",
    "transform_checkpoint_with_store_time",
)
STORE_WRITES = ("replace_execution_deadline", "append_event", "append_events")


def _host(store, names, gated, now):
    asks = [
        ModelStreamEvent.tool_call(id=f"call-{name}", name=name, arguments=arguments)
        for name, arguments in (CALLS[name] for name in names)
    ]
    turns = [[*asks, ModelStreamEvent.completed()]] if now is NOW else []
    done = [_says("Done.") for _ in range(4)]
    return _Delegating(store, [*turns, *done], now=now, expires=60, gated=gated)


def _lose_after(host, writes: int, case):
    """Lose the process ``writes`` writes after the stored decision; returns how to do it now."""

    left, host.writes = [writes], []

    async def lose() -> None:
        host.dead = True
        if case[0] != "memory":  # That store lives on with its process: the run is lost.
            await host.store.close()
        raise _Died

    def cut(write):
        @functools.wraps(write)
        async def cut_after(*args, **kwargs):
            if host.dead:
                raise _Died
            result = await write(*args, **kwargs)
            host.writes.append(write.__name__)
            if DECISION in (await host.store.load_checkpoint(SESSION) or {}):
                if left[0] == 0:
                    await lose()
                left[0] -= 1
            return result

        return cut_after

    for store, names in (
        (host.app._runtime_session_store, RUNTIME_WRITES),
        (host.store, STORE_WRITES),
    ):
        for name in names:
            setattr(store, name, cut(getattr(store, name)))
    return lose


async def _die_after(host, request, writes: int, case) -> bool:
    """Decide in a process that is lost ``writes`` writes later; False once it resumed."""

    lose, resumed = _lose_after(host, writes, case), False
    try:
        async with contextlib.aclosing(host.app.resolve_tool_approval(request)) as events:
            async for event in events:
                if event.type is EventType.SESSION_RESUMED:
                    resumed = True
                    await lose()
    except Exception:
        if not host.dead:
            raise
    for name in STORE_WRITES:  # The next application uses the same one in memory.
        delattr(host.store, name)
    assert host.dead
    return not resumed


def _reopened(case, store):
    kind, folder, dsn = case
    codec = _public_authority_alias_codec()
    if kind == "memory":
        return store
    if kind == "sqlite":
        return SQLiteSessionStore(folder / "sessions.sqlite", public_authority_alias_codec=codec)
    return _new_postgres_store(dsn, public_authority_alias_codec=codec)


def _cases():
    """Every round where it matters whether a call runs; the rest in the one that has it all."""

    whole = "a subagent and a sibling"
    for decided in DECISIONS:
        yield "sqlite", decided, whole
        if decided in ("approve", "approve before it expired"):
            for round_ in ROUNDS:
                if round_ != whole:
                    yield "sqlite", decided, round_
        if decided in ("approve after it expired", "approve before it expired"):
            yield "memory", decided, whole
            yield "postgres", decided, whole


@pytest.mark.parametrize(
    ("session_store_case", "decided", "round_"), list(_cases()), indirect=["session_store_case"]
)
def test_a_decided_approval_ends_wherever_its_process_died(
    session_store_case, decided, round_
) -> None:
    _ends_wherever_its_process_died(session_store_case, decided, round_, finish=True)


@pytest.mark.parametrize("session_store_case", ["sqlite"], indirect=True)
@pytest.mark.parametrize("decided", ["approve before it expired", "deny before it expired"])
def test_the_same_decision_sent_again_after_the_expiry_ends_the_same(
    session_store_case, decided
) -> None:
    whole = "a subagent and a sibling"
    _ends_wherever_its_process_died(session_store_case, decided, whole, finish=False)


def _ends_wherever_its_process_died(session_store_case, decided, round_, *, finish: bool) -> None:
    names, gated = ROUNDS[round_]
    decision, at, repeated = DECISIONS[decided]

    async def lose_after(writes: int) -> bool:
        store = await _open_store(session_store_case)
        host = _host(store, names, gated, NOW)
        await host.ask()
        request = await host.request(decision)
        host.now = NOW + at
        more = await _die_after(host, request, writes, session_store_case)
        store = _reopened(session_store_case, store)
        after = _host(store, names, gated, NOW + repeated + timedelta(seconds=1))
        with contextlib.suppress(Exception):
            await after.recover()
        try:
            if finish:
                await after.finish(request)
            else:
                async for _ in after.app.resolve_tool_approval(request):
                    pass
        except ToolApprovalFinishRefused as refused:
            in_time = decided == "approve before it expired"
            memory = session_store_case[0] == "memory"
            assert in_time or memory, refused
            assert memory or refused.refusal is ToolApprovalFinishRefusal.EXPIRED
            async for _ in after.app.resolve_tool_approval(request):
                pass
        assert (await store.load(SESSION)).status is SessionStatus.COMPLETED
        children = (await store.list_sessions(SessionQuery(parent_session_id=SESSION))).sessions
        runs = decision == "approve" and at < timedelta(minutes=1)
        assert host.paid == []
        assert len(after.paid) == int(runs and "pay" in names)
        # A denial answers the whole round, a call that needed no approval too.
        assert len(children) == int(runs and "subagent" in names)
        expired = await after.events(EventType.TOOL_CALL_APPROVAL_EXPIRED)
        assert bool(expired) is (at > timedelta(minutes=1))
        await after.app.aclose()
        await store.delete_session(SESSION)
        for child in children:
            await store.delete_session(child.id)
        return more

    async def scenario():
        writes = 0
        while await lose_after(writes):
            writes += 1
        assert writes >= 2

    asyncio.run(scenario())

"""A failed approval continuation restores the interaction and owes its session event."""

from __future__ import annotations

import pytest
from tests.fault_injection import explore
from tests.fault_injection.harness import FaultKind
from tests.fault_injection.invariants import Invariant, Stage

from cayu.events import EventType
from cayu.runtime import _approval_publication
from cayu.sessions.records import SessionStatus

pytestmark = pytest.mark.fault_injection

_SCENARIO = explore.Scenario(
    "approval-close-fails",
    explore._streamed(lambda app, setup: explore.approve(app, explore.pending_approval(setup))),
    setup=explore._turn(explore.APPROVAL_PROMPT),
)
# Crash after the durable interaction pause, before the session event is written.
_SESSION_EVENT_WRITE = "store.append_event_and_claim_side_effect:enter#5"
_SESSION_EVENT_MISSING = "terminal-session-event-missing"


@pytest.fixture(autouse=True)
def failing_close(monkeypatch: pytest.MonkeyPatch) -> None:
    publish = _approval_publication.publish_approval_with_exact_replay

    async def fail_close(prepared, **kwargs):
        if prepared._request.kind == "approval-close":
            raise RuntimeError("fault-injection: approval close failed")
        return await publish(prepared, **kwargs)

    monkeypatch.setattr(_approval_publication, "publish_approval_with_exact_replay", fail_close)


@pytest.fixture(autouse=True)
def session_event_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """Also require an interrupted session's last resume to end in its session event."""

    store_violations = explore.store_violations

    async def with_session_event(store):
        found = await store_violations(store)
        session = await store.load(explore.SESSION_ID)
        if session is not None and session.status is SessionStatus.INTERRUPTED:
            types = [event.type for event in await store.load_events(explore.SESSION_ID)]
            resumed = max(
                (i for i, kind in enumerate(types) if kind is EventType.SESSION_RESUMED),
                default=-1,
            )
            if EventType.SESSION_INTERRUPTED not in types[resumed + 1 :]:
                found.append((_SESSION_EVENT_MISSING, "no SESSION_INTERRUPTED after the resume"))
        return found

    monkeypatch.setattr(explore, "store_violations", with_session_event)


def _recovered(result: explore.CaseResult, invariant: str) -> list[str]:
    return [
        violation.describe()
        for violation in result.violations
        if violation.stage == Stage.RECOVERED and violation.invariant == invariant
    ]


def test_the_crash_point_follows_the_interaction_decision() -> None:
    baseline = explore._run_isolated(_SCENARIO, None, None)
    points = explore.injection_points(baseline, FaultKind.CRASH)
    assert points.index("store.settle_session_invocation:enter#0") < points.index(
        _SESSION_EVENT_WRITE
    )
    assert baseline.events[-1] == "session.interrupted"
    assert not _recovered(baseline, _SESSION_EVENT_MISSING)
    assert explore.run_point(_SCENARIO, FaultKind.CRASH, _SESSION_EVENT_WRITE).reached


def test_a_failed_continuation_settles_its_resumed_interaction() -> None:
    result = explore._run_isolated(_SCENARIO, None, None)

    assert not _recovered(result, Invariant.INTERACTION_UNSETTLED)


def test_a_crash_after_the_restored_pause_keeps_its_session_event() -> None:
    result = explore.run_point(_SCENARIO, FaultKind.CRASH, _SESSION_EVENT_WRITE)

    assert result.reached
    assert not _recovered(result, _SESSION_EVENT_MISSING)
    assert not _recovered(result, Invariant.INTERACTION_UNSETTLED)


def test_the_paused_turn_counts_the_dispatched_tool(monkeypatch):
    check = explore.store_violations
    counts = []

    async def count_tools(store):
        events = await store.load_events(explore.SESSION_ID)
        if (
            events
            and events[-1].type is EventType.SESSION_INTERRUPTED
            and any(e.type is EventType.SESSION_RESUMED for e in events)
        ):
            assert [e.type for e in events[-3:]] == [
                EventType.INTERACTION_PAUSED,
                EventType.TURN_COMPLETED,
                EventType.SESSION_INTERRUPTED,
            ]
        resumed = max(
            (i for i, e in enumerate(events) if e.type is EventType.SESSION_RESUMED), default=-1
        )
        if resumed >= 0:
            counts.extend(
                e.payload["tool_call_count"]
                for e in events[resumed + 1 :]
                if e.type is EventType.TURN_COMPLETED
            )
        return await check(store)

    monkeypatch.setattr(explore, "store_violations", count_tools)
    explore._run_isolated(_SCENARIO, None, None)
    assert counts and set(counts) == {1}

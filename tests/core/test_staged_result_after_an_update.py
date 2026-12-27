"""A result that was staged before an update of Cayu is still published after it."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from functools import partial

import pytest
import tests.core.test_tool_approval_profile_adoption as profile_adoption_tests
from tests.core.test_finish_tool_approval import _Factory
from tests.core.test_foreground_subagent_recovery import _identity
from tests.core.test_tool_approval_profile_adoption import (
    _AdoptExplicitRequests,
    _app,
    _approve,
    _AskFirst,
    _collect,
    _FileBug,
    _intent,
    _pause,
    _Reporter,
    _use_cayu,
)

from cayu.applications import CayuApp
from cayu.approvals import ToolApprovalProfileAdoptionRefused
from cayu.approvals.tools import ToolApprovalDecision
from cayu.environments import EnvironmentSpec
from cayu.events import EventType
from cayu.execution_profiles import (
    EXECUTION_PROFILE_FINGERPRINT_FIELD,
    ExecutionProfilePolicyAction,
)
from cayu.providers.base import ModelStreamEvent
from cayu.runtime._tool_round_staging import _ToolRoundPublicationCoordinator
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
from cayu.sessions import PendingActionQuery
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import SessionStatus
from cayu.storage.sqlite import SQLiteSessionStore
from cayu.tools.policy import ToolPolicyDecision, ToolPolicyResult

FINGERPRINT = EXECUTION_PROFILE_FINGERPRINT_FIELD
NOW = datetime(2026, 10, 1, tzinfo=UTC)


class _AskForAMinute(_AskFirst):
    async def authorize(self, request):
        asked = await super().authorize(request)
        return asked.model_copy(update={"approval_expires_in_seconds": 60})


def _store(kind, tmp_path):
    return InMemorySessionStore() if kind == "memory" else SQLiteSessionStore(tmp_path / "s.sqlite")


def _lose_the_first(store, event_type):
    """The first public append of ``event_type`` fails, so its result stays staged."""

    lost = []
    append, append_many = store.append_event, store.append_events

    def lose(events):
        if not lost and any(event.type is event_type for event in events):
            lost.append(True)
            raise ConnectionError("the process stopped before the result was published")

    async def one(session_id, event):
        lose([event])
        return await append(session_id, event)

    async def many(session_id, events):
        lose(events)
        return await append_many(session_id, events)

    store.append_event, store.append_events = one, many
    return lost


async def _staged(monkeypatch, store, tool, decision="approve"):
    """Decide under one version; its result is staged and its process lost."""

    _use_cayu(monkeypatch, "0.15.0")
    original = _app(store, tool=tool)
    request = _approve(await _pause(original)).model_copy(
        update={"decision": ToolApprovalDecision(decision)}
    )
    approved = decision == "approve"
    lost = _lose_the_first(
        store, EventType.TOOL_CALL_COMPLETED if approved else EventType.TOOL_CALL_APPROVAL_DENIED
    )
    await _collect(original.resolve_tool_approval(request))
    assert lost
    pending = (await store.load_checkpoint("bug-report"))["pending_tool_round"]
    [stage] = pending["staged_terminals"]
    return request, lost, stage["event"]


async def _published(store, stage):
    [event] = [e for e in await store.load_events("bug-report") if e.id == stage["id"]]
    assert event.payload[FINGERPRINT] == stage["payload"][FINGERPRINT]
    return event


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
@pytest.mark.parametrize("decision", ["approve", "deny"])
@pytest.mark.parametrize("updates", [1, 2])
def test_a_staged_result_is_published_under_the_profile_it_ran_with(
    monkeypatch, tmp_path, kind, decision, updates
) -> None:
    async def scenario():
        store, tool = _store(kind, tmp_path), _FileBug()
        request, lost, stage = await _staged(monkeypatch, store, tool, decision)
        for update in range(1, updates + 1):
            _use_cayu(monkeypatch, f"0.15.{update}")
            if update < updates:  # It is lost again after it adopted the update.
                lost.clear()
            events = await _collect(_app(store, tool=tool).resolve_tool_approval(request))
        assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload.get("error")
        assert (await store.load("bug-report")).status is SessionStatus.COMPLETED
        assert len(tool.calls) == int(decision == "approve")
        await _published(store, stage)

    asyncio.run(scenario())


@pytest.mark.parametrize("kind", ["memory", "sqlite"])
@pytest.mark.parametrize("updates", [1, 2])
def test_the_staged_denial_of_an_approval_that_came_late_is_published_too(
    monkeypatch, tmp_path, kind, updates
) -> None:
    async def scenario():
        store, tool, now = _store(kind, tmp_path), _FileBug(), [NOW]

        def app():
            # The approvals of this app expire, by a clock that the test moves.
            with monkeypatch.context() as patched:
                timed = partial(CayuApp, clock=lambda: now[0])
                patched.setattr(profile_adoption_tests, "CayuApp", timed)
                return _app(store, tool=tool, tool_policy=_AskForAMinute())

        _use_cayu(monkeypatch, "0.15.0")
        original = app()
        request = _approve(await _pause(original))
        now[0] += timedelta(minutes=2)
        lost = _lose_the_first(store, EventType.TOOL_CALL_APPROVAL_DENIED)
        await _collect(original.resolve_tool_approval(request))
        assert lost
        pending = (await store.load_checkpoint("bug-report"))["pending_tool_round"]
        [stage] = pending["staged_terminals"]
        event_types = [event.type for event in await store.load_events("bug-report")]
        assert EventType.TOOL_CALL_APPROVAL_EXPIRED in event_types
        for update in range(1, updates + 1):
            _use_cayu(monkeypatch, f"0.15.{update}")
            if update < updates:
                lost.clear()
            events = await _collect(app().resolve_tool_approval(request))
        assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload.get("error")
        assert tool.calls == []
        denied = await _published(store, stage["event"])
        assert denied.type is EventType.TOOL_CALL_APPROVAL_DENIED

    asyncio.run(scenario())


@pytest.mark.parametrize("decision", ["approve", "deny"])
def test_a_result_published_after_the_update_is_found_by_the_next_repeat(
    monkeypatch, tmp_path, decision
) -> None:
    async def scenario():
        store, tool = _store("sqlite", tmp_path), _FileBug()
        request, _, stage = await _staged(monkeypatch, store, tool, decision)
        _use_cayu(monkeypatch, "0.15.1")
        with monkeypatch.context() as patched:

            def lose(self, event_id):
                raise ConnectionError("the process stopped after the result was published")

            patched.setattr(_ToolRoundPublicationCoordinator, "terminal_published", lose)
            await _collect(_app(store, tool=tool).resolve_tool_approval(request))
        assert (await store.load("bug-report")).status is SessionStatus.INTERRUPTED
        await _published(store, stage)
        events = await _collect(_app(store, tool=tool).resolve_tool_approval(request))
        assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload.get("error")
        assert len(tool.calls) == int(decision == "approve")
        await _published(store, stage)

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "refusal",
    [ExecutionProfilePolicyAction.REJECT, ExecutionProfilePolicyAction.MIGRATION_REQUIRED],
)
@pytest.mark.parametrize("gap", [False, True])
def test_a_refused_adoption_in_between_breaks_no_link(monkeypatch, tmp_path, refusal, gap) -> None:
    async def scenario():
        store, tool = _store("sqlite", tmp_path), _FileBug()
        request, lost, stage = await _staged(monkeypatch, store, tool)
        _use_cayu(monkeypatch, "0.15.1")
        lost.clear()  # This one adopts, and is lost before it publishes the result.
        await _collect(_app(store, tool=tool).resolve_tool_approval(request))
        assert lost

        _use_cayu(monkeypatch, "0.15.2")
        asks = request.model_copy(update={"profile_adoption": _intent()})
        policy = _AdoptExplicitRequests(refusal)
        with pytest.raises(ExecutionProfileMismatchError):
            await _collect(
                _app(store, tool=tool, profile_policy=policy).resolve_tool_approval(asks)
            )
        decided = [
            event
            for event in await store.load_events("bug-report")
            if event.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
        ]
        # A rejection is an event of its own; a required migration is among the decisions.
        assert len(decided) == 1 + (refusal is ExecutionProfilePolicyAction.MIGRATION_REQUIRED)
        if gap:  # Without the first adoption nothing says where the second one came from.
            read = store.query_events

            async def without_the_first(query):
                return [r for r in await read(query) if r.event.id != decided[0].id]

            store.query_events = without_the_first
        events = await _collect(_app(store, tool=tool).resolve_tool_approval(request))
        assert len(tool.calls) == 1
        if gap:
            assert events[-1].type is EventType.SESSION_INTERRUPTED
            assert "execution profile owner" in events[-1].payload["error"]
            return
        assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload.get("error")
        await _published(store, stage)

    asyncio.run(scenario())


def _two_calls(request, calls=("a", "b")):
    if any(message.role == "tool" for message in request.messages):
        return [ModelStreamEvent.text_delta("Filed."), ModelStreamEvent.completed()]
    return [
        *(
            ModelStreamEvent.tool_call(id=f"call-{n}", name="file_bug", arguments={"title": n})
            for n in calls
        ),
        ModelStreamEvent.completed({"finish_reason": "tool_calls"}),
    ]


_ENDED = (EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED, EventType.TOOL_CALL_BLOCKED)


async def _half_run(monkeypatch, app, request) -> None:
    with monkeypatch.context() as patched:
        staged = _ToolRoundPublicationCoordinator._record_durable_stage

        def lose(self, stored):
            staged(self, stored)
            raise ConnectionError("the process stopped after the first call was staged")

        patched.setattr(_ToolRoundPublicationCoordinator, "_record_durable_stage", lose)
        await _collect(app.resolve_tool_approval(request))


class _ByTitle(_AskFirst):
    """Asks about every call, except for the titles that have an answer of their own."""

    def __init__(self, **answers) -> None:
        super().__init__()
        self._answers = answers

    @property
    def execution_profile_identity(self):
        named = super().execution_profile_identity
        return named.model_copy(update={"behavior_version": repr(self._answers)})

    async def authorize(self, request):
        return self._answers.get(request.arguments["title"]) or await super().authorize(request)


REFUSED = ToolPolicyResult(decision=ToolPolicyDecision.DENY, reason="Not this one.")
ASKS_ANOTHER = ToolPolicyResult(
    decision=ToolPolicyDecision.REQUIRE_APPROVAL, metadata={"desk": "treasury"}
)


def test_a_repeat_starts_only_the_calls_that_the_approval_was_about(monkeypatch, tmp_path) -> None:
    store, tool = _store("sqlite", tmp_path), _FileBug()

    async def scenario():
        three = staticmethod(partial(_two_calls, calls=("a", "b", "c")))
        monkeypatch.setattr(_Reporter, "_respond", three)
        app = _app(store, tool=tool, tool_policy=_ByTitle(b=REFUSED))
        request = _approve(await _pause(app))
        page = await store.query_pending_actions(PendingActionQuery(session_id="bug-report"))
        shown = [call.on_grant for call in page.actions[0].approval_calls]
        assert shown == ["eligible", "denied", "eligible"]
        await _half_run(monkeypatch, app, request)
        assert tool.calls == [{"title": "a"}]

        app = _app(store, tool=tool, tool_policy=_ByTitle(b=REFUSED))
        events = await _collect(app.resolve_tool_approval(request))
        assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload.get("error")
        assert tool.calls == [{"title": "a"}, {"title": "c"}]
        ended = {
            e.payload["tool_call_id"]: e.type
            for e in await store.load_events("bug-report")
            if e.type in _ENDED
        }
        assert ended["call-b"] is EventType.TOOL_CALL_BLOCKED

    asyncio.run(scenario())


@pytest.mark.parametrize("now", [REFUSED, ASKS_ANOTHER], ids=["refused", "another approval"])
def test_a_repeat_runs_no_call_that_the_policy_now_answers_differently(
    monkeypatch, tmp_path, now
) -> None:
    store, tool = _store("sqlite", tmp_path), _FileBug()

    async def scenario():
        monkeypatch.setattr(_Reporter, "_respond", staticmethod(_two_calls))
        app = _app(store, tool=tool, tool_policy=_ByTitle())
        request = _approve(await _pause(app))
        await _half_run(monkeypatch, app, request)

        changed = {"tool_policy": _ByTitle(b=now)}
        with pytest.raises(ExecutionProfileMismatchError):
            app = _app(store, tool=tool, **changed)
            await _collect(app.resolve_tool_approval(request))
        # Asked to adopt the new policy, it checks what is left of the round first.
        app = _app(store, tool=tool, profile_policy=_AdoptExplicitRequests(), **changed)
        asks = request.model_copy(update={"profile_adoption": _intent()})
        with pytest.raises(ToolApprovalProfileAdoptionRefused):
            await _collect(app.resolve_tool_approval(asks))
        assert tool.calls == [{"title": "a"}]

    asyncio.run(scenario())


@pytest.mark.parametrize("version", ["0.15.0", "0.15.1"])
@pytest.mark.parametrize("lost_again", [False, True])
@pytest.mark.parametrize("scope", ["static", "dynamic"])
def test_a_round_that_was_half_run_is_finished_by_a_repeat(
    monkeypatch, tmp_path, version, lost_again, scope
) -> None:
    def app():
        made = _app(store, tool=tool)
        spec = EnvironmentSpec(name=scope, execution_profile_identity=_identity(scope))
        made.register_environment_factory(spec, _Factory(scope), default=True)
        return made

    store, tool = _store("sqlite", tmp_path), _FileBug()

    async def scenario():
        monkeypatch.setattr(_Reporter, "_respond", staticmethod(_two_calls))
        _use_cayu(monkeypatch, "0.15.0")
        original = app()
        request = _approve(await _pause(original))
        await _half_run(monkeypatch, original, request)
        assert tool.calls == [{"title": "a"}]
        pending = (await store.load_checkpoint("bug-report"))["pending_tool_round"]
        stage = pending["staged_terminals"][0]["event"]

        _use_cayu(monkeypatch, version)
        if lost_again:  # Both results are published, and the approval isn't closed.
            with monkeypatch.context() as patched:
                published, ids = _ToolRoundPublicationCoordinator.terminal_published, []

                def lose_the_second(self, event_id):
                    published(self, event_id)
                    ids.append(event_id)
                    if len(ids) == 2:
                        raise ConnectionError("the process stopped before the approval closed")

                patched.setattr(
                    _ToolRoundPublicationCoordinator, "terminal_published", lose_the_second
                )
                await _collect(app().resolve_tool_approval(request))
            assert len(ids) == 2
        events = await _collect(app().resolve_tool_approval(request))
        assert events[-1].type is EventType.SESSION_COMPLETED, events[-1].payload.get("error")
        await _published(store, stage)
        ended = {
            e.payload["tool_call_id"]: (e.type, e.payload[FINGERPRINT])
            for e in await store.load_events("bug-report")
            if e.type in _ENDED
        }
        kinds = [ended["call-a"][0], ended["call-b"][0]]
        if scope == "static":  # The second call never started, so it runs now, once.
            assert kinds == [EventType.TOOL_CALL_COMPLETED] * 2
            assert tool.calls == [{"title": "a"}, {"title": "b"}]
        else:  # What the first one's secrets were is lost: nothing more is shown or run.
            assert kinds == [EventType.TOOL_CALL_FAILED, EventType.TOOL_CALL_BLOCKED]
            assert tool.calls == [{"title": "a"}]
        assert (ended["call-a"][1] != ended["call-b"][1]) is (version == "0.15.1")

    asyncio.run(scenario())


def test_a_staged_result_of_a_profile_nobody_adopted_is_still_refused(
    monkeypatch, tmp_path
) -> None:
    async def scenario():
        store, tool = _store("memory", tmp_path), _FileBug()
        request, _, stage = await _staged(monkeypatch, store, tool)

        def foreign(_session, checkpoint):
            [kept] = checkpoint["pending_tool_round"]["staged_terminals"]
            kept["event"]["payload"][FINGERPRINT] = "f" * 64
            return checkpoint

        await store.transform_checkpoint("bug-report", foreign)
        _use_cayu(monkeypatch, "0.15.1")
        events = await _collect(_app(store, tool=tool).resolve_tool_approval(request))
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        assert "execution profile" in events[-1].payload["error"]
        assert stage["id"] not in {e.id for e in await store.load_events("bug-report")}

    asyncio.run(scenario())

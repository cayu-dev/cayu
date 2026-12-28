"""Closing a session that waits on a person ends it as failed and keeps its history."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from tests.server.test_server_inbox import (
    _app,
    _as,
    _authenticate,
    _items,
    _pause,
    _portal,
    _respond,
    _settle,
)

from cayu import EventType, Message, ResumeRequest, RunRequest, SessionStatus
from cayu._application_provider_registry import ProviderNotRegistered
from cayu.approvals.actors import ResolutionActor
from cayu.server import ServerConfig, create_server
from cayu.sessions.records import SessionClosedConflict, SessionStatusConflict


def _client(app) -> TestClient:
    return TestClient(create_server(app, config=ServerConfig.protected(_authenticate)))


def _close(client: TestClient, session_id: str, person: str, **body):
    return client.post(f"/api/sessions/{session_id}/close", json=body, headers=_as(person))


@pytest.mark.parametrize(
    ("agent", "kind", "field"),
    [("asker", "question", "input_id"), ("approver", "approval", "approval_id")],
)
def test_closing_a_waiting_session_fails_it_and_clears_its_inbox_item(agent, kind, field) -> None:
    app = _app()
    with _client(app) as client:
        _pause(client, app, "waiting", agent)
        [item] = _items(client, "signer")
        assert item["kind"] == kind
        transcript_before = _portal(client).call(app.session_store.load_transcript, "waiting")

        closed = _close(client, "waiting", "signer", reason="Stranded by an old release.")
        assert closed.status_code == 200, closed.text
        body = closed.json()
        assert body["session"]["status"] == "failed"
        assert "closed" in body["actions"]

        assert _items(client, "signer") == []
        state = client.get(f"/api/inbox/{item['id']}", headers=_as("bystander"))
        assert state.status_code == 200, state.text
        settlement = state.json()["settlement"]
        assert (settlement["decision"], settlement["reason"]) == (
            "dismiss",
            "Stranded by an old release.",
        )
        assert settlement["decided_by"]["subject"] == "signer"

        events = _portal(client).call(app.session_store.load_events, "waiting")
        [failed] = [event for event in events if event.type is EventType.SESSION_FAILED]
        assert failed.payload["closed"] is True
        assert failed.payload["error_type"] == "SessionAbandoned"
        assert failed.payload["metadata"]["reason"] == "Stranded by an old release."
        assert failed.payload["metadata"]["resolved_by"]["subject"] == "signer"
        assert isinstance(failed.payload[field], str)
        # History stays.
        assert _portal(client).call(app.session_store.load_transcript, "waiting") == (
            transcript_before
        )

        # Repeating the close is answered with the closed session; nothing changes.
        again = _close(client, "waiting", "signer", reason="Stranded by an old release.")
        assert again.status_code == 200, again.text
        events_again = _portal(client).call(app.session_store.load_events, "waiting")
        assert [e.id for e in events_again] == [e.id for e in events]

        async def resume() -> None:
            async for _event in app.resume(
                ResumeRequest(session_id="waiting", messages=[Message.text("user", "hi")])
            ):
                pass

        with pytest.raises((SessionStatusConflict, ValueError, RuntimeError)):
            _portal(client).call(resume)


@pytest.mark.parametrize(("agent", "kind"), [("asker", "question"), ("approver", "approval")])
def test_inbox_dismiss_closes_the_session_of_an_approval_or_question(agent, kind) -> None:
    app = _app()
    with _client(app) as client:
        _pause(client, app, "dismissed", agent)
        [item] = _items(client, "signer")
        assert item["kind"] == kind
        assert "dismiss" not in item["decisions"]

        unexplained = _settle(client, item["id"], "signer", decision="dismiss")
        assert unexplained.status_code == 422, unexplained.text
        dismissed = _settle(
            client, item["id"], "signer", decision="dismiss", reason="Won't resume."
        )
        assert dismissed.status_code == 200, dismissed.text
        settlement = dismissed.json()["item"]["settlement"]
        assert (settlement["decision"], settlement["reason"]) == ("dismiss", "Won't resume.")
        assert _items(client, "signer") == []
        session = _portal(client).call(app.session_store.load, "dismissed")
        assert session.status is SessionStatus.FAILED

        again = _settle(client, item["id"], "signer", decision="dismiss", reason="Won't resume.")
        assert again.status_code == 200, again.text
        assert again.json()["replayed"] is True
        other = _settle(client, item["id"], "bystander", decision="dismiss", reason="Won't resume.")
        assert other.status_code == 409, other.text


def test_close_refuses_a_finished_session_and_an_unknown_one() -> None:
    app = _app()
    with _client(app) as client:
        _pause(client, app, "answered", "asker")
        [item] = _items(client, "signer")
        answer = _settle(client, item["id"], "signer", decision="answer", answer="staging")
        assert answer.status_code == 200, answer.text

        async def finished() -> None:
            import asyncio

            for _attempt in range(500):
                session = await app.session_store.load("answered")
                if session.status is SessionStatus.COMPLETED:
                    return
                await asyncio.sleep(0.01)
            raise AssertionError("answered session did not complete")

        _portal(client).call(finished)
        refused = _close(client, "answered", "signer", reason="Too late.")
        assert refused.status_code == 409, refused.text
        assert "nothing to close" in refused.json()["detail"]
        assert _close(client, "missing", "signer", reason="x").status_code == 404
        assert _close(client, "answered", "signer", reason=" ").status_code == 422


def test_close_session_records_the_given_actor_in_process() -> None:
    app = _app()
    with _client(app) as client:
        _pause(client, app, "local", "asker")
        actor = ResolutionActor(subject="local:ops", source="request")

        async def close():
            return await app.close_session("local", reason="Cleanup.", closed_by=actor)

        result = _portal(client).call(close)
        assert result.status is SessionStatus.FAILED
        events = _portal(client).call(app.session_store.load_events, "local")
        failed = next(event for event in events if event.type is EventType.SESSION_FAILED)
        assert failed.payload["metadata"]["resolved_by"]["subject"] == "local:ops"
        assert _items(client, "signer") == []


def test_a_session_that_resumes_first_is_not_closed(monkeypatch) -> None:
    app = _app()
    with _client(app) as client:
        _pause(client, app, "racing", "asker")
        [item] = _items(client, "signer")
        store = app._runtime_session_store
        original = store.transition_status_and_checkpoint

        async def resumed_first(session_id, *, from_statuses, to_status, **options):
            if to_status is SessionStatus.FAILED and SessionStatus.INTERRUPTED in from_statuses:
                # An answer claims the pause between the close's read and its write.
                await original(
                    session_id,
                    from_statuses={SessionStatus.INTERRUPTED},
                    to_status=SessionStatus.RUNNING,
                    checkpoint_transform=lambda _session, checkpoint: checkpoint,
                )
            return await original(
                session_id, from_statuses=from_statuses, to_status=to_status, **options
            )

        monkeypatch.setattr(store, "transition_status_and_checkpoint", resumed_first)
        refused = _close(client, "racing", "signer", reason="Too late.")
        assert refused.status_code == 409, refused.text
        session = _portal(client).call(app.session_store.load, "racing")
        assert session.status is SessionStatus.RUNNING
        checkpoint = _portal(client).call(app.session_store.load_checkpoint, "racing")
        assert "abandoned_session" not in (checkpoint or {})
        events = _portal(client).call(app.session_store.load_events, "racing")
        assert not any(event.type is EventType.SESSION_FAILED for event in events)
        assert item["kind"] == "question"


def test_closing_a_question_stranded_by_a_changed_execution_profile(tmp_path) -> None:
    import asyncio

    from cayu.approvals.user_input import UserInputResponse
    from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
    from cayu.storage import SQLiteSessionStore

    path = tmp_path / "stranded.db"

    async def scenario() -> None:
        before = _app(session_store=SQLiteSessionStore(path))
        try:
            async for _event in before.run(
                RunRequest(
                    agent_name="asker", session_id="stranded", messages=[Message.text("user", "go")]
                )
            ):
                pass
            [pending] = (await before.session_store.query_pending_actions(_query())).actions
        finally:
            await before.aclose()
        # A new application instance has a different (opaque) provider identity, like a
        # release that changed the execution profile: the answer can't resume.
        after = _app(session_store=SQLiteSessionStore(path))
        try:
            with pytest.raises(ExecutionProfileMismatchError):
                async for _event in after.resolve_user_input(
                    UserInputResponse(
                        session_id="stranded", input_id=pending.input_id, answer="staging"
                    )
                ):
                    pass
            result = await after.close_session("stranded", reason="Stranded by a release.")
            assert result.status is SessionStatus.FAILED
            assert not (await after.session_store.query_pending_actions(_query())).actions
            events = await after.session_store.load_events("stranded")
            assert [event.type for event in events].count(EventType.SESSION_FAILED) == 1
        finally:
            await after.aclose()

    asyncio.run(scenario())


def test_closing_a_session_whose_provider_is_no_longer_registered(tmp_path) -> None:
    from cayu import AgentSpec, CayuApp
    from cayu.evals import ScriptedModelProvider
    from cayu.storage import SQLiteSessionStore
    from cayu.tools.user_input import UserInputTool

    path = tmp_path / "moved.db"
    before = _app(session_store=SQLiteSessionStore(path))
    with _client(before) as client:
        _pause(client, before, "moved", "asker")
    # The application moved to another provider; closing calls no model, so it
    # doesn't need the one the session recorded.
    after = CayuApp(session_store=SQLiteSessionStore(path), enable_logging=False)
    after.register_provider(ScriptedModelProvider(name="replacement", response_factory=_respond))
    after.register_agent(AgentSpec(name="asker", model="ask"), tools=[UserInputTool()])
    with _client(after) as client:

        async def resume() -> None:
            async for _event in after.resume(
                ResumeRequest(session_id="moved", messages=[Message.text("user", "hi")])
            ):
                pass

        # Continuing it does need that provider, and is refused as before.
        with pytest.raises(ProviderNotRegistered, match="scripted"):
            _portal(client).call(resume)

        closed = _close(client, "moved", "signer", reason="Moved providers.")
        assert closed.status_code == 200, closed.text
        assert closed.json()["session"]["status"] == "failed"
        assert "closed" in closed.json()["actions"]
        events = _portal(client).call(after.session_store.load_events, "moved")
        assert [event.type for event in events].count(EventType.SESSION_FAILED) == 1
        assert events[-1].type is EventType.INTERACTION_FAILED
        assert _items(client, "signer") == []

        again = _close(client, "moved", "signer", reason="Moved providers.")
        assert again.status_code == 200, again.text
        # Registering that provider again would not help any more.
        with pytest.raises(SessionClosedConflict):
            _portal(client).call(resume)


def _query(session_id: str = "stranded"):
    from cayu.sessions.pending_action_contracts import PendingActionQuery

    return PendingActionQuery(session_id=session_id)


def test_close_refuses_a_session_no_longer_waiting_on_the_named_pause() -> None:
    import asyncio

    async def scenario() -> None:
        app = _app()
        try:
            async for _event in app.run(
                RunRequest(
                    agent_name="asker", session_id="moved", messages=[Message.text("user", "go")]
                )
            ):
                pass
            with pytest.raises(SessionStatusConflict, match="no longer waits"):
                await app.close_session("moved", reason="Stale item.", waiting_on="another-input")
            assert (await app.session_store.load("moved")).status is SessionStatus.INTERRUPTED
            [pending] = (await app.session_store.query_pending_actions(_query("moved"))).actions
            closed = await app.close_session(
                "moved", reason="Current item.", waiting_on=pending.input_id
            )
            assert closed.status is SessionStatus.FAILED
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_a_sleeping_session_is_interrupted_before_it_is_closed() -> None:
    import asyncio

    from tests.core.test_sleep_until import _app as _sleeper_app
    from tests.core.test_sleep_until import _Clock, _sleeping

    from cayu.sessions.memory import InMemorySessionStore
    from cayu.sessions.requests import InterruptSessionRequest
    from cayu.tasks.memory import InMemoryTaskStore
    from cayu.tasks.records import TaskStatus

    async def scenario() -> None:
        clock = _Clock()
        sessions, tasks = InMemorySessionStore(), InMemoryTaskStore(clock=clock)
        app = _sleeper_app(sessions, tasks, clock)
        try:
            pending = await _sleeping(app, sessions, "asleep")
            with pytest.raises(SessionStatusConflict, match="asleep"):
                await app.close_session("asleep", reason="Nobody needs it.")
            assert "pending_wake" in await sessions.load_checkpoint("asleep")
            async for _event in app.interrupt_session(
                InterruptSessionRequest(session_id="asleep", reason="stop waiting")
            ):
                pass
            assert (await tasks.load_task(pending["wake"]["task_id"])).status is (
                TaskStatus.CANCELLED
            )
            closed = await app.close_session("asleep", reason="Nobody needs it.")
            assert closed.status is SessionStatus.FAILED
        finally:
            await app.aclose()

    asyncio.run(scenario())


async def _parent_waiting_on_subagent():
    """An app whose session ``parent`` waits on a foreground subagent paused on an approval."""

    from tests.core.test_foreground_subagent_recovery import _identity, _Provider
    from tests.core.test_tool_round_execution_identities import _RecordingTool

    from cayu import AgentSpec, CayuApp
    from cayu.providers import ModelStreamEvent
    from cayu.sessions.queries import SessionQuery
    from cayu.tools import AlwaysRequireApprovalToolPolicy
    from cayu.tools.subagents import SubagentSpec, SubagentTool

    provider = _Provider(
        [
            [
                ModelStreamEvent.tool_call(
                    id="spawn", name="subagent", arguments={"agent": "child", "task": "work"}
                ),
                ModelStreamEvent.completed(),
            ],
            [
                ModelStreamEvent.tool_call(id="act", name="record", arguments={"value": 7}),
                ModelStreamEvent.completed(),
            ],
        ]
    )
    app = CayuApp(enable_logging=False)
    app.register_provider(provider, default=True)
    app.register_agent(
        AgentSpec(name="parent", model="test"),
        tools=[
            SubagentTool(
                app,
                agents={"child": SubagentSpec(agent_name="child")},
                execution_profile_identity=_identity("closed-subagent"),
            )
        ],
    )
    app.register_agent(
        AgentSpec(name="child", model="test"),
        tools=[_RecordingTool()],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=["record"]),
    )
    async for _event in app.run(
        RunRequest(session_id="parent", agent_name="parent", messages=[Message.text("user", "go")])
    ):
        pass
    [child] = (
        await app.session_store.list_sessions(SessionQuery(parent_session_id="parent"))
    ).sessions
    return app, child


def test_a_waiting_subagent_is_closed_with_its_parent() -> None:
    import asyncio

    async def scenario() -> None:
        app, child = await _parent_waiting_on_subagent()
        try:
            with pytest.raises(SessionStatusConflict, match="parent session waits on it"):
                await app.close_session(child.id, reason="Nobody will approve it.")
            # A refused parent close leaves its children as they were.
            with pytest.raises(SessionStatusConflict, match="no longer waits"):
                await app.close_session("parent", reason="Stale item.", waiting_on="not-this-pause")
            assert (await app.session_store.load(child.id)).status is SessionStatus.INTERRUPTED
            assert (await app.session_store.load("parent")).status is SessionStatus.INTERRUPTED
            closed = await app.close_session("parent", reason="Nobody will approve it.")
            assert closed.status is SessionStatus.FAILED
            assert (await app.session_store.load(child.id)).status is SessionStatus.FAILED
            parent_checkpoint = await app.session_store.load_checkpoint("parent")
            assert "foreground_child_wait" not in parent_checkpoint
            for session_id in ("parent", child.id):
                assert not (
                    await app.session_store.query_pending_actions(_query(session_id))
                ).actions
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_close_accepts_the_public_id_the_pending_action_api_shows() -> None:
    app = _app()
    with _client(app) as client:
        _pause(client, app, "public", "asker")
        actions = client.get("/api/pending-actions", headers=_as("signer"))
        assert actions.status_code == 200, actions.text
        [action] = [row for row in actions.json()["actions"] if row["session"]["id"] == "public"]
        assert action["input_id"].startswith("cayu_event_")
        closed = _close(client, "public", "signer", reason="Stale.", waiting_on=action["input_id"])
        assert closed.status_code == 200, closed.text
        assert closed.json()["session"]["status"] == "failed"


def test_repeating_a_close_with_the_public_pause_id_replays_it() -> None:
    app = _app()
    with _client(app) as client:
        _pause(client, app, "replayed", "asker")
        actions = client.get("/api/pending-actions", headers=_as("signer"))
        [action] = [row for row in actions.json()["actions"] if row["session"]["id"] == "replayed"]
        assert action["input_id"].startswith("cayu_event_")
        for _attempt in range(2):
            closed = _close(
                client, "replayed", "signer", reason="Stale.", waiting_on=action["input_id"]
            )
            assert closed.status_code == 200, closed.text
            assert closed.json()["session"]["status"] == "failed"
        events = _portal(client).call(app.session_store.load_events, "replayed")
        assert [event.type for event in events].count(EventType.SESSION_FAILED) == 1


def test_close_reads_every_page_of_child_sessions(monkeypatch) -> None:
    import asyncio

    from cayu.sessions.queries import SessionQuery
    from cayu.sessions.records import SessionIdentity

    async def scenario() -> None:
        app = _app()
        store = app._runtime_session_store
        original = store.list_sessions

        async def one_per_page(query: SessionQuery):
            if query.parent_session_id is not None:
                query = query.model_copy(update={"limit": 1})
            return await original(query)

        monkeypatch.setattr(store, "list_sessions", one_per_page)
        try:
            async for _event in app.run(
                RunRequest(
                    agent_name="asker", session_id="paged", messages=[Message.text("user", "go")]
                )
            ):
                pass
            for child_id in ("paged-ended", "paged-running"):
                await app.session_store.create(
                    RunRequest(
                        agent_name="asker",
                        session_id=child_id,
                        parent_session_id="paged",
                        messages=[Message.text("user", "child")],
                    ),
                    identity=SessionIdentity(provider_name="scripted", model="ask"),
                )
            await app.session_store.update_status("paged-running", SessionStatus.RUNNING)
            await app.session_store.update_status("paged-ended", SessionStatus.COMPLETED)
            # Created first and changed last, the ended child fills the first page
            # whether children are listed by creation or by latest change.
            with pytest.raises(SessionStatusConflict, match="still running"):
                await app.close_session("paged", reason="Nobody will answer.")
            assert (await app.session_store.load("paged")).status is SessionStatus.INTERRUPTED
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_repeating_a_close_with_the_recorded_private_id_replays_without_resolving_it(
    monkeypatch,
) -> None:
    import asyncio

    async def scenario() -> None:
        app = _app()
        try:
            async for _event in app.run(
                RunRequest(
                    agent_name="asker", session_id="private", messages=[Message.text("user", "go")]
                )
            ):
                pass
            [pending] = (await app.session_store.query_pending_actions(_query("private"))).actions
            first = await app.close_session("private", reason="Stale.", waiting_on=pending.input_id)
            assert first.status is SessionStatus.FAILED

            async def unresolvable(**_kwargs):
                # As for a legacy private ID shaped like a public alias, once its
                # pending action is gone.
                raise ValueError("Public input_id alias is malformed or field-mismatched.")

            monkeypatch.setattr(app._session_abandonment, "_resolve_action_linkage", unresolvable)
            again = await app.close_session("private", reason="Stale.", waiting_on=pending.input_id)
            assert again.status is SessionStatus.FAILED
            with pytest.raises(SessionStatusConflict, match="ended without that"):
                await app.close_session("private", reason="Stale.", waiting_on="another-input")
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_repeating_a_parent_close_that_stopped_closes_the_remaining_children(
    monkeypatch,
) -> None:
    import asyncio

    async def scenario() -> None:
        app, child = await _parent_waiting_on_subagent()
        recovery = app._incomplete_recovery
        original = recovery.close_waiting_session
        stopped = False

        async def stop_once(session_id, **options):
            nonlocal stopped
            if session_id == child.id and not options.get("check_only") and not stopped:
                stopped = True
                raise RuntimeError("Process lost while closing the children.")
            return await original(session_id, **options)

        monkeypatch.setattr(recovery, "close_waiting_session", stop_once)
        try:
            with pytest.raises(RuntimeError, match="Process lost"):
                await app.close_session("parent", reason="Nobody will approve it.")
            assert (await app.session_store.load("parent")).status is SessionStatus.FAILED
            assert (await app.session_store.load(child.id)).status is SessionStatus.INTERRUPTED
            # The retry finishes the cascade, with the original close's reason.
            closed = await app.close_session("parent", reason="Retrying.")
            assert closed.status is SessionStatus.FAILED
            assert (await app.session_store.load(child.id)).status is SessionStatus.FAILED
            assert not (await app.session_store.query_pending_actions(_query(child.id))).actions
            events = await app.session_store.load_events(child.id)
            [failed] = [event for event in events if event.type is EventType.SESSION_FAILED]
            assert failed.payload["metadata"]["reason"] == "Nobody will approve it."
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_a_retry_checks_all_that_is_left_before_it_closes_any(monkeypatch) -> None:
    import asyncio

    from cayu.sessions.records import SessionIdentity

    async def scenario():
        app, child = await _parent_waiting_on_subagent()
        original = app._incomplete_recovery.close_waiting_session

        async def stop_child(session_id, **options):
            if session_id == child.id and not options.get("check_only"):
                raise RuntimeError("stopped cascade")
            return await original(session_id, **options)

        try:
            for name, agent_name in (("second", "child"), ("third", "parent")):
                await app.session_store.create(
                    RunRequest(
                        agent_name=agent_name,
                        session_id=name,
                        parent_session_id="parent",
                        messages=[Message.text("user", "child")],
                    ),
                    identity=SessionIdentity(provider_name="test", model="test"),
                )
            monkeypatch.setattr(app._incomplete_recovery, "close_waiting_session", stop_child)
            with pytest.raises(RuntimeError, match="stopped cascade"):
                await app.close_session("parent", reason="Stop.")
            monkeypatch.setattr(app._incomplete_recovery, "close_waiting_session", original)
            agent = app._agent_registry._agents.pop("child")
            with pytest.raises(SessionStatusConflict, match="isn't registered"):
                await app.close_session("parent", reason="Retry.")
            for name, status in (
                (child.id, SessionStatus.INTERRUPTED),
                ("second", SessionStatus.PENDING),
                ("third", SessionStatus.PENDING),
            ):
                assert (await app.session_store.load(name)).status is status
            app._agent_registry._agents["child"] = agent
            await app.close_session("parent", reason="Retry.")
            for name in (child.id, "second", "third"):
                assert (await app.session_store.load(name)).status is SessionStatus.FAILED
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_dismissing_a_sources_item_leaves_its_forks_item_to_be_settled(monkeypatch) -> None:
    from tests.server import test_server_inbox

    from cayu.providers import ModelStreamEvent
    from cayu.sessions import ForkSessionRequest

    def answer(request):
        if len(request.messages) == 1:
            return [
                ModelStreamEvent.text_delta("Ready."),
                ModelStreamEvent.completed({"finish_reason": "stop"}),
            ]
        return _respond(request)

    monkeypatch.setattr(test_server_inbox, "_respond", answer)
    app = _app()
    with _client(app) as client:
        _pause(client, app, "source", "approver")
        portal = _portal(client)

        async def both_wait() -> None:
            fork = ForkSessionRequest(source_session_id="source", session_id="fork")
            _ = [event async for event in app.fork_session(fork)]
            for session_id in ("fork", "source"):
                again = ResumeRequest(session_id=session_id, messages=[Message.text("user", "go")])
                _ = [event async for event in app.resume(again)]

        portal.call(both_wait)
        waiting = {item["session_id"]: item["id"] for item in _items(client, "signer")}
        assert set(waiting) == {"source", "fork"}
        ended = _settle(client, waiting["source"], "signer", decision="dismiss", reason="Done.")
        assert ended.status_code == 200, ended.text
        assert portal.call(app.session_store.load, "source").status is SessionStatus.FAILED
        [remaining] = _items(client, "signer")
        assert remaining["id"] == waiting["fork"]
        assert _settle(client, remaining["id"], "signer", decision="approve").status_code == 200


@pytest.mark.parametrize("status", [SessionStatus.INTERRUPTED, SessionStatus.RUNNING])
def test_repeated_close_leaves_new_forks_alone(status) -> None:
    import asyncio

    from cayu.sessions.requests import ForkSessionRequest

    async def scenario():
        app = _app()
        try:
            async for _ in app.run(
                RunRequest(
                    agent_name="approver",
                    session_id="source",
                    messages=[Message.text("user", "go")],
                )
            ):
                pass
            await app.close_session("source", reason="Done.")
            async for _ in app.fork_session(
                ForkSessionRequest(source_session_id="source", session_id="fork")
            ):
                pass
            await app.session_store.update_status("fork", status)
            closed = await app.close_session("source", reason="Retry.")
            assert closed.status is SessionStatus.FAILED
            assert (await app.session_store.load("fork")).status is status
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_parent_close_retry_crosses_an_already_closed_child(monkeypatch) -> None:
    import asyncio

    from cayu.sessions.records import SessionIdentity

    async def scenario():
        app, child = await _parent_waiting_on_subagent()
        original = app._incomplete_recovery.close_waiting_session
        try:
            await app.session_store.create(
                RunRequest(
                    agent_name="child",
                    session_id="grandchild",
                    parent_session_id=child.id,
                    messages=[Message.text("user", "work")],
                ),
                identity=SessionIdentity(provider_name="test", model="test"),
            )

            async def stop_grandchild(session_id, **options):
                if session_id == "grandchild" and not options.get("check_only"):
                    raise RuntimeError("stopped nested cascade")
                return await original(session_id, **options)

            monkeypatch.setattr(app._incomplete_recovery, "close_waiting_session", stop_grandchild)
            with pytest.raises(RuntimeError, match="stopped nested cascade"):
                await app.close_session("parent", reason="Original close.")
            assert (await app.session_store.load(child.id)).status is SessionStatus.FAILED
            assert (await app.session_store.load("grandchild")).status is SessionStatus.PENDING
            monkeypatch.setattr(app._incomplete_recovery, "close_waiting_session", original)
            finished = []
            finish = app._session_abandonment._finish

            async def count_finish(session, **options):
                finished.append(session.id)
                return await finish(session, **options)

            monkeypatch.setattr(app._session_abandonment, "_finish", count_finish)
            await app.close_session("parent", reason="Retry.")
            assert finished == ["grandchild", "parent"]
            finished.clear()
            await app.close_session("parent", reason="Replay finished cascade.")
            assert finished == ["parent"]
            assert (await app.session_store.load("grandchild")).status is SessionStatus.FAILED
            events = await app.session_store.load_events("grandchild")
            [failed] = [event for event in events if event.type is EventType.SESSION_FAILED]
            assert failed.payload["metadata"]["reason"] == "Original close."
            child_events = await app.session_store.load_events(child.id)
            assert sum(event.type is EventType.SESSION_FAILED for event in child_events) == 1
        finally:
            await app.aclose()

    asyncio.run(scenario())


async def _stopped_parent_close(app, child, monkeypatch, *, stopped_session_id=None):
    """Close ``parent`` and stop the cascade once it reaches ``stopped_session_id``."""

    original = app._incomplete_recovery.close_waiting_session
    stopped_session_id = stopped_session_id or child.id

    async def stop(session_id, **options):
        if session_id == stopped_session_id and not options.get("check_only"):
            raise RuntimeError("Process lost while closing the children.")
        return await original(session_id, **options)

    monkeypatch.setattr(app._incomplete_recovery, "close_waiting_session", stop)
    with pytest.raises(RuntimeError, match="Process lost"):
        await app.close_session("parent", reason="Nobody will approve it.")
    monkeypatch.setattr(app._incomplete_recovery, "close_waiting_session", original)
    assert (await app.session_store.load("parent")).status is SessionStatus.FAILED
    return original


def _failures(events):
    return [event for event in events if event.type is EventType.SESSION_FAILED]


def test_the_sweep_finishes_a_parent_close_that_stopped(monkeypatch) -> None:
    import asyncio

    from cayu.sessions import IncompleteSessionRecoveryAction

    async def scenario() -> None:
        app, child = await _parent_waiting_on_subagent()
        try:
            await _stopped_parent_close(app, child, monkeypatch)
            assert (await app.session_store.load(child.id)).status is SessionStatus.INTERRUPTED
            # The normal sweep waits out its grace window before resuming.
            assert await app.recover_abandoned_sessions() == ()
            from datetime import timedelta

            clock = app._incomplete_recovery._clock
            monkeypatch.setattr(
                app._incomplete_recovery, "_clock", lambda: clock() + timedelta(hours=1)
            )
            [result] = await app.recover_abandoned_sessions()
            assert result.session_id == "parent"
            assert IncompleteSessionRecoveryAction.CLOSED in result.actions
            assert IncompleteSessionRecoveryAction.FAILED not in result.actions
            assert (await app.session_store.load(child.id)).status is SessionStatus.FAILED
            assert not (await app.session_store.query_pending_actions(_query(child.id))).actions
            [failed] = _failures(await app.session_store.load_events(child.id))
            assert failed.payload["metadata"]["reason"] == "Nobody will approve it."
            assert len(_failures(await app.session_store.load_events("parent"))) == 1
            # Nothing is left for later sweeps.
            assert await app.recover_abandoned_sessions(inactive_for_seconds=0) == ()
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_the_sweep_finishes_a_nested_close_from_its_closed_root(monkeypatch) -> None:
    import asyncio

    from cayu.sessions.records import SessionIdentity

    async def scenario() -> None:
        app, child = await _parent_waiting_on_subagent()
        try:
            await app.session_store.create(
                RunRequest(
                    agent_name="child",
                    session_id="grandchild",
                    parent_session_id=child.id,
                    messages=[Message.text("user", "work")],
                ),
                identity=SessionIdentity(provider_name="test", model="test"),
            )
            await _stopped_parent_close(app, child, monkeypatch, stopped_session_id="grandchild")
            assert (await app.session_store.load(child.id)).status is SessionStatus.FAILED
            assert (await app.session_store.load("grandchild")).status is SessionStatus.PENDING
            finished = []
            finish = app._session_abandonment._finish

            async def count_finish(session, **options):
                finished.append(session.id)
                return await finish(session, **options)

            monkeypatch.setattr(app._session_abandonment, "_finish", count_finish)
            [result] = await app.recover_abandoned_sessions(inactive_for_seconds=0)
            # Resumed from the closed root, so the parent's own cleanup finishes too.
            assert result.session_id == "parent"
            assert finished == ["grandchild", "parent"]
            [failed] = _failures(await app.session_store.load_events("grandchild"))
            assert failed.payload["metadata"]["reason"] == "Nobody will approve it."
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_a_child_started_since_then_does_not_stop_the_sweep(monkeypatch) -> None:
    import asyncio

    from cayu.sessions import IncompleteSessionRecoveryAction
    from cayu.sessions.records import SessionIdentity

    async def scenario() -> None:
        app, child = await _parent_waiting_on_subagent()
        try:
            await _stopped_parent_close(app, child, monkeypatch)
            for name, status in (
                ("running", SessionStatus.RUNNING),
                ("stopped", SessionStatus.INTERRUPTED),
            ):
                await app.session_store.create(
                    RunRequest(
                        agent_name="child",
                        session_id=name,
                        parent_session_id="parent",
                        messages=[Message.text("user", "work")],
                    ),
                    identity=SessionIdentity(provider_name="test", model="test"),
                )
                await app.session_store.update_status(name, status)
            [result] = await app._session_abandonment.resume_stopped_closes(inactive_for_seconds=0)
            assert result.session_id == "parent"
            assert IncompleteSessionRecoveryAction.CLOSED in result.actions
            assert (await app.session_store.load(child.id)).status is SessionStatus.FAILED
            # The close didn't find them, so they go on.
            assert (await app.session_store.load("running")).status is SessionStatus.RUNNING
            assert (await app.session_store.load("stopped")).status is SessionStatus.INTERRUPTED
            # Nor do they lead a further sweep back to the close.
            assert not await app._session_abandonment.resume_stopped_closes(inactive_for_seconds=0)
        finally:
            await app.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("other", ["repeated_close", "second_sweep"])
def test_a_sweep_racing_another_closer_fails_each_child_once(monkeypatch, other) -> None:
    import asyncio

    from cayu.sessions import IncompleteSessionRecoveryAction
    from cayu.sessions.authority import SessionRunFenced

    def finished(outcome) -> bool:
        """Whether one closer finished the close, rather than yielding to the other."""

        if isinstance(outcome, SessionRunFenced):
            # A person's close fenced off the parent's last cleanup can be repeated.
            return False
        assert not isinstance(outcome, BaseException), outcome
        if type(outcome) is tuple:
            [outcome] = outcome
            if {
                IncompleteSessionRecoveryAction.SKIPPED_ACTIVE,
                IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,
            } & set(outcome.actions):
                return False
            assert IncompleteSessionRecoveryAction.CLOSED in outcome.actions
            assert IncompleteSessionRecoveryAction.FAILED not in outcome.actions
        assert outcome.status is SessionStatus.FAILED
        return True

    async def scenario() -> None:
        app, child = await _parent_waiting_on_subagent()
        try:
            original = await _stopped_parent_close(app, child, monkeypatch)
            arrived = 0
            both = asyncio.Event()

            async def meet(session_id, **options):
                # Both closers read the child as open before either closes it.
                nonlocal arrived
                if session_id == child.id and not options.get("check_only"):
                    arrived += 1
                    if arrived == 2:
                        both.set()
                    await asyncio.wait_for(both.wait(), 10)
                return await original(session_id, **options)

            monkeypatch.setattr(app._incomplete_recovery, "close_waiting_session", meet)
            outcomes = await asyncio.gather(
                app.recover_abandoned_sessions(inactive_for_seconds=0),
                app.close_session("parent", reason="Retrying.")
                if other == "repeated_close"
                else app.recover_abandoned_sessions(inactive_for_seconds=0),
                return_exceptions=True,
            )
            assert arrived == 2
            # Whichever closes the child first, the other replays that close; the
            # parent's last cleanup is claimed by one of them.
            assert any([finished(outcome) for outcome in outcomes])
            assert (await app.session_store.load(child.id)).status is SessionStatus.FAILED
            assert await app.recover_abandoned_sessions(inactive_for_seconds=0) == ()
            again = await app.close_session("parent", reason="Retrying.")
            assert again.status is SessionStatus.FAILED
            for session_id in ("parent", child.id):
                events = await app.session_store.load_events(session_id)
                assert len(_failures(events)) == 1
            [failed] = _failures(await app.session_store.load_events(child.id))
            assert failed.payload["metadata"]["reason"] == "Nobody will approve it."
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_sweep_retries_cleanup_after_every_session_is_failed(monkeypatch):
    import asyncio

    from cayu.sessions import IncompleteSessionRecoveryAction

    async def scenario():
        app, child = await _parent_waiting_on_subagent()
        try:
            await _stopped_parent_close(app, child, monkeypatch)
            finish = app._session_abandonment._finish
            failed_once = False

            async def fail_once(session, **options):
                nonlocal failed_once
                if session.id == child.id and not failed_once:
                    failed_once = True
                    raise RuntimeError("temporary cleanup failure")
                return await finish(session, **options)

            monkeypatch.setattr(app._session_abandonment, "_finish", fail_once)
            [failed] = await app.recover_abandoned_sessions(inactive_for_seconds=0)
            assert IncompleteSessionRecoveryAction.FAILED in failed.actions
            for sid in ("parent", child.id):
                assert (await app.session_store.load(sid)).status is SessionStatus.FAILED
            [recovered] = await app.recover_abandoned_sessions(inactive_for_seconds=0)
            assert IncompleteSessionRecoveryAction.CLOSED in recovered.actions
            for sid in ("parent", child.id):
                assert len(_failures(await app.session_store.load_events(sid))) == 1
            assert await app.recover_abandoned_sessions(inactive_for_seconds=0) == ()
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_default_sweep_leaves_an_inflight_first_close_alone(monkeypatch):
    import asyncio

    async def scenario():
        app, child = await _parent_waiting_on_subagent()
        entered, release = asyncio.Event(), asyncio.Event()
        original = app._incomplete_recovery.close_waiting_session

        async def held(session_id, **options):
            if session_id == child.id and not options.get("check_only"):
                entered.set()
                await release.wait()
            return await original(session_id, **options)

        monkeypatch.setattr(app._incomplete_recovery, "close_waiting_session", held)
        close = asyncio.create_task(app.close_session("parent", reason="Finish now."))
        try:
            await asyncio.wait_for(entered.wait(), 10)
            assert await app.recover_abandoned_sessions() == ()
            assert not close.done()
            release.set()
            result = await asyncio.wait_for(close, 10)
            assert result.status is SessionStatus.FAILED
            for sid in ("parent", child.id):
                assert len(_failures(await app.session_store.load_events(sid))) == 1
        finally:
            release.set()
            await asyncio.gather(close, return_exceptions=True)
            await app.aclose()

    asyncio.run(scenario())


def test_finished_parent_is_found_through_an_interrupted_child_with_pending_children(monkeypatch):
    import asyncio

    from cayu.sessions.records import SessionIdentity

    async def scenario():
        app, child = await _parent_waiting_on_subagent()
        try:
            await app.session_store.create(
                RunRequest(
                    agent_name="child",
                    session_id="grandchild",
                    parent_session_id=child.id,
                    messages=[Message.text("user", "work")],
                ),
                identity=SessionIdentity(provider_name="test", model="test"),
            )
            await _stopped_parent_close(app, child, monkeypatch)
            parent = await app.session_store.load("parent")
            await app._session_abandonment._finish(parent, metadata={}, passes=[])
            assert not await app._session_abandonment._retained(parent)
            [result] = await app._session_abandonment.resume_stopped_closes(inactive_for_seconds=0)
            assert result.session_id == "parent"
            for sid in ("parent", child.id, "grandchild"):
                assert (await app.session_store.load(sid)).status is SessionStatus.FAILED
                assert len(_failures(await app.session_store.load_events(sid))) == 1
            assert (
                await app._session_abandonment.resume_stopped_closes(inactive_for_seconds=0) == []
            )
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_deleting_a_parent_waiting_on_a_subagent_closes_both_once() -> None:
    import asyncio

    from cayu.sessions.bulk_deletion import delete_sessions
    from cayu.sessions.queries import SessionQuery

    async def scenario() -> None:
        app, child = await _parent_waiting_on_subagent()
        try:
            outcome = await delete_sessions(
                app, SessionQuery(agent_name="parent"), close_reason="Nobody will approve it."
            )
            # The one close closes the subagent it waits on too. Deleting the tree is
            # then the closure's call: here it refuses, since the spawn call the parent
            # made has no settled effect, and both sessions stay closed.
            assert outcome.closed == ("parent",), outcome
            [refusal] = outcome.refused
            assert refusal.session_id == "parent" and "tool effects" in refusal.reason
            for session_id in ("parent", child.id):
                stored = await app.session_store.load(session_id)
                assert stored is not None and stored.status is SessionStatus.FAILED
        finally:
            await app.aclose()

    asyncio.run(scenario())


async def _closed_while(app, monkeypatch, step, sweep):
    """Close a waiting session, running ``sweep`` right after its store's first ``step``."""

    from cayu import RunRequest

    async for _event in app.run(
        RunRequest(session_id="raced", agent_name="approver", messages=[Message.text("user", "go")])
    ):
        pass
    store = type(app.session_store)
    original = getattr(store, step)
    swept = []

    async def then_sweep(self, *args, **options):
        result = await original(self, *args, **options)
        if not swept:
            swept.append(None)
            swept[0] = await sweep()
        return result

    monkeypatch.setattr(store, step, then_sweep)
    closed = await app.close_session("raced", reason="Nobody will approve it.")
    return closed, swept[0]


async def _assert_ended_once(app) -> None:
    events = await app.session_store.load_events("raced")
    assert len(_failures(events)) == 1
    assert [event.type for event in events].count(EventType.INTERACTION_FAILED) == 1


@pytest.mark.parametrize("step", ["transition_status_and_checkpoint", "inspect_session_execution"])
def test_a_close_the_sweep_finishes_first_still_succeeds(monkeypatch, step) -> None:
    import asyncio

    from cayu.sessions import IncompleteSessionRecoveryAction

    async def scenario() -> None:
        app = _app()
        try:
            closed, [swept] = await _closed_while(
                app,
                monkeypatch,
                step,
                lambda: app.reconcile_orphaned_sessions(inactive_for_seconds=0),
            )
            assert closed.status is SessionStatus.FAILED
            assert IncompleteSessionRecoveryAction.CLOSED in closed.actions
            assert swept.actions == (IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_EVIDENCE,)
            await _assert_ended_once(app)
            assert await app.reconcile_orphaned_sessions(inactive_for_seconds=0) == ()
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_a_close_another_close_finishes_after_the_checks_replays_it(monkeypatch) -> None:
    import asyncio

    from cayu import RunRequest

    async def scenario() -> None:
        app = _app()
        try:
            run = RunRequest(
                session_id="raced", agent_name="approver", messages=[Message.text("user", "go")]
            )
            async for _event in app.run(run):
                pass
            check = app._session_abandonment._require_closable
            finished = []

            async def then_close(*args, **options):
                await check(*args, **options)
                if not finished:
                    finished.append(None)
                    finished[0] = await app.close_session("raced", reason="First.")

            monkeypatch.setattr(app._session_abandonment, "_require_closable", then_close)
            second = await app.close_session("raced", reason="Second.")
            assert finished[0].status is second.status is SessionStatus.FAILED
            [failed] = _failures(await app.session_store.load_events("raced"))
            assert failed.payload["metadata"]["reason"] == "First."
            await _assert_ended_once(app)
        finally:
            await app.aclose()

    asyncio.run(scenario())


def test_a_finisher_another_owner_fences_reports_the_ended_session(monkeypatch) -> None:
    import asyncio

    from cayu.sessions import IncompleteSessionRecoveryAction
    from cayu.sessions.authority import SessionRunFenced

    async def scenario() -> None:
        app = _app()
        recovery = type(app._session_recovery)
        original = recovery.recover_incomplete_session
        fences = 0

        async def fenced(self, *args, **options):
            nonlocal fences
            if fences:
                fences -= 1
                raise SessionRunFenced("Interaction-transition receipt belongs to another.")
            return await original(self, *args, **options)

        monkeypatch.setattr(recovery, "recover_incomplete_session", fenced)

        async def sweep():
            nonlocal fences
            fences = 1
            results = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            # The close is fenced next.
            fences = 1
            return results

        try:
            closed, [yielded] = await _closed_while(
                app, monkeypatch, "transition_status_and_checkpoint", sweep
            )
            assert fences == 0
            assert closed.actions == (
                IncompleteSessionRecoveryAction.CLOSED,
                IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,
            )
            assert closed.status is SessionStatus.FAILED
            assert yielded.actions == (IncompleteSessionRecoveryAction.SKIPPED_EXECUTION_OWNER,)
            # Nobody finished it, so the next sweep does.
            [finished] = await app.reconcile_orphaned_sessions(inactive_for_seconds=0)
            assert finished.actions == (IncompleteSessionRecoveryAction.REPAIRED_TERMINAL_EVIDENCE,)
            await _assert_ended_once(app)
        finally:
            await app.aclose()

    asyncio.run(scenario())

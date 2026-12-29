"""Inbox and human-attention readers agree on how a question ended across pauses."""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

import httpx
import pytest
from tests.core.session_store_conformance.support import (
    _close_store,
    _open_store,
    conformance_postgres_dsn,
    session_store_case,
)
from tests.core.test_user_input import _CountingTool, _drain, _ScriptedProvider
from tests.server.test_server_inbox import _as, _authenticate

from cayu import AgentSpec, CayuApp, Event, EventType, Message, RunRequest
from cayu.approvals.actors import ResolutionActor, ResolutionActorSource
from cayu.approvals.user_input import USER_INPUT_DECISION_REASON_KEY, UserInputResponse
from cayu.approvals.wakes import WAKE_SCHEDULED_INTERRUPTION_TYPE
from cayu.runtime import HumanAttentionReference, HumanAttentionRequest
from cayu.server import ServerConfig, create_server
from cayu.server._inbox_routes import _session_item_id, _SessionLocator
from cayu.sessions import PendingActionQuery
from cayu.tools.user_input import UserInputTool

__all__ = ["conformance_postgres_dsn", "session_store_case"]

_SIGNER = ResolutionActor(subject="signer", source=ResolutionActorSource.HTTP_AUTH)
_BYSTANDER = ResolutionActor(subject="bystander", source=ResolutionActorSource.HTTP_AUTH)


def _build_question_app(store: Any) -> CayuApp:
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(
        _ScriptedProvider([("call_1", "count", {}), ("call_2", "ask_user", {"question": "q"})]),
        default=True,
    )
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[UserInputTool(), _CountingTool()],
    )
    return app


def _question_item_id(app: CayuApp, reference: HumanAttentionReference) -> str:
    locator = _SessionLocator(
        "question",
        app.project_session_id_for_exposure(reference.session_id),
        reference.source_sequence,
        reference.attention_id,
    )
    return _session_item_id(locator)


async def _waiting_reference(store: Any, session_id: str) -> HumanAttentionReference:
    page = await store.query_pending_actions(PendingActionQuery(session_id=session_id))
    assert len(page.actions) == 1
    request = HumanAttentionRequest.from_pending_action(page.actions[0])
    assert request is not None
    return request.reference


def _arm_fail_once_user_input_close(monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    armed = True
    publish = store.publish_runtime_publication

    async def fail_once(session_id: str, **kwargs: Any):
        nonlocal armed
        if armed and kwargs["request"].kind == "user-input-close":
            armed = False
            raise RuntimeError("simulated close publication failure")
        return await publish(session_id, **kwargs)

    monkeypatch.setattr(store, "publish_runtime_publication", fail_once)


def _mark_resumed_expired(monkeypatch: pytest.MonkeyPatch, store: Any) -> None:
    append_event = store.append_event
    append_events = store.append_events

    def with_expired(event: Event) -> Event:
        if event.type is EventType.SESSION_RESUMED and "input_id" in event.payload:
            return event.model_copy(update={"payload": {**event.payload, "expired": True}})
        return event

    async def wrapped_append_event(session_id: str, event: Event):
        return await append_event(session_id, with_expired(event))

    async def wrapped_append_events(session_id: str, events: list[Event]):
        return await append_events(session_id, [with_expired(event) for event in events])

    monkeypatch.setattr(store, "append_event", wrapped_append_event)
    monkeypatch.setattr(store, "append_events", wrapped_append_events)


def _close_without_second_resume(monkeypatch: pytest.MonkeyPatch, app: CayuApp) -> None:
    coordinator = app._recovery_coordinator
    original = coordinator.continue_user_input_resolution

    def without_resume(*args: Any, **kwargs: Any):
        kwargs["emit_resume_event"] = False
        return original(*args, **kwargs)

    monkeypatch.setattr(coordinator, "continue_user_input_resolution", without_resume)


async def _pause_and_repause_after_answer(
    monkeypatch: pytest.MonkeyPatch,
    store: Any,
    app: CayuApp,
    session_id: str,
    *,
    reason: str | None = "Confirmed with operations.",
    expired: bool = False,
) -> tuple[HumanAttentionReference, HumanAttentionReference, UserInputResponse, Event]:
    await _drain(
        app.run(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "go")],
            )
        )
    )
    first = await _waiting_reference(store, session_id)
    _arm_fail_once_user_input_close(monkeypatch, store)
    if expired:
        _mark_resumed_expired(monkeypatch, store)
    response = UserInputResponse(
        session_id=session_id,
        input_id=first.action_id,
        answer="staging",
        metadata={} if reason is None else {USER_INPUT_DECISION_REASON_KEY: reason},
        resolved_by=_SIGNER,
    )
    await _drain(app.resolve_user_input(response))
    monkeypatch.undo()
    again = await _waiting_reference(store, session_id)
    assert again.attention_id == first.attention_id
    assert again.source_sequence > first.source_sequence
    resumed = [
        event
        for event in await store.load_events(session_id)
        if event.type is EventType.SESSION_RESUMED
        and event.payload.get("input_id") == first.action_id
    ]
    assert len(resumed) == 1
    return first, again, response, resumed[0]


def test_answered_repaused_question_keeps_answer_after_session_close(
    session_store_case, monkeypatch
) -> None:
    async def run() -> None:
        store = await _open_store(session_store_case)
        try:
            app = _build_question_app(store)
            session_id = "answered-repaused-closed"
            first, again, _response, resumed = await _pause_and_repause_after_answer(
                monkeypatch, store, app, session_id
            )
            await app.close_session(
                session_id, reason="Closing idle session.", closed_by=_BYSTANDER
            )
            for reference in (first, again):
                observed = await app.get_human_attention_state(reference)
                assert (observed.state, observed.reason) == ("resolved", "durable_closure")

            transport = httpx.ASGITransport(
                app=create_server(app, config=ServerConfig.protected(_authenticate))
            )
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                for reference in (first, again):
                    item_id = _question_item_id(app, reference)
                    read = await client.get(f"/api/inbox/{item_id}", headers=_as("signer"))
                    assert read.status_code == 200, read.text
                    body = read.json()
                    assert body["status"] == "settled"
                    settlement = body["settlement"]
                    assert settlement["decision"] == "answer"
                    assert settlement["decided_by"]["subject"] == _SIGNER.subject
                    assert datetime.fromisoformat(settlement["decided_at"]) == resumed.timestamp
                    assert settlement["reason"] == "Confirmed with operations."

                again_id = _question_item_id(app, again)
                dismiss = await client.post(
                    f"/api/inbox/{again_id}/settle",
                    json={"decision": "dismiss", "reason": "Closing idle session."},
                    headers=_as("bystander"),
                )
                assert dismiss.status_code == 409, dismiss.text
                conflict = dismiss.json()["detail"]
                assert conflict["code"] == "already_settled"
                assert conflict["item"]["settlement"]["decision"] == "answer"
                assert conflict["item"]["settlement"]["decided_by"]["subject"] == _SIGNER.subject
                assert conflict["item"]["settlement"]["reason"] == "Confirmed with operations."
        finally:
            await _close_store(store)

    asyncio.run(run())


@pytest.mark.parametrize("ending", ["closed", "receipt"])
def test_expired_question_reports_expire_for_first_and_repaused_pauses(
    session_store_case, monkeypatch, ending: str
) -> None:
    async def run() -> None:
        store = await _open_store(session_store_case)
        try:
            app = _build_question_app(store)
            session_id = f"expired-repaused-{ending}"
            first, again, response, resumed = await _pause_and_repause_after_answer(
                monkeypatch, store, app, session_id, reason=None, expired=True
            )
            if ending == "closed":
                await app.close_session(
                    session_id, reason="Closing expired session.", closed_by=_BYSTANDER
                )
            else:
                _close_without_second_resume(monkeypatch, app)
                await _drain(app.resolve_user_input(response))
                monkeypatch.undo()

            for reference in (first, again):
                observed = await app.get_human_attention_state(reference)
                assert (observed.state, observed.reason) == ("expired", "durable_closure")

            transport = httpx.ASGITransport(
                app=create_server(app, config=ServerConfig.protected(_authenticate))
            )
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                for reference in (first, again):
                    item_id = _question_item_id(app, reference)
                    read = await client.get(f"/api/inbox/{item_id}", headers=_as("signer"))
                    assert read.status_code == 200, read.text
                    body = read.json()
                    assert body["status"] == "settled"
                    assert body["settlement"]["decision"] == "expire"
                    assert (
                        datetime.fromisoformat(body["settlement"]["decided_at"])
                        == resumed.timestamp
                    )

                again_id = _question_item_id(app, again)
                dismiss = await client.post(
                    f"/api/inbox/{again_id}/settle",
                    json={"decision": "dismiss", "reason": "Closing expired session."},
                    headers=_as("bystander"),
                )
                assert dismiss.status_code == 409, dismiss.text
                conflict = dismiss.json()["detail"]
                assert conflict["code"] == "expired"
                assert "question expired" in conflict["message"].lower()
                assert conflict["item"]["settlement"]["decision"] == "expire"
        finally:
            await _close_store(store)

    asyncio.run(run())


def test_repaused_answered_question_closed_normally_preserves_attribution(
    session_store_case, monkeypatch
) -> None:
    async def run() -> None:
        store = await _open_store(session_store_case)
        try:
            app = _build_question_app(store)
            session_id = "answered-repaused-normal-close"
            first, again, response, resumed = await _pause_and_repause_after_answer(
                monkeypatch, store, app, session_id, reason="Approved in review."
            )
            _close_without_second_resume(monkeypatch, app)
            await _drain(app.resolve_user_input(response))
            monkeypatch.undo()

            # Replay completes the round via user-input-close without a second SESSION_RESUMED.
            all_resumed = [
                event
                for event in await store.load_events(session_id)
                if event.type is EventType.SESSION_RESUMED
                and event.payload.get("input_id") == first.action_id
            ]
            assert len(all_resumed) == 1

            for reference in (first, again):
                observed = await app.get_human_attention_state(reference)
                assert (observed.state, observed.reason) == ("resolved", "durable_closure")

            transport = httpx.ASGITransport(
                app=create_server(app, config=ServerConfig.protected(_authenticate))
            )
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                for reference in (first, again):
                    item_id = _question_item_id(app, reference)
                    read = await client.get(f"/api/inbox/{item_id}", headers=_as("signer"))
                    assert read.status_code == 200, read.text
                    body = read.json()
                    assert body["status"] == "settled"
                    settlement = body["settlement"]
                    assert settlement["decision"] == "answer"
                    assert settlement["decided_by"]["subject"] == _SIGNER.subject
                    assert datetime.fromisoformat(settlement["decided_at"]) == resumed.timestamp
                    assert settlement["reason"] == "Approved in review."
        finally:
            await _close_store(store)

    asyncio.run(run())


def test_unanswered_question_closed_session_reports_dismiss_and_ignores_wake_resumes(
    session_store_case,
) -> None:
    async def run() -> None:
        store = await _open_store(session_store_case)
        try:
            app = _build_question_app(store)
            session_id = "unanswered-closed-with-wake"
            await _drain(
                app.run(
                    RunRequest(
                        agent_name="assistant",
                        session_id=session_id,
                        messages=[Message.text("user", "go")],
                    )
                )
            )
            first = await _waiting_reference(store, session_id)
            # A wake resumption carrying the same input_id must not count as a question answer.
            await store.append_event(
                session_id,
                Event(
                    type=EventType.SESSION_RESUMED,
                    session_id=session_id,
                    payload={
                        "interruption_type": WAKE_SCHEDULED_INTERRUPTION_TYPE,
                        "input_id": first.action_id,
                    },
                ),
            )
            await app.close_session(session_id, reason="No longer needed.", closed_by=_BYSTANDER)

            observed = await app.get_human_attention_state(first)
            assert (observed.state, observed.reason) == ("cancelled", "durable_closure")

            transport = httpx.ASGITransport(
                app=create_server(app, config=ServerConfig.protected(_authenticate))
            )
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                item_id = _question_item_id(app, first)
                read = await client.get(f"/api/inbox/{item_id}", headers=_as("signer"))
                assert read.status_code == 200, read.text
                body = read.json()
                assert body["status"] == "settled"
                settlement = body["settlement"]
                assert settlement["decision"] == "dismiss"
                assert settlement["decided_by"]["subject"] == _BYSTANDER.subject
                assert settlement["reason"] == "No longer needed."
        finally:
            await _close_store(store)

    asyncio.run(run())


@pytest.mark.parametrize("expired", [False, True], ids=["answered", "expired"])
def test_dismissing_pending_repaused_question_returns_preserved_settlement_conflict(
    session_store_case, monkeypatch, expired: bool
) -> None:
    async def run() -> None:
        store = await _open_store(session_store_case)
        try:
            app = _build_question_app(store)
            session_id = f"pending-repaused-dismiss-{'expired' if expired else 'answered'}"
            first, again, _response, resumed = await _pause_and_repause_after_answer(
                monkeypatch,
                store,
                app,
                session_id,
                reason=None if expired else "Confirmed with operations.",
                expired=expired,
            )

            transport = httpx.ASGITransport(
                app=create_server(app, config=ServerConfig.protected(_authenticate))
            )
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                again_id = _question_item_id(app, again)
                before = await client.get(f"/api/inbox/{again_id}", headers=_as("bystander"))
                assert before.status_code == 200, before.text
                assert before.json()["status"] == "pending"

                dismiss = await client.post(
                    f"/api/inbox/{again_id}/settle",
                    json={"decision": "dismiss", "reason": "Closing pending pause."},
                    headers=_as("bystander"),
                )
                assert dismiss.status_code == 409, dismiss.text
                conflict = dismiss.json()["detail"]
                settlement = conflict["item"]["settlement"]
                assert datetime.fromisoformat(settlement["decided_at"]) == resumed.timestamp
                if expired:
                    assert conflict["code"] == "expired"
                    assert "question expired" in conflict["message"].lower()
                    assert settlement["decision"] == "expire"
                else:
                    assert conflict["code"] == "already_settled"
                    assert settlement["decision"] == "answer"
                    assert settlement["decided_by"]["subject"] == _SIGNER.subject
                    assert settlement["reason"] == "Confirmed with operations."

                for reference in (first, again):
                    item_id = _question_item_id(app, reference)
                    read = await client.get(f"/api/inbox/{item_id}", headers=_as("signer"))
                    assert read.status_code == 200, read.text
                    assert read.json()["settlement"] == settlement
        finally:
            await _close_store(store)

    asyncio.run(run())

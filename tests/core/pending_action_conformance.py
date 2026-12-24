from __future__ import annotations

from typing import Any
from unittest.mock import patch

from cayu.events import Event, EventType
from cayu.messages import Message
from cayu.sessions import pending_action_contracts as contracts
from cayu.sessions._tool_call_evidence import TOOL_EVIDENCE_CONFLICT_PAYLOAD_KEY
from cayu.sessions.pending_action_contracts import (
    MAX_PENDING_ACTION_LEDGER_EVENTS_PER_CALL,
    MAX_PENDING_ACTION_TOOL_CALLS,
    PendingActionQuery,
)
from cayu.sessions.records import PendingActionKind, SessionIdentity, SessionStatus
from cayu.sessions.requests import RunRequest
from cayu.sessions.store import SessionStore

_MODEL_STEP_ID = f"mstep_{'1' * 32}"
_MODEL_ATTEMPT_ID = f"matt_{'2' * 32}"
_TOOL_ROUND_ID = f"tround_{'3' * 32}"
_MALFORMED_TERMINAL_ROUND_ID = f"tround_{'4' * 32}"
_OVERSIZED_ROUND_ID = f"tround_{'5' * 32}"
_OVERCOMPLEX_ROUND_ID = f"tround_{'6' * 32}"
_DUPLICATE_TERMINAL_ROUND_ID = f"tround_{'7' * 32}"
_RECONCILED_TERMINAL_ROUND_ID = f"tround_{'8' * 32}"


def _tool_round_identity_payload(tool_round_id: str = _TOOL_ROUND_ID) -> dict[str, str]:
    return {
        "model_step_id": _MODEL_STEP_ID,
        "model_attempt_id": _MODEL_ATTEMPT_ID,
        "tool_round_id": tool_round_id,
    }


def _identity() -> SessionIdentity:
    return SessionIdentity(provider_name="fake", model="fake-model")


def _pending_call(
    tool_call_id: str,
    tool_name: str,
    *,
    arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "tool_call_id": tool_call_id,
        "tool_name": tool_name,
        "arguments": arguments or {},
        "policy_decision": None,
        "reason": None,
        "metadata": {},
        "active_taint_labels": [],
    }


def _approval_checkpoint(
    approval_id: str,
    tool_call_id: str,
    tool_name: str,
    *,
    arguments: dict[str, Any] | None = None,
) -> dict[str, Any]:
    pending_call = _pending_call(tool_call_id, tool_name, arguments=arguments)
    pending_call["policy_evidence"] = "authoritative"
    pending_call["policy_decision"] = "require_approval"
    return {
        "pending_tool_approval": {
            "approval_id": approval_id,
            **_tool_round_identity_payload(),
            "tool_call_id": tool_call_id,
            "tool_name": tool_name,
            "arguments": arguments or {},
            "agent_name": "assistant",
            "publish_arguments": True,
            "tool_calls": [pending_call],
        }
    }


def _approval_request_event(
    *,
    event_id: str,
    session_id: str,
    approval_id: str,
    tool_call_id: str,
    tool_name: str,
    arguments: dict[str, Any] | None = None,
) -> Event:
    approval = _approval_checkpoint(
        approval_id,
        tool_call_id,
        tool_name,
        arguments=arguments,
    )["pending_tool_approval"]
    return Event(
        id=event_id,
        type=EventType.TOOL_CALL_APPROVAL_REQUESTED,
        session_id=session_id,
        agent_name="assistant",
        tool_name=tool_name,
        payload={
            **_tool_round_identity_payload(),
            "approval_id": approval_id,
            "tool_call_id": tool_call_id,
            "approval": approval,
        },
    )


def _input_checkpoint(
    input_id: str,
    tool_call_id: str,
    question: str,
) -> dict[str, Any]:
    return {
        "pending_user_input": {
            "input_id": input_id,
            **_tool_round_identity_payload(),
            "tool_call_id": tool_call_id,
            "tool_name": "ask_user",
            "question": question,
            "options": ["yes", "no"],
            "arguments": {},
            "agent_name": "assistant",
            "tool_calls": [_pending_call(tool_call_id, "ask_user")],
        }
    }


def _round_checkpoint(round_id: str, tool_call_id: str) -> dict[str, Any]:
    return {
        "pending_tool_round": {
            **_tool_round_identity_payload(round_id),
            "agent_name": "assistant",
            "tool_calls": [_pending_call(tool_call_id, "charge")],
        }
    }


async def assert_pending_action_store_conformance(store: SessionStore) -> None:
    async def create(
        session_id: str,
        *,
        status: SessionStatus,
        events: list[Event],
        checkpoint: dict[str, Any],
    ) -> None:
        created = await store.create(
            RunRequest(
                agent_name="assistant",
                session_id=session_id,
                messages=[Message.text("user", "hello")],
            ),
            identity=_identity(),
        )
        pending_user_input = checkpoint.get("pending_user_input")
        if type(pending_user_input) is dict:
            pending_user_input.setdefault("session_id", session_id)
            pending_user_input.setdefault(
                "session_instance_id",
                created.instance_id,
            )
            pending_user_input.setdefault(
                "source_interaction_id",
                f"interaction:{session_id}",
            )
            pending_user_input.setdefault("source_run_epoch", created.run_epoch)
            pending_user_input.setdefault(
                "execution_profile_fingerprint",
                "e" * 64,
            )
        await store.append_events(session_id, events)
        await store.checkpoint(session_id, checkpoint)
        await store.update_status(session_id, status)

    await create(
        "conformance_approval",
        status=SessionStatus.INTERRUPTED,
        events=[
            _approval_request_event(
                event_id="conformance_approval_event",
                session_id="conformance_approval",
                approval_id="conformance_approval_id",
                tool_call_id="conformance_approval_call",
                tool_name="deploy",
            ),
            _approval_request_event(
                event_id="conformance_alternate_approval_event",
                session_id="conformance_approval",
                approval_id="conformance_alternate_approval_id",
                tool_call_id="conformance_alternate_approval_call",
                tool_name="rollback",
            ),
        ],
        checkpoint=_approval_checkpoint(
            "conformance_approval_id",
            "conformance_approval_call",
            "deploy",
        ),
    )
    approval_conflict = _approval_request_event(
        event_id="conformance_approval_conflict_event",
        session_id="conformance_approval_conflict",
        approval_id="conformance_approval_conflict_id",
        tool_call_id="conformance_approval_conflict_call",
        tool_name="deploy",
    )
    await create(
        "conformance_approval_conflict",
        status=SessionStatus.INTERRUPTED,
        events=[
            approval_conflict,
            approval_conflict.model_copy(
                update={
                    "id": "conformance_approval_conflict_duplicate",
                    "tool_name": "different_tool",
                },
                deep=True,
            ),
        ],
        checkpoint=_approval_checkpoint(
            "conformance_approval_conflict_id",
            "conformance_approval_conflict_call",
            "deploy",
        ),
    )
    await create(
        "conformance_input",
        status=SessionStatus.INTERRUPTED,
        events=[
            Event(
                id="conformance_input_event",
                type=EventType.SESSION_AWAITING_USER_INPUT,
                session_id="conformance_input",
                payload={
                    **_tool_round_identity_payload(),
                    "input_id": "conformance_input_id",
                    "tool_call_id": "conformance_input_call",
                    "question": "Deploy?",
                    "options": ["yes", "no"],
                },
            )
        ],
        checkpoint=_input_checkpoint(
            "conformance_input_id",
            "conformance_input_call",
            "Deploy?",
        ),
    )
    await create(
        "conformance_approval_unknown_round_call",
        status=SessionStatus.INTERRUPTED,
        events=[
            _approval_request_event(
                event_id="conformance_approval_unknown_round_call_request",
                session_id="conformance_approval_unknown_round_call",
                approval_id="conformance_approval_unknown_round_call_id",
                tool_call_id="conformance_approval_known_call",
                tool_name="deploy",
            ),
            Event(
                id="conformance_approval_unknown_round_call_started",
                type=EventType.TOOL_CALL_STARTED,
                session_id="conformance_approval_unknown_round_call",
                tool_name="deploy",
                payload={
                    **_tool_round_identity_payload(),
                    "tool_call_id": "conformance_approval_unknown_call",
                    "arguments": {},
                },
            ),
        ],
        checkpoint=_approval_checkpoint(
            "conformance_approval_unknown_round_call_id",
            "conformance_approval_known_call",
            "deploy",
        ),
    )
    await create(
        "conformance_input_unknown_round_call",
        status=SessionStatus.INTERRUPTED,
        events=[
            Event(
                id="conformance_input_unknown_round_call_request",
                type=EventType.SESSION_AWAITING_USER_INPUT,
                session_id="conformance_input_unknown_round_call",
                payload={
                    **_tool_round_identity_payload(),
                    "input_id": "conformance_input_unknown_round_call_id",
                    "tool_call_id": "conformance_input_known_call",
                    "question": "Deploy?",
                    "options": ["yes", "no"],
                },
            ),
            Event(
                id="conformance_input_unknown_round_call_started",
                type=EventType.TOOL_CALL_STARTED,
                session_id="conformance_input_unknown_round_call",
                tool_name="ask_user",
                payload={
                    **_tool_round_identity_payload(),
                    "tool_call_id": "conformance_input_unknown_call",
                    "arguments": {},
                },
            ),
        ],
        checkpoint=_input_checkpoint(
            "conformance_input_unknown_round_call_id",
            "conformance_input_known_call",
            "Deploy?",
        ),
    )
    await create(
        "conformance_round_unknown_call",
        status=SessionStatus.FAILED,
        events=[
            Event(
                id="conformance_round_unknown_call_started",
                type=EventType.TOOL_CALL_STARTED,
                session_id="conformance_round_unknown_call",
                tool_name="charge",
                payload={
                    **_tool_round_identity_payload(),
                    "tool_call_id": "conformance_round_unknown_call_id",
                    "arguments": {},
                },
            )
        ],
        checkpoint=_round_checkpoint(
            _TOOL_ROUND_ID,
            "conformance_round_known_call",
        ),
    )
    await create(
        "conformance_approval_recovery",
        status=SessionStatus.INTERRUPTED,
        events=[
            Event(
                id="conformance_approval_recovery_event",
                type=EventType.SESSION_INTERRUPTED,
                session_id="conformance_approval_recovery",
                payload={
                    **_tool_round_identity_payload(),
                    "manual_recovery_required": True,
                    "approval_id": "conformance_recovery_approval_id",
                    "tool_call_id": "conformance_recovery_approval_call",
                    "tool_name": "refund",
                },
            )
        ],
        checkpoint=_approval_checkpoint(
            "conformance_recovery_approval_id",
            "conformance_recovery_approval_call",
            "refund",
        ),
    )
    await create(
        "conformance_input_recovery",
        status=SessionStatus.INTERRUPTED,
        events=[
            Event(
                id="conformance_input_recovery_event",
                type=EventType.SESSION_INTERRUPTED,
                session_id="conformance_input_recovery",
                payload={
                    **_tool_round_identity_payload(),
                    "manual_recovery_required": True,
                    "user_input": {
                        "input_id": "conformance_recovery_input_id",
                        **_tool_round_identity_payload(),
                        "tool_call_id": "conformance_recovery_input_call",
                        "question": "legacy-manual-recovery-secret-canary",
                        "options": ["yes", "legacy-manual-recovery-secret-canary"],
                    },
                    "tool_call_id": "conformance_recovery_input_call",
                    "tool_name": "ask_user",
                },
            )
        ],
        checkpoint=_input_checkpoint(
            "conformance_recovery_input_id",
            "conformance_recovery_input_call",
            "legacy-manual-recovery-secret-canary",
        ),
    )
    await create(
        "conformance_round_recovery",
        status=SessionStatus.FAILED,
        events=[
            Event(
                id="conformance_round_started",
                type=EventType.TOOL_CALL_STARTED,
                session_id="conformance_round_recovery",
                tool_name="charge",
                payload={
                    **_tool_round_identity_payload(),
                    "tool_call_id": "conformance_round_call",
                    "arguments": {},
                },
            ),
            Event(
                id="conformance_round_failed",
                type=EventType.SESSION_FAILED,
                session_id="conformance_round_recovery",
                payload={
                    **_tool_round_identity_payload(),
                    "manual_recovery_required": True,
                    "tool_call_id": "conformance_round_call",
                },
            ),
        ],
        checkpoint=_round_checkpoint(_TOOL_ROUND_ID, "conformance_round_call"),
    )
    await create(
        "conformance_stale_approval",
        status=SessionStatus.INTERRUPTED,
        events=[
            Event(
                id="conformance_stale_approval_event",
                type=EventType.TOOL_CALL_APPROVAL_REQUESTED,
                session_id="conformance_stale_approval",
                payload={
                    **_tool_round_identity_payload(),
                    "approval_id": "conformance_stale_approval_id",
                    "tool_call_id": "conformance_stale_approval_call",
                    "approval": {
                        "approval_id": "conformance_stale_approval_id",
                        **_tool_round_identity_payload(),
                        "tool_call_id": "conformance_stale_approval_call",
                        "tool_name": "deploy",
                    },
                },
            ),
            Event(
                id="conformance_stale_barrier",
                type=EventType.SESSION_RESUMED,
                session_id="conformance_stale_approval",
                payload=_tool_round_identity_payload(),
            ),
        ],
        checkpoint=_approval_checkpoint(
            "conformance_stale_approval_id",
            "conformance_stale_approval_call",
            "deploy",
        ),
    )
    await create(
        "conformance_malformed",
        status=SessionStatus.INTERRUPTED,
        events=[],
        checkpoint={"pending_tool_round": {"tool_calls": "not-an-array"}},
    )
    await create(
        "conformance_blank_approval_id",
        status=SessionStatus.INTERRUPTED,
        events=[],
        checkpoint={"pending_tool_approval": {"approval_id": "   "}},
    )
    await create(
        "conformance_blank_input_id",
        status=SessionStatus.INTERRUPTED,
        events=[],
        checkpoint={"pending_user_input": {"input_id": "   "}},
    )
    await create(
        "conformance_blank_round_id",
        status=SessionStatus.FAILED,
        events=[],
        checkpoint={
            "pending_tool_round": {
                "tool_round_id": "   ",
                "agent_name": "assistant",
                "tool_calls": [],
            }
        },
    )
    await create(
        "conformance_malformed_terminal",
        status=SessionStatus.FAILED,
        events=[
            Event(
                id="conformance_malformed_terminal_started",
                type=EventType.TOOL_CALL_STARTED,
                session_id="conformance_malformed_terminal",
                tool_name="charge",
                payload={
                    **_tool_round_identity_payload(_MALFORMED_TERMINAL_ROUND_ID),
                    "tool_call_id": "conformance_malformed_terminal_call",
                    "arguments": {},
                },
            ),
            Event(
                id="conformance_malformed_terminal_completed",
                type=EventType.TOOL_CALL_COMPLETED,
                session_id="conformance_malformed_terminal",
                tool_name="charge",
                payload={
                    **_tool_round_identity_payload(_MALFORMED_TERMINAL_ROUND_ID),
                    "tool_call_id": "conformance_malformed_terminal_call",
                },
            ),
            Event(
                id="conformance_malformed_terminal_other_started",
                type=EventType.TOOL_CALL_STARTED,
                session_id="conformance_malformed_terminal",
                tool_name="charge",
                payload={
                    **_tool_round_identity_payload(_MALFORMED_TERMINAL_ROUND_ID),
                    "tool_call_id": "conformance_malformed_terminal_other_call",
                    "arguments": {},
                },
            ),
        ],
        checkpoint={
            "pending_tool_round": {
                **_tool_round_identity_payload(_MALFORMED_TERMINAL_ROUND_ID),
                "agent_name": "assistant",
                "tool_calls": [
                    _pending_call("conformance_malformed_terminal_call", "charge"),
                    _pending_call("conformance_malformed_terminal_other_call", "charge"),
                ],
            }
        },
    )
    await create(
        "conformance_duplicate_terminal",
        status=SessionStatus.FAILED,
        events=[
            Event(
                id="conformance_duplicate_terminal_started",
                type=EventType.TOOL_CALL_STARTED,
                session_id="conformance_duplicate_terminal",
                tool_name="charge",
                payload={
                    **_tool_round_identity_payload(_DUPLICATE_TERMINAL_ROUND_ID),
                    "tool_call_id": "conformance_duplicate_terminal_call",
                    "arguments": {},
                },
            ),
            Event(
                id="conformance_duplicate_terminal_completed_first",
                type=EventType.TOOL_CALL_COMPLETED,
                session_id="conformance_duplicate_terminal",
                tool_name="charge",
                payload={
                    **_tool_round_identity_payload(_DUPLICATE_TERMINAL_ROUND_ID),
                    "tool_call_id": "conformance_duplicate_terminal_call",
                    "result": {"content": "first", "is_error": False},
                },
            ),
            Event(
                id="conformance_duplicate_terminal_completed_second",
                type=EventType.TOOL_CALL_COMPLETED,
                session_id="conformance_duplicate_terminal",
                tool_name="charge",
                payload={
                    **_tool_round_identity_payload(_DUPLICATE_TERMINAL_ROUND_ID),
                    "tool_call_id": "conformance_duplicate_terminal_call",
                    "result": {"content": "second", "is_error": False},
                },
            ),
        ],
        checkpoint=_round_checkpoint(
            _DUPLICATE_TERMINAL_ROUND_ID,
            "conformance_duplicate_terminal_call",
        ),
    )
    await create(
        "conformance_reconciled_terminal",
        status=SessionStatus.FAILED,
        events=[
            Event(
                id="conformance_reconciled_terminal_started",
                type=EventType.TOOL_CALL_STARTED,
                session_id="conformance_reconciled_terminal",
                tool_name="charge",
                payload={
                    **_tool_round_identity_payload(_RECONCILED_TERMINAL_ROUND_ID),
                    "tool_call_id": "conformance_reconciled_terminal_call",
                    "arguments": {},
                },
            ),
            Event(
                id="conformance_reconciled_terminal_malformed",
                type=EventType.TOOL_CALL_COMPLETED,
                session_id="conformance_reconciled_terminal",
                tool_name="charge",
                payload={
                    **_tool_round_identity_payload(_RECONCILED_TERMINAL_ROUND_ID),
                    "tool_call_id": "conformance_reconciled_terminal_call",
                },
            ),
            Event(
                id="conformance_reconciled_terminal_manual",
                type=EventType.TOOL_CALL_COMPLETED,
                session_id="conformance_reconciled_terminal",
                tool_name="charge",
                payload={
                    **_tool_round_identity_payload(_RECONCILED_TERMINAL_ROUND_ID),
                    "tool_call_id": "conformance_reconciled_terminal_call",
                    "manual_recovery": True,
                    "result": {"content": "verified", "is_error": False},
                },
            ),
        ],
        checkpoint=_round_checkpoint(
            _RECONCILED_TERMINAL_ROUND_ID,
            "conformance_reconciled_terminal_call",
        ),
    )
    await create(
        "conformance_normalized_lookup",
        status=SessionStatus.INTERRUPTED,
        events=[
            Event(
                id="conformance_normalized_lookup_event",
                type=EventType.TOOL_CALL_APPROVAL_REQUESTED,
                session_id="conformance_normalized_lookup",
                payload={
                    **_tool_round_identity_payload(),
                    "approval_id": "   ",
                    "tool_call_id": "conformance_normalized_lookup_call",
                    "approval": {
                        "approval_id": "conformance_normalized_lookup_id",
                        **_tool_round_identity_payload(),
                        "tool_call_id": "conformance_normalized_lookup_call",
                        "tool_name": "deploy",
                    },
                },
            )
        ],
        checkpoint=_approval_checkpoint(
            "conformance_normalized_lookup_id",
            "conformance_normalized_lookup_call",
            "deploy",
        ),
    )
    await create(
        "conformance_conflicting_input_identity",
        status=SessionStatus.INTERRUPTED,
        events=[
            Event(
                id="conformance_conflicting_input_event",
                type=EventType.SESSION_AWAITING_USER_INPUT,
                session_id="conformance_conflicting_input_identity",
                payload={
                    **_tool_round_identity_payload(),
                    "model_attempt_id": f"matt_{'9' * 32}",
                    "input_id": "conformance_conflicting_input_id",
                    "tool_call_id": "conformance_conflicting_input_call",
                    "question": "Deploy?",
                },
            )
        ],
        checkpoint=_input_checkpoint(
            "conformance_conflicting_input_id",
            "conformance_conflicting_input_call",
            "Deploy?",
        ),
    )
    await create(
        "conformance_conflicting_nested_approval_identity",
        status=SessionStatus.INTERRUPTED,
        events=[
            Event(
                id="conformance_conflicting_nested_approval_event",
                type=EventType.TOOL_CALL_APPROVAL_REQUESTED,
                session_id="conformance_conflicting_nested_approval_identity",
                payload={
                    **_tool_round_identity_payload(),
                    "approval_id": "conformance_conflicting_nested_approval_id",
                    "tool_call_id": "conformance_conflicting_nested_approval_call",
                    "approval": {
                        "approval_id": "conformance_conflicting_nested_approval_id",
                        **_tool_round_identity_payload(),
                        "model_attempt_id": f"matt_{'9' * 32}",
                        "tool_call_id": "conformance_conflicting_nested_approval_call",
                        "tool_name": "deploy",
                        "arguments": {},
                    },
                },
            )
        ],
        checkpoint=_approval_checkpoint(
            "conformance_conflicting_nested_approval_id",
            "conformance_conflicting_nested_approval_call",
            "deploy",
        ),
    )
    await create(
        "conformance_sibling_approval_call",
        status=SessionStatus.INTERRUPTED,
        events=[
            Event(
                id="conformance_sibling_approval_event",
                type=EventType.TOOL_CALL_APPROVAL_REQUESTED,
                session_id="conformance_sibling_approval_call",
                payload={
                    **_tool_round_identity_payload(),
                    "approval_id": "conformance_sibling_approval_id",
                    "tool_call_id": "conformance_sibling_call",
                    "approval": {
                        "approval_id": "conformance_sibling_approval_id",
                        **_tool_round_identity_payload(),
                        "tool_call_id": "conformance_sibling_call",
                        "tool_name": "rollback",
                        "arguments": {},
                    },
                },
            )
        ],
        checkpoint={
            "pending_tool_approval": {
                "approval_id": "conformance_sibling_approval_id",
                **_tool_round_identity_payload(),
                "tool_call_id": "conformance_gating_approval_call",
                "tool_name": "deploy",
                "arguments": {},
                "agent_name": "assistant",
                "publish_arguments": True,
                "tool_calls": [
                    _pending_call("conformance_gating_approval_call", "deploy"),
                    _pending_call("conformance_sibling_call", "rollback"),
                ],
            }
        },
    )
    await create(
        "conformance_sibling_input_call",
        status=SessionStatus.INTERRUPTED,
        events=[
            Event(
                id="conformance_sibling_input_event",
                type=EventType.SESSION_AWAITING_USER_INPUT,
                session_id="conformance_sibling_input_call",
                payload={
                    **_tool_round_identity_payload(),
                    "input_id": "conformance_sibling_input_id",
                    "tool_call_id": "conformance_input_sibling_call",
                    "question": "Wrong question?",
                },
            )
        ],
        checkpoint={
            "pending_user_input": {
                "input_id": "conformance_sibling_input_id",
                **_tool_round_identity_payload(),
                "tool_call_id": "conformance_gating_input_call",
                "tool_name": "ask_user",
                "question": "Deploy?",
                "options": ["yes", "no"],
                "arguments": {},
                "agent_name": "assistant",
                "tool_calls": [
                    _pending_call("conformance_gating_input_call", "ask_user"),
                    _pending_call("conformance_input_sibling_call", "read_file"),
                ],
            }
        },
    )
    await create(
        "conformance_completed_with_pending_state",
        status=SessionStatus.COMPLETED,
        events=[
            _approval_request_event(
                event_id="conformance_completed_approval_event",
                session_id="conformance_completed_with_pending_state",
                approval_id="conformance_completed_approval_id",
                tool_call_id="conformance_completed_approval_call",
                tool_name="deploy",
            )
        ],
        checkpoint=_approval_checkpoint(
            "conformance_completed_approval_id",
            "conformance_completed_approval_call",
            "deploy",
        ),
    )
    await create(
        "conformance_running_round_recovery",
        status=SessionStatus.RUNNING,
        events=[
            Event(
                id="conformance_running_round_started",
                type=EventType.TOOL_CALL_STARTED,
                session_id="conformance_running_round_recovery",
                tool_name="charge",
                payload={
                    **_tool_round_identity_payload(),
                    "tool_call_id": "conformance_running_round_call",
                    "arguments": {},
                },
            )
        ],
        checkpoint=_round_checkpoint(
            _TOOL_ROUND_ID,
            "conformance_running_round_call",
        ),
    )

    running = await store.query_pending_actions(
        PendingActionQuery(
            session_id="conformance_running_round_recovery",
            statuses=frozenset({SessionStatus.RUNNING}),
        )
    )
    assert len(running.actions) == 1
    assert running.actions[0].kind is PendingActionKind.MANUAL_RECOVERY
    assert running.actions[0].tool_call_id == "conformance_running_round_call"
    assert running.issues == []

    actions = []
    cursor: str | None = None
    while True:
        page = await store.query_pending_actions(PendingActionQuery(limit=2, cursor=cursor))
        actions.extend(page.actions)
        if not page.has_more:
            break
        assert page.next_cursor is not None
        cursor = page.next_cursor

    by_session = {action.session.id: action for action in actions}
    assert set(by_session) == {
        "conformance_approval",
        "conformance_input",
        "conformance_approval_recovery",
        "conformance_input_recovery",
        "conformance_round_recovery",
        "conformance_malformed_terminal",
        "conformance_duplicate_terminal",
    }
    assert by_session["conformance_approval"].kind == PendingActionKind.TOOL_APPROVAL
    assert by_session["conformance_approval"].round_id == _TOOL_ROUND_ID
    assert by_session["conformance_approval"].tool_call_id == "conformance_approval_call"
    assert by_session["conformance_approval"].policy_evidence == "authoritative"
    assert by_session["conformance_input"].kind == PendingActionKind.USER_INPUT
    assert by_session["conformance_input"].round_id == _TOOL_ROUND_ID
    assert by_session["conformance_input"].tool_call_id == "conformance_input_call"
    assert by_session["conformance_approval_recovery"].kind == PendingActionKind.MANUAL_RECOVERY
    assert by_session["conformance_input_recovery"].kind == PendingActionKind.MANUAL_RECOVERY
    assert by_session["conformance_input_recovery"].question is None
    assert by_session["conformance_input_recovery"].options == []
    assert "legacy-manual-recovery-secret-canary" not in repr(
        by_session["conformance_input_recovery"]
    )
    assert by_session["conformance_round_recovery"].kind == PendingActionKind.MANUAL_RECOVERY
    assert (
        by_session["conformance_malformed_terminal"].tool_call_id
        == "conformance_malformed_terminal_call"
    )
    assert (
        by_session["conformance_duplicate_terminal"].tool_call_id
        == "conformance_duplicate_terminal_call"
    )
    assert len({action.id for action in actions}) == len(actions)
    assert all(action.event.event.payload == {} for action in actions)

    malformed = await store.query_pending_actions(
        PendingActionQuery(session_id="conformance_malformed")
    )
    assert malformed.actions == []
    assert [issue.code for issue in malformed.issues] == ["source_invalid"]

    for session_id in (
        "conformance_blank_approval_id",
        "conformance_blank_input_id",
        "conformance_blank_round_id",
        "conformance_normalized_lookup",
        "conformance_approval_conflict",
        "conformance_conflicting_input_identity",
        "conformance_conflicting_nested_approval_identity",
        "conformance_sibling_approval_call",
        "conformance_sibling_input_call",
        "conformance_approval_unknown_round_call",
        "conformance_input_unknown_round_call",
        "conformance_round_unknown_call",
    ):
        blank_identifier = await store.query_pending_actions(
            PendingActionQuery(session_id=session_id)
        )
        assert blank_identifier.actions == []
        assert [issue.code for issue in blank_identifier.issues] == ["source_invalid"]

    malformed_terminal = await store.query_pending_actions(
        PendingActionQuery(session_id="conformance_malformed_terminal")
    )
    assert len(malformed_terminal.actions) == 1
    assert malformed_terminal.actions[0].kind == PendingActionKind.MANUAL_RECOVERY
    assert malformed_terminal.issues == []

    duplicate_terminal = await store.query_pending_actions(
        PendingActionQuery(session_id="conformance_duplicate_terminal")
    )
    assert len(duplicate_terminal.actions) == 1
    assert duplicate_terminal.actions[0].kind == PendingActionKind.MANUAL_RECOVERY
    assert duplicate_terminal.issues == []

    reconciled_terminal = await store.query_pending_actions(
        PendingActionQuery(session_id="conformance_reconciled_terminal")
    )
    assert reconciled_terminal.actions == []
    assert reconciled_terminal.issues == []

    completed = await store.query_pending_actions(
        PendingActionQuery(session_id="conformance_completed_with_pending_state")
    )
    assert completed.actions == []
    assert [issue.code for issue in completed.issues] == ["source_invalid"]
    assert completed.issues[0].status == SessionStatus.COMPLETED

    repeated = await store.query_pending_actions(
        PendingActionQuery(session_id="conformance_input_recovery")
    )
    assert [action.id for action in repeated.actions] == [
        by_session["conformance_input_recovery"].id
    ]
    manual = await store.query_pending_actions(
        PendingActionQuery(kind=PendingActionKind.MANUAL_RECOVERY, q="recovery")
    )
    assert {action.session.id for action in manual.actions} == {
        "conformance_approval_recovery",
        "conformance_input_recovery",
        "conformance_round_recovery",
        "conformance_malformed_terminal",
        "conformance_duplicate_terminal",
    }

    from cayu.runtime import HumanAttentionRequest

    for action in manual.actions:
        attention = HumanAttentionRequest.from_pending_action(action)
        assert action.session.instance_id == (await store.load(action.session.id)).instance_id
        assert attention is not None and attention.reference.kind == "manual_recovery"
        assert attention.summary == "Manual recovery required."
        assert "arguments" not in attention.model_dump_json()

    # Resumed tool events carry both their call id and the pause id. Once the
    # pause checkpoint is cleared, the surviving round must still discover its
    # ledger through the call identity.
    for identity_digit, pause_key in zip(("e", "f"), ("approval_id", "input_id"), strict=True):
        session_id = f"conformance_{pause_key}_tagged_ledger"
        tool_call_id = f"{session_id}_call"
        tool_round_id = f"tround_{identity_digit * 32}"
        await create(
            session_id,
            status=SessionStatus.FAILED,
            events=[
                Event(
                    id=f"{session_id}_started",
                    type=EventType.TOOL_CALL_STARTED,
                    session_id=session_id,
                    tool_name="charge",
                    payload={
                        **_tool_round_identity_payload(tool_round_id),
                        "tool_call_id": tool_call_id,
                        "arguments": {},
                        pause_key: f"{session_id}_pause",
                    },
                )
            ],
            checkpoint=_round_checkpoint(tool_round_id, tool_call_id),
        )
        tagged_ledger = await store.query_pending_actions(PendingActionQuery(session_id=session_id))
        assert len(tagged_ledger.actions) == 1
        assert tagged_ledger.actions[0].kind == PendingActionKind.MANUAL_RECOVERY
        assert tagged_ledger.actions[0].tool_call_id == tool_call_id
        assert tagged_ledger.issues == []

    # A round that resumed after its approval or answer and then crashed inside a
    # call waits on that call's recovery, which keeps the pause's identity. The same
    # round with contradictory tool evidence is still invalid.
    for pause_key in ("approval_id", "input_id"):
        for conflicting in (False, True):
            session_id = f"conformance_{pause_key}_crashed_round" + (
                "_conflict" if conflicting else ""
            )
            pause_id, gating_call = f"{session_id}_pause", f"{session_id}_gate"
            crashed_call = f"{session_id}_charge"
            if pause_key == "approval_id":
                checkpoint = _approval_checkpoint(pause_id, gating_call, "deploy")
                checkpoint["pending_tool_approval"]["tool_calls"].append(
                    _pending_call(crashed_call, "charge")
                )
                gate = _approval_request_event(
                    event_id=f"{session_id}_request",
                    session_id=session_id,
                    approval_id=pause_id,
                    tool_call_id=gating_call,
                    tool_name="deploy",
                )
                gate.payload["approval"]["tool_calls"] = checkpoint["pending_tool_approval"][
                    "tool_calls"
                ]
            else:
                checkpoint = _input_checkpoint(pause_id, gating_call, "Deploy?")
                checkpoint["pending_user_input"]["tool_calls"].append(
                    _pending_call(crashed_call, "charge")
                )
                gate = Event(
                    id=f"{session_id}_request",
                    type=EventType.SESSION_AWAITING_USER_INPUT,
                    session_id=session_id,
                    payload={
                        **_tool_round_identity_payload(),
                        "input_id": pause_id,
                        "tool_call_id": gating_call,
                        "question": "Deploy?",
                        "options": ["yes", "no"],
                    },
                )
            started = Event(
                id=f"{session_id}_started",
                type=EventType.TOOL_CALL_STARTED,
                session_id=session_id,
                tool_name="charge",
                payload={
                    **_tool_round_identity_payload(),
                    "tool_call_id": crashed_call,
                    "arguments": {},
                    pause_key: pause_id,
                },
            )
            # A stop that found the round's tool evidence contradictory says so.
            contradicted = Event(
                id=f"{session_id}_contradicted",
                type=EventType.SESSION_INTERRUPTED,
                session_id=session_id,
                payload={
                    **_tool_round_identity_payload(),
                    TOOL_EVIDENCE_CONFLICT_PAYLOAD_KEY: True,
                },
            )
            await create(
                session_id,
                status=SessionStatus.INTERRUPTED,
                events=[gate, started, *([contradicted] if conflicting else [])],
                checkpoint=checkpoint,
            )
            crashed = await store.query_pending_actions(PendingActionQuery(session_id=session_id))
            if conflicting:
                assert crashed.actions == []
                assert [issue.code for issue in crashed.issues] == ["source_invalid"]
                continue
            assert crashed.issues == []
            [recovery] = crashed.actions
            assert recovery.kind is PendingActionKind.MANUAL_RECOVERY
            assert (recovery.round_id, recovery.tool_call_id, recovery.tool_name) == (
                _TOOL_ROUND_ID,
                crashed_call,
                "charge",
            )
            assert getattr(recovery, pause_key) == pause_id

    # Checkpoint state is replaceable. Clearing and then reintroducing the same
    # durable identifier must behave identically in memory and in SQL stores.
    await store.checkpoint("conformance_approval", {})
    assert not (
        await store.query_pending_actions(PendingActionQuery(session_id="conformance_approval"))
    ).actions
    await store.checkpoint(
        "conformance_approval",
        _approval_checkpoint(
            "conformance_approval_id",
            "conformance_approval_call",
            "deploy",
        ),
    )
    restored = await store.query_pending_actions(
        PendingActionQuery(session_id="conformance_approval")
    )
    assert len(restored.actions) == 1
    assert restored.actions[0].approval_id == "conformance_approval_id"
    await store.checkpoint(
        "conformance_approval",
        _approval_checkpoint(
            "conformance_alternate_approval_id",
            "conformance_alternate_approval_call",
            "rollback",
        ),
    )
    alternate = await store.query_pending_actions(
        PendingActionQuery(session_id="conformance_approval")
    )
    assert len(alternate.actions) == 1
    assert alternate.actions[0].approval_id == "conformance_alternate_approval_id"

    await create(
        "conformance_oversized_resolved",
        status=SessionStatus.FAILED,
        events=[
            Event(
                id="conformance_oversized_started",
                type=EventType.TOOL_CALL_STARTED,
                session_id="conformance_oversized_resolved",
                tool_name="charge",
                payload={
                    "tool_round_id": _OVERSIZED_ROUND_ID,
                    "tool_call_id": "conformance_oversized_call",
                    "arguments": {},
                },
            ),
            Event(
                id="conformance_oversized_completed",
                type=EventType.TOOL_CALL_COMPLETED,
                session_id="conformance_oversized_resolved",
                tool_name="charge",
                payload={
                    "tool_round_id": _OVERSIZED_ROUND_ID,
                    "tool_call_id": "conformance_oversized_call",
                    "result": {"content": "x" * 4096},
                },
            ),
            Event(
                id="conformance_oversized_failed",
                type=EventType.SESSION_FAILED,
                session_id="conformance_oversized_resolved",
                payload={"error": "worker stopped after recording the result"},
            ),
        ],
        checkpoint=_round_checkpoint(
            _OVERSIZED_ROUND_ID,
            "conformance_oversized_call",
        ),
    )
    with patch.object(contracts, "MAX_PENDING_ACTION_SOURCE_BYTES", 1024):
        oversized_resolved = await store.query_pending_actions(
            PendingActionQuery(session_id="conformance_oversized_resolved")
        )
    assert oversized_resolved.actions == []
    assert [issue.session_id for issue in oversized_resolved.issues] == [
        "conformance_oversized_resolved"
    ]

    overcomplex_session_id = "conformance_overcomplex_round"
    await create(
        overcomplex_session_id,
        status=SessionStatus.FAILED,
        events=[],
        checkpoint={
            "pending_tool_round": {
                **_tool_round_identity_payload(_OVERCOMPLEX_ROUND_ID),
                "agent_name": "assistant",
                "tool_calls": [
                    _pending_call(f"conformance_overcomplex_call_{index}", "charge")
                    for index in range(MAX_PENDING_ACTION_TOOL_CALLS + 1)
                ],
            }
        },
    )
    overcomplex = await store.query_pending_actions(
        PendingActionQuery(session_id=overcomplex_session_id)
    )
    assert overcomplex.actions == []
    assert [issue.session_id for issue in overcomplex.issues] == [overcomplex_session_id]
    assert overcomplex.issues[0].code == "source_too_complex"

    overcomplex_pause_cases = (
        (
            "conformance_overcomplex_approval",
            _approval_checkpoint(
                "conformance_overcomplex_approval_id",
                "conformance_overcomplex_approval_call",
                "deploy",
            ),
            "pending_tool_approval",
            "conformance_overcomplex_approval_call",
            "deploy",
        ),
        (
            "conformance_overcomplex_input",
            _input_checkpoint(
                "conformance_overcomplex_input_id",
                "conformance_overcomplex_input_call",
                "Continue?",
            ),
            "pending_user_input",
            "conformance_overcomplex_input_call",
            "ask_user",
        ),
    )
    for (
        overcomplex_pause_session_id,
        overcomplex_pause_checkpoint,
        checkpoint_key,
        gating_call_id,
        gating_tool_name,
    ) in overcomplex_pause_cases:
        pause_state = overcomplex_pause_checkpoint[checkpoint_key]
        pause_state["tool_calls"] = [
            _pending_call(gating_call_id, gating_tool_name),
            *[
                _pending_call(
                    f"{overcomplex_pause_session_id}_call_{index}",
                    "charge",
                )
                for index in range(MAX_PENDING_ACTION_TOOL_CALLS)
            ],
        ]
        await create(
            overcomplex_pause_session_id,
            status=SessionStatus.INTERRUPTED,
            events=[],
            checkpoint=overcomplex_pause_checkpoint,
        )
        overcomplex_pause = await store.query_pending_actions(
            PendingActionQuery(session_id=overcomplex_pause_session_id)
        )
        assert overcomplex_pause.actions == []
        assert [issue.session_id for issue in overcomplex_pause.issues] == [
            overcomplex_pause_session_id
        ]
        assert overcomplex_pause.issues[0].code == "source_too_complex"

    # A provider may reuse a tool-call id in a later execution. Historical
    # evidence for that id must be excluded by execution identity before byte
    # accounting and per-call complexity limits are applied.
    reused_call_id = "conformance_reused_call"
    reused_round_id = f"tround_{'9' * 32}"
    old_identity = {
        "model_step_id": f"mstep_{'a' * 32}",
        "model_attempt_id": f"matt_{'b' * 32}",
        "tool_round_id": f"tround_{'c' * 32}",
    }
    await create(
        "conformance_reused_call_identity",
        status=SessionStatus.FAILED,
        events=[
            *[
                Event(
                    id=f"conformance_old_terminal_{index}",
                    type=EventType.TOOL_CALL_COMPLETED,
                    session_id="conformance_reused_call_identity",
                    tool_name="charge",
                    payload={
                        **old_identity,
                        "tool_call_id": reused_call_id,
                    },
                )
                for index in range(40)
            ],
            Event(
                id="conformance_current_started",
                type=EventType.TOOL_CALL_STARTED,
                session_id="conformance_reused_call_identity",
                tool_name="charge",
                payload={
                    **_tool_round_identity_payload(reused_round_id),
                    "tool_call_id": reused_call_id,
                    "arguments": {},
                },
            ),
        ],
        checkpoint=_round_checkpoint(reused_round_id, reused_call_id),
    )
    reused = await store.query_pending_actions(
        PendingActionQuery(
            session_id="conformance_reused_call_identity",
            max_result_bytes=8192,
        )
    )
    assert len(reused.actions) == 1
    assert reused.actions[0].kind == PendingActionKind.MANUAL_RECOVERY
    assert reused.issues == []

    # Current-identity evidence remains bounded even when durable history is
    # corrupted or adversarial. The query fails closed without materializing an
    # unbounded ledger.
    ledger_overcomplex_session_id = "conformance_overcomplex_ledger"
    ledger_overcomplex_call_id = "conformance_overcomplex_ledger_call"
    ledger_overcomplex_round_id = f"tround_{'d' * 32}"
    await create(
        ledger_overcomplex_session_id,
        status=SessionStatus.FAILED,
        events=[
            Event(
                id=f"conformance_overcomplex_ledger_{index}",
                type=EventType.TOOL_CALL_STARTED,
                session_id=ledger_overcomplex_session_id,
                tool_name="charge",
                payload={
                    **_tool_round_identity_payload(ledger_overcomplex_round_id),
                    "tool_call_id": ledger_overcomplex_call_id,
                    "arguments": {},
                },
            )
            for index in range(MAX_PENDING_ACTION_LEDGER_EVENTS_PER_CALL + 1)
        ],
        checkpoint=_round_checkpoint(
            ledger_overcomplex_round_id,
            ledger_overcomplex_call_id,
        ),
    )
    ledger_overcomplex = await store.query_pending_actions(
        PendingActionQuery(session_id=ledger_overcomplex_session_id)
    )
    assert ledger_overcomplex.actions == []
    assert [issue.session_id for issue in ledger_overcomplex.issues] == [
        ledger_overcomplex_session_id
    ]
    assert ledger_overcomplex.issues[0].code == "source_too_complex"
    assert "event per-call" in ledger_overcomplex.issues[0].detail

    async def create_approval(
        session_id: str,
        *,
        argument_bytes: int = 0,
        reason: str | None = None,
        extra: dict[str, Any] | None = None,
    ) -> None:
        approval_id = f"{session_id}_approval"
        call_id = f"{session_id}_call"
        arguments: dict[str, Any] = {"blob": "x" * argument_bytes} if argument_bytes else {}
        arguments.update(extra or {})
        checkpoint = _approval_checkpoint(approval_id, call_id, "deploy", arguments=arguments)
        if reason is not None:
            checkpoint["pending_tool_approval"].update(
                reason=reason, secret_resolution_scope="static"
            )
        await create(
            session_id,
            status=SessionStatus.INTERRUPTED,
            events=[
                _approval_request_event(
                    event_id=f"{session_id}_event",
                    session_id=session_id,
                    approval_id=approval_id,
                    tool_call_id=call_id,
                    tool_name="deploy",
                    arguments=arguments,
                )
            ],
            checkpoint=checkpoint,
        )

    # An argument that is explicitly null is part of the request, not a missing one.
    await create_approval("conformance_null_argument", extra={"note": None, "in": {"n": None}})
    with_null = await store.query_pending_actions(
        PendingActionQuery(session_id="conformance_null_argument")
    )
    assert with_null.issues == []
    assert [action.kind for action in with_null.actions] == [PendingActionKind.TOOL_APPROVAL]

    # A visible issue consumes one page slot and advances the cursor, allowing
    # operators to reach a normal action immediately behind it.
    await create_approval("conformance_small_behind")
    await create_approval("conformance_oversized_head", argument_bytes=16 * 1024)
    with patch.object(contracts, "MAX_PENDING_ACTION_SOURCE_BYTES", 8192):
        first = await store.query_pending_actions(
            PendingActionQuery(limit=1, max_result_bytes=4096)
        )
    assert first.actions == []
    assert [issue.session_id for issue in first.issues] == ["conformance_oversized_head"]
    assert first.has_more is True
    assert first.next_cursor is not None
    second = await store.query_pending_actions(
        PendingActionQuery(
            limit=1,
            cursor=first.next_cursor,
            max_result_bytes=4096,
        )
    )
    assert [action.session.id for action in second.actions] == ["conformance_small_behind"]
    assert second.issues == []
    assert second.total_count is None

    # The fifth row exists only to answer has_more for limit=1. Its payload must
    # not enter source measurement or materialization on this page.
    await create_approval("conformance_oversized_lookahead", argument_bytes=128 * 1024)
    for index in range(4):
        await create_approval(f"conformance_small_visible_{index}")
    lookahead = await store.query_pending_actions(
        PendingActionQuery(limit=1, max_result_bytes=32 * 1024)
    )
    assert len(lookahead.actions) == 1
    assert lookahead.issues == []
    assert lookahead.has_more is True
    assert lookahead.next_cursor is not None

    # Long arguments are stored several times over but never listed, so a session
    # that takes more than a page's shared budget is still listed, on its own page.
    prefix = "conformance_long_arguments"
    await create_approval(f"{prefix}_behind")
    await create_approval(f"{prefix}_waiting", argument_bytes=700 * 1024)
    await create_approval(f"{prefix}_ahead")
    names = [f"{prefix}_{name}" for name in ("ahead", "waiting", "behind")]
    pages: list[list[str]] = []
    cursor = None
    while True:
        page = await store.query_pending_actions_for_sessions(
            names, PendingActionQuery(cursor=cursor)
        )
        assert page.issues == []
        pages.append([action.session.id for action in page.actions])
        assert all(action.arguments is None for action in page.actions)
        if not page.has_more:
            break
        cursor = page.next_cursor
    assert pages == [[name] for name in names]

    # Why a call was held is listed, so a reason longer than the result may be is an
    # issue, and the session behind it is still reached.
    await create_approval("conformance_long_reason", reason="x" * 8192)
    names = ["conformance_long_reason", f"{prefix}_ahead"]
    unlisted = await store.query_pending_actions_for_sessions(
        names, PendingActionQuery(max_result_bytes=8192)
    )
    assert unlisted.actions == []
    assert [issue.session_id for issue in unlisted.issues] == names[:1]
    assert unlisted.issues[0].code == "source_too_large"
    assert "8192-byte result limit" in unlisted.issues[0].detail
    behind = await store.query_pending_actions_for_sessions(
        names, PendingActionQuery(max_result_bytes=8192, cursor=unlisted.next_cursor)
    )
    assert [action.session.id for action in behind.actions] == names[1:]

    # The reply never passes its limit, its computed fields included.
    whole = await store.query_pending_actions(PendingActionQuery(session_id=names[1]))
    size = len(whole.model_dump_json().encode())
    for max_bytes in (size - 1, size + 512):
        page = await store.query_pending_actions(
            PendingActionQuery(session_id=names[1], max_result_bytes=max_bytes)
        )
        assert len(page.model_dump_json().encode()) <= max_bytes
        assert len(page.actions) == (1 if max_bytes > size else 0)

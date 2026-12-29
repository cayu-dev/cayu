"""Recovering a recovery item from the inbox: the tool's reconciler checks the call.

A child process runs an ``EXTERNAL`` charge against a file-backed payment service and
dies mid-call, so the call's outcome is unknown. The server then recovers it through
``POST /api/inbox/{id}/settle`` with ``decision: recover``.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi import Request  # noqa: TC002 - FastAPI reads the annotation
from fastapi.testclient import TestClient
from pydantic import ValidationError
from tests.core.test_abandoned_session_resume import _replay_provider
from tests.runtime.runtime_provider_support import VersionedFakeProvider
from tests.server.test_server_inbox import _as, _authenticate, _items, _portal, _settle
from tests.server.test_workflow_event_exposure import _codec

from cayu import (
    AgentSpec,
    CayuApp,
    EventType,
    Message,
    RunRequest,
    Tool,
    ToolEffect,
    ToolResult,
    ToolSpec,
)
from cayu.approvals.actors import (
    RESOLUTION_DECISION_DIGEST_FIELD,
    ResolutionActor,
    ResolutionActorSource,
)
from cayu.approvals.tools import ToolApprovalDecision, ToolApprovalRequest
from cayu.approvals.user_input import USER_INPUT_DECISION_REASON_KEY, UserInputResponse
from cayu.providers import ModelStreamEvent
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.tool_effects import (
    ToolEffectReceipt,
    ToolEffectReconcilerSpec,
    ToolEffectReconciliationContext,
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationResult,
    operator_attested_reconciler,
)
from cayu.server import ServerConfig, ServerLifecycleConfig, create_server
from cayu.server.auth import AuthContext
from cayu.server.inbox import InboxSettleRequest
from cayu.server.proxy_identity import ControlPlaneRoles
from cayu.sessions import SessionExecutionConfig
from cayu.storage import SQLiteSessionStore
from cayu.tools import ToolPolicy, ToolPolicyDecision, ToolPolicyResult
from cayu.tools.user_input import UserInputTool
from cayu.vaults.redaction import SecretRedactor

_CHARGE_SCHEMA = {
    "type": "object",
    "properties": {"charge_id": {"type": "string"}},
    "required": ["charge_id"],
    "additionalProperties": False,
}


def _charges(ledger: Path) -> dict[str, dict]:
    return json.loads(ledger.read_text()) if ledger.exists() else {}


class _Charge(Tool):
    """Charges a card once: the payment service is a JSON file keyed by idempotency key."""

    def __init__(self, ledger: Path, *, status: str | None = None, crash: bool = False):
        self.spec = ToolSpec(
            name="charge_card",
            description="Charge the customer's card.",
            input_schema={"type": "object", "properties": {"amount": {"type": "integer"}}},
            effect=ToolEffect.EXTERNAL,
            execution_profile_identity=ExecutionProfileBehaviorIdentity(
                name="tests:inbox-recover-charge", behavior_version="1", implementation_version="1"
            ),
        )
        self.ledger = ledger
        self.status = status
        self.crash = crash

    async def run(self, context, arguments):
        with self.ledger.with_suffix(".calls").open("a") as calls:
            calls.write(context.idempotency_key + "\n")
        if self.status is not None:
            charges = _charges(self.ledger)
            charges[context.idempotency_key] = {
                "charge_id": f"ch_{len(charges) + 1}",
                "status": self.status,
            }
            self.ledger.write_text(json.dumps(charges))
        if self.crash:
            os._exit(137)
        return ToolResult(content="charged")


class _ChargeReconciler:
    """Asks the payment service what the call did. Never charges."""

    def __init__(self, ledger: Path):
        self.ledger = ledger

    async def reconcile(
        self, *, context: ToolEffectReconciliationContext, receipt: ToolEffectReceipt | None
    ) -> ToolEffectReconciliationResult:
        charge = _charges(self.ledger).get(context.idempotency_key)
        if receipt is not None and (
            charge is None or (receipt.structured or {}).get("charge_id") != charge["charge_id"]
        ):
            return ToolEffectReconciliationResult(outcome="conflict", observation="outcome_unknown")
        if charge is None:
            return ToolEffectReconciliationResult(
                outcome="not_found", observation="outcome_unknown"
            )
        outcome = "completed" if charge["status"] == "succeeded" else "failed"
        return ToolEffectReconciliationResult(
            outcome=outcome,
            observation="sent" if outcome == "completed" else "not_sent",
            receipt=ToolEffectReceipt(
                receipt_id=charge["charge_id"],
                receipt_schema="tests.charge",
                receipt_schema_version=1,
                tool_call_id=context.tool_call_id,
                idempotency_key=context.idempotency_key,
                tool_name=context.tool_name,
                outcome=outcome,
                message=f"Charge {charge['charge_id']} {charge['status']}.",
                structured={"charge_id": charge["charge_id"]},
                observed_at=datetime.now(UTC),
                source="reconciler",
            ),
        )


def _registration(kind: str, ledger: Path) -> ToolEffectReconciliationRegistration | None:
    if kind == "lookup":
        return ToolEffectReconciliationRegistration(
            reconciler=_ChargeReconciler(ledger),
            spec=ToolEffectReconcilerSpec(
                execution_profile_identity=ExecutionProfileBehaviorIdentity(
                    name="tests:charge-reconciler",
                    behavior_version="1",
                    implementation_version="1",
                ),
                receipt_schema="tests.charge",
                receipt_schema_version=1,
                supports_lookup=True,
                result_schema=_CHARGE_SCHEMA,
            ),
        )
    if kind == "attested":
        return operator_attested_reconciler(
            receipt_schema="tests.charge.attested", result_schema=_CHARGE_SCHEMA
        )
    return None


class _ApproveCharges(ToolPolicy):
    execution_profile_identity = ExecutionProfileBehaviorIdentity(
        name="tests:inbox-recover-approve-charges", behavior_version="1", implementation_version="1"
    )

    async def authorize(self, request):
        if request.tool_name == "charge_card":
            return ToolPolicyResult(decision=ToolPolicyDecision.REQUIRE_APPROVAL, reason="Charge?")
        return ToolPolicyResult(decision=ToolPolicyDecision.ALLOW)


def _charge_app(
    store,
    tool: _Charge,
    reconciler: str,
    provider,
    *,
    clock=None,
    pause: str = "none",
    secret: str | None = None,
) -> CayuApp:
    # "unrecorded": a call that keeps no effect record and isn't replayed.
    unrecorded = reconciler == "unrecorded"
    if unrecorded:
        tool.spec = tool.spec.model_copy(update={"effect": ToolEffect.NONE})
    app = CayuApp(
        session_store=store,
        enable_logging=False,
        secret_redactor=None if secret is None else SecretRedactor(secret),
        clock=clock,
        session_execution=SessionExecutionConfig(
            heartbeat_interval_seconds=0.05,
            lease_seconds=1.5,
            replay_interrupted_tool_calls=not unrecorded,
        ),
    )
    app.register_provider(provider, default=True)
    registration = _registration(reconciler, tool.ledger)
    app.register_agent(
        AgentSpec(name="assistant", model="fake-model"),
        tools=[tool, UserInputTool()] if pause.startswith("question") else [tool],
        tool_policy=_ApproveCharges() if pause == "approval" else None,
        tool_effect_reconcilers=None if registration is None else {"charge_card": registration},
    )
    return app


def _run_child() -> None:
    async def scenario() -> None:
        ledger = Path(os.environ["CAYU_RECOVER_TEST_LEDGER"])
        status = os.environ["CAYU_RECOVER_TEST_STATUS"]
        pause = os.environ["CAYU_RECOVER_TEST_PAUSE"]
        sid = os.environ["CAYU_RECOVER_TEST_SESSION"]
        calls = [
            ModelStreamEvent.tool_call(id="charge", name="charge_card", arguments={"amount": 42})
        ]
        if pause.startswith("question"):
            # "question-charge-first": the model asks after the charge, and the answer
            # gives no reason ("...-reasoned" gives one).
            calls.insert(
                len(calls) if pause.startswith("question-charge-first") else 0,
                ModelStreamEvent.tool_call(
                    id="ask", name="ask_user", arguments={"question": "Charge it?"}
                ),
            )
        app = _charge_app(
            SQLiteSessionStore(os.environ["CAYU_RECOVER_TEST_STORE"]),
            _Charge(ledger, status=None if status == "none" else status, crash=True),
            os.environ["CAYU_RECOVER_TEST_RECONCILER"],
            VersionedFakeProvider(
                [*calls, ModelStreamEvent.completed({"finish_reason": "tool_calls"})]
            ),
            pause=pause,
        )
        events = [
            event
            async for event in app.run(
                RunRequest(
                    agent_name="assistant",
                    session_id=sid,
                    messages=[Message.text("user", "Charge the card")],
                )
            )
        ]
        # The charge runs once the pause is decided, and the process dies inside it.
        if pause.startswith("question"):
            [asked] = [e for e in events if e.type is EventType.SESSION_AWAITING_USER_INPUT]
            decided = app.resolve_user_input(
                # Someone else answered, with a reason; whoever recovers keeps that answer.
                UserInputResponse(
                    session_id=sid,
                    input_id=asked.payload["input_id"],
                    answer="Yes",
                    metadata={}
                    if pause == "question-charge-first"
                    else {USER_INPUT_DECISION_REASON_KEY: "The customer agreed."},
                    # As the user-input route stamps a ProxyIdentityAuth caller, claims
                    # included; the events name the person without them.
                    resolved_by=ResolutionActor(
                        subject="answerer",
                        tenant="local",
                        source=ResolutionActorSource.HTTP_AUTH,
                        claims={"auth": "proxy-identity", "role": "member", "email": "a@x.test"},
                    ),
                )
            )
        elif pause == "approval":
            [asked] = [e for e in events if e.type is EventType.TOOL_CALL_APPROVAL_REQUESTED]
            decided = app.resolve_tool_approval(
                ToolApprovalRequest(
                    session_id=sid,
                    approval_id=asked.payload["approval_id"],
                    tool_round_id=asked.payload["approval"]["tool_round_id"],
                    tool_call_id="charge",
                    decision=ToolApprovalDecision.APPROVE,
                )
            )
        else:
            return
        async for _event in decided:
            pass

    asyncio.run(scenario())
    raise AssertionError("The charge did not stop inside its tool.")


def _crash(
    path: Path, ledger: Path, sid: str, reconciler: str, status: str, pause: str = "none"
) -> None:
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            "from tests.server.test_inbox_recover import _run_child; _run_child()",
        ],
        env={
            **os.environ,
            "CAYU_RECOVER_TEST_STORE": str(path),
            "CAYU_RECOVER_TEST_LEDGER": str(ledger),
            "CAYU_RECOVER_TEST_SESSION": sid,
            "CAYU_RECOVER_TEST_RECONCILER": reconciler,
            "CAYU_RECOVER_TEST_STATUS": status,
            "CAYU_RECOVER_TEST_PAUSE": pause,
        },
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert child.returncode == 137, (child.stdout, child.stderr)


@pytest.fixture
def recovery_auth():
    return _authenticate


@pytest.fixture
def crashed(request, tmp_path, recovery_auth):
    """A server over a store whose charge call crashed.

    Params: (reconciler, status[, pause[, secret]]); the secret is one the server redacts.
    """

    reconciler, status, *rest = request.param
    pause = rest[0] if rest else "none"
    secret = rest[1] if len(rest) > 1 else None
    path = tmp_path / "recover.sqlite"
    ledger = tmp_path / "charges.json"
    sid = "charge-" + uuid4().hex
    _crash(path, ledger, sid, reconciler, status, pause)
    recovery_now = datetime.now(UTC) + timedelta(minutes=2)
    app = _charge_app(
        SQLiteSessionStore(
            path,
            ownership_clock=lambda: recovery_now,
            public_authority_alias_codec=None if secret is None else _codec(),
        ),
        _Charge(ledger),
        reconciler,
        _replay_provider(),
        clock=lambda: recovery_now,
        pause=pause,
        secret=secret,
    )
    # Only the recovery below takes the session over, so it has ended when a test reads the inbox.
    lifecycle = ServerLifecycleConfig(
        orphaned_session_reconcile_interval_seconds=None, finish_stored_approvals=False
    )
    config = ServerConfig.protected(recovery_auth, lifecycle=lifecycle)
    with TestClient(create_server(app, config=config)) as client:

        async def recover() -> None:
            await app.recover_abandoned_sessions(inactive_for_seconds=0)

        _portal(client).call(recover)
        yield client, app, sid, ledger


def _terminal(client, app, sid):
    events = _portal(client).call(app.session_store.load_events, sid)
    return [
        event
        for event in events
        if event.type in {EventType.TOOL_CALL_COMPLETED, EventType.TOOL_CALL_FAILED}
    ]


def _counts(client, pause: str = "question") -> dict[str, int]:
    counts = client.get("/api/inbox/counts", headers=_as("signer")).json()["counts"]
    return {kind: counts.get(kind, 0) for kind in (pause, "recovery")}


def _calls(ledger: Path) -> int:
    return ledger.with_suffix(".calls").read_text().count("\n")


def _recorded_evidence(terminal) -> dict[str, str]:
    """The public receipt fields the terminal event recorded, as the settled item shows them."""

    recorded = terminal.payload["receipt_evidence"]
    return {
        name: recorded[name]
        for name in ("receipt_id", "receipt_schema", "outcome", "source", "receipt_digest")
    }


class _RecoveryRoles:
    control_plane_roles = ControlPlaneRoles(
        role_claim="access", full_access=("owner",), read_and_decide=("reader",)
    )

    def __call__(self, request: Request) -> AuthContext:
        return AuthContext(subject="reviewer", claims={"access": request.headers["x-access"]})


@pytest.mark.parametrize("recovery_auth", [_RecoveryRoles()])
@pytest.mark.parametrize("crashed", [("lookup", "succeeded"), ("none", "succeeded")], indirect=True)
def test_recovery_choices_follow_the_callers_access(crashed):
    client, _, _, _ = crashed
    for access in ("owner", "reader", "owner"):
        headers = {"x-access": access}
        page = client.get("/api/inbox", headers=headers)
        assert page.status_code == 200, page.text
        [item] = page.json()["items"]
        state = client.get(f"/api/inbox/{item['id']}", headers=headers)
        assert state.status_code == 200, state.text
        assert state.json()["status"] == "pending"
        choices = ["dismiss"] if item["recovery"] is None else ["recover", "dismiss"]
        expected = choices if access == "owner" else []
        assert item["decisions"] == state.json()["item"]["decisions"] == expected


@pytest.mark.parametrize("crashed", [("lookup", "succeeded")], indirect=True)
def test_a_lookup_settles_the_call_and_names_the_person(crashed):
    client, app, sid, ledger = crashed
    [item] = _items(client, "signer")
    assert item["decisions"] == ["recover", "dismiss"]
    assert item["recovery"] == {
        "evidence": "lookup",
        "evidence_schema": _CHARGE_SCHEMA,
        "answer_required": False,
    }
    unexplained = _settle(client, item["id"], "signer", decision="recover")
    assert unexplained.status_code == 422, unexplained.text
    worded = _settle(
        client,
        item["id"],
        "signer",
        decision="recover",
        reason="Checked.",
        outcome="completed",
        message="It went through.",
    )
    assert worded.status_code == 422, worded.text

    recovered = _settle(client, item["id"], "signer", decision="recover", reason="Look it up.")
    assert recovered.status_code == 200, recovered.text
    settlement = recovered.json()["item"]["settlement"]
    assert (settlement["decision"], settlement["reason"]) == ("recover", "Look it up.")
    assert settlement["decided_by"] == {"subject": "signer", "tenant": None, "source": "http_auth"}
    assert recovered.json()["replayed"] is False
    assert _items(client, "signer") == []

    [terminal] = _terminal(client, app, sid)
    assert terminal.type is EventType.TOOL_CALL_COMPLETED
    assert terminal.payload["effect_reconciled"] is True
    assert terminal.payload["reason"] == "Look it up."
    assert terminal.payload["resolved_by"]["subject"] == "signer"
    # The settled item names the receipt the reconciler looked up.
    assert settlement["evidence"] == _recorded_evidence(terminal)
    assert settlement["evidence"]["receipt_id"] == "ch_1"
    assert (settlement["evidence"]["source"], settlement["evidence"]["outcome"]) == (
        "reconciler",
        "completed",
    )
    # The charge ran once, before the crash, and never again.
    assert _calls(ledger) == 1

    again = _settle(client, item["id"], "signer", decision="recover", reason="Look it up.")
    assert again.status_code == 200, again.text
    assert again.json()["replayed"] is True
    other = _settle(client, item["id"], "bystander", decision="recover", reason="Look it up.")
    assert other.status_code == 409, other.text
    assert other.json()["detail"]["code"] == "already_settled"
    dismissed = _settle(client, item["id"], "bystander", decision="dismiss", reason="Late.")
    assert dismissed.status_code == 409, dismissed.text
    assert dismissed.json()["detail"]["item"]["settlement"]["decision"] == "recover"


@pytest.mark.parametrize("crashed", [("lookup", "declined")], indirect=True)
def test_a_reconciled_failure_settles_the_item(crashed):
    client, app, sid, ledger = crashed
    [item] = _items(client, "signer")
    recovered = _settle(client, item["id"], "signer", decision="recover", reason="Ask the bank.")
    assert recovered.status_code == 200, recovered.text
    assert recovered.json()["item"]["settlement"]["decision"] == "recover"
    [terminal] = _terminal(client, app, sid)
    assert terminal.type is EventType.TOOL_CALL_FAILED
    assert terminal.payload["effect_reconciled"] is True
    state = client.get(f"/api/inbox/{item['id']}", headers=_as("bystander")).json()
    assert state["status"] == "settled"
    assert state["settlement"]["reason"] == "Ask the bank."
    assert _calls(ledger) == 1


@pytest.mark.parametrize("crashed", [("lookup", "none")], indirect=True)
def test_a_lookup_that_finds_nothing_leaves_the_item_pending_until_a_pointer(crashed):
    client, app, sid, ledger = crashed
    [item] = _items(client, "signer")
    unknown = _settle(client, item["id"], "signer", decision="recover", reason="Look it up.")
    assert unknown.status_code == 409, unknown.text
    assert unknown.json()["detail"]["code"] == "outcome_still_unknown"
    # The check interrupted the session again: the same attention, raised anew.
    pending = unknown.json()["detail"]["item"]
    assert pending["status"] == "pending"
    [still] = _items(client, "signer")
    assert (still["id"], still["attention_id"]) == (pending["id"], item["attention_id"])
    item = still

    # The person found the charge elsewhere; the service now holds it.
    ledger.write_text(json.dumps({_key(ledger): {"charge_id": "ch_9", "status": "succeeded"}}))
    wrong = _settle(
        client,
        item["id"],
        "signer",
        decision="recover",
        reason="Found it.",
        structured={"charge_id": "ch_1"},
    )
    assert wrong.status_code == 409, wrong.text
    assert wrong.json()["detail"]["code"] == "evidence_rejected"
    assert "ch_1" not in wrong.text
    item = wrong.json()["detail"]["item"]["item"]
    malformed = _settle(
        client,
        item["id"],
        "signer",
        decision="recover",
        reason="Found it.",
        structured={"charge": "ch_9"},
    )
    assert malformed.status_code == 422, malformed.text
    assert "ch_9" not in malformed.text

    pointed = _settle(
        client,
        item["id"],
        "signer",
        decision="recover",
        reason="Found it.",
        structured={"charge_id": "ch_9"},
    )
    assert pointed.status_code == 200, pointed.text
    [terminal] = _terminal(client, app, sid)
    assert terminal.payload["result"]["structured"] == {"charge_id": "ch_9"}
    assert terminal.payload["receipt_evidence"]["source"] == "reconciler"
    shown = client.get(f"/api/inbox/{item['id']}", headers=_as("bystander")).json()
    assert shown["settlement"]["evidence"] == _recorded_evidence(terminal)
    assert shown["settlement"]["evidence"]["receipt_id"] == "ch_9"
    assert _calls(ledger) == 1


def _key(ledger: Path) -> str:
    return ledger.with_suffix(".calls").read_text().split()[0]


@pytest.mark.parametrize("crashed", [("attested", "succeeded")], indirect=True)
def test_an_attested_tool_settles_on_the_persons_pointer(crashed):
    client, app, sid, ledger = crashed
    [item] = _items(client, "signer")
    assert item["recovery"]["evidence"] == "structured"
    assert item["recovery"]["evidence_schema"] == _CHARGE_SCHEMA
    lookup = _settle(client, item["id"], "signer", decision="recover", reason="Look it up.")
    assert lookup.status_code == 422, lookup.text
    body = {"decision": "recover", "reason": "Saw it.", "structured": {"charge_id": "ch_1"}}
    recovered = _settle(client, item["id"], "signer", **body)
    assert recovered.status_code == 200, recovered.text
    [terminal] = _terminal(client, app, sid)
    assert terminal.payload["receipt_evidence"]["source"] == "operator"
    assert terminal.payload["result"]["structured"] == {"charge_id": "ch_1"}
    shown = client.get(f"/api/inbox/{item['id']}", headers=_as("bystander")).json()
    assert shown["settlement"]["evidence"] == _recorded_evidence(terminal)
    assert (
        shown["settlement"]["evidence"]["source"],
        shown["settlement"]["evidence"]["receipt_schema"],
    ) == (
        "operator",
        "tests.charge.attested",
    )
    assert terminal.payload["resolved_by"]["subject"] == "signer"
    replayed = _settle(client, item["id"], "signer", **body)
    assert replayed.status_code == 200, replayed.text
    assert replayed.json()["replayed"] is True
    assert _calls(ledger) == 1


@pytest.mark.parametrize("crashed", [("lookup", "succeeded", "none", "completed")], indirect=True)
def test_the_receipt_shows_as_the_events_show_it_when_a_secret_equals_its_outcome(crashed):
    client, app, sid, _ledger = crashed
    [item] = _items(client, "signer")
    recovered = _settle(client, item["id"], "signer", decision="recover", reason="Look it up.")
    assert recovered.status_code == 200, recovered.text
    public_sid = app.project_session_id_for_exposure(sid)
    events = client.get(f"/api/sessions/{public_sid}/events", headers=_as("signer")).json()
    [terminal] = [
        event["payload"]["receipt_evidence"]
        for event in events["events"]
        if event["type"] == EventType.TOOL_CALL_COMPLETED.value
    ]
    shown = client.get(f"/api/inbox/{item['id']}", headers=_as("bystander")).json()
    evidence = shown["settlement"]["evidence"]
    assert evidence == {name: terminal[name] for name in evidence}
    assert (evidence["outcome"], evidence["receipt_id"]) == ("completed", "ch_1")


@pytest.mark.parametrize("crashed", [("none", "succeeded")], indirect=True)
def test_an_external_call_without_a_reconciler_can_only_be_dismissed(crashed):
    client, _app, _sid, ledger = crashed
    [item] = _items(client, "signer")
    assert (item["decisions"], item["recovery"]) == (["dismiss"], None)
    refused = _settle(
        client,
        item["id"],
        "signer",
        decision="recover",
        reason="It went through.",
        structured={"charge_id": "ch_1"},
    )
    assert refused.status_code == 409, refused.text
    assert refused.json()["detail"]["code"] == "not_settleable"
    assert [listed["id"] for listed in _items(client, "signer")] == [item["id"]]
    dismissed = _settle(client, item["id"], "signer", decision="dismiss", reason="Ended.")
    assert dismissed.status_code == 200, dismissed.text
    assert dismissed.json()["item"]["settlement"]["evidence"] is None
    late = _settle(client, item["id"], "signer", decision="recover", reason="Ended.")
    assert late.status_code == 409, late.text
    assert late.json()["detail"]["code"] == "already_settled"
    assert late.json()["detail"]["item"]["settlement"]["decision"] == "dismiss"
    assert _calls(ledger) == 1


def test_recover_is_only_for_recovery_items_and_takes_its_own_fields() -> None:
    from tests.server.test_server_inbox import _app, _pause

    app = _app()
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _pause(client, app, "booking", "approver")
        [item] = _items(client, "signer")
        wrong_kind = _settle(client, item["id"], "signer", decision="recover", reason="No.")
        assert wrong_kind.status_code == 422, wrong_kind.text
        stray = _settle(
            client, item["id"], "signer", decision="approve", structured={"charge_id": "x"}
        )
        assert stray.status_code == 422, stray.text


def _lost_terminal_app():
    """An app whose ``remember`` call keeps no effect record and loses its terminal."""

    from tests.core.test_gateway_manual_recovery import _MemoryStore
    from tests.core.test_targeted_tool_grants import _GatewayRememberTool, _Provider

    class Provider(_Provider):
        async def stream(self, request):
            self.requests.append(request)
            if len(self.requests) == 1:
                yield ModelStreamEvent.tool_call(
                    id="remember-call", name="remember", arguments={"fact": "a fact"}
                )
                yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
            else:
                yield ModelStreamEvent.text_delta("done")
                yield ModelStreamEvent.completed({"finish_reason": "stop"})

    tool = _GatewayRememberTool()
    app = CayuApp(session_store=_MemoryStore(), enable_logging=False)
    app.register_provider(Provider(), default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake-model"), tools=[tool])
    return app, tool


async def _lose_the_terminal(app: CayuApp) -> None:
    async for _event in app.run(
        RunRequest(
            session_id="lost",
            agent_name="assistant",
            messages=[Message.text("user", "remember this")],
        )
    ):
        pass


def test_a_call_with_no_effect_record_takes_the_persons_outcome() -> None:
    app, tool = _lost_terminal_app()
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _portal(client).call(_lose_the_terminal, app)
        [item] = _items(client, "signer")
        assert item["decisions"] == ["recover", "dismiss"]
        assert item["recovery"] == {
            "evidence": "outcome",
            "evidence_schema": None,
            "answer_required": False,
        }
        lookup = _settle(client, item["id"], "signer", decision="recover", reason="Ran.")
        assert lookup.status_code == 422, lookup.text
        recovered = _settle(
            client,
            item["id"],
            "signer",
            decision="recover",
            reason="The fact is stored.",
            outcome="completed",
            message="remembered: a fact",
        )
        assert recovered.status_code == 200, recovered.text
        settlement = recovered.json()["item"]["settlement"]
        assert (settlement["decision"], settlement["reason"]) == ("recover", "The fact is stored.")
        assert settlement["decided_by"]["subject"] == "signer"
        assert len(tool.calls) == 1


@pytest.mark.parametrize("control", ["outcome_unknown", "manual_reconciliation_required"])
def test_a_recovered_failure_that_leaves_the_outcome_unknown_is_refused(control) -> None:
    app, tool = _lost_terminal_app()
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _portal(client).call(_lose_the_terminal, app)
        [item] = _items(client, "signer")
        refused = _settle(
            client,
            item["id"],
            "signer",
            decision="recover",
            reason="Check",
            outcome="failed",
            message="Timeout",
            structured={control: True},
        )
        assert refused.status_code == 422, refused.text
        with pytest.raises(ValidationError, match=control):
            InboxSettleRequest(
                decision="recover",
                reason="Check",
                outcome="failed",
                message="Timeout",
                structured={control: True},
            )
        assert [listed["id"] for listed in _items(client, "signer")] == [item["id"]]
        assert _terminal(client, app, "lost") == []

        failed = _settle(
            client,
            item["id"],
            "signer",
            decision="recover",
            reason="It timed out.",
            outcome="failed",
            message="Timeout",
            structured={control: False},
        )
        assert failed.status_code == 200, failed.text
        assert failed.json()["item"]["settlement"]["decision"] == "recover"
        assert _items(client, "signer") == []
        [terminal] = _terminal(client, app, "lost")
        assert terminal.type is EventType.TOOL_CALL_FAILED
        assert len(tool.calls) == 1


@pytest.mark.parametrize("crashed", [("lookup", "succeeded", "question")], indirect=True)
def test_a_call_that_crashed_in_a_questions_round_is_recovered_with_its_answer(crashed):
    client, app, sid, ledger = crashed
    [item] = _items(client, "signer")
    assert (item["kind"], item["question"]) == ("recovery", "Charge it?")
    assert _counts(client) == {"question": 0, "recovery": 1}
    assert item["decisions"] == ["recover", "dismiss"]
    # The round resumed with an answer on record, so the person needn't repeat it.
    assert item["recovery"] == {
        "evidence": "lookup",
        "evidence_schema": _CHARGE_SCHEMA,
        "answer_required": False,
    }
    repeated = _settle(
        client, item["id"], "signer", decision="recover", reason="Look it up.", answer="No"
    )
    assert repeated.status_code == 422, repeated.text

    recovered = _settle(client, item["id"], "signer", decision="recover", reason="Look it up.")
    assert recovered.status_code == 200, recovered.text
    assert recovered.json()["item"]["settlement"]["decision"] == "recover"
    assert _items(client, "signer") == []
    charge = [event for event in _terminal(client, app, sid) if event.tool_name == "charge_card"]
    assert [(event.type, event.payload["effect_reconciled"]) for event in charge] == [
        (EventType.TOOL_CALL_COMPLETED, True)
    ]
    assert charge[0].payload["resolved_by"]["subject"] == "signer"
    assert _calls(ledger) == 1


@pytest.mark.parametrize("crashed", [("lookup", "succeeded", "approval")], indirect=True)
def test_a_call_that_crashed_in_an_approvals_round_is_recovered(crashed):
    client, app, sid, ledger = crashed
    [item] = _items(client, "signer")
    assert (item["kind"], item["decisions"]) == ("recovery", ["recover", "dismiss"])
    assert _counts(client, "approval") == {"approval": 0, "recovery": 1}
    assert item["recovery"]["answer_required"] is False

    recovered = _settle(client, item["id"], "signer", decision="recover", reason="Look it up.")
    assert recovered.status_code == 200, recovered.text
    assert recovered.json()["item"]["settlement"]["decided_by"]["subject"] == "signer"
    assert _items(client, "signer") == []
    [terminal] = _terminal(client, app, sid)
    assert (terminal.type, terminal.payload["effect_reconciled"]) == (
        EventType.TOOL_CALL_COMPLETED,
        True,
    )
    assert _calls(ledger) == 1


@pytest.mark.parametrize("crashed", [("unrecorded", "succeeded", "question")], indirect=True)
def test_a_call_with_no_effect_record_after_an_answer_takes_the_persons_outcome(crashed):
    client, app, sid, ledger = crashed
    [item] = _items(client, "signer")
    # The answer on record goes with the recovery, so the person needn't repeat it.
    assert (item["kind"], item["decisions"]) == ("recovery", ["recover", "dismiss"])
    assert item["recovery"] == {
        "evidence": "outcome",
        "evidence_schema": None,
        "answer_required": False,
    }
    recovered = _settle(
        client,
        item["id"],
        "signer",
        decision="recover",
        reason="The charge went through.",
        outcome="completed",
        message="Charged 42.",
    )
    assert recovered.status_code == 200, recovered.text
    settlement = recovered.json()["item"]["settlement"]
    assert (settlement["decision"], settlement["decided_by"]["subject"]) == ("recover", "signer")
    [charge] = [event for event in _terminal(client, app, sid) if event.tool_name == "charge_card"]
    assert charge.type is EventType.TOOL_CALL_COMPLETED
    assert (charge.payload["resolved_by"]["subject"], charge.payload["reason"]) == (
        "signer",
        "The charge went through.",
    )
    assert _items(client, "signer") == []
    assert _calls(ledger) == 1


@pytest.mark.parametrize("crashed", [("lookup", "succeeded", "question")], indirect=True)
def test_a_call_that_crashed_in_a_questions_round_can_be_dismissed(crashed):
    client, _app, _sid, ledger = crashed
    [item] = _items(client, "signer")
    dismissed = _settle(client, item["id"], "signer", decision="dismiss", reason="Ended.")
    assert dismissed.status_code == 200, dismissed.text
    assert dismissed.json()["item"]["settlement"]["decision"] == "dismiss"
    assert _items(client, "signer") == []
    assert _calls(ledger) == 1


@pytest.fixture
def dynamic_scope(monkeypatch):
    """The crashed round resolved secrets dynamically, as under a vault or a proxy."""

    from cayu.sessions import _pending_approval_reader

    monkeypatch.setattr(
        _pending_approval_reader, "tool_round_secret_resolution_scope", lambda _round: "dynamic"
    )


@pytest.mark.parametrize("crashed", [("lookup", "succeeded")], indirect=True)
def test_a_reconciliation_under_a_dynamic_scope_records_the_reason(crashed, dynamic_scope):
    client, app, sid, _ledger = crashed
    [item] = _items(client, "signer")
    recovered = _settle(client, item["id"], "signer", decision="recover", reason="Look it up.")
    assert recovered.status_code == 200, recovered.text
    settlement = recovered.json()["item"]["settlement"]
    assert (settlement["decided_by"]["subject"], settlement["reason"]) == ("signer", "Look it up.")
    events = _portal(client).call(app.session_store.load_events, sid)
    [validated] = [e for e in events if e.type is EventType.TOOL_EFFECT_RECEIPT_VALIDATED]
    [terminal] = _terminal(client, app, sid)
    for event in (validated, terminal):
        assert event.payload["resolved_by"]["subject"] == "signer"
        assert event.payload["reason"] == "Look it up."
    # The receipt is shown as the events record it.
    shown = client.get(f"/api/inbox/{item['id']}", headers=_as("bystander")).json()
    assert shown["settlement"]["evidence"] == _recorded_evidence(terminal)
    assert shown["settlement"]["reason"] == "Look it up."


def test_a_recovery_under_a_dynamic_scope_records_its_reason_and_replays(dynamic_scope) -> None:
    app, tool = _lost_terminal_app()
    with TestClient(create_server(app, config=ServerConfig.protected(_authenticate))) as client:
        _portal(client).call(_lose_the_terminal, app)
        [item] = _items(client, "signer")
        body = {
            "decision": "recover",
            "reason": "The fact is stored.",
            "outcome": "completed",
            "message": "remembered: a fact",
        }
        recovered = _settle(client, item["id"], "signer", **body)
        assert recovered.status_code == 200, recovered.text
        assert recovered.json()["replayed"] is False
        assert recovered.json()["item"]["settlement"]["reason"] == "The fact is stored."
        again = _settle(client, item["id"], "signer", **body)
        assert again.status_code == 200, again.text
        assert again.json()["replayed"] is True
        changed = _settle(client, item["id"], "signer", **{**body, "reason": "Another reason."})
        assert changed.status_code == 409, changed.text
        assert changed.json()["detail"]["code"] == "already_settled"
        assert len(tool.calls) == 1
        # The decision's digest is durable but private: public events never show it.
        [stored] = _terminal(client, app, "lost")
        assert len(stored.payload[RESOLUTION_DECISION_DIGEST_FIELD]) == 64
        public = client.get("/api/sessions/lost/events", headers=_as("signer"))
        assert public.status_code == 200, public.text
        assert RESOLUTION_DECISION_DIGEST_FIELD not in public.text


@pytest.mark.parametrize(
    "crashed",
    [
        ("lookup", "succeeded", "question-charge-first"),
        ("lookup", "succeeded", "question-charge-first-reasoned"),
    ],
    indirect=True,
)
def test_a_call_before_its_answered_question_recovers_with_the_restated_answer(crashed):
    client, app, sid, ledger = crashed
    [item] = _items(client, "signer")
    # The round answered before the charge crashed, but its question's call never ran.
    assert item["recovery"]["answer_required"] is True
    other = _settle(
        client, item["id"], "signer", decision="recover", reason="Look it up.", answer="No"
    )
    assert other.status_code == 422, other.text
    recovered = _settle(
        client, item["id"], "signer", decision="recover", reason="Look it up.", answer="Yes"
    )
    assert recovered.status_code == 200, recovered.text
    # The round goes on in the background with the answer, under its own answerer.
    deadline = time.monotonic() + 30
    while "ask_user" not in (terminals := {e.tool_name: e for e in _terminal(client, app, sid)}):
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert terminals["charge_card"].payload["resolved_by"]["subject"] == "signer"
    assert terminals["charge_card"].payload["reason"] == "Look it up."
    assert terminals["ask_user"].payload["result"]["content"] == "Yes"
    # The question's call settles with the restated answer under the person who gave it.
    assert terminals["ask_user"].payload["resolved_by"]["subject"] == "answerer"
    assert _calls(ledger) == 1


@pytest.fixture
def reconciler_times_out(monkeypatch):
    from cayu.runtime._tool_effect_reconciliation import ToolEffectReconciliationTimeout

    async def reconcile(self, *, context, receipt):
        raise ToolEffectReconciliationTimeout("Effect reconciliation wait expired.")

    monkeypatch.setattr(_ChargeReconciler, "reconcile", reconcile)


@pytest.mark.parametrize("crashed", [("lookup", "succeeded", "question")], indirect=True)
def test_a_reconciler_timeout_in_a_questions_round_leaves_the_outcome_unknown(
    reconciler_times_out, crashed
):
    client, _app, _sid, _ledger = crashed
    [item] = _items(client, "signer")
    unknown = _settle(client, item["id"], "signer", decision="recover", reason="Look it up.")
    assert unknown.status_code == 409, unknown.text
    assert unknown.json()["detail"]["code"] == "outcome_still_unknown"


@pytest.mark.parametrize("crashed", [("lookup", "none", "question")], indirect=True)
def test_a_failed_check_in_a_questions_round_raises_the_item_anew(crashed):
    client, _app, _sid, _ledger = crashed
    [item] = _items(client, "signer")
    unknown = _settle(client, item["id"], "signer", decision="recover", reason="Look it up.")
    assert unknown.status_code == 409, unknown.text
    assert unknown.json()["detail"]["code"] == "outcome_still_unknown"
    raised = unknown.json()["detail"]["item"]
    assert raised["id"] != item["id"]
    [listed] = _items(client, "signer")
    assert (listed["id"], listed["attention_id"], listed["question"]) == (
        raised["id"],
        item["attention_id"],
        "Charge it?",
    )
    stale = _settle(client, item["id"], "signer", decision="recover", reason="Look it up.")
    assert stale.status_code == 409, stale.text
    assert [listed["id"] for listed in _items(client, "signer")] == [raised["id"]]

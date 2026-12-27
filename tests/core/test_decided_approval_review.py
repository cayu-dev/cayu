"""What a decided approval was about can be read back, as far as today's policy shows it."""

from __future__ import annotations

import asyncio
import contextlib
import sqlite3
from datetime import UTC, datetime, timedelta

import pytest
from tests.core.session_store_conformance.support import _public_authority_alias_codec

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.approvals import (
    ToolApprovalDecision,
    ToolApprovalRecoveryOutcome,
    ToolApprovalRecoveryRequest,
    ToolApprovalRequest,
    ToolArgumentReview,
)
from cayu.approvals.review import HumanReviewContext, HumanReviewDenied
from cayu.environments.base import Environment, EnvironmentSpec
from cayu.providers.base import ModelProvider, ModelStreamEvent
from cayu.runtime._abandoned_session_recovery import _abandoned_execution
from cayu.runtime._event_projection import public_event_envelope_alias
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import (
    IncompleteSessionRecoveryRequest,
    PendingActionQuery,
    SessionStatus,
)
from cayu.sessions.event_queries import EventQuery
from cayu.storage import SQLiteSessionStore
from cayu.tools.base import Tool, ToolEffect, ToolResult, ToolSpec
from cayu.tools.policy import ToolPolicy, ToolPolicyDecision, ToolPolicyResult
from cayu.vaults import StaticVault

SESSION = "pays"
EXPIRES = 600
CONTEXT = HumanReviewContext(recipient="operator", purpose="approvals")
KEY = b"test-fixture-only-binding-key-32-bytes"


def _identity(name):
    return ExecutionProfileBehaviorIdentity(
        name=name, behavior_version="1", implementation_version="1"
    )


class _Provider(ModelProvider):
    name = "scripted"
    execution_profile_identity = _identity("provider")

    def __init__(self, calls):
        self.calls = calls

    async def stream(self, request):
        if any(message.role == "tool" for message in request.messages):
            yield ModelStreamEvent.text_delta("Done.")
        else:
            for number in range(self.calls):
                arguments = {"payee": f"payee-{number}", "amount": "12", "note": "private"}
                yield ModelStreamEvent.tool_call(
                    id=f"call-{number}", name="pay", arguments=arguments
                )
        yield ModelStreamEvent.completed()


class _Pay(Tool):
    spec = ToolSpec(
        name="pay",
        description="Pay.",
        input_schema={
            "type": "object",
            "properties": {name: {"type": "string"} for name in ("payee", "amount", "note")},
        },
        effect=ToolEffect.IDEMPOTENT,
        max_terminal_payload_bytes=4096,
        execution_profile_identity=_identity("pay"),
    )

    def __init__(self, dies=False):
        self.dies = dies

    async def run(self, ctx, args):
        if self.dies:
            raise asyncio.CancelledError
        return ToolResult(content="Paid.")


class _ChangedPay(_Pay):
    """The tool after a deploy: a session that waited with the old one can't continue."""

    spec = _Pay.spec.model_copy(update={"execution_profile_identity": _identity("new-pay")})


class _Ask(ToolPolicy):
    execution_profile_identity = _identity("policy")

    async def authorize(self, request):
        return ToolPolicyResult(
            decision=ToolPolicyDecision.REQUIRE_APPROVAL,
            reason="Money.",
            approval_expires_in_seconds=EXPIRES,
        )


def _review(*fields, **options):
    return ToolArgumentReview({"pay": fields}, binding_key=KEY, **options)


def _app(path, *, calls=1, review=None, vault=False, dies=False, late=0, tool=None):
    store = SQLiteSessionStore(path, public_authority_alias_codec=_public_authority_alias_codec())
    app = CayuApp(
        session_store=store,
        human_review_policy=review,
        enable_logging=False,
        clock=lambda: datetime.now(UTC) + timedelta(seconds=late),
    )
    app.register_provider(_Provider(calls), default=True)
    if vault:
        spec = EnvironmentSpec(name="local", execution_profile_identity=_identity("local"))
        app.register_environment(
            Environment(spec, vault=StaticVault({"key": "obviously-fake"})), default=True
        )
    app.register_agent(
        AgentSpec(name="payer", model="test"), tools=[tool or _Pay(dies)], tool_policy=_Ask()
    )
    return app


async def _asked(app):
    request = RunRequest(
        agent_name="payer", session_id=SESSION, messages=[Message.text("user", "pay")]
    )
    async for _ in app.run(request):
        pass
    page = await app.session_store.query_pending_actions(PendingActionQuery(session_id=SESSION))
    return page.actions[0]


async def _decide(app, action, decision, **options):
    request = ToolApprovalRequest(
        session_id=SESSION,
        approval_id=action.approval_id,
        tool_round_id=action.round_id,
        tool_call_id=action.tool_call_id,
        decision=ToolApprovalDecision(decision),
        **options,
    )
    async for _ in app.resolve_tool_approval(request):
        pass


async def _read(app, action, context=CONTEXT):
    return await app.inspect_decided_approval(
        SESSION, approval_id=action.approval_id, context=context
    )


def _texts(view):
    return [field.text for field in view.fields]


async def _decided(path, decision="deny", **options):
    app = _app(path, **options)
    action = await _asked(app)
    await _decide(app, action, decision)
    await app.aclose()
    return action


@pytest.mark.parametrize("calls", [1, 2])
@pytest.mark.parametrize("decision", ["deny", "approve"])
def test_the_arguments_can_be_read_after_the_decision(tmp_path, decision, calls):
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        action = await _decided(path, decision, calls=calls)
        app = _app(path, calls=calls, review=_review("payee", "amount"))
        view = await _read(app, action)
        assert (view.status, view.reason) == ("permitted", None)
        assert view.decision == {"deny": "denied", "approve": "approved"}[decision]
        assert view.changed_by_approver is False
        assert [call.on_grant for call in view.calls] == ["eligible"] * calls
        shown = _texts(view)
        assert [text for text in shown if text.startswith("payee-")] == [
            f"payee-{number}" for number in range(calls)
        ]
        assert "private" not in str(view.model_dump())
        assert not hasattr(view, "reference")
        await app.aclose()

    asyncio.run(scenario())


def test_the_policy_of_now_decides(tmp_path):
    def nobody(context, *, session_id, session_metadata, action):
        return False

    async def scenario():
        path = tmp_path / "sessions.sqlite"
        action = await _decided(path)
        for review, expected in (
            (_review("payee", "amount"), ["payee-0", "12"]),
            (_review("amount"), ["12"]),
        ):
            app = _app(path, review=review)
            assert _texts(await _read(app, action)) == expected
            await app.aclose()
        for review in (None, _review("payee", authorize_recipient=nobody)):
            app = _app(path, review=review)
            for session_id in (SESSION, "never-existed"):
                with pytest.raises(HumanReviewDenied):
                    await app.inspect_decided_approval(
                        session_id, approval_id=action.approval_id, context=CONTEXT
                    )
            await app.aclose()

    asyncio.run(scenario())


def test_secrets_resolved_later_keep_them_withheld_unless_the_application_attests(tmp_path):
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        action = await _decided(path, vault=True)
        app = _app(path, vault=True, review=_review("payee"))
        view = await _read(app, action)
        assert (view.status, view.reason) == ("redacted", "withheld_by_policy")
        assert (view.decision, view.fields) == ("denied", ())
        await app.aclose()
        app = _app(path, vault=True, review=_review("payee", attest_listed_arguments=True))
        assert _texts(await _read(app, action)) == ["payee-0"]
        await app.aclose()

    asyncio.run(scenario())


def test_it_says_that_the_approver_changed_them(tmp_path):
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        app = _app(path)
        action = await _asked(app)
        changed = {"payee": "payee-0", "amount": "10", "note": "private"}
        await _decide(app, action, "approve", arguments=changed)
        await app.aclose()
        app = _app(path, review=_review("amount"))
        view = await _read(app, action)
        assert (view.changed_by_approver, _texts(view)) == (True, ["12"])
        await app.aclose()

    asyncio.run(scenario())


def test_a_call_settled_by_hand(tmp_path):
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        app = _app(path, dies=True)
        action = await _asked(app)
        with pytest.raises(asyncio.CancelledError):
            await _decide(app, action, "approve")
        await app.aclose()
        app = _app(path)
        request = ToolApprovalRecoveryRequest(
            session_id=SESSION,
            approval_id=action.approval_id,
            tool_round_id=action.round_id,
            tool_call_id=action.tool_call_id,
            outcome=ToolApprovalRecoveryOutcome.COMPLETED,
            message="The bank confirmed it.",
        )
        async for _ in app.recover_tool_approval(request):
            pass
        await app.aclose()
        app = _app(path, review=_review("payee"))
        view = await _read(app, action)
        assert (view.decision, _texts(view)) == ("approved", ["payee-0"])
        await app.aclose()

    asyncio.run(scenario())


def test_what_is_gone_is_said_with_its_reason(tmp_path):
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        app = _app(path, review=_review("payee"))
        action = await _asked(app)
        assert (await _read(app, action)).reason == "still_open"
        await app.aclose()
        app = _app(path)
        await _decide(app, action, "deny")
        await app.aclose()

        app = _app(path, review=_review("payee"))
        other = await app.inspect_decided_approval(SESSION, approval_id="other", context=CONTEXT)
        assert (other.status, other.reason) == ("unavailable", "approval_not_found")

        async def gone(*args):
            return None

        load, app._runtime_session_store.load_model_completion_stage = (
            app._runtime_session_store.load_model_completion_stage,
            gone,
        )
        view = await _read(app, action)
        assert (view.reason, view.decision) == ("arguments_not_stored", "denied")
        app._runtime_session_store.load_model_completion_stage = load
        await app.delete_session(SESSION)
        assert (await _read(app, action)).reason == "session_not_found"
        await app.aclose()

    asyncio.run(scenario())


# Every way in which a decision reaches the store: through the runtime's own view of it, or
# the store itself.
RUNTIME_WRITES = (
    "apply_invocation_lifecycle_command",
    "publish_session_operation",
    "transform_checkpoint",
    "transform_checkpoint_with_store_time",
    "transition_status_and_checkpoint",
)
STORE_WRITES = ("append_event", "append_events")
CHANGED = {"arguments": {"payee": "payee-0", "amount": "10", "note": "private"}}


async def _copies_after_each_write(path, app, action, decision, **options) -> list:
    """What a process that died after each write of the decision would have left behind."""

    copies = []

    def copy() -> None:
        copies.append(path.with_name(f"copy-{len(copies)}.sqlite"))
        with (
            contextlib.closing(sqlite3.connect(path)) as source,
            contextlib.closing(sqlite3.connect(copies[-1])) as target,
        ):
            source.backup(target)

    def copied(write):
        async def write_and_copy(*args, **kwargs):
            result = await write(*args, **kwargs)
            copy()
            return result

        return write_and_copy

    for store, names in (
        (app._runtime_session_store, RUNTIME_WRITES),
        (app.session_store, STORE_WRITES),
    ):
        for name in names:
            setattr(store, name, copied(getattr(store, name)))
    await _decide(app, action, decision, **options)
    await app.aclose()
    return copies


@pytest.mark.parametrize(
    ("decision", "options", "late", "tool", "expected"),
    [
        ("approve", {}, 0, None, ("approved", False)),
        ("approve", CHANGED, 0, None, ("approved", True)),
        ("deny", {}, 0, None, ("denied", False)),
        # Whoever answers too late, the approval had expired.
        ("approve", {}, EXPIRES + 1, None, ("expired", False)),
        ("deny", {}, EXPIRES + 1, None, ("expired", False)),
        # A denial that can't continue its session ends it in one write, before its events.
        ("deny", {}, 0, _ChangedPay(), ("denied", False)),
    ],
)
def test_a_decision_reads_the_same_wherever_its_process_died(
    tmp_path, decision, options, late, tool, expected
):
    async def scenario():
        path = tmp_path / "sessions.sqlite"
        app = _app(path)
        action = await _asked(app)
        await app.aclose()
        app = _app(path, late=late, tool=tool)
        copies = await _copies_after_each_write(path, app, action, decision, **options)
        read = []
        for copy in copies:
            # Read long after: a stored decision is judged at its own time.
            app = _app(copy, late=EXPIRES * 2, review=_review("payee"))
            view = await _read(app, action)
            await app.aclose()
            if view.reason == "still_open" and not read:
                continue  # Nothing about the decision is stored yet.
            assert _texts(view) == ["payee-0"]
            read.append((view.decision, view.changed_by_approver))
        assert len(read) > 1 and set(read) == {expected}

    asyncio.run(scenario())


def test_an_approval_whose_session_was_closed(tmp_path):
    async def scenario():
        waiting = tmp_path / "waiting.sqlite"
        app = _app(waiting, review=_review("payee"))
        action = await _asked(app)
        await app.close_session(SESSION, reason="Not needed.")
        view = await _read(app, action)
        assert (view.status, view.decision, _texts(view)) == ("permitted", None, ["payee-0"])
        await app.aclose()

        # Approved, and closed before the call began: still what the person decided.
        path = tmp_path / "sessions.sqlite"
        app = _app(path)
        action = await _asked(app)
        copies = await _copies_after_each_write(path, app, action, "approve")
        closed = 0
        for copy in copies:
            app = _app(copy, review=_review("payee"))
            types = [event.type for event in await app.session_store.load_events(SESSION)]
            if EventType.TOOL_CALL_APPROVED in types and EventType.TOOL_CALL_STARTED not in types:
                with _abandoned_execution(await app.session_store.load(SESSION)):
                    await app.recover_incomplete_session(
                        IncompleteSessionRecoveryRequest(session_id=SESSION)
                    )
                await app.close_session(SESSION, reason="Not needed.")
                session = await app.session_store.load(SESSION)
                assert session.status is SessionStatus.FAILED
                assert (await _read(app, action)).decision == "approved"
                events = await app.session_store.load_events(SESSION)
                assert EventType.TOOL_CALL_STARTED not in [event.type for event in events]
                closed += 1
            await app.aclose()
        assert closed

    asyncio.run(scenario())


def test_a_refused_reader_gets_one_answer_whatever_exists(tmp_path):
    def nobody(context, *, session_id, session_metadata, action):
        return False

    async def scenario():
        path = tmp_path / "sessions.sqlite"
        action = await _decided(path)
        app = _app(path, review=_review("payee"))
        requested = next(
            record.event
            for record in await app.session_store.query_events(EventQuery(session_id=SESSION))
            if record.event.type is EventType.TOOL_CALL_APPROVAL_REQUESTED
        )
        public = (await app._project_emitted_event_for_public_api(requested)).payload["approval_id"]
        assert public != action.approval_id
        session = app.project_session_id_for_exposure(SESSION)
        codec = _public_authority_alias_codec()
        alias = public_event_envelope_alias(SESSION, field_name="session_id", codec=codec)
        missing = public_event_envelope_alias("never", field_name="session_id", codec=codec)
        ids = [
            (session_id, approval_id)
            for session_id in (SESSION, session, alias, "never", missing)
            for approval_id in (action.approval_id, public, "other", "cayu_event_999:approval_id")
        ]

        async def answers(review):
            reader = _app(path, review=review)
            answers = {}
            for session_id, approval_id in ids:
                try:
                    view = await reader.inspect_decided_approval(
                        session_id, approval_id=approval_id, context=CONTEXT
                    )
                    assert (view.session_id, view.approval_id) == (session_id, approval_id)
                    answers[session_id, approval_id] = view.reason or view.decision
                except Exception as error:
                    answers[session_id, approval_id] = (type(error), str(error))
            await reader.aclose()
            return answers

        def expected(session_id, approval_id):
            if session_id in ("never", missing):
                return "session_not_found"
            known = approval_id in (action.approval_id, public)
            return "denied" if known else "approval_not_found"

        permitted, refused = _review("payee"), _review("payee", authorize_recipient=nobody)
        assert await answers(permitted) == {pair: expected(*pair) for pair in ids}
        before = await answers(refused)
        await app.delete_session(SESSION)
        await app.aclose()
        after = await answers(refused)
        denied = (HumanReviewDenied, str(HumanReviewDenied()))
        assert set(before.values()) == set(after.values()) == {denied}
        assert set((await answers(permitted)).values()) == {"session_not_found"}

    asyncio.run(scenario())

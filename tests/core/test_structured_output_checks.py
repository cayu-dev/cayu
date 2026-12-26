"""An application's own check joins the structured-output repair loop."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from typing import get_args

import pytest
from pydantic import BaseModel
from tests.core.session_store_conformance.support import (
    _close_store,
    _open_store,
    conformance_postgres_dsn,
    session_store_case,
)

from cayu import AgentSpec, CayuApp, Message, RunRequest, SessionStatus
from cayu.approvals.tools import (
    PendingToolApproval,
    PendingToolApprovalEventView,
    PendingToolCallApproval,
    ToolApprovalRequest,
)
from cayu.approvals.user_input import (
    PendingUserInput,
    UserInputResponse,
    pending_user_input_interruption_payload,
)
from cayu.approvals.wakes import PendingSessionWake, public_pending_wake_payload
from cayu.context import (
    StructuredOutputCheckContext,
    StructuredOutputSpec,
    StructuredOutputStrategy,
    StructuredOutputValidation,
)
from cayu.evals import ScriptedModelProvider, scripted_structured_output
from cayu.events import Event, EventType
from cayu.providers.base import ModelStreamEvent
from cayu.runtime._approval_support import bounded_pending_approval_event_payload
from cayu.runtime._model_completion_contracts import ModelCompletionManualRecoveryRequired
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
from cayu.sessions import ForkSessionRequest, InMemorySessionStore, ResumeRequest
from cayu.sessions._pending_approval_reader import pending_approval_from_checkpoint
from cayu.sessions._pending_tool_round import PendingToolRound
from cayu.sessions.event_queries import EventQuery
from cayu.sessions.idempotent_runs import RunOnceMismatch, run_once
from cayu.sessions.outcomes import run_to_completion
from cayu.sessions.pending_action_contracts import PendingActionQuery
from cayu.sessions.pending_actions import _approval_event_matches_checkpoint
from cayu.sessions.records import PendingActionKind
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest
from cayu.tasks import InMemoryTaskStore
from cayu.tasks.session_wakes import SessionWakeOutcome, deliver_session_wake
from cayu.tools import SleepUntilTool, Tool, ToolResult, ToolSpec, UserInputTool
from cayu.tools.policy import AlwaysRequireApprovalToolPolicy
from cayu.vaults.redaction import SecretRedactor

__all__ = ["conformance_postgres_dsn", "session_store_case"]

_SCHEMA = {
    "type": "object",
    "properties": {"total": {"type": "integer"}},
    "required": ["total"],
}


def _spec(**fields) -> StructuredOutputSpec:
    return StructuredOutputSpec(name="reading", json_schema=_SCHEMA, check="even", **fields)


def _request(spec: StructuredOutputSpec) -> RunRequest:
    return RunRequest(
        agent_name="assistant",
        session_id="s1",
        messages=[Message.text("user", "read it")],
        structured_output=spec,
    )


def _app(outputs, check, **options) -> tuple[CayuApp, ScriptedModelProvider]:
    provider = ScriptedModelProvider([scripted_structured_output(output) for output in outputs])
    app = CayuApp(enable_logging=False, **options)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="model"))
    if check is not None:
        app.register_structured_output_check("even", check)
    return app, provider


def _even(output):
    return None if output["total"] % 2 == 0 else f"{output['total']} is odd"


async def _even_async(output):
    await asyncio.sleep(0)
    return _even(output)


def _outcomes(events):
    return [
        (event.type, event.payload["attempt"], [e["message"] for e in event.payload["errors"]])
        for event in events
        if event.type
        in {
            EventType.STRUCTURED_OUTPUT_VALIDATED,
            EventType.STRUCTURED_OUTPUT_FAILED,
            EventType.STRUCTURED_OUTPUT_RETRY,
        }
    ]


@pytest.mark.parametrize("check", [_even, _even_async])
def test_a_refusal_takes_the_schema_failures_repair_turn_and_count(check) -> None:
    app, provider = _app([{"wrong": 1}, {"total": 3}, {"total": 4}], check)
    outcome = asyncio.run(run_to_completion(app, _request(_spec(max_retries=2))))

    assert outcome.ok and outcome.structured_output.output == {"total": 4}
    assert outcome.structured_output.attempt == 3
    outcomes = _outcomes(outcome.events)
    schema, refused, accepted = outcomes[:2], outcomes[2:4], outcomes[4:]
    assert [kind for kind, *_ in schema] == [kind for kind, *_ in refused]
    assert refused == [
        (EventType.STRUCTURED_OUTPUT_FAILED, 2, ["3 is odd"]),
        (EventType.STRUCTURED_OUTPUT_RETRY, 2, ["3 is odd"]),
    ]
    assert accepted == [(EventType.STRUCTURED_OUTPUT_VALIDATED, 3, [])]
    # The model reads the refusal as the rejected call's result.
    assert "3 is odd" in provider.requests[2].messages[-1].model_dump_json()


def test_refusals_exhaust_max_retries() -> None:
    app, provider = _app([{"total": 1}, {"total": 3}], _even)
    outcome = asyncio.run(run_to_completion(app, _request(_spec(max_retries=1))))

    assert outcome.status is SessionStatus.FAILED
    assert "after 2 attempt(s)" in str(outcome.error)
    assert len(provider.requests) == 2


@pytest.mark.parametrize(
    "check",
    [lambda output: 1 / 0, lambda output: False, lambda output: " "],
)
def test_a_broken_check_fails_the_run_without_a_repair_turn(check) -> None:
    app, provider = _app([{"total": 3}, {"total": 4}], check)
    outcome = asyncio.run(run_to_completion(app, _request(_spec())))

    assert outcome.status is SessionStatus.FAILED
    assert "Structured output check even failed" in str(outcome.error)
    assert len(provider.requests) == 1
    # The model call was paid for, so it stays on the record.
    assert [e.type for e in outcome.events].count(EventType.MODEL_COMPLETED) == 1
    # It is recorded as a verdict, without a retry.
    [(kind, attempt, [message])] = _outcomes(outcome.events)
    assert (kind, attempt) == (EventType.STRUCTURED_OUTPUT_FAILED, 1)
    assert message in str(outcome.error)


def _raise_alone(error: Exception) -> None:
    raise error


def _raise_in_group(error: Exception) -> None:
    raise ExceptionGroup("check tasks", [error])


def _raise_in_nested_group(error: Exception) -> None:
    raise ExceptionGroup("check tasks", [ExceptionGroup("inner tasks", [error])])


@pytest.mark.parametrize(
    "held", ["held-" + "value-for-this-test", "first-held-line\nsecond-held-line"]
)
@pytest.mark.parametrize("raise_", [_raise_alone, _raise_in_group, _raise_in_nested_group])
def test_a_broken_checks_traceback_is_logged_without_secrets(caplog, held, raise_) -> None:
    # A group's traceback prefixes each line of a leaf's message, splitting a multiline
    # secret apart, so no line of it may be left either.
    def check(_output):
        raise_(ValueError(f"cannot read {held}"))

    app, _provider = _app([{"total": 3}], check, secret_redactor=SecretRedactor(held))
    asyncio.run(run_to_completion(app, _request(_spec())))
    [record] = [r for r in caplog.records if "Structured output check even failed" in r.message]
    assert "cannot read" in record.message and "in check" in record.message
    assert all(line not in caplog.text for line in held.splitlines())


def test_a_check_cannot_change_the_recorded_output() -> None:
    def check(output):
        output["total"] = 0

    app, _provider = _app([{"total": 3}], check)
    outcome = asyncio.run(run_to_completion(app, _request(_spec())))
    assert outcome.structured_output.output == {"total": 3}


def test_a_refusal_is_redacted_before_it_is_stored() -> None:
    held = "held-" + "value-for-this-test"
    app, provider = _app(
        [{"total": 3}, {"total": 4}],
        lambda output: None if output["total"] == 4 else f"mentions {held}",
        secret_redactor=SecretRedactor(held),
    )
    outcome = asyncio.run(run_to_completion(app, _request(_spec())))
    assert outcome.ok
    assert held not in "".join(event.model_dump_json() for event in outcome.events)
    assert held not in provider.requests[1].model_dump_json()


def test_resume_uses_the_recorded_refusal_without_checking_again(monkeypatch) -> None:
    from cayu.runtime._durable_tool_round import DurableToolRound

    judged: list[int] = []

    def check(output):
        judged.append(output["total"])
        return _even(output)

    async def scenario():
        store = InMemorySessionStore()
        first, _provider = _app([{"total": 3}], check, session_store=store)

        async def die(self, **kwargs):
            raise asyncio.CancelledError
            yield

        with monkeypatch.context() as patched:
            patched.setattr(DurableToolRound, "publish_structured", die)
            with pytest.raises(asyncio.CancelledError):
                async for _event in first.run(_request(_spec())):
                    pass
        assert judged == [3]

        unregistered, _provider = _app([], None, session_store=store)
        resume = ResumeRequest(
            session_id="s1",
            messages=[Message.text("user", "go on")],
            structured_output=_spec(),
        )
        with pytest.raises(ValueError, match="not registered: even"):
            async for _event in unregistered.resume(resume):
                pass

        second, provider = _app([{"total": 4}], check, session_store=store)
        events = [event async for event in second.resume(resume)]
        return events, provider, await store.load_events("s1")

    events, provider, durable = asyncio.run(scenario())
    assert judged == [3, 4]
    assert len(provider.requests) == 1
    assert "3 is odd" in "".join(m.model_dump_json() for m in provider.requests[0].messages)
    assert events[-1].type == EventType.SESSION_COMPLETED
    failed = [e for e in durable if e.type == EventType.STRUCTURED_OUTPUT_FAILED]
    assert [e.payload["errors"][0]["message"] for e in failed] == ["3 is odd"]


_BROKEN = "Structured output check even failed (ZeroDivisionError)."


def test_recovering_a_recorded_broken_check_settles_it_without_a_repair(monkeypatch) -> None:
    from cayu.runtime._durable_tool_round import DurableToolRound

    class Died(BaseException):
        """The process ends after the verdict is stored and before its round is."""

    async def scenario():
        store = InMemorySessionStore()
        first, _provider = _app([{"total": 3}], lambda output: 1 / 0, session_store=store)

        async def die(self, **kwargs):
            raise Died
            yield

        with monkeypatch.context() as patched:
            patched.setattr(DurableToolRound, "publish_structured", die)
            with pytest.raises(Died):
                async for _event in first.run(_request(_spec())):
                    pass
        second, provider = _app([], _even, session_store=store)
        await second.recover_incomplete_session(
            IncompleteSessionRecoveryRequest(session_id="s1", inactive_for_seconds=0)
        )
        return await store.load_events("s1"), await store.load("s1"), provider

    events, session, provider = asyncio.run(scenario())
    assert _outcomes(events) == [(EventType.STRUCTURED_OUTPUT_FAILED, 1, [_BROKEN])]
    assert session.status is SessionStatus.INTERRUPTED
    assert provider.requests == []


def test_a_resume_ends_the_run_a_recorded_broken_check_belongs_to(monkeypatch) -> None:
    from tests.core import test_structured_output_tool_round_recovery as rounds

    async def scenario():
        store = InMemorySessionStore()
        provider = rounds._RecordingProvider()
        spec = rounds._answer_spec().model_copy(update={"check": "even"})
        broken = StructuredOutputValidation(
            valid=False,
            errors=[{"path": "$", "message": _BROKEN, "schema_path": "$"}],
            repairable=False,
        )
        with monkeypatch.context() as patched:
            patched.setattr(
                rounds.structured_output_tool_round,
                "_validate_structured_output_tool_round",
                lambda **_kwargs: broken,
            )
            staged = await rounds._publish_structured_model_step(
                store,
                session_id="s1",
                provider=provider,
                spec=spec,
                tool_calls=[rounds._structured_call(call_id="final", output={"answer": "x"})],
            )
        await store.release_run_fence(staged.session.id)
        await store.update_status(staged.session.id, SessionStatus.INTERRUPTED)
        app = rounds._register_runtime(store, provider)
        app.register_structured_output_check("even", lambda output: None)
        resume = ResumeRequest(
            session_id="s1", messages=[Message.text("user", "go on")], structured_output=spec
        )
        return [event async for event in app.resume(resume)], provider

    events, provider = asyncio.run(scenario())
    assert _outcomes(events) == [(EventType.STRUCTURED_OUTPUT_FAILED, 1, [_BROKEN])]
    assert events[-1].type == EventType.SESSION_FAILED
    assert events[-1].payload["error"] == _BROKEN
    assert provider.requests == []


def test_a_crash_after_the_last_refusal_ends_as_a_schema_failure_does(monkeypatch) -> None:
    from cayu.runtime._durable_tool_round import DurableToolRound

    async def scenario(output, judged):
        def check(answer):
            judged.append(answer["total"])
            return _even(answer)

        store = InMemorySessionStore()
        first, _provider = _app([output], check, session_store=store)

        async def die(self, **kwargs):
            raise asyncio.CancelledError
            yield

        with monkeypatch.context() as patched:
            patched.setattr(DurableToolRound, "publish_structured", die)
            with pytest.raises(asyncio.CancelledError):
                async for _event in first.run(_request(_spec(max_retries=0))):
                    pass
        second, provider = _app([{"total": 4}], check, session_store=store)
        resume = ResumeRequest(
            session_id="s1",
            messages=[Message.text("user", "go on")],
            structured_output=_spec(max_retries=0),
        )
        async for _event in second.resume(resume):
            pass
        assert len(provider.requests) == 1
        return await store.load_events("s1")

    judged: list[int] = []
    refused = asyncio.run(scenario({"total": 3}, judged))
    invalid = asyncio.run(scenario({"wrong": 3}, []))

    # The refused answer was judged once, and the attempt it used up is not retried.
    assert judged == [3, 4]
    assert [event.type for event in refused] == [event.type for event in invalid]
    kinds = [kind for kind, *_ in _outcomes(refused)]
    assert kinds == [EventType.STRUCTURED_OUTPUT_FAILED, EventType.STRUCTURED_OUTPUT_VALIDATED]


def test_a_crash_during_a_check_is_a_crash_during_the_model_call() -> None:
    class Died(BaseException):
        """The process ends here: nothing in the run handles it."""

    def check(_output):
        raise Died

    async def scenario():
        store = InMemorySessionStore()
        first, _provider = _app([{"total": 2}], check, session_store=store)
        with pytest.raises(Died):
            async for _event in first.run(_request(_spec())):
                pass
        types = [event.type for event in await store.load_events("s1")]
        assert EventType.MODEL_COMPLETED not in types

        second, provider = _app([{"total": 4}], _even, session_store=store)
        with pytest.raises(ModelCompletionManualRecoveryRequired):
            await second.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id="s1", inactive_for_seconds=0)
            )
        # The paid call is never repeated behind the operator's back.
        assert provider.requests == []

    asyncio.run(scenario())


def test_cancelling_during_a_check_keeps_the_paid_completion() -> None:
    async def scenario():
        judging = asyncio.Event()

        async def check(_output):
            judging.set()
            await asyncio.Event().wait()

        store = InMemorySessionStore()
        app, provider = _app([{"total": 4}], check, session_store=store)
        run = asyncio.create_task(run_to_completion(app, _request(_spec())))
        await asyncio.wait_for(judging.wait(), 30)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        return provider, await store.load_events("s1")

    provider, events = asyncio.run(scenario())
    assert len(provider.requests) == 1
    types = [event.type for event in events]
    assert types.count(EventType.MODEL_COMPLETED) == 1
    assert EventType.STRUCTURED_OUTPUT_VALIDATED not in types


def test_an_unregistered_check_is_refused_before_a_session_exists() -> None:
    async def scenario():
        app, provider = _app([], None)
        with pytest.raises(ValueError, match="not registered: even"):
            async for _event in app.run(_request(_spec())):
                pass
        assert await app.session_store.load("s1") is None
        assert provider.requests == []

    asyncio.run(scenario())


def test_registration_and_spec_rules() -> None:
    app, _provider = _app([], _even)
    with pytest.raises(ValueError, match="already registered"):
        app.register_structured_output_check("even", _even)
    with pytest.raises(TypeError, match="callable"):
        app.register_structured_output_check("other", "not a function")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strategy='tool'"):
        _spec(strategy=StructuredOutputStrategy.NATIVE)
    # A spec without a check keeps the stored form it had.
    assert "check" not in StructuredOutputSpec(json_schema=_SCHEMA).model_dump()
    assert StructuredOutputSpec.model_validate(_spec().model_dump()).check == "even"
    with pytest.raises(ValueError, match="unrepairable"):
        StructuredOutputValidation(valid=True, output=1, repairable=False)
    # The same for a verdict the model can repair.
    assert set(StructuredOutputValidation(valid=True, output=1).model_dump()) == {
        "valid",
        "output",
        "errors",
    }


# A store may hand a number back in another spelling (JSONB turns 1e18 into an integer).
_ARGUMENT = {"question": "q-1", "figures": [4, 2.5, 1e18], "session_id": None}


def _go(session_id: str, **fields) -> ResumeRequest:
    return ResumeRequest(session_id=session_id, messages=[Message.text("user", "go on")], **fields)


def _context_app(outputs, check, **options):
    app, provider = _app(outputs, None, **options)
    app.register_structured_output_check("even", check, with_context=True)
    return app, provider


async def _drain(stream):
    return [event async for event in stream]


@pytest.mark.parametrize("asynchronous", [False, True])
def test_a_check_with_context_reads_the_run_and_the_stored_argument(asynchronous) -> None:
    seen: list[StructuredOutputCheckContext] = []

    def check(output, context):
        seen.append(context)
        figures = list(context.argument["figures"])
        # What the check does to its copies stays with it.
        context.labels["team"] = "changed"
        context.argument["figures"].clear()
        output["total"] += 1
        return None if output["total"] - 1 in figures else f"not one of {figures}"

    async def async_check(output, context):
        await asyncio.sleep(0)
        return check(output, context)

    app, provider = _context_app(
        [{"total": 3}, {"total": 4}], async_check if asynchronous else check
    )
    spec = _spec(check_argument={"figures": [4]})
    request = _request(spec).model_copy(update={"labels": {"team": "billing"}})

    async def scenario():
        outcome = await run_to_completion(app, request)
        return outcome, await app.session_store.load("s1")

    outcome, session = asyncio.run(scenario())
    assert outcome.ok and outcome.structured_output.output == {"total": 4}
    # The repaired answer was judged against the untouched argument.
    assert _outcomes(outcome.events)[0][2] == ["not one of [4]"]
    assert [context.session_id for context in seen] == ["s1", "s1"]
    assert session.labels == {"team": "billing"}
    assert spec.check_argument == {"figures": [4]}
    # The model is told what was refused, never the argument itself.
    assert "check_argument" not in provider.requests[0].model_dump_json()


def test_resumes_and_forks_check_against_the_stored_argument(session_store_case) -> None:
    async def scenario():
        store = await _open_store(session_store_case)
        seen = []

        def check(_output, context):
            seen.append((context.session_id, context.labels, context.argument))

        try:
            first, _provider = _context_app([{"total": 2}], check, session_store=store)
            request = _request(_spec(check_argument=_ARGUMENT))
            await _drain(first.run(request.model_copy(update={"labels": {"team": "billing"}})))
            # Another process, whose resumes don't repeat the spec.
            second, _provider = _context_app(
                [{"total": 2}, {"total": 2}, {"total": 2}], check, session_store=store
            )
            await _drain(
                second.fork_session(ForkSessionRequest(source_session_id="s1", session_id="fork"))
            )
            await _drain(second.resume(_go("s1")))
            await _drain(second.resume(_go("fork")))
            changed = _spec(check_argument={"question": "q-2"})
            with pytest.raises(ExecutionProfileMismatchError):
                await _drain(second.resume(_go("s1", structured_output=changed)))
            # Repeating the same spec is no change, however the store spelled its numbers.
            await _drain(
                second.resume(_go("s1", structured_output=_spec(check_argument=_ARGUMENT)))
            )
            return seen
        finally:
            await _close_store(store)

    labels = {"team": "billing"}
    assert asyncio.run(scenario()) == [
        ("s1", labels, _ARGUMENT),
        ("s1", labels, _ARGUMENT),
        ("fork", labels, _ARGUMENT),
        ("s1", labels, _ARGUMENT),
    ]


def test_a_crash_after_a_refusal_resumes_with_the_stored_argument(
    session_store_case, monkeypatch
) -> None:
    from cayu.runtime._durable_tool_round import DurableToolRound

    async def scenario():
        store = await _open_store(session_store_case)
        judged = []

        def check(output, context):
            judged.append((output["total"], context.argument))
            return None if output["total"] in context.argument["figures"] else "not a figure"

        async def die(self, **kwargs):
            raise asyncio.CancelledError
            yield

        spec = _spec(check_argument=_ARGUMENT)
        try:
            first, _provider = _context_app([{"total": 3}], check, session_store=store)
            with monkeypatch.context() as patched:
                patched.setattr(DurableToolRound, "publish_structured", die)
                with pytest.raises(asyncio.CancelledError):
                    await _drain(first.run(_request(spec)))
            second, _provider = _context_app([{"total": 4}], check, session_store=store)
            events = await _drain(second.resume(_go("s1")))
            return judged, events
        finally:
            await _close_store(store)

    judged, events = asyncio.run(scenario())
    assert judged == [(3, _ARGUMENT), (4, _ARGUMENT)]
    assert events[-1].type == EventType.SESSION_COMPLETED


class _Send(Tool):
    spec = ToolSpec(
        name="send",
        description="Send it.",
        input_schema={"type": "object"},
        execution_profile_identity=ExecutionProfileBehaviorIdentity(
            name="tests:send", behavior_version="1", implementation_version="1"
        ),
    )

    async def run(self, ctx, args) -> ToolResult:
        return ToolResult(content="sent")


_PAUSING_CALLS = {
    "approve": ("send", {}),
    "deny": ("send", {}),
    "answer": ("ask_user", {"question": "Which one?"}),
    "wake": ("sleep_until", {"duration_seconds": 30}),
}


@pytest.mark.parametrize("ending", list(_PAUSING_CALLS))
def test_a_pause_keeps_the_argument_stored_and_out_of_every_event(
    session_store_case, ending
) -> None:
    marker = "argument-marker"
    name, arguments = _PAUSING_CALLS[ending]
    now = datetime(2030, 1, 1, tzinfo=UTC)
    seen = []

    def check(_output, context):
        seen.append(context.argument)

    async def scenario():
        store = await _open_store(session_store_case)
        tasks = InMemoryTaskStore(clock=lambda: now)

        def process(*scripts):
            app = CayuApp(
                enable_logging=False, session_store=store, task_store=tasks, clock=lambda: now
            )
            app.register_provider(ScriptedModelProvider(scripts), default=True)
            app.register_agent(
                AgentSpec(name="assistant", model="model"),
                tools=[_Send(), UserInputTool(), SleepUntilTool()],
                tool_policy=AlwaysRequireApprovalToolPolicy(tools=["send"]),
            )
            app.register_structured_output_check("even", check, with_context=True)
            return app

        try:
            call = ModelStreamEvent.tool_call(id="call", name=name, arguments=arguments)
            paused = process((call, ModelStreamEvent.completed({"finish_reason": "tool_calls"})))
            shown = await _drain(paused.run(_request(_spec(check_argument={"q": marker}))))
            assert (await store.load("s1")).status is SessionStatus.INTERRUPTED
            checkpoint = await store.load_checkpoint("s1")
            assert marker in json.dumps(checkpoint)

            # Another process, which has only what was stored.
            after = process(scripted_structured_output({"total": 2}))
            if ending in ("approve", "deny"):
                [action] = (await store.query_pending_actions(PendingActionQuery())).actions
                assert action.kind is PendingActionKind.TOOL_APPROVAL
                assert marker not in action.model_dump_json()
                pending = checkpoint["pending_tool_approval"]
                shown += await _drain(
                    after.resolve_tool_approval(
                        ToolApprovalRequest(
                            session_id="s1",
                            approval_id=pending["approval_id"],
                            tool_round_id=pending["tool_round_id"],
                            tool_call_id=pending["tool_call_id"],
                            decision=ending,
                        )
                    ),
                )
            elif ending == "answer":
                pending = checkpoint["pending_user_input"]
                shown += await _drain(
                    after.resolve_user_input(
                        UserInputResponse(
                            session_id="s1", input_id=pending["input_id"], answer="this"
                        )
                    ),
                )
            else:
                nonlocal now
                now += timedelta(seconds=30)
                wake_id = checkpoint["pending_wake"]["continuation"]["input_id"]
                delivered = await deliver_session_wake(after, session_id="s1", wake_id=wake_id)
                assert delivered is SessionWakeOutcome.CONTINUED
            assert (await store.load("s1")).status is SessionStatus.COMPLETED
            stored = [r.event for r in await store.query_events(EventQuery(session_id="s1"))]
            return shown, stored
        finally:
            await _close_store(store)

    shown, stored = asyncio.run(scenario())
    assert seen == [{"q": marker}]
    assert {e.type.value for e in [*shown, *stored] if marker in e.model_dump_json()} == set()


def _paused_app(marker: str) -> CayuApp:
    calls = [
        ModelStreamEvent.tool_call(id="call", name=name, arguments=arguments)
        for name, arguments in (_PAUSING_CALLS[key] for key in ("approve", "answer", "wake"))
    ]
    done = ModelStreamEvent.completed({"finish_reason": "tool_calls"})
    app = CayuApp(enable_logging=False, task_store=InMemoryTaskStore())
    app.register_provider(ScriptedModelProvider([(call, done) for call in calls]), default=True)
    app.register_agent(
        AgentSpec(name="assistant", model="model"),
        tools=[_Send(), UserInputTool(), SleepUntilTool()],
        tool_policy=AlwaysRequireApprovalToolPolicy(tools=["send"]),
    )
    app.register_structured_output_check("even", lambda output, context: None, with_context=True)
    return app


def _models_holding(*held: type) -> set[type[BaseModel]]:
    """Every loaded Cayu model with a field whose type names each of ``held``."""

    def named(annotation) -> set[type]:
        found = {annotation} if isinstance(annotation, type) else set()
        return found.union(*(named(argument) for argument in get_args(annotation)))

    def subclasses(model):
        return {model}.union(*(subclasses(child) for child in model.__subclasses__()))

    return {
        model
        for model in subclasses(BaseModel)
        if model.__module__.startswith("cayu.")
        and set(held) <= set().union(*(named(f.annotation) for f in model.model_fields.values()))
    }


def test_every_public_form_of_a_pending_record_leaves_the_argument_out() -> None:
    """A new kind of pending record fails here until its public form is named and checked."""

    # A pending record holds the run's spec and the calls it waits on, or holds such a record.
    pending = _models_holding(StructuredOutputSpec, PendingToolCallApproval)
    pending |= set().union(*(_models_holding(record) for record in pending))
    public_forms = {
        PendingToolApproval: lambda record: bounded_pending_approval_event_payload(
            record, redactor=SecretRedactor()
        ),
        PendingUserInput: pending_user_input_interruption_payload,
        PendingSessionWake: public_pending_wake_payload,
        # Never published: events carry only the round's ids.
        PendingToolRound: None,
    }
    assert pending == set(public_forms)

    marker = "argument-marker"

    async def records():
        app = _paused_app(marker)
        stored = {}
        for session_id in ("approve", "answer", "wake"):
            request = _request(_spec(check_argument={"q": marker}))
            await _drain(app.run(request.model_copy(update={"session_id": session_id})))
            checkpoint = await app.session_store.load_checkpoint(session_id)
            for key, model in (
                ("pending_tool_approval", PendingToolApproval),
                ("pending_user_input", PendingUserInput),
                ("pending_wake", PendingSessionWake),
            ):
                if checkpoint.get(key) is not None:
                    stored[model] = model.model_validate(checkpoint[key])
        return stored

    stored = asyncio.run(records())
    published = {model for model, public_form in public_forms.items() if public_form is not None}
    assert set(stored) == published
    for model, record in stored.items():
        assert marker in record.model_dump_json()
        assert marker not in json.dumps(public_forms[model](record)), model


# An application's own data may use the spec's field names, at any depth.
_NAMED_LIKE_A_SPEC = {
    "structured_output": {"name": "reading", "check": "even", "check_argument": 4},
    "approval": {"structured_output": {"check_argument": [1]}},
}


@pytest.mark.parametrize("strategy", ["tool", "native"])
def test_an_answer_with_the_specs_field_names_is_returned_whole(strategy) -> None:
    schema = {"type": "object", "properties": {"structured_output": {"type": "object"}}}
    spec = StructuredOutputSpec(json_schema=schema, strategy=strategy)
    native = (
        ModelStreamEvent.text_delta(json.dumps(_NAMED_LIKE_A_SPEC)),
        ModelStreamEvent.completed({"finish_reason": "stop"}),
    )
    tool = scripted_structured_output(_NAMED_LIKE_A_SPEC)

    async def scenario():
        app = CayuApp(enable_logging=False)
        provider = ScriptedModelProvider(
            [tool if strategy == "tool" else native],
            supports_native_structured_output=True,
        )
        app.register_provider(provider, default=True)
        app.register_agent(AgentSpec(name="assistant", model="model"))
        return await run_to_completion(app, _request(spec))

    outcome = asyncio.run(scenario())
    assert outcome.ok, outcome.events[-1].payload
    assert outcome.structured_output.output == _NAMED_LIKE_A_SPEC
    [validated] = [e for e in outcome.events if e.type == EventType.STRUCTURED_OUTPUT_VALIDATED]
    assert validated.payload["output"] == _NAMED_LIKE_A_SPEC


class _Echo(_Send):
    spec = _Send.spec.model_copy(update={"name": "echo"})

    def __init__(self) -> None:
        super().__init__()
        self.received = []

    async def run(self, ctx, args) -> ToolResult:
        self.received.append(args)
        return ToolResult(content=json.dumps(args, sort_keys=True), structured=args)


def test_application_data_with_the_specs_field_names_is_never_touched(session_store_case) -> None:
    text = json.dumps(_NAMED_LIKE_A_SPEC, sort_keys=True)
    labels = {"structured_output": "yes", "check_argument": "4"}

    async def scenario():
        store = await _open_store(session_store_case)
        echo = _Echo()
        done = ModelStreamEvent.completed({"finish_reason": "tool_calls"})
        turns = [
            (ModelStreamEvent.tool_call(id="c1", name="echo", arguments=_NAMED_LIKE_A_SPEC), done),
            (
                ModelStreamEvent.tool_call(
                    id="c2", name="ask_user", arguments={"question": text, "options": [text]}
                ),
                done,
            ),
            scripted_structured_output({"total": 2}),
        ]
        app = CayuApp(enable_logging=False, session_store=store)
        app.register_provider(ScriptedModelProvider(turns), default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="model"), tools=[echo, UserInputTool()]
        )
        app.register_structured_output_check(
            "even", lambda output, context: None, with_context=True
        )
        try:
            request = _request(_spec(check_argument={"q": "argument-marker"})).model_copy(
                update={
                    "messages": [Message.text("user", text)],
                    "labels": labels,
                    "metadata": _NAMED_LIKE_A_SPEC,
                }
            )
            await _drain(app.run(request))
            custom = Event(type="custom.app.saved", session_id="s1", payload=_NAMED_LIKE_A_SPEC)
            await app.emit_event(custom)
            pending = (await store.load_checkpoint("s1"))["pending_user_input"]
            await _drain(
                app.resolve_user_input(
                    UserInputResponse(session_id="s1", input_id=pending["input_id"], answer=text)
                )
            )
            events = [r.event for r in await store.query_events(EventQuery(session_id="s1"))]
            return echo, await store.load("s1"), await store.load_transcript("s1"), events
        finally:
            await _close_store(store)

    echo, session, transcript, events = asyncio.run(scenario())

    def payload(event_type, **match):
        [found] = [
            e.payload for e in events if e.type == event_type and match.items() <= e.payload.items()
        ]
        return found

    assert session.status is SessionStatus.COMPLETED
    assert session.labels == labels
    assert _NAMED_LIKE_A_SPEC.items() <= session.metadata.items()
    assert echo.received == [_NAMED_LIKE_A_SPEC]
    completed = payload(EventType.TOOL_CALL_COMPLETED, tool_call_id="c1")
    assert completed["arguments"] == _NAMED_LIKE_A_SPEC
    assert completed["result"]["structured"] == _NAMED_LIKE_A_SPEC
    assert completed["result"]["content"] == text
    assert payload("custom.app.saved") == _NAMED_LIKE_A_SPEC
    asked = payload(EventType.SESSION_AWAITING_USER_INPUT)
    assert (asked["question"], asked["options"]) == (text, [text])
    paused = payload(EventType.SESSION_INTERRUPTED)["user_input"]
    assert (paused["question"], paused["options"]) == (text, [text])
    assert paused["structured_output"]["check"] == "even"
    assert "check_argument" not in paused["structured_output"]
    assert transcript[0].content[0].text == text
    # A store may reorder an object's keys, so arguments are compared as values.
    [call] = [
        part
        for message in transcript
        for part in message.content
        if getattr(part, "tool_call_id", None) == "c1" and hasattr(part, "arguments")
    ]
    assert call.arguments == _NAMED_LIKE_A_SPEC
    answered = payload(EventType.TOOL_CALL_COMPLETED, tool_call_id="c2")["result"]
    assert answered["content"] == text


def test_an_approval_does_not_stand_for_a_run_with_another_argument() -> None:
    async def scenario():
        call = ModelStreamEvent.tool_call(id="call", name="send", arguments={})
        turn = (call, ModelStreamEvent.completed({"finish_reason": "tool_calls"}))
        app = CayuApp(enable_logging=False)
        app.register_provider(ScriptedModelProvider([turn, turn]), default=True)
        app.register_agent(
            AgentSpec(name="assistant", model="model"),
            tools=[_Send()],
            tool_policy=AlwaysRequireApprovalToolPolicy(),
        )
        app.register_structured_output_check(
            "even", lambda output, context: None, with_context=True
        )
        requested = []
        for session_id in ("s1", "s2"):
            request = _request(_spec(check_argument={"question": session_id}))
            await _drain(app.run(request.model_copy(update={"session_id": session_id})))
            [record] = await app.session_store.query_events(
                EventQuery(session_id=session_id, event_type=EventType.TOOL_CALL_APPROVAL_REQUESTED)
            )
            requested.append(record.event)
        first, second = (event.payload["approval"] for event in requested)
        # The spec reads the same in both events; the profile still tells the runs apart.
        assert first["structured_output"] == second["structured_output"]
        assert first["structured_output"]["check"] == "even"
        fingerprints = {event.payload["execution_profile_fingerprint"] for event in requested}
        assert len(fingerprints) == 2
        stored = [
            pending_approval_from_checkpoint(await app.session_store.load_checkpoint(session_id))
            for session_id in ("s1", "s2")
        ]
        views = [PendingToolApprovalEventView.from_event(event) for event in requested]
        # A request event belongs to its own stored approval and to no other.
        assert [
            _approval_event_matches_checkpoint(view, pending, arguments_quarantined=True)
            for view in views
            for pending in stored
        ] == [True, False, False, True]
        pending = stored[0].model_dump()
        with pytest.raises((RuntimeError, ValueError)) as refused:
            await _drain(
                app.resolve_tool_approval(
                    ToolApprovalRequest(
                        session_id="s2",
                        approval_id=pending["approval_id"],
                        tool_round_id=pending["tool_round_id"],
                        tool_call_id=pending["tool_call_id"],
                        decision="approve",
                    )
                )
            )
        assert "approval" in str(refused.value).lower()
        assert (await app.session_store.load("s2")).status is SessionStatus.INTERRUPTED

    asyncio.run(scenario())


def test_run_once_refuses_another_argument_under_the_same_id() -> None:
    async def scenario():
        app, provider = _context_app([{"total": 2}], lambda output, context: None)
        await run_once(app, _request(_spec(check_argument={"question": "q-1"})))
        again = await run_once(app, _request(_spec(check_argument={"question": "q-1"})))
        with pytest.raises(RunOnceMismatch, match="check argument"):
            await run_once(app, _request(_spec(check_argument={"question": "q-2"})))
        return again, provider

    again, provider = asyncio.run(scenario())
    assert again.ok and len(provider.requests) == 1


def test_an_argument_the_check_would_ignore_is_refused_before_a_session_exists() -> None:
    async def scenario():
        app, provider = _app([], _even)
        with pytest.raises(ValueError, match="with_context=True"):
            await _drain(app.run(_request(_spec(check_argument=1))))
        assert await app.session_store.load("s1") is None
        assert provider.requests == []

    asyncio.run(scenario())


@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("as_key", [False, True])
def test_an_argument_with_a_secret_is_refused(nested, as_key) -> None:
    held = "held-" + "value-for-this-test"
    # ``name`` and ``check`` are protocol fields of the spec, but only data in here.
    argument = {held: 1} if as_key else {"name": held}
    argument = {"check": [argument]} if nested else argument

    async def scenario():
        app, provider = _context_app(
            [], lambda output, context: None, secret_redactor=SecretRedactor(held)
        )
        with pytest.raises(ValueError) as refused:
            await _drain(app.run(_request(_spec(check_argument=argument))))
        assert held not in str(refused.value)
        assert await app.session_store.load("s1") is None
        assert provider.requests == []

    asyncio.run(scenario())


def test_argument_rules() -> None:
    with pytest.raises(ValueError, match="requires check"):
        StructuredOutputSpec(json_schema=_SCHEMA, check_argument=1)
    with pytest.raises(ValueError):
        _spec(check_argument=object())
    app, _provider = _app([], None)
    with pytest.raises(TypeError, match="with_context"):
        app.register_structured_output_check("even", _even, with_context=1)  # type: ignore[arg-type]
    # A spec without one keeps the stored form it had, and falsy arguments are arguments.
    assert "check_argument" not in _spec().model_dump()
    for argument in (0, "", [], False):
        stored = _spec(check_argument=argument).model_dump(mode="json")
        assert StructuredOutputSpec.model_validate(stored).check_argument == argument
    held = {"figures": [1]}
    spec = _spec(check_argument=held)
    held["figures"].append(2)
    assert spec.check_argument == {"figures": [1]}

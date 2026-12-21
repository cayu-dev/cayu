"""An application's own check joins the structured-output repair loop."""

from __future__ import annotations

import asyncio

import pytest

from cayu import AgentSpec, CayuApp, Message, RunRequest, SessionStatus
from cayu.context import (
    StructuredOutputSpec,
    StructuredOutputStrategy,
    StructuredOutputValidation,
)
from cayu.evals import ScriptedModelProvider, scripted_structured_output
from cayu.events import EventType
from cayu.runtime._model_completion_contracts import ModelCompletionManualRecoveryRequired
from cayu.sessions import InMemorySessionStore, ResumeRequest
from cayu.sessions.outcomes import run_to_completion
from cayu.sessions.recovery import IncompleteSessionRecoveryRequest
from cayu.vaults.redaction import SecretRedactor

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

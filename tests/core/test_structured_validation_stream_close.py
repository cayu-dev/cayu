"""Every validating event has one verdict, even if the stream is closed."""

from contextlib import aclosing

import pytest
from tests.core.test_run_limit_finish import answer, spec

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.evals import ScriptedModelProvider


@pytest.mark.anyio
@pytest.mark.parametrize("strategy", ["tool", "native"])
@pytest.mark.parametrize("close", [False, True])
async def test_validating_has_matching_durable_verdict(strategy, close):
    app = CayuApp(enable_logging=False)
    provider = ScriptedModelProvider(answer(strategy), supports_native_structured_output=True)
    app.register_provider(provider, default=True)
    app.register_agent(AgentSpec(name="assistant", model="fake"))
    sid = "closing-validation"
    request = RunRequest(
        agent_name="assistant",
        session_id=sid,
        messages=[Message.text("user", "Give the answer")],
        structured_output=spec(strategy),
    )
    try:
        async with aclosing(app.run(request)) as stream:
            async for event in stream:
                if close and event.type is EventType.STRUCTURED_OUTPUT_VALIDATING:
                    break
            else:
                assert not close
        assert await app.drain_recovery_cleanups(timeout_s=5)
        assert await app.drain_environment_cleanups(timeout_s=5)
        events = await app.session_store.load_events(sid)
        types = [e.type for e in events]
        assert types.count(EventType.MODEL_COMPLETED) == 1
        assert types.count(EventType.STRUCTURED_OUTPUT_VALIDATING) == 1
        assert types.count(EventType.STRUCTURED_OUTPUT_VALIDATED) == 1, [t.value for t in types]
    finally:
        await app.aclose()

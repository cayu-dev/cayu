"""A timer continues the same invocation, including its live loop policies."""

import pytest
from tests.core.test_sleep_until import _Clock, _sleep_then_answer, _StableScriptedProvider

from cayu import AgentSpec, CayuApp, Message, RunRequest
from cayu.runtime import BeforeStopDecision, LoopPolicy
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import InMemorySessionStore, SessionStatus
from cayu.sessions._execution_profile_checkpoint import (
    active_invocation_execution_profile_from_checkpoint,
)
from cayu.tasks import InMemoryTaskStore, SessionWakeOutcome, deliver_session_wake
from cayu.tools import SleepUntilTool


@pytest.mark.anyio
@pytest.mark.parametrize("scope", ["agent", "request"])
async def test_due_wake_runs_the_live_policy_once(scope):
    clock = _Clock()
    store = InMemorySessionStore()
    decisions = []

    class CompletionPolicy(LoopPolicy):
        @property
        def execution_profile_identity(self):
            return ExecutionProfileBehaviorIdentity(
                name="tests:wake-policy", behavior_version="1", implementation_version="1"
            )

        async def before_stop(self, context):
            decisions.append(context.session.id)
            return BeforeStopDecision.complete()

    policies = (CompletionPolicy(),)
    app = CayuApp(
        session_store=store,
        task_store=InMemoryTaskStore(clock=clock),
        clock=clock,
        enable_logging=False,
    )
    app.register_provider(
        _StableScriptedProvider(response_factory=_sleep_then_answer({"duration_seconds": 30})),
        default=True,
    )
    app.register_agent(
        AgentSpec(name="sleeper", model="scripted-model"),
        tools=[SleepUntilTool()],
        loop_policies=policies if scope == "agent" else (),
    )
    try:
        sid = "sleep-policy"
        request = RunRequest(
            session_id=sid,
            agent_name="sleeper",
            messages=[Message.text("user", "Wait, then report")],
            loop_policies=policies if scope == "request" else (),
        )
        _ = [event async for event in app.run(request)]
        checkpoint = await store.load_checkpoint(sid)
        wake_id = checkpoint["pending_wake"]["continuation"]["input_id"]
        if scope == "request":
            profile = active_invocation_execution_profile_from_checkpoint(checkpoint)
            owner = app._recovery_coordinator._foreground_gate_policy_owner
            assert owner.for_invocation(await store.load(sid), profile) == policies
        assert not decisions
        clock.advance(30)
        outcome = await deliver_session_wake(app, session_id=sid, wake_id=wake_id)
        assert outcome is SessionWakeOutcome.CONTINUED
        assert decisions == [sid]
        assert (await store.load(sid)).status is SessionStatus.COMPLETED
    finally:
        await app.aclose()

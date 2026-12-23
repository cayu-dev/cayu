"""An ordinary tool receipt must not be selected by a worker missing the task store."""

import pytest
from tests.core.test_approval_adoption_prior_effect import _LostAcknowledgement, _TrackerLookup
from tests.core.test_tool_approval_profile_adoption import _collect, _Reporter
from tests.core.test_tool_effect_reconciliation_registration import _spec

from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest
from cayu.runtime.tool_effects import (
    ToolEffectConflict,
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationRequest,
)
from cayu.sessions import InMemorySessionStore
from cayu.tasks import InMemoryTaskStore, TaskClaimLost, TaskCreate, TaskQuery, TaskStatus


@pytest.mark.anyio
@pytest.mark.parametrize("detached_first", [False, True])
async def test_ordinary_receipt_requires_task_authority_before_selection(detached_first):
    store, tasks = InMemorySessionStore(), InMemoryTaskStore()
    tool = _LostAcknowledgement()
    provider = _Reporter()
    lookups = []

    class Lookup(_TrackerLookup):
        async def reconcile(self, *, context, receipt):
            lookups.append(context.tool_call_id)
            return await super().reconcile(context=context, receipt=receipt)

    def build(task_store):
        app = CayuApp(session_store=store, task_store=task_store, enable_logging=False)
        app.register_provider(provider, default=True)
        app.register_agent(
            AgentSpec(name="reporter", model="fake-model"),
            tools=[tool],
            tool_effect_reconcilers={
                "file_bug": ToolEffectReconciliationRegistration(
                    reconciler=Lookup(), spec=_spec(supports_lookup=True)
                )
            },
        )
        return app

    app, detached = build(tasks), build(None)
    sid = "ordinary-task"
    try:
        await tasks.create_task(TaskCreate(task_id="report", type="job"))
        task = await tasks.claim_task("worker", TaskQuery(type="job"))
        events = await _collect(
            app.run(
                RunRequest(
                    session_id=sid,
                    agent_name="reporter",
                    task_id=task.id,
                    task_worker_id="worker",
                    task_lease_expires_at=task.lease_expires_at,
                    messages=[Message.text("user", "File the bug")],
                )
            )
        )
        assert events[-1].type is EventType.SESSION_INTERRUPTED
        assert (await store.load_checkpoint(sid))["pending_tool_round"]["task_id"] == task.id
        start = next(e for e in events if e.type is EventType.TOOL_CALL_STARTED)
        target = await app.inspect_tool_effect(
            sid,
            tool_round_id=start.payload["tool_round_id"],
            tool_call_id=start.payload["tool_call_id"],
        )
        lookup = ToolEffectReconciliationRequest(**target.model_dump(), lookup=True)
        if detached_first:
            with pytest.raises((RuntimeError, TaskClaimLost)) as error:
                await _collect(detached.reconcile_tool_effect(lookup))
            selected = [
                e for e in await store.load_events(sid) if e.payload.get("effect_reconciled")
            ]
        worker_lookup = lookup.model_copy(update={"task_worker_id": "worker"})
        try:
            done = await _collect(app.reconcile_tool_effect(worker_lookup))
        except ToolEffectConflict as conflict:
            assert detached_first
            pytest.fail(
                f"Refusal: {error.value}; committed {len(selected)} terminal(s), "
                f"lookups={lookups}; worker retry: {conflict}"
            )
        if detached_first:
            assert selected == []
        assert done[-1].type is EventType.SESSION_COMPLETED
        assert len(tool.calls) == len(lookups) == 1
        assert (await tasks.load_task(task.id)).status is TaskStatus.COMPLETED
    finally:
        await detached.aclose()
        await app.aclose()

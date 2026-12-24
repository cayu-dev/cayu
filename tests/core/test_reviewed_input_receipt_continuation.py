"""An accepted receipt must remain continuable across interruption of the stream."""

from contextlib import aclosing

import pytest
from tests.core.test_human_review import CONTEXT
from tests.core.test_human_review_recovery import interrupted_decision

from cayu import EventType
from cayu.approvals.review import HumanReviewDenied
from cayu.runtime.tool_effects import ToolEffectReconciliationRequest
from cayu.sessions import SessionStatus


@pytest.mark.anyio
async def test_exact_reviewed_lookup_can_continue_after_validation_event():
    app, store, policy, tool, answer, view = await interrupted_decision(approval=False)
    sid = view.session_id
    try:
        target = await app.inspect_tool_effect(
            sid, tool_round_id=view.tool_round_id, tool_call_id="call_first"
        )
        lookup = ToolEffectReconciliationRequest(
            **target.model_dump(),
            lookup=True,
            review_reference=view.reference,
            user_input_response=answer,
        )
        async with aclosing(app.reconcile_tool_effect(lookup)) as stream:
            async for event in stream:
                if event.type is EventType.TOOL_EFFECT_RECEIPT_VALIDATED:
                    break
            else:
                pytest.fail("receipt was not selected")
        assert (await store.load(sid)).status is SessionStatus.INTERRUPTED
        assert len(tool.calls) == 1
        [selected] = [e for e in await store.load_events(sid) if e.payload.get("effect_reconciled")]
        assert selected.payload["tool_call_id"] == "call_first"
        assert (await app.inspect_human_review(sid, context=CONTEXT)).reference is not None
        policy.can_decide = False
        with pytest.raises(HumanReviewDenied):
            _ = [e async for e in app.reconcile_tool_effect(lookup)]
        policy.can_decide = True
        retried = [e async for e in app.reconcile_tool_effect(lookup)]
        assert retried[-1].type is EventType.SESSION_COMPLETED
        assert tool.calls == [{"value": "first"}, {"value": "second"}]
        assert (
            sum(
                e.type is EventType.TOOL_EFFECT_RECONCILIATION_STARTED
                for e in await store.load_events(sid)
            )
            == 1
        )
    finally:
        await app.aclose()

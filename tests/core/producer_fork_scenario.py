"""A genuine FORK recipient whose inherited history ends in another session's answer."""

from dataclasses import replace

from tests.core.test_participant_identity import CONTEXT, create

from cayu.collaboration.prepared_admission import created_recipient_selection
from cayu.providers.base import ModelStreamEvent
from cayu.sessions._planning_view_owner import NativePlanningViewOwner

SOURCE_ANSWER = "historical answer"


async def publish_fork_source(native_stores, source_app, initialized, provider, *, key):
    """Run the source in its own application, so the child's provider stays unused."""
    from tests.core.test_request_planning_view_owner import source_scenario

    provider._batches = (
        (
            ModelStreamEvent.text_delta(SOURCE_ANSWER),
            ModelStreamEvent.completed({"finish_reason": "stop"}),
        ),
    )
    _, created = await create(source_app, initialized, key=key)
    source = created.participants[0].reference
    _, _, _, selection, _ = await source_scenario(
        native_stores, configured=(source_app, initialized, source), provider=provider
    )
    return source, selection


async def create_fork_child(application, sessions, creation, source, selection, *, deadline_at_ms):
    """Select, adopt, create and release, as an explicit host does without the planner."""
    owner = NativePlanningViewOwner(application)
    target = await owner.prepare(
        selection,
        participant=source,
        recipient=creation.recipient,
        context=CONTEXT,
        deadline_at_ms=deadline_at_ms,
    )
    await owner.select(target, context=CONTEXT)
    await owner.adopt(target, context=CONTEXT)
    selected = await sessions.lookup_context_view_selection(selection.selection_key)
    creation = replace(creation, mode="fork", selected_view=selected)
    session, _ = await application.create_recipient_session(creation, context=CONTEXT)
    await owner.discharge(target, context=CONTEXT)
    return creation, session


async def planned_fork_creation(collaboration, sessions, initialized, creation, plan):
    """Rebuild the child's creation request from what the planner retained."""
    from cayu.collaboration._planning_records import RequestPlanningStageRecord

    async with collaboration._transaction(initialized.owner.application_scope, write=False) as tx:
        rows = await tx.scan_request_plan_stages(plan, limit=4)
    stage = RequestPlanningStageRecord.model_validate(rows[1])
    receipt = await sessions.load_participant_session_creation_receipt(
        stage.receipt.decision.session_id
    )
    return replace(creation, mode="fork", selected_view=created_recipient_selection(receipt))

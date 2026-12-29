from uuid import uuid4

import pytest
from tests.core.test_participant_identity import CONTEXT, app, create, registration
from tests.core.test_peer_content import (
    QualificationPeerExposurePolicy,
    QualifiedPeerProvider,
    _delivery_request,
)
from tests.core.test_peer_creation_fence import future_delivery
from tests.core.test_session_creation_fence import _store_factory
from tests.core.test_verified_work_contracts import _contract

from cayu.agents import AgentSpec
from cayu.collaboration.exports import ExportLimits, SessionExportRegistration
from cayu.collaboration.memory import InMemoryCollaborationStore
from cayu.sessions.context_views import (
    ParticipantSessionCreationRequest,
    RecipientSessionCreationRequest,
)
from cayu.sessions.requests import RunRequest
from cayu.tasks.contracts import TaskCompletionDecisionRequired
from cayu.tasks.creation import TaskCreate
from cayu.tasks.memory import InMemoryTaskStore


@pytest.mark.anyio
@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
@pytest.mark.parametrize("contracted", [False, True])
async def test_creation_address_obeys_peer_task_admission(
    backend, contracted, tmp_path, request, monkeypatch
):
    sessions = _store_factory(backend, tmp_path, request)()
    try:
        await _scenario(sessions, contracted, monkeypatch)
    finally:
        if backend != "memory":
            await sessions.close()


async def _scenario(sessions, contracted, monkeypatch):
    tasks = InMemoryTaskStore()
    policy = QualificationPeerExposurePolicy()
    application = app(
        InMemoryCollaborationStore(),
        registration(),
        session_store=sessions,
        task_store=tasks,
        session_exports=SessionExportRegistration(
            owner=policy.ref.owner,
            policy=policy,
            projectors=(),
            limits=ExportLimits(max_exports=8, max_pending=4, max_retained_bytes=65536),
        ),
    )
    application.register_provider(QualifiedPeerProvider([]), default=True)
    application.register_agent(AgentSpec(name="reviewer", model="model"))
    initialized = await application.initialize_collaboration()
    _, source_record = await create(application, initialized, key="source")
    _, target_record = await create(application, initialized, key="target")
    sender = source_record.participants[0].reference
    consumer = target_record.participants[0].reference
    source, _ = await application.create_participant_session(
        ParticipantSessionCreationRequest(
            request=RunRequest(agent_name="reviewer", messages=[]),
            creation_key="source-" + uuid4().hex,
        ),
        participant=sender,
        context=CONTEXT,
    )
    creation_targets = []
    original_create = sessions.create_participant_owned_session

    async def capture_creation(*args, **kwargs):
        creation_targets.append(kwargs["creation_target"])
        return await original_create(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(sessions, "create_participant_owned_session", capture_creation)
        target, _ = await application.create_recipient_session(
            RecipientSessionCreationRequest(
                request=RunRequest(agent_name="reviewer", messages=[]),
                recipient=consumer,
                creation_key="target-" + uuid4().hex,
            ),
            context=CONTEXT,
        )
    # Some pytest versions restore the inherited method as an instance override.
    vars(sessions).pop("create_participant_owned_session", None)
    if contracted:
        contract = _contract(contract_id="peer-target-contract")
        await tasks.publish_work_contract(contract)
        await tasks.create_running_task(
            TaskCreate(
                task_id="verified-target",
                type="verified-work",
                session_id=target.id,
                work_contract=contract.reference(),
            ),
            session_invocation=await application.session_invocation_for_dispatch(target.id),
        )
    direct = _delivery_request(
        source=source,
        target=target,
        sender=sender,
        consumer=consumer,
        suffix="direct-" + uuid4().hex,
    )
    future = future_delivery(source, sender, consumer, creation_targets[0], "future-" + uuid4().hex)
    policy.allowed_receipts.update(
        [
            direct.occurrence.producer_receipt_id,
            future.occurrence.producer_receipt_id,
        ]
    )
    try:
        if contracted:
            for delivery in (direct, future):
                with pytest.raises(TaskCompletionDecisionRequired):
                    await application.append_peer_content(delivery, context=CONTEXT)
                assert await sessions.read_peer_content(delivery.append_key) is None
        else:
            first = await application.append_peer_content(future, context=CONTEXT)
            assert first.status == "appended"
            replay = await application.append_peer_content(future, context=CONTEXT)
            assert replay.replayed and replay.queue_id == first.queue_id
    finally:
        await application.aclose()

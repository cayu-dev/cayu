"""Failed admission cannot consume the namespace's recovery reserve."""

import pytest
from tests.core.test_participant_identity import configuration, registration
from tests.core.test_session_export_content_release import run_async
from tests.core.test_session_export_mandates import Resolver
from tests.core.test_session_export_mandates import participant_backend as participant_backend
from tests.core.test_session_exports import CONTEXT, OWNER, harness, published
from tests.core.test_session_exports import backend as backend

from cayu.collaboration.access import (
    CollaborationAccessContext,
    CollaborationAccessGrant,
    CollaborationAccessPolicy,
)
from cayu.collaboration.exports import (
    ExportLimits,
    SessionExportCapacityExceeded,
    SessionExportConflict,
    SessionExportSettlementRequest,
)
from cayu.collaboration.lifecycle import NamespaceRetire, NamespaceRotate
from cayu.collaboration.mandates import MandateChain
from cayu.collaboration.participants import ParticipantConfigure, ParticipantCreate


@run_async
async def test_unregistered_export_keeps_maintenance_capacity_and_recovers(
    backend, participant_backend
):
    class Access(CollaborationAccessPolicy):
        def authorize(self, context, *, application_scope, action):
            assert context.principal == CONTEXT.principal
            return CollaborationAccessGrant(application_scope=application_scope, participants=None)

    participants = participant_backend
    try:
        async with harness(backend) as case:
            plain, store, _, _ = case.app()
            await case.create(store)
            request = await case.request(plain)
            resolver = Resolver(request)
            reg = registration(policy=Access(), scope=OWNER.application_scope)
            reg = registration(
                policy=Access(),
                scope=OWNER.application_scope,
                limits=reg.bootstrap.limits.model_copy(
                    update={"operations": 10, "control_operations": 8}
                ),
            )
            app, _, _, projector = case.app(
                mandates=resolver, collaboration=reg, collaboration_store=participants
            )
            initialized = await app.initialize_collaboration()
            context = CollaborationAccessContext(principal=CONTEXT.principal)
            created = await app.create_participant(
                ParticipantCreate(
                    operation=initialized.operation("participant"), configuration=configuration()
                ),
                context=context,
            )
            participant = created.participants[0].reference
            await app.configure_participant(
                ParticipantConfigure(
                    operation=initialized.operation("configuration"),
                    participant=participant,
                    expected_configuration_revision=1,
                    configuration=configuration(2),
                ),
                context=context,
            )
            root = resolver.resolution.chain.entries[0].model_copy(
                update={"participant": participant}
            )
            resolver.resolution = resolver.resolution.model_copy(
                update={
                    "principal": resolver.resolution.principal.model_copy(
                        update={"participants": (participant,)}
                    ),
                    "chain": MandateChain(entries=(root,)),
                }
            )
            resolver.context = resolver.context.model_copy(
                update={
                    "mandate": resolver.context.mandate.model_copy(
                        update={"participant": participant}
                    )
                }
            )
            with pytest.raises(SessionExportCapacityExceeded):
                await app.export_session(request, context=resolver.context)
            administrator, _, _, _ = case.app(collaboration=reg, collaboration_store=participants)
            await administrator.initialize_collaboration()
            # Source exclusion is reserved and commits, but native registration
            # remains fenced until exact exclusion or permanent retirement wins.
            # Creating a negative registration must not steal maintenance slots.
            with pytest.raises(SessionExportCapacityExceeded):
                await administrator.reconcile_session_export(request, context=CONTEXT)
            with pytest.raises(SessionExportConflict):
                await store.delete_session(case.session_id)
            assert projector.calls == 0
            assert not await published(store, case.session_id)
            inspected = await app.inspect_participant(participant, context=context)
            assert inspected.outstanding_obligations == 0
            assert inspected.issued_permit_frontier == 0
            namespace = (await app.inspect_collaboration_namespace(context=context)).current
            rotated = await app.rotate_collaboration_namespace(
                NamespaceRotate(
                    operation=namespace.reference.operation("rotate"),
                    namespace=namespace.reference,
                    expected_revision=namespace.revision,
                ),
                context=context,
            )
            await app.retire_collaboration_namespace(
                NamespaceRetire(
                    operation=rotated.successor.reference.operation("retire"),
                    namespace=rotated.namespace.reference,
                    expected_revision=rotated.namespace.revision,
                    expected_retired_through=0,
                ),
                context=context,
            )
            result = await administrator.reconcile_session_export(request, context=CONTEXT)
            assert result.state == "excluded" and result.receipt is None
            assert await administrator.reconcile_session_export(request, context=CONTEXT) == result
            await store.delete_session(case.session_id)
    finally:
        await participants.close()


@pytest.mark.parametrize("as_participant", [False, True])
@pytest.mark.parametrize(
    "limits",
    [
        ExportLimits(max_exports=2, max_pending=1, max_retained_bytes=1024 * 1024),
        ExportLimits(max_exports=8, max_pending=1, max_retained_bytes=2 * 64 * 1024),
    ],
    ids=["count", "bytes"],
)
@run_async
async def test_only_the_pending_limit_clears_when_an_export_settles(
    backend, participant_backend, limits, as_participant
):
    class Access(CollaborationAccessPolicy):
        def authorize(self, context, *, application_scope, action):
            return CollaborationAccessGrant(application_scope=application_scope, participants=None)

    participants = participant_backend
    try:
        async with harness(backend) as case:
            plain, store, _, _ = case.app(limits=limits)
            app = plain
            await case.create(store)
            first = await case.request(plain, "first")
            context = CONTEXT
            if as_participant:
                resolver = Resolver(first)
                app, _, _, _ = case.app(
                    limits=limits,
                    mandates=resolver,
                    collaboration=registration(policy=Access(), scope=OWNER.application_scope),
                    collaboration_store=participants,
                )
                initialized = await app.initialize_collaboration()
                created = await app.create_participant(
                    ParticipantCreate(
                        operation=initialized.operation("participant"),
                        configuration=configuration(),
                    ),
                    context=CollaborationAccessContext(principal=CONTEXT.principal),
                )
                participant = created.participants[0].reference
                resolution = resolver.resolution
                entry = resolution.chain.entries[0]
                resolver.resolution = resolution.model_copy(
                    update={
                        "principal": resolution.principal.model_copy(
                            update={"participants": (participant,)}
                        ),
                        "chain": MandateChain(
                            entries=(entry.model_copy(update={"participant": participant}),)
                        ),
                    }
                )
                mandate = resolver.context.mandate
                context = resolver.context = resolver.context.model_copy(
                    update={"mandate": mandate.model_copy(update={"participant": participant})}
                )
            second = await case.request(plain, "second")
            third = await case.request(plain, "third")
            await app.export_session(first, context=context)
            with pytest.raises(SessionExportCapacityExceeded) as raised:
                await app.export_session(second, context=context)
            assert raised.value.reason == "pending_capacity"

            async def retire(request):
                key = request.ref.operation.caller_key + "-retire"
                await plain.settle_session_export(
                    SessionExportSettlementRequest(
                        request=request,
                        operation=request.ref.operation.model_copy(update={"caller_key": key}),
                        mode="retire",
                    ),
                    context=CONTEXT,
                )

            await retire(first)
            await app.export_session(second, context=context)
            # Both limits are reached now; waiting could not help, so that is the answer.
            with pytest.raises(SessionExportCapacityExceeded) as raised:
                await app.export_session(third, context=context)
            assert raised.value.reason == "retained_capacity"
            await retire(second)
            with pytest.raises(SessionExportCapacityExceeded) as raised:
                await app.export_session(third, context=context)
            assert raised.value.reason == "retained_capacity"
    finally:
        await participants.close()

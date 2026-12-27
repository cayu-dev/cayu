"""A side session is released when its worker died before its source acknowledged it."""

import asyncio

import pytest
from tests.core._execution_profile_fixtures import interrupt_and_release_test_invocation
from tests.core.test_session_continuation import _QualifiedReceiver
from tests.core.test_temporary_continuation_admission import native_command
from tests.core.test_temporary_continuation_permits import prepared
from tests.core.test_temporary_continuation_store import store_factory as store_factory

from cayu.collaboration._capabilities import CapabilityDescriptor
from cayu.collaboration._clarification_service_store import (
    discover_services_in_transaction,
    register_runtime_service_in_transaction,
)
from cayu.collaboration.memory import InMemoryCollaborationStore
from cayu.events import Event, EventType
from cayu.runtime._invocation_lifecycle import invocation_admission_command_sha256
from cayu.runtime._session_continuation import (
    ContinuationConflict,
    ContinuationUnavailable,
    continuation_digest,
)
from cayu.runtime._session_continuation_owner import LATCH_FAMILY, SessionContinuationOwner
from cayu.runtime._temporary_continuation import TemporaryServiceRecord
from cayu.runtime._temporary_continuation_permits import (
    TemporaryServicePermitAuthority,
    TemporaryServiceSettlementReader,
)
from cayu.runtime._temporary_continuation_scope import temporary_admission_scope
from cayu.sessions._temporary_service_target import TemporaryServiceTarget
from cayu.sessions.memory import InMemorySessionStore
from cayu.vaults.redaction import SecretRedactor

_REDACTOR = SecretRedactor()


@pytest.mark.parametrize("source_settled", (False, True))
def test_a_side_session_is_released_after_its_worker_died(
    store_factory, source_settled, monkeypatch
):
    """The worker stops after the source holds the result and before the side session is told.

    With ``source_settled`` the source has settled the permit too, and the side session still
    hasn't been told.
    """

    async def run():
        source = InMemoryCollaborationStore()
        sessions = store_factory()
        try:
            _, initial, template = await prepared(source, open_question=True)
            admission, command = await native_command(
                sessions, template=template, side_session=True
            )
            async with source._transaction(initial.binding.application_scope, write=True) as tx:
                registered = await register_runtime_service_in_transaction(
                    source, tx, initial, admission.dispatch, redactor=_REDACTOR
                )
            receipt_hash = continuation_digest(registered.permit)
            command = command.model_copy(
                update={
                    "participant_permit_commitment": receipt_hash,
                    "participant_permit_operation": registered.permit.expected.operation.caller_key,
                }
            )
            admission = admission.model_copy(
                update={
                    "permit_receipt_sha256": receipt_hash,
                    "permit": registered.permit.expected,
                    "admission_command_sha256": invocation_admission_command_sha256(command),
                }
            )
            await sessions._publish_temporary_continuation_service(
                previous=None,
                proposed=TemporaryServiceRecord(admission=admission, state="reserved"),
            )
            await sessions._publish_temporary_service_target(
                previous=None,
                proposed=TemporaryServiceTarget(
                    service=TemporaryServiceRecord(
                        admission=admission.preparation, state="prepared"
                    )
                ),
            )
            authority = TemporaryServicePermitAuthority(source, initial, redactor=_REDACTOR)
            with temporary_admission_scope(await authority.authenticate(admission), command):
                await sessions.apply_invocation_lifecycle_command(command)
            side_session = command.session_id
            # A resume writes this event, which separates its run from the one before.
            await sessions.append_event(
                side_session, Event(type=EventType.SESSION_RESUMED, session_id=side_session)
            )
            await interrupt_and_release_test_invocation(sessions, side_session)

            def owner():
                return SessionContinuationOwner(
                    store=sessions,
                    owner=initial.owner,
                    receiver=_QualifiedReceiver(),
                    receiver_capability=CapabilityDescriptor(
                        owner=initial.owner, mutations=(), readbacks=(LATCH_FAMILY,)
                    ),
                    redactor=_REDACTOR,
                    temporary_permits=authority,
                )

            publish = type(sessions)._publish_temporary_service_target

            async def die_before_acknowledging(self, *, previous, proposed):
                if proposed.source_acknowledged:
                    raise OSError("the worker died")
                return await publish(self, previous=previous, proposed=proposed)

            with monkeypatch.context() as patch:
                patch.setattr(
                    type(sessions), "_publish_temporary_service_target", die_before_acknowledging
                )
                stopped = owner()
                with pytest.raises(ContinuationUnavailable) as failure:
                    await stopped.reconcile_temporary(admission)
                await stopped.drain()
            assert "the worker died" in str(failure.value.__cause__)
            retained = await sessions._load_temporary_continuation_service(admission)
            assert retained is not None and retained.state == "returned"
            assert not retained.settlement_acknowledged
            if source_settled:
                reader = TemporaryServiceSettlementReader(sessions, admission, redactor=_REDACTOR)
                await authority.settle(admission, reader=reader)
                await sessions._publish_temporary_continuation_service(
                    previous=retained,
                    proposed=retained.model_copy(update={"settlement_acknowledged": True}),
                )
            if not isinstance(sessions, InMemorySessionStore):
                await sessions.close()
                sessions = store_factory()
            target = await sessions._load_temporary_service_target(admission)
            assert target.service.state == "returned" and not target.source_acknowledged
            with pytest.raises(ContinuationConflict, match="receiving responsibility"):
                await sessions.delete_session(side_session)

            recovered = owner()
            result = await recovered.reconcile_temporary(admission)
            assert result.settlement_acknowledged
            assert (await sessions._load_temporary_service_target(admission)).source_acknowledged
            async with source._transaction(initial.binding.application_scope, write=False) as tx:
                assert not await discover_services_in_transaction(
                    source, tx, initial, after=None, limit=1, redactor=_REDACTOR
                )
            await sessions.delete_session(side_session)
            assert await sessions.load(side_session) is None
            # A recovery repeated once the side session is gone still answers.
            assert await recovered.reconcile_temporary(admission) == result
            await recovered.drain()
        finally:
            await source.close()
            if not isinstance(sessions, InMemorySessionStore):
                await sessions.close()

    asyncio.run(run())

from __future__ import annotations

import asyncio

import pytest
from tests.core.test_tool_effect_reconciliation_registration import _register, _spec
from tests.core.test_tool_effect_state import _intent, _receipt

from cayu.configuration import MAX_STEPS
from cayu.runtime._tool_effect_reconciliation import (
    ToolEffectReconciliationOwner,
    ToolEffectReconciliationTimeout,
    project_accepted_reconciliation,
)
from cayu.runtime._tool_effect_state import ToolEffectConflict, ToolEffectStateOwner
from cayu.runtime.tool_effects import (
    TOOL_EFFECT_RECONCILIATION_REASON_MAX_CHARS,
    ToolEffectReconciliationContext,
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationRequest,
    ToolEffectReconciliationResult,
    operator_attested_reconciler,
    tool_effect_arguments_digest,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.tools._operation_boundary import InvocationOperationCapacityError
from cayu.vaults.redaction import SecretRedactor


async def _setup(reconciler, **spec_changes):
    registered = _register(
        ToolEffectReconciliationRegistration(reconciler=reconciler, spec=_spec(**spec_changes))
    )
    record, request, state_owner = await _uncertain_call(registered.fingerprint)
    return registered, record, request, state_owner


async def _uncertain_call(reconciler_fingerprint):
    store = InMemorySessionStore()
    intent = (await _intent(store)).model_copy(
        update={"reconciler_fingerprint": reconciler_fingerprint}
    )
    state_owner = ToolEffectStateOwner(store)
    prepared = await state_owner.prepare(intent, run_epoch=0)
    executing = await state_owner.transition(prepared, state="executing", run_epoch=0)
    record = await state_owner.transition(executing, state="outcome_unknown", run_epoch=0)
    request = ToolEffectReconciliationRequest(
        **{
            name: getattr(intent, name)
            for name in (
                "session_id",
                "session_instance_id",
                "tool_round_id",
                "tool_call_id",
                "tool_name",
                "idempotency_key",
            )
        },
        expected_run_epoch=0,
        expected_revision=record.revision,
        receipt=_receipt(intent),
    )
    return record, request, state_owner


class _Echo:
    def __init__(self):
        self.calls = 0
        self.result = None

    async def reconcile(self, *, context, receipt):
        self.calls += 1
        self.result = ToolEffectReconciliationResult(
            outcome="completed",
            observation="sent",
            receipt=receipt,
        )
        return self.result


def test_owned_reconciliation_validates_and_detaches_without_settling_call():
    async def scenario():
        callback = _Echo()
        registered, record, request, state_owner = await _setup(callback)
        owner = ToolEffectReconciliationOwner()
        accepted = await owner.reconcile(
            request=request,
            record=record,
            run_epoch=0,
            registered=registered,
        )
        assert callback.calls == 1
        assert accepted.result.receipt == request.receipt
        callback.result.receipt.resource_versions["changed"] = "later"
        assert accepted.result.receipt.resource_versions == {}
        assert accepted.context.record_revision == record.revision
        assert len(accepted.request_digest) == 64
        assert await state_owner.load(record.intent) == record
        assert owner.pending_operations == 0
        assert await owner.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("source", ["adapter", "reconciler", "operator"])
def test_accepted_receipt_preserves_validated_source_control(source):
    async def scenario():
        callback = _Echo()
        registered, record, request, _ = await _setup(callback)
        request = request.model_copy(
            update={"receipt": request.receipt.model_copy(update={"source": source})}
        )
        owner = ToolEffectReconciliationOwner()
        accepted = await owner.reconcile(
            request=request, record=record, run_epoch=0, registered=registered
        )
        projected = project_accepted_reconciliation(
            accepted, registered=registered, redactor=SecretRedactor([source, "completed"])
        )
        assert projected.receipt.source == source
        assert projected.receipt.outcome == "completed"
        assert owner.pending_operations == 0
        assert await owner.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "field,value",
    [
        ("session_id", "other"),
        ("session_instance_id", "other"),
        ("tool_round_id", "other"),
        ("expected_revision", 99),
        ("expected_run_epoch", 99),
    ],
)
def test_identity_conflict_precedes_application_callback(field, value):
    async def scenario():
        callback = _Echo()
        registered, record, request, _ = await _setup(callback)
        request = request.model_copy(update={field: value})
        owner = ToolEffectReconciliationOwner()
        with pytest.raises(ToolEffectConflict):
            await owner.reconcile(
                request=request, record=record, run_epoch=0, registered=registered
            )
        assert callback.calls == 0
        assert owner.pending_operations == 0
        assert await owner.aclose()

    asyncio.run(scenario())


class _Barrier:
    def __init__(self):
        self.entered = asyncio.Event()
        self.release = asyncio.Event()
        self.settled = asyncio.Event()
        self.calls = 0

    async def reconcile(self, *, context, receipt):
        self.calls += 1
        self.entered.set()
        try:
            await self.release.wait()
            return ToolEffectReconciliationResult(outcome="not_found", observation="not_sent")
        finally:
            self.settled.set()


@pytest.mark.parametrize("signal", ["deadline", "cancel", "repeated_cancel"])
def test_abandoned_lookup_retains_capacity_until_actual_settlement(signal):
    async def scenario():
        callback = _Barrier()
        registered, record, request, state_owner = await _setup(
            callback,
            timeout_seconds=0.03 if signal == "deadline" else 30,
        )
        owner = ToolEffectReconciliationOwner(max_operations=1)

        async def invoke():
            return await owner.reconcile(
                request=request,
                record=record,
                run_epoch=0,
                registered=registered,
            )

        task = asyncio.create_task(invoke())
        try:
            await asyncio.wait_for(callback.entered.wait(), 1)
            if signal == "deadline":
                with pytest.raises(ToolEffectReconciliationTimeout):
                    await task
                assert not task.cancelled()
                assert task.cancelling() == 0
            else:
                count = 2 if signal == "repeated_cancel" else 1
                for _ in range(count):
                    task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert task.cancelled()
                assert task.cancelling() == count
            assert owner.pending_operations == 1
            assert not callback.settled.is_set()
            with pytest.raises(InvocationOperationCapacityError):
                await invoke()
            assert callback.calls == 1
            assert await state_owner.load(record.intent) == record
            callback.release.set()
            await asyncio.wait_for(callback.settled.wait(), 1)
            # Completion callbacks release capacity; no polling delay or wall-clock assumption.
            for _ in range(4):
                await asyncio.sleep(0)
            assert owner.pending_operations == 0
            assert (await invoke()).result.outcome == "not_found"
            assert callback.calls == 2
            assert await state_owner.load(record.intent) == record
        finally:
            callback.release.set()
            await owner.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize("child_cancel", [False, True])
def test_callback_error_is_not_misclassified_as_owner_deadline_or_cancellation(child_cancel):
    async def scenario():
        original = asyncio.CancelledError("child") if child_cancel else TimeoutError("callback")

        class Failing:
            async def reconcile(self, *, context, receipt):
                raise original

        registered, record, request, _ = await _setup(Failing())
        owner = ToolEffectReconciliationOwner()
        with pytest.raises(RuntimeError if child_cancel else TimeoutError) as caught:
            await owner.reconcile(
                request=request, record=record, run_epoch=0, registered=registered
            )
        if child_cancel:
            assert caught.value.__cause__ is original
        else:
            assert caught.value is original
        assert not isinstance(caught.value, ToolEffectReconciliationTimeout)
        assert asyncio.current_task().cancelling() == 0
        assert owner.pending_operations == 0
        assert await owner.aclose()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "change",
    [
        {"lookup": False, "receipt": None},
        {"lookup": True},
        {"expected_run_epoch": True},
        {"expected_revision": True},
        {"max_steps": True},
        {"max_steps": MAX_STEPS + 1},
        {"max_steps": 0},
        {"task_handoff_id": "handoff"},
        {"tool_name": "other"},
        {"tool_call_id": "other"},
        {"idempotency_key": "other"},
    ],
)
def test_public_request_rejects_ambiguous_authority(change):
    async def scenario():
        _, _, request, _ = await _setup(_Echo())
        with pytest.raises(ValueError):
            ToolEffectReconciliationRequest(**(request.model_dump() | change))

    asyncio.run(scenario())


def test_unsupported_lookup_never_invokes_callback_or_changes_uncertainty():
    async def scenario():
        callback = _Echo()
        registered, record, request, state_owner = await _setup(callback, supports_lookup=False)
        request = request.model_copy(update={"receipt": None, "lookup": True})
        owner = ToolEffectReconciliationOwner()
        accepted = await owner.reconcile(
            request=request,
            record=record,
            run_epoch=0,
            registered=registered,
        )
        assert accepted.result.outcome == "unsupported"
        assert accepted.result.observation == "outcome_unknown"
        assert not accepted.result.retryable
        assert callback.calls == 0
        assert await state_owner.load(record.intent) == record
        assert await owner.aclose()

    asyncio.run(scenario())


def test_reconciler_contract_drift_rejected_before_callback():
    async def scenario():
        callback = _Echo()
        _, record, request, _ = await _setup(callback)
        changed = _register(
            ToolEffectReconciliationRegistration(
                reconciler=callback,
                spec=_spec(receipt_schema_version=2),
            )
        )
        owner = ToolEffectReconciliationOwner()
        with pytest.raises(ToolEffectConflict):
            await owner.reconcile(request=request, record=record, run_epoch=0, registered=changed)
        with pytest.raises(ToolEffectConflict):
            await owner.reconcile(request=request, record=record, run_epoch=0, registered=None)
        assert callback.calls == 0
        assert await owner.aclose()

    asyncio.run(scenario())


def test_precancelled_owner_never_enters_callback():
    async def scenario():
        callback = _Echo()
        registered, record, request, _ = await _setup(callback)
        owner = ToolEffectReconciliationOwner()

        async def invoke():
            asyncio.current_task().cancel()
            return await owner.reconcile(
                request=request,
                record=record,
                run_epoch=0,
                registered=registered,
            )

        task = asyncio.create_task(invoke())
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()
        assert task.cancelling() == 1
        assert callback.calls == 0
        assert owner.pending_operations == 0
        assert await owner.aclose()

    asyncio.run(scenario())


def test_receipt_message_across_the_limit_never_leaks_a_secret_prefix():
    # A message cut before redaction would keep a prefix of a registered secret
    # that redaction can no longer recognize. Oversized messages are rejected;
    # at the limit the whole secret is still present and redacted.
    from cayu.runtime.tool_effects import TOOL_EFFECT_RECEIPT_MAX_BYTES

    secret = "credential-CANARY-0123456789abcdef"
    oversized = "x" * (TOOL_EFFECT_RECEIPT_MAX_BYTES - 36) + secret + " trailing detail"
    with pytest.raises(ValueError, match="message"):
        _receipt_with_message(oversized)

    async def scenario():
        callback = _Echo()
        registered, record, request, _ = await _setup(callback)
        # The rest of the receipt shares the envelope, so leave it a little room.
        at_limit = "x" * (TOOL_EFFECT_RECEIPT_MAX_BYTES - 4096 - len(secret)) + secret
        request = request.model_copy(
            update={"receipt": request.receipt.model_copy(update={"message": at_limit})}
        )
        request = ToolEffectReconciliationRequest.model_validate(request.model_dump())
        owner = ToolEffectReconciliationOwner()
        accepted = await owner.reconcile(
            request=request, record=record, run_epoch=0, registered=registered
        )
        projected = project_accepted_reconciliation(
            accepted, registered=registered, redactor=SecretRedactor([secret])
        )
        published = projected.model_dump_json()
        assert "credential-CANARY" not in published
        assert projected.receipt.message.endswith("[REDACTED_SECRET]")
        assert await owner.aclose()

    asyncio.run(scenario())


def _receipt_with_message(message):
    from datetime import UTC, datetime

    from cayu.runtime.tool_effects import ToolEffectReceipt

    return ToolEffectReceipt(
        receipt_id="receipt",
        receipt_schema="deployment",
        receipt_schema_version=1,
        tool_call_id="call",
        tool_name="deploy",
        idempotency_key="key",
        outcome="completed",
        message=message,
        source="reconciler",
        observed_at=datetime(2026, 9, 8, tzinfo=UTC),
    )


class _Capture:
    def __init__(self):
        self.contexts = []

    async def reconcile(self, *, context, receipt):
        self.contexts.append(context)
        return ToolEffectReconciliationResult(outcome="not_found", observation="outcome_unknown")


def test_reconciler_gets_the_calls_own_arguments_and_dispatch_time():
    arguments = {"channel": "C1", "text": "private words"}

    async def scenario():
        callback = _Capture()
        registered, record, request, _ = await _setup(callback)
        # The fixture's intent binds a placeholder digest; bind these arguments instead.
        intent = record.intent.model_copy(
            update={"arguments_digest": tool_effect_arguments_digest(arguments)}
        )
        record = record.model_copy(update={"intent": intent})
        owner = ToolEffectReconciliationOwner()
        for supplied in (
            arguments,
            {**arguments, "text": "[REDACTED]"},
            {**arguments, "channel": "C2"},
            {"not": object()},
            None,
        ):
            await owner.reconcile(
                request=request,
                record=record,
                run_epoch=0,
                registered=registered,
                arguments=supplied,
            )
        own, redacted, changed, unserializable, absent = callback.contexts
        assert own.arguments == arguments and own.arguments is not arguments
        assert [redacted.arguments, changed.arguments] == [None, None]
        assert [unserializable.arguments, absent.arguments] == [None, None]
        assert {context.dispatched_at for context in callback.contexts} == {record.dispatched_at}
        assert record.dispatched_at is not None
        assert "private words" not in repr(own)
        assert await owner.aclose()

    asyncio.run(scenario())


def test_context_refuses_arguments_its_digest_does_not_bind():
    context = ToolEffectReconciliationContext(
        session_id="session",
        session_instance_id="instance",
        tool_round_id="round",
        tool_call_id="call",
        tool_name="post",
        idempotency_key="key",
        intent_digest="a" * 64,
        arguments_digest=tool_effect_arguments_digest({"channel": "C1"}),
        record_revision=1,
    )
    assert context.arguments is None and context.dispatched_at is None
    fields = {name: getattr(context, name) for name in ToolEffectReconciliationContext.model_fields}
    with pytest.raises(ValueError, match="differ from the call's digest"):
        ToolEffectReconciliationContext(**{**fields, "arguments": {"channel": "C2"}})
    assert ToolEffectReconciliationContext(
        **{**fields, "arguments": {"channel": "C1"}}
    ).arguments == {"channel": "C1"}


def test_a_reconciliation_reason_is_bounded_in_characters_as_the_inbox_bounds_it():
    async def scenario():
        _record, request, _ = await _uncertain_call("a" * 64)
        fields = request.model_dump(
            exclude={"receipt", "loop_policies", "lookup"}, exclude_none=True
        )
        fields["lookup"] = True
        multibyte = "確" * (TOOL_EFFECT_RECONCILIATION_REASON_MAX_CHARS // 2)
        assert ToolEffectReconciliationRequest(**fields, reason=multibyte).reason == multibyte
        with pytest.raises(ValueError, match="character limit"):
            ToolEffectReconciliationRequest(
                **fields, reason="x" * (TOOL_EFFECT_RECONCILIATION_REASON_MAX_CHARS + 1)
            )

    asyncio.run(scenario())


def test_an_operator_attestation_needs_the_evidence_its_schema_names():
    async def scenario():
        intent = await _intent(InMemorySessionStore())
        attested = _receipt(intent).model_copy(update={"source": "operator"})
        reconciler = operator_attested_reconciler(
            receipt_schema="deployment",
            result_schema={
                "type": "object",
                "properties": {"version": {"type": "integer"}},
                "required": ["version"],
                "additionalProperties": False,
            },
        ).reconciler
        bare = await reconciler.reconcile(context=None, receipt=attested)
        assert (bare.outcome, bare.receipt) == ("conflict", None)
        named = attested.model_copy(update={"structured": {"version": 3}})
        assert (await reconciler.reconcile(context=None, receipt=named)).outcome == "completed"

    asyncio.run(scenario())

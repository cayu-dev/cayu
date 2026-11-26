"""An approval retry must not orphan the external effect it already dispatched."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pytest
from tests.core.test_tool_approval_profile_adoption import (
    _approve,
    _AskFirst,
    _collect,
    _durable_store,
    _FileBug,
    _pause,
    _Reporter,
    _use_cayu,
)
from tests.core.test_tool_effect_reconciliation_registration import _spec

from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.approvals.tools import ToolApprovalProfileAdoptionRefused
from cayu.events import EventType
from cayu.runtime._tool_effect_state import ToolEffectStateOwner
from cayu.runtime.execution_profiles import ExecutionProfileMismatchError
from cayu.runtime.tool_effects import (
    ToolEffectReceipt,
    ToolEffectReconciliationRegistration,
    ToolEffectReconciliationRequest,
    ToolEffectReconciliationResult,
)
from cayu.sessions.records import SessionStatus


class _LostAcknowledgement(_FileBug):
    async def run(self, ctx, args):
        self.calls.append(args)
        raise ConnectionError("Tracker accepted the bug but its acknowledgement was lost")


class _TrackerLookup:
    async def reconcile(self, *, context, receipt):
        return ToolEffectReconciliationResult(
            outcome="completed",
            observation="sent",
            receipt=ToolEffectReceipt(
                receipt_id="issue-123",
                receipt_schema="deployment",
                receipt_schema_version=1,
                tool_call_id=context.tool_call_id,
                tool_name=context.tool_name,
                idempotency_key=context.idempotency_key,
                outcome="completed",
                message="Filed once",
                source="reconciler",
                observed_at=datetime(2026, 9, 9, tzinfo=UTC),
            ),
        )


def _app(store, tool):
    app = CayuApp(session_store=store, enable_logging=False)
    app.register_provider(_Reporter(), default=True)
    app.register_agent(
        AgentSpec(name="reporter", model="fake-model", system_prompt="File bugs."),
        tools=[tool],
        tool_policy=_AskFirst(),
        tool_effect_reconcilers={
            "file_bug": ToolEffectReconciliationRegistration(
                reconciler=_TrackerLookup(), spec=_spec(supports_lookup=True)
            )
        },
    )
    return app


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
@pytest.mark.parametrize("upgrade", [False, True])
def test_approval_retry_preserves_reconciliation_of_prior_dispatch(
    monkeypatch, tmp_path, backend, upgrade
):
    async def scenario():
        store = _durable_store(backend, tmp_path, None)
        tool = _LostAcknowledgement()
        _use_cayu(monkeypatch, "0.15.0")
        original = _app(store, tool)
        resumed = None
        try:
            requested = await _pause(original)
            resolution = _approve(requested)
            interrupted = await _collect(original.resolve_tool_approval(resolution))
            assert interrupted[-1].type is EventType.SESSION_INTERRUPTED
            assert len(tool.calls) == 1
            source_checkpoint = await store.load_checkpoint("bug-report")
            source_profile = source_checkpoint["pending_tool_approval"][
                "execution_profile_fingerprint"
            ]
            await original.aclose()

            if upgrade:
                _use_cayu(monkeypatch, "0.16.0")
            resumed_tool = _LostAcknowledgement()
            resumed = _app(store, resumed_tool)
            try:
                retried = await _collect(resumed.resolve_tool_approval(resolution))
            except (ExecutionProfileMismatchError, ToolApprovalProfileAdoptionRefused):
                # Refusing adoption before moving authority is also safe: the
                # application version that dispatched the effect can reconcile it.
                assert upgrade
                checkpoint = await store.load_checkpoint("bug-report")
                assert (
                    checkpoint["pending_tool_approval"]["execution_profile_fingerprint"]
                    == source_profile
                )
                assert (
                    checkpoint["active_invocation_execution_profile"]
                    == source_checkpoint["active_invocation_execution_profile"]
                )
                assert (await store.load("bug-report")).runtime_version == "0.15.0"
                return
            assert retried[-1].type is EventType.SESSION_INTERRUPTED
            assert resumed_tool.calls == []
            assert (
                any(
                    event.type is EventType.SESSION_EXECUTION_PROFILE_DECIDED
                    and event.payload["decision"] == "adopted"
                    for event in retried
                )
                is upgrade
            )

            session = await store.load("bug-report")
            checkpoint = await store.load_checkpoint("bug-report")
            pending = checkpoint["pending_tool_approval"]
            effect = await ToolEffectStateOwner(store).resolve_call(
                session,
                tool_round_id=pending["tool_round_id"],
                tool_call_id="call-1",
            )
            assert effect is not None and effect.state == "outcome_unknown"
            assert effect.intent.execution_profile_fingerprint == source_profile
            assert (pending["execution_profile_fingerprint"] != source_profile) is upgrade
            # An accepted adoption cannot make this previously dispatched call
            # impossible to settle through its registered receipt validator.
            request = ToolEffectReconciliationRequest(
                **{
                    name: getattr(effect.intent, name)
                    for name in (
                        "session_id",
                        "session_instance_id",
                        "tool_round_id",
                        "tool_call_id",
                        "tool_name",
                        "idempotency_key",
                    )
                },
                expected_run_epoch=session.run_epoch,
                expected_revision=effect.revision,
                lookup=True,
            )
            recovered = await _collect(resumed.reconcile_tool_effect(request))
            assert recovered[-1].type is EventType.SESSION_COMPLETED
            assert (await store.load("bug-report")).status is SessionStatus.COMPLETED
            assert resumed_tool.calls == []
        finally:
            if resumed is not None:
                await resumed.aclose()
            await original.aclose()
            if backend == "sqlite":
                await store.close()

    asyncio.run(scenario())

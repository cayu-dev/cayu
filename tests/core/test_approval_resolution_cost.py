"""Count guards and boundary checks for approval resolution checkpoint and profile work."""

from __future__ import annotations

import asyncio
import contextlib
from collections import Counter
from copy import deepcopy
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError

import cayu._validation as validation
from cayu import AgentSpec, CayuApp, EventType, Message, RunRequest, Tool, ToolResult, ToolSpec
from cayu.approvals import (
    PendingToolApproval,
    PendingToolCallApproval,
    ToolApprovalDecision,
    ToolApprovalRequest,
)
from cayu.build_provenance import RuntimeBuildProvenance
from cayu.evals import ScriptedModelProvider
from cayu.execution_profiles import ExecutionProfileIdentity
from cayu.providers import ModelStreamEvent
from cayu.runtime import _approval_support as approval_support
from cayu.runtime._checkpoint_store import (
    _RuntimeCheckpointSessionStore,
    runtime_checkpoint_session_store,
)
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.sessions import (
    IncompleteSessionRecoveryRequest,
    PendingActionQuery,
    SessionIdentity,
    checkpoints,
)
from cayu.sessions._execution_profile_checkpoint import (
    EXECUTION_PROFILE_METADATA_KEY,
    execution_profile_baseline_from_session_metadata,
    execution_profile_from_session_metadata,
    execution_profile_session_metadata,
)
from cayu.sessions._pending_approval_reader import (
    APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY,
    PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,
    ApprovalResolutionIntent,
)
from cayu.sessions._pending_tool_round import PENDING_TOOL_ROUND_CHECKPOINT_KEY, PendingToolRound
from cayu.sessions.checkpoints import (
    CHECKPOINT_SCHEMA_VERSION_KEY,
    CURRENT_CHECKPOINT_SCHEMA_VERSION,
    decode_runtime_checkpoint,
    decode_runtime_checkpoint_fields,
)
from cayu.sessions.memory import InMemorySessionStore
from cayu.sessions.records import (
    RUNTIME_BUILD_PROVENANCE_METADATA_KEY,
    runtime_build_provenance_from_session_metadata,
)
from cayu.storage import SQLiteSessionStore
from cayu.tools import AlwaysRequireApprovalToolPolicy
from cayu.tools.base import ToolContext, ToolEffect
from cayu.vaults.redaction import SecretRedactor


def _identity(name: str) -> ExecutionProfileBehaviorIdentity:
    return ExecutionProfileBehaviorIdentity(
        name=name,
        behavior_version="1",
        implementation_version="1",
    )


class _PayTool(Tool):
    spec = ToolSpec(
        name="pay",
        effect=ToolEffect.IDEMPOTENT,
        max_terminal_payload_bytes=4096,
        input_schema={
            "type": "object",
            "properties": {"amount": {"type": "integer"}},
            "required": ["amount"],
        },
        execution_profile_identity=_identity("pay"),
    )

    async def run(self, ctx: ToolContext, args: dict[str, Any]) -> ToolResult:
        return ToolResult(content=f"paid {args['amount']}")


class _ApprovalProvider(ScriptedModelProvider):
    execution_profile_identity = _identity("scripted")

    def __init__(self) -> None:
        super().__init__([])

    async def stream(self, request: Any) -> Any:
        has_tool_result = any(message.role == "tool" for message in request.messages)
        if not has_tool_result:
            yield ModelStreamEvent.tool_call(id="call-1", name="pay", arguments={"amount": 1})
            yield ModelStreamEvent.completed({"finish_reason": "tool_calls"})
        else:
            yield ModelStreamEvent.text_delta("done")
            yield ModelStreamEvent.completed({"finish_reason": "stop"})


def _open_store(backend: str, request: pytest.FixtureRequest, tmp_path: Any) -> Any:
    if backend == "memory":
        return InMemorySessionStore()
    if backend == "sqlite":
        return SQLiteSessionStore(tmp_path / "sessions.sqlite")
    from cayu.storage import PostgresSessionStore
    from cayu.storage.migrations import SchemaMode

    return PostgresSessionStore(
        request.getfixturevalue("postgres_dsn"), schema_mode=SchemaMode.CREATE
    )


def _make_app(store: Any, clock: Any = None) -> CayuApp:
    kwargs: dict[str, Any] = {"session_store": store, "enable_logging": False}
    if clock is not None:
        kwargs["clock"] = clock
    app = CayuApp(**kwargs)
    app.register_provider(_ApprovalProvider(), default=True)
    app.register_agent(
        AgentSpec(name="worker", model="scripted-model"),
        tools=[_PayTool()],
        tool_policy=AlwaysRequireApprovalToolPolicy(),
    )
    return app


async def _pause_approval(app: CayuApp, session_id: str) -> ToolApprovalRequest:
    events = [
        event
        async for event in app.run(
            RunRequest(
                session_id=session_id,
                agent_name="worker",
                messages=[Message.text("user", "pay")],
            )
        )
    ]
    assert events[-1].type is EventType.SESSION_INTERRUPTED
    page = await app.session_store.query_pending_actions(PendingActionQuery(session_id=session_id))
    assert len(page.actions) == 1
    action = page.actions[0]
    assert action.approval_id is not None
    assert action.round_id is not None
    assert action.tool_call_id is not None
    return ToolApprovalRequest(
        session_id=session_id,
        approval_id=action.approval_id,
        tool_round_id=action.round_id,
        tool_call_id=action.tool_call_id,
        decision=ToolApprovalDecision.APPROVE,
    )


def _install_counters(monkeypatch: pytest.MonkeyPatch) -> Counter[str]:
    counts: Counter[str] = Counter()
    orig_rt_lc = _RuntimeCheckpointSessionStore.load_checkpoint
    orig_walk = validation._walk_bounded_durable_json
    orig_ep_validate = ExecutionProfileIdentity.model_validate

    async def counted_rt_lc(self: Any, session_id: str) -> Any:
        counts["load_checkpoint"] += 1
        return await orig_rt_lc(self, session_id)

    def counted_walk(value: Any, field_name: str, **kwargs: Any) -> Any:
        counts["walk_calls"] += 1
        if type(value) is dict and CHECKPOINT_SCHEMA_VERSION_KEY in value:
            counts["checkpoint_walks"] += 1
        return orig_walk(value, field_name, **kwargs)

    def counted_ep_validate(cls: Any, *args: Any, **kwargs: Any) -> Any:
        counts["profile_model_validate"] += 1
        return orig_ep_validate(*args, **kwargs)

    monkeypatch.setattr(_RuntimeCheckpointSessionStore, "load_checkpoint", counted_rt_lc)
    monkeypatch.setattr(validation, "_walk_bounded_durable_json", counted_walk)
    monkeypatch.setattr(
        ExecutionProfileIdentity, "model_validate", classmethod(counted_ep_validate)
    )
    return counts


@pytest.mark.parametrize("backend", ["memory", "sqlite", "postgres"])
def test_resolve_tool_approval_bounds_checkpoint_and_profile_work(
    backend: str,
    request: pytest.FixtureRequest,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> Counter[str]:
        store = _open_store(backend, request, tmp_path)
        app = _make_app(store)
        try:
            approval_request = await _pause_approval(app, f"resolve-cost-{backend}")
            counts = _install_counters(monkeypatch)
            events = [event async for event in app.resolve_tool_approval(approval_request)]
            assert events[-1].type is EventType.SESSION_COMPLETED
            return counts
        finally:
            await app.aclose()

    counts = asyncio.run(scenario())
    assert counts["load_checkpoint"] <= 13
    assert counts["checkpoint_walks"] <= (132 if backend == "postgres" else 105)
    assert counts["profile_model_validate"] <= 10
    assert counts["walk_calls"] <= (2900 if backend == "sqlite" else 3050)


@pytest.mark.parametrize("backend", ["sqlite", "postgres"])
def test_finish_stored_approval_bounds_checkpoint_and_profile_work(
    backend: str,
    request: pytest.FixtureRequest,
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> Counter[str]:
        now = [datetime(2026, 12, 29, 12, 0, tzinfo=UTC)]
        session_id = f"finish-cost-{backend}"
        store1 = _open_store(backend, request, tmp_path)
        app1 = _make_app(store1, clock=lambda: now[0])
        try:
            approval_request = await _pause_approval(app1, session_id)

            async def _cut() -> None:
                async with contextlib.aclosing(app1.resolve_tool_approval(approval_request)) as s:
                    async for event in s:
                        if event.type is EventType.SESSION_RESUMED:
                            await store1.close()
                            return

            with contextlib.suppress(Exception):
                await _cut()
        finally:
            with contextlib.suppress(Exception):
                await store1.close()

        now[0] += timedelta(hours=2)
        store2 = _open_store(backend, request, tmp_path)
        app2 = _make_app(store2, clock=lambda: now[0])
        try:
            await app2.recover_incomplete_session(
                IncompleteSessionRecoveryRequest(session_id=session_id)
            )
            counts = _install_counters(monkeypatch)
            events = [
                event
                async for event in app2.finish_tool_approval(
                    session_id, approval_id=approval_request.approval_id
                )
            ]
            assert events[-1].type is EventType.SESSION_COMPLETED
            return counts
        finally:
            await app2.aclose()

    counts = asyncio.run(scenario())
    assert counts["load_checkpoint"] <= 13
    assert counts["checkpoint_walks"] <= (132 if backend == "postgres" else 105)
    assert counts["profile_model_validate"] <= 10
    assert counts["walk_calls"] <= (2900 if backend == "sqlite" else 3050)


@pytest.mark.parametrize("clear_round", [False, True])
def test_checkpoint_without_exact_pending_approval_round_walks_checkpoint_once(
    monkeypatch: pytest.MonkeyPatch,
    clear_round: bool,
) -> None:
    call = PendingToolCallApproval(
        tool_call_id="call-1",
        tool_name="pay",
        arguments={"amount": 1},
        policy_decision="require_approval",
    )
    approval = PendingToolApproval(
        approval_id="appr-1",
        tool_round_id="tround_" + "1" * 32,
        model_step_id="mstep_" + "2" * 32,
        model_attempt_id="matt_" + "3" * 32,
        tool_call_id="call-1",
        tool_name="pay",
        agent_name="worker",
        publish_arguments=True,
        arguments={"amount": 1},
        tool_calls=[call],
    )
    pending_round = PendingToolRound(
        tool_round_id=approval.tool_round_id,
        model_step_id=approval.model_step_id,
        model_attempt_id=approval.model_attempt_id,
        agent_name="worker",
        tool_calls=[call],
        policy_state="planned",
        policy_context_version=1,
    )
    intent = ApprovalResolutionIntent(
        approval_id=approval.approval_id,
        tool_call_id=approval.tool_call_id,
        tool_round_id=approval.tool_round_id,
        model_step_id=approval.model_step_id,
        model_attempt_id=approval.model_attempt_id,
        decision=ToolApprovalDecision.APPROVE,
    )
    checkpoint: dict[str, Any] = {
        CHECKPOINT_SCHEMA_VERSION_KEY: CURRENT_CHECKPOINT_SCHEMA_VERSION,
        PENDING_TOOL_APPROVAL_CHECKPOINT_KEY: approval.model_dump(mode="json"),
        PENDING_TOOL_ROUND_CHECKPOINT_KEY: pending_round.model_dump(mode="json"),
        APPROVAL_RESOLUTION_INTENT_CHECKPOINT_KEY: intent.model_dump(mode="json"),
        "retained": [{"item": index} for index in range(100)],
    }

    visits = 0
    orig_walk = validation._walk_bounded_durable_json

    def counted_walk(value: Any, field_name: str, **kwargs: Any) -> Any:
        nonlocal visits
        if field_name == "checkpoint":
            visits += 1
        return orig_walk(value, field_name, **kwargs)

    monkeypatch.setattr(validation, "_walk_bounded_durable_json", counted_walk)
    helper = (
        approval_support.checkpoint_without_exact_pending_approval_round
        if clear_round
        else approval_support.checkpoint_without_exact_pending_approval
    )
    cleaned = helper(checkpoint, approval=approval, redactor=SecretRedactor())
    assert visits == 1
    assert PENDING_TOOL_APPROVAL_CHECKPOINT_KEY not in cleaned
    assert (PENDING_TOOL_ROUND_CHECKPOINT_KEY in cleaned) is (not clear_round)

    invalid = {**checkpoint, "unrelated": {"bad": object()}}
    with pytest.raises(validation.DurableValueError):
        helper(invalid, approval=approval, redactor=SecretRedactor())

    secret = "private-approval-clearing-secret"
    secret_checkpoint = deepcopy(checkpoint)
    secret_checkpoint[PENDING_TOOL_APPROVAL_CHECKPOINT_KEY]["arguments"]["token"] = secret
    with pytest.raises(ValueError, match="workload secret"):
        helper(
            secret_checkpoint,
            approval=approval,
            redactor=SecretRedactor().with_secret(secret),
        )


def test_custom_and_monkeypatched_stores_still_validate_and_migrate_checkpoints(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> None:
        class CustomStore(InMemorySessionStore):
            def __init__(self, payload: dict[str, Any]) -> None:
                super().__init__()
                self._payload = payload

            async def load_checkpoint(self, session_id: str) -> dict[str, Any] | None:
                return self._payload

        invalid_current = {
            CHECKPOINT_SCHEMA_VERSION_KEY: CURRENT_CHECKPOINT_SCHEMA_VERSION,
            "unrelated": object(),
        }
        custom_runtime = runtime_checkpoint_session_store(CustomStore(invalid_current))
        with pytest.raises(validation.DurableValueError):
            await custom_runtime.load_checkpoint("custom-session")

        # Instance-level and class-level monkeypatches on SQLiteSessionStore must
        # still hit full validation.
        store = SQLiteSessionStore(tmp_path / "patched.sqlite")
        try:
            await store.create(
                RunRequest(agent_name="worker", session_id="s1", messages=[]),
                identity=SessionIdentity(provider_name="provider", model="model"),
            )
            runtime = runtime_checkpoint_session_store(store)

            async def bad_class_load(self: Any, session_id: str) -> dict[str, Any]:
                return dict(invalid_current)

            with monkeypatch.context() as patch:
                patch.setattr(SQLiteSessionStore, "load_checkpoint", bad_class_load)
                with pytest.raises(validation.DurableValueError):
                    await runtime.load_checkpoint("s1")

            async def bad_instance_load(session_id: str) -> dict[str, Any]:
                return dict(invalid_current)

            with monkeypatch.context() as patch:
                patch.setattr(store, "load_checkpoint", bad_instance_load)
                with pytest.raises(validation.DurableValueError):
                    await runtime.load_checkpoint("s1")

            # Pre-current schema versions (v1 through v6) must still run migrations.
            for version in range(1, 7):
                old_payload: dict[str, Any] = {
                    CHECKPOINT_SCHEMA_VERSION_KEY: version,
                    "browser_controls": {"forged": True},
                }
                if version < 6:
                    old_payload["pending_session_interrupt"] = {
                        "reason": "stop",
                        "user_input_supersession_intent": {"forged": True},
                    }
                await store.checkpoint("s1", old_payload)
                migrated = await runtime.load_checkpoint("s1")
                assert migrated is not None
                assert migrated[CHECKPOINT_SCHEMA_VERSION_KEY] == CURRENT_CHECKPOINT_SCHEMA_VERSION
                assert "browser_controls" not in migrated
                if version < 6:
                    assert (
                        "user_input_supersession_intent"
                        not in migrated["pending_session_interrupt"]
                    )
        finally:
            await store.close()

    asyncio.run(scenario())


def test_execution_profile_and_build_provenance_caches_reject_malformed_and_bool_int(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def scenario() -> dict[str, Any]:
        store = SQLiteSessionStore(tmp_path / "profile-cache.sqlite")
        app = _make_app(store)
        try:
            await _pause_approval(app, "profile-cache")
            session = await store.load("profile-cache")
            assert session is not None
            return deepcopy(session.metadata)
        finally:
            await app.aclose()

    metadata = asyncio.run(scenario())
    # Warm once, then verify repeated calls reuse the cached frozen model without re-validating.
    first = execution_profile_from_session_metadata(metadata)
    assert execution_profile_baseline_from_session_metadata(metadata) == first
    frozen_field = "fingerprint"
    with pytest.raises(ValidationError):
        setattr(first, frozen_field, "0" * 64)

    orig_ep_validate = ExecutionProfileIdentity.model_validate
    ep_calls = 0

    def counted_ep(cls: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal ep_calls
        ep_calls += 1
        return orig_ep_validate(*args, **kwargs)

    monkeypatch.setattr(ExecutionProfileIdentity, "model_validate", classmethod(counted_ep))
    second = execution_profile_from_session_metadata(deepcopy(metadata))
    assert second == first
    assert ep_calls == 0

    # Tampered fingerprint must fail validation.
    bad_fp = deepcopy(metadata)
    bad_fp[EXECUTION_PROFILE_METADATA_KEY]["expected"]["fingerprint"] = "0" * 64
    with pytest.raises(ValueError):
        execution_profile_from_session_metadata(bad_fp)

    # Extra key must fail validation.
    extra_key = deepcopy(metadata)
    extra_key[EXECUTION_PROFILE_METADATA_KEY]["expected"]["unexpected"] = 1
    with pytest.raises(ValueError):
        execution_profile_from_session_metadata(extra_key)

    # bool vs int must never collide with a cached integer key.
    bool_schema = deepcopy(metadata)
    bool_schema[EXECUTION_PROFILE_METADATA_KEY]["expected"]["schema_version"] = True
    with pytest.raises(ValueError):
        execution_profile_from_session_metadata(bool_schema)

    # Non-plain types and cycles must fall back cleanly to durable validation.
    non_plain = deepcopy(metadata)
    non_plain[EXECUTION_PROFILE_METADATA_KEY]["expected"]["extra_obj"] = object()
    with pytest.raises(validation.DurableValueError):
        execution_profile_from_session_metadata(non_plain)

    cyclic: dict[str, Any] = deepcopy(metadata)
    cyclic[EXECUTION_PROFILE_METADATA_KEY]["expected"]["loop"] = cyclic
    with pytest.raises(validation.DurableValueError):
        execution_profile_from_session_metadata(cyclic)

    # RuntimeBuildProvenance cache checks: hit, bool-vs-int, tampered fingerprint, extra key.
    provenance_first = runtime_build_provenance_from_session_metadata(metadata)
    orig_bp_validate = RuntimeBuildProvenance.model_validate
    bp_calls = 0

    def counted_bp(cls: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal bp_calls
        bp_calls += 1
        return orig_bp_validate(*args, **kwargs)

    monkeypatch.setattr(RuntimeBuildProvenance, "model_validate", classmethod(counted_bp))
    assert runtime_build_provenance_from_session_metadata(deepcopy(metadata)) == provenance_first
    assert bp_calls == 0

    bad_bp_bool = deepcopy(metadata)
    bad_bp_bool[RUNTIME_BUILD_PROVENANCE_METADATA_KEY]["schema_version"] = True
    runtime_build_provenance_from_session_metadata(bad_bp_bool)
    assert bp_calls > 0

    bad_bp_extra = deepcopy(metadata)
    bad_bp_extra[RUNTIME_BUILD_PROVENANCE_METADATA_KEY]["unexpected"] = "x"
    with pytest.raises(ValueError):
        runtime_build_provenance_from_session_metadata(bad_bp_extra)

    bad_bp_fp = deepcopy(metadata)
    bad_bp_fp[RUNTIME_BUILD_PROVENANCE_METADATA_KEY]["fingerprint"] = "0" * 64
    with pytest.raises(ValueError):
        runtime_build_provenance_from_session_metadata(bad_bp_fp)

    # Re-verify valid metadata still hits cleanly after all rejected attempts.
    assert (
        execution_profile_from_session_metadata(
            {EXECUTION_PROFILE_METADATA_KEY: execution_profile_session_metadata(first)}
        )
        == first
    )


def test_self_contained_checkpoint_fields_match_full_decode_across_versions() -> None:
    sample_values: dict[str, Any] = {
        "browser_controls": {"mode": "test"},
        "pending_completion_finalization": {"discarded": True},
        "unsaved_bind": {"bind_id": "b1"},
        "pending_session_interrupt": {
            "reason": "stop",
            "user_input_supersession_intent": {"legacy": True},
        },
        "active_invocation_execution_profile": {"interaction_id": "i1"},
        "pending_tool_approval": {"approval_id": "a1"},
        "approval_resolution_intent": {"approval_id": "a1"},
        "approval_resolution_request": {"approval_id": "a1"},
        "approval_automatic_attempt": {"approval_id": "a1"},
        "pending_tool_round": {"tool_round_id": "r1"},
        "pending_tool_approval_knowledge": {"approval_id": "a1"},
        "abandoned_session": {"reason": "closed"},
    }
    for version in range(1, CURRENT_CHECKPOINT_SCHEMA_VERSION + 1):
        full_source = {CHECKPOINT_SCHEMA_VERSION_KEY: version, **deepcopy(sample_values)}
        full_decoded = decode_runtime_checkpoint(full_source, session_id="s1")
        assert full_decoded is not None
        for key in checkpoints._SELF_CONTAINED_ROOT_FIELDS:
            if key not in sample_values:
                continue
            partial = {
                CHECKPOINT_SCHEMA_VERSION_KEY: version,
                key: deepcopy(sample_values[key]),
            }
            decoded_fields = decode_runtime_checkpoint_fields(partial, (key,), session_id="s1")
            expected = {key: full_decoded[key]} if key in full_decoded else {}
            assert decoded_fields == expected


def test_checkpoint_field_reads_fall_back_under_bounded_access(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cayu.knowledge.reliance import knowledge_relied_on
    from cayu.sessions import _page_reads as page_reads

    async def scenario() -> None:
        store = SQLiteSessionStore(tmp_path / "bounded.sqlite")
        app = _make_app(store)
        try:
            approval_request = await _pause_approval(app, "bounded-session")

            async def bounded() -> bool:
                return True

            async def forbidden_fields(*args: Any, **kwargs: Any) -> Any:
                raise NotImplementedError("load_checkpoint_fields requires operator access.")

            with monkeypatch.context() as patch:
                patch.setattr(page_reads, "page_reads_are_bounded", bounded)
                patch.setattr(store, "load_checkpoint_fields", forbidden_fields)
                projected = await app._runtime_session_store.load_checkpoint_fields(
                    ["bounded-session"], (PENDING_TOOL_APPROVAL_CHECKPOINT_KEY,)
                )
                assert PENDING_TOOL_APPROVAL_CHECKPOINT_KEY in projected["bounded-session"]
                assert (
                    await knowledge_relied_on(app, "bounded-session", approval_request.approval_id)
                    is None
                )
        finally:
            await app.aclose()

    asyncio.run(scenario())

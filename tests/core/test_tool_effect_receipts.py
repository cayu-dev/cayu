from __future__ import annotations

import warnings
from datetime import UTC, datetime, timedelta, timezone

import pytest

from cayu.runtime.tool_effects import (
    TOOL_EFFECT_RECEIPT_MAX_BYTES,
    ToolEffectReceipt,
    copy_tool_effect_receipt,
    tool_effect_receipt_digest,
)


def _receipt(**changes) -> ToolEffectReceipt:
    fields = {
        "receipt_id": "deployment-1",
        "receipt_schema": "deployment",
        "receipt_schema_version": 1,
        "tool_call_id": "call-1",
        "idempotency_key": "key-1",
        "tool_name": "deploy",
        "outcome": "completed",
        "message": "Deployment observed.",
        "observed_at": datetime(2026, 9, 8, tzinfo=UTC),
        "source": "operator",
    }
    return ToolEffectReceipt(**(fields | changes))


def test_receipt_detaches_nested_values_and_canonicalizes_identity() -> None:
    structured = {"deployment": {"version": 2}}
    original = _receipt(structured=structured, resource_versions={"b": "2", "a": "1"})
    copied = copy_tool_effect_receipt(original)
    digest = tool_effect_receipt_digest(original)
    structured["deployment"]["version"] = 3
    assert original.structured == {"deployment": {"version": 2}}
    original.structured["deployment"]["version"] = 4
    assert copied.structured == {"deployment": {"version": 2}}
    assert digest == tool_effect_receipt_digest(copied)
    assert digest != tool_effect_receipt_digest(original)
    reordered = _receipt(structured=copied.structured, resource_versions={"a": "1", "b": "2"})
    assert tool_effect_receipt_digest(reordered) == digest


@pytest.mark.parametrize(
    "changes",
    [
        {"schema_version": True},
        {"schema_version": 2},
        {"receipt_schema_version": True},
        {"tool_call_id": " "},
        {"tool_name": "é" * 129},
        {"message": "é" * (TOOL_EFFECT_RECEIPT_MAX_BYTES // 2 + 1)},
        {"outcome": "not_found"},
        {"source": "model"},
        {"observed_at": datetime(2026, 9, 8)},
        {"structured": {"raw": "x" * TOOL_EFFECT_RECEIPT_MAX_BYTES}},
        {"resource_versions": {str(n): "v" for n in range(33)}},
        {"integrity": {str(n): "v" for n in range(17)}},
        {"headers": {"authorization": "not allowed"}},
        {"artifacts": ["not an object"]},
        {"artifacts": {"id": "not a list"}},
        {"artifacts": [{"raw": "x" * TOOL_EFFECT_RECEIPT_MAX_BYTES}]},
        {"artifacts": [{"invalid": "\ud800"}]},
    ],
)
def test_receipt_rejects_invalid_or_unbounded_material(changes) -> None:
    with pytest.raises(ValueError):
        _receipt(**changes)


def test_observation_has_one_utc_representation() -> None:
    offset = timezone(timedelta(hours=2))
    local = _receipt(observed_at=datetime(2026, 9, 8, 2, tzinfo=offset))
    assert local.observed_at == datetime(2026, 9, 8, tzinfo=UTC)
    assert tool_effect_receipt_digest(local) == tool_effect_receipt_digest(_receipt())


def test_copy_does_not_serialize_or_format_mutated_hostile_values(capsys, caplog) -> None:
    class Hostile:
        def __repr__(self) -> str:
            pytest.fail("Rejected receipt value was formatted.")

        def __str__(self) -> str:
            pytest.fail("Rejected receipt value was formatted.")

    receipt = _receipt()
    unsafe = receipt.model_copy(update={"structured": {"value": Hostile()}})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(ValueError):
            copy_tool_effect_receipt(unsafe)
    assert caught == []
    assert capsys.readouterr() == ("", "")
    assert not caplog.records


def test_user_input_receipt_request_rejects_hostile_review_without_diagnostics(capsys, caplog):
    from cayu.approvals.review import HumanReviewContext, HumanReviewReference
    from cayu.approvals.user_input import UserInputResponse
    from cayu.runtime.tool_effects import ToolEffectReconciliationRequest

    class Hostile:
        def __repr__(self):
            return "private-review-canary"

        def __str__(self):
            return "private-review-canary"

    reference = HumanReviewReference(
        context=HumanReviewContext(recipient="operator", purpose="recovery"),
        policy_version="1",
        content_tag="a" * 64,
    )
    response = UserInputResponse(session_id="session", input_id="input", answer="yes")
    response.review_reference = reference.model_copy(
        update={"context": reference.context.model_copy(update={"recipient": Hostile()})}
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises((ValueError, TypeError)) as raised:
            ToolEffectReconciliationRequest(
                session_id="session",
                session_instance_id="instance",
                tool_round_id="round",
                tool_call_id="call",
                tool_name="deploy",
                idempotency_key="key",
                expected_run_epoch=1,
                expected_revision=1,
                lookup=True,
                user_input_response=response,
            )
    assert "private-review-canary" not in str(raised.value)
    assert caught == []
    assert capsys.readouterr() == ("", "")
    assert not caplog.records


@pytest.mark.parametrize(
    "request_indices,response_indices,valid",
    [
        (None, (), True),
        (None, (0,), True),
        ((), (), True),
        ((), (0,), False),
        ((0,), (), False),
        ((0,), (0,), True),
        ((0,), (1,), False),
        ((0, 1), (1, 0), False),
        ((0, 1), (0,), False),
    ],
)
def test_user_input_receipt_request_requires_consistent_loop_policies(
    request_indices, response_indices, valid
) -> None:
    from cayu.approvals.user_input import UserInputResponse
    from cayu.runtime.loop_policies import LoopPolicy
    from cayu.runtime.tool_effects import ToolEffectReconciliationRequest

    class Policy(LoopPolicy):
        def __eq__(self, other):
            pytest.fail("Loop policies must be compared by object identity.")

    policies = (Policy(), Policy())
    response = UserInputResponse(
        session_id="session",
        input_id="input",
        answer="yes",
        loop_policies=tuple(policies[index] for index in response_indices),
    )
    fields = dict(
        session_id="session",
        session_instance_id="instance",
        tool_round_id="round",
        tool_call_id="call",
        tool_name="deploy",
        idempotency_key="key",
        expected_run_epoch=1,
        expected_revision=1,
        lookup=True,
        user_input_response=response,
        loop_policies=None
        if request_indices is None
        else tuple(policies[index] for index in request_indices),
    )
    if not valid:
        with pytest.raises(ValueError, match="user_input_response.loop_policies"):
            ToolEffectReconciliationRequest(**fields)
        return
    request = ToolEffectReconciliationRequest(**fields)
    assert request.user_input_response is not response
    assert all(
        actual is expected
        for actual, expected in zip(
            request.user_input_response.loop_policies, response.loop_policies, strict=True
        )
    )


def test_mutated_valid_sibling_is_checked_even_when_another_field_is_invalid() -> None:
    unsafe = _receipt().model_copy(update={"schema_version": True, "integrity": {"bad": object()}})
    with pytest.raises(ValueError):
        copy_tool_effect_receipt(unsafe)


@pytest.mark.parametrize(
    "changes",
    [
        {"receipt_id": "deployment-2"},
        {"receipt_schema": "another-schema"},
        {"receipt_schema_version": 2},
        {"tool_call_id": "call-2"},
        {"idempotency_key": "key-2"},
        {"tool_name": "another-tool"},
        {"external_system": "another-system"},
        {"outcome": "failed"},
        {"message": "Different evidence."},
        {"structured": {"version": 2}},
        {"resource_versions": {"resource": "2"}},
        {"observed_at": datetime(2026, 9, 9, tzinfo=UTC)},
        {"source": "adapter"},
        {"integrity": {"signature": "different"}},
        {"artifacts": [{"artifact_id": "different"}]},
    ],
)
def test_every_receipt_field_participates_in_content_identity(changes) -> None:
    assert tool_effect_receipt_digest(_receipt(**changes)) != tool_effect_receipt_digest(_receipt())


def test_individually_bounded_fields_cannot_exceed_total_envelope_bound() -> None:
    with pytest.raises(ValueError):
        _receipt(
            structured={"value": "x" * (TOOL_EFFECT_RECEIPT_MAX_BYTES - 32 * 1024)},
            resource_versions={str(n): "v" * 1024 for n in range(32)},
            integrity={str(n): "v" * 1024 for n in range(16)},
        )


def test_attachment_copy_and_existing_receipt_digest_compatibility() -> None:
    from hashlib import sha256

    from cayu._validation import canonical_bounded_durable_json_bytes

    receipt = _receipt()
    old_fields = receipt.model_dump(mode="python", exclude={"artifacts"})
    old_fields["observed_at"] = receipt.observed_at.isoformat()
    old_bytes = canonical_bounded_durable_json_bytes(
        old_fields,
        "tool_effect_receipt",
        max_bytes=96 * 1024,
        max_nodes=8192,
        max_nesting=34,
    )
    assert tool_effect_receipt_digest(receipt) == sha256(old_bytes).hexdigest()
    artifacts = [{"artifact_id": "original", "metadata": {"label": "screen"}}]
    receipt = _receipt(message="", artifacts=artifacts)
    copied = copy_tool_effect_receipt(receipt)
    artifacts[0]["metadata"]["label"] = "changed"
    receipt.artifacts[0]["metadata"]["label"] = "mutated"
    assert copied.artifacts[0]["metadata"]["label"] == "screen"
    assert copied.message == ""
    with pytest.raises(ValueError):
        copy_tool_effect_receipt(receipt.model_copy(update={"artifacts": [object()]}))


def test_existing_request_digest_compatibility_and_attachment_binding() -> None:
    from cayu.runtime._tool_effect_reconciliation import (
        _reconciliation_digest,
        reconciliation_request_digest,
    )
    from cayu.runtime.tool_effects import ToolEffectReconciliationRequest

    request = ToolEffectReconciliationRequest(
        session_id="session",
        session_instance_id="instance",
        tool_round_id="round",
        tool_call_id="call-1",
        tool_name="deploy",
        idempotency_key="key-1",
        expected_run_epoch=1,
        expected_revision=2,
        receipt=_receipt(),
    )
    legacy = request.model_dump(mode="json")
    legacy["receipt"].pop("artifacts")
    assert reconciliation_request_digest(request) == _reconciliation_digest(legacy)
    changed = request.model_copy(update={"receipt": _receipt(artifacts=[{"id": "image"}])})
    assert reconciliation_request_digest(changed) != reconciliation_request_digest(request)


def test_receipt_holds_ordinary_output_a_live_tool_result_publishes() -> None:
    from cayu.runtime._tool_effect_reconciliation import reconciliation_request_digest
    from cayu.runtime._tool_effect_state import _digest
    from cayu.runtime.tool_effects import ToolEffectReconciliationRequest
    from cayu.tools.base import ToolResult

    message = "deployment log line\n" * 1024
    structured = {"rows": [{"id": index, "value": "x" * 64} for index in range(1024)]}
    artifacts = [{"artifact_id": f"artifact-{index}", "label": "y" * 64} for index in range(1024)]
    live = ToolResult(content=message, structured=structured, artifacts=artifacts)

    receipt = _receipt(message=message, structured=structured, artifacts=artifacts)
    reconciled = ToolResult(
        content=receipt.message, structured=receipt.structured, artifacts=receipt.artifacts
    )
    assert reconciled.model_dump(mode="json") == live.model_dump(mode="json")
    request = ToolEffectReconciliationRequest(
        session_id="session",
        session_instance_id="instance",
        tool_round_id="round",
        tool_call_id="call-1",
        tool_name="deploy",
        idempotency_key="key-1",
        expected_run_epoch=1,
        expected_revision=2,
        receipt=receipt,
    )
    assert len(reconciliation_request_digest(request)) == 64
    assert len(_digest({"terminal": {"receipt": receipt.model_dump(mode="json")}})) == 64


def test_receipt_envelope_fits_its_reconciled_terminal_event() -> None:
    from cayu._validation import DURABLE_EVENT_LIMITS

    assert DURABLE_EVENT_LIMITS.max_bytes > TOOL_EFFECT_RECEIPT_MAX_BYTES
    with pytest.raises(ValueError, match="byte limit"):
        _receipt(message="x" * (TOOL_EFFECT_RECEIPT_MAX_BYTES + 1))

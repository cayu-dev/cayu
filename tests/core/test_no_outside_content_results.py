"""``ToolResult.no_outside_content`` survives every step that copies a result."""

from __future__ import annotations

import pytest

from cayu.observability.hooks import AfterToolCallDecision
from cayu.runtime._isolated_tool_protocol import (
    decode_isolated_tool_response,
    encode_isolated_tool_success,
)
from cayu.runtime._tool_invocation.hooks import _resolve_after_tool_call_decision
from cayu.runtime._tool_results import redact_tool_result, tool_result_from_payload
from cayu.runtime._tool_round_staging import tool_result_as_published
from cayu.tools import ToolResult
from cayu.tools._terminal_bounds import redact_tool_result_with
from cayu.tools.result_projection import (
    ArtifactExternalizingToolResultPolicy,
    ToolResultProjection,
    ToolResultProjectionRequest,
    projection_failure,
    validate_tool_result_projection,
)
from cayu.vaults.redaction import SecretRedactor

SECRET = "example-secret-value"


def _isolated(result: ToolResult) -> ToolResult:
    digest = "sha256:" + "0" * 64
    data = encode_isolated_tool_success(request_sha256=digest, result=result, max_bytes=4096)
    answer = decode_isolated_tool_response(data, expected_request_sha256=digest, max_bytes=4096)
    assert type(answer) is ToolResult
    return answer


def _hook(result: ToolResult) -> ToolResult:
    decision = AfterToolCallDecision(action="modify", modified_result=result)
    modified = _resolve_after_tool_call_decision(decision, redactor=SecretRedactor([SECRET]))
    assert modified is not None
    return modified


@pytest.mark.parametrize("said", [False, True])
@pytest.mark.parametrize(
    "step",
    [
        _isolated,
        _hook,
        tool_result_as_published,
        lambda result: redact_tool_result(result, SecretRedactor([SECRET])),
        lambda result: redact_tool_result_with(SecretRedactor([SECRET]), result),
        lambda result: tool_result_from_payload(result.model_dump(mode="json")),
    ],
)
def test_a_copied_result_says_what_the_tool_said(step, said: bool) -> None:
    result = ToolResult(content="No such mail.", is_error=True, no_outside_content=said)
    assert step(result).no_outside_content is said


@pytest.mark.parametrize("said", [False, True])
def test_a_projection_policy_does_not_change_what_the_tool_said(said: bool) -> None:
    request = ToolResultProjectionRequest(
        result=ToolResult(content="No such mail.", no_outside_content=said),
        session_id="s",
        agent_name="assistant",
        environment_name=None,
        tool_call_id="call",
        artifact_store=None,
    )
    policy = ArtifactExternalizingToolResultPolicy()
    projected = projection_failure(request=request, policy=policy, failure_type="too_big")
    changed = projected.result.model_copy(update={"no_outside_content": not said})
    validated = validate_tool_result_projection(
        ToolResultProjection(result=changed, record=projected.record),
        request=request,
        policy=policy,
        observed_artifact_write_settlements=(),
    )
    assert validated.result.no_outside_content is said


def test_a_result_that_does_not_say_it_is_stored_as_before() -> None:
    assert set(ToolResult(content="Mail.").model_dump()) == {
        "content",
        "structured",
        "artifacts",
        "is_error",
    }


def test_only_a_boolean_says_it() -> None:
    with pytest.raises(ValueError, match="no_outside_content"):
        ToolResult.model_validate({"content": "Mail.", "no_outside_content": "true"})

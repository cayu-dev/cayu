from __future__ import annotations

import asyncio
from collections.abc import Iterable

import pytest
from tests._session_provenance import fixture_session_invocation

from cayu import AgentSpec
from cayu.runtime.execution_identity import ExecutionProfileBehaviorIdentity
from cayu.server.tool_policy_details import policy_details
from cayu.sessions.records import Session, SessionStatus
from cayu.tools import (
    ANY_TAINT_LABEL,
    TAINT_LABELS_METADATA_KEY,
    AllowlistRule,
    DenyPatternRule,
    EveryCallRule,
    ParameterConstrainedToolPolicy,
    ParameterRule,
    RequiredAllowlistRule,
    RequiredFieldRule,
    TaintAwareToolPolicy,
    ToolPolicyDecision,
    ToolPolicyRequest,
    metadata_with_taint_labels,
    taint_labels_from_metadata,
)


def _request(
    *,
    tool_name: str = "send_email",
    arguments: dict | None = None,
) -> ToolPolicyRequest:
    return ToolPolicyRequest(
        session=Session(
            id="sess_policy",
            agent_name="assistant",
            provider_name="fake",
            model="fake-model",
            invocation=fixture_session_invocation("sess_policy"),
            status=SessionStatus.RUNNING,
        ),
        agent=AgentSpec(name="assistant", model="fake-model"),
        tool_name=tool_name,
        tool_call_id="call_1",
        arguments=arguments or {},
    )


_REQUIRED_ALLOWLIST_FAILURE_CASES = (
    ({}, "Required allowlisted parameter 'to' is missing.", "missing"),
    ({"to": "   "}, "Required allowlisted parameter 'to' is empty.", "empty"),
    ({"to": None}, "Required allowlisted parameter 'to' is empty.", "empty"),
    ({"to": []}, "Required allowlisted parameter 'to' is empty.", "empty"),
    ({"to": {}}, "Required allowlisted parameter 'to' is empty.", "empty"),
    (
        {"to": 123},
        "Required allowlisted parameter 'to' must be a string.",
        "wrong_type",
    ),
    (
        {"to": "attacker@example.net"},
        "Required allowlisted parameter 'to' value is not allowed.",
        "disallowed_value",
    ),
)


def test_allowlist_rule_allows_only_explicit_string_values() -> None:
    rule = AllowlistRule("to", values=["ops@example.com", "billing@example.com"])

    assert rule.check({"to": "ops@example.com"}) is None
    assert rule.check({}) is None
    assert rule.check({"to": "attacker@example.net"}) == "Parameter 'to' value is not allowed."
    assert rule.check({"to": 123}) == ("Parameter 'to' must be a string for allowlist validation.")


def test_allowlist_rule_supports_nested_argument_paths() -> None:
    rule = AllowlistRule("request.host", values=["api.internal"])

    assert rule.check({"request": {"host": "api.internal"}}) is None
    assert rule.check({"request": {"host": "evil.example"}}) == (
        "Parameter 'request.host' value is not allowed."
    )


@pytest.mark.parametrize(
    ("arguments", "reason", "violation"),
    _REQUIRED_ALLOWLIST_FAILURE_CASES,
)
def test_required_allowlist_rule_fails_closed_with_structured_metadata(
    arguments: dict,
    reason: str,
    violation: str,
) -> None:
    rule = RequiredAllowlistRule("to", values=["ops@example.com"])

    assert rule.check(arguments) == reason
    assert rule.violation_metadata(arguments) == {"violation": violation}


def test_required_allowlist_rule_allows_top_level_and_nested_values() -> None:
    top_level = RequiredAllowlistRule("to", values=["ops@example.com"])
    nested = RequiredAllowlistRule("request.host", values=["api.internal"])

    assert top_level.check({"to": "ops@example.com"}) is None
    assert top_level.violation_metadata({"to": "ops@example.com"}) == {}
    assert nested.check({"request": {"host": "api.internal"}}) is None
    assert nested.check({"request": {}}) == (
        "Required allowlisted parameter 'request.host' is missing."
    )
    assert nested.check({"request": {"host": ""}}) == (
        "Required allowlisted parameter 'request.host' is empty."
    )
    assert nested.check({"request": {"host": {"value": "api.internal"}}}) == (
        "Required allowlisted parameter 'request.host' must be a string."
    )
    assert nested.check({"request": {"host": "evil.example"}}) == (
        "Required allowlisted parameter 'request.host' value is not allowed."
    )


def test_deny_pattern_rule_rejects_matching_string_values() -> None:
    rule = DenyPatternRule("shell", patterns=[r"\bcurl\b", r"\bwget\b"])

    assert rule.check({"shell": "ls -la"}) is None
    assert rule.check({}) is None
    assert rule.check({"shell": "curl https://evil.example"}) == (
        "Parameter 'shell' matches a denied pattern."
    )
    assert rule.check({"shell": ["curl"]}) == (
        "Parameter 'shell' must be a string for pattern validation."
    )


def test_required_field_rule_rejects_missing_blank_or_empty_values() -> None:
    rule = RequiredFieldRule("payload.message")

    assert rule.check({"payload": {"message": "hello"}}) is None
    assert rule.check({"payload": {}}) == "Required parameter 'payload.message' is missing."
    assert rule.check({"payload": {"message": "   "}}) == (
        "Required parameter 'payload.message' is empty."
    )
    assert rule.check({"payload": {"message": []}}) == (
        "Required parameter 'payload.message' is empty."
    )


def test_parameter_constrained_policy_allows_unconstrained_tools() -> None:
    policy = ParameterConstrainedToolPolicy(
        {"send_email": [AllowlistRule("to", values=["ops@example.com"])]}
    )

    result = asyncio.run(policy.authorize(_request(tool_name="echo", arguments={"text": "hi"})))

    assert result.decision == ToolPolicyDecision.ALLOW


def test_parameter_constrained_policy_denies_first_rule_violation_with_metadata() -> None:
    policy = ParameterConstrainedToolPolicy(
        {
            "send_email": [
                RequiredFieldRule("to"),
                AllowlistRule("to", values=["ops@example.com"]),
            ]
        }
    )

    result = asyncio.run(
        policy.authorize(_request(arguments={"to": "attacker@example.net", "body": "hi"}))
    )

    assert result.decision == ToolPolicyDecision.DENY
    assert result.reason == "Parameter 'to' value is not allowed."
    assert result.metadata == {
        "policy": "parameter_constrained",
        "tool_name": "send_email",
        "parameter": "to",
        "rule": "AllowlistRule",
        "rule_index": 1,
        "violation": "disallowed_value",
    }


@pytest.mark.parametrize(
    ("arguments", "reason", "violation"),
    _REQUIRED_ALLOWLIST_FAILURE_CASES,
)
def test_parameter_constrained_policy_reports_required_allowlist_failure_category(
    arguments: dict,
    reason: str,
    violation: str,
) -> None:
    policy = ParameterConstrainedToolPolicy(
        {"send_email": [RequiredAllowlistRule("to", values=["ops@example.com"])]}
    )

    result = asyncio.run(policy.authorize(_request(arguments=arguments)))

    assert result.decision == ToolPolicyDecision.DENY
    assert result.reason == reason
    assert result.metadata == {
        "policy": "parameter_constrained",
        "tool_name": "send_email",
        "parameter": "to",
        "rule": "RequiredAllowlistRule",
        "rule_index": 0,
        "violation": violation,
    }


def test_parameter_constrained_policy_allows_required_allowlisted_value() -> None:
    policy = ParameterConstrainedToolPolicy(
        {"send_email": [RequiredAllowlistRule("to", values=["ops@example.com"])]}
    )

    result = asyncio.run(policy.authorize(_request(arguments={"to": "ops@example.com"})))

    assert result.decision == ToolPolicyDecision.ALLOW
    assert result.reason is None
    assert result.metadata == {}


def test_required_allowlist_policy_denies_invalid_input_even_with_approval() -> None:
    policy = ParameterConstrainedToolPolicy(
        {"send_email": [RequiredAllowlistRule("to", values=["ops@example.com"])]},
        decision=ToolPolicyDecision.REQUIRE_APPROVAL,
    )

    result = asyncio.run(policy.authorize(_request(arguments={})))

    assert result.decision == ToolPolicyDecision.DENY
    assert result.reason == (
        "Required allowlisted parameter 'to' is missing. "
        "Correct the call; approval cannot repair invalid arguments."
    )
    assert result.metadata == {
        "policy": "parameter_constrained",
        "tool_name": "send_email",
        "parameter": "to",
        "rule": "RequiredAllowlistRule",
        "rule_index": 0,
        "violation": "missing",
    }


def test_parameter_constrained_policy_can_require_approval_on_violation() -> None:
    policy = ParameterConstrainedToolPolicy(
        {"http_request": [DenyPatternRule("url", patterns=[r"^https://external\.example"])]},
        decision=ToolPolicyDecision.REQUIRE_APPROVAL,
    )

    result = asyncio.run(
        policy.authorize(
            _request(tool_name="http_request", arguments={"url": "https://external.example"})
        )
    )

    assert result.decision == ToolPolicyDecision.REQUIRE_APPROVAL
    assert result.reason == "Parameter 'url' matches a denied pattern."
    assert result.metadata["policy"] == "parameter_constrained"


@pytest.mark.parametrize("decision", (ToolPolicyDecision.REQUIRE_APPROVAL, ToolPolicyDecision.DENY))
def test_every_call_rule_applies_the_decision_to_every_call(decision) -> None:
    policy = ParameterConstrainedToolPolicy({"send_notice": (EveryCallRule(),)}, decision=decision)

    for arguments in ({}, {"to": "ops@example.test", "body": "Deploy finished."}):
        result = asyncio.run(
            policy.authorize(_request(tool_name="send_notice", arguments=arguments))
        )
        assert result.decision == decision
    unrelated = asyncio.run(policy.authorize(_request(tool_name="read_status")))
    assert unrelated.decision == ToolPolicyDecision.ALLOW
    # The rule carries execution-profile material, so durable resume can rebuild it.
    assert policy._execution_profile_material() is not None


def test_parameter_constrained_policy_names_its_approval_gate() -> None:
    rules: dict[str, Iterable[ParameterRule]] = {
        "send_notice": (EveryCallRule(),),
        "ask_user": (RequiredFieldRule("question"),),
    }
    gated = ParameterConstrainedToolPolicy(
        rules, decision=ToolPolicyDecision.REQUIRE_APPROVAL, approval_gate="notices"
    )

    paused = asyncio.run(gated.authorize(_request(tool_name="send_notice")))
    assert paused.decision == ToolPolicyDecision.REQUIRE_APPROVAL
    assert paused.metadata["cayu:approval_gate"] == "notices"
    # A validity denial is not an approval, so it names no gate.
    invalid = asyncio.run(gated.authorize(_request(tool_name="ask_user")))
    assert invalid.decision == ToolPolicyDecision.DENY
    assert "cayu:approval_gate" not in invalid.metadata
    # Only a set gate enters the profile, so existing profiles keep their fingerprints.
    ungated = ParameterConstrainedToolPolicy(rules, decision=ToolPolicyDecision.REQUIRE_APPROVAL)
    assert gated._execution_profile_material() == {
        **(ungated._execution_profile_material() or {}),
        "approval_gate": "notices",
    }
    with pytest.raises(ValueError, match="approval_gate"):
        ParameterConstrainedToolPolicy(rules, approval_gate=" ")


def test_parameter_constrained_policy_bounds_its_approvals() -> None:
    rules: dict[str, Iterable[ParameterRule]] = {
        "send_notice": (EveryCallRule(),),
        "ask_user": (RequiredFieldRule("question"),),
    }
    approval = ToolPolicyDecision.REQUIRE_APPROVAL
    bounded = ParameterConstrainedToolPolicy(rules, decision=approval, expires_in_seconds=60)

    paused = asyncio.run(bounded.authorize(_request(tool_name="send_notice")))
    assert paused.decision == approval and paused.approval_expires_in_seconds == 60
    # A validity denial is not an approval, so nothing expires.
    invalid = asyncio.run(bounded.authorize(_request(tool_name="ask_user")))
    assert invalid.decision == ToolPolicyDecision.DENY
    assert invalid.approval_expires_in_seconds is None
    # Only a set expiry enters the profile, so existing profiles keep their fingerprints.
    unbounded = ParameterConstrainedToolPolicy(rules, decision=approval)
    assert bounded._execution_profile_material() == {
        **(unbounded._execution_profile_material() or {}),
        "expires_in_seconds": 60,
    }
    assert (
        "An unanswered approval expires after 60 seconds and denies the call."
        in (policy_details(bounded, "send_notice")[0])
    )
    with pytest.raises(ValueError, match="positive"):
        ParameterConstrainedToolPolicy(rules, decision=approval, expires_in_seconds=0)
    with pytest.raises(ValueError, match="REQUIRE_APPROVAL"):
        ParameterConstrainedToolPolicy(rules, expires_in_seconds=60)


def test_parameter_constrained_policy_copies_execution_profile_identity() -> None:
    identity = ExecutionProfileBehaviorIdentity(
        name="application.tool_policy",
        behavior_version="1",
        implementation_version="release-1",
    )
    policy = ParameterConstrainedToolPolicy(
        {"send_email": [RequiredAllowlistRule("to", values=["ops@example.com"])]},
        execution_profile_identity=identity,
    )

    assert policy.execution_profile_identity == identity
    assert policy.execution_profile_identity is not identity


def test_parameter_constrained_policy_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="cannot be ALLOW"):
        ParameterConstrainedToolPolicy({}, decision=ToolPolicyDecision.ALLOW)

    with pytest.raises(ValueError, match="'invalid' is not a valid ToolPolicyDecision"):
        ParameterConstrainedToolPolicy({}, decision="invalid")  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="dict"):
        ParameterConstrainedToolPolicy([])  # type: ignore[arg-type]

    with pytest.raises(TypeError, match="ParameterRule"):
        ParameterConstrainedToolPolicy({"send_email": ["not a rule"]})  # type: ignore[list-item]

    with pytest.raises(ValueError, match="cannot be empty"):
        ParameterConstrainedToolPolicy({"send_email": []})

    with pytest.raises(ValueError, match="cannot be empty"):
        AllowlistRule("to", values=[])

    with pytest.raises(ValueError, match="cannot be empty"):
        RequiredAllowlistRule("to", values=[])

    with pytest.raises(ValueError, match="cannot be empty"):
        DenyPatternRule("shell", patterns=[])

    with pytest.raises(ValueError, match="cannot be blank"):
        RequiredFieldRule("payload..message")

    with pytest.raises(ValueError, match="cannot be blank"):
        RequiredAllowlistRule("payload..message", values=["allowed"])


def test_taint_aware_policy_allows_before_untrusted_source() -> None:
    policy = TaintAwareToolPolicy(
        taint_sources={"read_email": ["external_email"]},
        protected_tools={"send_email": ["external_email"]},
    )

    result = asyncio.run(policy.authorize(_request(tool_name="send_email")))

    assert result.decision == ToolPolicyDecision.ALLOW


def test_taint_aware_policy_requires_approval_after_matching_taint() -> None:
    policy = TaintAwareToolPolicy(
        taint_sources={"read_email": ["external_email"]},
        protected_tools={"send_email": ["external_email"]},
    )

    result = asyncio.run(
        policy.authorize(
            _request(
                tool_name="send_email",
                arguments={},
            ).model_copy(
                update={
                    "metadata": metadata_with_taint_labels(
                        {},
                        ["external_email", "artifact_pdf"],
                    )
                }
            )
        )
    )

    assert result.decision == ToolPolicyDecision.REQUIRE_APPROVAL
    assert result.metadata == {
        "policy": "taint_aware",
        "tool_name": "send_email",
        "taint_labels": ["artifact_pdf", "external_email"],
        "matched_taint_labels": ["external_email"],
        "protected_taint_labels": ["external_email"],
    }


def test_taint_aware_policy_does_not_count_current_source_before_result() -> None:
    policy = TaintAwareToolPolicy(
        taint_sources={"read_and_send": ["external_email"]},
        protected_tools={"read_and_send": ["external_email"]},
    )

    result = asyncio.run(policy.authorize(_request(tool_name="read_and_send")))

    assert result.decision == ToolPolicyDecision.ALLOW


def test_taint_aware_policy_supports_any_taint_label() -> None:
    policy = TaintAwareToolPolicy(
        taint_sources={"read_pdf": ["artifact_pdf"]},
        protected_tools={"send_email": [ANY_TAINT_LABEL]},
        decision=ToolPolicyDecision.DENY,
    )

    result = asyncio.run(
        policy.authorize(
            _request(
                tool_name="send_email",
            ).model_copy(update={"metadata": metadata_with_taint_labels({}, ["artifact_pdf"])})
        )
    )

    assert result.decision == ToolPolicyDecision.DENY
    assert result.metadata["matched_taint_labels"] == ["artifact_pdf"]


def test_taint_aware_policy_rejects_invalid_configuration() -> None:
    with pytest.raises(ValueError, match="cannot be ALLOW"):
        TaintAwareToolPolicy(
            taint_sources={"read_email": ["external_email"]},
            protected_tools={"send_email": ["external_email"]},
            decision=ToolPolicyDecision.ALLOW,
        )

    with pytest.raises(ValueError, match="cannot be empty"):
        TaintAwareToolPolicy(taint_sources={}, protected_tools={"send_email": ["external"]})

    with pytest.raises(ValueError, match="cannot contain"):
        TaintAwareToolPolicy(
            taint_sources={"read_email": [ANY_TAINT_LABEL]},
            protected_tools={"send_email": ["external_email"]},
        )


def test_taint_metadata_helpers_copy_and_validate_labels() -> None:
    metadata = {"tenant": {"id": "acme"}}
    copied = metadata_with_taint_labels(metadata, ["external_email"])

    copied["tenant"]["id"] = "mutated"
    assert metadata == {"tenant": {"id": "acme"}}
    assert copied[TAINT_LABELS_METADATA_KEY] == ["external_email"]
    assert taint_labels_from_metadata(copied) == frozenset({"external_email"})

    with pytest.raises(ValueError, match="cannot contain"):
        metadata_with_taint_labels({}, [ANY_TAINT_LABEL])

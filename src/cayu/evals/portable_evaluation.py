from __future__ import annotations

from collections.abc import Sequence
from contextlib import suppress
from decimal import Decimal
from typing import cast

from cayu._validation import DurableValueError
from cayu.evals._structured_output_fields import (
    EVAL_STRUCTURED_OUTPUT_FIELD_MATCH_MAX_CHARS,
    StructuredOutputFieldOutcome,
    compare_structured_output_field,
    copy_observed_field_value,
    json_pointer_tokens,
    resolve_json_pointer,
)
from cayu.evals.corpus import (
    ApplicationEvaluatorAssertionSpec,
    ArtifactAssertionSpec,
    AssertionSpec,
    ChildStatusAssertionSpec,
    FinalOutputContainsAssertionSpec,
    FinalOutputEqualsAssertionSpec,
    MaxEstimatedCostAssertionSpec,
    MaxModelStepsAssertionSpec,
    MaxToolCallsAssertionSpec,
    MaxTotalTokensAssertionSpec,
    MemoryAttributionAssertionSpec,
    ModelJudgeAssertionSpec,
    ProcessEventAssertionSpec,
    ProcessEventsInOrderAssertionSpec,
    RootStatusAssertionSpec,
    StructuredModelJudgeAssertionSpec,
    StructuredOutputFieldAssertionSpec,
    ToolArgumentNumericAssertionSpec,
    ToolArgumentsContainAssertionSpec,
    ToolCalledAssertionSpec,
    ToolResultContainsAssertionSpec,
    ToolsCalledInOrderAssertionSpec,
    UsageRecordedAssertionSpec,
    WorkspaceFileAssertionSpec,
    _validated_assertion_spec,
    assertion_spec_revision,
)
from cayu.evals.evidence import (
    ArtifactStructuralEvidenceV1,
    ArtifactTextEvidenceState,
    AssertionCostEvidenceV1,
    AssertionEvidenceView,
    EvidenceState,
    ToolCallEvidenceState,
    WorkspaceStructuralEvidenceV1,
    _canonical_decimal,
)
from cayu.evals.json_subset import JsonSubsetOutcome, compare_json_subset, compare_numeric_argument
from cayu.evals.memory_attribution import (
    EvalMemoryAttributionEvidenceV1,
    EvalMemoryEvidenceCompleteness,
    eval_memory_attribution_counts,
    eval_memory_attribution_limitations,
)
from cayu.evals.models import EvalAssertionResult, EvalOutcome


def _result(
    name: str,
    outcome: EvalOutcome,
    message: str,
    *,
    metadata: dict | None = None,
) -> EvalAssertionResult:
    return EvalAssertionResult(
        name=name,
        outcome=outcome,
        score=1.0 if outcome is EvalOutcome.PASSED else 0.0,
        message=message,
        metadata={} if metadata is None else metadata,
    )


def _unavailable(
    name: str,
    evidence_area: str,
    state: EvidenceState | ToolCallEvidenceState | ArtifactTextEvidenceState,
) -> EvalAssertionResult:
    message = (
        "Usage evidence is unavailable because no usage summary was recorded."
        if evidence_area == "usage" and state == "unavailable"
        else f"{evidence_area} evidence is {state.replace('_', ' ')}."
    )
    return EvalAssertionResult(
        name=name,
        outcome=EvalOutcome.UNAVAILABLE,
        message=message,
        metadata={"evidence_area": evidence_area, "evidence_state": state},
    )


def _evaluate_root_status(
    *,
    name: str,
    expected: str,
    actual: str | None,
) -> EvalAssertionResult:
    if actual is None:
        return _unavailable(name, "root status", "unavailable")
    outcome = EvalOutcome.PASSED if actual == expected else EvalOutcome.FAILED
    return _result(
        name,
        outcome,
        (
            f"Root status matched {expected}."
            if outcome is EvalOutcome.PASSED
            else f"Expected root status {expected}, got {actual}."
        ),
        metadata={"expected": expected, "actual": actual},
    )


def _evaluate_child_status(
    *,
    name: str,
    expected: str,
    statuses: Sequence[str],
    state: EvidenceState,
    minimum: int,
    maximum: int | None,
) -> EvalAssertionResult:
    if state != "complete":
        return _unavailable(name, "child status", state)
    count = sum(status == expected for status in statuses)
    within_range = count >= minimum and (maximum is None or count <= maximum)
    return _result(
        name,
        EvalOutcome.PASSED if within_range else EvalOutcome.FAILED,
        (
            f"Observed {count} direct child session(s) with status {expected}."
            if within_range
            else f"Child status count {count} is outside the required range."
        ),
        metadata={
            "expected": expected,
            "count": count,
            "minimum": minimum,
            "maximum": maximum,
        },
    )


def _evaluate_final_output(
    *,
    name: str,
    expected: str,
    actual: str,
    state: EvidenceState,
    contains: bool,
    json_comparison: bool = False,
) -> EvalAssertionResult:
    if state != "complete":
        return _unavailable(name, "final output", state)
    if json_comparison:
        from cayu.evals.json_output import json_outputs_equal

        try:
            matched = json_outputs_equal(expected, actual)
        except ValueError:
            matched = False
        return _result(
            name,
            EvalOutcome.PASSED if matched else EvalOutcome.FAILED,
            "Final output matched the expected JSON value."
            if matched
            else "Final output did not match the expected JSON value.",
            metadata={"matched": matched},
        )
    matched = expected in actual if contains else expected == actual
    comparison = "contained" if contains else "equaled"
    return _result(
        name,
        EvalOutcome.PASSED if matched else EvalOutcome.FAILED,
        (
            f"Final output {comparison} the expected text."
            if matched
            else f"Final output did not {comparison.removesuffix('ed')} the expected text."
        ),
        metadata={"matched": matched},
    )


_STRUCTURED_OUTPUT_FIELD_COMPARISONS = {
    "equals": ("equaled the expected value", "did not equal the expected value"),
    "in": ("was one of the expected values", "was not one of the expected values"),
    "exists": ("exists", "does not exist"),
    "matches": ("matched the pattern", "did not match the pattern"),
    "gt": ("was greater than {value}", "was not greater than {value}"),
    "gte": ("was at least {value}", "was less than {value}"),
    "lt": ("was less than {value}", "was not less than {value}"),
    "lte": ("was at most {value}", "was greater than {value}"),
}


def _evaluate_structured_output_field(
    *,
    spec: StructuredOutputFieldAssertionSpec,
    evidence: AssertionEvidenceView,
) -> EvalAssertionResult:
    field = f"Structured output field {spec.pointer}" if spec.pointer else "Structured output"
    metadata: dict[str, object] = {"pointer": spec.pointer, "operator": spec.operator}

    def unavailable(observation_state: str, message: str) -> EvalAssertionResult:
        return EvalAssertionResult(
            name=spec.id,
            outcome=EvalOutcome.UNAVAILABLE,
            message=message,
            metadata={
                **metadata,
                "evidence_area": "structured output",
                "observation_state": observation_state,
            },
        )

    state = evidence.structured_output_state
    if state == "not_validated":
        return unavailable(
            state,
            "Structured output evidence is unavailable because no structured output was validated.",
        )
    if state != "complete":
        return unavailable(state, f"Structured output evidence is {state.replace('_', ' ')}.")
    resolution, observed = resolve_json_pointer(
        evidence.structured_output,
        json_pointer_tokens(spec.pointer, "pointer"),
    )
    if resolution == "redacted":
        return unavailable("redacted", f"{field} is hidden by redaction.")
    if resolution == "unresolved":
        return _result(
            spec.id,
            EvalOutcome.FAILED,
            f"{field} does not exist.",
            metadata={**metadata, "observation_state": "unresolved", "matched": False},
        )
    comparison = compare_structured_output_field(spec.operator, spec.value, observed)
    if comparison is StructuredOutputFieldOutcome.REDACTED:
        return unavailable("redacted", f"{field} is hidden by redaction.")
    if comparison is StructuredOutputFieldOutcome.LIMIT_EXCEEDED:
        return unavailable(
            "limit_exceeded",
            f"{field} exceeds the {EVAL_STRUCTURED_OUTPUT_FIELD_MATCH_MAX_CHARS}-character "
            "pattern-matching limit.",
        )
    matched = comparison is StructuredOutputFieldOutcome.MATCHED
    passed_text, failed_text = _STRUCTURED_OUTPUT_FIELD_COMPARISONS[spec.operator]
    description = (passed_text if matched else failed_text).format(value=spec.value)
    metadata.update(observation_state="available", matched=matched)
    # A larger value was still compared; only its publication is withheld.
    with suppress(DurableValueError):
        metadata["observed"] = copy_observed_field_value(observed, "observed")
    return _result(
        spec.id,
        EvalOutcome.PASSED if matched else EvalOutcome.FAILED,
        f"{field} {description}.",
        metadata=metadata,
    )


def _evaluate_tool_called(
    *,
    name: str,
    tool_name: str,
    started_tool_names: Sequence[str],
    state: EvidenceState,
    minimum: int,
    maximum: int | None,
) -> EvalAssertionResult:
    if state != "complete":
        return _unavailable(name, "tool", state)
    count = sum(actual == tool_name for actual in started_tool_names)
    within_range = count >= minimum and (maximum is None or count <= maximum)
    return _result(
        name,
        EvalOutcome.PASSED if within_range else EvalOutcome.FAILED,
        (
            f"Observed tool {tool_name} {count} time(s)."
            if within_range
            else f"Tool {tool_name} count {count} is outside the required range."
        ),
        metadata={
            "tool_name": tool_name,
            "count": count,
            "minimum": minimum,
            "maximum": maximum,
        },
    )


def _evaluate_tool_value(
    spec: ToolArgumentsContainAssertionSpec
    | ToolResultContainsAssertionSpec
    | ToolArgumentNumericAssertionSpec,
    evidence: AssertionEvidenceView,
) -> EvalAssertionResult:
    name, tool_name, occurrence = spec.id, spec.tool_name, spec.occurrence
    area = "result" if isinstance(spec, ToolResultContainsAssertionSpec) else "arguments"
    state = evidence.tool_call_evidence_state
    tool_calls = evidence.tool_calls
    call = next(
        (
            item
            for item in tool_calls
            if item.tool_name == tool_name and item.occurrence == occurrence
        ),
        None,
    )
    if call is None:
        if state != "complete":
            result = _unavailable(name, "tool call", state)
            return result.model_copy(
                update={
                    "metadata": {
                        **result.metadata,
                        "tool_name": tool_name,
                        "occurrence": occurrence,
                        "observation_state": state,
                    }
                }
            )
        return _result(
            name,
            EvalOutcome.FAILED,
            f"Tool {tool_name} occurrence {occurrence} did not start.",
            metadata={
                "tool_name": tool_name,
                "occurrence": occurrence,
                "observation_state": "absent",
                "matched": False,
            },
        )
    value_evidence = call.arguments if area == "arguments" else call.result
    base_metadata = {
        "tool_name": tool_name,
        "occurrence": occurrence,
        "invocation_index": call.invocation_index,
        "invocation_revision": call.invocation_revision,
        "observation_state": value_evidence.state,
    }
    if value_evidence.state != "available" or value_evidence.value is None:
        return EvalAssertionResult(
            name=name,
            outcome=EvalOutcome.UNAVAILABLE,
            message=f"Tool {area} evidence is {value_evidence.state.replace('_', ' ')}.",
            metadata={
                "evidence_area": f"tool {area}",
                "evidence_state": value_evidence.state,
                **base_metadata,
            },
        )
    if isinstance(spec, ToolArgumentNumericAssertionSpec):
        comparison = compare_numeric_argument(
            value_evidence.value.get(spec.argument),
            value=spec.value,
            tolerance=spec.tolerance,
            unit=spec.unit,
        )
    else:
        comparison = compare_json_subset(spec.expected_subset, value_evidence.value)
    if comparison is JsonSubsetOutcome.REDACTED:
        return EvalAssertionResult(
            name=name,
            outcome=EvalOutcome.UNAVAILABLE,
            message=f"Tool {area} evidence is redacted on an expected path.",
            metadata={
                **base_metadata,
                "observation_state": "redacted",
            },
        )
    matched = comparison is JsonSubsetOutcome.MATCHED
    return _result(
        name,
        EvalOutcome.PASSED if matched else EvalOutcome.FAILED,
        (
            f"Numeric tool argument {'matched' if matched else 'did not match'}."
            if isinstance(spec, ToolArgumentNumericAssertionSpec)
            else f"Tool {tool_name} occurrence {occurrence} {area} "
            f"{'contained' if matched else 'did not contain'} the expected JSON."
        ),
        metadata={
            **base_metadata,
            "actual": value_evidence.value,
            "matched": matched,
        },
    )


def _evaluate_tools_in_order(
    *,
    name: str,
    expected: Sequence[str],
    actual: Sequence[str],
    state: EvidenceState,
) -> EvalAssertionResult:
    if state != "complete":
        return _unavailable(name, "tool", state)
    matched = tuple(actual) == tuple(expected)
    return _result(
        name,
        EvalOutcome.PASSED if matched else EvalOutcome.FAILED,
        (
            "Tool calls matched the exact expected transcript order."
            if matched
            else "Tool calls did not match the exact expected transcript order."
        ),
        metadata={"expected": list(expected), "actual": list(actual)},
    )


def _evaluate_process_event(
    *,
    name: str,
    event: str,
    actual: Sequence[str],
    state: EvidenceState,
    minimum: int,
    maximum: int | None,
) -> EvalAssertionResult:
    if state != "complete":
        return _unavailable(name, "process event", state)
    count = sum(item == event for item in actual)
    within_range = count >= minimum and (maximum is None or count <= maximum)
    return _result(
        name,
        EvalOutcome.PASSED if within_range else EvalOutcome.FAILED,
        (
            f"Observed process event {event} {count} time(s)."
            if within_range
            else f"Process event {event} count {count} is outside the required range."
        ),
        metadata={
            "event": event,
            "count": count,
            "minimum": minimum,
            "maximum": maximum,
        },
    )


def _evaluate_process_events_in_order(
    *,
    name: str,
    expected: Sequence[str],
    observed: Sequence[str],
    state: EvidenceState,
) -> EvalAssertionResult:
    if state != "complete":
        return _unavailable(name, "process event", state)
    selected = frozenset(expected)
    actual = tuple(event for event in observed if event in selected)
    matched = actual == tuple(expected)
    return _result(
        name,
        EvalOutcome.PASSED if matched else EvalOutcome.FAILED,
        (
            "Selected process events matched the exact expected order."
            if matched
            else "Selected process events did not match the exact expected order."
        ),
        metadata={"expected": list(expected), "actual": list(actual), "matched": matched},
    )


def _evaluate_workspace_file(
    *,
    spec: WorkspaceFileAssertionSpec,
    files: Sequence[WorkspaceStructuralEvidenceV1],
    state: EvidenceState,
) -> EvalAssertionResult:
    if state != "complete":
        return _unavailable(spec.id, "workspace", state)
    observed = next((item for item in files if item.path == spec.path), None)
    if observed is None or observed.state == "unavailable":
        return _unavailable(spec.id, "workspace path", "unavailable")
    actual_present = observed.state == "present"
    if actual_present != spec.present:
        return _result(
            spec.id,
            EvalOutcome.FAILED,
            (
                f"Workspace file {spec.path} was present but expected absent."
                if actual_present
                else f"Workspace file {spec.path} was absent but expected present."
            ),
            metadata={"path": spec.path, "present": actual_present},
        )
    if not actual_present:
        return _result(
            spec.id,
            EvalOutcome.PASSED,
            f"Workspace file {spec.path} was absent as expected.",
            metadata={"path": spec.path, "present": False},
        )
    assert observed.total_bytes is not None
    size_matches = (spec.minimum_bytes is None or observed.total_bytes >= spec.minimum_bytes) and (
        spec.maximum_bytes is None or observed.total_bytes <= spec.maximum_bytes
    )
    if not size_matches:
        return _result(
            spec.id,
            EvalOutcome.FAILED,
            f"Workspace file {spec.path} size was outside the required range.",
            metadata={
                "path": spec.path,
                "present": True,
                "size_bytes": observed.total_bytes,
                "minimum_bytes": spec.minimum_bytes,
                "maximum_bytes": spec.maximum_bytes,
            },
        )
    if spec.sha256 is not None:
        if observed.digest_state != "complete" or observed.sha256 is None:
            return _unavailable(spec.id, "workspace digest", observed.digest_state)
        if observed.sha256 != spec.sha256:
            return _result(
                spec.id,
                EvalOutcome.FAILED,
                f"Workspace file {spec.path} digest did not match.",
                metadata={
                    "path": spec.path,
                    "present": True,
                    "size_bytes": observed.total_bytes,
                    "digest_matched": False,
                },
            )
    return _result(
        spec.id,
        EvalOutcome.PASSED,
        f"Workspace file {spec.path} matched the required structure.",
        metadata={
            "path": spec.path,
            "present": True,
            "size_bytes": observed.total_bytes,
            "digest_matched": None if spec.sha256 is None else True,
        },
    )


def _artifact_candidate_matches(
    spec: ArtifactAssertionSpec,
    artifact: ArtifactStructuralEvidenceV1,
) -> tuple[bool, str | None]:
    if spec.filename is not None and artifact.filename != spec.filename:
        return False, None
    if spec.content_type is not None and artifact.content_type != spec.content_type:
        return False, None
    if spec.minimum_bytes is not None and artifact.size_bytes < spec.minimum_bytes:
        return False, None
    if spec.maximum_bytes is not None and artifact.size_bytes > spec.maximum_bytes:
        return False, None
    if spec.sha256 is not None:
        if artifact.digest_state != "complete" or artifact.sha256 is None:
            return False, f"digest:{artifact.digest_state}"
        if artifact.sha256 != spec.sha256:
            return False, None
    if spec.text_contains is not None:
        if artifact.text_state != "available" or artifact.text is None:
            return False, f"text:{artifact.text_state}"
        if spec.text_contains not in artifact.text:
            return False, None
    return True, None


def _evaluate_artifact(
    *,
    spec: ArtifactAssertionSpec,
    artifacts: Sequence[ArtifactStructuralEvidenceV1],
    scope_states: dict[str, EvidenceState],
) -> EvalAssertionResult:
    scope_state = scope_states.get(spec.scope, "unavailable")
    if scope_state != "complete":
        return _unavailable(spec.id, f"artifact {spec.scope} scope", scope_state)
    matches = 0
    unavailable_reason = None
    for artifact in artifacts:
        if artifact.scope != spec.scope:
            continue
        matched, reason = _artifact_candidate_matches(spec, artifact)
        if matched:
            matches += 1
        elif reason is not None:
            unavailable_reason = reason
    if unavailable_reason is not None:
        area, evidence_state = unavailable_reason.split(":", 1)
        return _unavailable(
            spec.id,
            f"artifact {area}",
            cast("EvidenceState | ArtifactTextEvidenceState", evidence_state),
        )
    within_range = matches >= spec.min_count and (
        spec.max_count is None or matches <= spec.max_count
    )
    return _result(
        spec.id,
        EvalOutcome.PASSED if within_range else EvalOutcome.FAILED,
        (
            f"Observed {matches} matching {spec.scope} artifact(s)."
            if within_range
            else f"Artifact count {matches} is outside the required range."
        ),
        metadata={
            "scope": spec.scope,
            "matching_count": matches,
            "minimum": spec.min_count,
            "maximum": spec.max_count,
        },
    )


def _memory_attribution_limitations(
    evidence: EvalMemoryAttributionEvidenceV1,
) -> tuple[str, ...]:
    return tuple(item.value for item in eval_memory_attribution_limitations(evidence))


def _evaluate_memory_attribution(
    *,
    spec: MemoryAttributionAssertionSpec,
    evidence: EvalMemoryAttributionEvidenceV1,
) -> EvalAssertionResult:
    limitations = _memory_attribution_limitations(evidence)
    base_metadata = {
        "evidence_area": "memory attribution",
        "evidence_state": evidence.completeness.value,
        "evidence_revision": evidence.revision,
        "limitations": list(limitations),
    }
    if evidence.completeness is not EvalMemoryEvidenceCompleteness.COMPLETE:
        return EvalAssertionResult(
            name=spec.id,
            outcome=EvalOutcome.UNAVAILABLE,
            message=(
                f"Memory attribution evidence is {evidence.completeness.value.replace('_', ' ')}."
            ),
            metadata=base_metadata,
        )
    if evidence.has_indeterminate_exposure:
        return EvalAssertionResult(
            name=spec.id,
            outcome=EvalOutcome.UNAVAILABLE,
            message="Memory provider-exposure evidence is indeterminate.",
            metadata={**base_metadata, "evidence_state": "indeterminate"},
        )

    admitted_items, provider_exposures = eval_memory_attribution_counts(evidence)
    admitted_matches = admitted_items >= spec.min_admitted_items and (
        spec.max_admitted_items is None or admitted_items <= spec.max_admitted_items
    )
    exposure_matches = provider_exposures >= spec.min_provider_exposures and (
        spec.max_provider_exposures is None or provider_exposures <= spec.max_provider_exposures
    )
    passed = admitted_matches and exposure_matches
    return _result(
        spec.id,
        EvalOutcome.PASSED if passed else EvalOutcome.FAILED,
        (
            "Memory admission and provider exposure matched the required ranges."
            if passed
            else "Memory admission or provider exposure was outside the required range."
        ),
        metadata={
            **base_metadata,
            "admitted_item_count": admitted_items,
            "provider_exposure_count": provider_exposures,
        },
    )


def _evaluate_maximum(
    *,
    name: str,
    evidence_area: str,
    actual: int | None,
    state: EvidenceState,
    maximum: int,
) -> EvalAssertionResult:
    if state != "complete" or actual is None:
        return _unavailable(name, evidence_area, state)
    passed = actual <= maximum
    return _result(
        name,
        EvalOutcome.PASSED if passed else EvalOutcome.FAILED,
        (
            f"{evidence_area.title()} count {actual} is within limit {maximum}."
            if passed
            else f"{evidence_area.title()} count {actual} exceeded limit {maximum}."
        ),
        metadata={"actual": actual, "maximum": maximum},
    )


def _evaluate_usage_recorded(
    *,
    name: str,
    total_tokens: int | None,
    state: EvidenceState,
    minimum: int,
) -> EvalAssertionResult:
    if state != "complete" or total_tokens is None:
        return _unavailable(name, "usage", state)
    passed = total_tokens >= minimum
    return _result(
        name,
        EvalOutcome.PASSED if passed else EvalOutcome.FAILED,
        (
            f"Total tokens {total_tokens} meets minimum {minimum}."
            if passed
            else f"Total tokens {total_tokens} is below minimum {minimum}."
        ),
        metadata={"total_tokens": total_tokens, "minimum": minimum},
    )


def _evaluate_max_cost(
    *,
    name: str,
    maximum: Decimal,
    currency: str,
    cost: AssertionCostEvidenceV1 | None,
) -> EvalAssertionResult:
    if cost is None:
        return _unavailable(name, "cost", "unavailable")
    maximum_text = _canonical_decimal(maximum)
    metadata = {
        "estimated_cost": cost.total_cost,
        "maximum": maximum_text,
        "priced_model_steps": cost.priced_model_steps,
        "unpriced_model_steps": cost.unpriced_model_steps,
        "currency": currency,
    }
    if cost.unpriced_model_steps:
        return EvalAssertionResult(
            name=name,
            outcome=EvalOutcome.UNAVAILABLE,
            message=("Cost evidence is unavailable because one or more model steps are unpriced."),
            metadata=metadata,
        )
    actual = Decimal(cost.total_cost)
    passed = actual <= maximum
    return _result(
        name,
        EvalOutcome.PASSED if passed else EvalOutcome.FAILED,
        (
            f"Estimated cost {actual} {currency} is within limit {maximum_text}."
            if passed
            else f"Estimated cost {actual} {currency} exceeded limit {maximum_text}."
        ),
        metadata=metadata,
    )


def _validated_evidence_view(evidence: AssertionEvidenceView) -> AssertionEvidenceView:
    if type(evidence) is not AssertionEvidenceView:
        raise TypeError("evidence must be an exact AssertionEvidenceView.")
    return AssertionEvidenceView.model_validate(
        evidence.model_dump(mode="python", round_trip=True, warnings="none")
    )


def _evaluate_validated_assertion_outcome(
    spec: AssertionSpec,
    evidence: AssertionEvidenceView,
) -> EvalAssertionResult:
    validated_spec = spec
    if type(validated_spec) in {
        ModelJudgeAssertionSpec,
        StructuredModelJudgeAssertionSpec,
    }:
        raise ValueError("Portable model judges require a trusted CorpusTarget evaluator binding.")
    if type(validated_spec) is ApplicationEvaluatorAssertionSpec:
        raise ValueError(
            "Portable application evaluators require a trusted CorpusTarget evaluator binding."
        )
    if type(validated_spec) is RootStatusAssertionSpec:
        return _evaluate_root_status(
            name=validated_spec.id,
            expected=validated_spec.expected,
            actual=evidence.root_status,
        )
    if type(validated_spec) is ChildStatusAssertionSpec:
        return _evaluate_child_status(
            name=validated_spec.id,
            expected=validated_spec.expected,
            statuses=evidence.child_statuses,
            state=evidence.child_evidence_state,
            minimum=validated_spec.min_count,
            maximum=validated_spec.max_count,
        )
    if type(validated_spec) is FinalOutputEqualsAssertionSpec:
        return _evaluate_final_output(
            name=validated_spec.id,
            expected=validated_spec.expected,
            actual=evidence.final_output,
            state=evidence.final_output_state,
            contains=False,
            json_comparison=validated_spec.comparison == "json",
        )
    if type(validated_spec) is FinalOutputContainsAssertionSpec:
        return _evaluate_final_output(
            name=validated_spec.id,
            expected=validated_spec.expected,
            actual=evidence.final_output,
            state=evidence.final_output_state,
            contains=True,
        )
    if type(validated_spec) is StructuredOutputFieldAssertionSpec:
        return _evaluate_structured_output_field(spec=validated_spec, evidence=evidence)
    if type(validated_spec) is ToolCalledAssertionSpec:
        return _evaluate_tool_called(
            name=validated_spec.id,
            tool_name=validated_spec.tool_name,
            started_tool_names=evidence.started_tool_names,
            state=evidence.tool_evidence_state,
            minimum=validated_spec.min_count,
            maximum=validated_spec.max_count,
        )
    if isinstance(
        validated_spec,
        (
            ToolArgumentNumericAssertionSpec,
            ToolArgumentsContainAssertionSpec,
            ToolResultContainsAssertionSpec,
        ),
    ):
        return _evaluate_tool_value(validated_spec, evidence)
    if type(validated_spec) is ToolsCalledInOrderAssertionSpec:
        return _evaluate_tools_in_order(
            name=validated_spec.id,
            expected=validated_spec.tool_names,
            actual=evidence.requested_tool_names,
            state=evidence.tool_evidence_state,
        )
    if type(validated_spec) is ProcessEventAssertionSpec:
        return _evaluate_process_event(
            name=validated_spec.id,
            event=validated_spec.event,
            actual=evidence.process_events,
            state=evidence.process_event_evidence_state,
            minimum=validated_spec.min_count,
            maximum=validated_spec.max_count,
        )
    if type(validated_spec) is ProcessEventsInOrderAssertionSpec:
        return _evaluate_process_events_in_order(
            name=validated_spec.id,
            expected=validated_spec.events,
            observed=evidence.process_events,
            state=evidence.process_event_evidence_state,
        )
    if type(validated_spec) is WorkspaceFileAssertionSpec:
        return _evaluate_workspace_file(
            spec=validated_spec,
            files=evidence.workspace_files,
            state=evidence.workspace_evidence_state,
        )
    if type(validated_spec) is ArtifactAssertionSpec:
        return _evaluate_artifact(
            spec=validated_spec,
            artifacts=evidence.artifacts,
            scope_states={item.scope: item.state for item in evidence.artifact_scopes},
        )
    if type(validated_spec) is MemoryAttributionAssertionSpec:
        return _evaluate_memory_attribution(
            spec=validated_spec,
            evidence=evidence.memory_attribution,
        )
    if type(validated_spec) is MaxToolCallsAssertionSpec:
        return _evaluate_maximum(
            name=validated_spec.id,
            evidence_area="tool call",
            actual=evidence.tool_calls_started,
            state=evidence.tool_evidence_state,
            maximum=validated_spec.maximum,
        )
    if type(validated_spec) is MaxModelStepsAssertionSpec:
        return _evaluate_maximum(
            name=validated_spec.id,
            evidence_area="model step",
            actual=evidence.model_steps,
            state=evidence.model_step_evidence_state,
            maximum=validated_spec.maximum,
        )
    if type(validated_spec) is UsageRecordedAssertionSpec:
        return _evaluate_usage_recorded(
            name=validated_spec.id,
            total_tokens=evidence.total_tokens,
            state=evidence.usage_evidence_state,
            minimum=validated_spec.min_total_tokens,
        )
    if type(validated_spec) is MaxTotalTokensAssertionSpec:
        return _evaluate_maximum(
            name=validated_spec.id,
            evidence_area="total token",
            actual=evidence.total_tokens,
            state=evidence.usage_evidence_state,
            maximum=validated_spec.maximum,
        )
    if type(validated_spec) is MaxEstimatedCostAssertionSpec:
        cost = next(
            (item for item in evidence.costs if item.currency == validated_spec.currency),
            None,
        )
        return _evaluate_max_cost(
            name=validated_spec.id,
            maximum=Decimal(validated_spec.maximum),
            currency=validated_spec.currency,
            cost=cost,
        )
    raise AssertionError("Unreachable portable assertion type.")


def _evaluate_validated_assertion_spec(
    spec: AssertionSpec,
    evidence: AssertionEvidenceView,
    *,
    known_revision: str | None = None,
) -> EvalAssertionResult:
    """Evaluate one validated spec and bind the result to that exact definition."""

    result = _evaluate_validated_assertion_outcome(spec, evidence)
    revision = assertion_spec_revision(spec) if known_revision is None else known_revision
    return EvalAssertionResult.model_validate(
        {
            **result.model_dump(mode="python"),
            "assertion_revision": revision,
        }
    )


def evaluate_assertion_spec(
    spec: AssertionSpec,
    evidence: AssertionEvidenceView,
) -> EvalAssertionResult:
    """Evaluate one exact built-in spec against one detached evidence view."""

    return _evaluate_validated_assertion_spec(
        _validated_assertion_spec(spec),
        _validated_evidence_view(evidence),
    )


def evaluate_assertion_specs(
    specs: Sequence[AssertionSpec],
    evidence: AssertionEvidenceView,
) -> tuple[EvalAssertionResult, ...]:
    """Evaluate an ordered assertion-spec sequence without runtime side effects."""

    if not isinstance(specs, list | tuple):
        raise TypeError("specs must be an ordered sequence (a list or tuple).")
    validated_evidence = _validated_evidence_view(evidence)
    return tuple(
        _evaluate_validated_assertion_spec(
            _validated_assertion_spec(spec),
            validated_evidence,
        )
        for spec in specs
    )

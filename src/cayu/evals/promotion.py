from __future__ import annotations

import hashlib
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypeVar

from pydantic import (
    BaseModel,
    Field,
    StrictBool,
    StrictFloat,
    StrictStr,
    field_validator,
    model_validator,
)

from cayu._validation import canonical_durable_json_bytes, json_utf8_size_within_limit
from cayu.applications import CayuApp
from cayu.budgets.pricing import PriceBook
from cayu.evals.corpus import (
    EVAL_CORPUS_MAX_ASSERTIONS_PER_CASE,
    EVAL_CORPUS_MAX_MESSAGES_PER_CASE,
    EVAL_CORPUS_MAX_NAME_CHARS,
    ArtifactAssertionSpec,
    CorpusUserMessageSpec,
    EvalCaseSpec,
    EvalCorpusDocument,
    EvalSuiteSpec,
    EvaluationEvidencePolicySpec,
    EvaluationSourceIdentityV1,
    MaxEstimatedCostAssertionSpec,
    PricingProfileIdentityV1,
    RootStatusAssertionSpec,
    RunInputSpec,
    ToolArgumentsContainAssertionSpec,
    ToolResultContainsAssertionSpec,
    TrialRequestSpec,
    _bounded_durable_text,
    _content_revision,
    _model_python_input,
    _ordered_sequence_argument,
    _ordered_sequence_input,
    _portable_id,
    _SchemaV1PortableModel,
    _sha256_hex,
    _sha256_revision,
    assertion_spec_revision,
    eval_corpus_to_json,
    pricing_profile_identity,
)
from cayu.evals.evidence import AssertionEvidenceView, project_assertion_evidence_view
from cayu.evals.memory_attribution import EvalMemoryAttributionEvidenceV1
from cayu.evals.models import (
    Trajectory,
    _model_instance_python_input,
    _trajectory_promotion_capture_sha256,
    _validate_trajectory_record_contract,
)
from cayu.evals.portable_evaluation import evaluate_assertion_specs
from cayu.evals.published import (
    PublishedAssertionResult,
    PublishedStatus,
    _published_assertion,
    _published_score,
    _published_status_from_outcomes,
    _validate_memory_assertions_for_evidence,
)
from cayu.evals.suite_authoring import EvalSuiteAuthoringAssertionSpecV1
from cayu.events import EventType
from cayu.messages import Message, MessageRole, TextPart
from cayu.sessions.records import SessionStatus
from cayu.sessions.transcript_input import session_input_messages_sha256

if TYPE_CHECKING:
    from cayu.evals.execution import CorpusTarget

PROMOTABLE_RUN_INPUT_SCHEMA_VERSION = 1
PROMOTION_SOURCE_SCHEMA_VERSION = 1
PROMOTION_CANDIDATE_SCHEMA_VERSION = 1
PROMOTION_CANDIDATE_MAX_BYTES = 16 << 20
CAPTURED_EVALUATION_CANDIDATE_SCHEMA_VERSION = 1
CAPTURED_EVALUATION_CANDIDATE_MAX_BYTES = 16 << 20
CAPTURED_RUN_SCORE_SCHEMA_VERSION = 1
CAPTURED_RUN_SCORE_MAX_BYTES = 2 << 20

_ModelT = TypeVar("_ModelT", bound=BaseModel)


def _validate_exact_model(value: _ModelT, model_type: type[_ModelT], field_name: str) -> _ModelT:
    if type(value) is not model_type:
        raise TypeError(f"{field_name} must be an exact {model_type.__name__}.")
    return model_type.model_validate(_model_python_input(value))


class PromotableRunInputV1(_SchemaV1PortableModel):
    """Sanitized, text-only caller input proven to belong to one fresh invocation."""

    schema_version: Literal[1] = PROMOTABLE_RUN_INPUT_SCHEMA_VERSION
    revision: StrictStr
    messages: tuple[CorpusUserMessageSpec, ...] = Field(
        min_length=1,
        max_length=EVAL_CORPUS_MAX_MESSAGES_PER_CASE,
    )
    redactions_applied: StrictBool = False

    structured_output_revision: StrictStr | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @field_validator("structured_output_revision")
    @classmethod
    def validate_output_revision(cls, value: str | None, info) -> str | None:
        return None if value is None else _sha256_revision(value, info.field_name)

    @field_validator("revision")
    @classmethod
    def validate_revision_shape(cls, value: str, info) -> str:
        return _sha256_revision(value, info.field_name)

    @field_validator("messages", mode="before")
    @classmethod
    def validate_messages_are_ordered(cls, value: object, info) -> object:
        return _ordered_sequence_input(value, info.field_name)

    @model_validator(mode="after")
    def validate_run_input_contract(self) -> PromotableRunInputV1:
        RunInputSpec(messages=self.messages)
        expected = _content_revision(self.model_dump(mode="json"), "promotable run input")
        if self.revision != expected:
            raise ValueError("Promotable run input revision does not match its content.")
        return self

    @classmethod
    def create(
        cls,
        *,
        messages: Sequence[CorpusUserMessageSpec],
        redactions_applied: bool = False,
        structured_output_revision: str | None = None,
    ) -> PromotableRunInputV1:
        ordered_messages = _ordered_sequence_argument(messages, "messages")
        validated_messages = tuple(
            _validate_exact_model(message, CorpusUserMessageSpec, "messages")
            for message in ordered_messages
        )
        RunInputSpec(messages=validated_messages)
        if type(redactions_applied) is not bool:
            raise TypeError("redactions_applied must be a bool.")
        document: dict[str, object] = {
            "schema_version": PROMOTABLE_RUN_INPUT_SCHEMA_VERSION,
            "messages": [message.model_dump(mode="json") for message in validated_messages],
            "redactions_applied": redactions_applied,
        }
        if structured_output_revision is not None:
            document["structured_output_revision"] = structured_output_revision
        return cls(
            structured_output_revision=structured_output_revision,
            schema_version=PROMOTABLE_RUN_INPUT_SCHEMA_VERSION,
            revision=_content_revision(document, "promotable run input"),
            messages=validated_messages,
            redactions_applied=redactions_applied,
        )

    def to_run_input_spec(self) -> RunInputSpec:
        return RunInputSpec.model_validate(
            {
                "messages": [message.model_dump(mode="json") for message in self.messages],
                "structured_output_revision": self.structured_output_revision,
            }
        )


class PromotionWarningCode(StrEnum):
    """Stable, non-blocking fact surfaced with one editable candidate."""

    INPUT_REDACTED = "input_redacted"
    SOURCE_RUN_FAILED = "source_run_failed"


class PromotionCaseV1(EvalCaseSpec):
    """Immutable corpus case restricted to the V1 promotion assertion surface."""

    assertions: tuple[EvalSuiteAuthoringAssertionSpecV1, ...] = Field(
        min_length=1,
        max_length=EVAL_CORPUS_MAX_ASSERTIONS_PER_CASE,
    )


def _promotion_case(case: EvalCaseSpec) -> PromotionCaseV1:
    if type(case) is EvalCaseSpec:
        return PromotionCaseV1.model_validate(_model_python_input(case))
    if type(case) is PromotionCaseV1:
        return PromotionCaseV1.model_validate(_model_python_input(case))
    raise TypeError("case must be an exact EvalCaseSpec or PromotionCaseV1.")


def _corpus_case(case: PromotionCaseV1) -> EvalCaseSpec:
    if type(case) is not PromotionCaseV1:
        raise TypeError("case must be an exact PromotionCaseV1.")
    return EvalCaseSpec.model_validate(_model_python_input(case))


def _validate_assertion_evidence_policy(
    case: PromotionCaseV1,
    policy: EvaluationEvidencePolicySpec,
) -> None:
    if (
        any(type(assertion) is ToolArgumentsContainAssertionSpec for assertion in case.assertions)
        and not policy.include_tool_arguments
    ):
        raise ValueError("Tool-argument assertions require published argument evidence.")
    if (
        any(type(assertion) is ToolResultContainsAssertionSpec for assertion in case.assertions)
        and not policy.include_tool_results
    ):
        raise ValueError("Tool-result assertions require explicitly retained result evidence.")
    if (
        any(
            type(assertion) is ArtifactAssertionSpec and assertion.text_contains is not None
            for assertion in case.assertions
        )
        and not policy.include_artifact_text
    ):
        raise ValueError("Artifact-text assertions require explicitly retained artifact text.")


class PromotionSourceV1(_SchemaV1PortableModel):
    """Safe diagnostic capture provenance without executable or session authority."""

    schema_version: Literal[1] = PROMOTION_SOURCE_SCHEMA_VERSION
    source_agent_name: StrictStr
    application_release_id: StrictStr
    app_manifest_schema_version: StrictStr
    app_manifest_fingerprint: StrictStr
    input_revision: StrictStr
    structured_output_revision: StrictStr | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    input_redactions_applied: StrictBool
    evidence_revision: StrictStr
    evidence_policy_revision: StrictStr
    pricing_profile_fingerprint: StrictStr | None = None
    source_label: StrictStr | None = None

    @field_validator("source_agent_name", "application_release_id")
    @classmethod
    def validate_source_identity(cls, value: str, info) -> str:
        return _bounded_durable_text(
            value,
            info.field_name,
            max_chars=256,
            nonblank=True,
            clean=True,
        )

    @field_validator("app_manifest_schema_version")
    @classmethod
    def validate_manifest_schema_version(cls, value: str, info) -> str:
        return _bounded_durable_text(
            value,
            info.field_name,
            max_chars=32,
            nonblank=True,
            clean=True,
        )

    @field_validator("source_label")
    @classmethod
    def validate_source_label(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return _bounded_durable_text(
            value,
            info.field_name,
            max_chars=256,
            nonblank=True,
            clean=True,
        )

    @field_validator("app_manifest_fingerprint")
    @classmethod
    def validate_manifest_fingerprint(cls, value: str, info) -> str:
        return _sha256_hex(value, info.field_name)

    @field_validator(
        "evidence_revision",
        "evidence_policy_revision",
        "input_revision",
        "structured_output_revision",
        "pricing_profile_fingerprint",
    )
    @classmethod
    def validate_content_revision(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return _sha256_revision(value, info.field_name)

    def case_source(self) -> EvaluationSourceIdentityV1:
        """Return the corpus-native subset persisted with the promoted case."""

        return EvaluationSourceIdentityV1(
            application_release_id=self.application_release_id,
            app_manifest_schema_version=self.app_manifest_schema_version,
            app_manifest_fingerprint=self.app_manifest_fingerprint,
            evidence_revision=self.evidence_revision,
        )


def _promotion_warnings(
    source: PromotionSourceV1,
    evidence: AssertionEvidenceView,
) -> tuple[PromotionWarningCode, ...]:
    warnings: list[PromotionWarningCode] = []
    if source.input_redactions_applied:
        warnings.append(PromotionWarningCode.INPUT_REDACTED)
    if evidence.root_status == SessionStatus.FAILED.value:
        warnings.append(PromotionWarningCode.SOURCE_RUN_FAILED)
    return tuple(sorted(warnings, key=lambda warning: warning.value))


class PromotionCandidateV1(_SchemaV1PortableModel):
    """One deterministic, editable case candidate and its public-safe evidence."""

    schema_version: Literal[1] = PROMOTION_CANDIDATE_SCHEMA_VERSION
    revision: StrictStr
    target_key: StrictStr
    source: PromotionSourceV1
    evidence_policy: EvaluationEvidencePolicySpec
    pricing_profile: PricingProfileIdentityV1 | None = None
    evidence: AssertionEvidenceView
    suite: EvalSuiteSpec
    case: PromotionCaseV1
    warnings: tuple[PromotionWarningCode, ...] = Field(max_length=2)

    @field_validator("target_key")
    @classmethod
    def validate_target_key(cls, value: str, info) -> str:
        return _portable_id(value, info.field_name)

    @field_validator("revision")
    @classmethod
    def validate_revision_shape(cls, value: str, info) -> str:
        return _sha256_revision(value, info.field_name)

    @field_validator("warnings", mode="before")
    @classmethod
    def validate_warnings_are_ordered(cls, value: object, info) -> object:
        return _ordered_sequence_input(value, info.field_name)

    @model_validator(mode="after")
    def validate_contract(self) -> PromotionCandidateV1:
        if self.source.evidence_revision != self.evidence.revision:
            raise ValueError("Promotion source and evidence revisions do not match.")
        if self.source.evidence_policy_revision != self.evidence_policy.revision:
            raise ValueError("Promotion source and evidence-policy revisions do not match.")
        if self.evidence.policy_revision != self.evidence_policy.revision:
            raise ValueError("Promotion evidence and evidence-policy revisions do not match.")
        expected_pricing_fingerprint = (
            None if self.pricing_profile is None else self.pricing_profile.fingerprint
        )
        if self.source.pricing_profile_fingerprint != expected_pricing_fingerprint:
            raise ValueError("Promotion source and pricing-profile identities do not match.")
        if self.evidence.pricing_profile_fingerprint not in {
            None,
            expected_pricing_fingerprint,
        }:
            raise ValueError("Promotion evidence uses a different pricing profile.")
        input_revision = (
            self.case.input.structured_output_revision if self.case.input is not None else None
        )
        if input_revision != self.source.structured_output_revision:
            raise ValueError("Promotion input must retain the captured output contract.")
        if self.case.source != self.source.case_source():
            raise ValueError("Promotion case source does not match candidate provenance.")
        if self.case.suite_id != self.suite.id:
            raise ValueError("Promotion case must reference the candidate suite.")
        _validate_assertion_evidence_policy(self.case, self.evidence_policy)
        expected_warnings = _promotion_warnings(self.source, self.evidence)
        if self.warnings != expected_warnings:
            raise ValueError("Promotion warnings do not match captured source facts.")
        if not json_utf8_size_within_limit(self, PROMOTION_CANDIDATE_MAX_BYTES):
            raise ValueError(
                f"Promotion candidate exceeds {PROMOTION_CANDIDATE_MAX_BYTES} canonical JSON bytes."
            )
        expected = _content_revision(self.model_dump(mode="json"), "promotion candidate")
        if self.revision != expected:
            raise ValueError("Promotion candidate revision does not match its content.")
        return self

    @classmethod
    def create(
        cls,
        *,
        target_key: str,
        source: PromotionSourceV1,
        evidence_policy: EvaluationEvidencePolicySpec,
        evidence: AssertionEvidenceView,
        suite: EvalSuiteSpec,
        case: EvalCaseSpec,
        pricing_profile: PricingProfileIdentityV1 | None = None,
    ) -> PromotionCandidateV1:
        validated_target_key = _portable_id(target_key, "target_key")
        validated_source = _validate_exact_model(source, PromotionSourceV1, "source")
        validated_policy = _validate_exact_model(
            evidence_policy,
            EvaluationEvidencePolicySpec,
            "evidence_policy",
        )
        validated_evidence = _validate_exact_model(evidence, AssertionEvidenceView, "evidence")
        validated_suite = _validate_exact_model(suite, EvalSuiteSpec, "suite")
        validated_case = _promotion_case(case)
        validated_pricing = (
            None
            if pricing_profile is None
            else _validate_exact_model(
                pricing_profile,
                PricingProfileIdentityV1,
                "pricing_profile",
            )
        )
        warnings = _promotion_warnings(validated_source, validated_evidence)
        document = {
            "schema_version": PROMOTION_CANDIDATE_SCHEMA_VERSION,
            "target_key": validated_target_key,
            "source": validated_source.model_dump(mode="json"),
            "evidence_policy": validated_policy.model_dump(mode="json"),
            "pricing_profile": (
                None if validated_pricing is None else validated_pricing.model_dump(mode="json")
            ),
            "evidence": validated_evidence.model_dump(mode="json"),
            "suite": validated_suite.model_dump(mode="json"),
            "case": validated_case.model_dump(mode="json"),
            "warnings": [warning.value for warning in warnings],
        }
        return cls(
            schema_version=PROMOTION_CANDIDATE_SCHEMA_VERSION,
            revision=_content_revision(document, "promotion candidate"),
            target_key=validated_target_key,
            source=validated_source,
            evidence_policy=validated_policy,
            pricing_profile=validated_pricing,
            evidence=validated_evidence,
            suite=validated_suite,
            case=validated_case,
            warnings=warnings,
        )


class CapturedEvaluationWarningCode(StrEnum):
    """Stable non-blocking facts about one captured evaluation."""

    SOURCE_RUN_FAILED = "source_run_failed"


class CapturedEvaluationSourceV1(_SchemaV1PortableModel):
    """Public-safe provenance for evaluation without replay authority."""

    schema_version: Literal[1] = 1
    source_agent_name: StrictStr
    application_release_id: StrictStr
    app_manifest_schema_version: StrictStr
    app_manifest_fingerprint: StrictStr
    evidence_revision: StrictStr
    evidence_policy_revision: StrictStr
    pricing_profile_fingerprint: StrictStr | None = None
    source_label: StrictStr | None = None

    @field_validator("source_agent_name", "application_release_id")
    @classmethod
    def validate_source_identity(cls, value: str, info) -> str:
        return _bounded_durable_text(
            value,
            info.field_name,
            max_chars=256,
            nonblank=True,
            clean=True,
        )

    @field_validator("app_manifest_schema_version")
    @classmethod
    def validate_manifest_schema_version(cls, value: str, info) -> str:
        return _bounded_durable_text(
            value,
            info.field_name,
            max_chars=32,
            nonblank=True,
            clean=True,
        )

    @field_validator("source_label")
    @classmethod
    def validate_source_label(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return _bounded_durable_text(
            value,
            info.field_name,
            max_chars=256,
            nonblank=True,
            clean=True,
        )

    @field_validator("app_manifest_fingerprint")
    @classmethod
    def validate_manifest_fingerprint(cls, value: str, info) -> str:
        return _sha256_hex(value, info.field_name)

    @field_validator(
        "evidence_revision",
        "evidence_policy_revision",
        "pricing_profile_fingerprint",
    )
    @classmethod
    def validate_content_revision(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return _sha256_revision(value, info.field_name)

    def case_source(self) -> EvaluationSourceIdentityV1:
        return EvaluationSourceIdentityV1(
            application_release_id=self.application_release_id,
            app_manifest_schema_version=self.app_manifest_schema_version,
            app_manifest_fingerprint=self.app_manifest_fingerprint,
            evidence_revision=self.evidence_revision,
        )


class CapturedEvaluationCandidateV1(_SchemaV1PortableModel):
    """Editable assertion contract bound to coherent captured evidence only."""

    schema_version: Literal[1] = CAPTURED_EVALUATION_CANDIDATE_SCHEMA_VERSION
    revision: StrictStr
    target_key: StrictStr
    source: CapturedEvaluationSourceV1
    evidence_policy: EvaluationEvidencePolicySpec
    pricing_profile: PricingProfileIdentityV1 | None = None
    evidence: AssertionEvidenceView
    suite: EvalSuiteSpec
    case: PromotionCaseV1
    warnings: tuple[CapturedEvaluationWarningCode, ...] = Field(max_length=1)

    @field_validator("target_key")
    @classmethod
    def validate_target_key(cls, value: str, info) -> str:
        return _portable_id(value, info.field_name)

    @field_validator("revision")
    @classmethod
    def validate_revision_shape(cls, value: str, info) -> str:
        return _sha256_revision(value, info.field_name)

    @field_validator("warnings", mode="before")
    @classmethod
    def validate_warnings_are_ordered(cls, value: object, info) -> object:
        return _ordered_sequence_input(value, info.field_name)

    @model_validator(mode="after")
    def validate_contract(self) -> CapturedEvaluationCandidateV1:
        if self.source.evidence_revision != self.evidence.revision:
            raise ValueError("Captured source and evidence revisions do not match.")
        if self.source.evidence_policy_revision != self.evidence_policy.revision:
            raise ValueError("Captured source and evidence-policy revisions do not match.")
        if self.evidence.policy_revision != self.evidence_policy.revision:
            raise ValueError("Captured evidence and evidence-policy revisions do not match.")
        expected_pricing_fingerprint = (
            None if self.pricing_profile is None else self.pricing_profile.fingerprint
        )
        if self.source.pricing_profile_fingerprint != expected_pricing_fingerprint:
            raise ValueError("Captured source and pricing-profile identities do not match.")
        if self.evidence.pricing_profile_fingerprint not in {
            None,
            expected_pricing_fingerprint,
        }:
            raise ValueError("Captured evidence uses a different pricing profile.")
        if self.case.source != self.source.case_source():
            raise ValueError("Captured case source does not match candidate provenance.")
        if self.case.suite_id != self.suite.id:
            raise ValueError("Captured case must reference the candidate suite.")
        _validate_assertion_evidence_policy(self.case, self.evidence_policy)
        if self.case.input is not None:
            raise ValueError("A captured-only evaluation candidate cannot carry runnable input.")
        expected_warnings = (
            (CapturedEvaluationWarningCode.SOURCE_RUN_FAILED,)
            if self.evidence.root_status == SessionStatus.FAILED.value
            else ()
        )
        if self.warnings != expected_warnings:
            raise ValueError("Captured evaluation warnings do not match source facts.")
        if not json_utf8_size_within_limit(
            self,
            CAPTURED_EVALUATION_CANDIDATE_MAX_BYTES,
        ):
            raise ValueError(
                "Captured evaluation candidate exceeds "
                f"{CAPTURED_EVALUATION_CANDIDATE_MAX_BYTES} canonical JSON bytes."
            )
        expected = _content_revision(self.model_dump(mode="json"), "captured candidate")
        if self.revision != expected:
            raise ValueError("Captured evaluation candidate revision does not match its content.")
        return self

    @classmethod
    def create(
        cls,
        *,
        target_key: str,
        source: CapturedEvaluationSourceV1,
        evidence_policy: EvaluationEvidencePolicySpec,
        evidence: AssertionEvidenceView,
        suite: EvalSuiteSpec,
        case: EvalCaseSpec,
        pricing_profile: PricingProfileIdentityV1 | None = None,
    ) -> CapturedEvaluationCandidateV1:
        validated_target_key = _portable_id(target_key, "target_key")
        validated_source = _validate_exact_model(
            source,
            CapturedEvaluationSourceV1,
            "source",
        )
        validated_policy = _validate_exact_model(
            evidence_policy,
            EvaluationEvidencePolicySpec,
            "evidence_policy",
        )
        validated_evidence = _validate_exact_model(evidence, AssertionEvidenceView, "evidence")
        validated_suite = _validate_exact_model(suite, EvalSuiteSpec, "suite")
        validated_case = _promotion_case(case)
        validated_pricing = (
            None
            if pricing_profile is None
            else _validate_exact_model(
                pricing_profile,
                PricingProfileIdentityV1,
                "pricing_profile",
            )
        )
        warnings = (
            (CapturedEvaluationWarningCode.SOURCE_RUN_FAILED,)
            if validated_evidence.root_status == SessionStatus.FAILED.value
            else ()
        )
        document = {
            "schema_version": CAPTURED_EVALUATION_CANDIDATE_SCHEMA_VERSION,
            "target_key": validated_target_key,
            "source": validated_source.model_dump(mode="json"),
            "evidence_policy": validated_policy.model_dump(mode="json"),
            "pricing_profile": (
                None if validated_pricing is None else validated_pricing.model_dump(mode="json")
            ),
            "evidence": validated_evidence.model_dump(mode="json"),
            "suite": validated_suite.model_dump(mode="json"),
            "case": validated_case.model_dump(mode="json"),
            "warnings": [warning.value for warning in warnings],
        }
        return cls(
            revision=_content_revision(document, "captured candidate"),
            target_key=validated_target_key,
            source=validated_source,
            evidence_policy=validated_policy,
            pricing_profile=validated_pricing,
            evidence=validated_evidence,
            suite=validated_suite,
            case=validated_case,
            warnings=warnings,
        )


class CapturedRunScoreV1(_SchemaV1PortableModel):
    """Bounded public score for an edited candidate against its captured evidence."""

    schema_version: Literal[1] = CAPTURED_RUN_SCORE_SCHEMA_VERSION
    revision: StrictStr
    candidate_revision: StrictStr
    case_id: StrictStr
    case_revision: StrictStr
    evidence_revision: StrictStr
    evidence_policy_revision: StrictStr
    pricing_profile_fingerprint: StrictStr | None = None
    memory_attribution: EvalMemoryAttributionEvidenceV1
    status: PublishedStatus
    score: StrictFloat | None = Field(default=None, ge=0.0, le=1.0)
    assertions: tuple[PublishedAssertionResult, ...] = Field(
        min_length=1,
        max_length=EVAL_CORPUS_MAX_ASSERTIONS_PER_CASE,
    )

    @field_validator(
        "revision",
        "candidate_revision",
        "case_revision",
        "evidence_revision",
        "evidence_policy_revision",
        "pricing_profile_fingerprint",
    )
    @classmethod
    def validate_revision_shape(cls, value: str | None, info) -> str | None:
        if value is None:
            return None
        return _sha256_revision(value, info.field_name)

    @field_validator("case_id")
    @classmethod
    def validate_case_id(cls, value: str, info) -> str:
        return _portable_id(value, info.field_name)

    @field_validator("assertions", mode="before")
    @classmethod
    def validate_assertions_are_ordered(cls, value: object, info) -> object:
        return _ordered_sequence_input(value, info.field_name)

    @model_validator(mode="after")
    def validate_contract(self) -> CapturedRunScoreV1:
        expected_status = _published_status_from_outcomes(
            assertion.outcome for assertion in self.assertions
        )
        expected_score = _published_score(assertion.score for assertion in self.assertions)
        if self.status != expected_status or self.score != expected_score:
            raise ValueError("Captured score aggregates do not match its assertions.")
        assertion_ids = tuple(assertion.assertion_id for assertion in self.assertions)
        if len(assertion_ids) != len(set(assertion_ids)):
            raise ValueError("Captured score assertion IDs must be unique.")
        _validate_memory_assertions_for_evidence(
            self.assertions,
            self.memory_attribution,
        )
        if not json_utf8_size_within_limit(self, CAPTURED_RUN_SCORE_MAX_BYTES):
            raise ValueError(
                f"Captured score exceeds {CAPTURED_RUN_SCORE_MAX_BYTES} canonical JSON bytes."
            )
        expected_revision = _content_revision(
            self.model_dump(mode="json"),
            "captured run score",
        )
        if self.revision != expected_revision:
            raise ValueError("Captured score revision does not match its content.")
        return self

    @classmethod
    def create(
        cls,
        *,
        candidate: PromotionCandidateV1 | CapturedEvaluationCandidateV1,
        evidence: AssertionEvidenceView,
        assertions: Sequence[PublishedAssertionResult],
    ) -> CapturedRunScoreV1:
        if type(candidate) is PromotionCandidateV1:
            validated_candidate: PromotionCandidateV1 | CapturedEvaluationCandidateV1 = (
                _validate_exact_model(candidate, PromotionCandidateV1, "candidate")
            )
        elif type(candidate) is CapturedEvaluationCandidateV1:
            validated_candidate = _validate_exact_model(
                candidate,
                CapturedEvaluationCandidateV1,
                "candidate",
            )
        else:
            raise TypeError(
                "candidate must be an exact PromotionCandidateV1 or CapturedEvaluationCandidateV1."
            )
        validated_evidence = _validate_exact_model(evidence, AssertionEvidenceView, "evidence")
        ordered_assertion_input = _ordered_sequence_argument(assertions, "assertions")
        validated_assertions = tuple(
            _validate_exact_model(assertion, PublishedAssertionResult, "assertions")
            for assertion in ordered_assertion_input
        )
        expected_contract = tuple(
            (spec.id, assertion_spec_revision(spec)) for spec in validated_candidate.case.assertions
        )
        actual_contract = tuple(
            (assertion.assertion_id, assertion.assertion_revision)
            for assertion in validated_assertions
        )
        if actual_contract != expected_contract:
            raise ValueError("Captured score assertions do not match the candidate case.")
        if validated_evidence.policy_revision != validated_candidate.evidence_policy.revision:
            raise ValueError("Captured score evidence uses a different evidence policy.")
        candidate_pricing_fingerprint = (
            None
            if validated_candidate.pricing_profile is None
            else validated_candidate.pricing_profile.fingerprint
        )
        if validated_evidence.pricing_profile_fingerprint not in {
            None,
            candidate_pricing_fingerprint,
        }:
            raise ValueError("Captured score evidence uses a different pricing profile.")
        status = _published_status_from_outcomes(
            assertion.outcome for assertion in validated_assertions
        )
        score = _published_score(assertion.score for assertion in validated_assertions)
        document = {
            "schema_version": CAPTURED_RUN_SCORE_SCHEMA_VERSION,
            "candidate_revision": validated_candidate.revision,
            "case_id": validated_candidate.case.id,
            "case_revision": validated_candidate.case.revision,
            "evidence_revision": validated_evidence.revision,
            "evidence_policy_revision": validated_evidence.policy_revision,
            "pricing_profile_fingerprint": validated_evidence.pricing_profile_fingerprint,
            "memory_attribution": validated_evidence.memory_attribution.model_dump(mode="json"),
            "status": status,
            "score": score,
            "assertions": [assertion.model_dump(mode="json") for assertion in validated_assertions],
        }
        return cls(
            schema_version=CAPTURED_RUN_SCORE_SCHEMA_VERSION,
            revision=_content_revision(document, "captured run score"),
            candidate_revision=validated_candidate.revision,
            case_id=validated_candidate.case.id,
            case_revision=validated_candidate.case.revision,
            evidence_revision=validated_evidence.revision,
            evidence_policy_revision=validated_evidence.policy_revision,
            pricing_profile_fingerprint=validated_evidence.pricing_profile_fingerprint,
            memory_attribution=validated_evidence.memory_attribution,
            status=status,
            score=score,
            assertions=validated_assertions,
        )


class SessionPromotionErrorCode(StrEnum):
    """Stable reason one captured trajectory cannot become a portable eval case."""

    INVALID_TRAJECTORY = "invalid_trajectory"
    SOURCE_AGENT_MISMATCH = "source_agent_mismatch"
    ROOT_STATUS_UNSUPPORTED = "root_status_unsupported"
    DESCENDANT_EVIDENCE_UNSUPPORTED = "descendant_evidence_unsupported"
    APPROVAL_CONTINUATION_UNSUPPORTED = "approval_continuation_unsupported"
    SESSION_RESUME_UNSUPPORTED = "session_resume_unsupported"
    QUEUED_INPUT_UNSUPPORTED = "queued_input_unsupported"
    LATER_INTERACTION_UNSUPPORTED = "later_interaction_unsupported"
    STRUCTURED_OUTPUT_UNSUPPORTED = "structured_output_unsupported"
    STRUCTURED_TARGET_MISMATCH = "structured_target_mismatch"
    STRUCTURED_CONTRACT_UNAVAILABLE = "structured_contract_unavailable"
    INPUT_EVIDENCE_UNAVAILABLE = "input_evidence_unavailable"
    INPUT_EVIDENCE_INCONSISTENT = "input_evidence_inconsistent"
    INPUT_MESSAGE_COUNT_UNSUPPORTED = "input_message_count_unsupported"
    INPUT_ROLE_UNSUPPORTED = "input_role_unsupported"
    INPUT_PART_UNSUPPORTED = "input_part_unsupported"
    INPUT_LIMIT_EXCEEDED = "input_limit_exceeded"
    INPUT_REDACTION_FAILED = "input_redaction_failed"


_PROMOTION_ERROR_MESSAGES = {
    SessionPromotionErrorCode.INVALID_TRAJECTORY: (
        "The captured trajectory violates its durable evidence contract."
    ),
    SessionPromotionErrorCode.SOURCE_AGENT_MISMATCH: (
        "The captured root agent does not match the configured promotion source."
    ),
    SessionPromotionErrorCode.ROOT_STATUS_UNSUPPORTED: (
        "Promotion requires a completed or failed root session."
    ),
    SessionPromotionErrorCode.DESCENDANT_EVIDENCE_UNSUPPORTED: (
        "Promotion requires a complete completed/failed descendant tree."
    ),
    SessionPromotionErrorCode.APPROVAL_CONTINUATION_UNSUPPORTED: (
        "Portable corpus v6 does not support approval continuations."
    ),
    SessionPromotionErrorCode.SESSION_RESUME_UNSUPPORTED: (
        "Portable corpus v6 does not support resumed sessions."
    ),
    SessionPromotionErrorCode.QUEUED_INPUT_UNSUPPORTED: (
        "Portable corpus v6 does not support queued later input."
    ),
    SessionPromotionErrorCode.LATER_INTERACTION_UNSUPPORTED: (
        "Portable corpus v6 requires exactly one initial interaction."
    ),
    SessionPromotionErrorCode.STRUCTURED_OUTPUT_UNSUPPORTED: (
        "Structured replay requires a tool-free single invocation and a trusted eval target."
    ),
    SessionPromotionErrorCode.STRUCTURED_CONTRACT_UNAVAILABLE: (
        "The captured structured output contract or tool ceiling is unavailable."
    ),
    SessionPromotionErrorCode.STRUCTURED_TARGET_MISMATCH: (
        "The target must request the original structured output contract with an explicit "
        "empty tool ceiling and no bootstrap messages."
    ),
    SessionPromotionErrorCode.INPUT_EVIDENCE_UNAVAILABLE: (
        "The session has no runtime-attested fresh-input boundary."
    ),
    SessionPromotionErrorCode.INPUT_EVIDENCE_INCONSISTENT: (
        "The runtime promotion attestation does not match the captured trajectory."
    ),
    SessionPromotionErrorCode.INPUT_MESSAGE_COUNT_UNSUPPORTED: (
        "Portable corpus v6 requires one or more bounded initial user messages."
    ),
    SessionPromotionErrorCode.INPUT_ROLE_UNSUPPORTED: (
        "Portable corpus v6 accepts only caller-supplied user messages."
    ),
    SessionPromotionErrorCode.INPUT_PART_UNSUPPORTED: (
        "Portable corpus v6 requires exactly one text part per caller-supplied message."
    ),
    SessionPromotionErrorCode.INPUT_LIMIT_EXCEEDED: (
        "The initial input exceeds a portable corpus v6 limit."
    ),
    SessionPromotionErrorCode.INPUT_REDACTION_FAILED: (
        "The initial input could not cross the application redaction boundary."
    ),
}


class SessionPromotionError(RuntimeError):
    """Typed fail-closed rejection from the pure promotion contract."""

    def __init__(self, code: SessionPromotionErrorCode) -> None:
        if not isinstance(code, SessionPromotionErrorCode):
            raise TypeError("code must be a SessionPromotionErrorCode.")
        self.code = code
        super().__init__(_PROMOTION_ERROR_MESSAGES[code])


_APPROVAL_EVENT_TYPES = frozenset(
    {
        EventType.TOOL_CALL_APPROVAL_REQUESTED,
        EventType.TOOL_CALL_APPROVED,
        EventType.TOOL_CALL_APPROVAL_DENIED,
        EventType.TOOL_CALL_APPROVAL_EXPIRED,
    }
)
_QUEUED_INPUT_EVENT_TYPES = frozenset(
    {
        EventType.SESSION_MESSAGE_QUEUED,
        EventType.SESSION_MESSAGE_DELIVERED,
    }
)
_STRUCTURED_OUTPUT_EVENT_TYPES = frozenset(
    {
        EventType.STRUCTURED_OUTPUT_VALIDATING,
        EventType.STRUCTURED_OUTPUT_VALIDATED,
        EventType.STRUCTURED_OUTPUT_FAILED,
        EventType.STRUCTURED_OUTPUT_RETRY,
    }
)


def _promotion_error(code: SessionPromotionErrorCode) -> SessionPromotionError:
    return SessionPromotionError(code)


def _validate_eligible_tree(trajectory: Trajectory) -> None:
    if trajectory.children_incomplete:
        raise _promotion_error(SessionPromotionErrorCode.DESCENDANT_EVIDENCE_UNSUPPORTED)
    for child in trajectory.children:
        if child.session is None or child.session.status not in {
            SessionStatus.COMPLETED,
            SessionStatus.FAILED,
        }:
            raise _promotion_error(SessionPromotionErrorCode.DESCENDANT_EVIDENCE_UNSUPPORTED)
        _validate_eligible_tree(child)


def _validate_caller_replay_phases(trajectory: Trajectory) -> None:
    """Reject caller-driven phases that a one-input portable corpus cannot replay."""

    event_types = tuple(event.type for event in trajectory.events)
    if any(event_type in _APPROVAL_EVENT_TYPES for event_type in event_types):
        raise _promotion_error(SessionPromotionErrorCode.APPROVAL_CONTINUATION_UNSUPPORTED)
    if EventType.SESSION_RESUMED in event_types:
        raise _promotion_error(SessionPromotionErrorCode.SESSION_RESUME_UNSUPPORTED)
    if any(event_type in _QUEUED_INPUT_EVENT_TYPES for event_type in event_types):
        raise _promotion_error(SessionPromotionErrorCode.QUEUED_INPUT_UNSUPPORTED)
    interaction_starts = event_types.count(EventType.INTERACTION_STARTED)
    if (
        interaction_starts != 1
        or EventType.INTERACTION_RESUMED in event_types
        or EventType.INTERACTION_PAUSED in event_types
    ):
        raise _promotion_error(SessionPromotionErrorCode.LATER_INTERACTION_UNSUPPORTED)
    for child in trajectory.children:
        _validate_caller_replay_phases(child)


def _initial_source_messages(
    trajectory: Trajectory,
    count: int,
    start_index: int,
) -> tuple[Message, ...]:
    transcript = trajectory.transcript
    end = start_index + count
    if end > len(transcript):
        raise _promotion_error(SessionPromotionErrorCode.INPUT_EVIDENCE_INCONSISTENT)
    return transcript[start_index:end]


def _validated_trajectory_for_promotion(trajectory: Trajectory) -> Trajectory:
    """Rebuild untrusted public state while retaining exact private capture facts."""

    if type(trajectory) is not Trajectory:
        raise TypeError("trajectory must be an exact Trajectory.")
    try:
        attestation = (
            trajectory.initial_input_message_start_index,
            trajectory.initial_input_message_count,
            trajectory.initial_input_messages_sha256,
            trajectory.input_redactions_applied,
            trajectory.structured_output_requested,
        )
        capture_sha256 = trajectory._promotion_capture_sha256
        start_index, count, messages_sha256, redactions_applied, structured_output = attestation
        attestation_present = tuple(value is not None for value in attestation)
        if start_index is not None and type(start_index) is not int:
            raise TypeError("initial input message start index is malformed")
        if count is not None and type(count) is not int:
            raise TypeError("initial input message count is malformed")
        if messages_sha256 is not None and (
            type(messages_sha256) is not str
            or len(messages_sha256) != 64
            or any(character not in "0123456789abcdef" for character in messages_sha256)
        ):
            raise TypeError("initial input message digest is malformed")
        if redactions_applied is not None and type(redactions_applied) is not bool:
            raise TypeError("initial input redaction evidence is malformed")
        if structured_output is not None and type(structured_output) is not bool:
            raise TypeError("initial structured-output evidence is malformed")
        if capture_sha256 is not None and (
            type(capture_sha256) is not str
            or len(capture_sha256) != 64
            or any(character not in "0123456789abcdef" for character in capture_sha256)
        ):
            raise TypeError("promotion capture digest is malformed")

        # Convert the complete tree to plain field input once. Passing nested
        # Trajectory instances back through `revalidate_instances="always"`
        # would repeatedly rebuild accepted subtrees at each ancestor.
        validated = Trajectory.model_validate(_model_instance_python_input(trajectory))
        _validate_trajectory_record_contract(validated)
        # Reattach the candidate facts only to the freshly revalidated instance
        # used to recompute the binding. A mismatch discards this local object.
        validated._initial_input_message_start_index = start_index
        validated._initial_input_message_count = count
        validated._initial_input_messages_sha256 = messages_sha256
        validated._input_redactions_applied = redactions_applied
        validated._structured_output_requested = structured_output
        validated_capture_sha256 = (
            _trajectory_promotion_capture_sha256(validated)
            if capture_sha256 is not None and all(attestation_present)
            else None
        )
    except (AttributeError, KeyError, RecursionError, TypeError, UnicodeError, ValueError) as exc:
        raise _promotion_error(SessionPromotionErrorCode.INVALID_TRAJECTORY) from exc

    if capture_sha256 is None:
        if any(attestation_present):
            raise _promotion_error(SessionPromotionErrorCode.INPUT_EVIDENCE_INCONSISTENT)
    elif not all(attestation_present) or validated_capture_sha256 != capture_sha256:
        raise _promotion_error(SessionPromotionErrorCode.INPUT_EVIDENCE_INCONSISTENT)

    validated._initial_input_message_start_index = start_index
    validated._initial_input_message_count = count
    validated._initial_input_messages_sha256 = messages_sha256
    validated._input_redactions_applied = redactions_applied
    validated._structured_output_requested = structured_output
    validated._promotion_capture_sha256 = capture_sha256
    return validated


def _sanitized_user_messages(
    app: CayuApp,
    messages: tuple[Message, ...],
) -> tuple[tuple[CorpusUserMessageSpec, ...], bool]:
    sanitized: list[CorpusUserMessageSpec] = []
    redactions_applied = False
    for message in messages:
        if message.role != MessageRole.USER:
            raise _promotion_error(SessionPromotionErrorCode.INPUT_ROLE_UNSUPPORTED)
        # Corpus v2 has one text field per user message. Multiple provider input
        # blocks are not portably equivalent: some adapters preserve the blocks,
        # while others insert separators. Reject instead of silently collapsing
        # a production prompt into different replay input.
        if len(message.content) != 1 or type(message.content[0]) is not TextPart:
            raise _promotion_error(SessionPromotionErrorCode.INPUT_PART_UNSUPPORTED)
        text = message.content[0].text
        try:
            redacted = app.redact_json(text)
        except Exception as exc:
            raise _promotion_error(SessionPromotionErrorCode.INPUT_REDACTION_FAILED) from exc
        if type(redacted) is not str:
            raise _promotion_error(SessionPromotionErrorCode.INPUT_REDACTION_FAILED)
        redactions_applied = redactions_applied or redacted != text
        try:
            sanitized.append(CorpusUserMessageSpec(text=redacted))
        except ValueError as exc:
            raise _promotion_error(SessionPromotionErrorCode.INPUT_LIMIT_EXCEEDED) from exc
    return tuple(sanitized), redactions_applied


def _structured_replay_revision(
    trajectory: Trajectory,
    target: CorpusTarget | None,
    *,
    admitted_input: RunInputSpec | None = None,
) -> str:
    from cayu.evals.execution import _matches_structured_replay
    from cayu.execution_profiles import (
        ExecutionProfileComponentClass,
        direct_tool_capability_ceiling_component,
    )
    from cayu.sessions._execution_profile_checkpoint import execution_profile_from_session_metadata
    from cayu.tools.exposure import tool_capability_ceiling_from_session_metadata

    session = trajectory.session
    if (
        (target is None and admitted_input is None)
        or session is None
        or not trajectory.structured_output_requested
        or trajectory.children
        or trajectory.initial_input_message_count != 1
        or session.status != SessionStatus.COMPLETED
        or not any(
            event.type == EventType.STRUCTURED_OUTPUT_VALIDATED for event in trajectory.events
        )
    ):
        raise _promotion_error(SessionPromotionErrorCode.STRUCTURED_OUTPUT_UNSUPPORTED)
    try:
        ceiling = tool_capability_ceiling_from_session_metadata(session.metadata)
        profile = execution_profile_from_session_metadata(session.metadata)
        component = profile.component(ExecutionProfileComponentClass.STRUCTURED_OUTPUT)
    except (KeyError, TypeError, ValueError) as exc:
        raise _promotion_error(SessionPromotionErrorCode.STRUCTURED_CONTRACT_UNAVAILABLE) from exc
    if ceiling.tool_names or profile.component(
        ExecutionProfileComponentClass.TOOL_VIEW_GRANTS
    ) != direct_tool_capability_ceiling_component(()):
        raise _promotion_error(SessionPromotionErrorCode.STRUCTURED_OUTPUT_UNSUPPORTED)
    if component.fingerprint is None:
        raise _promotion_error(SessionPromotionErrorCode.STRUCTURED_CONTRACT_UNAVAILABLE)
    revision = f"sha256:{component.fingerprint}"
    if admitted_input is not None:
        if admitted_input.structured_output_revision != revision:
            raise _promotion_error(SessionPromotionErrorCode.STRUCTURED_TARGET_MISMATCH)
    elif any(event.type == EventType.MODEL_HOSTED_TOOL_CALL for event in trajectory.events):
        raise _promotion_error(SessionPromotionErrorCode.STRUCTURED_OUTPUT_UNSUPPORTED)
    elif (
        target is None
        or target.request_base.agent_name != session.agent_name
        or not _matches_structured_replay(target, revision)
    ):
        raise _promotion_error(SessionPromotionErrorCode.STRUCTURED_TARGET_MISMATCH)
    return revision


def _promotable_run_input_from_validated(
    app: CayuApp,
    trajectory: Trajectory,
    *,
    source_agent_name: str,
    replay_target: CorpusTarget | None = None,
    admitted_input: RunInputSpec | None = None,
) -> PromotableRunInputV1:
    source_agent_name = _bounded_durable_text(
        source_agent_name,
        "source_agent_name",
        max_chars=256,
        nonblank=True,
        clean=True,
    )
    session = trajectory.session
    if session is None or session.status not in {SessionStatus.COMPLETED, SessionStatus.FAILED}:
        raise _promotion_error(SessionPromotionErrorCode.ROOT_STATUS_UNSUPPORTED)
    if session.agent_name != source_agent_name:
        raise _promotion_error(SessionPromotionErrorCode.SOURCE_AGENT_MISMATCH)
    _validate_eligible_tree(trajectory)
    _validate_caller_replay_phases(trajectory)

    event_types = tuple(event.type for event in trajectory.events)
    if (
        trajectory.structured_output_requested is None
        or trajectory.input_redactions_applied is None
    ):
        raise _promotion_error(SessionPromotionErrorCode.INPUT_EVIDENCE_UNAVAILABLE)
    output_revision = None
    if trajectory.structured_output_requested or any(
        event_type in _STRUCTURED_OUTPUT_EVENT_TYPES for event_type in event_types
    ):
        output_revision = _structured_replay_revision(
            trajectory, replay_target, admitted_input=admitted_input
        )

    input_count = trajectory.initial_input_message_count
    input_start_index = trajectory.initial_input_message_start_index
    if input_count is None or input_start_index is None:
        raise _promotion_error(SessionPromotionErrorCode.INPUT_EVIDENCE_UNAVAILABLE)
    if not 1 <= input_count <= EVAL_CORPUS_MAX_MESSAGES_PER_CASE:
        raise _promotion_error(SessionPromotionErrorCode.INPUT_MESSAGE_COUNT_UNSUPPORTED)
    if input_start_index < 0:
        raise _promotion_error(SessionPromotionErrorCode.INPUT_EVIDENCE_INCONSISTENT)
    source_messages = _initial_source_messages(
        trajectory,
        input_count,
        input_start_index,
    )
    input_messages_sha256 = trajectory.initial_input_messages_sha256
    if input_messages_sha256 is None:
        raise _promotion_error(SessionPromotionErrorCode.INPUT_EVIDENCE_UNAVAILABLE)
    if session_input_messages_sha256(source_messages) != input_messages_sha256:
        raise _promotion_error(SessionPromotionErrorCode.INPUT_EVIDENCE_INCONSISTENT)
    messages, redactions_applied = _sanitized_user_messages(app, source_messages)
    try:
        return PromotableRunInputV1.create(
            messages=messages,
            structured_output_revision=output_revision,
            redactions_applied=(redactions_applied or bool(trajectory.input_redactions_applied)),
        )
    except ValueError as exc:
        raise _promotion_error(SessionPromotionErrorCode.INPUT_LIMIT_EXCEEDED) from exc


def promotable_run_input(
    app: CayuApp,
    trajectory: Trajectory,
    *,
    source_agent_name: str,
    replay_target: CorpusTarget | None = None,
) -> PromotableRunInputV1:
    """Return safe initial input only when one trajectory is honestly replayable in v1."""

    if not isinstance(app, CayuApp):
        raise TypeError("app must be a CayuApp.")
    validated_trajectory = _validated_trajectory_for_promotion(trajectory)
    return _promotable_run_input_from_validated(
        app,
        validated_trajectory,
        source_agent_name=source_agent_name,
        replay_target=replay_target,
    )


def _safe_candidate_text(
    app: CayuApp,
    value: str,
    field_name: str,
    *,
    max_chars: int,
) -> str:
    validated = _bounded_durable_text(
        value,
        field_name,
        max_chars=max_chars,
        nonblank=True,
        clean=True,
    )
    try:
        redacted = app.redact_json(validated)
    except Exception as exc:
        raise ValueError(
            f"{field_name} could not cross the application redaction boundary."
        ) from exc
    if type(redacted) is not str or redacted != validated:
        raise ValueError(f"{field_name} contains a workload secret.")
    return validated


def _safe_portable_id(app: CayuApp, value: str, field_name: str) -> str:
    validated = _portable_id(value, field_name)
    return _safe_candidate_text(
        app,
        validated,
        field_name,
        max_chars=128,
    )


def _safe_pricing_profile_identity(
    app: CayuApp,
    identity: PricingProfileIdentityV1 | None,
) -> PricingProfileIdentityV1 | None:
    if identity is None:
        return None
    validated = _validate_exact_model(
        identity,
        PricingProfileIdentityV1,
        "pricing_profile",
    )
    _safe_candidate_text(
        app,
        validated.price_book_version,
        "pricing_profile.price_book_version",
        max_chars=256,
    )
    _safe_candidate_text(
        app,
        validated.generated_at,
        "pricing_profile.generated_at",
        max_chars=256,
    )
    for index, currency in enumerate(validated.currencies):
        _safe_candidate_text(
            app,
            currency,
            f"pricing_profile.currencies[{index}]",
            max_chars=16,
        )
    return validated


def _default_suite_id(target_key: str) -> str:
    readable = f"{target_key}.regressions"
    if len(readable) <= 128:
        return readable
    digest = hashlib.sha256(target_key.encode("ascii")).hexdigest()
    return f"regressions-{digest}"


def _default_case_id(
    target_key: str,
    source: EvaluationSourceIdentityV1,
    input_revision: str,
) -> str:
    identity = {
        "target_key": target_key,
        "source": source.model_dump(mode="json"),
        "input_revision": _sha256_revision(input_revision, "input_revision"),
    }
    digest = hashlib.sha256(
        canonical_durable_json_bytes(identity, "promotion case identity")
    ).hexdigest()
    return f"case-{digest}"


def _default_captured_case_id(
    target_key: str,
    source: EvaluationSourceIdentityV1,
) -> str:
    identity = {
        "target_key": target_key,
        "source": source.model_dump(mode="json"),
    }
    digest = hashlib.sha256(
        canonical_durable_json_bytes(identity, "captured evaluation case identity")
    ).hexdigest()
    return f"case-{digest}"


def build_captured_evaluation_candidate(
    app: CayuApp,
    trajectory: Trajectory,
    *,
    target_key: str,
    source_agent_name: str,
    application_release_id: str,
    evidence_policy: EvaluationEvidencePolicySpec,
    pricing: PriceBook | None = None,
    source_label: str | None = None,
    project_root: str | Path | None = None,
) -> CapturedEvaluationCandidateV1:
    """Build a deterministic assertion contract without requiring replay input."""

    if not isinstance(app, CayuApp):
        raise TypeError("app must be a CayuApp.")
    validated_trajectory = _validated_trajectory_for_promotion(trajectory)
    session = validated_trajectory.session
    if session is None or session.status not in {SessionStatus.COMPLETED, SessionStatus.FAILED}:
        raise _promotion_error(SessionPromotionErrorCode.ROOT_STATUS_UNSUPPORTED)
    _validate_eligible_tree(validated_trajectory)
    validated_target_key = _safe_portable_id(app, target_key, "target_key")
    safe_source_agent_name = _safe_candidate_text(
        app,
        source_agent_name,
        "source_agent_name",
        max_chars=256,
    )
    if session.agent_name != safe_source_agent_name:
        raise _promotion_error(SessionPromotionErrorCode.SOURCE_AGENT_MISMATCH)
    safe_release_id = _safe_candidate_text(
        app,
        application_release_id,
        "application_release_id",
        max_chars=256,
    )
    safe_source_label = (
        None
        if source_label is None
        else _safe_candidate_text(
            app,
            source_label,
            "source_label",
            max_chars=256,
        )
    )
    validated_policy = _validate_exact_model(
        evidence_policy,
        EvaluationEvidencePolicySpec,
        "evidence_policy",
    )
    evidence = project_assertion_evidence_view(
        app,
        validated_trajectory,
        evidence_policy=validated_policy,
    )
    manifest = app.describe(project_root=project_root)
    pricing_profile = _safe_pricing_profile_identity(
        app,
        None if pricing is None else pricing_profile_identity(pricing),
    )
    source = CapturedEvaluationSourceV1(
        source_agent_name=safe_source_agent_name,
        application_release_id=safe_release_id,
        app_manifest_schema_version=manifest.schema_version,
        app_manifest_fingerprint=manifest.fingerprint,
        evidence_revision=evidence.revision,
        evidence_policy_revision=validated_policy.revision,
        pricing_profile_fingerprint=(
            None if pricing_profile is None else pricing_profile.fingerprint
        ),
        source_label=safe_source_label,
    )
    suite_id = _safe_portable_id(
        app,
        _default_suite_id(validated_target_key),
        "suite.id",
    )
    suite = EvalSuiteSpec.create(
        id=suite_id,
        name=_safe_candidate_text(
            app,
            f"{validated_target_key} regressions",
            "suite.name",
            max_chars=EVAL_CORPUS_MAX_NAME_CHARS,
        ),
        description="Regression expectations evaluated from bounded Cayu evidence.",
    )
    case_id = _default_captured_case_id(validated_target_key, source.case_source())
    case = EvalCaseSpec.create(
        id=case_id,
        suite_id=suite.id,
        name=(
            safe_source_label
            if safe_source_label is not None
            else f"Captured evaluation {case_id.removeprefix('case-')[:12]}"
        ),
        description="Historical evaluation derived from public-safe captured evidence.",
        source=source.case_source(),
        input=None,
        assertions=(
            RootStatusAssertionSpec(
                id="root-status",
                description="The root session should complete successfully.",
                expected=SessionStatus.COMPLETED.value,
            ),
        ),
    )
    return CapturedEvaluationCandidateV1.create(
        target_key=validated_target_key,
        source=source,
        evidence_policy=validated_policy,
        pricing_profile=pricing_profile,
        evidence=evidence,
        suite=suite,
        case=case,
    )


def score_captured_evaluation_candidate(
    app: CayuApp,
    trajectory: Trajectory,
    candidate: CapturedEvaluationCandidateV1,
    *,
    target_key: str,
    source_agent_name: str,
    application_release_id: str,
    pricing: PriceBook | None = None,
    project_root: str | Path | None = None,
) -> CapturedRunScoreV1:
    """Score reviewed assertions solely against the retained evidence snapshot."""

    if not isinstance(app, CayuApp):
        raise TypeError("app must be a CayuApp.")
    validated_trajectory = _validated_trajectory_for_promotion(trajectory)
    _validate_eligible_tree(validated_trajectory)
    validated_candidate = _validate_exact_model(
        candidate,
        CapturedEvaluationCandidateV1,
        "candidate",
    )
    validated_target_key = _safe_portable_id(app, target_key, "target_key")
    if validated_candidate.target_key != validated_target_key:
        raise ValueError("Captured candidate target does not match the configured target.")
    safe_source_agent_name = _safe_candidate_text(
        app,
        source_agent_name,
        "source_agent_name",
        max_chars=256,
    )
    session = validated_trajectory.session
    if (
        session is None
        or session.status not in {SessionStatus.COMPLETED, SessionStatus.FAILED}
        or session.agent_name != safe_source_agent_name
        or validated_candidate.source.source_agent_name != safe_source_agent_name
    ):
        raise ValueError("Captured candidate source agent no longer matches the session.")
    safe_release_id = _safe_candidate_text(
        app,
        application_release_id,
        "application_release_id",
        max_chars=256,
    )
    if validated_candidate.source.application_release_id != safe_release_id:
        raise ValueError("Captured candidate release does not match the configured release.")
    manifest = app.describe(project_root=project_root)
    if (
        validated_candidate.source.app_manifest_schema_version != manifest.schema_version
        or validated_candidate.source.app_manifest_fingerprint != manifest.fingerprint
    ):
        raise ValueError("Captured candidate app manifest no longer matches the application.")
    baseline_evidence = project_assertion_evidence_view(
        app,
        validated_trajectory,
        evidence_policy=validated_candidate.evidence_policy,
    )
    if baseline_evidence != validated_candidate.evidence:
        raise ValueError("Captured candidate evidence changed; build a new candidate.")

    if pricing is None:
        validated_pricing = None
    else:
        pricing_identity = _safe_pricing_profile_identity(
            app,
            pricing_profile_identity(pricing),
        )
        if validated_candidate.pricing_profile != pricing_identity:
            raise ValueError("Captured candidate pricing profile no longer matches.")
        validated_pricing = pricing
    return _score_retained_evidence(
        app, validated_trajectory, validated_candidate, validated_pricing
    )


def _score_admitted_capture(
    app: CayuApp,
    trajectory: Trajectory,
    reviewed: CapturedEvaluationCandidateV1,
    corpus: EvalCorpusDocument,
    pricing: PriceBook | None,
) -> CapturedRunScoreV1:
    """Recover the result identity of an exact retry, never executable authority.

    The admitted run pins a one-case corpus. Recheck the session's input and
    provenance against that corpus, independently of today's target settings.
    """
    (case,) = corpus.cases
    (suite,) = corpus.suites
    if case.input is None:
        raise ValueError("Admitted capture has no runnable input.")
    validated = _validated_trajectory_for_promotion(trajectory)
    original = _promotable_run_input_from_validated(
        app,
        validated,
        source_agent_name=reviewed.source.source_agent_name,
        admitted_input=case.input,
    )
    if original.to_run_input_spec() != case.input:
        raise ValueError("Admitted capture no longer matches the session input.")
    source = PromotionSourceV1(
        **reviewed.source.model_dump(mode="python"),
        input_revision=original.revision,
        structured_output_revision=original.structured_output_revision,
        input_redactions_applied=original.redactions_applied,
    )
    candidate = PromotionCandidateV1.create(
        target_key=reviewed.target_key,
        source=source,
        evidence_policy=reviewed.evidence_policy,
        pricing_profile=reviewed.pricing_profile,
        evidence=reviewed.evidence,
        suite=suite,
        case=case,
    )
    return _score_retained_evidence(app, validated, candidate, pricing)


def _score_retained_evidence(
    app: CayuApp,
    validated_trajectory: Trajectory,
    validated_candidate: CapturedEvaluationCandidateV1 | PromotionCandidateV1,
    validated_pricing: PriceBook | None,
) -> CapturedRunScoreV1:
    cost_currencies = tuple(
        sorted(
            {
                assertion.currency
                for assertion in validated_candidate.case.assertions
                if type(assertion) is MaxEstimatedCostAssertionSpec
            }
        )
    )
    scored_evidence = (
        validated_candidate.evidence
        if not cost_currencies
        else project_assertion_evidence_view(
            app,
            validated_trajectory,
            evidence_policy=validated_candidate.evidence_policy,
            pricing=validated_pricing,
            cost_currencies=cost_currencies,
        )
    )
    internal_results = evaluate_assertion_specs(
        validated_candidate.case.assertions,
        scored_evidence,
    )
    published_results = tuple(
        _published_assertion(spec, result)
        for spec, result in zip(
            validated_candidate.case.assertions,
            internal_results,
            strict=True,
        )
    )
    return CapturedRunScoreV1.create(
        candidate=validated_candidate,
        evidence=scored_evidence,
        assertions=published_results,
    )


def corpus_from_captured_evaluation_candidate(
    candidate: CapturedEvaluationCandidateV1,
) -> EvalCorpusDocument:
    """Build the immutable captured-only corpus represented by a candidate."""

    validated = _validate_exact_model(
        candidate,
        CapturedEvaluationCandidateV1,
        "candidate",
    )
    return EvalCorpusDocument.create(
        target_key=validated.target_key,
        evidence_policy=validated.evidence_policy,
        pricing_profile=validated.pricing_profile,
        suites=(validated.suite,),
        cases=(_corpus_case(validated.case),),
    )


def runnable_promotion_candidate(
    captured: CapturedEvaluationCandidateV1,
    runnable_baseline: PromotionCandidateV1,
    *,
    trial_request: TrialRequestSpec | None = None,
) -> PromotionCandidateV1:
    """Transfer a reviewed captured contract onto server-reconstructed safe input.

    The operator-authored suite, case, and assertions remain unchanged. Only the
    server-owned replay source and its attested input come from the current
    runnable baseline; this prevents a browser from manufacturing executable
    session input or changing provenance.
    """

    validated_captured = _validate_exact_model(
        captured,
        CapturedEvaluationCandidateV1,
        "captured",
    )
    validated_baseline = _validate_exact_model(
        runnable_baseline,
        PromotionCandidateV1,
        "runnable_baseline",
    )
    if trial_request is None:
        validated_trial_request = TrialRequestSpec()
    elif type(trial_request) is TrialRequestSpec:
        validated_trial_request = TrialRequestSpec.model_validate(
            _model_python_input(trial_request)
        )
    else:
        raise TypeError("trial_request must be an exact TrialRequestSpec or None.")
    captured_source = validated_captured.source
    runnable_source = validated_baseline.source
    if (
        validated_captured.target_key != validated_baseline.target_key
        or validated_captured.evidence_policy != validated_baseline.evidence_policy
        or validated_captured.pricing_profile != validated_baseline.pricing_profile
        or validated_captured.evidence != validated_baseline.evidence
        or captured_source.source_agent_name != runnable_source.source_agent_name
        or captured_source.application_release_id != runnable_source.application_release_id
        or captured_source.app_manifest_schema_version
        != runnable_source.app_manifest_schema_version
        or captured_source.app_manifest_fingerprint != runnable_source.app_manifest_fingerprint
        or captured_source.evidence_revision != runnable_source.evidence_revision
        or captured_source.evidence_policy_revision != runnable_source.evidence_policy_revision
        or captured_source.pricing_profile_fingerprint
        != runnable_source.pricing_profile_fingerprint
        or captured_source.source_label != runnable_source.source_label
    ):
        raise ValueError("Captured evaluation does not match the runnable baseline.")
    if validated_baseline.case.input is None:
        raise ValueError("Runnable baseline does not contain attested input.")
    suite = EvalSuiteSpec.create(
        id=validated_captured.suite.id,
        name=validated_captured.suite.name,
        description=validated_captured.suite.description,
        trial_request=validated_trial_request,
    )
    case = EvalCaseSpec.create(
        id=validated_captured.case.id,
        suite_id=suite.id,
        name=validated_captured.case.name,
        description=validated_captured.case.description,
        source=runnable_source.case_source(),
        input=validated_baseline.case.input,
        assertions=validated_captured.case.assertions,
    )
    return PromotionCandidateV1.create(
        target_key=validated_captured.target_key,
        source=runnable_source,
        evidence_policy=validated_captured.evidence_policy,
        pricing_profile=validated_captured.pricing_profile,
        evidence=validated_captured.evidence,
        suite=suite,
        case=case,
    )


def export_captured_evaluation_corpus(
    candidate: CapturedEvaluationCandidateV1,
) -> bytes:
    corpus = corpus_from_captured_evaluation_candidate(candidate)
    return eval_corpus_to_json(corpus).encode("utf-8")


def build_promotion_candidate(
    app: CayuApp,
    trajectory: Trajectory,
    *,
    target_key: str,
    source_agent_name: str,
    application_release_id: str,
    evidence_policy: EvaluationEvidencePolicySpec,
    pricing: PriceBook | None = None,
    source_label: str | None = None,
    project_root: str | Path | None = None,
    replay_target: CorpusTarget | None = None,
) -> PromotionCandidateV1:
    """Build one deterministic, public-safe candidate from eligible terminal evidence."""

    if not isinstance(app, CayuApp):
        raise TypeError("app must be a CayuApp.")
    validated_trajectory = _validated_trajectory_for_promotion(trajectory)
    validated_target_key = _safe_portable_id(app, target_key, "target_key")
    safe_source_agent_name = _safe_candidate_text(
        app,
        source_agent_name,
        "source_agent_name",
        max_chars=256,
    )
    validated_policy = _validate_exact_model(
        evidence_policy,
        EvaluationEvidencePolicySpec,
        "evidence_policy",
    )
    safe_release_id = _safe_candidate_text(
        app,
        application_release_id,
        "application_release_id",
        max_chars=256,
    )
    safe_source_label = (
        None
        if source_label is None
        else _safe_candidate_text(
            app,
            source_label,
            "source_label",
            max_chars=256,
        )
    )
    run_input = _promotable_run_input_from_validated(
        app,
        validated_trajectory,
        source_agent_name=safe_source_agent_name,
        replay_target=replay_target,
    )
    evidence = project_assertion_evidence_view(
        app,
        validated_trajectory,
        evidence_policy=validated_policy,
    )
    manifest = app.describe(project_root=project_root)
    pricing_profile = _safe_pricing_profile_identity(
        app,
        None if pricing is None else pricing_profile_identity(pricing),
    )
    source = PromotionSourceV1(
        source_agent_name=safe_source_agent_name,
        application_release_id=safe_release_id,
        app_manifest_schema_version=manifest.schema_version,
        app_manifest_fingerprint=manifest.fingerprint,
        input_revision=run_input.revision,
        structured_output_revision=run_input.structured_output_revision,
        input_redactions_applied=run_input.redactions_applied,
        evidence_revision=evidence.revision,
        evidence_policy_revision=validated_policy.revision,
        pricing_profile_fingerprint=(
            None if pricing_profile is None else pricing_profile.fingerprint
        ),
        source_label=safe_source_label,
    )
    case_source = source.case_source()
    suite_id = _safe_portable_id(
        app,
        _default_suite_id(validated_target_key),
        "suite.id",
    )
    suite_name = _safe_candidate_text(
        app,
        f"{validated_target_key} regressions",
        "suite.name",
        max_chars=EVAL_CORPUS_MAX_NAME_CHARS,
    )
    suite = EvalSuiteSpec.create(
        id=suite_id,
        name=suite_name,
        description="Regression cases promoted from bounded Cayu production evidence.",
    )
    case_id = _default_case_id(
        validated_target_key,
        case_source,
        source.input_revision,
    )
    case = EvalCaseSpec.create(
        id=case_id,
        suite_id=suite.id,
        name=(
            safe_source_label
            if safe_source_label is not None
            else f"Captured regression {case_id.removeprefix('case-')[:12]}"
        ),
        description="Editable regression candidate derived from public-safe captured evidence.",
        source=case_source,
        input=run_input.to_run_input_spec(),
        assertions=(
            RootStatusAssertionSpec(
                id="session-completed",
                description="The regression must complete successfully.",
                expected="completed",
            ),
        ),
    )
    return PromotionCandidateV1.create(
        target_key=validated_target_key,
        source=source,
        evidence_policy=validated_policy,
        pricing_profile=pricing_profile,
        evidence=evidence,
        suite=suite,
        case=case,
    )


def score_promotion_candidate(
    app: CayuApp,
    trajectory: Trajectory,
    candidate: PromotionCandidateV1,
    *,
    target_key: str,
    source_agent_name: str,
    application_release_id: str,
    pricing: PriceBook | None = None,
    project_root: str | Path | None = None,
    replay_target: CorpusTarget | None = None,
) -> CapturedRunScoreV1:
    """Score one reviewed candidate through the existing portable assertion engine."""

    if not isinstance(app, CayuApp):
        raise TypeError("app must be a CayuApp.")
    validated_trajectory = _validated_trajectory_for_promotion(trajectory)
    validated_candidate = _validate_exact_model(
        candidate,
        PromotionCandidateV1,
        "candidate",
    )
    validated_target_key = _safe_portable_id(app, target_key, "target_key")
    if validated_candidate.target_key != validated_target_key:
        raise ValueError("Promotion candidate target does not match the configured target.")
    safe_source_agent_name = _safe_candidate_text(
        app,
        source_agent_name,
        "source_agent_name",
        max_chars=256,
    )
    if validated_candidate.source.source_agent_name != safe_source_agent_name:
        raise ValueError(
            "Promotion candidate source agent does not match the configured source agent."
        )
    safe_release_id = _safe_candidate_text(
        app,
        application_release_id,
        "application_release_id",
        max_chars=256,
    )
    if validated_candidate.source.application_release_id != safe_release_id:
        raise ValueError("Promotion candidate release does not match the configured release.")
    current_run_input = _promotable_run_input_from_validated(
        app,
        validated_trajectory,
        source_agent_name=safe_source_agent_name,
        replay_target=replay_target,
    )
    if (
        validated_candidate.case.input is None
        or validated_candidate.case.input.structured_output_revision
        != current_run_input.structured_output_revision
        or validated_candidate.source.input_revision != current_run_input.revision
        or validated_candidate.source.input_redactions_applied
        != current_run_input.redactions_applied
    ):
        raise ValueError("Promotion candidate input evidence changed; build a new candidate.")
    if validated_candidate.source.source_label is not None:
        _safe_candidate_text(
            app,
            validated_candidate.source.source_label,
            "source_label",
            max_chars=256,
        )
    _safe_portable_id(app, validated_candidate.suite.id, "suite.id")
    _safe_candidate_text(
        app,
        validated_candidate.suite.name,
        "suite.name",
        max_chars=EVAL_CORPUS_MAX_NAME_CHARS,
    )
    _safe_pricing_profile_identity(app, validated_candidate.pricing_profile)
    manifest = app.describe(project_root=project_root)
    if (
        validated_candidate.source.app_manifest_schema_version != manifest.schema_version
        or validated_candidate.source.app_manifest_fingerprint != manifest.fingerprint
    ):
        raise ValueError("Promotion candidate app manifest no longer matches the application.")
    baseline_evidence = project_assertion_evidence_view(
        app,
        validated_trajectory,
        evidence_policy=validated_candidate.evidence_policy,
    )
    if baseline_evidence != validated_candidate.evidence:
        raise ValueError("Promotion candidate evidence changed; build a new candidate.")

    if pricing is None:
        validated_pricing = None
    else:
        pricing_identity = _safe_pricing_profile_identity(
            app,
            pricing_profile_identity(pricing),
        )
        if validated_candidate.pricing_profile is None:
            raise ValueError("Promotion candidate does not declare a pricing profile.")
        if pricing_identity != validated_candidate.pricing_profile:
            raise ValueError("Promotion candidate pricing profile no longer matches.")
        validated_pricing = pricing
    return _score_retained_evidence(
        app, validated_trajectory, validated_candidate, validated_pricing
    )


def corpus_from_promotion_candidate(
    candidate: PromotionCandidateV1,
) -> EvalCorpusDocument:
    """Build the exact one-case corpus represented by a reviewed candidate."""

    validated_candidate = _validate_exact_model(
        candidate,
        PromotionCandidateV1,
        "candidate",
    )
    return EvalCorpusDocument.create(
        target_key=validated_candidate.target_key,
        evidence_policy=validated_candidate.evidence_policy,
        pricing_profile=validated_candidate.pricing_profile,
        suites=(validated_candidate.suite,),
        cases=(_corpus_case(validated_candidate.case),),
    )


def export_promotion_corpus(candidate: PromotionCandidateV1) -> bytes:
    """Return canonical UTF-8 corpus bytes for one reviewed candidate."""

    corpus = corpus_from_promotion_candidate(candidate)
    return eval_corpus_to_json(corpus).encode("utf-8")

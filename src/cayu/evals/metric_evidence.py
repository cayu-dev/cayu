"""Restricted local evidence. A digest establishes consistency, never source authority."""

from __future__ import annotations

import hashlib
import json
import os
import stat
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction
from functools import cache, cached_property, wraps
from pathlib import Path
from typing import Annotated, Any, Literal, ParamSpec, Self, TypeVar

from pydantic import (
    AfterValidator,
    BeforeValidator,
    ConfigDict,
    FailFast,
    Field,
    PlainSerializer,
    PrivateAttr,
    StrictBool,
    ValidationError,
    ValidationInfo,
    ValidatorFunctionWrapHandler,
    field_validator,
    model_validator,
)

from cayu._validation import (
    DurableValueError,
    FrozenJsonDict,
    canonical_durable_json_bytes,
    durable_json_object_from_pairs,
    freeze_json_value,
    inspect_bounded_durable_json,
    parse_durable_json_integer_literal,
)
from cayu.evals._objective_fields import _MAX_ENTRIES
from cayu.evals.corpus import (
    EVAL_CORPUS_MAX_BYTES,
    _content_revision,
    _ordered_sequence_input,
    _PortableModel,
    _SchemaV1PortableModel,
    _sha256_revision,
)
from cayu.evals.evidence import ASSERTION_EVIDENCE_MAX_BYTES
from cayu.evals.metrics import (
    _BUILTIN_UNITS,
    CustomMetricV1,
    MetricConnectionV1,
    MetricCountV1,
    MetricMeanV1,
    MetricRatioV1,
    _Currency,
    _Exact,
    _exact,
    _Id,
    _Integer,
    _Name,
    _Natural,
    _read_integer,
    _Time,
    metric_measurement_fingerprint,
)

_Digest = Annotated[str, AfterValidator(lambda v: _sha256_revision(v, "revision"))]
_T = TypeVar("_T")
_P = ParamSpec("_P")
_Rows = Annotated[
    tuple[_T, ...], FailFast(), BeforeValidator(lambda v: tuple(_ordered_sequence_input(v, "rows")))
]


_Map = Annotated[
    dict[_Id, _T],
    BeforeValidator(lambda v: dict(v) if isinstance(v, FrozenJsonDict) else v),
    AfterValidator(freeze_json_value),
    PlainSerializer(lambda v: dict(v), return_type=dict),
]


_REFUSALS = {
    "text_required": ("Expected text.", "Supply a JSON string."),
    "integer_required": ("Expected an integer.", "Supply an unquoted portable integer."),
    "boolean_required": ("Expected a boolean.", "Supply true or false without quotes."),
    "object_required": ("Expected an object.", "Supply a record with named fields."),
    "invalid_choice": ("Unknown variant.", "Select a declared kind or allowed literal."),
    "invalid_text": ("Invalid Unicode text.", "Remove NUL and lone surrogate characters."),
    "invalid_range": ("Value outside its limits.", "Check the permitted range or length."),
    "field_required": ("A required field is missing.", "Supply the field in the indicated record."),
    "unknown_field": (
        "The record contains an extra field.",
        "Remove undeclared keys from this record.",
    ),
    "invalid_field": (
        "The field does not match its schema.",
        "Check its type, format and permitted values.",
    ),
    "invalid_number": (
        "The number is not portable.",
        "Use a portable integer or canonical decimal text for amounts.",
    ),
    "implicit_decoding": (
        "Implicit JSON and string validation lose the original input.",
        "Pass the original JSON to the record's model_validate_json method.",
    ),
    "invalid_json": (
        "The record is not a durable JSON document.",
        "Provide one bounded UTF-8 object with unique keys.",
    ),
    "sample_too_large": (
        "The inline record exceeds 8 MiB.",
        "Use reduce_metric with validated contributions and their manifest.",
    ),
    "sample_file_invalid": ("The record could not be read.", "Choose a readable regular file."),
    "comparison_mismatch": (
        "The saved report differs from the replayed comparison.",
        "Recover the saved report and its original plan and evidence from the same comparison.",
    ),
    "digest_mismatch": (
        "The record differs from its digest.",
        "Recover the original record from the trusted capture.",
    ),
    "closure_mismatch": (
        "The closure does not match the roster.",
        "Check the independent count, exposure and roster digest.",
    ),
    "arm_mismatch": (
        "The endpoints describe different executions.",
        "Use one subject and scope for both endpoints of an arm.",
    ),
    "baseline_mismatch": (
        "The baseline differs from the declaration.",
        "Supply the named sample or the declared release and window.",
    ),
    "cell_mismatch": (
        "Paired strata differ.",
        "Use the objective intake assignment for every matched position.",
    ),
    "check_set_mismatch": (
        "The check set differs from the plan.",
        "Supply every planned check exactly once, using null for missing evidence.",
    ),
    "cohort_mismatch": (
        "This cohort cannot fill the role.",
        "Use calibration trials for the panel and sealed trials for comparison.",
    ),
    "conditions_mismatch": (
        "The trial conditions differ.",
        "Pair only records captured under the same conditions.",
    ),
    "context_mismatch": (
        "The sample context changed.",
        "Supply the sample captured for this roster.",
    ),
    "currency_mismatch": (
        "The charges use a different currency.",
        "Record prices and charges in the currency of the relevant cap.",
    ),
    "duplicate_alias": (
        "A case or blind alias is repeated.",
        "Use one assignment per case and two unique aliases in each.",
    ),
    "exposure_mismatch": (
        "The count exposure differs from intake.",
        "Freeze the declared number of admissions.",
    ),
    "grade_id_reused": (
        "A grade ID has already been used.",
        "Give each repeat a new ID distinct from attempt and request IDs.",
    ),
    "group_mismatch": (
        "Independent groups differ across a pair.",
        "Use the same intake group on both sides of each pair.",
    ),
    "guard_metric": (
        "The correctness endpoint does not fit the objective.",
        "Use built-in correctness for a trial guard. Custom guards require separate qualification and are unsupported.",
    ),
    "identical_profile": (
        "Both profiles have the same release and artifact.",
        "Use a distinct stronger profile chosen before calibration.",
    ),
    "incomplete_exclusions": (
        "The exclusion set omits committed inputs.",
        "Include all committed cases, groups, units and events, including receipts.",
    ),
    "binary_scale": (
        "Exact binary replay computes fractions.",
        'Set unit = "fraction" and domain = { min = 0, max = 1 } and express targets and gains as fractions.',
    ),
    "count_scale": (
        "Exact count replay needs the full range from zero through the exposure.",
        "Set domain = { min = 0, max = N } and give the target and gains in hits of N.",
    ),
    "correctness_scale": (
        "Correctness thresholds must fit the fraction scale.",
        "Use a correctness target from 0 to 1 or null and a minimum gain strictly between 0 and 1.",
    ),
    "invalid_gain": (
        "The requested calibration gains are out of order or beyond the metric span.",
        "Use positive gains in metric units with required below expected and expected within the attainable span.",
    ),
    "label_set_mismatch": (
        "A label repeats or identifies an unknown output.",
        "Use each recorded output digest at most once.",
    ),
    "admission_order": (
        "A fresh trial started before admission finished.",
        "Admit every fresh trial and freeze the full roster before running the first trial.",
    ),
    "future_input": (
        "The document cites an input that was not yet available.",
        "Check occurrence and close times, then freeze with only inputs already in hand.",
    ),
    "position_mismatch": (
        "Trial membership differs from the design.",
        "Assign unit IDs in the case list before admission and match every planned position.",
    ),
    "late_plan": (
        "An admission or prospective window predates the plan.",
        "Freeze the design before starting fresh collection.",
    ),
    "live_assignment_mismatch": (
        "The assignment disagrees with the windows or releases.",
        "For equal windows list distinct previous and new releases in order, otherwise use null.",
    ),
    "live_assignment_required": (
        "Concurrent windows lack an assignment.",
        "Freeze both release roles explicitly before comparing equal windows.",
    ),
    "ordinary_grade_mismatch": (
        "Repeat zero differs from the ordinary grade.",
        "Restore the original sample grade at index zero.",
    ),
    "owner_mismatch": (
        "The samples belong to different owners.",
        "Use one organization and agent throughout.",
    ),
    "pair_set_mismatch": (
        "The paired rosters differ.",
        "Match every case, repeat and unit across all paired endpoints.",
    ),
    "panel_case_mismatch": (
        "The revealed panel differs from intake.",
        "Reveal exactly the cases on the calibration roster.",
    ),
    "parity_binding_mismatch": (
        "An adapter differs from the declared observer.",
        "Bind the fixture to the declared trial and live observers.",
    ),
    "partition_overlap": (
        "A reserved case or group reappears.",
        "Collect disjoint baseline, calibration and sealed trial partitions.",
    ),
    "pilot_commitment": (
        "The pilot commitment does not fit the scope.",
        "Provide the pilot digest and close time for trials and null for both in live comparisons.",
    ),
    "protocol_mismatch": (
        "The protocol disagrees with the intended measurement.",
        "Match the named term to the intended declaration or guard.",
    ),
    "purpose_mismatch": (
        "The sample was collected for another purpose.",
        "Use 'baseline' for the baseline, 'qualification' for the calibration panel or 'comparison' for sealed arms and live windows.",
    ),
    "repeat_count_mismatch": (
        "The number of repeat grades differs from the plan.",
        "Supply every planned grade for every recorded panel output.",
    ),
    "repeat_index_mismatch": (
        "A repeat index is duplicated or outside the plan.",
        "Number each output's grades from zero through repeats minus one.",
    ),
    "repeat_policy": (
        "The repeat policy and disagreement limit conflict.",
        "Set a disagreement limit for stochastic grading and null for deterministic grading.",
    ),
    "risk_allocation": (
        "Cell risks do not allocate the declared risk.",
        "Give every planned stratum a positive risk and match the total exactly.",
    ),
    "role_mismatch": (
        "The subject is in the wrong arm.",
        "Use the planned incumbent, candidate and optional seed roles in order.",
    ),
    "roster_mismatch": (
        "The sample differs from the frozen roster.",
        "Supply the sample from the exact committed intake.",
    ),
    "sample_set_mismatch": (
        "The samples do not match the planned endpoints.",
        "Supply one sample per planned context and remove extras.",
    ),
    "schedule_mismatch": (
        "Two endpoints of an arm cite different scheduled runs.",
        "Use the same scheduled trial for both endpoints within that arm.",
    ),
    "scope_mismatch": (
        "The samples describe incompatible scopes.",
        "Match trial scopes or use one live serving scope.",
    ),
    "seed_mismatch": (
        "The seed does not match the planned arms.",
        "Supply a third arm only for a distinct seed and use null for live comparisons.",
    ),
    "shared_unit": (
        "A source unit is admitted in both independent samples.",
        "Set eligibility so each unit enters one sample and capture again, or wait for a matched method.",
    ),
    "shared_group": (
        "The live windows share an independent group.",
        "Preassign disjoint groups before capture or wait for a matched method.",
    ),
    "unknown_output": (
        "A repeat cites an output outside the panel.",
        "Grade only the original panel evidence digests.",
    ),
    "unqualified_measurement": (
        "The measurement is diagnostic only.",
        "Resolve the qualification findings and commit a qualified result.",
    ),
    "unsupported_qualification": (
        "This burden metric has no binary calibration.",
        "Use descriptive reduction for cost, time and attention.",
    ),
    "window_order": (
        "The live windows overlap or run backwards.",
        "Put the previous window first with its end no later than the new start, or explicitly assign identical windows.",
    ),
    "assignment_mismatch": (
        "The assignment contradicts intake.",
        "Check scope, dates, schedule, group and stratum against the roster.",
    ),
    "duplicate_admission": (
        "One admission key has different rows.",
        "Restore the original admission for this unit.",
    ),
    "unknown_stratum": ("The stratum is undeclared.", "Use a stratum from the metric decision."),
    "capture_mismatch": ("Capture terms differ.", "Restore the recorded term or capture again."),
    "measurement_mismatch": (
        "The evidence binding differs.",
        "Use the original measurement, source and admission.",
    ),
    "judgment_mismatch": (
        "The judgment revision differs.",
        "Put grades from each revision in a separate sample.",
    ),
    "unmatched_evidence": (
        "The observation is outside the roster or closure.",
        "Check the admission and closing time.",
    ),
    "event_before_intake": (
        "The event predates admission.",
        "Check the event time against the intake time.",
    ),
    "event_reused": (
        "One event supports multiple units.",
        "Check event ownership within the schedule or live scope.",
    ),
    "evidence_conflict": (
        "The records disagree.",
        "Reconcile observations, receipts and grades for the disputed units.",
    ),
    "invalid_metric_view": (
        "The recorded fields differ from the source schema.",
        "Supply exactly the declared fields and types.",
    ),
    "invalid_metric_result": (
        "The result contradicts the metric or evidence.",
        "Check the result kind, terms, values and missing reason.",
    ),
    "outside_metric_domain": (
        "A unit value lies outside the domain.",
        "Check the contribution against the declared bounds.",
    ),
    "scorer_failed": (
        "The scorer failed.",
        "Repair the scorer and grade the same observation again.",
    ),
    "inconsistent_aggregate": (
        "The report contradicts its counts or totals.",
        "Reduce the original sample again.",
    ),
}


class MetricEvidenceError(ValueError):
    """Printable diagnosis. Keep unit_ids and admission_keys restricted with the sample."""

    def __init__(
        self,
        code: str,
        field: str = "$",
        unit_ids: Iterable[str] = (),
        admission_keys: Iterable[str] = (),
    ):
        self.code, self.field = code, field
        self.message, self.fix = _REFUSALS.get(code, _REFUSALS["invalid_field"])
        self.unit_ids = tuple(sorted(set(unit_ids)))
        self.admission_keys = tuple(sorted(set(admission_keys)))
        super().__init__(f"{code} {field} — {self.message} {self.fix}")


@cache
def _schema_names(root: type[_Record] | None = None) -> set[str]:
    from cayu.evals.metric_reduction import MetricAggregateV1

    names = set(MetricAggregateV1.model_fields)
    # Original evidence diagnostics share the sample vocabulary. Only an
    # analysis reader may additionally expose names from its own schema.
    schema = (root or MetricSampleV1).model_json_schema()
    for node in [schema, *schema.get("$defs", {}).values()]:
        names.update(node.get("properties", {}))
    return names


def _path(parts: Iterable[str | int], root: type[_Record] | None = None) -> str:
    # Union labels, map keys and extra keys can contain restricted data.
    path = ""
    for part in parts:
        if isinstance(part, int):
            path += f"[{part}]"
        elif part in _schema_names(root):
            path = f"{path}.{part}" if path else part
            if part in ("fields", "view", "missing") or (root and part in ("checks", "cell_risk")):
                break
    return path or "$"


def _diagnose(exc: ValidationError, root: type[_Record] | None = None) -> MetricEvidenceError:
    issues = exc.errors(include_input=False, include_url=False)
    # Prefer the closest matching branch of the custom/built-in definition union.
    issue = issues[0]
    loc = issue["loc"]
    if "definition" in loc:
        end = loc.index("definition") + 2
        branches = Counter(i["loc"][:end] for i in issues if i["loc"][: end - 1] == loc[: end - 1])
        best = min(branches, key=lambda key: branches[key])
        issue = next(i for i in issues if i["loc"][:end] == best)
    loc = issue["loc"]
    # Discriminated unions insert a variant label between the field and its child.
    variants = ("result", "source", "baseline", "reducer")
    loc = tuple(part for i, part in enumerate(loc) if not i or loc[i - 1] not in variants)
    kind = issue["type"]
    underlying = issue.get("ctx", {}).get("error")
    if isinstance(underlying, MetricEvidenceError):
        prefix = _path(loc, root)
        child = underlying.field
        path = child if prefix == "$" else prefix if child == "$" else f"{prefix}.{child}"
        return MetricEvidenceError(
            underlying.code, path, underlying.unit_ids, underlying.admission_keys
        )
    if kind in ("union_tag_invalid", "union_tag_not_found") and loc and loc[-1] in variants:
        loc = (*loc, "kind")
    if kind == "metric_terms" and (term := issue.get("ctx", {}).get("path")):
        loc = (*loc, *term.split("."))
    if kind == "extra_forbidden":
        loc = loc[:-1]
    code = {
        "missing": "field_required",
        "extra_forbidden": "unknown_field",
        "string_type": "text_required",
        "int_type": "integer_required",
        "bool_type": "boolean_required",
        "model_type": "object_required",
        "dict_type": "object_required",
        "union_tag_invalid": "invalid_choice",
        "union_tag_not_found": "field_required",
        "literal_error": "invalid_choice",
        "greater_than_equal": "invalid_range",
        "less_than_equal": "invalid_range",
        "too_short": "invalid_range",
        "too_long": "invalid_range",
    }.get(kind, "invalid_field")
    if root and len(loc) >= 3 and loc[-3] == "positions" and loc[-1] == "unit_id":
        code = "position_mismatch"
    if "view" in loc and kind.endswith("_type"):
        code = "invalid_metric_view"
    return MetricEvidenceError(code, _path(loc, root))


def _public(fn: Callable[_P, _T]) -> Callable[_P, _T]:
    @wraps(fn)
    def checked(*args: _P.args, **kwargs: _P.kwargs) -> _T:
        try:
            return fn(*args, **kwargs)
        except MetricEvidenceError:
            raise
        except ValidationError as exc:
            obj = args[0] if args else None
            cls = obj if isinstance(obj, type) else type(obj)
            raise _diagnose(
                exc, cls._diagnostic_root() if issubclass(cls, _Record) else None
            ) from None
        except (DurableValueError, UnicodeError, json.JSONDecodeError, RecursionError):
            raise MetricEvidenceError("invalid_json") from None
        except (ValueError, TypeError, OSError, OverflowError):
            raise MetricEvidenceError("invalid_field") from None

    return checked


@contextmanager
def _at(prefix: str) -> Iterator[None]:
    try:
        yield
    except MetricEvidenceError as error:
        field = prefix if error.field == "$" else f"{prefix}.{error.field}"
        raise MetricEvidenceError(error.code, field, error.unit_ids, error.admission_keys) from None


def _require(condition: bool, code: str = "invalid_field", field: str = "$") -> None:
    if not condition:
        raise MetricEvidenceError(code, field)


def _digest(purpose: str, body: Any) -> str:
    return _content_revision(dict(schema_version=1, purpose=purpose, body=body), "metric evidence")


def _batch_digest(purpose: str, body: Any) -> str:
    # Already validated records contain no floats. Sorted compact UTF-8 is
    # their durable encoding. Stream it so the file limit never caps a batch.
    encoder = json.JSONEncoder(
        ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    digest = hashlib.sha256()
    for part in encoder.iterencode(dict(schema_version=1, purpose=purpose, body=body)):
        digest.update(part.encode("utf-8"))
    return "sha256:" + digest.hexdigest()


class _Record(_PortableModel):
    model_config = ConfigDict(strict=True, hide_input_in_errors=True)

    @classmethod
    def _diagnostic_root(cls) -> type[_Record] | None:
        return None

    # Wrap the normal constructor without replacing Pydantic's nested validation.
    __init__ = _public(_PortableModel.__init__)

    @model_validator(mode="before")
    @classmethod
    def require_decoded_input(cls, value: Any, info: ValidationInfo) -> Any:
        # Adapters and enclosing models compose schemas without calling model_validate_json.
        _require(info.mode == "python", "implicit_decoding")
        return value

    @classmethod
    @_public
    def model_validate(cls, obj: Any, **kwargs: Any) -> Self:
        return super().model_validate(obj, **kwargs)

    @classmethod
    @_public
    def model_validate_json(cls, json_data: str | bytes | bytearray, **kwargs: Any) -> Self:
        # Wire rules are fixed. No caller option may change the decoder or relax the schema.
        record = cls.model_validate(_decode_record(json_data, cls._diagnostic_root()))
        _wire(record)
        return record

    @classmethod
    def parse_raw(cls, b: str | bytes, **kwargs: Any) -> Self:
        return cls.model_validate_json(b)

    @classmethod
    def parse_file(cls, path: str | Path, **kwargs: Any) -> Self:
        return cls.model_validate_json(_read_regular_file(path))


class _Root(_SchemaV1PortableModel, _Record):
    schema_version: Literal[1] = Field()


class MetricSubjectV1(_Record):
    organization: _Name
    agent: _Name
    release: _Name
    store_generation: _Name
    artifact: _Digest | None = None
    role: Literal["candidate", "incumbent", "seed"] | None = None

    @model_validator(mode="after")
    def assigned(self) -> Self:
        _require(
            (self.artifact is None) == (self.role is None),
            "assignment_mismatch",
            "role" if self.role is None else "artifact",
        )
        return self


class MetricScopeV1(_Record):
    kind: Literal["trial", "live"]
    serving_scope: _Name | None = None
    start: _Time | None = None
    end: _Time | None = None
    materialization: _Name | None = None
    cohort: Literal["pilot", "calibration", "development", "sealed"] | None = None
    cohort_revision: _Digest | None = None

    @model_validator(mode="after")
    def complete(self) -> Self:
        for name in (
            "serving_scope",
            "start",
            "end",
            "materialization",
            "cohort",
            "cohort_revision",
        ):
            live = name in ("serving_scope", "start", "end")
            _require(
                (getattr(self, name) is not None) == (live == (self.kind == "live")),
                "assignment_mismatch",
                name,
            )
        if self.start and self.end:
            _require(self.start < self.end, "assignment_mismatch", "end")
        return self


class MetricBuiltinV1(_Record):
    """One boundary for every attempt and human request, including failures."""

    id: Literal["correctness", "cost", "time", "attention"]
    currency: _Currency
    boundary_revision: _Digest
    price_revision: _Digest
    verifier_revision: _Digest

    @property
    def unit(self) -> str:
        return _BUILTIN_UNITS[self.id]


def _check_context(
    scope: MetricScopeV1,
    artifact: str | None,
    role: str | None,
    definition: CustomMetricV1 | MetricBuiltinV1,
    observer: str,
    fields: Mapping[str, str],
) -> None:
    trial = scope.kind == "trial"
    _require(
        (artifact is not None) == trial and (role is not None) == trial,
        "assignment_mismatch",
        "subject.role",
    )
    metric = definition
    if isinstance(metric, CustomMetricV1):
        source = metric.source
        _require(
            observer == (source.trial_observer if trial else source.live_observer),
            "measurement_mismatch",
            "observer",
        )
        _require(set(fields) == set(source.evidence_fields), "invalid_metric_view", "fields")
        for field in (
            metric.population.unit_id,
            metric.decision.independent_unit,
            metric.decision.stratum_field,
            source.event_id if isinstance(source, MetricConnectionV1) else None,
        ):
            if field is not None:
                _require(fields[field] == "text", "invalid_metric_view", "fields")
    else:
        _require(not fields, "invalid_metric_view", "fields")


class MetricContextV1(_Record):
    subject: MetricSubjectV1
    scope: MetricScopeV1
    definition: CustomMetricV1 | MetricBuiltinV1
    fields: _Map[Literal["text", "boolean", "integer", "decimal"]]
    source_namespace: _Id
    observer: _Id
    observer_revision: _Digest
    scorer_revision: _Digest
    judgment_revision: _Digest
    reducer_revision: _Digest
    mapping_revision: _Digest
    dependency_revision: _Digest
    grant_revision: _Digest
    dataset_revision: _Digest

    @model_validator(mode="after")
    def resolved(self) -> Self:
        _check_context(
            self.scope,
            self.subject.artifact,
            self.subject.role,
            self.definition,
            self.observer,
            self.fields,
        )
        return self

    @property
    def result_currency(self) -> str | None:
        metric = self.definition
        if isinstance(metric, MetricBuiltinV1) and metric.id != "cost":
            return None
        return metric.currency

    @property
    def execution_revision(self) -> str:
        return _digest("metric_context", self.model_dump(mode="json"))

    @property
    def measurement_fingerprint(self) -> str:
        metric = self.definition
        if isinstance(metric, CustomMetricV1):
            return metric_measurement_fingerprint(metric)
        return _digest("builtin_measurement", metric.model_dump(mode="json"))

    @property
    def input_schema_revision(self) -> str:
        return _digest("metric_input_schema", self.fields)


class _CaptureTerms(_Record):
    """Persist the preimage so a mismatched digest can identify the changed term."""

    definition: _Digest
    fields: _Digest
    observer: _Id
    observer_revision: _Digest
    mapping_revision: _Digest
    dependency_revision: _Digest
    dataset_revision: _Digest

    @property
    def revision(self) -> str:
        return _digest("metric_capture", self.model_dump(mode="json"))


_CONTEXT_BINDINGS = {
    "unit": {"subject", "scope", "source_namespace"},
    "capture": set(_CaptureTerms.model_fields),
    "grade": {"scorer_revision", "judgment_revision"},
    "free": {"reducer_revision", "grant_revision"},
}


class MetricTrialV1(_Record):
    scheduled_id: _Name
    case_key: _Name
    repeat: _Natural
    conditions: _Digest
    arm: Literal["candidate", "incumbent", "seed"]


class MetricIntakeV1(_Record):
    work_id: _Name
    unit_id: _Name
    group_id: _Name
    stratum: _Id
    intake_at: _Time
    proof: _Digest
    trial: MetricTrialV1 | None = None


class MetricClosureV1(_Record):
    population_id: _Id
    exposure_revision: _Id
    count: _Natural
    roster_digest: _Digest
    proof: _Digest


class MetricChargesV1(_Record):
    currency: _Currency
    workload: _Exact
    grading: _Exact
    observation: _Exact

    @model_validator(mode="after")
    def nonnegative(self) -> Self:
        for name in ("workload", "grading", "observation"):
            _require(Fraction(getattr(self, name)) >= 0, field=name)
        return self


@dataclass(frozen=True)
class _Admission:
    row: MetricIntakeV1
    key: str
    schedule: str | None
    fields: dict[str, str]
    source_unit: str
    event_field: str | None
    pair: tuple[tuple[str, int, str], str] | None

    @cached_property
    def references(self) -> dict[str, str]:
        return dict(
            intake_revision=_digest("metric_admission", self.row.model_dump(mode="json")),
            work_id=self.row.work_id,
            unit_id=self.row.unit_id,
            deduplication_key=self.key,
        )

    def check_fields(self, event: MetricEvidenceV1) -> None:
        if event.state != "observed":
            return
        if event.view is not None:
            _require(
                all(event.view.get(k) == v for k, v in self.fields.items()),
                "assignment_mismatch",
                "view",
            )
            if self.event_field:
                _require(
                    event.view.get(self.event_field) == event.source_event_id,
                    "assignment_mismatch",
                    "view",
                )

    def claims(self, event: MetricEvidenceV1) -> Iterator[tuple[str, str | None, str]]:
        if event.source_event_id is not None:
            yield ("event", self.schedule, event.source_event_id)
            if event.outcome:
                for receipt in (*event.outcome.attempts, *event.outcome.requests):
                    yield ("receipt", self.schedule, receipt.id)


@dataclass(init=False)
class _IntakeIndex:
    """The only constructor for admission identity. All maps are local to one context."""

    context: MetricContextV1
    rows: tuple[MetricIntakeV1, ...]

    def __init__(self, ctx: MetricContextV1, rows: Iterable[MetricIntakeV1]):
        self.context = ctx
        metric = ctx.definition
        custom = metric if isinstance(metric, CustomMetricV1) else None
        decision = custom.decision if custom else None
        connection = (
            custom.source if custom and isinstance(custom.source, MetricConnectionV1) else None
        )
        strata = {s.id for s in decision.strata} if decision else {"all"}
        terms = _CONTEXT_BINDINGS["capture"] - {"definition", "fields"}
        self.capture = _CaptureTerms(
            definition=ctx.measurement_fingerprint,
            fields=ctx.input_schema_revision,
            **ctx.model_dump(include=terms),
        )
        self.capture_revision = self.capture.revision
        namespace = _digest(
            "metric_identity",
            [
                ctx.subject.model_dump(mode="json"),
                ctx.scope.model_dump(mode="json", exclude={"start", "end"}),
                metric.id,
                self.capture.definition,
                ctx.source_namespace,
            ],
        )
        schedules: dict[str, MetricTrialV1] = {}
        pairs: dict[tuple[str, int], str] = {}
        assignments: dict[tuple[str, str], tuple[str, str]] = {}
        groups: dict[str, str] = {}
        units: dict[tuple[str, ...], _Admission] = {}
        for position, row in enumerate(rows):
            path = f"roster[{position}]"
            trial = row.trial
            _require(
                (trial is not None) == (ctx.scope.kind == "trial"),
                "assignment_mismatch",
                f"{path}.trial",
            )
            source_unit = (row.unit_id,) if connection or trial else (row.work_id, row.unit_id)
            if trial:
                unit = (trial.scheduled_id, row.unit_id)
            else:
                unit = source_unit if connection else ("", *source_unit)
            if unit in units:
                if units[unit].row != row:
                    raise MetricEvidenceError(
                        "duplicate_admission", f"roster[{position}]", [row.unit_id]
                    )
                continue
            _require(row.stratum in strata, "unknown_stratum", f"{path}.stratum")
            if trial:
                schedule = trial.scheduled_id
                _require(trial.arm == ctx.subject.role, "assignment_mismatch", f"{path}.trial.arm")
                _require(
                    schedules.setdefault(schedule, trial) == trial, "assignment_mismatch", path
                )
                _require(
                    pairs.setdefault((trial.case_key, trial.repeat), schedule) == schedule,
                    "assignment_mismatch",
                    path,
                )
                assignment = (row.group_id, row.stratum)
                _require(
                    assignments.setdefault((trial.case_key, row.unit_id), assignment) == assignment,
                    "assignment_mismatch",
                    path,
                )
                pair = ((trial.case_key, trial.repeat, row.unit_id), trial.conditions)
            else:
                start, end = ctx.scope.start, ctx.scope.end
                _require(
                    start is not None and end is not None and start <= row.intake_at < end,
                    "assignment_mismatch",
                    path,
                )
                schedule = None
                pair = None
            _require(
                groups.setdefault(row.group_id, row.stratum) == row.stratum,
                "assignment_mismatch",
                path,
            )
            fields: dict[str, str] = {}
            if custom and decision:
                for name, value in (
                    (custom.population.unit_id, row.unit_id),
                    (decision.independent_unit, row.group_id),
                    (decision.stratum_field, row.stratum),
                ):
                    if name is not None:
                        _require(
                            fields.setdefault(name, value) == value, "assignment_mismatch", path
                        )
            key = _digest("metric_unit", [namespace, *unit])
            units[unit] = _Admission(
                row,
                key,
                schedule,
                fields,
                # Partition identity survives release, store and schedule changes.
                # The stored admission key above retains its original scope.
                _digest("source_unit", [ctx.source_namespace, *source_unit]),
                connection.event_id if connection else None,
                pair,
            )
        self.by_key = {units[k].key: units[k] for k in sorted(units)}
        self.rows = tuple(entry.row for entry in self.by_key.values())
        self.groups = len(groups)
        self.scheduled_trials = len(schedules)
        cases = Counter(trial.case_key for trial in schedules.values())
        self.repeated_trials = sum(n for n in cases.values() if n > 1)

    def dispute(self, keys: set[str], code: str = "evidence_conflict") -> MetricEvidenceError:
        ids = (self.by_key[key].row.unit_id for key in keys)
        return MetricEvidenceError(code, "contributions", ids, keys)

    @property
    def fingerprint(self) -> str:
        return _batch_digest(
            "metric_intake",
            [
                self.context.model_dump(mode="json", exclude={"definition"}),
                self.capture.definition,
                [r.model_dump(mode="json") for r in self.rows],
            ],
        )


@_public
def metric_intake_fingerprint(context: MetricContextV1, roster: Iterable[MetricIntakeV1]) -> str:
    rows = (MetricIntakeV1.model_validate(r) for r in roster)
    return _IntakeIndex(MetricContextV1.model_validate(context), rows).fingerprint


class MetricManifestV1(_Record):
    sample_id: _Name
    purpose: Literal["measurement", "baseline", "qualification", "comparison"]
    context: MetricContextV1
    roster: _Rows[MetricIntakeV1]
    closure: MetricClosureV1 | None
    closed_at: _Time
    cursor: _Name
    spend: MetricChargesV1

    _intake: _IntakeIndex = PrivateAttr()

    @model_validator(mode="after")
    def reconcile(self) -> Self:
        ctx, close = self.context, self.closure
        if ctx.scope.end:
            _require(self.closed_at >= ctx.scope.end, "closure_mismatch", "closed_at")
        index = self._intake = _IntakeIndex(ctx, self.roster)
        object.__setattr__(self, "roster", index.rows)
        _require(
            all(row.intake_at <= self.closed_at for row in index.rows),
            "closure_mismatch",
            "closed_at",
        )
        if close:
            _require(close.count == len(index.rows), "closure_mismatch", "closure.count")
            _require(
                close.roster_digest == index.fingerprint,
                "digest_mismatch",
                "closure.roster_digest",
            )
        metric = ctx.definition
        if isinstance(metric, CustomMetricV1) and isinstance(metric.reducer, MetricCountV1):
            rule = metric.reducer
            _require(
                close is not None
                and (close.population_id, close.exposure_revision, close.count)
                == (rule.population_id, rule.exposure_revision, rule.exposure),
                "closure_mismatch",
                "closure",
            )
        if isinstance(metric, MetricBuiltinV1):
            _require(
                self.spend.currency == metric.currency, "measurement_mismatch", "spend.currency"
            )
        return self


class MetricAttemptV1(_Record):
    id: _Name
    cost_micros: _Natural
    currency: _Currency
    elapsed_ms: _Natural


class MetricRequestV1(_Record):
    id: _Name
    mandatory: StrictBool
    simulated: StrictBool
    waiting_ms: _Natural | None

    @model_validator(mode="after")
    def witnessed(self) -> Self:
        _require(self.simulated == (self.waiting_ms is None), field="waiting_ms")
        return self


_Receipts = dict[str, MetricAttemptV1 | MetricRequestV1]


def _bind(known: _Receipts, receipt: MetricAttemptV1 | MetricRequestV1) -> bool:
    # Model equality includes the receipt kind and every field.
    return known.setdefault(receipt.id, receipt) == receipt


class MetricOutcomeV1(_Record):
    verdict: Literal["correct", "incorrect", "unverified"]
    review: Literal["corrected", "accepted", "unreviewed"]
    attempts: _Rows[MetricAttemptV1] = Field(min_length=1)
    requests: _Rows[MetricRequestV1]

    @model_validator(mode="after")
    def unique(self) -> Self:
        receipts: _Receipts = {}
        for field, entries in (("attempts", self.attempts), ("requests", self.requests)):
            for i, receipt in enumerate(entries):
                _require(_bind(receipts, receipt), "evidence_conflict", f"{field}[{i}].id")
        ordered = [receipts[key] for key in sorted(receipts)]
        attempts = tuple(r for r in ordered if isinstance(r, MetricAttemptV1))
        requests = tuple(r for r in ordered if isinstance(r, MetricRequestV1))
        object.__setattr__(self, "attempts", attempts)
        object.__setattr__(self, "requests", requests)
        return self


class _Observation(_Root):
    kind: Literal["metric_evidence"]
    capture_terms: _CaptureTerms
    capture_revision: _Digest
    intake_revision: _Digest
    work_id: _Name
    unit_id: _Name
    deduplication_key: _Digest
    source_event_id: _Name | None = None
    occurred_at: _Time
    provenance: _Digest
    state: Literal["observed", "confirmed_absence", "recorder_gap"]
    view: _Map[StrictBool | _Integer | str] | None
    outcome: MetricOutcomeV1 | None

    @field_validator("outcome", mode="wrap")
    @classmethod
    def receipts(
        cls, value: Any, handler: ValidatorFunctionWrapHandler, info: ValidationInfo
    ) -> Any:
        try:
            return handler(value)
        except ValidationError as exc:
            problem = _diagnose(exc)
            if problem.code == "evidence_conflict" and "unit_id" in info.data:
                raise MetricEvidenceError(
                    problem.code, problem.field, [info.data["unit_id"]]
                ) from None
            raise

    @field_validator("view")
    @classmethod
    def bounded(cls, view: dict[str, Any] | None) -> dict[str, Any] | None:
        if view is not None:
            canonical_durable_json_bytes(
                view, "metric view", max_bytes=ASSERTION_EVIDENCE_MAX_BYTES
            )
        return view

    @model_validator(mode="after")
    def event_identity(self) -> Self:
        if self.state == "observed":
            _require(self.source_event_id is not None, "field_required", "source_event_id")
        else:
            _require(
                self.view is None and self.outcome is None,
                "invalid_metric_view",
                "view" if self.view is not None else "outcome",
            )
            # A placeholder is not evidence of an event and cannot split a replay.
            object.__setattr__(self, "source_event_id", None)
        return self


class MetricEvidenceV1(_Observation):
    evidence_digest: _Digest

    @model_validator(mode="after")
    def intact(self) -> Self:
        _require(
            self.capture_revision == self.capture_terms.revision,
            "digest_mismatch",
            "capture_revision",
        )
        _require(self.evidence_digest == self._fingerprint(), "digest_mismatch", "evidence_digest")
        return self

    def _fingerprint(self) -> str:
        return _digest(self.kind, self.model_dump(mode="json", exclude={"evidence_digest"}))

    @classmethod
    @_public
    def capture(cls, context: MetricContextV1, intake: MetricIntakeV1, **data: Any) -> Self:
        ctx, row = MetricContextV1.model_validate(context), MetricIntakeV1.model_validate(intake)
        index = _IntakeIndex(ctx, [row])
        entry = next(iter(index.by_key.values()))
        document = dict(
            schema_version=1,
            kind="metric_evidence",
            capture_terms=index.capture,
            capture_revision=index.capture_revision,
            **entry.references,
            **data,
        )
        document = _Observation.model_validate(document).model_dump(mode="json")
        record = cls.model_validate(
            dict(**document, evidence_digest=_digest("metric_evidence", document))
        )
        _check_evidence(index, record)
        return record


def _check_evidence(index: _IntakeIndex, event: MetricEvidenceV1) -> None:
    if index.capture_revision != event.capture_revision:
        for term in _CaptureTerms.model_fields:
            if getattr(index.capture, term) != getattr(event.capture_terms, term):
                code = "measurement_mismatch" if term == "definition" else "capture_mismatch"
                raise MetricEvidenceError(code, f"capture_terms.{term}")
        raise MetricEvidenceError("digest_mismatch", "capture_revision")
    _require(event.deduplication_key in index.by_key, "unmatched_evidence", "deduplication_key")
    entry = index.by_key[event.deduplication_key]
    ctx, view = index.context, event.view
    for name, expected in entry.references.items():
        _require(getattr(event, name) == expected, "measurement_mismatch", name)
    _require(event.occurred_at >= entry.row.intake_at, "event_before_intake", "occurred_at")
    entry.check_fields(event)
    metric = ctx.definition
    if event.state != "observed":
        return
    if isinstance(metric, MetricBuiltinV1):
        _require(
            view is None
            and event.outcome is not None
            and all(a.currency == metric.currency for a in event.outcome.attempts),
            "invalid_metric_view",
            "outcome",
        )
        return
    if view is None or event.outcome is not None or view.keys() != ctx.fields.keys():
        raise MetricEvidenceError("invalid_metric_view", "view")
    for name, kind in ctx.fields.items():
        value = view[name]
        if kind == "decimal":
            try:
                valid = isinstance(value, str) and _exact(value) == value
            except ValueError:
                valid = False
        else:
            valid = type(value) is {"integer": int, "boolean": bool, "text": str}[kind]
        _require(valid, "invalid_metric_view", "view")


class MetricAmountV1(_Record):
    name: _Id
    value: _Exact


class MetricScalarV1(_Record):
    kind: Literal["mean", "count"]
    contribution: MetricAmountV1


class MetricRatioScoreV1(_Record):
    kind: Literal["ratio_of_sums"]
    numerator: MetricAmountV1
    denominator: MetricAmountV1


class MetricUnavailableV1(_Record):
    kind: Literal["unavailable"]
    reason: Literal[
        "recorder_gap",
        "scorer_unavailable",
        "missing_reference",
        "infrastructure_failure",
        "unverified",
    ]


class MetricVerifiedV1(_Record):
    """Use the independently recorded verdict and receipts in the bound outcome."""

    kind: Literal["builtin"]


_Result = Annotated[
    MetricScalarV1 | MetricRatioScoreV1 | MetricUnavailableV1 | MetricVerifiedV1,
    Field(discriminator="kind"),
]


class _Judgment(_Root):
    kind: Literal["metric_contribution"]
    evidence: MetricEvidenceV1
    scorer_revision: _Digest
    judgment_revision: _Digest
    unit: _Id
    currency: _Currency | None
    result: _Result


class MetricContributionV1(_Judgment):
    score_digest: _Digest

    @model_validator(mode="after")
    def intact(self) -> Self:
        _require(
            self.score_digest
            == _digest(self.kind, self.model_dump(mode="json", exclude={"score_digest"})),
            "digest_mismatch",
            "score_digest",
        )
        return self


def _in_domain(metric: CustomMetricV1, value: Fraction) -> bool:
    low, high = metric.domain.min, metric.domain.max
    return (low is None or Fraction(low) <= value) and (high is None or value <= Fraction(high))


def _builtin_result(event: MetricEvidenceV1) -> dict[str, str]:
    if event.outcome is None or event.outcome.verdict == "unverified":
        return dict(kind="unavailable", reason="unverified")
    return dict(kind="builtin")


def _check_result(ctx: MetricContextV1, grade: MetricContributionV1) -> None:
    metric, result, event = ctx.definition, grade.result, grade.evidence
    _require(
        grade.judgment_revision == ctx.judgment_revision, "judgment_mismatch", "judgment_revision"
    )
    for name, expected in (
        ("scorer_revision", ctx.scorer_revision),
        ("unit", metric.unit),
        ("currency", ctx.result_currency),
    ):
        _require(getattr(grade, name) == expected, "measurement_mismatch", name)

    def check(ok: bool, field: str = "result") -> None:
        _require(ok, "invalid_metric_result", field)

    if event.state == "recorder_gap":
        check(isinstance(result, MetricUnavailableV1) and result.reason == "recorder_gap")
    elif isinstance(metric, MetricBuiltinV1):
        check(result.model_dump() == _builtin_result(event))
    elif isinstance(result, MetricUnavailableV1):
        check(result.reason != "recorder_gap")
    else:
        rule = metric.reducer
        check(result.kind == rule.kind, "result.kind")
        if isinstance(result, MetricScalarV1) and isinstance(rule, (MetricMeanV1, MetricCountV1)):
            check(result.contribution.name == rule.contribution)
            value = Fraction(result.contribution.value)
            if rule.kind == "count":
                check(value in (0, 1), "result.contribution.value")
            else:
                _require(
                    _in_domain(metric, value), "outside_metric_domain", "result.contribution.value"
                )
        elif isinstance(result, MetricRatioScoreV1) and isinstance(rule, MetricRatioV1):
            check(
                result.numerator.name == rule.numerator
                and result.denominator.name == rule.denominator
            )
            n, d = Fraction(result.numerator.value), Fraction(result.denominator.value)
            check(d >= 0 and (rule.basis == "general" or (n in (0, 1) and d == 1)))
        else:
            raise MetricEvidenceError("invalid_metric_result", "result")


@_public
def score_metric_unit(
    context: MetricContextV1,
    intake: MetricIntakeV1,
    evidence: MetricEvidenceV1,
    *,
    judgment_revision: str,
    scorer: Callable[[CustomMetricV1, MetricEvidenceV1], object] | None = None,
) -> MetricContributionV1:
    """Invoke only an explicitly supplied local scorer. Replay never invokes this function."""
    ctx, row = MetricContextV1.model_validate(context), MetricIntakeV1.model_validate(intake)
    event = MetricEvidenceV1.model_validate(evidence)
    _check_evidence(_IntakeIndex(ctx, [row]), event)
    _require(judgment_revision == ctx.judgment_revision, "judgment_mismatch", "judgment_revision")
    metric = ctx.definition
    result: object
    if event.state == "recorder_gap":
        result = dict(kind="unavailable", reason="recorder_gap")
    elif isinstance(metric, MetricBuiltinV1):
        result = _builtin_result(event)
    elif scorer is None:
        result = dict(kind="unavailable", reason="scorer_unavailable")
    else:
        try:
            result = scorer(metric, event)
        except Exception:
            raise MetricEvidenceError("scorer_failed", "result") from None
    judgment = _Judgment.model_validate(
        dict(
            schema_version=1,
            kind="metric_contribution",
            evidence=event,
            scorer_revision=ctx.scorer_revision,
            judgment_revision=judgment_revision,
            unit=metric.unit,
            currency=ctx.result_currency,
            result=result,
        )
    )
    body = judgment.model_dump(mode="json")
    grade = MetricContributionV1.model_validate(
        dict(**body, score_digest=_digest(judgment.kind, body))
    )
    _check_result(ctx, grade)
    return grade


# Prefer a grade for the same observation. A gap always loses to witnessed
# evidence, even if the scorer was unavailable. Break ties by digest.
_UNAVAILABLE = (
    "unverified",
    "missing_reference",
    "scorer_unavailable",
    "infrastructure_failure",
    "recorder_gap",
)


def _observations(
    index: _IntakeIndex, records: list[MetricContributionV1], closed_at: str
) -> dict[str, str]:
    """Establish one observation per unit without inspecting any results."""
    observed: dict[str, str] = {}
    owners: dict[tuple[str, str | None, str], str] = {}
    disputed: set[str] = set()
    reused: set[str] = set()
    receipts: _Receipts = {}
    citations: dict[str, set[str]] = {}
    changed: set[str] = set()
    for i, record in enumerate(records):
        event = record.evidence
        key = event.deduplication_key
        path = f"contributions[{i}].evidence"
        with _at(path):
            _check_evidence(index, event)
            _require(event.occurred_at <= closed_at, "unmatched_evidence", "occurred_at")
        entry = index.by_key[key]
        if event.state == "recorder_gap":
            continue
        if observed.setdefault(key, event.evidence_digest) != event.evidence_digest:
            disputed.add(key)
        if event.outcome:
            for receipt in (*event.outcome.attempts, *event.outcome.requests):
                citations.setdefault(receipt.id, set()).add(key)
                if not _bind(receipts, receipt):
                    changed.add(receipt.id)
        for claim in entry.claims(event):
            owner = owners.setdefault(claim, key)
            if owner != key:
                (reused if claim[0] == "event" else disputed).update((owner, key))
    for receipt_id in changed:
        disputed.update(citations[receipt_id])
    if disputed or reused:
        raise index.dispute(disputed | reused, "evidence_conflict" if disputed else "event_reused")
    return observed


def _reconcile(
    manifest: MetricManifestV1, records: Iterable[MetricContributionV1]
) -> tuple[MetricContributionV1, ...]:
    batch = list(records)
    observed = _observations(manifest._intake, batch, manifest.closed_at)
    scores: dict[str, MetricContributionV1] = {}
    disputed = set()
    for i, score in enumerate(batch):
        with _at(f"contributions[{i}]"):
            _check_result(manifest.context, score)
        event = score.evidence
        key = event.deduplication_key
        if event.state == "recorder_gap" and key in observed:
            continue
        previous = scores.setdefault(key, score)
        if isinstance(previous.result, MetricUnavailableV1):
            if not isinstance(score.result, MetricUnavailableV1) or (
                _UNAVAILABLE.index(score.result.reason),
                score.score_digest,
            ) < (_UNAVAILABLE.index(previous.result.reason), previous.score_digest):
                scores[key] = score
        elif not isinstance(score.result, MetricUnavailableV1) and previous != score:
            disputed.add(key)
    if disputed:
        raise manifest._intake.dispute(disputed)
    return tuple(scores[key] for key in sorted(scores))


def _proof(manifest: MetricManifestV1, scores: tuple[MetricContributionV1, ...]) -> str:
    return _batch_digest(
        "metric_sample",
        dict(
            schema_version=1,
            kind="metric_sample",
            manifest=manifest.model_dump(mode="json"),
            contributions=[s.model_dump(mode="json") for s in scores],
        ),
    )


class MetricSampleV1(_Root):
    kind: Literal["metric_sample"]
    manifest: MetricManifestV1
    contributions: _Rows[MetricContributionV1]
    sample_digest: _Digest

    @model_validator(mode="after")
    def intact(self) -> Self:
        scores = _reconcile(self.manifest, self.contributions)
        _require(
            self.sample_digest == _proof(self.manifest, scores), "digest_mismatch", "sample_digest"
        )
        object.__setattr__(self, "contributions", scores)
        return self

    @classmethod
    @_public
    def create(
        cls, manifest: MetricManifestV1, contributions: Iterable[MetricContributionV1]
    ) -> Self:
        with _at("manifest"):
            checked = MetricManifestV1.model_validate(manifest)

        def validated() -> Iterator[MetricContributionV1]:
            for i, record in enumerate(contributions):
                with _at(f"contributions[{i}]"):
                    item = MetricContributionV1.model_validate(record)
                yield item

        scores = _reconcile(checked, validated())
        return cls(
            schema_version=1,
            kind="metric_sample",
            manifest=checked,
            contributions=scores,
            sample_digest=_proof(checked, scores),
        )


@_public
def validate_metric_sample(sample: MetricSampleV1) -> MetricSampleV1:
    return MetricSampleV1.model_validate(sample)


def metric_sample_fingerprint(sample: MetricSampleV1) -> str:
    return validate_metric_sample(sample).sample_digest


def _wire(record: _Record) -> bytes:
    try:
        return canonical_durable_json_bytes(
            record.model_dump(mode="json"),
            "metric record",
            max_bytes=EVAL_CORPUS_MAX_BYTES,
            max_nodes=EVAL_CORPUS_MAX_BYTES,
        )
    except DurableValueError as exc:
        if exc.code == "json_value_too_large":
            raise MetricEvidenceError("sample_too_large") from None
        raise


@_public
def metric_sample_to_json(sample: MetricSampleV1) -> bytes:
    return _wire(validate_metric_sample(sample))


def _read_json(data: bytes, root: type[_Record] | None) -> Any:
    # JSON token hooks have no position. Mark bad numbers and locate them
    # before validation so a bad token never becomes a valid field value.
    bad = object()
    invalid = False

    def number(token: str) -> object:
        nonlocal invalid
        try:
            return _read_integer(parse_durable_json_integer_literal(token, "metric sample"))
        except ValueError:
            invalid = True
            return bad

    def locate(node: Any, path: tuple[str | int, ...]) -> None:
        if node is bad:
            raise MetricEvidenceError("invalid_number", _path(path, root))
        if isinstance(node, (dict, list)):
            for key, child in node.items() if isinstance(node, dict) else enumerate(node):
                locate(child, (*path, key))

    raw = json.loads(
        data.decode("utf-8"),
        object_pairs_hook=lambda pairs: durable_json_object_from_pairs(pairs, "metric sample"),
        parse_int=number,
        parse_float=number,
        parse_constant=number,
    )
    if invalid:
        locate(raw, ())
    return raw


def _decode_record(data: bytes | str | bytearray, root: type[_Record] | None) -> Any:
    _require(isinstance(data, (bytes, str, bytearray)), "invalid_json")
    _require(len(data) <= EVAL_CORPUS_MAX_BYTES, "sample_too_large")
    if isinstance(data, str):
        data = data.encode("utf-8")
    _require(len(data) <= EVAL_CORPUS_MAX_BYTES, "sample_too_large")
    raw = _read_json(bytes(data), root)
    # Every object is a fixed record or a map of declared evidence fields.
    # Arrays of work units are bounded by bytes, never by the declaration count.
    try:
        inspect_bounded_durable_json(
            raw,
            "metric sample",
            max_bytes=EVAL_CORPUS_MAX_BYTES,
            max_nodes=EVAL_CORPUS_MAX_BYTES,
            max_object_entries=_MAX_ENTRIES,
        )
    except DurableValueError as exc:
        if exc.code not in ("nul_character", "unicode_surrogate"):
            raise
        # Durable paths address object entries by position, never by user key.
        parts: list[str | int] = []
        node = raw
        for step in exc.path.split("/")[1:]:
            if not step.lstrip("#").isdigit():
                break
            pos = int(step.lstrip("#"))
            key = str(list(node)[pos]) if isinstance(node, dict) else pos
            parts.append(key)
            node = node[key]
        raise MetricEvidenceError("invalid_text", _path(parts, root)) from None
    return raw


def metric_sample_from_json(data: bytes | str) -> MetricSampleV1:
    return MetricSampleV1.model_validate_json(data)


def load_metric_sample(path: str | Path) -> MetricSampleV1:
    return metric_sample_from_json(_read_regular_file(path))


@_public
def _read_regular_file(path: str | Path) -> bytes:
    try:
        # A FIFO can replace the file between stat and open. Never wait for a writer.
        _require(stat.S_ISREG(Path(path).stat().st_mode), "sample_file_invalid", "path")
        with open(
            path, "rb", opener=lambda p, f: os.open(p, f | getattr(os, "O_NONBLOCK", 0))
        ) as stream:
            _require(stat.S_ISREG(os.fstat(stream.fileno()).st_mode), "sample_file_invalid", "path")
            return stream.read(EVAL_CORPUS_MAX_BYTES + 1)
    except (OSError, TypeError, ValueError):
        raise MetricEvidenceError("sample_file_invalid", "path") from None

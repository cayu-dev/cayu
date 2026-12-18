"""Portable metric terms. Loading these models never resolves a binding or grades work."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from datetime import datetime
from fractions import Fraction
from math import ceil, floor
from typing import Annotated, Any, Literal, Self, cast

from pydantic import (
    AfterValidator,
    BeforeValidator,
    Field,
    StrictInt,
    StrictStr,
    TypeAdapter,
    field_validator,
    model_validator,
)
from pydantic_core import PydanticCustomError

from cayu._validation import MAX_PORTABLE_JSON_INTEGER
from cayu.evals._objective_fields import (
    _MAX_ENTRIES,
    _module_attribute,
)
from cayu.evals.corpus import (
    _CURRENCY_PATTERN,
    EVAL_CORPUS_MAX_DESCRIPTION_CHARS,
    EVAL_CORPUS_MAX_NAME_CHARS,
    _bounded_durable_text,
    _canonical_decimal_text,
    _content_revision,
    _ordered_sequence_input,
    _portable_id,
    _PortableModel,
    _SchemaV1PortableModel,
)

_BUILTIN_UNITS = {
    "correctness": "fraction",
    "cost": "money_per_verified_completion",
    "time": "seconds_per_verified_completion",
    "attention": "requests_per_verified_completion",
}


def _entries(value: object, name: str) -> list[Any] | tuple[Any, ...]:
    entries = _ordered_sequence_input(value, name)
    if len(entries) > _MAX_ENTRIES:
        raise ValueError(f"{name} has {len(entries)} entries. The limit is {_MAX_ENTRIES}.")
    return entries


# One numeric contract for the Python models and raw integer tokens. Exact
# decimal strings and the reduced fractions in reports do not use JSON numbers.
_Integer = Annotated[StrictInt, Field(ge=-MAX_PORTABLE_JSON_INTEGER, le=MAX_PORTABLE_JSON_INTEGER)]
_read_integer = TypeAdapter(_Integer).validate_python
_Natural = Annotated[_Integer, Field(ge=0)]


def _exact(value: object) -> str:
    if type(value) is int:
        return str(_read_integer(value))
    if isinstance(value, str) and value != "-0":
        _canonical_decimal_text(value.removeprefix("-"), "value")
        return value
    raise ValueError("Use a portable integer or canonical decimal string.")


def _positive(value: str) -> str:
    if Fraction(value) <= 0:
        raise ValueError("Use a positive amount.")
    return value


def _fraction(value: str) -> str:
    if not 0 <= Fraction(value) <= 1:
        raise ValueError("Use a fraction between 0 and 1.")
    return value


def _probability(value: str) -> str:
    if not 0 < Fraction(value) < 1:
        raise ValueError("Use a probability strictly between 0 and 1.")
    return value


def _timestamp(value: str) -> str:
    try:
        instant = datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ")
    except ValueError:
        raise ValueError("Use a valid UTC timestamp with whole seconds.") from None
    if instant.isoformat() + "Z" != value:
        raise ValueError("Use a UTC timestamp with whole seconds.")
    return value


def _identifier(value: str) -> str:
    _portable_id(value, "id")
    if re.search(r"[._-](?:[._-]|$)", value):
        raise ValueError("Use an ID without empty segments.")
    return value


def _id_key(value: str) -> str:
    return value.replace("_", ".").replace("-", ".")


def _metric_id(value: str) -> str:
    if value in _BUILTIN_UNITS:
        raise PydanticCustomError(
            "metric_id_reserved", "These four built-in IDs are reserved. Use a custom. ID."
        )
    _identifier(value)
    if not value.startswith("custom."):
        raise ValueError("Start with custom. and end with a lowercase letter or digit.")
    return value


def _visible(value: str) -> str:
    if not unicodedata.is_normalized("NFC", value) or any(
        unicodedata.category(char) in {"Cc", "Cf", "Zl", "Zp"}
        or char == "\u034f"
        or "\ufe00" <= char <= "\ufe0f"
        or "\U000e0100" <= char <= "\U000e01ef"
        for char in value
    ):
        raise ValueError("Use NFC text without control or zero-width characters.")
    return value


def _currency(value: str) -> str:
    if _CURRENCY_PATTERN.fullmatch(value) is None:
        raise ValueError("Use an uppercase currency code of at most 16 characters.")
    return value


def _name(value: str) -> str:
    return _visible(
        _bounded_durable_text(
            value, "name", max_chars=EVAL_CORPUS_MAX_NAME_CHARS, nonblank=True, clean=True
        )
    )


_Id = Annotated[StrictStr, AfterValidator(_identifier)]
_Name = Annotated[StrictStr, AfterValidator(_name)]
_Text = Annotated[
    StrictStr,
    AfterValidator(
        lambda v: _bounded_durable_text(
            v, "description", max_chars=EVAL_CORPUS_MAX_DESCRIPTION_CHARS, nonblank=True, clean=True
        )
    ),
    AfterValidator(_visible),
]
_Exact = Annotated[StrictStr, BeforeValidator(_exact)]
_Currency = Annotated[StrictStr, AfterValidator(_currency)]
_Time = Annotated[StrictStr, AfterValidator(_timestamp)]
_Probability = Annotated[_Exact, AfterValidator(_probability)]


class MetricDomainV1(_PortableModel):
    """Inclusive bounds in the metric's unit."""

    min: _Exact | None = Field(default=None, exclude_if=lambda v: v is None)
    max: _Exact | None = Field(default=None, exclude_if=lambda v: v is None)

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.min is None and self.max is None:
            raise ValueError("Give at least one bound.")
        if (
            self.min is not None
            and self.max is not None
            and Fraction(self.min) >= Fraction(self.max)
        ):
            raise ValueError("Set min below max.")
        return self


class MetricPopulationV1(_PortableModel):
    eligible: _Text
    unit_id: _Id
    completion: _Id
    failure: _Text


class MetricMeanV1(_PortableModel):
    kind: Literal["mean"]
    contribution: _Id


class MetricRatioV1(_PortableModel):
    kind: Literal["ratio_of_sums"]
    basis: Literal["binary_per_unit", "general"]
    numerator: _Id
    denominator: _Id

    @model_validator(mode="after")
    def distinct(self) -> Self:
        if _id_key(self.numerator) == _id_key(self.denominator):
            raise ValueError("Name distinct contributions.")
        return self


class MetricCountV1(_PortableModel):
    """One indicator per member of an independently closed, fixed population."""

    kind: Literal["count"]
    contribution: _Id
    population_id: _Id
    exposure_revision: _Id
    exposure: _Integer = Field(gt=0)


MetricReducerV1 = Annotated[
    MetricMeanV1 | MetricRatioV1 | MetricCountV1, Field(discriminator="kind")
]


class MetricSampleBaselineV1(_PortableModel):
    kind: Literal["sample"]
    sample: _Id


class MetricWindowBaselineV1(_PortableModel):
    kind: Literal["release_window"]
    release: _Id
    start: _Time
    end: _Time

    @model_validator(mode="after")
    def ordered(self) -> Self:
        if self.start >= self.end:
            raise ValueError("Set the start before the end.")
        return self


MetricBaselineV1 = Annotated[
    MetricSampleBaselineV1 | MetricWindowBaselineV1, Field(discriminator="kind")
]


class _Source(_PortableModel):
    binding: _Id
    revision: _Id
    reference_revision: _Id
    eval_target: Annotated[StrictStr, AfterValidator(lambda v: _module_attribute(v, "eval_target"))]
    trial_observer: _Id
    live_observer: _Id
    evidence_fields: tuple[_Id, ...] = Field(min_length=1, max_length=_MAX_ENTRIES)

    @field_validator("evidence_fields", mode="before")
    @classmethod
    def ordered(cls, value: object) -> object:
        return _entries(value, "evidence_fields")

    @field_validator("evidence_fields")
    @classmethod
    def unique(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len({_id_key(key) for key in value}) != len(value):
            raise ValueError("List each evidence field once.")
        return tuple(sorted(value))


class MetricNamedCheckV1(_Source):
    kind: Literal["named_check"]
    check: _Id


class MetricHostScorerV1(_Source):
    kind: Literal["host_scorer"]
    scorer: _Id


class MetricConnectionV1(_Source):
    kind: Literal["connection"]
    check: _Id
    connection: _Id
    resource: _Id
    observed_field: _Id
    event_id: _Id

    @model_validator(mode="after")
    def distinct(self) -> Self:
        if _id_key(self.observed_field) == _id_key(self.event_id):
            raise ValueError("Name a separate immutable event identity.")
        return self


MetricSourceV1 = Annotated[
    MetricNamedCheckV1 | MetricHostScorerV1 | MetricConnectionV1, Field(discriminator="kind")
]


class MetricStratumV1(_PortableModel):
    id: _Id
    weight: Annotated[_Exact, AfterValidator(_positive)]


class MetricSpendV1(_PortableModel):
    amount: _Exact
    currency: _Currency

    @field_validator("amount")
    @classmethod
    def nonnegative(cls, value: str) -> str:
        if Fraction(value) < 0:
            raise ValueError("Use a nonnegative amount.")
        return value


class MetricDecisionV1(_PortableModel):
    independent_unit: _Id
    strata: tuple[MetricStratumV1, ...] = Field(min_length=1, max_length=_MAX_ENTRIES)
    risk: _Probability
    power: _Probability
    max_correctness_loss: Annotated[_Exact, AfterValidator(_fraction)]
    max_spend: MetricSpendV1
    stratum_field: _Id | None = Field(default=None, exclude_if=lambda v: v is None)
    missing_evidence: Literal["require_complete", "worst_case"]

    @model_validator(mode="after")
    def assignment(self) -> Self:
        if len(self.strata) > 1 and self.stratum_field is None:
            raise PydanticCustomError("metric_terms", "Specify stratum_field for multiple strata.")
        return self

    @field_validator("strata", mode="before")
    @classmethod
    def ordered(cls, value: object) -> object:
        return _entries(value, "strata")

    @field_validator("strata")
    @classmethod
    def mix(cls, value: tuple[MetricStratumV1, ...]) -> tuple[MetricStratumV1, ...]:
        ids = {_id_key(s.id) for s in value}
        if (
            len(ids) != len(value)
            or ("all" in ids and len(ids) > 1)
            or sum(Fraction(s.weight) for s in value) != 1
        ):
            raise ValueError("Use unique strata with weights summing to one.")
        return tuple(sorted(value, key=lambda s: s.id))


def _table(value: object) -> dict[str, Any]:
    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


def _number(value: object) -> Fraction | None:
    try:
        return Fraction(_exact(value))
    except ValueError:
        return None


def _term_problems(data: dict[str, Any]) -> Iterator[tuple[str, str]]:
    """Check independent relationships even when other fields could not be parsed."""
    domain = _table(data.get("domain"))
    low, high = _number(domain.get("min")), _number(domain.get("max"))
    target, gain = _number(data.get("target")), _number(data.get("minimum_gain"))
    if data.get("unit") == "fraction" and domain:
        for bound, actual, expected in (("min", low, 0), ("max", high, 1)):
            if bound not in domain or (actual is not None and actual != expected):
                yield f"domain.{bound}", f"Set {bound} to {expected} for a fraction."
        # A wrong fraction bound cannot make an otherwise valid target or gain wrong.
        low, high = Fraction(0), Fraction(1)
    elif low is not None and high is not None and low >= high:
        low = high = None
    unit = data.get("unit")
    if isinstance(unit, str):
        try:
            _identifier(unit)
        except ValueError:
            unit = None
    if isinstance(unit, str) and (unit == "money") != (data.get("currency") is not None):
        yield "currency", "Give one uppercase currency code only for money."
    target_fix = "Choose a target inside the domain."
    gain_fix = "Choose a positive attainable gain."
    reducer = _table(data.get("reducer"))
    if reducer.get("kind") == "count":
        try:
            exposure = _read_integer(reducer.get("exposure"))
        except ValueError:
            exposure = 0  # The schema reports invalid exposure separately.
        if exposure > 0:
            first = max(0, ceil(low)) if low is not None else 0
            last = min(exposure, floor(high)) if high is not None else exposure
            low, high = Fraction(first), Fraction(last)
            if first >= last:
                yield "domain", "Include at least two whole counts from zero through exposure."
            target_fix = "Choose a target between the lowest and highest whole counts allowed by the domain and exposure."
            gain_fix = "Choose a positive gain below the span of whole counts allowed by the domain and exposure."
    if target is not None and (
        (low is not None and target < low) or (high is not None and target > high)
    ):
        yield "target", target_fix
    if gain is not None and (
        gain <= 0 or (low is not None and high is not None and gain >= high - low)
    ):
        yield "minimum_gain", gain_fix
    decision = _table(data.get("decision"))
    if decision.get("missing_evidence") == "worst_case" and domain:
        for bound in ("min", "max"):
            if bound not in domain:
                yield f"domain.{bound}", "Supply both finite bounds or require complete evidence."
    strata = decision.get("strata")
    if (
        isinstance(strata, (list, tuple))
        and len(strata) > 1
        and decision.get("stratum_field") is None
    ):
        yield (
            "decision.stratum_field",
            "Name the evidence field that assigns each unit to a stratum.",
        )
    source, population = _table(data.get("source")), _table(data.get("population"))
    fields = source.get("evidence_fields")
    if isinstance(fields, (list, tuple)) and fields and all(isinstance(v, str) for v in fields):
        try:
            for field in fields:
                _identifier(field)
        except ValueError:
            return
        for name, key in (
            ("population.unit_id", population.get("unit_id")),
            ("population.completion", population.get("completion")),
            ("decision.independent_unit", decision.get("independent_unit")),
            ("decision.stratum_field", decision.get("stratum_field")),
            ("source.observed_field", source.get("observed_field")),
            ("source.event_id", source.get("event_id")),
        ):
            if isinstance(key, str) and key not in fields:
                yield name, "Include this field in source.evidence_fields."


class CustomMetricV1(_PortableModel):
    """All proposed terms for one measure and a single comparison."""

    id: Annotated[StrictStr, AfterValidator(_metric_id)]
    display_name: _Name
    meaning: _Text
    unit: _Id
    currency: _Currency | None = Field(default=None, exclude_if=lambda v: v is None)
    direction: Literal["maximize", "minimize"]
    domain: MetricDomainV1
    target: _Exact
    minimum_gain: _Exact
    baseline: MetricBaselineV1
    population: MetricPopulationV1
    reducer: MetricReducerV1
    source: MetricSourceV1
    decision: MetricDecisionV1

    @model_validator(mode="after")
    def terms(self) -> Self:
        for path, fix in _term_problems(self.model_dump(mode="json")):
            raise PydanticCustomError("metric_terms", "{path}: {fix}", {"path": path, "fix": fix})
        return self


class ProjectMetricsV1(_SchemaV1PortableModel):
    """An explicit file must contribute at least one term to the catalog."""

    schema_version: Literal[1] = Field()
    metrics: tuple[CustomMetricV1, ...] = Field(
        default=(), min_length=1, max_length=_MAX_ENTRIES, exclude_if=lambda v: not v
    )
    correctness_target: Annotated[_Exact, AfterValidator(_fraction)] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )

    @field_validator("metrics", mode="before")
    @classmethod
    def ordered(cls, value: object) -> object:
        return _entries(value, "metrics")

    @field_validator("metrics")
    @classmethod
    def unique(cls, value: tuple[CustomMetricV1, ...]) -> tuple[CustomMetricV1, ...]:
        if len({_id_key(m.id) for m in value}) != len(value):
            raise PydanticCustomError("metric_duplicate", "Declare each custom ID once.")
        return tuple(sorted(value, key=lambda m: m.id))

    @model_validator(mode="after")
    def nonempty(self) -> Self:
        if not self.metrics and self.correctness_target is None:
            raise ValueError("Declare a metric or a correctness target.")
        return self


def project_metrics_fingerprint(metrics: ProjectMetricsV1) -> str:
    validated = ProjectMetricsV1.model_validate(metrics.model_dump(mode="json"))
    return _content_revision(
        {
            "purpose": "project_metrics",
            "schema_version": 1,
            "document": validated.model_dump(mode="json"),
        },
        "project metrics",
    )


def metric_measurement_fingerprint(metric: CustomMetricV1) -> str:
    metric = CustomMetricV1.model_validate(metric)
    terms = metric.model_dump(
        mode="json", exclude={"display_name", "baseline", "target", "minimum_gain", "decision"}
    )
    return _content_revision(
        {"purpose": "metric_measurement", "schema_version": 1, "measurement": terms},
        "metric measurement",
    )

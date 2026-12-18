"""Exact local reductions. Only aggregate data crosses the report boundary."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from fractions import Fraction
from typing import Literal, Self

from pydantic import model_validator

from cayu.evals.metric_evidence import (
    MetricBuiltinV1,
    MetricChargesV1,
    MetricContributionV1,
    MetricEvidenceError,
    MetricManifestV1,
    MetricRatioScoreV1,
    MetricSampleV1,
    MetricScalarV1,
    MetricUnavailableV1,
    _Currency,
    _Digest,
    _Id,
    _in_domain,
    _Map,
    _public,
    _Record,
    _require,
    _Root,
    validate_metric_sample,
)
from cayu.evals.metrics import _BUILTIN_UNITS, CustomMetricV1, _Natural


def _decimal(value: Fraction) -> str | None:
    denominator = value.denominator
    scale = 0
    while denominator != 1:
        divisor = 10 if denominator % 10 == 0 else 5 if denominator % 5 == 0 else 2
        if denominator % divisor:
            return None
        denominator //= divisor
        scale += 1
    if not scale:
        return str(value.numerator)
    digits = str(abs(value.numerator) * 10**scale // value.denominator).zfill(scale + 1)
    return ("-" if value < 0 else "") + digits[:-scale] + "." + digits[-scale:]


class MetricValueV1(_Record):
    """A reduced rational. The decimal is absent exactly when it would need rounding."""

    numerator: str
    denominator: str
    decimal: str | None

    @model_validator(mode="after")
    def canonical(self) -> Self:
        n, d = int(self.numerator), int(self.denominator)
        _require(d > 0)
        value = Fraction(n, d)
        _require(
            str(value.numerator) == self.numerator
            and str(value.denominator) == self.denominator
            and self.decimal == _decimal(value)
        )
        return self

    @property
    def _fraction(self) -> Fraction:
        return Fraction(int(self.numerator), int(self.denominator))

    @classmethod
    def _exact(cls, value: Fraction) -> Self:
        return cls(
            numerator=str(value.numerator),
            denominator=str(value.denominator),
            decimal=_decimal(value),
        )


_Status = Literal[
    "measured",
    "incomplete",
    "no_eligible_work",
    "zero_denominator",
    "unknown_coverage",
    "outside_metric_domain",
]


class MetricAggregateV1(_Root):
    kind: Literal["metric_aggregate"]
    provenance: Literal["local_unverified"]
    metric_id: _Id
    measurement_fingerprint: _Digest
    proof_digest: _Digest
    execution_revision: _Digest
    input_schema_revision: _Digest
    scorer_revision: _Digest
    reducer_revision: _Digest
    uncertainty: Literal["not_estimated"]
    unit: _Id
    currency: _Currency | None
    status: _Status
    value: MetricValueV1 | None
    numerator_total: MetricValueV1
    denominator_total: MetricValueV1
    eligible: _Natural
    observed: _Natural
    scored: _Natural
    groups: _Natural
    scheduled_trials: _Natural
    repeated_trials: _Natural
    exposure: _Natural | None
    coverage: MetricValueV1 | None
    missing: _Map[_Natural]
    verified_correct: _Natural
    verified_incorrect: _Natural
    correction_rate: MetricValueV1 | None
    review_coverage: MetricValueV1 | None
    mandatory_requests: _Natural
    waiting_seconds: MetricValueV1 | None
    spend: MetricChargesV1

    @model_validator(mode="after")
    def consistent(self) -> Self:
        def check(valid: bool, field: str) -> None:
            _require(valid, "inconsistent_aggregate", field)

        known = self.exposure is not None
        check(not known or self.exposure == self.eligible, "exposure")
        check(self.scored <= self.observed <= self.eligible, "observed")
        check(self.groups <= self.eligible and bool(self.groups) == bool(self.eligible), "groups")
        check(
            self.repeated_trials <= self.scheduled_trials <= self.eligible
            and self.repeated_trials != 1,
            "repeated_trials",
        )
        check(self.verified_correct + self.verified_incorrect <= self.scored, "verified_correct")
        check(
            self.scored + sum(self.missing.values()) == self.eligible
            and all(self.missing.values()),
            "missing",
        )
        check(
            self.observed
            + self.missing.get("recorder_gap", 0)
            + self.missing.get("missing_observation", 0)
            == self.eligible,
            "observed",
        )
        check(self.coverage == (_ratio(self.scored, self.eligible) if known else None), "coverage")
        for field in ("review_coverage", "correction_rate"):
            rate = getattr(self, field)
            check(rate is None or 0 <= rate._fraction <= 1, field)
        n, d = self.numerator_total._fraction, self.denominator_total._fraction
        check(d >= 0, "denominator_total")
        if self.metric_id in _BUILTIN_UNITS:
            check(self.verified_correct + self.verified_incorrect == self.scored, "scored")
            if self.metric_id == "correctness":
                check((n, d) == (self.verified_correct, self.eligible), "denominator_total")
            else:
                check(d == self.verified_correct and n >= 0, "denominator_total")
            check(not self.missing or self.value is None, "value")
        if self.value is not None:
            check(bool(self.scored and d) and self.value._fraction == n / d, "value")
        outside = self.status == "outside_metric_domain"
        check(not outside or self.metric_id not in _BUILTIN_UNITS, "status")
        check(
            self.status == _status(known, self.eligible, bool(self.missing), d, outside), "status"
        )
        check(
            self.status not in ("measured", "outside_metric_domain") or self.value is not None,
            "value",
        )
        return self


def _status(
    known: bool, eligible: int, missing: bool, denominator: Fraction, outside: bool
) -> _Status:
    """First applicable status wins for both reduction and aggregate validation."""
    if not known:
        return "unknown_coverage"
    if not eligible:
        return "no_eligible_work"
    if missing:
        return "incomplete"
    if not denominator:
        return "zero_denominator"
    return "outside_metric_domain" if outside else "measured"


def _ratio(n: int, d: int) -> MetricValueV1 | None:
    return MetricValueV1._exact(Fraction(n, d)) if d else None


@_public
def reduce_metric(
    sample: MetricSampleV1 | Iterable[MetricContributionV1],
    *,
    manifest: MetricManifestV1 | None = None,
) -> MetricAggregateV1:
    """Reconcile a closed roster and recorded grades. No scoring, inference or authorization."""
    if isinstance(sample, MetricSampleV1):
        _require(manifest is None, "unknown_field", "manifest")
        batch = validate_metric_sample(sample)
    else:
        if manifest is None:
            raise MetricEvidenceError("field_required", "manifest")
        batch = MetricSampleV1.create(manifest, sample)
    manifest = batch.manifest
    ctx, index = manifest.context, manifest._intake
    metric = ctx.definition
    eligible = len(index.rows)
    missing: Counter[str] = Counter()
    if absent := eligible - len(batch.contributions):
        missing["missing_observation"] = absent
    n, d = Fraction(0), Fraction(0)
    observed = correct = incorrect = reviewed = corrected = mandatory = waiting = 0
    simulated = False
    for grade in batch.contributions:
        evidence, result = grade.evidence, grade.result
        observed += evidence.state != "recorder_gap"
        if isinstance(result, MetricUnavailableV1):
            missing[result.reason] += 1
        if outcome := evidence.outcome:
            correct += outcome.verdict == "correct"
            incorrect += outcome.verdict == "incorrect"
            reviewed += outcome.review != "unreviewed"
            corrected += outcome.review == "corrected"
            mandatory += sum(request.mandatory for request in outcome.requests)
            simulated |= any(request.simulated for request in outcome.requests)
            waiting += sum(request.waiting_ms or 0 for request in outcome.requests)
            if metric.id == "cost":
                n += Fraction(sum(a.cost_micros for a in outcome.attempts), 1_000_000)
            elif metric.id == "time":
                n += Fraction(sum(a.elapsed_ms for a in outcome.attempts), 1_000)
            elif metric.id == "attention":
                n += len(outcome.requests)
        elif isinstance(result, MetricRatioScoreV1):
            n += Fraction(result.numerator.value)
            d += Fraction(result.denominator.value)
        elif isinstance(result, MetricScalarV1):
            n += Fraction(result.contribution.value)
            d += 1

    scored = eligible - missing.total()
    if isinstance(metric, MetricBuiltinV1):
        if metric.id == "correctness":
            n, d = Fraction(correct), Fraction(eligible)
        else:
            d = Fraction(correct)
    elif metric.reducer.kind == "count":
        d = Fraction(bool(scored))
    known = manifest.closure is not None
    outside = False
    value = n / d if d and scored else None
    if isinstance(metric, CustomMetricV1):
        if metric.reducer.kind == "count" and missing:
            value = None
        if value is not None:
            outside = not _in_domain(metric, value)
    elif missing:
        # Unverified work can change the completion denominator.
        value = None
    builtin = isinstance(metric, MetricBuiltinV1)
    return MetricAggregateV1(
        schema_version=1,
        kind="metric_aggregate",
        provenance="local_unverified",
        metric_id=metric.id,
        measurement_fingerprint=ctx.measurement_fingerprint,
        proof_digest=batch.sample_digest,
        execution_revision=ctx.execution_revision,
        input_schema_revision=ctx.input_schema_revision,
        scorer_revision=ctx.scorer_revision,
        reducer_revision=ctx.reducer_revision,
        uncertainty="not_estimated",
        unit=metric.unit,
        currency=ctx.result_currency,
        status=_status(known, eligible, bool(missing), d, outside),
        value=MetricValueV1._exact(value) if value is not None else None,
        numerator_total=MetricValueV1._exact(n),
        denominator_total=MetricValueV1._exact(d),
        eligible=eligible,
        observed=observed,
        scored=scored,
        groups=index.groups,
        scheduled_trials=index.scheduled_trials,
        repeated_trials=index.repeated_trials,
        exposure=manifest.closure.count if manifest.closure else None,
        coverage=_ratio(scored, eligible) if known else None,
        missing=dict(sorted(missing.items())),
        verified_correct=correct,
        verified_incorrect=incorrect,
        correction_rate=_ratio(corrected, reviewed),
        review_coverage=_ratio(reviewed, eligible) if known and builtin else None,
        mandatory_requests=mandatory,
        waiting_seconds=_ratio(waiting, 1000) if builtin and not simulated and observed else None,
        spend=manifest.spend,
    )

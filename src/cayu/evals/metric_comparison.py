"""Replay one frozen comparison. Plans and evidence stay with the caller."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from fractions import Fraction as F
from typing import Literal, Self

from pydantic import model_validator

from cayu.evals.metric_binding import (
    _LOCAL,
    MetricDesignContextV1,
    MetricProfileV1,
    MetricProtocolV1,
    MetricQualificationCommitmentV1,
    MetricRosterV1,
    MetricThresholdsV1,
    MetricTrialPositionV1,
    _admit,
    _available,
    _Binder,
    _BoundSample,
    _check_positions,
    _Direction,
    _isolate,
    _Planned,
    _positions,
    _Role,
    _route,
    _sample_time,
    _scale,
    _seed,
    _Slot,
    _SourceKey,
    _unit,
)
from cayu.evals.metric_evidence import (
    MetricContributionV1,
    MetricEvidenceError,
    MetricRatioScoreV1,
    MetricSampleV1,
    MetricScalarV1,
    MetricUnavailableV1,
    _at,
    _batch_digest,
    _Currency,
    _Digest,
    _Id,
    _Map,
    _Name,
    _Natural,
    _public,
    _require,
    _Rows,
    _Time,
)
from cayu.evals.metric_exact import (
    MetricGateV1,
    _AnalysisRecord,
    _bounds,
    _difference,
    _Document,
    _gate,
    _Method,
    _Output,
    _Triple,
    _Unit,
    _value,
)
from cayu.evals.metric_reduction import MetricValueV1, reduce_metric
from cayu.evals.metrics import (
    CustomMetricV1,
    _Exact,
)


class MetricArmV1(_AnalysisRecord):
    objective: MetricRosterV1
    correctness: MetricRosterV1 | None


class MetricArmDesignV1(_AnalysisRecord):
    objective: MetricDesignContextV1
    correctness: MetricDesignContextV1 | None


class MetricComparisonAdmissionV1(_Document):
    kind: Literal["metric_comparison_admission"]
    plan_digest: _Digest
    frozen_at: _Time
    arms: _Rows[MetricArmV1]


class MetricComparisonPlanV1(_Document):
    kind: Literal["metric_comparison_plan"]
    method: _Method
    qualification: MetricQualificationCommitmentV1
    qualification_digest: _Digest
    arms: _Rows[MetricArmDesignV1]
    positions: _Rows[MetricTrialPositionV1]
    prepared_at: _Time
    pilot_closed_at: _Time | None
    previous_sample_digest: _Digest | None
    seed_subject: MetricProfileV1 | None
    previous_target: _Unit | None
    pilot_digest: _Digest | None
    excluded_cases: _Rows[_Name]
    excluded_groups: _Rows[_Name]
    excluded_units: _Rows[_SourceKey]
    excluded_events: _Rows[_SourceKey]
    live_assignment: _Rows[_Name] | None

    @property
    def protocol(self) -> MetricProtocolV1:
        return self.qualification.protocol

    @property
    def trial(self) -> bool:
        return self.arms[0].objective.scope.kind == "trial"

    @model_validator(mode="after")
    def bound(self) -> Self:
        q = self.qualification
        _require(q.result == "qualified", "unqualified_measurement", "qualification.result")
        _require(
            self.qualification_digest == q.proof_digest, "digest_mismatch", "qualification_digest"
        )
        _require(len(self.arms) in (2, 3), "invalid_range", "arms")
        ref = self.arms[0].objective
        _require(
            self.previous_target is None or ref.definition.id == "correctness",
            "protocol_mismatch",
            "previous_target",
        )
        seed = self.seed_subject
        _require(self.trial == (seed is not None), "seed_mismatch", "seed_subject")
        _require(self.trial == (self.pilot_digest is not None), "pilot_commitment", "pilot_digest")
        _available(q.as_of, self.prepared_at, "qualification.as_of")
        _positions(self.positions, self.trial)
        _require(
            self.trial == (self.pilot_closed_at is not None), "pilot_commitment", "pilot_closed_at"
        )
        if self.pilot_closed_at:
            _available(self.pilot_closed_at, self.prepared_at, "pilot_closed_at")
        if self.trial:
            _require(self.previous_sample_digest is None, "invalid_field", "previous_sample_digest")
            _require(self.live_assignment is None, "live_assignment_mismatch", "live_assignment")
        if seed:
            same = _seed(seed) == _seed(ref.subject)
            _require(
                seed.role == "seed"
                and len(self.arms) == (2 if same else 3)
                and (same or _seed(self.arms[2].objective.subject) == _seed(seed)),
                "seed_mismatch",
                "seed_subject",
            )
        else:
            _require(len(self.arms) == 2, "invalid_range", "arms")
        cases, groups = set(self.excluded_cases), set(self.excluded_groups)
        for values, expected, name in (
            (cases, q.cases, "excluded_cases"),
            (groups, q.groups, "excluded_groups"),
            (set(self.excluded_units), q.units, "excluded_units"),
            (set(self.excluded_events), q.events, "excluded_events"),
        ):
            _require(values.issuperset(expected), "incomplete_exclusions", name)
            object.__setattr__(self, name, tuple(sorted(values)))
        slots = []
        for i, a in enumerate(self.arms):
            ctx = a.objective
            path = f"arms[{i}]"
            role: _Role = "objective" if self.trial else ("previous" if i == 0 else "new")
            _require(
                ctx.scope.kind == ref.scope.kind,
                "scope_mismatch",
                path + ".objective.context.scope.kind",
            )
            if self.trial:
                _require(
                    ctx.scope.cohort == "sealed",
                    "cohort_mismatch",
                    path + ".objective.context.scope.cohort",
                )
                _require(
                    ctx.subject.role == ("incumbent", "candidate", "seed")[i],
                    "role_mismatch",
                    path + ".objective.context.subject.role",
                )
            slot = _Slot(role, path + ".objective", _Planned(a.objective), i)
            slots.append(slot)
            _require(
                (a.correctness is not None) == (self.trial and ref.definition.id != "correctness"),
                "guard_metric",
                path + ".correctness",
            )
            if a.correctness:
                slots.append(_Slot("guard", path + ".correctness", _Planned(a.correctness), i))
        _Binder(q.intended, q.parity, q.protocol, slots, self.live_assignment)
        if not self.trial:
            for i, arm in enumerate(self.arms):
                window = arm.objective.scope
                if i == 0 and self.previous_sample_digest:
                    _require(
                        window.end is not None and window.end <= self.prepared_at,
                        "future_input",
                        "previous_sample_digest",
                    )
                else:
                    _require(
                        window.start is not None and self.prepared_at <= window.start,
                        "late_plan",
                        "prepared_at",
                    )
        else:
            _isolate_positions(self.positions, cases, groups)
        return self

    def _bind(self, a: MetricComparisonAdmissionV1) -> _Binder:
        _require(a.plan_digest == self.digest, "digest_mismatch", "admission.plan_digest")
        _require(len(a.arms) == len(self.arms), "sample_set_mismatch", "admission.arms")
        _available(self.prepared_at, a.frozen_at, "admission.frozen_at")
        slots = []
        for i, (design, arm) in enumerate(zip(self.arms, a.arms, strict=True)):
            path = f"arms[{i}]"
            role: _Role = "objective" if self.trial else ("previous" if i == 0 else "new")
            pinned = i == 0 and self.previous_sample_digest is not None
            _admit(
                design.objective,
                arm.objective,
                path + ".objective",
                self.prepared_at,
                a.frozen_at,
                fresh=not pinned,
            )
            if end := design.objective.scope.end:
                _available(end, a.frozen_at, "admission.frozen_at")
            slots.append(_Slot(role, path + ".objective", arm.objective, i))
            if arm.correctness and design.correctness:
                _admit(
                    design.correctness,
                    arm.correctness,
                    path + ".correctness",
                    self.prepared_at,
                    a.frozen_at,
                )
                slots.append(_Slot("guard", path + ".correctness", arm.correctness, i))
            elif arm.correctness or design.correctness:
                raise MetricEvidenceError("guard_metric", path + ".correctness")
        q = self.qualification
        binder = _Binder(
            q.intended,
            q.parity,
            q.protocol,
            slots,
            self.live_assignment,
            excluded_units=self.excluded_units,
            excluded_events=self.excluded_events,
        )
        if self.trial:
            _check_positions(a.arms[0].objective, self.positions)
        exclusions = (set(self.excluded_cases), set(self.excluded_groups))
        for slot in slots:
            _isolate(slot, *exclusions)
        return binder


def _isolate_positions(
    rows: tuple[MetricTrialPositionV1, ...], cases: set[str], groups: set[str]
) -> None:
    for i, row in enumerate(rows):
        _require(row.case_key not in cases, "partition_overlap", f"positions[{i}].case_key")
        _require(row.group_id not in groups, "partition_overlap", f"positions[{i}].group_id")


class MetricComparisonEvidenceV1(_Document):
    kind: Literal["metric_comparison_evidence"]
    admission: MetricComparisonAdmissionV1
    completed_at: _Time
    plan_digest: _Digest
    samples: _Rows[MetricSampleV1]
    checks: _Map[bool | None]


class MetricComparisonV1(_Output):
    kind: Literal["metric_comparison"]
    as_of: _Time
    host_checks: _Rows[_Name]
    method: _Method
    metric_id: _Id
    unit: _Name
    currency: _Currency
    protocol: MetricThresholdsV1
    qualification_status: Literal["qualification committed, not replayed"]
    guard_metric_id: _Id | None
    guard_measurement_fingerprint: _Digest | None
    guard_direction: _Direction | None
    guard_status: Literal["built_in", "not_applicable"]
    guards: Literal["not_applicable", "incumbent_only", "incumbent_and_seed"]
    target_values: _Rows[_Exact | None]
    wins: _Natural | None
    losses: _Natural | None
    ties: _Natural | None
    gain: MetricGateV1
    targets: _Rows[MetricGateV1]
    incumbent_loss: MetricGateV1 | None
    seed_loss: MetricGateV1 | None
    checks: _Rows[MetricGateV1]
    spend: MetricValueV1


def _shape(bound: _BoundSample, p: MetricProtocolV1) -> str | None:
    if bound.partition in bound.origins.ambiguous:
        return "ambiguous_origin"
    roster = bound.sample.manifest._intake
    counts = Counter(bound.cells.values())
    cases = {r.trial.case_key for r in roster.rows if r.trial}
    if (
        (cases and len(cases) != len(roster.rows))
        or len(roster.rows) != roster.groups
        or _scale(roster.context) is None
    ):
        return "grouped_method_required"
    if counts.keys() != p.weights.keys():
        return "missing_stratum"
    if sum(n * n for n in counts.values()) * p.places > p.work_limit:
        return "calculation_budget"
    return None


def _bit(grade: MetricContributionV1) -> int | None:
    result = grade.result
    if isinstance(result, MetricUnavailableV1):
        return None
    if isinstance(result, MetricRatioScoreV1):
        return int(result.numerator.value)
    if isinstance(result, MetricScalarV1):
        return int(result.contribution.value)
    return int(grade.evidence.outcome is not None and grade.evidence.outcome.verdict == "correct")


_REMEDIES = {
    "ambiguous_origin": (
        "Independent units or separate runs share an id. Give each unit a stable id "
        "and pass each run's own event ids within the source namespace. Capture again."
    ),
    "unknown_coverage": "Supply independent closure evidence for the eligible roster.",
    "incomplete": "Restore missing baseline grades or supply a complete baseline.",
}


def _stop(reason: str, *, blocked: bool = False) -> MetricGateV1:
    return MetricGateV1(
        status="blocked" if blocked else "abstained",
        reason=reason,
        message=_REMEDIES.get(reason),
    )


def _mix(cells: Iterable[tuple[F, _Triple]]) -> _Triple:
    x = lo = hi = F(0)
    for weight, (v, lwr, upr) in cells:
        x += weight * v
        lo += weight * lwr
        hi += weight * upr
    return x, lo, hi


def _cell(
    a: list[int], b: list[int], paired: bool, q: F, places: int, counts: Counter[int] | None = None
) -> _Triple:
    if not b:
        k, n = sum(a), len(a)
        return F(k, n), *_bounds(k, n, q, places)
    if not paired:
        return _difference(sum(a), len(a), sum(b), len(b), q, places)
    delta = Counter(x - y for x, y in zip(a, b, strict=True))
    if counts is not None:
        counts.update(delta)
    return _difference(delta[1], len(a), delta[-1], len(a), q, places)


def _assess(
    p: MetricProtocolV1,
    samples: list[_BoundSample],
    direction: _Direction,
    threshold: str,
    *,
    loss: bool = False,
    counts: Counter[int] | None = None,
) -> MetricGateV1:
    # Put the positive term first. A loss reverses the objective of correctness.
    absolute = len(samples) == 1
    if not absolute and (direction == "maximize") != loss:
        samples = samples[::-1]
    cells = []
    missing = False
    groups = 0
    paired = samples[0].sample.manifest.context.scope.kind == "trial"
    for bound in samples:
        sample = bound.sample
        m = sample.manifest
        if reason := _shape(bound, p):
            return _stop(reason)
        report = reduce_metric(sample)
        if report.status == "unknown_coverage":
            return _stop(report.status, blocked=True)
        groups += report.groups
        values = {s.evidence.deduplication_key: _bit(s) for s in sample.contributions}
        by_cell: dict[str, dict[object, int | None]] = {k: {} for k in p.weights}
        for key, entry in m._intake.by_key.items():
            bit = values.get(key)
            missing |= bit is None
            by_cell[bound.cells[key]][entry.pair or key] = bit
        cells.append(by_cell)
    # Binding guarantees every binary completion is in the declared domain.
    if missing and p.decision.missing_evidence == "require_complete":
        return _stop("missing_grades", blocked=True)
    scale = _scale(samples[0].sample.manifest.context) or 1

    def complete(high: int) -> _Triple:
        terms = []
        for cell, weight in p.weights.items():
            arrays = []
            for i, values in enumerate(cells):
                rows = values[cell]
                arrays.append([v if v is not None else high ^ i for _, v in sorted(rows.items())])
            q = F(p.cell_risk[cell]) / (2 if absolute else 4)
            terms.append(
                (
                    weight * scale,
                    _cell(
                        arrays[0],
                        [] if absolute else arrays[1],
                        paired,
                        q,
                        p.places,
                        None if missing else counts,
                    ),
                )
            )
        return _mix(terms)

    bounds = complete(0)
    if missing:
        bounds = bounds[0], bounds[1], complete(1)[2]
    gate = _gate(
        bounds,
        groups // len(samples) if paired else groups,
        F(threshold),
        unit="fraction" if loss else _unit(samples[0].sample.manifest.context),
        minimum=not (absolute or loss),
        upper=loss or (absolute and direction == "minimize"),
        missing=missing,
    )
    return (
        _stop("missing_grades", blocked=True) if missing and gate.status == "inconclusive" else gate
    )


def _spend(samples: Iterable[MetricSampleV1], currency: str) -> F:
    total = F(0)
    for i, sample in enumerate(samples):
        spend = sample.manifest.spend
        _require(
            spend.currency == currency, "currency_mismatch", f"samples[{i}].manifest.spend.currency"
        )
        total += F(spend.workload) + F(spend.grading) + F(spend.observation)
    return total


@_public
def compare_metrics(
    plan: MetricComparisonPlanV1, evidence: MetricComparisonEvidenceV1
) -> MetricComparisonV1:
    plan = MetricComparisonPlanV1.model_validate(plan)
    e = MetricComparisonEvidenceV1.model_validate(evidence)

    _require(e.plan_digest == plan.digest, "digest_mismatch", "plan_digest")
    p = plan.protocol
    binder = plan._bind(e.admission)
    _available(e.admission.frozen_at, e.completed_at, "completed_at")
    supplied = {_route(s.manifest.context): (i, s) for i, s in enumerate(e.samples)}
    expected = {_route(slot.roster.context) for slot in binder.slots}
    _require(
        len(supplied) == len(e.samples) == len(binder.slots) and supplied.keys() == expected,
        "sample_set_mismatch",
        "samples",
    )
    _require(e.checks.keys() == p.checks.keys(), "check_set_mismatch", "checks")
    arms = []
    guards = []
    for slot in binder.slots:
        i, sample = supplied[_route(slot.roster.context)]
        if slot.role == "previous" and plan.previous_sample_digest:
            _require(
                plan.previous_sample_digest == sample.sample_digest,
                "digest_mismatch",
                "previous_sample_digest",
            )
            _available(sample.manifest.closed_at, plan.prepared_at, "previous_sample_digest")
        _sample_time(
            sample, e.admission.frozen_at if plan.trial else None, e.completed_at, f"samples[{i}]"
        )
        (guards if slot.role == "guard" else arms).append(
            binder.bind(slot, sample, f"samples[{i}]")
        )
    if not guards:
        guards = arms
    counts: Counter[int] = Counter()
    gain = _assess(p, arms[:2], p.direction, p.minimum_gain, counts=counts)
    targets = []
    target_values = []
    for i, s in enumerate(arms[:2]):
        metric = s.sample.manifest.context.definition
        target = (
            metric.target
            if isinstance(metric, CustomMetricV1)
            else p.target
            if i
            else plan.previous_target
        )
        target_values.append(target)
        targets.append(
            _assess(p, [s], p.direction, target) if target is not None else _stop("no_target")
        )

    def guard(i: int) -> MetricGateV1:
        return _assess(
            p,
            [guards[i], guards[1]],
            p.correctness_direction,
            p.decision.max_correctness_loss,
            loss=True,
        )

    checks = []
    for key in sorted(e.checks):
        passed = e.checks[key]
        checks.append(
            _stop("missing_check", blocked=True)
            if passed is None
            else MetricGateV1(status="pass" if passed else "fail", reason=p.checks[key])
        )
    cap = p.decision.max_spend
    spend = _spend(e.samples, cap.currency)
    checks.append(
        MetricGateV1(status="pass" if spend <= F(cap.amount) else "fail", reason="budget")
    )
    proof = _batch_digest(
        "comparison",
        [
            plan.digest,
            e.admission.digest,
            e.completed_at,
            sorted(s.sample_digest for s in e.samples),
            dict(e.checks),
        ],
    )
    guard_design = (plan.arms[1].correctness or plan.arms[1].objective) if plan.trial else None
    return MetricComparisonV1(
        schema_version=1,
        kind="metric_comparison",
        as_of=e.completed_at,
        host_checks=(
            "source_identity",
            "independent_capture",
            "precommitment",
            "pilot_precedence" if plan.trial else "live_admission_record",
        ),
        method=plan.method,
        provenance=_LOCAL,
        proof_digest=proof,
        metric_id=plan.qualification.intended.definition.id,
        unit=_unit(plan.qualification.intended),
        currency=cap.currency,
        protocol=p.public_terms(plan.qualification.intended),
        qualification_status="qualification committed, not replayed",
        guard_metric_id=guard_design.definition.id if guard_design else None,
        guard_measurement_fingerprint=guard_design.measurement_fingerprint
        if guard_design
        else None,
        guard_direction=p.correctness_direction if guard_design else None,
        guard_status="built_in" if guard_design else "not_applicable",
        guards="not_applicable"
        if not plan.trial
        else "incumbent_only"
        if len(guards) == 2
        else "incumbent_and_seed",
        wins=counts[1] if counts else None,
        losses=counts[-1] if counts else None,
        ties=counts[0] if counts else None,
        gain=gain,
        targets=tuple(targets),
        target_values=tuple(target_values),
        incumbent_loss=guard(0) if plan.trial else None,
        seed_loss=guard(2) if len(guards) == 3 else None,
        checks=tuple(checks),
        spend=_value(spend),
    )


def verify_metric_comparison_v1(
    saved: bytes | str | bytearray,
    plan: bytes | str | bytearray,
    evidence: bytes | str | bytearray,
) -> MetricComparisonV1:
    """Replay three V1 JSON documents and require the complete canonical report.

    Return the regenerated local report. Equality cannot authenticate the inputs,
    establish custody of the original bytes or authorize a decision.
    """
    with _at("saved"):
        report = MetricComparisonV1.model_validate_json(saved)
    with _at("plan"):
        design = MetricComparisonPlanV1.model_validate_json(plan)
    with _at("evidence"):
        records = MetricComparisonEvidenceV1.model_validate_json(evidence)
    replay = compare_metrics(design, records)
    actual = report.to_json()
    expected = replay.to_json()
    _require(actual == expected, "comparison_mismatch", "saved")
    return replay

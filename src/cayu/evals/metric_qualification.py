"""Replay blinded calibration evidence. Never invoke a judge or authorize a run."""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction as F
from typing import Literal, Self

from pydantic import model_validator

from cayu.evals.metric_binding import (
    MetricDesignContextV1,
    MetricParityV1,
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
    _exclusions,
    _Origins,
    _Planned,
    _positions,
    _sample_time,
    _scale,
    _Slot,
)
from cayu.evals.metric_comparison import _LOCAL, _assess, _bit, _mix, _shape, _spend, _stop
from cayu.evals.metric_evidence import (
    MetricChargesV1,
    MetricContributionV1,
    MetricEvidenceError,
    MetricSampleV1,
    _at,
    _batch_digest,
    _check_result,
    _Currency,
    _Digest,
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
    _Document,
    _gate,
    _Method,
    _Output,
    _value,
)
from cayu.evals.metric_reduction import MetricValueV1, _Status, reduce_metric
from cayu.evals.metrics import CustomMetricV1, MetricSampleBaselineV1


class MetricRepeatGradeV1(_AnalysisRecord):
    grade_id: _Name
    repeat_index: _Natural
    grade: MetricContributionV1


class MetricLabelV1(_AnalysisRecord):
    evidence_digest: _Digest
    labeled_at: _Time
    label: bool


class MetricQualificationPlanV1(_Document):
    kind: Literal["metric_qualification_plan"]
    method: _Method
    protocol: MetricProtocolV1
    baseline_digest: _Digest
    reference: MetricDesignContextV1
    stronger: MetricDesignContextV1
    positions: _Rows[MetricTrialPositionV1]
    label_policy_digest: _Digest
    intended: MetricDesignContextV1
    parity: MetricParityV1
    prepared_at: _Time
    reviewer_choice: _Digest
    blind_commitment: _Digest
    split_commitment: _Digest
    reference_reuse: _Digest | None
    prices: MetricChargesV1

    def _slots(self) -> list[_Slot]:
        return [
            _Slot("reference", "reference", _Planned(self.reference)),
            _Slot("stronger", "stronger", _Planned(self.stronger), 1),
        ]

    @model_validator(mode="after")
    def experiment(self) -> Self:
        _Binder(self.intended, self.parity, self.protocol, self._slots())
        _positions(self.positions)
        a, b = self.reference, self.stronger
        for name, arm, role in (("reference", a, "incumbent"), ("stronger", b, "candidate")):
            _require(
                arm.scope.cohort == "calibration",
                "cohort_mismatch",
                name + ".context.scope.cohort",
            )
            _require(arm.subject.role == role, "role_mismatch", name + ".context.subject.role")
        _require(
            self.protocol.cap.currency == self.prices.currency,
            "currency_mismatch",
            "prices.currency",
        )
        return self


class MetricQualificationAdmissionV1(_Document):
    kind: Literal["metric_qualification_admission"]
    plan_digest: _Digest
    frozen_at: _Time
    reference: MetricRosterV1
    stronger: MetricRosterV1

    def slots(self) -> list[_Slot]:
        return [
            _Slot("reference", "reference", self.reference),
            _Slot("stronger", "stronger", self.stronger, 1),
        ]


class MetricBlindAssignmentV1(_AnalysisRecord):
    case_key: _Name
    reference_first: bool
    reference_alias: _Name
    stronger_alias: _Name
    challenge: bool


class MetricPanelV1(_Document):
    kind: Literal["metric_panel"]
    assignments: _Rows[MetricBlindAssignmentV1]
    search_cases: _Rows[_Name]
    protected_cases: _Rows[_Name]

    @model_validator(mode="after")
    def isolated(self) -> Self:
        cases = {a.case_key for a in self.assignments}
        aliases = {v for a in self.assignments for v in (a.reference_alias, a.stronger_alias)}
        _require(
            len(aliases) == 2 * len(cases) == 2 * len(self.assignments),
            "duplicate_alias",
            "assignments",
        )
        _require(
            cases.isdisjoint(self.search_cases + self.protected_cases),
            "partition_overlap",
            "assignments",
        )
        object.__setattr__(
            self, "assignments", tuple(sorted(self.assignments, key=lambda a: a.case_key))
        )
        for name in ("search_cases", "protected_cases"):
            object.__setattr__(self, name, tuple(sorted(getattr(self, name))))
        return self


class MetricQualificationEvidenceV1(_Document):
    kind: Literal["metric_qualification_evidence"]
    admission: MetricQualificationAdmissionV1
    labels: _Rows[MetricLabelV1]
    completed_at: _Time
    plan_digest: _Digest
    baseline: MetricSampleV1
    reference: MetricSampleV1
    stronger: MetricSampleV1
    grades: _Rows[MetricRepeatGradeV1]
    panel: MetricPanelV1
    split_proof: _Digest
    trial_parity: _Digest
    live_parity: _Digest
    extra_spend: MetricChargesV1

    @model_validator(mode="after")
    def canonical(self) -> Self:
        object.__setattr__(
            self, "labels", tuple(sorted(self.labels, key=lambda row: row.evidence_digest))
        )
        object.__setattr__(self, "grades", tuple(sorted(self.grades, key=lambda g: g.grade_id)))
        return self


class MetricQualificationV1(_Output):
    kind: Literal["metric_qualification"]
    as_of: _Time
    method: _Method
    result: Literal["qualified", "diagnostic_only"]
    reasons: _Rows[_Name]
    quality: MetricGateV1
    agreement: MetricGateV1
    disagreement: MetricGateV1
    baseline: MetricValueV1 | None
    baseline_level: MetricGateV1
    pooled_baseline: MetricValueV1 | None
    baseline_status: _Status
    baseline_coverage: MetricValueV1 | None
    protocol: MetricThresholdsV1
    within_output_variance: MetricValueV1 | None
    between_case_variance: MetricValueV1 | None
    currency: _Currency
    missing_cases: _Natural
    runs: _Natural
    quote: MetricValueV1
    spent: MetricValueV1
    host_checks: _Rows[_Name]

    @_public
    def commitment(
        self, plan: MetricQualificationPlanV1, evidence: MetricQualificationEvidenceV1
    ) -> MetricQualificationCommitmentV1:
        """Recover private typed commitments from the original inputs."""
        replay, commitment = _replay(plan, evidence)
        _require(
            (replay.result, replay.proof_digest) == (self.result, self.proof_digest),
            "digest_mismatch",
            "proof_digest",
        )
        return commitment


def _commit(
    p: MetricQualificationPlanV1,
    e: MetricQualificationEvidenceV1,
    result: Literal["qualified", "diagnostic_only"],
    origins: _Origins,
) -> MetricQualificationCommitmentV1:
    base = e.baseline.manifest
    cases, groups = _exclusions(
        [
            e.admission.reference,
            e.admission.stronger,
            MetricRosterV1._from_index(base._intake),
        ]
    )
    return MetricQualificationCommitmentV1(
        as_of=e.completed_at,
        intended=p.intended,
        protocol=p.protocol,
        parity=p.parity,
        result=result,
        source_digest=_batch_digest("qualification_inputs", [p.digest, e.digest]),
        cases=tuple(sorted(cases)),
        groups=tuple(sorted(groups)),
        units=tuple(sorted(origins.owners)),
        events=tuple(sorted(origins.observed)),
    )


def _grades(
    p: MetricQualificationPlanV1, e: MetricQualificationEvidenceV1
) -> dict[str, list[int | None]]:
    # Each ordinary grade anchors exactly one series. Bound work by supplied
    # grades before any traversal of the requested repeat indexes.
    panel = (e.reference, e.stronger)
    originals = {
        g.evidence.evidence_digest: (s.manifest.context, g) for s in panel for g in s.contributions
    }
    used = {
        r.id
        for s in (*panel, e.baseline)
        for g in s.contributions
        if (o := g.evidence.outcome)
        for r in (*o.attempts, *o.requests)
    }
    _require(
        len(e.grades) == len(originals) * p.protocol.repeats, "repeat_count_mismatch", "grades"
    )
    results: dict[str, dict[int, int | None]] = defaultdict(dict)
    for j, row in enumerate(e.grades):
        path = f"grades[{j}]"
        g, i = row.grade, row.repeat_index
        digest = g.evidence.evidence_digest
        _require(digest in originals, "unknown_output", path + ".grade.evidence.evidence_digest")
        _require(row.grade_id not in used, "grade_id_reused", path + ".grade_id")
        used.add(row.grade_id)
        ctx, ordinary = originals[digest]
        with _at(path + ".grade"):
            _check_result(ctx, g)
        # The evidence digest fixes one observation. Both judge revisions
        # are fixed by its context and checked above for every repeat.
        series = results[digest]
        _require(
            i < p.protocol.repeats and i not in series,
            "repeat_index_mismatch",
            path + ".repeat_index",
        )
        _require(
            i != 0 or ordinary.score_digest == g.score_digest,
            "ordinary_grade_mismatch",
            path + ".grade.score_digest",
        )
        series[i] = _bit(g) if _scale(ctx) is not None else None
    return {
        originals[k][1].evidence.deduplication_key: [v[i] for i in range(p.protocol.repeats)]
        for k, v in results.items()
    }


def _reliability(
    p: MetricQualificationPlanV1,
    e: MetricQualificationEvidenceV1,
    reference: _BoundSample,
    grades: dict[str, list[int | None]],
) -> tuple[MetricGateV1, MetricGateV1, int, MetricValueV1 | None, MetricValueV1 | None]:
    outputs = {
        g.evidence.evidence_digest: g.evidence
        for sample in (e.reference, e.stronger)
        for g in sample.contributions
    }
    labels = {}
    for i, label in enumerate(e.labels):
        event = outputs.pop(label.evidence_digest, None)
        if event is None:
            raise MetricEvidenceError("label_set_mismatch", f"labels[{i}].evidence_digest")
        _available(
            max(p.prepared_at, event.occurred_at), label.labeled_at, f"labels[{i}].labeled_at"
        )
        _available(label.labeled_at, e.completed_at, "completed_at")
        labels[event.deduplication_key] = label.label
    cases: dict[tuple[str, str], list[str]] = defaultdict(list)
    for arm in (e.admission.reference, e.admission.stronger):
        for key, entry in arm._index.by_key.items():
            cases[entry.row.stratum, entry.row.group_id].append(key)
    if any(s.manifest.closure is None for s in (e.reference, e.stronger)):
        stop = _stop("unknown_coverage", blocked=True)
        return stop, stop, 0, None, None
    if reason := _shape(reference, p.protocol):
        stop = _stop(reason)
        return stop, stop, 0, None, None
    missing = sum(
        any(key not in labels or key not in grades or None in grades[key] for key in keys)
        for keys in cases.values()
    )
    if missing:
        stop = (
            _stop("missing_label", blocked=True)
            if outputs
            else _stop("missing_repeat", blocked=True)
        )
        return stop, stop, missing, None, None
    agreement: dict[str, list[bool]] = defaultdict(list)
    disagreement: dict[str, list[bool]] = defaultdict(list)
    for (cell, _), keys in cases.items():
        agreement[cell].append(all(grades[k][0] == labels[k] for k in keys))
        disagreement[cell].append(any(len(set(grades[k])) > 1 for k in keys))

    def rate(data: dict[str, list[bool]], threshold: str, upper: bool) -> MetricGateV1:
        terms = []
        for cell, weight in p.protocol.weights.items():
            k, n = sum(data[cell]), len(data[cell])
            bounds = _bounds(k, n, F(p.protocol.cell_risk[cell]) / 2, p.protocol.places)
            terms.append((weight, (F(k, n), *bounds)))
        return _gate(_mix(terms), len(cases), F(threshold), upper=upper)

    if p.protocol.max_disagreement is None:
        differs = any(any(cell) for cell in disagreement.values())
        repeat = MetricGateV1(status="fail" if differs else "pass", reason="deterministic_replay")
    else:
        repeat = rate(disagreement, p.protocol.max_disagreement, True)
    # Descriptive sample variances only. Keep all repeats within an output
    # and give each independent panel case one mean across its two outputs.
    r = p.protocol.repeats
    totals = {key: row.count(1) for key, row in grades.items()}
    within = F(sum(x * (r - x) for x in totals.values()), len(totals) * r * (r - 1))
    means = [F(sum(totals[k] for k in keys), r * len(keys)) for keys in cases.values()]
    n = len(means)
    mean = sum(means, F(0)) / n
    between = sum(((x - mean) * (x - mean) for x in means), F(0)) / (n - 1) if n > 1 else None
    return (
        rate(agreement, p.protocol.min_agreement, False),
        repeat,
        0,
        _value(within),
        None if between is None else _value(between),
    )


def _bind_panel(
    p: MetricQualificationPlanV1, e: MetricQualificationEvidenceV1
) -> tuple[_BoundSample, _BoundSample, _BoundSample, dict[str, list[int | None]]]:
    for expected, actual, name in (
        (p.digest, e.plan_digest, "plan_digest"),
        (p.digest, e.admission.plan_digest, "admission.plan_digest"),
        (p.baseline_digest, e.baseline.sample_digest, "baseline_digest"),
        (p.blind_commitment, e.panel.digest, "blind_commitment"),
        (p.split_commitment, e.split_proof, "split_commitment"),
        (
            p.reference_reuse or e.reference.sample_digest,
            e.reference.sample_digest,
            "reference_reuse",
        ),
    ):
        _require(expected == actual, "digest_mismatch", name)
    base = e.baseline.manifest
    baseline = _Slot("baseline", "baseline.manifest", MetricRosterV1._from_index(base._intake))
    a = e.admission
    _available(base.closed_at, p.prepared_at, "baseline.manifest.closed_at")
    _available(p.prepared_at, a.frozen_at, "admission.frozen_at")
    ref, strong = a.slots()
    for name in ("reference", "stronger"):
        roster = getattr(a, name)
        sample = getattr(e, name)
        reuse = name == "reference" and p.reference_reuse is not None
        _admit(getattr(p, name), roster, name, p.prepared_at, a.frozen_at, fresh=not reuse)
        _sample_time(
            sample, None if reuse else a.frozen_at, p.prepared_at if reuse else e.completed_at, name
        )
    binder = _Binder(p.intended, p.parity, p.protocol, [baseline, ref, strong])
    _check_positions(a.reference, p.positions)
    metric = p.intended.definition
    if isinstance(metric, CustomMetricV1):
        source = metric.baseline
        if isinstance(source, MetricSampleBaselineV1):
            _require(
                base.sample_id == source.sample, "baseline_mismatch", "baseline.manifest.sample_id"
            )
        else:
            _require(
                (base.context.subject.release, base.context.scope.start, base.context.scope.end)
                == (source.release, source.start, source.end),
                "baseline_mismatch",
                "baseline.manifest.context",
            )
    cases = {r.case_key for r in p.positions}
    _require(
        {a.case_key for a in e.panel.assignments} == cases,
        "panel_case_mismatch",
        "panel.assignments",
    )
    return (
        binder.bind(baseline, e.baseline, "baseline"),
        binder.bind(ref, e.reference, "reference"),
        binder.bind(strong, e.stronger, "stronger"),
        _grades(p, e),
    )


@_public
def qualify_metric(
    plan: MetricQualificationPlanV1, evidence: MetricQualificationEvidenceV1
) -> MetricQualificationV1:
    return _replay(plan, evidence)[0]


def _replay(
    plan: MetricQualificationPlanV1, evidence: MetricQualificationEvidenceV1
) -> tuple[MetricQualificationV1, MetricQualificationCommitmentV1]:
    p = MetricQualificationPlanV1.model_validate(plan)
    e = MetricQualificationEvidenceV1.model_validate(evidence)
    base, ref, strong, grades = _bind_panel(p, e)
    reasons = []
    baseline = reduce_metric(base.sample)
    point = None
    if baseline.status != "measured":
        reasons.append("baseline_unavailable")
        level = _stop(
            baseline.status, blocked=baseline.status in ("unknown_coverage", "incomplete")
        )
    else:
        level = _assess(p.protocol, [base], p.protocol.direction, "0")
        if level.interval:
            point = level.interval.estimate
            level = MetricGateV1(status="pass", reason="level_estimated", interval=level.interval)
        elif (scale := _scale(base.sample.manifest.context)) and set(
            base.cells.values()
        ) == p.protocol.weights.keys():
            totals: dict[str, list[int]] = defaultdict(list)
            for g in base.sample.contributions:
                totals[base.cells[g.evidence.deduplication_key]].append(_bit(g) or 0)
            point = _value(
                sum(
                    (
                        weight * scale * F(sum(totals[cell]), len(totals[cell]))
                        for cell, weight in p.protocol.weights.items()
                    ),
                    F(0),
                )
            )
    if not any(a.challenge for a in e.panel.assignments):
        reasons.append("no_challenge")
    if e.trial_parity != e.live_parity:
        reasons.append("parity_mismatch")
    quality = _assess(p.protocol, [ref, strong], p.protocol.direction, p.protocol.required_gain)
    agreement, disagreement, missing, within, between = _reliability(p, e, ref, grades)
    for name, gate in (
        ("quality", quality),
        ("agreement", agreement),
        ("disagreement", disagreement),
    ):
        if gate.status != "pass":
            reasons.append(name)
    m = len(p.positions)
    runs = m if p.reference_reuse else 2 * m
    prices = p.prices
    extra = e.extra_spend
    _require(extra.currency == p.protocol.cap.currency, "currency_mismatch", "extra_spend.currency")
    quote = runs * (F(prices.workload) + F(prices.observation)) + 2 * m * p.protocol.repeats * F(
        prices.grading
    )
    spent = _spend(
        [e.stronger] + ([] if p.reference_reuse else [e.reference]), p.protocol.cap.currency
    )
    spent += F(extra.workload) + F(extra.observation) + F(extra.grading)
    if max(quote, spent) > F(p.protocol.cap.amount):
        reasons.append("qualification_budget")
    commitment = _commit(p, e, "diagnostic_only" if reasons else "qualified", base.origins)
    report = MetricQualificationV1(
        schema_version=1,
        kind="metric_qualification",
        as_of=e.completed_at,
        method=p.method,
        provenance=_LOCAL,
        proof_digest=commitment.proof_digest,
        result=commitment.result,
        reasons=tuple(reasons),
        quality=quality,
        agreement=agreement,
        disagreement=disagreement,
        pooled_baseline=baseline.value if baseline.status == "measured" else None,
        baseline_status=baseline.status,
        baseline_coverage=baseline.coverage,
        baseline_level=level,
        baseline=point,
        protocol=p.protocol.public_terms(p.intended),
        missing_cases=missing,
        within_output_variance=within,
        between_case_variance=between,
        currency=p.protocol.cap.currency,
        runs=runs,
        quote=_value(quote),
        spent=_value(spent),
        host_checks=(
            "source_identity",
            "independent_capture",
            "panel_isolation",
            "blind_order",
            "external_grade_reuse",
            "precommitment",
        ),
    )
    return report, commitment

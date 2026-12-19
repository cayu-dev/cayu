"""Construct each document from earlier artifacts, then attack each citation."""

from fractions import Fraction as F
from itertools import product

import test_metric_comparison as c
import test_metric_evidence as t
import test_metric_qualification as q
from test_metric_comparison import change, check_error, check_gate

from cayu import evals as ev


def at(second):
    return f"2026-01-01T00:00:{second:02d}Z"


def design(
    role,
    cohort,
    n,
    kind="binary_per_unit",
    direction="maximize",
    window=None,
    source="named_check",
    accounts=False,
    gain=None,
):
    raw = t.context(
        source=source, scope="live" if window else "trial", reducer=kind, size=n
    ).model_dump(exclude={"subject": {"store_generation"}, "grant_revision": True})
    if gain is not None:
        raw["definition"]["minimum_gain"] = gain
    if source == "connection" or accounts:
        raw["definition"]["decision"]["independent_unit"] = "account"
        raw["fields"]["account"] = "text"
        src = raw["definition"]["source"]
        src["evidence_fields"] = [*src["evidence_fields"], "account"]
    raw["subject"]["release"] = role
    if window:
        raw["scope"].update(start=at(window[0]), end=at(window[1]))
    else:
        raw["scope"]["cohort"] = cohort
        raw["subject"]["role"] = role
    if kind != "correctness":
        raw["definition"]["direction"] = direction
    return ev.MetricDesignContextV1.model_validate(raw)


def positions(n, prefix):
    return [
        ev.MetricTrialPositionV1(
            case_key=f"{prefix}-{i}",
            repeat=0,
            unit_id=f"{prefix}-{i}",
            group_id=f"{prefix}-{i}",
            stratum="all",
            conditions=t.REV,
        )
        for i in range(n)
    ]


def admit(profile, rows, when, generation="new-store", *, work=None):
    data = profile.model_dump()
    data["subject"]["store_generation"] = generation
    ctx = ev.MetricContextV1.model_validate(data | dict(grant_revision=t.REV))
    items = []
    for i, pos in enumerate(rows):
        trial = None
        if ctx.scope.kind == "trial":
            trial = dict(
                case_key=pos.case_key,
                repeat=pos.repeat,
                conditions=pos.conditions,
                arm=ctx.subject.role,
                scheduled_id=f"run-{i}",
            )
        items.append(
            ev.MetricIntakeV1(
                work_id=work[i] if work else f"work-{i}",
                intake_at=at(when),
                proof=t.OTHER,
                trial=trial,
                unit_id=pos.unit_id,
                group_id=pos.group_id,
                stratum=pos.stratum,
            )
        )
    return ev.MetricRosterV1.freeze(ctx, items)


def close(
    roster, value, occurred, closed, purpose="qualification", *, event_ids=None, outcomes=None
):
    ctx = roster.context

    def event_for(row):
        return (event_ids or {}).get(
            row.unit_id,
            f"event-{ctx.subject.release}-{occurred}-{row.unit_id}-{row.trial.scheduled_id if row.trial else row.work_id}",
        )

    if ctx.definition.id == "correctness":
        grades = [
            ev.score_metric_unit(
                ctx,
                row,
                t.capture(
                    ctx,
                    row,
                    occurred_at=at(occurred),
                    view=None,
                    source_event_id=event_for(row),
                    outcome=outcomes[i]
                    if outcomes
                    else dict(
                        verdict="correct",
                        review="unreviewed",
                        attempts=[
                            dict(
                                id=f"attempt-{ctx.subject.release}-{occurred}-{i}",
                                cost_micros=1,
                                currency="USD",
                                elapsed_ms=1,
                            )
                        ],
                        requests=[],
                    ),
                ),
                judgment_revision=ctx.judgment_revision,
            )
            for i, row in enumerate(roster.rows)
        ]
    elif "account" in ctx.fields:
        grades = []
        for row in roster.rows:
            event = event_for(row)
            view = dict(
                question=row.unit_id,
                account=row.group_id,
                closed=True,
                proposal="answer",
            )
            if "event" in ctx.fields:
                view["event"] = event
            grades.append(
                t.grade(ctx, row, value, occurred_at=at(occurred), source_event_id=event, view=view)
            )
    else:
        grades = [
            t.grade(ctx, row, value, occurred_at=at(occurred), source_event_id=event_for(row))
            for row in roster.rows
        ]
    manifest = ev.MetricManifestV1(
        sample_id="reviewed-panel",
        purpose=purpose,
        context=ctx,
        roster=roster.rows,
        closure=dict(
            population_id="panel",
            exposure_revision="v1",
            count=len(roster.rows),
            roster_digest=roster.fingerprint,
            proof=t.REV,
        ),
        closed_at=at(closed),
        cursor="cursor",
        spend=dict(currency="USD", workload="0.5", grading="0.05", observation="0.01"),
    )
    return ev.MetricSampleV1.create(manifest, grades)


def prepare(base, old, profiles, rows, expected, required):
    panel = ev.MetricPanelV1(
        schema_version=1,
        kind="metric_panel",
        search_cases=[],
        protected_cases=[],
        assignments=[
            dict(
                case_key=pos.case_key,
                reference_first=bool(i % 2),
                reference_alias=f"a-{i}",
                stronger_alias=f"b-{i}",
                challenge=True,
            )
            for i, pos in enumerate(rows)
        ],
    )
    ref, best = profiles
    plan = ev.MetricQualificationPlanV1(
        schema_version=1,
        kind="metric_qualification_plan",
        method="exact_binary_v1",
        protocol=c.protocol(ref) | dict(expected_gain=expected, required_gain=required),
        intended=ref,
        parity=c.parity(ref),
        reference=ref,
        stronger=best,
        positions=rows,
        prepared_at=at(5),
        reviewer_choice=t.REV,
        label_policy_digest=t.OTHER,
        blind_commitment=panel.digest,
        split_commitment=t.REV,
        reference_reuse=old.sample_digest if old else None,
        baseline_digest=base.sample_digest,
        prices=dict(currency="USD", workload=1, grading="0.1", observation="0.2"),
    )
    return plan, panel


def enroll(plan, old, *, work=None):
    ref = c.roster(old) if old else admit(plan.reference, plan.positions, 6, work=work)
    best = admit(plan.stronger, plan.positions, 7, work=work)
    return ev.MetricQualificationAdmissionV1(
        schema_version=1,
        kind="metric_qualification_admission",
        plan_digest=plan.digest,
        frozen_at=at(8),
        reference=ref,
        stronger=best,
    )


def review(plan, panel, admission, base, ref, best):
    grades = []
    labels = []
    for i, s in enumerate((ref, best)):
        for j, g in enumerate(s.contributions):
            labels.append(
                dict(evidence_digest=g.evidence.evidence_digest, label=bool(i), labeled_at=at(12))
            )
            grades.extend(
                dict(grade_id=f"grade-{i}-{j}-{k}", repeat_index=k, grade=g) for k in range(2)
            )
    return ev.MetricQualificationEvidenceV1(
        schema_version=1,
        kind="metric_qualification_evidence",
        plan_digest=plan.digest,
        admission=admission,
        completed_at=at(13),
        baseline=base,
        reference=ref,
        stronger=best,
        labels=labels,
        grades=grades,
        panel=panel,
        split_proof=t.REV,
        trial_parity=t.REV,
        live_parity=t.REV,
        extra_spend=dict(currency="USD", workload=0, grading=0, observation=0),
    )


def history(
    n=3, reuse=False, kind="binary_per_unit", direction="maximize", expected="0.6", required="0.1"
):
    base = close(
        admit(design("incumbent", "development", n, kind, direction), positions(n, "base"), 0),
        0,
        1,
        2,
        "baseline",
    )
    profiles = [
        design(role, "calibration", n, kind, direction) for role in ("incumbent", "candidate")
    ]
    rows = positions(n, "cal")
    old = close(admit(profiles[0], rows, 1), 0, 2, 3) if reuse else None
    plan, panel = prepare(base, old, profiles, rows, expected, required)
    admission = enroll(plan, old)
    ref = old or close(admission.reference, 0, 9, 10)
    best = close(admission.stronger, 1, 9, 11)
    return plan, review(plan, panel, admission, base, ref, best)


def test_forward_panel_freezes_before_admission_and_labels():
    for reuse in (False, True):
        p, e = history(10, reuse)
        assert "labels" not in p.model_dump()
        assert "store_generation" not in p.reference.subject.model_dump()
        r = ev.qualify_metric(p, e)
        assert (r.result, r.runs, r.as_of) == ("qualified", 10 if reuse else 20, at(13))
        opposite = change(e, labels=[change(label, label=not label.label) for label in e.labels])
        other = ev.qualify_metric(p, opposite)
        assert opposite.plan_digest == e.plan_digest and r.proof_digest != other.proof_digest
        check_gate(other.agreement, "fail", "threshold_missed")
        missing = ev.qualify_metric(p, change(e, labels=e.labels[1:]))
        assert missing.missing_cases == 1
        check_gate(missing.agreement, "blocked", "missing_label")


def test_calibration_gains_in_hits():
    p, e = history(10, kind="count", expected="8", required="5")
    r = ev.qualify_metric(p, e)
    check_gate(r.quality, "inconclusive", "threshold_overlap")
    assert r.quality.interval.lower.decimal == "2.90390024296"


def qualification():
    p, e = history(10)
    return ev.qualify_metric(p, e).commitment(p, e)


def trial_plan(
    proof, pilot, source="named_check", unit_prefix="sealed", *, rows=None, seed=False, offset=0
):
    designs = [
        ev.MetricArmDesignV1(
            objective=design(
                role,
                "sealed",
                2,
                source=source,
                accounts="account" in proof.intended.fields,
                gain=proof.protocol.minimum_gain,
            ),
            correctness=design(role, "sealed", 2, "correctness"),
        )
        for role in (("incumbent", "candidate", "seed") if seed else ("incumbent", "candidate"))
    ]
    return ev.MetricComparisonPlanV1(
        schema_version=1,
        kind="metric_comparison_plan",
        method="exact_binary_v1",
        qualification=proof,
        qualification_digest=proof.proof_digest,
        arms=designs,
        positions=rows
        or [
            change(row, unit_id=f"{unit_prefix}-{i}")
            for i, row in enumerate(positions(2, "sealed"))
        ],
        seed_subject=designs[2].objective.subject
        if seed
        else change(designs[0].objective.subject, role="seed"),
        excluded_cases=proof.cases,
        excluded_groups=proof.groups,
        excluded_units=(*proof.units, *c.roster(pilot).source_units),
        excluded_events=(*proof.events, *ev.MetricRosterV1.source_events(pilot)),
        previous_target=None,
        previous_sample_digest=None,
        prepared_at=at(18 + offset),
        pilot_digest=pilot.sample_digest,
        pilot_closed_at=pilot.manifest.closed_at,
        live_assignment=None,
    )


def trial_admission(plan, *, work=None, offset=0):
    arms = [
        ev.MetricArmV1(
            objective=admit(a.objective, plan.positions, 19 + i + offset, work=work),
            correctness=admit(a.correctness, plan.positions, 19 + i + offset, work=work),
        )
        for i, a in enumerate(plan.arms)
    ]
    return ev.MetricComparisonAdmissionV1(
        schema_version=1,
        kind="metric_comparison_admission",
        plan_digest=plan.digest,
        arms=arms,
        frozen_at=at(21 + offset),
    )


def compare_evidence(plan, admission, samples, completed):
    return ev.MetricComparisonEvidenceV1(
        schema_version=1,
        kind="metric_comparison_evidence",
        plan_digest=plan.digest,
        admission=admission,
        completed_at=at(completed),
        samples=samples,
        checks={"safety": True},
    )


def trial(proof):
    pilot = close(
        admit(design("incumbent", "pilot", 2), positions(2, "pilot"), 14), 0, 15, 16, "measurement"
    )
    plan = trial_plan(proof, pilot)
    admission = trial_admission(plan)
    samples = []
    for i, arm in enumerate(admission.arms):
        samples.append(close(arm.objective, i, 22 + i, 24, "comparison"))
        samples.append(close(arm.correctness, 1, 22 + i, 24, "comparison"))
    return plan, compare_evidence(plan, admission, samples, 25)


def live_plan(proof, profiles, old, assignment=None):
    return ev.MetricComparisonPlanV1(
        schema_version=1,
        kind="metric_comparison_plan",
        method="exact_binary_v1",
        qualification=proof,
        qualification_digest=proof.proof_digest,
        arms=[dict(objective=a, correctness=None) for a in profiles],
        positions=[],
        seed_subject=None,
        excluded_cases=proof.cases,
        excluded_groups=proof.groups,
        excluded_units=proof.units,
        excluded_events=proof.events,
        previous_target=None,
        previous_sample_digest=old.sample_digest if old else None,
        prepared_at=at(20),
        pilot_digest=None,
        pilot_closed_at=None,
        live_assignment=assignment,
    )


def live(proof, pinned):
    profiles = [
        design("old", None, 2, window=(14, 17) if pinned else (21, 24)),
        design("new", None, 2, window=(25, 30)),
    ]
    old = (
        close(admit(profiles[0], positions(2, "old"), 15), 0, 16, 18, "comparison")
        if pinned
        else None
    )
    plan = live_plan(proof, profiles, old)
    a = c.roster(old) if pinned else admit(plan.arms[0].objective, positions(2, "old"), 22)
    previous = old or close(a, 0, 23, 24, "comparison")
    b = admit(plan.arms[1].objective, positions(2, "new"), 26)
    current = close(b, 1, 27, 31, "comparison")
    record = ev.MetricComparisonAdmissionV1(
        schema_version=1,
        kind="metric_comparison_admission",
        plan_digest=plan.digest,
        arms=[dict(objective=x, correctness=None) for x in (a, b)],
        frozen_at=at(32),
    )
    return plan, compare_evidence(plan, record, [previous, current], 33)


def cite(p, e, **kw):
    """Re-sign linked records so another digest mismatch cannot mask a timing error."""
    updated = change(p, **kw)
    return updated, change(
        e, plan_digest=updated.digest, admission=change(e.admission, plan_digest=updated.digest)
    )


def test_trial_and_live_designs_have_no_future_inputs():
    proof = qualification()
    for p, e in (trial(proof), live(proof, False), live(proof, True)):
        verify_comparison(p, e)


def verify_comparison(p, e):
    r = ev.compare_metrics(p, e)
    assert r.as_of == e.completed_at
    assert ("pilot_precedence" if p.trial else "live_admission_record") in r.host_checks
    check_error(
        "digest_mismatch",
        "admission.plan_digest",
        lambda p=p, e=e: ev.compare_metrics(
            p, change(e, admission=change(e.admission, plan_digest=t.REV))
        ),
    )
    check_error(
        "sample_set_mismatch",
        "admission.arms",
        lambda p=p, e=e: ev.compare_metrics(
            p, change(e, admission=change(e.admission, arms=e.admission.arms[:1]))
        ),
    )
    check_error("future_input", "qualification.as_of", lambda p=p: change(p, prepared_at=at(12)))
    check_error(
        "future_input",
        "completed_at",
        lambda p=p, e=e: ev.compare_metrics(p, change(e, completed_at=p.prepared_at)),
    )
    if p.trial:
        check_error("pilot_commitment", "pilot_closed_at", lambda: change(p, pilot_closed_at=None))
        check_error("future_input", "pilot_closed_at", lambda: change(p, pilot_closed_at=at(19)))
        check_error(
            "invalid_field",
            "previous_sample_digest",
            lambda: change(p, previous_sample_digest=t.REV),
        )
        check_error("position_mismatch", "positions", lambda: change(p, positions=[]))
        for bad in (
            p.positions[:1],
            (change(p.positions[0], conditions=t.OTHER), p.positions[1]),
        ):
            check_error(
                "position_mismatch",
                "positions",
                lambda bad=bad: ev.compare_metrics(*cite(p, e, positions=bad)),
            )
        check_error(
            "late_plan",
            "prepared_at",
            lambda: ev.compare_metrics(*cite(p, e, prepared_at=at(20))),
        )
        faults = [
            (17, "future_input", "admission.frozen_at"),
            (19, "future_input", "arms[1].objective.rows[0].intake_at"),
            (23, "admission_order", "admission.frozen_at"),
        ]
        a, b = e.admission.arms
        check_error(
            "guard_metric",
            "arms[0].correctness",
            lambda: ev.compare_metrics(
                p,
                change(e, admission=change(e.admission, arms=[change(a, correctness=None), b])),
            ),
        )
        check_error(
            "future_input",
            "samples[0].manifest.closed_at",
            lambda: ev.compare_metrics(p, change(e, completed_at=at(23))),
        )
    else:
        faults = [(29, "future_input", "admission.frozen_at")]
        check_error("late_plan", "prepared_at", lambda p=p: change(p, prepared_at=at(26)))
        if p.previous_sample_digest:
            check_error(
                "digest_mismatch",
                "previous_sample_digest",
                lambda: ev.compare_metrics(*cite(p, e, previous_sample_digest=t.REV)),
            )
            for second in (16, 17):
                check_error(
                    "future_input",
                    "previous_sample_digest",
                    lambda second=second: ev.compare_metrics(*cite(p, e, prepared_at=at(second))),
                )
        else:
            check_error("late_plan", "prepared_at", lambda: change(p, prepared_at=at(22)))
    for sec, code, path in faults:
        check_error(
            code,
            path,
            lambda p=p, e=e, sec=sec: ev.compare_metrics(
                p, change(e, admission=change(e.admission, frozen_at=at(sec)))
            ),
        )


def test_calibration_times_follow_each_digest():
    for reuse in (False, True):
        verify_calibration(reuse)


def verify_calibration(reuse):
    p, e = history(reuse=reuse)

    def replay(p=p, e=e, **kw):
        return ev.qualify_metric(*cite(p, e, **kw))

    check_error("future_input", "baseline.manifest.closed_at", lambda: replay(prepared_at=at(1)))
    if reuse:
        check_error(
            "future_input", "reference.manifest.closed_at", lambda: replay(prepared_at=at(2))
        )
    check_error("late_plan", "prepared_at", lambda: replay(prepared_at=at(8)))
    check_error(
        "digest_mismatch",
        "admission.plan_digest",
        lambda p=p, e=e: ev.qualify_metric(
            p, change(e, admission=change(e.admission, plan_digest=t.REV))
        ),
    )
    check_error("position_mismatch", "positions", lambda: replay(positions=p.positions[:-1]))
    for sec, code, path in [
        (4, "future_input", "admission.frozen_at"),
        (6, "future_input", "stronger.rows[0].intake_at"),
        (10, "admission_order", "admission.frozen_at"),
    ]:
        check_error(
            code,
            path,
            lambda sec=sec, p=p, e=e: ev.qualify_metric(
                p, change(e, admission=change(e.admission, frozen_at=at(sec)))
            ),
        )
    for sec, field in [(10, "stronger.manifest.closed_at"), (11, "completed_at")]:
        check_error(
            "future_input",
            field,
            lambda p=p, e=e, sec=sec: ev.qualify_metric(p, change(e, completed_at=at(sec))),
        )
    for i, row in enumerate(e.labels):
        shifted = list(e.labels)
        shifted[i] = change(row, labeled_at=at(4))
        check_error(
            "future_input",
            f"labels[{i}].labeled_at",
            lambda p=p, e=e, shifted=shifted: ev.qualify_metric(p, change(e, labels=shifted)),
        )


def test_every_admission_is_bound_to_the_design():
    plan, wire = trial(qualification())
    a, b = wire.admission.arms
    for field in ("objective", "correctness"):
        roster = getattr(b, field)
        for leaf in ("subject", "observer_revision"):
            ctx = roster.context
            replacement = change(ctx.subject, release="different") if leaf == "subject" else t.OTHER
            moved = change(roster.context, **{leaf: replacement})
            arm = change(b, **{field: ev.MetricRosterV1.freeze(moved, roster.rows)})
            altered = change(wire.admission, arms=(a, arm))
            path = "subject.release" if leaf == "subject" else leaf
            check_error(
                "context_mismatch",
                f"arms[1].{field}.context.{path}",
                lambda altered=altered: ev.compare_metrics(plan, change(wire, admission=altered)),
            )
    p, e = history()
    for field in ("reference", "stronger"):
        profile = getattr(p, field)
        roster = admit(profile, p.positions, 6, "another-store")
        other = change(e.admission, **{field: roster})
        check_error(
            "context_mismatch",
            field + ".manifest.context.subject",
            lambda other=other: ev.qualify_metric(p, change(e, admission=other)),
        )
    check_error("position_mismatch", "positions", lambda: change(p, positions=[]))
    check_error(
        "invalid_gain",
        "protocol.expected_gain",
        lambda: change(p, protocol=change(p.protocol, expected_gain="2")),
    )
    p, e = live(qualification(), False)
    check_error(
        "partition_overlap",
        "arms[0].objective.rows[0].group_id",
        lambda: ev.compare_metrics(*cite(p, e, excluded_groups=(*p.excluded_groups, "old-0"))),
    )


def test_amounts_round_on_rate_grid_before_scaling():
    from test_metric_exact import oracle

    for n, direction in product((3, 7), ("maximize", "minimize")):
        # 1/n and (n-1)/n cannot be written as finite decimal thresholds.
        # Compute the rate oracle with rationals. Only inputs in hits go on the wire.
        p, e = history(n, kind="count", direction=direction, expected=str(n - 1), required="1")
        result = ev.qualify_metric(p, e)
        low, high = oracle(n, n, F(1, 80))
        lo, hi = 2 * low - 1, 2 * high - 1
        if direction == "minimize":
            lo, hi = -hi, -lo
        c.interval(result.quality.interval, n if direction == "maximize" else -n, n * lo, n * hi, n)
        assert result.agreement.interval.estimate.decimal == "1"
        # A gain equal to the lower bound is inconclusive. At the upper
        # bound it fails. The scaled and unscaled problems must agree.
        thresholds = ["0.1", "1"]
        for end, bound in (("lower", lo), ("upper", hi)):
            if 0 < bound < F(n - 1, n):
                thresholds.append(getattr(result.quality.interval, end).decimal)
                rate, evidence = history(n, direction=direction)
                rate_edge = getattr(ev.qualify_metric(rate, evidence).quality.interval, end)
                assert F(thresholds[-1]) == n * F(rate_edge.decimal)
                rate_plan = change(
                    rate.protocol, expected_gain="1", required_gain=rate_edge.decimal
                )
                rate_gate = ev.qualify_metric(*cite(rate, evidence, protocol=rate_plan)).quality
                assert rate_gate.status == ("inconclusive" if end == "lower" else "fail")
        for hits in thresholds:
            plan, wire = cite(p, e, protocol=change(p.protocol, required_gain=hits))
            threshold = F(hits) / n
            gate = ev.qualify_metric(plan, wire).quality
            assert gate.status == (
                "pass" if lo > threshold else "fail" if hi <= threshold else "inconclusive"
            )
        samples = []
        for role, value in (("incumbent", 0), ("candidate", 1)):
            samples.extend(
                (
                    c.panel(role, [value] * n, kind="count", direction=direction),
                    c.panel(role, [1] * n, correct=True),
                )
            )
        report = ev.compare_metrics(
            *c.documents(samples, expected_gain=str(n - 1), required_gain="1")
        )
        c.interval(report.gain.interval, n if direction == "maximize" else -n, n * lo, n * hi, n)


def test_stratified_count_uses_fixed_mix():
    for n in (3, 7):
        samples = []
        for role, value in (("incumbent", 0), ("candidate", 1)):
            samples.extend(
                (
                    c.panel(
                        role,
                        [value] + [0] * (n - 1),
                        kind="count",
                        cells="x" + "y" * (n - 1),
                        modify=c.stratify("0.5", "0.5"),
                    ),
                    c.panel(role, [1] * n, correct=True),
                )
            )
        r = ev.compare_metrics(*c.documents(samples, cell_risk=dict(x="0.025", y="0.025")))
        assert r.gain.interval.estimate._fraction == F(n, 2)


def test_positions_require_unit_ids_before_intake():
    p, _ = history()
    raw = p.model_dump()
    row = raw["positions"][0]
    for value in (None, "", 3):
        row["unit_id"] = value
        err = check_error(
            "position_mismatch", "positions[0].unit_id", lambda: type(p).model_validate(raw)
        )
        assert "Assign unit IDs in the case list" in err.fix
    del row["unit_id"]
    check_error("position_mismatch", "positions[0].unit_id", lambda: type(p).model_validate(raw))


def test_pins_cover_the_complete_history_up_to_the_design():
    p, e = history(2, reuse=True)
    for slot, pin in (("baseline", "baseline_digest"), ("reference", "reference_reuse")):
        sample = getattr(e, slot)
        for intake, occurrence, closure in ((6, 7, 8), (1, 6, 7), (1, 2, 6)):
            roster = admit(
                ev.MetricDesignContextV1.from_context(sample.manifest.context),
                positions(2, "cal" if slot == "reference" else "base"),
                intake,
            )
            later = close(roster, 0, occurrence, closure, sample.manifest.purpose)
            changed = change(e, **{slot: later})
            check_error(
                "digest_mismatch", pin, lambda changed=changed: ev.qualify_metric(p, changed)
            )
            attack = cite(p, changed, **{pin: later.sample_digest})
            check_error(
                "future_input",
                slot + ".manifest.closed_at",
                lambda attack=attack: ev.qualify_metric(*attack),
            )

    plan, wire = live(qualification(), True)
    previous, new = wire.samples
    # The previous intake must be inside its window. Its outcome or closure
    # can come later, so an ended window alone is insufficient.
    for occurrence in (16, 21):
        later = close(c.roster(previous), 0, occurrence, 22, "comparison")
        altered = change(wire, samples=(later, new))
        check_error(
            "digest_mismatch",
            "previous_sample_digest",
            lambda altered=altered: ev.compare_metrics(plan, altered),
        )
        attack = cite(plan, altered, previous_sample_digest=later.sample_digest)
        check_error(
            "future_input",
            "previous_sample_digest",
            lambda attack=attack: ev.compare_metrics(*attack),
        )


def test_labels_cannot_cite_future_outputs_even_after_design():
    p, e = history(2)
    labels = list(e.labels)
    labels[0] = change(labels[0], labeled_at=at(8))
    check_error(
        "future_input",
        "labels[0].labeled_at",
        lambda: ev.qualify_metric(p, change(e, labels=labels)),
    )


def test_both_stages_commit_the_clock_and_their_predecessors():
    p, e = history(10, reuse=True)
    result = ev.qualify_metric(p, e)
    proof = result.commitment(p, e)
    assert proof.as_of == result.as_of == e.completed_at
    plan, wire = trial(proof)
    after = change(e, completed_at=at(26))
    newer = ev.qualify_metric(p, after).commitment(p, after)
    check_error(
        "digest_mismatch", "qualification_digest", lambda: change(plan, qualification=newer)
    )
    check_error(
        "future_input",
        "qualification.as_of",
        lambda: change(plan, qualification=newer, qualification_digest=newer.proof_digest),
    )
    for design, record, run in ((p, e, ev.qualify_metric), (plan, wire, ev.compare_metrics)):
        original = run(design, record)
        for later in (
            change(record, completed_at=at(40)),
            change(
                record, admission=change(record.admission, frozen_at=at(9 if design is p else 22))
            ),
        ):
            assert run(design, later).proof_digest != original.proof_digest
        for key, value in (
            (("prepared_at", at(4)), ("label_policy_digest", t.REV))
            if design is p
            else (("prepared_at", at(17)), ("pilot_digest", t.REV), ("pilot_closed_at", at(17)))
        ):
            changed, updated = cite(design, record, **{key: value})
            assert run(changed, updated).proof_digest != original.proof_digest
            check_error(
                "digest_mismatch",
                "plan_digest",
                lambda changed=changed, record=record, run=run: run(changed, record),
            )


def test_transitive_clocks_of_each_dated_pin():
    """Move the citing freeze before each clock carried by its source.

    A pin on a sample covers intake and occurrence too. A qualification
    proof carries the entire calibration history. Planned window boundaries
    are parameters, not claims of capture. Opaque host proofs have no clock.
    """
    from datetime import datetime, timedelta

    def before(source):
        if isinstance(source, dict):
            for key, value in source.items():
                if key.endswith("_at") and isinstance(value, str):
                    yield (datetime.fromisoformat(value) - timedelta(seconds=1)).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    )
                else:
                    yield from before(value)
        elif isinstance(source, (list, tuple)):
            for child in source:
                yield from before(child)

    def clocks(*sources):
        return sorted({stamp for doc in sources for stamp in before(doc.model_dump())})

    plan, evidence = history(10, reuse=True)
    qualified = ev.qualify_metric(plan, evidence).commitment(plan, evidence)
    # Both sample digests are valid. The first unavailable input wins.
    for stamp in clocks(evidence.baseline, evidence.reference):
        name = "baseline" if stamp < evidence.baseline.manifest.closed_at else "reference"
        check_error(
            "future_input",
            name + ".manifest.closed_at",
            lambda stamp=stamp: ev.qualify_metric(*cite(plan, evidence, prepared_at=stamp)),
        )
    trial_design, _ = trial(qualified)
    pinned, wire = live(qualified, True)
    for design, stamp in product((trial_design, pinned), clocks(plan, evidence, qualified)):
        check_error(
            "future_input",
            "qualification.as_of",
            lambda design=design, stamp=stamp: change(design, prepared_at=stamp),
        )
    for stamp in clocks(wire.samples[0]):
        check_error(
            "future_input",
            "previous_sample_digest",
            lambda stamp=stamp: ev.compare_metrics(*cite(pinned, wire, prepared_at=stamp)),
        )
    # The label cites one observation, not the whole closed sample.
    for arm in (evidence.stronger, evidence.reference):
        observation = arm.contributions[0].evidence
        labels = list(evidence.labels)
        i = next(
            i for i, row in enumerate(labels) if row.evidence_digest == observation.evidence_digest
        )
        for stamp in clocks(plan, observation):
            labels[i] = change(labels[i], labeled_at=stamp)
            check_error(
                "future_input",
                f"labels[{i}].labeled_at",
                lambda labels=labels: ev.qualify_metric(plan, change(evidence, labels=labels)),
            )


def proof_for(profile):
    return ev.MetricQualificationCommitmentV1(
        intended=profile,
        as_of=at(15),
        protocol=c.protocol(profile),
        parity=c.parity(profile),
        result="qualified",
        source_digest=t.REV,
        cases=[],
        groups=[],
        units=[],
        events=[],
    )


def test_connection_orders_are_not_new_observations_in_a_second_window():
    for source, layout, rotate_work in product(
        t.SOURCES, ("same", "release", "store", "concurrent", "pinned"), (False, True)
    ):
        first = (14, 17) if layout == "pinned" else (25, 30) if layout == "concurrent" else (21, 24)
        profiles = [
            design(
                "new" if i and layout in ("release", "concurrent") else "old",
                None,
                10,
                window=window,
                source=source,
                accounts=True,
            )
            for i, window in enumerate((first, (25, 30)))
        ]
        proof = proof_for(profiles[0])
        rows = [
            [change(r, unit_id=f"order-{j}") for j, r in enumerate(positions(10, f"window-{i}"))]
            for i in (0, 1)
        ]
        old = None
        if layout == "pinned":
            old = close(admit(profiles[0], rows[0], 15, "store"), 0, 16, 18, "comparison")
        plan = live_plan(proof, profiles, old, ("old", "new") if layout == "concurrent" else None)
        a = c.roster(old) if old else admit(profiles[0], rows[0], first[0] + 1, "store")
        prev = old or close(a, 0, first[0] + 2, first[1], "comparison")
        b = admit(profiles[1], rows[1], 26, "rotated" if layout == "store" else "store")
        if rotate_work:
            b = ev.MetricRosterV1.freeze(
                b.context, [change(r, work_id="new-" + r.work_id) for r in b.rows]
            )
        new = close(
            b, 1, 27, 30, "comparison", event_ids={r.unit_id: "later-" + r.unit_id for r in b.rows}
        )
        record = ev.MetricComparisonAdmissionV1(
            schema_version=1,
            kind="metric_comparison_admission",
            plan_digest=plan.digest,
            arms=[dict(objective=x, correctness=None) for x in (a, b)],
            frozen_at=at(31),
        )
        e = compare_evidence(plan, record, [prev, new], 32)
        if source == "connection" or not rotate_work:
            check_error(
                "assignment_mismatch",
                "arms[1].objective.rows[0].group_id",
                lambda plan=plan, e=e: ev.compare_metrics(plan, e),
            )
        else:
            gain = ev.compare_metrics(plan, e).gain
            assert (gain.status, gain.interval.groups, gain.interval.estimate.decimal) == (
                "pass",
                20,
                "1",
            )


def test_source_units_cannot_cross_independent_partitions():
    def connection(role, cohort, n):
        return design(role, cohort, n, source="connection")

    base = close(
        admit(connection("incumbent", "development", 10), positions(10, "base"), 0),
        0,
        1,
        2,
        "baseline",
    )
    profiles = [connection(role, "calibration", 10) for role in ("incumbent", "candidate")]
    for collision in (True, False):
        rows = positions(10, "cal")
        if collision:
            rows = [change(row, unit_id=f"base-{i}") for i, row in enumerate(rows)]
        p, panel = prepare(base, None, profiles, rows, "0.6", "0.1")
        admission = enroll(p, None)
        e = review(
            p,
            panel,
            admission,
            base,
            close(admission.reference, 0, 9, 10),
            close(admission.stronger, 1, 9, 11),
        )
        if collision:
            check_error(
                "assignment_mismatch",
                "reference.rows[0].group_id",
                lambda p=p, e=e: ev.qualify_metric(p, e),
            )
    proof = ev.qualify_metric(p, e).commitment(p, e)
    assert len(proof.units) == 20
    pilot = close(
        admit(connection("incumbent", "pilot", 2), positions(2, "pilot"), 14),
        0,
        15,
        16,
        "measurement",
    )
    for prefix in ("base", "cal", "pilot", "sealed"):
        blueprint = trial_plan(proof, pilot, source="connection", unit_prefix=prefix)
        assert set(proof.units).issubset(blueprint.excluded_units)
        check_error(
            "incomplete_exclusions",
            "excluded_units",
            lambda blueprint=blueprint: change(blueprint, excluded_units=[]),
        )
        a = trial_admission(blueprint)
        # Even with no grades available, the admission alone establishes overlap.
        evidence = compare_evidence(blueprint, a, [], 25)
        if prefix != "sealed":
            check_error(
                "shared_unit",
                "arms[0].objective.rows[0].unit_id",
                lambda blueprint=blueprint, evidence=evidence: ev.compare_metrics(
                    blueprint, evidence
                ),
            )
        else:
            assert a.arms[0].objective.source_units == a.arms[1].objective.source_units
            scores = [
                close(roster, i, 22, 24, "comparison")
                for i, arm in enumerate(a.arms)
                for roster in (arm.objective, arm.correctness)
            ]
            assert (
                ev.compare_metrics(blueprint, change(evidence, samples=scores)).gain.interval.groups
                == 2
            )
    live_profiles = [
        design(role, None, 2, window=window, source="connection")
        for role, window in (("old", (21, 24)), ("new", (25, 30)))
    ]
    lp = live_plan(proof, live_profiles, None)
    fresh = [change(row, unit_id=f"base-{i}") for i, row in enumerate(positions(2, "previous"))]
    arms = [admit(live_profiles[0], fresh, 22), admit(live_profiles[1], positions(2, "new"), 26)]
    record = ev.MetricComparisonAdmissionV1(
        schema_version=1,
        kind="metric_comparison_admission",
        plan_digest=lp.digest,
        arms=[dict(objective=x, correctness=None) for x in arms],
        frozen_at=at(31),
    )
    check_error(
        "shared_unit",
        "arms[0].objective.rows[0].unit_id",
        lambda: ev.compare_metrics(lp, compare_evidence(lp, record, [], 32)),
    )


def collision_panel(source, overlap, n=10, gain="0.5"):
    def profile(role, cohort):
        return design(role, cohort, n, source=source, accounts=True, gain=gain)

    def rows(prefix):
        entries = positions(n, prefix)
        if overlap == "local":
            return [change(row, unit_id="first-answer") for row in entries]
        if overlap == prefix:
            entries[1] = change(entries[1], unit_id=entries[0].unit_id)
        if overlap == "one" and prefix == "cal":
            return [change(row, unit_id="one") for row in entries]
        return entries

    work = ["work"] * n if overlap == "local" else None
    base = close(
        admit(profile("incumbent", "development"), rows("base"), 0, work=work), 0, 1, 2, "baseline"
    )
    profiles = [profile(role, "calibration") for role in ("incumbent", "candidate")]
    p, panel = prepare(base, None, profiles, rows("cal"), "0.6", "0.1")
    a = enroll(p, None, work=work)
    ref = close(a.reference, 0, 9, 10)
    events = None
    if overlap == "events":
        events = {g.evidence.unit_id: g.evidence.source_event_id for g in ref.contributions}
    best = close(a.stronger, 1, 10, 11, event_ids=events)
    return p, review(p, panel, a, base, ref, best)


def test_panel_profiles_need_their_own_events():
    for source in t.SOURCES:
        p, e = collision_panel(source, "events", n=12)
        if source == "connection":
            check_error(
                "event_reused",
                "stronger.contributions[0].evidence.source_event_id",
                lambda p=p, e=e: ev.qualify_metric(p, e),
            )
        else:
            r = ev.qualify_metric(p, e)
            assert r.result == "diagnostic_only"
            for gate in (r.quality, r.agreement, r.disagreement):
                check_gate(gate, "abstained", "ambiguous_origin")


def test_one_immutable_order_cannot_qualify_as_ten_customers():
    p, e = collision_panel("connection", "one")
    check_error(
        "assignment_mismatch", "reference.rows[1].group_id", lambda: ev.qualify_metric(p, e)
    )


def test_local_trial_names_cannot_establish_independence():
    for source, overlap in product(("named_check", "host_scorer"), ("local", "base", "cal")):
        p, e = collision_panel(source, overlap)
        r = ev.qualify_metric(p, e)
        if overlap != "cal":
            check_gate(r.baseline_level, "abstained", "ambiguous_origin")
        if overlap != "base":
            for g in (r.quality, r.agreement, r.disagreement):
                check_gate(g, "abstained", "ambiguous_origin")
            assert r.result == "diagnostic_only"
        assert "source_identity" in r.host_checks


def test_one_delayed_event_cannot_support_two_live_units():
    for source in t.SOURCES:
        profiles = [
            design("same", None, 10, window=w, source=source, accounts=True)
            for w in ((21, 24), (25, 30))
        ]
        p = live_plan(proof_for(profiles[0]), profiles, None)
        arms = [
            admit(profiles[i], positions(10, prefix), 22 + 4 * i)
            for i, prefix in enumerate(("previous", "next"))
        ]
        a = ev.MetricComparisonAdmissionV1(
            schema_version=1,
            kind="metric_comparison_admission",
            plan_digest=p.digest,
            arms=[dict(objective=x, correctness=None) for x in arms],
            frozen_at=at(32),
        )
        samples = [
            close(arm, i, 27, 31, "comparison", event_ids={arm.rows[0].unit_id: "late"})
            for i, arm in enumerate(arms)
        ]
        for pair in (samples, samples[::-1]):
            e = compare_evidence(p, a, pair, 33)
            j = pair.index(samples[1])
            k = next(
                i
                for i, g in enumerate(pair[j].contributions)
                if g.evidence.source_event_id == "late"
            )
            check_error(
                "event_reused",
                f"samples[{j}].contributions[{k}].evidence.source_event_id",
                lambda p=p, e=e: ev.compare_metrics(p, e),
            )


def test_copies_cannot_tighten_sealed_intervals():
    for source in t.SOURCES:
        p, e = collision_panel(source, None)
        r = ev.qualify_metric(p, e)
        proof = r.commitment(p, e)
        pilot = close(
            admit(
                design("incumbent", "pilot", 2, source=source, accounts=True, gain="0.5"),
                positions(2, "pilot"),
                14,
            ),
            0,
            15,
            16,
            "measurement",
        )
        assert len(proof.events) == 30
        for collision in (
            "clean",
            "copy",
            "cal",
            "pilot-event",
            "cal-event",
            "candidate",
            "seed",
            "repeat",
            "later",
        ):
            rows = positions(20 if collision == "copy" else 10, "sealed")
            events = {}
            if collision == "copy":
                for i in range(10):
                    rows[10 + i] = change(rows[10 + i], unit_id=rows[i].unit_id)
            elif collision == "repeat":
                rows[1] = change(rows[0], repeat=1)
            elif collision == "cal":
                rows[0] = change(rows[0], unit_id="cal-0")
            elif collision.endswith("-event"):
                events["sealed-0"] = (
                    "event-incumbent-15-pilot-0-run-0"
                    if collision == "pilot-event"
                    else "event-incumbent-9-cal-0-run-0"
                )
            copied_arm = {"candidate": 1, "seed": 2}.get(collision, 0)
            if copied_arm:
                events = {
                    f"sealed-{i}": f"event-incumbent-22-sealed-{i}-run-{i}" for i in range(10)
                }
            offset = 10 if collision == "later" else 0
            plan = trial_plan(proof, pilot, source, rows=rows, seed=True, offset=offset)
            assert set(proof.events) <= set(plan.excluded_events)
            if collision == "clean":
                check_error(
                    "incomplete_exclusions",
                    "excluded_events",
                    lambda plan=plan: change(plan, excluded_events=[]),
                )
                assert type(plan).model_validate_json(plan.to_json()).to_json() == plan.to_json()
            work = [f"work-{i % 10}" for i in range(len(rows))]
            if collision == "cal":
                work[0] = "new-work"
            admission = trial_admission(plan, work=work, offset=offset)
            samples = [
                close(
                    roster,
                    int(i == 1),
                    22 + i + offset,
                    24 + offset,
                    "comparison",
                    event_ids=events if i == copied_arm else None,
                )
                for i, arm in enumerate(admission.arms)
                for roster in (arm.objective, arm.correctness)
            ]
            evidence = compare_evidence(plan, admission, samples, 25 + offset)

            def run(plan=plan, evidence=evidence):
                return ev.compare_metrics(plan, evidence)

            if collision in ("clean", "later"):
                result = run()
                assert "source_identity" in result.host_checks
                check_gate(result.gain, "inconclusive", "threshold_overlap")
                assert result.gain.interval.groups == 10
                assert result.gain.interval.lower.decimal == "0.290390024296"
                continue
            if collision == "repeat":
                check_gate(run().gain, "abstained", "grouped_method_required")
                continue
            if source == "connection":
                if events:
                    j = next(
                        i
                        for i, g in enumerate(samples[2 * copied_arm].contributions)
                        if g.evidence.unit_id in events
                    )
                    check_error(
                        "event_reused",
                        f"samples[{2 * copied_arm}].contributions[{j}].evidence.source_event_id",
                        run,
                    )
                elif collision == "cal":
                    check_error("shared_unit", "arms[0].objective.rows[0].unit_id", run)
                else:
                    check_error("assignment_mismatch", "arms[0].objective.rows[2].group_id", run)
                continue
            result = run()
            assert result.wins is result.losses is result.ties is None
            for gate in (result.gain, *result.targets, result.incumbent_loss, result.seed_loss):
                check_gate(gate, "abstained", "ambiguous_origin")
                assert gate.message == (
                    "Independent units or separate runs share an id. Give each unit a stable id "
                    "and pass each run's own event ids within the source namespace. Capture again."
                )


def test_design_rejects_fields_outside_the_declared_view():
    profile = design("incumbent", "development", 2)
    check_error(
        "invalid_metric_view",
        "fields",
        lambda: change(profile, fields={**profile.fields, "extra": "text"}),
    )


def live_export(plan, old, new):
    record = ev.MetricComparisonAdmissionV1(
        schema_version=1,
        kind="metric_comparison_admission",
        plan_digest=plan.digest,
        arms=[dict(objective=c.roster(x), correctness=None) for x in (old, new)],
        frozen_at=at(32),
    )
    return compare_evidence(plan, record, [old, new], 33)


def test_live_events_can_collide_with_local_calibration_names():
    p, e = collision_panel("named_check", None, gain="0.2")
    proof = ev.qualify_metric(p, e).commitment(p, e)
    profiles = [
        design(role, None, 10, window=window, accounts=True, gain="0.2")
        for role, window in (("old", (21, 24)), ("new", (25, 30)))
    ]
    plan = live_plan(proof, profiles, None)
    old = close(admit(profiles[0], positions(10, "old"), 22), 0, 23, 24, "comparison")
    roster = admit(profiles[1], positions(10, "new"), 26)
    for count in (0, 1, 10):
        ids = {f"new-{i}": f"event-candidate-10-cal-{i}-run-{i}" for i in range(count)}
        new = close(roster, 1, 27, 31, "comparison", event_ids=ids)
        result = ev.compare_metrics(plan, live_export(plan, old, new))
        if count:
            for gate in (result.gain, result.targets[1]):
                check_gate(gate, "abstained", "ambiguous_origin")
        else:
            check_gate(result.gain, "pass", "threshold_met")


def live_outcomes(prefix, verdict):
    outcomes = []
    for i in range(10):
        data = t.outcome(1, verdict)
        data["attempts"][0]["id"] = f"{prefix}-attempt-{i}"
        data["requests"][0]["id"] = f"{prefix}-request-{i}"
        outcomes.append(data)
    return outcomes


def test_live_receipts_have_one_owner_across_windows_and_reservations():
    base = c.panel("incumbent", [0, 1], scope="live", prefix="base", correct=True)
    p, e = q.qualification(correct=True, baseline=q.repurpose(base, "baseline"))
    proof = ev.qualify_metric(p, e).commitment(p, e)
    reserved = ev.MetricRosterV1.source_events(e.baseline)
    assert len(reserved) == 4 and set(reserved) <= set(proof.events)
    for pinned in (False, True):
        past = design("old", None, 10, kind="correctness", window=(14, 17) if pinned else (21, 24))
        future = design("new", None, 10, kind="correctness", window=(25, 30))

        def previous(past=past, pinned=pinned):
            a = admit(past, positions(10, "old"), 15 if pinned else 22)
            return close(
                a,
                0,
                16 if pinned else 23,
                18 if pinned else 24,
                "comparison",
                outcomes=live_outcomes("old", "incorrect"),
            )

        old = previous() if pinned else None
        plan = live_plan(proof, [past, future], old)
        old = old or previous()
        roster = admit(future, positions(10, "new"), 26)
        for kind, count in (
            ("attempts", 0),
            ("attempts", 10),
            ("attempts", 1),
            ("requests", 1),
            ("mixed", 1),
            ("baseline", 1),
        ):
            data = live_outcomes("new", "correct")
            for i in range(count):
                if kind == "baseline":
                    data[i]["attempts"][0]["id"] = "attempt-incumbent-sealed-base-0"
                    continue
                field = "requests" if kind == "mixed" else kind
                reused = "attempt" if kind == "mixed" else kind[:-1]
                data[i][field][0]["id"] = f"old-{reused}-{9 - i}"
            new = close(roster, 1, 27, 31, "comparison", outcomes=data)
            evidence = live_export(plan, old, new)
            if not count:
                check_gate(ev.compare_metrics(plan, evidence).gain, "pass", "threshold_met")
                continue
            pos = next(
                i
                for i, g in enumerate(new.contributions)
                if any(
                    r.id.startswith(("old-", "attempt-incumbent-sealed-base-"))
                    for r in (*g.evidence.outcome.attempts, *g.evidence.outcome.requests)
                )
            )
            check_error(
                "evidence_conflict",
                f"samples[1].contributions[{pos}].evidence.outcome",
                lambda plan=plan, evidence=evidence: ev.compare_metrics(plan, evidence),
            )

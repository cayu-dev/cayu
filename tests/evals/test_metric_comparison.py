from itertools import product

import pytest
import test_metric_evidence as t

from cayu import evals as ev

V = dict(schema_version=1)
LOCAL = "local_unverified"
MAX = "maximize"
MIN = "minimize"


def panel(
    role,
    values,
    *,
    scope="trial",
    cohort="sealed",
    prefix="test",
    direction=MAX,
    correct=False,
    grouped=False,
    proof=True,
    modify=None,
    schedules="schedule",
    cells=None,
    row_change=None,
    purpose="comparison",
    kind="binary_per_unit",
    proposal=None,
    copy_from=None,
    receipt=None,
):
    ctx = t.context(
        scope=scope, reducer="correctness" if correct else kind, size=max(2, len(values))
    )
    if not correct:
        ctx = ctx.model_copy(
            update={"definition": ctx.definition.model_copy(update={"direction": direction})}
        )
    if scope == "trial":
        ctx = ctx.model_copy(
            update={
                "scope": ctx.scope.model_copy(update={"cohort": cohort}),
                "subject": ctx.subject.model_copy(update={"role": role, "release": role}),
            }
        )
    else:
        ctx = ctx.model_copy(update={"subject": ctx.subject.model_copy(update={"release": role})})
        if role == "old":
            ctx = ctx.model_copy(
                update={
                    "scope": ctx.scope.model_copy(
                        update={"start": "2025-12-30T00:00:00Z", "end": "2025-12-31T00:00:00Z"}
                    )
                }
            )
    if modify:
        ctx = modify(ctx)
    rows = []
    scores = []
    for i, x in enumerate(values):
        row = t.admission(ctx, i)
        name = f"{prefix}-{i}"
        updates = dict(unit_id=name, group_id=name)
        if cells is not None and not correct:
            updates["stratum"] = cells[i]
        if scope == "live":
            updates["intake_at"] = ctx.scope.start
        if row.trial:
            updates["intake_at"] = t.END
            updates["trial"] = row.trial.model_copy(
                update=dict(
                    arm=role, case_key=f"{prefix}-{i}", repeat=0, scheduled_id=f"{schedules}-{i}"
                )
            )
            if grouped and i == 1:
                updates.update(
                    unit_id=rows[0].unit_id,
                    group_id=rows[0].group_id,
                    trial=updates["trial"].model_copy(
                        update=dict(case_key=rows[0].trial.case_key, repeat=1)
                    ),
                )
        row = row.model_copy(update=updates)
        if row_change:
            row = row_change(row, i)
        rows.append(row)
        if x is not None:
            run = f"{copy_from or role}-{cohort}-{name}"
            event = f"event-{run}"
            if correct:
                scores.append(
                    ev.score_metric_unit(
                        ctx,
                        row,
                        t.capture(
                            ctx,
                            row,
                            view=None,
                            source_event_id=event,
                            outcome=dict(
                                verdict="correct" if x else "incorrect",
                                review="unreviewed",
                                attempts=[
                                    dict(
                                        id=receipt or f"attempt-{run}",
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
                )
            else:
                changes = dict(source_event_id=event)
                if proposal is not None:
                    changes["view"] = dict(question=row.unit_id, closed=True, proposal=proposal)
                if cells:
                    changes["view"] = dict(
                        question=row.unit_id, closed=True, proposal="answer", cell=cells[i]
                    )
                scores.append(t.grade(ctx, row, x, **changes))
    return ev.MetricSampleV1.create(
        t.manifest(ctx, rows, proof=proof).model_copy(
            update={"purpose": purpose, "closed_at": t.END}
        ),
        scores,
    )


def roster(sample):
    return ev.MetricRosterV1.freeze(sample.manifest.context, sample.manifest.roster)


def protocol(ctx, guard=MAX, mode="deterministic"):
    metric = ctx.definition if hasattr(ctx.definition, "decision") else t.context().definition
    return dict(
        decision=metric.decision,
        direction=metric.direction,
        minimum_gain=metric.minimum_gain,
        target=metric.target,
        correctness_direction=guard,
        cell_risk={"all": "0.05"},
        places=12,
        work_limit=8000000,
        mode=mode,
        repeats=2,
        min_agreement="0.5",
        max_disagreement="0.5" if mode == "stochastic" else None,
        expected_gain="0.4",
        required_gain="0.1",
        cap=dict(amount=100, currency="USD"),
        checks={"safety": "control"},
    )


def parity(ctx):
    adapter = ev.MetricAdapterV1.from_context(ctx)
    trial = adapter.model_copy(update={"observer": "trial-observer"})
    live = adapter.model_copy(update={"observer": "live-observer"})
    return ev.MetricParityV1(fixture=t.REV, trial=trial, live=live)


def commitment(ctx, guard=MAX, **changes):
    p = ev.MetricProtocolV1(**(protocol(ctx, guard) | changes))
    return ev.MetricQualificationCommitmentV1(
        protocol=p,
        intended=ev.MetricDesignContextV1.from_context(ctx),
        as_of="2025-12-25T00:00:00Z",
        parity=parity(ctx),
        source_digest=t.REV,
        result="qualified",
        cases=(),
        groups=(),
        units=(),
        events=(),
    )


def check_error(code, field, fn):
    with pytest.raises(ev.MetricEvidenceError) as raised:
        fn()
    err = raised.value
    assert (err.code, err.field) == (code, field)
    assert err.message and err.fix
    return err


def documents(samples, guard=MAX, *, q=None, assignment=None, **terms):
    ctx = samples[0].manifest.context
    trial = ctx.scope.kind == "trial"
    width = 2 if trial and ctx.definition.id != "correctness" else 1
    arms = [
        dict(
            objective=roster(samples[i]), correctness=roster(samples[i + 1]) if width == 2 else None
        )
        for i in range(0, len(samples), width)
    ]
    if q is None:
        q = commitment(samples[width].manifest.context, guard, **terms)
    seed = None
    if trial:
        seed = (
            samples[-1].manifest.context.subject
            if len(arms) == 3
            else ctx.subject.model_copy(update={"role": "seed"})
        )
    plan = ev.MetricComparisonPlanV1(
        **V,
        kind="metric_comparison_plan",
        method="exact_binary_v1",
        arms=[
            dict(
                objective=ev.MetricDesignContextV1.from_context(a["objective"].context),
                correctness=ev.MetricDesignContextV1.from_context(a["correctness"].context)
                if a["correctness"]
                else None,
            )
            for a in arms
        ],
        positions=[ev.MetricTrialPositionV1.from_row(r) for r in arms[0]["objective"].rows]
        if trial
        else [],
        prepared_at=q.as_of,
        pilot_closed_at=q.as_of if trial else None,
        previous_sample_digest=None,
        seed_subject=seed.model_dump(exclude={"store_generation"}) if seed else None,
        previous_target=None,
        qualification=q,
        qualification_digest=q.proof_digest,
        pilot_digest=t.OTHER if trial else None,
        excluded_cases=q.cases,
        excluded_groups=q.groups,
        excluded_units=q.units,
        excluded_events=q.events,
        live_assignment=assignment,
    )
    e = ev.MetricComparisonEvidenceV1(
        **V,
        kind="metric_comparison_evidence",
        plan_digest=plan.digest,
        admission=ev.MetricComparisonAdmissionV1(
            **V,
            kind="metric_comparison_admission",
            arms=arms,
            plan_digest=plan.digest,
            frozen_at=t.END,
        ),
        completed_at=t.CLOSE,
        samples=samples,
        checks={k: True for k in plan.protocol.checks},
    )
    return plan, e


def fixture(direction=MAX, guard=MAX, grouped=False):
    a, b = (0, 1) if direction == MAX else (1, 0)
    c, d = (0, 1) if guard == MAX else (1, 0)
    values = [[a] * 10, [b] * 10, [a] * 10]
    controls = [[c] * 10, [d] * 10, [d] * 10]
    # Seed is strictly better than the candidate in a larger, separate fixture.
    return comparison(values, controls, direction, guard, grouped)


def comparison(values, controls, direction=MAX, guard=MAX, grouped=False, **kw):
    samples = []
    for role, x, y in zip(("incumbent", "candidate", "seed"), values, controls, strict=True):
        s = panel(role, x, direction=direction, grouped=grouped, **kw)

        def error_rate(ctx):
            return ctx.model_copy(
                update={
                    "definition": ctx.definition.model_copy(
                        update={"id": "custom.error_rate", "direction": MIN}
                    )
                }
            )

        g = panel(
            role,
            y,
            correct=guard == MAX,
            grouped=grouped,
            modify=error_rate if guard == MIN else None,
        )
        samples.extend([s, g])
    return documents(samples, guard)


@pytest.mark.parametrize("direction,guard", product((MAX, MIN), repeat=2))
def test_seed_veto_in_both_objective_directions_and_custom_guard_refusal(direction, guard):
    if guard == MIN:
        check_error(
            "guard_metric",
            "arms[0].correctness.context.definition",
            lambda: fixture(direction, guard),
        )
        return
    a, b = (0, 1) if direction == MAX else (1, 0)
    c, d = (0, 1) if guard == MAX else (1, 0)
    n = 20
    plan, evidence = comparison(
        [[a] * n, [b] * n, [a] * n],
        [[c] * n, [d] * (n // 2) + [c] * (n // 2), [d] * n],
        direction,
        guard,
    )
    report = ev.compare_metrics(plan, evidence)
    assert report.gain.status == report.incumbent_loss.status == "pass"
    assert (report.gain.reason, report.incumbent_loss.reason, report.seed_loss.reason) == (
        "threshold_met",
        "threshold_met",
        "threshold_missed",
    )
    assert (report.wins, report.losses, report.ties) == (20, 0, 0)
    assert report.seed_loss.status == "fail"
    assert report.gain.interval.estimate.decimal == "1"


def test_one_schedule_per_arm():
    p, e = fixture()
    arm = e.admission.arms[1]
    g = arm.correctness
    row, *rest = g.rows
    changed = row.model_copy(
        update={"trial": row.trial.model_copy(update={"scheduled_id": "other-run"})}
    )
    r = ev.MetricRosterV1.freeze(g.context, [changed, *rest])
    data = e.admission.model_dump()
    data["arms"][1]["correctness"] = r.model_dump()
    check_error(
        "schedule_mismatch",
        f"arms[1].correctness.rows[{r.rows.index(changed)}].trial.scheduled_id",
        lambda: ev.compare_metrics(p, change(e, admission=data)),
    )


def test_replay_has_no_prospective_planner():
    assert not hasattr(ev, "plan_metric_comparison")


def check_gate(gate, status, reason):
    assert (gate.status, gate.reason) == (status, reason)
    if status in ("blocked", "abstained"):
        assert gate.interval is None


def change(model, **kw):
    return type(model).model_validate(model.model_dump() | kw)


def two(a, b, **terms):
    return documents(
        [panel("incumbent", a, correct=True), panel("candidate", b, correct=True)], **terms
    )


def test_all_fills_and_exact_claim():
    from fractions import Fraction as F

    from test_metric_exact import oracle

    decision = t.context().definition.decision
    for n, best in [(20, 1), (20, 0), (2, 1)]:
        a = [1 - best] * (n - 1) + [None]
        b = [None] + [best] * (n - 1)
        p, e = two(a, b)
        check_gate(ev.compare_metrics(p, e).gain, "blocked", "missing_grades")
        p, e = two(a, b, decision=change(decision, missing_evidence="worst_case"))
        r = ev.compare_metrics(p, e)
        envelopes = []
        for u, v in product((0, 1), repeat=2):
            ds = [y - x for x, y in zip([*a[:-1], u], [v, *b[1:]], strict=True)]
            w, losses = [oracle(ds.count(x), n, F(1, 80)) for x in (1, -1)]
            envelopes.append((w[0] - losses[1], w[1] - losses[0]))
        lo = min(x for x, _ in envelopes)
        hi = max(y for _, y in envelopes)
        assert (r.wins, r.losses, r.ties) == (None, None, None)
        if lo <= F(1, 20) < hi:
            check_gate(r.gain, "blocked", "missing_grades")
        else:
            if best:
                check_gate(r.gain, "pass", "threshold_met")
            else:
                check_gate(r.gain, "fail", "threshold_missed")
            interval(r.gain.interval, None, lo, hi, n)
    check_gate(ev.compare_metrics(*two([1, 0], [1, 0])).gain, "inconclusive", "threshold_overlap")


def interval(record, estimate, lo, hi, n):
    from fractions import Fraction as F

    def value(x):
        return None if x is None else F(int(x.numerator), int(x.denominator))

    assert record is not None
    assert (value(record.estimate), value(record.lower), value(record.upper), record.groups) == (
        estimate,
        lo,
        hi,
        n,
    )


def test_method_and_budget_boundaries():
    for kw, reason in [
        (dict(grouped=True), "grouped_method_required"),
        (dict(kind="mean"), "grouped_method_required"),
        (dict(kind="general"), "grouped_method_required"),
        (dict(proof=False), "unknown_coverage"),
    ]:
        p, e = comparison([[0, 0], [1, 1], [0, 0]], [[1, 1]] * 3, **kw)
        report = ev.compare_metrics(p, e)
        check_gate(report.gain, "blocked" if "coverage" in reason else "abstained", reason)
        expected = "no exact scale" if "kind" in kw else "fraction"
        assert report.unit == report.protocol.gain_unit == expected
    for budget in (47, 48):
        r = ev.compare_metrics(*two([0, 0], [1, 1], work_limit=budget))
        if budget == 47:
            check_gate(r.gain, "abstained", "calculation_budget")
        else:
            check_gate(r.gain, "inconclusive", "threshold_overlap")


def test_exact_document_membership():
    p, e = two([0, 0], [1, 1])
    for code, path, delta in [
        ("digest_mismatch", "plan_digest", dict(plan_digest=t.REV)),
        ("sample_set_mismatch", "samples", dict(samples=e.samples + e.samples[:1])),
        ("sample_set_mismatch", "samples", dict(samples=e.samples[:1])),
        ("check_set_mismatch", "checks", dict(checks={})),
        ("check_set_mismatch", "checks", dict(checks={"safety": True, "another": False})),
    ]:
        check_error(code, path, lambda delta=delta: ev.compare_metrics(p, change(e, **delta)))
    for code, field, kw in [
        (
            "roster_mismatch",
            "roster[0].proof",
            dict(row_change=lambda r, i: change(r, proof=t.OTHER)),
        ),
        ("purpose_mismatch", "purpose", dict(purpose="measurement")),
    ]:
        other = panel("incumbent", [0, 0], correct=True, **kw)
        data = change(e, samples=(other, e.samples[1]))
        check_error(
            code, "samples[0].manifest." + field, lambda data=data: ev.compare_metrics(p, data)
        )
    for x, status, reason in [
        (None, "blocked", "missing_check"),
        (False, "fail", "control"),
        (True, "pass", "control"),
    ]:
        check_gate(ev.compare_metrics(p, change(e, checks={"safety": x})).checks[0], status, reason)


def test_measurement_and_adapter_come_from_qualification():
    p, _ = two([0, 0], [1, 1])
    for field in (
        "scorer_revision",
        "judgment_revision",
        "reducer_revision",
        "observer_revision",
        "mapping_revision",
        "dependency_revision",
        "source_namespace",
        "dataset_revision",
    ):

        def replace(ctx, field=field):
            return change(ctx, **{field: "elsewhere" if field == "source_namespace" else t.OTHER})

        # Every sealed sample and the matching roster move together.
        samples = [
            panel(r, [0, 1], correct=True, modify=replace) for r in ("incumbent", "candidate")
        ]
        code = (
            "measurement_mismatch"
            if field in ("scorer_revision", "judgment_revision", "reducer_revision")
            else "capture_mismatch"
        )
        check_error(
            code,
            "arms[0].objective.context." + field,
            lambda samples=samples: documents(samples, q=p.qualification),
        )
    grants = [
        panel(r, [0, 1], correct=True, modify=lambda ctx: change(ctx, grant_revision=t.OTHER))
        for r in ("incumbent", "candidate")
    ]
    check_gate(
        ev.compare_metrics(*documents(grants, q=p.qualification)).gain,
        "inconclusive",
        "threshold_overlap",
    )


def test_each_partition_and_commitment_is_independent():
    p, _ = two([0, 1], [1, 1])
    for key, attr in (("cases", "trial.case_key"), ("groups", "group_id")):
        name = "excluded_" + key
        check_error(
            "partition_overlap",
            "positions[0]." + attr.removeprefix("trial."),
            lambda name=name: change(p, **{name: ["test-0"]}),
        )
        q = change(p.qualification, **{key: ["unseen"]})
        check_error(
            "incomplete_exclusions",
            name,
            lambda q=q: change(p, qualification=q, qualification_digest=q.proof_digest),
        )
    check_error(
        "digest_mismatch", "qualification_digest", lambda: change(p, qualification_digest=t.REV)
    )
    check_error("pilot_commitment", "pilot_digest", lambda: change(p, pilot_digest=None))


def test_one_paired_experiment():
    p, e = fixture()
    for i, role in [(1, "candidate"), (2, "seed")]:
        for guard_only in (False, True):
            items = list(e.samples)
            j = 2 * i
            items[j + 1] = panel(role, [1] * 9, correct=True)
            if not guard_only:
                items[j] = panel(role, [1] * 9)
            path = f"arms[{i}]." + ("correctness" if guard_only else "objective") + ".rows"
            check_error(
                "pair_set_mismatch", path, lambda items=items: ev.compare_metrics(*documents(items))
            )
        for leaf, reason in [
            ("trial.conditions", "conditions_mismatch"),
            ("group_id", "group_mismatch"),
        ]:

            def edit(r, index, leaf=leaf):
                if index:
                    return r
                if leaf == "group_id":
                    return change(r, group_id="new")
                return change(r, trial=change(r.trial, conditions=t.OTHER))

            items = list(e.samples)
            if leaf == "group_id":
                items[j + 1] = panel(role, [1] * 10, correct=True, row_change=edit)
                check_error(
                    reason,
                    f"arms[{i}].correctness.rows[0].group_id",
                    lambda items=items: ev.compare_metrics(*documents(items)),
                )
                continue
            items[j : j + 2] = [
                panel(role, [1] * 10, correct=c, row_change=edit) for c in (False, True)
            ]
            check_error(
                reason,
                f"arms[{i}].objective.rows[0]." + leaf,
                lambda items=items: ev.compare_metrics(*documents(items)),
            )
    for part, leaf in [("subject", "release"), ("scope", "materialization")]:

        def edit_context(ctx, part=part, leaf=leaf):
            return change(ctx, **{part: change(getattr(ctx, part), **{leaf: "other"})})

        items = list(e.samples)
        items[3] = panel("candidate", [1] * 10, correct=True, modify=edit_context)
        check_error(
            "arm_mismatch",
            f"arms[1].correctness.context.{part}.{leaf}",
            lambda items=items: ev.compare_metrics(*documents(items)),
        )
    check_error(
        "seed_mismatch",
        "seed_subject",
        lambda: change(p, seed_subject=change(p.seed_subject, release="another")),
    )
    items = list(e.samples)
    items[2:4] = [panel("candidate", [1] * 10, correct=c, schedules="new") for c in (False, True)]
    assert ev.compare_metrics(*documents(items)).gain == ev.compare_metrics(p, e).gain


def test_protocol_echo_and_exact_declaration_leaf():
    p, e = fixture()
    q = p.qualification
    report = ev.compare_metrics(p, e)
    assert report.protocol.model_dump() == p.protocol.model_dump(exclude={"checks"}) | dict(
        gain_unit="fraction", rate_unit="fraction"
    )
    assert report.qualification_status == "qualification committed, not replayed"
    assert report.guards == "incumbent_and_seed"
    check_error(
        "risk_allocation", "cell_risk", lambda: change(p.protocol, cell_risk={"all": "0.04"})
    )
    for key, val in [
        ("direction", MIN),
        ("correctness_direction", MIN),
        ("target", "0.8"),
        ("minimum_gain", "0.04"),
        ("decision.independent_unit", "case"),
        ("decision.max_spend", dict(amount=51, currency="USD")),
        ("decision.risk", "0.99"),
        ("decision.max_correctness_loss", "0.1"),
        ("decision.power", "0.9"),
        ("decision.missing_evidence", "worst_case"),
        ("decision.stratum_field", "question"),
        ("decision.strata", [dict(id="north", weight=1)]),
    ]:
        data = p.protocol.model_dump()
        if "." in key:
            data["decision"][key.split(".")[1]] = val
        else:
            data[key] = val
        data["cell_risk"] = {data["decision"]["strata"][0]["id"]: data["decision"]["risk"]}
        other = change(q, protocol=data)
        check_error(
            "protocol_mismatch",
            "protocol." + key,
            lambda other=other: documents(e.samples, q=other),
        )

    def past(ctx):
        return change(ctx, definition=change(ctx.definition, target="0.1"))

    old = panel("incumbent", [0] * 10, modify=past)
    replay = ev.compare_metrics(*documents([old, *e.samples[1:]], q=q))
    assert replay.target_values == ("0.1", "0.9")
    assert replay.gain == report.gain and replay.targets[1] == report.targets[1]
    assert replay.targets[0].status != report.targets[0].status


def test_budget_at_equality_and_over():
    for cap, status in (("1.12", "pass"), ("1.11", "fail")):
        decision = change(
            t.context().definition.decision, max_spend=dict(amount=cap, currency="USD")
        )
        result = ev.compare_metrics(*two([1, 0], [0, 1], decision=decision))
        assert result.spend.decimal == "1.12"
        check_gate(result.checks[-1], status, "budget")
        assert result.guards == "incumbent_only" and result.seed_loss is None


def test_exact_count_and_closed_domain():
    def limited(ctx):
        return change(ctx, definition=change(ctx.definition, domain=dict(min=0, max=5)))

    values = [[0] * 10, [1] * 10, [0] * 10]
    controls = [[1] * 10] * 3
    check_error(
        "count_scale",
        "intended.definition.domain",
        lambda: comparison(values, controls, kind="count", modify=limited),
    )
    p, e = comparison(values, controls, kind="count")
    assert ev.compare_metrics(p, e).gain.interval.estimate.decimal == "10"
    a = e.admission.arms[0].objective
    check_error(
        "exposure_mismatch", "rows", lambda: ev.MetricRosterV1.freeze(a.context, a.rows[:-1])
    )


def test_missing_unavailable_and_gap():
    p, e = fixture()
    s = e.samples[2]
    g, *rest = s.contributions
    ctx = s.manifest.context
    row = next(r for r in s.manifest.roster if r.unit_id == g.evidence.unit_id)
    for replacement in [
        [],
        [t.grade(ctx, row, state="recorder_gap")],
        [t._unavailable(ctx, row, g.evidence, "missing_reference")],
    ]:
        other = ev.MetricSampleV1.create(s.manifest, [*rest, *replacement])
        data = change(e, samples=[*e.samples[:2], other, *e.samples[3:]])
        check_gate(ev.compare_metrics(p, data).gain, "blocked", "missing_grades")


def test_independent_windows_and_assignment():
    from fractions import Fraction as F

    from test_metric_exact import oracle

    def live(role, values=(1, 0), **kw):
        return panel(role, values, scope="live", prefix=role, **kw)

    old, new = live("old", [1] * 80 + [0] * 20), live("new", [1] * 84 + [0] * 16)
    report = ev.compare_metrics(*documents([old, new]))
    assert report.guards == "not_applicable"
    assert report.incumbent_loss is report.seed_loss is None
    interval(report.gain.interval, F(1, 25), F("-0.141452368210"), F("0.218207501093"), 200)
    interval(report.targets[0].interval, F(4, 5), *oracle(80, 100, F(1, 40)), 100)

    def window(end):
        return live(
            "earlier",
            modify=lambda c: change(
                c, scope=change(c.scope, start="2025-12-31T00:00:00Z", end=end)
            ),
        )

    later = live("later")
    sequential = documents([window(t.START), later])
    for a, b in [(later, window(t.START)), (window(t.END), later)]:
        check_error(
            "window_order",
            "arms[1].objective.context.scope.start",
            lambda a=a, b=b: documents([a, b]),
        )
    same = [live("earlier"), later]
    check_error("live_assignment_required", "live_assignment", lambda: documents(same))
    check_error(
        "live_assignment_mismatch",
        "live_assignment",
        lambda: documents(same, assignment=["later", "earlier"]),
    )
    concurrent = documents(same, assignment=["earlier", "later"])
    assert ev.compare_metrics(*sequential).gain == ev.compare_metrics(*concurrent).gain
    overlap = panel("later", [1, 0], scope="live", prefix="earlier")
    check_error(
        "shared_group",
        "arms[1].objective.rows[0].group_id",
        lambda: ev.compare_metrics(*documents([window(t.START), overlap])),
    )


def stratify(*weights):
    def update(c):
        metric = c.definition.model_dump()
        metric["source"]["evidence_fields"] = [*metric["source"]["evidence_fields"], "cell"]
        metric["decision"].update(
            stratum_field="cell",
            strata=[dict(id=x, weight=y) for x, y in zip("xy", weights, strict=False)],
        )
        return change(c, definition=metric, fields={**c.fields, "cell": "text"})

    return update


def test_guard_uses_objective_cells_only():
    from fractions import Fraction as F

    from test_metric_exact import oracle

    from cayu.evals.metric_comparison import _shape

    for cells, weights in [("xy", ("0.75", "0.25")), ("xx", ("1",)), ("xx", ("0.75", "0.25"))]:
        samples = []
        for i, role in enumerate(("incumbent", "candidate")):
            samples.extend(
                [
                    panel(role, [i, i], cells=cells, modify=stratify(*weights)),
                    panel(role, [i, 0], correct=True),
                ]
            )
        risks = {"x": "0.05"} if len(weights) == 1 else {"x": "0.025", "y": "0.025"}
        p, e = documents(samples, cell_risk=risks)
        # Support must be decided before a zero-sized cell reaches interval arithmetic.
        binder = p._bind(e.admission)
        for i, slot in enumerate(binder.slots):
            bound = binder.bind(slot, e.samples[i], f"samples[{i}]")
            assert _shape(bound, p.protocol) == (
                "missing_stratum" if len(set(cells)) < len(weights) else None
            )
        r = ev.compare_metrics(p, e)
        if len(set(cells)) < len(weights):
            for g in (r.gain, *r.targets, r.incumbent_loss):
                check_gate(g, "abstained", "missing_stratum")
        elif len(weights) == 1:
            a, b = [oracle(k, 2, F(1, 80)) for k in (0, 1)]
            interval(r.incumbent_loss.interval, F(-1, 2), a[0] - b[1], a[1] - b[0], 2)
        else:
            a, b = [oracle(k, 1, F(1, 160)) for k in (0, 1)]
            interval(
                r.incumbent_loss.interval, F(-3, 4), -1 * F(3, 4) - a[1] / 4, a[1] - 3 * b[0] / 4, 2
            )

            def guard(ctx, weights=weights):
                ctx = stratify(*weights)(ctx)
                return change(ctx, definition=change(ctx.definition, id="custom.guard"))

            samples[1] = panel("incumbent", [0, 0], modify=guard, cells="yx")
            samples[3] = panel("candidate", [0, 0], modify=guard, cells="xy")
            check_error(
                "guard_metric",
                "arms[0].correctness.context.definition",
                lambda samples=samples, risks=risks: ev.compare_metrics(
                    *documents(samples, cell_risk=risks)
                ),
            )


def test_public_gain_guard_and_level_equality_on_the_declared_grid():
    from fractions import Fraction as F

    from test_metric_exact import oracle

    for minimum, status, reason in [
        ("0.290390024296", "inconclusive", "threshold_overlap"),
        ("0.290390024295", "pass", "threshold_met"),
    ]:
        result = ev.compare_metrics(*two([0] * 10, [1] * 10, minimum_gain=minimum))
        interval(result.gain.interval, 1, F("0.290390024296"), 1, 10)
        interval(result.incumbent_loss.interval, -1, -1, F("-0.290390024296"), 10)
        check_gate(result.gain, status, reason)
    decision = change(t.context().definition.decision, max_correctness_loss="0.354804987852")
    ties = ev.compare_metrics(
        *two([1] * 10, [1] * 10, decision=decision, minimum_gain="0.354804987852")
    )
    assert (ties.wins, ties.losses, ties.ties) == (0, 0, 10)
    check_gate(ties.incumbent_loss, "pass", "threshold_met")
    check_gate(ties.gain, "fail", "threshold_missed")
    for direction, bit in ((MAX, 1), (MIN, 0)):
        lo, hi = oracle(bit * 10, 10, F(1, 40))
        endpoint = lo if bit else hi
        target = f"0.{int(endpoint * 10**12):012d}"

        def set_target(ctx, target=target):
            return change(ctx, definition=change(ctx.definition, target=target))

        arms = [
            s
            for role in ("incumbent", "candidate")
            for s in (
                panel(role, [bit] * 10, direction=direction, modify=set_target),
                panel(role, [1] * 10, correct=True),
            )
        ]
        r = ev.compare_metrics(*documents(arms))
        interval(r.targets[1].interval, bit, lo, hi, 10)
        check_gate(r.targets[1], "pass", "threshold_met")


def test_candidate_and_history_have_distinct_protocol_roles():
    p, e = fixture()

    def other_target(ctx):
        return change(ctx, definition=change(ctx.definition, target="0.1"))

    candidate = panel("candidate", [1] * 10, modify=other_target)
    samples = [*e.samples[:2], candidate, *e.samples[3:]]
    check_error(
        "protocol_mismatch", "protocol.target", lambda: documents(samples, q=p.qualification)
    )
    previous = panel("old", [0], scope="live", prefix="old")
    current = panel("new", [1], scope="live", prefix="new", modify=other_target)
    check_error(
        "protocol_mismatch",
        "protocol.target",
        lambda: documents([previous, current], q=p.qualification),
    )


def test_trial_receipt_cannot_back_twenty_observations():
    samples = [
        panel(role, [i] * 10, correct=True, receipt="one")
        for i, role in enumerate(("incumbent", "candidate"))
    ]
    check_error(
        "evidence_conflict",
        "samples[0].contributions[1].evidence.outcome",
        lambda: ev.compare_metrics(*documents(samples)),
    )


def test_copied_evidence_cannot_establish_a_candidate_target():
    for n in (2, 90):
        old = panel("incumbent", [1] * n, correct=True)
        new = panel("candidate", [1] * n, correct=True, copy_from="incumbent")
        check_error(
            "evidence_conflict",
            "samples[1].contributions[0].evidence.outcome",
            lambda old=old, new=new: ev.compare_metrics(*documents([old, new], target="0.5")),
        )


def test_comparison_identifies_the_correctness_measurement():
    for p, e in (
        fixture(),
        two([0, 0], [1, 1]),
        documents([panel(role, [0], scope="live", prefix=role) for role in ("old", "new")]),
    ):
        r = ev.compare_metrics(p, e)
        assert "independent_capture" in r.host_checks
        actual = (
            r.guard_metric_id,
            r.guard_measurement_fingerprint,
            r.guard_direction,
            r.guard_status,
        )
        if p.trial:
            g = p.arms[1].correctness or p.arms[1].objective
            assert actual == ("correctness", g.measurement_fingerprint, "maximize", "built_in")
        else:
            assert actual == (None, None, None, "not_applicable")
        assert type(r).model_validate_json(r.to_json()).to_json() == r.to_json()


def test_public_projection_helpers_refuse_wrong_input_types():
    ctx = t.context()
    profile = ev.MetricDesignContextV1.from_context(ctx)
    for cls in (ev.MetricAdapterV1, ev.MetricDesignContextV1):
        assert cls.from_context(profile).model_dump() == cls.from_context(ctx).model_dump()
    for fn, field in [
        (ev.MetricDesignContextV1.from_context, "context"),
        (ev.MetricAdapterV1.from_context, "context"),
        (ev.MetricTrialPositionV1.from_row, "row"),
    ]:
        for bad in (None, {}, 1, "trial"):
            check_error("invalid_field", field, lambda fn=fn, bad=bad: fn(bad))


def test_paired_objectives_must_agree_on_the_cell():
    modify = stratify("0.5", "0.5")
    samples = [
        panel("incumbent", [0, 0], cells="xy", modify=modify),
        panel("incumbent", [1, 1], correct=True),
        panel("candidate", [1, 1], cells="yx", modify=modify),
        panel("candidate", [1, 1], correct=True),
    ]
    check_error(
        "cell_mismatch",
        "arms[1].objective.rows[0].stratum",
        lambda: ev.compare_metrics(*documents(samples, cell_risk={"x": "0.025", "y": "0.025"})),
    )


def test_position_check_refuses_a_non_intake_row_before_projection():
    from cayu.evals.metric_binding import _check_positions

    # Only a trusted Python copy can bypass the roster's own input validation.
    p, e = two([0], [1])
    roster = e.admission.arms[0].objective.model_copy(update={"rows": (None,)})
    check_error("invalid_field", "row", lambda: _check_positions(roster, p.positions))

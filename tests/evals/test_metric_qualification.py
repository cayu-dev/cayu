import pytest
import test_metric_evidence as t
from test_metric_comparison import (
    V,
    change,
    check_error,
    check_gate,
    documents,
    fixture,
    interval,
    panel,
    parity,
    protocol,
    roster,
    stratify,
)

from cayu import evals as ev


def repurpose(s, purpose):
    return ev.MetricSampleV1.create(
        s.manifest.model_copy(update={"purpose": purpose, "sample_id": "reviewed-panel"}),
        s.contributions,
    )


def qualification(
    n=10,
    mode="deterministic",
    reuse=False,
    *,
    baseline=None,
    correct=False,
    values=(0, 1),
    modify=None,
    cells=None,
    risks=None,
    row_change=None,
):
    ref, best = [
        repurpose(
            panel(
                role,
                [values[i]] * n,
                prefix="cal",
                cohort="calibration",
                correct=correct,
                modify=modify,
                row_change=row_change,
                cells=cells,
            ),
            "qualification",
        )
        for i, role in enumerate(("incumbent", "candidate"))
    ]
    baseline = baseline or repurpose(
        panel("incumbent", [0] * n, prefix="base", cohort="development", correct=correct),
        "baseline",
    )
    labels = [
        dict(evidence_digest=g.evidence.evidence_digest, labeled_at=t.END, label=bool(values[i]))
        for i, s in enumerate((ref, best))
        for g in s.contributions
    ]
    grades = [
        dict(grade_id=f"grade-{i}-{j}-{k}", repeat_index=k, grade=g)
        for i, s in enumerate((ref, best))
        for j, g in enumerate(s.contributions)
        for k in range(2)
    ]
    reveal = ev.MetricPanelV1(
        **V,
        kind="metric_panel",
        assignments=[
            dict(
                case_key=f"cal-{i}",
                reference_first=bool(i % 2),
                reference_alias=f"blind-x-{i}",
                stronger_alias=f"blind-y-{i}",
                challenge=i == 0,
            )
            for i in range(n if row_change is None else 1)
        ],
        search_cases=["dev"],
        protected_cases=["held"],
    )
    plan = ev.MetricQualificationPlanV1(
        **V,
        kind="metric_qualification_plan",
        method="exact_binary_v1",
        protocol=protocol(ref.manifest.context, mode=mode)
        | ({"cell_risk": risks} if risks else {}),
        intended=ev.MetricDesignContextV1.from_context(ref.manifest.context),
        parity=parity(ref.manifest.context),
        baseline_digest=baseline.sample_digest,
        reference=ev.MetricDesignContextV1.from_context(ref.manifest.context),
        stronger=ev.MetricDesignContextV1.from_context(best.manifest.context),
        positions=[ev.MetricTrialPositionV1.from_row(r) for r in ref.manifest.roster],
        prepared_at=t.END,
        label_policy_digest=t.REV,
        reviewer_choice=t.OTHER,
        blind_commitment=reveal.digest,
        split_commitment=t.REV,
        reference_reuse=ref.sample_digest if reuse else None,
        prices=dict(workload=1, grading="0.1", observation="0.2", currency="USD"),
    )
    evidence = ev.MetricQualificationEvidenceV1(
        **V,
        kind="metric_qualification_evidence",
        plan_digest=plan.digest,
        completed_at=t.END,
        labels=labels,
        admission=ev.MetricQualificationAdmissionV1(
            **V,
            kind="metric_qualification_admission",
            plan_digest=plan.digest,
            frozen_at=t.END,
            reference=roster(ref),
            stronger=roster(best),
        ),
        baseline=baseline,
        reference=ref,
        stronger=best,
        grades=grades,
        panel=reveal,
        split_proof=t.REV,
        trial_parity=t.REV,
        live_parity=t.REV,
        extra_spend=dict(currency="USD", workload=0, grading=0, observation=0),
    )
    return plan, evidence


@pytest.mark.parametrize("risk", ["0.5", "0.99"])
def test_no_relaxation_of_calibration_risk(risk):
    p, _ = qualification(2)
    data = p.model_dump()
    data["protocol"]["decision"]["risk"] = risk
    data["protocol"]["cell_risk"] = {"all": risk}
    with pytest.raises(ev.MetricEvidenceError) as exc:
        type(p).model_validate(data)
    assert (exc.value.code, exc.value.field) == ("protocol_mismatch", "protocol.decision.risk")


def test_regrade_only_the_stronger_output():
    p, e = qualification(mode="stochastic")
    s = e.stronger

    def flipped(i):
        values = list(e.grades)
        pos = next(j for j, g in enumerate(values) if g.grade_id == f"grade-1-0-{i}")
        row = next(r for r in s.manifest.roster if r.unit_id == values[pos].grade.evidence.unit_id)
        values[pos] = values[pos].model_copy(
            update={
                "grade": t.grade(
                    s.manifest.context,
                    row,
                    0,
                    source_event_id=values[pos].grade.evidence.source_event_id,
                )
            }
        )
        return e.model_copy(update={"grades": tuple(values)}), pos

    other, _ = flipped(1)
    q = ev.qualify_metric(p, other)
    assert q.agreement.interval.estimate.decimal == "1"
    assert q.disagreement.interval.estimate.decimal == "0.1"
    first, i = flipped(0)
    check_error(
        "ordinary_grade_mismatch",
        f"grades[{i}].grade.score_digest",
        lambda: ev.qualify_metric(p, first),
    )


def replay(p, e, **updates):
    plan = change(p, **updates)
    return ev.qualify_metric(
        plan,
        change(e, plan_digest=plan.digest, admission=change(e.admission, plan_digest=plan.digest)),
    )


def test_exact_repeat_series():
    from cayu.evals.metric_evidence import _digest

    p, e = qualification(2)
    a, b, *rest = e.grades
    for code, field, grades in [
        # Check the count before consuming any excess record.
        ("repeat_count_mismatch", "grades", (*e.grades, a)),
        ("repeat_count_mismatch", "grades", e.grades[1:]),
        (
            "unknown_output",
            "grades[1].grade.evidence.evidence_digest",
            (a, change(b, grade=e.baseline.contributions[0]), *rest),
        ),
        ("grade_id_reused", "grades[1].grade_id", (a, change(b, grade_id=a.grade_id), *rest)),
        # Stop at the first duplicate, even if a later grade is also foreign.
        (
            "repeat_index_mismatch",
            "grades[1].repeat_index",
            (
                a,
                change(b, repeat_index=0),
                change(rest[0], grade=e.baseline.contributions[0]),
                *rest[1:],
            ),
        ),
        ("repeat_index_mismatch", "grades[1].repeat_index", (a, change(b, repeat_index=0), *rest)),
        ("repeat_index_mismatch", "grades[1].repeat_index", (a, change(b, repeat_index=2), *rest)),
    ]:
        check_error(
            code, field, lambda grades=grades: ev.qualify_metric(p, change(e, grades=grades))
        )
    for term, code in [
        ("scorer_revision", "measurement_mismatch"),
        ("judgment_revision", "judgment_mismatch"),
    ]:
        raw = b.grade.model_dump(mode="json", exclude={"score_digest"}) | {term: t.OTHER}
        raw["score_digest"] = _digest(b.grade.kind, raw)
        other = change(e, grades=[a, change(b, grade=raw), *rest])
        check_error(
            code, "grades[1].grade." + term, lambda other=other: ev.qualify_metric(p, other)
        )


def test_attempt_or_request_in_any_sample():
    p, e = qualification(2, correct=True)
    s = e.baseline
    ctx = s.manifest.context
    gs = [
        t.builtin(ctx, row, **t.outcome(i, "incorrect")) for i, row in enumerate(s.manifest.roster)
    ]
    baseline = ev.MetricSampleV1.create(s.manifest, gs)
    source = gs[1].evidence.outcome
    for record in [source.attempts[0], source.requests[0]]:
        row, *rest = e.grades
        other = change(e, baseline=baseline, grades=[change(row, grade_id=record.id), *rest])
        index = next(i for i, r in enumerate(other.grades) if r.grade_id == record.id)
        check_error(
            "grade_id_reused",
            f"grades[{index}].grade_id",
            lambda other=other: replay(p, other, baseline_digest=baseline.sample_digest),
        )


def regrade(e, arms, *, missing=False, all_rows=False, reverse=False):
    repeats = list(e.grades)
    updates = {}
    for arm in arms:
        name = ("reference", "stronger")[arm]
        s = getattr(e, name)
        ctx = s.manifest.context
        revised = []
        for j, ordinary in enumerate(s.contributions):
            if not all_rows and ordinary.evidence.unit_id != "cal-0":
                revised.append(ordinary)
                continue
            row = next(r for r in s.manifest.roster if r.unit_id == ordinary.evidence.unit_id)
            other = (
                t._unavailable(ctx, row, ordinary.evidence, "missing_reference")
                if missing
                else t.grade(ctx, row, 1 - arm, source_event_id=ordinary.evidence.source_event_id)
            )
            revised.append(other)
            ident = f"grade-{arm}-{j}-{0 if reverse else 1}"
            pos = next(i for i, r in enumerate(repeats) if r.grade_id == ident)
            repeats[pos] = change(repeats[pos], grade=other)
        if reverse:
            updates[name] = ev.MetricSampleV1.create(s.manifest, revised)
    return change(e, grades=repeats, **updates)


def test_case_level_reliability_and_label_index():
    from fractions import Fraction as F

    from test_metric_exact import oracle

    p, e = qualification(mode="stochastic")
    for arms in [(1,), (0,), (0, 1)]:
        r = ev.qualify_metric(p, regrade(e, arms))
        interval(r.agreement.interval, 1, *oracle(10, 10, F(1, 40)), 10)
        interval(r.disagreement.interval, F(1, 10), *oracle(1, 10, F(1, 40)), 10)
        if arms == (0,):
            assert r.within_output_variance.decimal == "0.025"
            assert r.between_case_variance.decimal == "0.00625"
    for reverse in (False, True):
        r = ev.qualify_metric(p, regrade(e, [0, 1], all_rows=True, reverse=reverse))
        agree = int(not reverse)
        interval(r.agreement.interval, agree, *oracle(10 * agree, 10, F(1, 40)), 10)
        assert r.disagreement.interval.estimate.decimal == "1"
        check_gate(r.disagreement, "fail", "threshold_missed")


def test_either_output_and_any_repeat():
    for mode in ("deterministic", "stochastic"):
        p, e = qualification(mode=mode)
        for arm in (0, 1):
            for first in (False, True):
                r = ev.qualify_metric(p, regrade(e, [arm], missing=True, reverse=first))
                assert (r.result, r.missing_cases) == ("diagnostic_only", 1)
                for g in (r.agreement, r.disagreement):
                    check_gate(g, "blocked", "missing_repeat")
            if mode == "deterministic":
                r = ev.qualify_metric(p, regrade(e, [arm]))
                assert (r.result, r.reasons) == ("diagnostic_only", ("disagreement",))
                check_gate(r.disagreement, "fail", "deterministic_replay")


def test_plan_links():
    p, e = qualification(2)
    check_error(
        "digest_mismatch", "plan_digest", lambda: ev.qualify_metric(p, change(e, plan_digest=t.REV))
    )
    for k in ("baseline_digest", "split_commitment", "reference_reuse"):
        check_error("digest_mismatch", k, lambda k=k: replay(p, e, **{k: t.OTHER}))
    m = e.baseline.manifest
    other = ev.MetricSampleV1.create(change(m, sample_id="elsewhere"), e.baseline.contributions)
    check_error(
        "baseline_mismatch",
        "baseline.manifest.sample_id",
        lambda: replay(p, change(e, baseline=other), baseline_digest=other.sample_digest),
    )
    a, b = e.panel.assignments
    flipped = change(e.panel, assignments=[change(a, reference_first=not a.reference_first), b])
    check_error(
        "digest_mismatch",
        "blind_commitment",
        lambda: ev.qualify_metric(p, change(e, panel=flipped)),
    )
    check_error(
        "duplicate_alias",
        "assignments",
        lambda: change(e.panel, assignments=[change(a, stronger_alias=b.reference_alias), b]),
    )
    for key in ("search_cases", "protected_cases"):
        check_error(
            "partition_overlap",
            "assignments",
            lambda key=key: change(e.panel, **{key: [a.case_key]}),
        )
    swapped = change(e.panel, assignments=[change(a, case_key="new"), b])
    check_error(
        "panel_case_mismatch",
        "panel.assignments",
        lambda: replay(p, change(e, panel=swapped), blind_commitment=swapped.digest),
    )
    a, b, *rest = e.labels
    for label in (a, change(b, evidence_digest=t.REV)):
        altered = change(e, labels=[a, label, *rest])
        idx = next(
            i
            for i, item in enumerate(altered.labels)
            if (
                item.evidence_digest == t.REV
                or (i and item.evidence_digest == altered.labels[i - 1].evidence_digest)
            )
        )
        check_error(
            "label_set_mismatch",
            f"labels[{idx}].evidence_digest",
            lambda altered=altered: ev.qualify_metric(p, altered),
        )
    check_error(
        "late_plan",
        "prepared_at",
        lambda: replay(
            p, change(e, admission=change(e.admission, frozen_at=t.CLOSE)), prepared_at=t.CLOSE
        ),
    )
    assert ev.qualify_metric(p, e).quality.interval.groups == 2
    ctx = p.stronger
    same = change(ctx, subject=change(ctx.subject, release=p.reference.subject.release))
    altered = same
    check_error(
        "identical_profile", "stronger.context.subject", lambda: change(p, stronger=altered)
    )


def test_quoted_and_actual_charges_independently():
    for reuse, runs, quote, spent in [(False, 20, "28", "1.12"), (True, 10, "16", "0.56")]:
        p, e = qualification(reuse=reuse)
        r = ev.qualify_metric(p, e)
        assert (r.runs, r.quote.decimal, r.spent.decimal, r.result) == (
            runs,
            quote,
            spent,
            "qualified",
        )
        assert r.protocol.model_dump() == p.protocol.model_dump(exclude={"checks"}) | dict(
            gain_unit="fraction", rate_unit="fraction"
        )
        assert r == ev.qualify_metric(p, change(e, grades=e.grades[::-1]))
    p, e = qualification()
    for limit, extra, expected in [
        ("28", "26.88", "qualified"),
        ("27.99", 0, "diagnostic_only"),
        ("28", "26.89", "diagnostic_only"),
    ]:
        protocol = change(p.protocol, cap=dict(amount=limit, currency="USD"))
        r = replay(
            p, change(e, extra_spend=change(e.extra_spend, grading=extra)), protocol=protocol
        )
        assert (r.result, r.reasons) == (
            expected,
            () if expected == "qualified" else ("qualification_budget",),
        )


def test_no_diagnostic_can_enter_comparison():
    p, e = qualification()
    reveal = change(e.panel, assignments=[change(a, challenge=False) for a in e.panel.assignments])
    d = replay(p, change(e, panel=reveal), blind_commitment=reveal.digest)
    assert (d.result, d.reasons) == ("diagnostic_only", ("no_challenge",))
    other = change(e, live_parity=t.OTHER)
    d = ev.qualify_metric(p, other)
    assert (d.result, d.reasons) == ("diagnostic_only", ("parity_mismatch",))
    check_error("digest_mismatch", "proof_digest", lambda: d.commitment(p, e))
    c = d.commitment(p, other)
    _, wire = fixture()
    check_error(
        "unqualified_measurement", "qualification.result", lambda: documents(wire.samples, q=c)
    )
    for values, status in [((1, 0), "fail"), ((0, 0), "inconclusive")]:
        r = ev.qualify_metric(*qualification(values=values))
        assert (r.result, r.reasons) == ("diagnostic_only", ("quality",))
        check_gate(
            r.quality, status, "threshold_missed" if status == "fail" else "threshold_overlap"
        )
    r = ev.qualify_metric(
        p, change(e, labels=[change(label, label=not label.label) for label in e.labels])
    )
    assert (r.result, r.reasons) == ("diagnostic_only", ("agreement",))
    check_gate(r.agreement, "fail", "threshold_missed")
    p, e = qualification(mode="stochastic")
    r = ev.qualify_metric(p, regrade(e, [1], all_rows=True))
    assert (r.result, r.reasons) == ("diagnostic_only", ("disagreement",))


def test_adapter_pins_and_isolation():
    p, e = qualification()
    for metric in ("attention", "cost", "time"):
        ctx = ev.MetricDesignContextV1.from_context(t.context(reducer=metric))
        check_error(
            "unsupported_qualification",
            "intended.definition.id",
            lambda ctx=ctx: change(p, intended=ctx),
        )
    assert not any("injection" in name for model in (p, e) for name in type(model).model_fields)
    unrelated = repurpose(
        panel("incumbent", [0, 1], correct=True, prefix="base", cohort="development"), "baseline"
    )
    check_error(
        "measurement_mismatch",
        "baseline.manifest.context.definition",
        lambda: replay(p, change(e, baseline=unrelated), baseline_digest=unrelated.sample_digest),
    )
    for key in ("trial", "live"):
        parity = change(p.parity, **{key: change(getattr(p.parity, key), observer="other")})
        check_error(
            "parity_binding_mismatch",
            "parity." + key,
            lambda parity=parity: change(p, parity=parity),
        )
    for leaf in ("trial.case_key", "group_id"):

        def overlap(r, i, leaf=leaf):
            if leaf == "group_id":
                return change(r, group_id=f"cal-{i}", unit_id=f"cal-{i}")
            return change(r, trial=change(r.trial, case_key=f"cal-{i}"))

        base = repurpose(
            panel("incumbent", [0, 1], prefix="base", cohort="development", row_change=overlap),
            "baseline",
        )
        check_error(
            "partition_overlap",
            "reference.rows[0]." + leaf,
            lambda base=base: replay(
                p, change(e, baseline=base), baseline_digest=base.sample_digest
            ),
        )
    revisions = dict(
        source_namespace="live-resource",
        mapping_revision=t.OTHER,
        dependency_revision=t.OTHER,
        observer_revision=t.OTHER,
        dataset_revision=t.OTHER,
    )
    base = repurpose(
        panel(
            "previous", [0, 1], prefix="base", scope="live", modify=lambda c: change(c, **revisions)
        ),
        "baseline",
    )
    p, e = qualification(baseline=base)
    binding = change(p.parity.live, **revisions)
    for term in revisions:
        bad = change(binding, **{term: getattr(p.parity.live, term)})
        check_error(
            "capture_mismatch",
            "baseline.manifest.context." + term,
            lambda bad=bad: replay(p, e, parity=change(p.parity, live=bad)),
        )
    p = change(p, parity=change(p.parity, live=binding))
    e = change(e, plan_digest=p.digest, admission=change(e.admission, plan_digest=p.digest))
    result = ev.qualify_metric(p, e)
    assert result.result == "qualified"
    q = result.commitment(p, e)
    _, wire = fixture()
    check_gate(ev.compare_metrics(*documents(wire.samples, q=q)).gain, "pass", "threshold_met")
    for term in revisions:
        items = list(wire.samples)
        for i, role in enumerate(("incumbent", "candidate", "seed")):
            items[i * 2] = panel(
                role,
                [int(i == 1)] * 10,
                modify=lambda ctx, term=term: change(ctx, **{term: revisions[term]}),
            )
        check_error(
            "capture_mismatch",
            "arms[0].objective.context." + term,
            lambda items=items: documents(items, q=q),
        )


def test_fixed_mix_baseline_separates_support_from_traffic():
    from fractions import Fraction as F

    from test_metric_exact import oracle

    modify = stratify("0.5", "0.5")
    for nx, ny in [(99, 1), (1, 99), (100, 0)]:
        base = repurpose(
            panel(
                "incumbent",
                [1] * nx + [0] * ny,
                prefix="base",
                cohort="development",
                modify=modify,
                cells="x" * nx + "y" * ny,
            ),
            "baseline",
        )
        p, e = qualification(
            20, baseline=base, modify=modify, cells="xy" * 10, risks={"x": "0.025", "y": "0.025"}
        )
        r = ev.qualify_metric(p, e)
        assert F(r.pooled_baseline.decimal) == F(nx, 100)
        if ny:
            assert r.baseline.decimal == "0.5"
            a, b = oracle(nx, nx, F(1, 80)), oracle(0, ny, F(1, 80))
            interval(r.baseline_level.interval, F(1, 2), (a[0] + b[0]) / 2, (a[1] + b[1]) / 2, 100)
        else:
            assert r.baseline is r.baseline_level.interval is None
            assert "missing_stratum" not in r.reasons
            check_gate(r.baseline_level, "abstained", "missing_stratum")


def test_replay_documents_and_audit_public_outputs():
    import json
    from decimal import localcontext

    import pytest

    p, e = qualification(2)
    q = ev.qualify_metric(p, e)
    plan, wire = fixture()
    comp = ev.compare_metrics(plan, wire)
    for root in (p, e, e.admission, e.panel, plan, wire, wire.admission, q, comp):
        data = root.to_json()
        assert type(root).model_validate_json(data).to_json() == data
        with pytest.raises(ev.MetricEvidenceError, match="invalid_json"):
            type(root).model_validate_json(b'{"schema_version":1,' + data[1:])
        if hasattr(root, "method"):
            check_error(
                "invalid_choice",
                "method",
                lambda root=root, data=data: type(root).model_validate_json(
                    data.replace(b"exact_binary_v1", b"other")
                ),
            )

    def audit(node):
        if isinstance(node, dict):
            assert not {
                "approval",
                "approved",
                "promotion",
                "promote",
                "eligible",
                "eligibility",
                "roster",
                "samples",
                "unit_id",
                "case_key",
                "grade_id",
            }.intersection(node)
            if "kind" in node or "status" in node or "method" in node:
                assert node["provenance"] == "local_unverified"
            for value in node.values():
                audit(value)
        if isinstance(node, list):
            for item in node:
                audit(item)

    for result in (q, comp):
        audit(json.loads(result.to_json()))
    with localcontext() as context:
        context.prec = 2
        for flag in context.traps:
            context.traps[flag] = True
        assert (
            ev.compare_metrics(
                plan, wire.model_copy(update={"samples": wire.samples[::-1]})
            ).to_json()
            == comp.to_json()
        )
        assert ev.qualify_metric(p, e).to_json() == q.to_json()


def test_closed_binding_table_covers_each_stage_pair_and_input_field():
    from itertools import combinations
    from typing import get_args

    from cayu.evals import metric_binding as binding

    roles = {
        "baseline": ("objective", "baseline", "baseline", "baseline"),
        "reference": ("objective", "panel", "panel", "qualification"),
        "stronger": ("objective", "panel", "panel", "qualification"),
        "objective": ("objective", "trial", "sealed", "comparison"),
        "guard": ("guard", "trial", "sealed", "comparison"),
        "previous": ("objective", "live", "previous", "comparison"),
        "new": ("objective", "live", "new", "comparison"),
    }
    assert set(get_args(binding._Role)) == roles.keys()
    assert roles == binding._ROLES
    for stage in (
        ("baseline", "reference", "stronger"),
        ("objective", "guard") * 3,
        ("previous", "new"),
    ):
        for a, b in combinations(stage, 2):
            pair = tuple(sorted([roles[a][2], roles[b][2]]))
            assert pair in binding._RELATIONS
    assert binding._RELATIONS == {
        ("baseline", "panel"): "disjoint",
        ("panel", "panel"): "profiles",
        ("sealed", "sealed"): "",
        ("new", "previous"): "windows",
    }
    # Independent policy inventory. A new field requires an explicit group or local rule.
    groups = {
        "measurement": {
            "MetricDesignContext": "definition fields scorer_revision judgment_revision reducer_revision",
            "CustomMetric": "id meaning unit currency direction domain population reducer source",
            "MetricContext": "definition fields scorer_revision judgment_revision reducer_revision",
            "MetricBuiltin": "id currency boundary_revision price_revision verifier_revision",
            "MetricNamedCheck": "binding revision reference_revision eval_target trial_observer live_observer evidence_fields kind check",
            "MetricHostScorer": "binding revision reference_revision eval_target trial_observer live_observer evidence_fields kind scorer",
            "MetricConnection": "binding revision reference_revision eval_target trial_observer live_observer evidence_fields kind check connection resource observed_field event_id",
            "MetricDomain": "min max",
            "MetricCount": "kind contribution population_id exposure_revision exposure",
            "MetricMean": "kind contribution",
            "MetricRatio": "kind basis numerator denominator",
            "MetricPopulation": "eligible unit_id completion failure",
        },
        "owner": {"MetricSubject": "organization agent", "MetricProfile": "organization agent"},
        "adapter": {
            "MetricContext": "observer observer_revision source_namespace mapping_revision dependency_revision dataset_revision",
            "MetricDesignContext": "observer observer_revision source_namespace mapping_revision dependency_revision dataset_revision",
            "MetricAdapter": "observer observer_revision source_namespace mapping_revision dependency_revision dataset_revision",
            "MetricParity": "fixture trial live",
        },
        "decision": {
            "CustomMetric": "target minimum_gain decision",
            "MetricProtocol": "decision direction correctness_direction target minimum_gain cell_risk places work_limit mode repeats min_agreement max_disagreement expected_gain required_gain cap checks",
            "MetricSpend": "amount currency",
            "MetricDecision": "independent_unit strata risk power max_correctness_loss max_spend stratum_field missing_evidence",
            "MetricStratum": "id weight",
        },
        "execution": {
            "MetricProfile": "release artifact role",
            "MetricDesignContext": "subject scope",
            "MetricArmDesign": "objective correctness",
            "MetricSubject": "release artifact role store_generation",
            "MetricContext": "subject scope",
            "MetricScope": "kind serving_scope start end materialization cohort cohort_revision",
            "MetricTrial": "scheduled_id arm",
            "MetricArm": "objective correctness",
            "MetricManifest": "purpose context roster",
            "MetricRoster": "context rows fingerprint",
        },
        "intake": {
            "MetricTrialPosition": "case_key repeat conditions unit_id group_id stratum",
            "MetricTrial": "case_key repeat conditions",
            "MetricIntake": "unit_id group_id stratum trial",
        },
        "links": {
            "CustomMetric": "baseline",
            "MetricSampleBaseline": "kind sample",
            "MetricWindowBaseline": "kind release start end",
            "MetricComparisonAdmission": "schema_version kind plan_digest frozen_at arms",
            "MetricQualificationAdmission": "schema_version kind plan_digest frozen_at reference stronger",
            "MetricComparisonPlan": "prepared_at positions previous_sample_digest pilot_closed_at schema_version kind method qualification qualification_digest arms seed_subject previous_target pilot_digest excluded_cases excluded_groups excluded_units excluded_events live_assignment",
            "MetricComparisonEvidence": "schema_version kind plan_digest samples checks admission completed_at",
            "MetricQualificationCommitment": "as_of intended protocol parity result source_digest cases groups units events",
            "MetricQualificationPlan": "schema_version kind method protocol baseline_digest reference stronger label_policy_digest positions intended parity prepared_at reviewer_choice blind_commitment split_commitment reference_reuse prices",
            "MetricQualificationEvidence": "schema_version kind plan_digest baseline reference stronger admission completed_at labels grades panel split_proof trial_parity live_parity extra_spend",
            "MetricRepeatGrade": "grade_id repeat_index grade",
            "MetricLabel": "evidence_digest labeled_at label",
            "MetricBlindAssignment": "case_key reference_first reference_alias stronger_alias challenge",
            "MetricPanel": "schema_version kind assignments search_cases protected_cases",
        },
        "local": {
            "MetricContext": "grant_revision",
            "CustomMetric": "display_name",
            "MetricIntake": "work_id intake_at proof",
            "MetricManifest": "sample_id closure closed_at cursor spend",
            "MetricClosure": "population_id exposure_revision count roster_digest proof",
            "MetricCharges": "currency workload grading observation",
            "MetricSample": "schema_version kind manifest contributions sample_digest",
            "MetricContribution": "schema_version kind evidence scorer_revision judgment_revision unit currency result score_digest",
            "MetricEvidence": "schema_version kind capture_terms capture_revision intake_revision work_id unit_id deduplication_key source_event_id occurred_at provenance state view outcome evidence_digest",
            "_CaptureTerms": "definition fields observer observer_revision mapping_revision dependency_revision dataset_revision",
            "MetricAttempt": "id cost_micros currency elapsed_ms",
            "MetricRequest": "id mandatory simulated waiting_ms",
            "MetricOutcome": "verdict review attempts requests",
            "MetricUnavailable": "kind reason",
            "MetricVerified": "kind",
            "MetricRatioScore": "kind numerator denominator",
            "MetricAmount": "name value",
            "MetricScalar": "kind contribution",
        },
    }
    classified = [
        (model, k)
        for tables in groups.values()
        for model, names in tables.items()
        for k in names.split()
    ]
    assert len(classified) == len(set(classified))
    # Walk every occurrence, including inherited fields, unions and collections.
    from pydantic import BaseModel

    actual = set()

    def visit(typ, path):
        if isinstance(typ, type) and issubclass(typ, BaseModel):
            for field, info in typ.model_fields.items():
                member = typ.__name__.removesuffix("V1"), field
                assert member in classified, (*path, member)
                actual.add(member)
                visit(info.annotation, (*path, member))
        else:
            for arg in get_args(typ):
                visit(arg, path)

    for root in (
        ev.MetricQualificationPlanV1,
        ev.MetricQualificationEvidenceV1,
        ev.MetricComparisonPlanV1,
        ev.MetricComparisonEvidenceV1,
    ):
        visit(root, ())
    assert set(binding._SAMPLE) == set(ev.MetricContextV1.model_fields) - {"grant_revision"}
    assert set(binding._ROW) == set(ev.MetricIntakeV1.model_fields)
    assert set(binding._PROFILE) == set(ev.MetricSubjectV1.model_fields) - {"store_generation"}
    assert set(binding._DESIGN) == set(ev.MetricContextV1.model_fields) - {
        "grant_revision",
        "subject",
    }
    assert set(binding._SEED) == set(ev.MetricSubjectV1.model_fields) - {"role", "store_generation"}
    assert set(binding._ASSIGNMENT) == {"independent_unit", "stratum_field"}
    assert set(classified) == actual
    assert set(binding._OWNER) == set(groups["owner"]["MetricSubject"].split())
    assert set(binding._CAPTURE) == set(groups["adapter"]["MetricContext"].split())
    assert set(binding._MEASUREMENT) == {
        "measurement_fingerprint",
        "input_schema_revision",
        "scorer_revision",
        "judgment_revision",
        "reducer_revision",
    }


def test_analysis_schema_faults_name_the_term_and_explain_the_fix():
    p, e = qualification(1)
    plan, wire = documents([panel(role, [0], correct=True) for role in ("incumbent", "candidate")])
    for obj in (
        p,
        e,
        e.panel,
        e.panel.assignments[0],
        e.grades[0],
        e.labels[0],
        p.positions[0],
        p.reference.subject,
        e.admission,
        wire.admission,
        wire.admission.arms[0],
        p.protocol,
        p.parity,
        p.parity.live,
        p.reference,
        plan,
        wire,
        plan.qualification,
        plan.arms[0],
    ):
        raw = obj.model_dump()
        for name, field in type(obj).model_fields.items():
            if field.is_required():
                missing = raw.copy()
                del missing[name]
                check_error(
                    "field_required",
                    name,
                    lambda obj=obj, missing=missing: type(obj).model_validate(missing),
                )
            for fault in (3.25, None):
                if fault is None and type(None) in getattr(field.annotation, "__args__", ()):
                    continue
                with pytest.raises(ev.MetricEvidenceError) as err:
                    type(obj).model_validate(raw | {name: fault})
                assert err.value.field == name and err.value.fix and err.value.message


def test_binding_groups_at_every_role():
    from dataclasses import replace

    from cayu.evals.metric_binding import _Binder, _Slot

    p, e = qualification(2)
    trial, trial_wire = documents(
        [
            panel(role, [0, 1], correct=guard)
            for role in ("incumbent", "candidate", "seed")
            for guard in (False, True)
        ]
    )
    live, live_wire = documents(
        [panel(role, [0, 1], prefix=role, scope="live") for role in ("old", "new")]
    )
    stages = [
        (p, [_Slot("baseline", "baseline.manifest", roster(e.baseline)), *e.admission.slots()]),
        (trial.qualification, trial._bind(trial_wire.admission).slots),
        (live.qualification, live._bind(live_wire.admission).slots),
    ]
    for frozen, slots in stages:

        def bind(items, frozen=frozen):
            return _Binder(frozen.intended, frozen.parity, frozen.protocol, items)

        bind(slots)
        for i, slot in enumerate(slots):
            ctx = slot.roster.context
            for field in (
                "organization",
                "agent",
                "scorer_revision",
                "judgment_revision",
                "reducer_revision",
                "source_namespace",
                "observer_revision",
                "mapping_revision",
                "dependency_revision",
                "dataset_revision",
                "grant_revision",
            ):
                owner = field in ("organization", "agent")
                val = (
                    "different"
                    if field in ("organization", "agent", "source_namespace")
                    else t.OTHER
                )
                obj = ctx.subject if owner else ctx
                other = change(obj, **{field: val})
                for fault in ("missing", "wrong", "null"):
                    raw = obj.model_dump()
                    if fault == "missing":
                        del raw[field]
                    else:
                        raw[field] = None if fault == "null" else {}
                    check_error(
                        "field_required" if fault == "missing" else "text_required",
                        field,
                        lambda obj=obj, raw=raw: type(obj).model_validate(raw),
                    )
                moved = change(ctx, subject=other) if owner else other
                items = slots.copy()
                items[i] = replace(slot, roster=ev.MetricRosterV1.freeze(moved, slot.roster.rows))
                if field == "grant_revision":
                    bind(items)
                    continue
                if owner:
                    code = "owner_mismatch"
                elif field in ("scorer_revision", "judgment_revision", "reducer_revision"):
                    code = "measurement_mismatch"
                else:
                    code = "capture_mismatch"
                # The first guard establishes its endpoint's value. The second detects drift.
                witness = slots[3] if not owner and slot.role == "guard" and slot.arm == 0 else slot
                path = witness.path + ".context." + ("subject." if owner else "") + field
                check_error(code, path, lambda bind=bind, items=items: bind(items))


def test_guide_has_an_action_for_each_replay_finding():
    from pathlib import Path

    from cayu.evals import metric_evidence

    guide = (Path(__file__).parents[2] / "docs/evals.md").read_text(encoding="utf-8")
    remedy = metric_evidence._REFUSALS["purpose_mismatch"][1]
    assert f"| `purpose_mismatch` | {remedy} [Sample purposes](#sample-purposes) |" in guide
    for code, (_, fix) in metric_evidence._REFUSALS.items():
        if code in (
            "arm_mismatch",
            "admission_order",
            "future_input",
            "position_mismatch",
            "pilot_commitment",
            "late_plan",
            "label_set_mismatch",
            "invalid_gain",
            "binary_scale",
            "count_scale",
            "correctness_scale",
            "incomplete_exclusions",
            "unsupported_qualification",
            "shared_group",
            "shared_unit",
            "protocol_mismatch",
            "schedule_mismatch",
        ):
            assert f"| `{code}` | {fix} |" in guide
    for code in [
        "level_estimated",
        "threshold_met",
        "threshold_missed",
        "threshold_overlap",
        "no_target",
        "missing_grades",
        "missing_check",
        "floor",
        "control",
        "budget",
        "missing_stratum",
        "grouped_method_required",
        "calculation_budget",
        "baseline_unavailable",
        "no_challenge",
        "parity_mismatch",
        "missing_repeat",
        "deterministic_replay",
        "quality",
        "agreement",
        "disagreement",
        "qualification_budget",
        "ambiguous_origin",
        "source_identity",
        "independent_capture",
        "panel_isolation",
        "blind_order",
        "external_grade_reuse",
        "precommitment",
        "pilot_precedence",
        "live_admission_record",
        "missing_label",
        "unknown_coverage",
        "outside_metric_domain",
    ]:
        assert f"`{code}`" in guide


def test_guide_work_limits_and_count_example():
    import re
    from fractions import Fraction
    from math import isqrt
    from pathlib import Path

    import test_metric_timeline as h

    guide = " ".join(
        (Path(__file__).parents[2] / "docs/evals.md").read_text(encoding="utf-8").split()
    )
    cap = ev.MetricProtocolV1.model_json_schema()["properties"]["work_limit"]["maximum"]
    assert f"places \N{MULTIPLICATION SIGN} Σ(nᵢ²) ≤ work_limit ≤ {cap:,}" in guide
    for places in (12, 1):
        groups = isqrt(cap // places)
        assert f"| {places} | {groups:,} | {groups + 1:,} |" in guide

    example = re.search(
        r"For (\d+) independent pairs at exposure (\d+), set `expected_gain = (\d+)` "
        r"and `required_gain = (\d+)` hits",
        guide,
    )
    assert example
    pairs, exposure, expected, required = example.groups()
    assert (pairs, exposure, expected, required) == ("10", "10", "8", "2")
    plan, evidence = h.history(int(pairs), kind="count", expected=expected, required=required)
    result = ev.qualify_metric(plan, evidence)
    assert (result.result, result.quality.status) == ("qualified", "pass")
    interval = result.quality.interval
    risk = 100 * Fraction(plan.protocol.decision.risk)
    assert (
        f"At {risk}% risk in one stratum with {plan.protocol.places} decimal places, "
        f"{pairs} wins give [{interval.lower.decimal}, {interval.upper.decimal}] hits"
    ) in guide
    strict = change(plan.protocol, required_gain="5")
    other = ev.qualify_metric(*h.cite(plan, evidence, protocol=strict))
    assert (other.result, other.quality.status) == ("diagnostic_only", "inconclusive")
    assert f"Requiring {strict.required_gain} hits leaves quality {other.quality.status}" in guide


def test_both_outputs_must_match_their_own_label():
    from fractions import Fraction as F

    from test_metric_exact import oracle

    p, e = qualification()
    for arm in (e.reference, e.stronger):
        wrong = {g.evidence.evidence_digest for g in arm.contributions[:3]}
        labels = [
            change(lab, label=not lab.label) if lab.evidence_digest in wrong else lab
            for lab in e.labels
        ]
        r = ev.qualify_metric(p, change(e, labels=labels))
        interval(r.agreement.interval, F(7, 10), *oracle(7, 10, F(1, 40)), 10)
        assert (r.result, r.reasons) == ("diagnostic_only", ("agreement",))


def test_baseline_value_requires_complete_coverage():
    p, e = qualification()
    s = e.baseline
    for n in (9, 0, 10):
        base = ev.MetricSampleV1.create(s.manifest, s.contributions[:n])
        r = replay(p, change(e, baseline=base), baseline_digest=base.sample_digest)
        if n < 10:
            assert r.pooled_baseline is r.baseline is r.baseline_level.interval is None
        else:
            assert r.pooled_baseline.decimal == "0"
        assert r.baseline_status == ("measured" if n == 10 else "incomplete")
        assert r.baseline_coverage.decimal == {0: "0", 9: "0.9", 10: "1"}[n]


def test_thresholds_and_intervals_name_units():
    import test_metric_timeline as h

    for kind, unit in [("count", "hits, of exposure 10"), ("binary_per_unit", "fraction")]:
        p, e = h.history(10, kind=kind)
        r = ev.qualify_metric(p, e)
        assert (
            r.protocol.gain_unit
            == r.quality.interval.unit
            == r.baseline_level.interval.unit
            == unit
        )
        assert r.agreement.interval.unit == "fraction"


def test_analysis_names_do_not_change_original_diagnostics():
    for root in (ev.MetricSampleV1, ev.MetricContextV1, ev.MetricAggregateV1, ev.MetricEvidenceV1):
        for k in (
            "checks",
            "protocol",
            "baseline_status",
            "excluded_units",
            "excluded_events",
            "events",
            "positions",
            "cell_risk",
        ):
            for value, code in [("0.5", "invalid_number"), ('"\\u0000"', "invalid_text")]:
                payload = '{"' + k + '":' + value + "}"
                check_error(
                    code, "$", lambda root=root, payload=payload: root.model_validate_json(payload)
                )
    check_error(
        "invalid_number",
        "checks",
        lambda: ev.MetricComparisonEvidenceV1.model_validate_json('{"checks":{"private":0.5}}'),
    )


def test_missing_labels_and_grades_count_distinct_cases():
    p, e = qualification(4)
    absent = {
        g.evidence.evidence_digest
        for sample in (e.stronger, e.reference)
        for g in sample.contributions
        if g.evidence.unit_id in ("cal-1", "cal-2")
    }
    missing = regrade(e, [0, 1], missing=True)
    missing = change(missing, labels=[x for x in missing.labels if x.evidence_digest not in absent])
    r = ev.qualify_metric(p, missing)
    assert r.missing_cases == 3
    for gate in (r.disagreement, r.agreement):
        check_gate(gate, "blocked", "missing_label")
        assert gate.interval is None
    assert r.within_output_variance is r.between_case_variance is None
    for arm in ("reference", "stronger"):
        sample = getattr(e, arm)
        unknown = ev.MetricSampleV1.create(
            change(sample.manifest, closure=None), sample.contributions
        )
        r = ev.qualify_metric(p, change(e, **{arm: unknown}))
        assert r.result == "diagnostic_only"
        for gate in (r.quality, r.agreement, r.disagreement):
            check_gate(gate, "blocked", "unknown_coverage")
            assert gate.interval is None
        assert r.within_output_variance is r.between_case_variance is None


def test_stratified_reliability_uses_each_label_against_repeat_zero():
    from fractions import Fraction as F
    from statistics import variance

    from test_metric_exact import oracle
    from test_metric_timeline import cite

    cells = "xxyyyyy"
    modify = stratify("0.7", "0.3")
    base = repurpose(
        panel(
            "incumbent", [1] * 7, cohort="development", prefix="base", modify=modify, cells=cells
        ),
        "baseline",
    )
    p, e = qualification(
        7,
        mode="stochastic",
        baseline=base,
        modify=modify,
        cells=cells,
        risks={"x": "0.03", "y": "0.02"},
    )
    # Two cases have a wrong label on exactly one output, one on both.
    wrong = ({0, 3}, {0, 4})
    changed = ({0, 1}, {1, 6})
    series = [[] for _ in cells]
    labels = []
    repeats = []
    for i, s in enumerate((e.reference, e.stronger)):
        ctx = s.manifest.context
        for g in s.contributions:
            row = next(r for r in s.manifest.roster if r.unit_id == g.evidence.unit_id)
            j = int(row.unit_id.split("-")[1])
            labels.append(
                dict(
                    evidence_digest=g.evidence.evidence_digest,
                    labeled_at=t.END,
                    label=bool(i) ^ (j in wrong[i]),
                )
            )
            values = [i, i, 1 - i if j in changed[i] else i]
            series[j].append(values)
            for k, x in enumerate(values):
                grade = (
                    g
                    if x == i
                    else t.grade(
                        ctx,
                        row,
                        x,
                        view=g.evidence.view,
                        source_event_id=g.evidence.source_event_id,
                    )
                )
                # Reverse the order of repeat IDs relative to the index.
                repeats.append(dict(grade_id=f"index-{2 - k}-{j}-{i}", repeat_index=k, grade=grade))
    plan, wire = cite(
        p,
        change(e, labels=labels, grades=repeats),
        protocol=change(p.protocol, repeats=3, min_agreement="0.9", max_disagreement="0.05"),
    )
    r = ev.qualify_metric(plan, wire)
    for gate, hits, reason in [
        (r.agreement, (1, 3), "threshold_overlap"),
        (r.disagreement, (2, 1), "threshold_missed"),
    ]:
        x, y = hits
        low, high = oracle(x, 2, F(3, 200))
        a, b = oracle(y, 5, F(1, 100))
        interval(
            gate.interval,
            (7 * F(x, 2) + 3 * F(y, 5)) / 10,
            (7 * low + 3 * a) / 10,
            (7 * high + 3 * b) / 10,
            7,
        )
        check_gate(gate, "fail" if reason == "threshold_missed" else "inconclusive", reason)
    assert r.missing_cases == 0
    assert (
        r.within_output_variance._fraction
        == sum(variance([F(v) for v in row]) for case in series for row in case) / 14
    )
    assert r.between_case_variance._fraction == variance([F(sum(a + b), 6) for a, b in series])
    assert set(r.reasons) >= {"agreement", "disagreement"}


def test_one_case_has_no_sample_variance_between_cases():
    result = ev.qualify_metric(*qualification(1))
    assert result.between_case_variance is None
    assert result.within_output_variance.decimal == "0"
    assert result.missing_cases == 0


def test_one_changed_repeat_in_one_stratum_fails_deterministic_grading():
    cells = "xxyy"
    modify = stratify("0.5", "0.5")
    base = repurpose(
        panel(
            "incumbent", [1] * 4, cohort="development", prefix="base", modify=modify, cells=cells
        ),
        "baseline",
    )
    p, e = qualification(
        4, baseline=base, modify=modify, cells=cells, risks={"x": "0.025", "y": "0.025"}
    )
    grades = list(e.grades)
    index = next(i for i, r in enumerate(grades) if r.repeat_index == 1)
    changed = grades[index]
    row = next(
        r for r in e.reference.manifest.roster if r.unit_id == changed.grade.evidence.unit_id
    )
    other = t.grade(
        e.reference.manifest.context,
        row,
        1,
        view=changed.grade.evidence.view,
        source_event_id=changed.grade.evidence.source_event_id,
    )
    grades[index] = change(changed, grade=other)
    report = ev.qualify_metric(p, change(e, grades=grades))
    check_gate(report.disagreement, "fail", "deterministic_replay")


def test_live_baseline_receipt_cannot_back_a_trial_candidate():
    base = repurpose(
        panel("incumbent", [0] * 10, scope="live", prefix="base", correct=True), "baseline"
    )
    p, e = qualification(correct=True, baseline=base)
    proof = ev.qualify_metric(p, e).commitment(p, e)
    receipt = base.contributions[0].evidence.outcome.attempts[0].id
    old = panel("incumbent", [0] * 10, correct=True)
    new = panel("candidate", [1] * 10, correct=True, receipt=receipt)
    check_error(
        "evidence_conflict",
        "samples[1].contributions[0].evidence.outcome",
        lambda: ev.compare_metrics(*documents([old, new], q=proof)),
    )

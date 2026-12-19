"""Public replay witnesses. Each changes one relation in otherwise valid documents."""

from itertools import product

import test_metric_comparison as c
import test_metric_evidence as t
import test_metric_qualification as q
from test_metric_comparison import change, check_error, check_gate, documents, panel

from cayu import evals as ev


def declared(ctx, **changes):
    return change(ctx, definition=change(ctx.definition, **changes))


def test_active_baseline_and_historical_freedom():
    win = dict(kind="release_window", release="baseline", start=t.START, end=t.END)
    named = dict(kind="sample", sample="source")
    for original, other in [
        (named, win),
        (named, named | dict(sample="changed")),
        (win, win | dict(release="changed")),
        (win, win | dict(start="2025-12-31T00:00:00Z")),
        (win, win | dict(end=t.CLOSE)),
    ]:

        def with_baseline(ctx, other=other):
            return declared(ctx, baseline=other)

        for trial in (False, True):
            if trial:
                samples = [
                    s
                    for role in ("incumbent", "candidate")
                    for s in (
                        panel(role, [0], modify=with_baseline),
                        panel(role, [1], correct=True),
                    )
                ]
            else:
                samples = [
                    panel(role, [0], prefix=role, scope="live", modify=with_baseline)
                    for role in ("old", "new")
                ]
            frozen = c.commitment(declared(samples[0].manifest.context, baseline=original))
            check_error(
                "baseline_mismatch",
                "arms[1].objective.context.definition.baseline",
                lambda samples=samples, frozen=frozen: documents(samples, q=frozen),
            )
            documents(samples)


def test_assignment_applies_to_otherwise_compatible_history():
    p, e = q.qualification(2)
    for key in ("independent_unit", "stratum_field"):
        ctx = p.intended
        intended = declared(ctx, decision=change(ctx.definition.decision, **{key: "proposal"}))
        check_error(
            "protocol_mismatch",
            "reference.context.definition.decision." + key,
            lambda intended=intended: change(p, intended=intended, protocol=c.protocol(intended)),
        )
        for field in ("reference", "stronger", "baseline"):
            s = getattr(e, field)
            ctx = s.manifest.context
            moved = declared(ctx, decision=change(ctx.definition.decision, **{key: "proposal"}))
            if field == "baseline":
                # Rebuild the sample with matching observed assignment fields.
                def assign(r, i, key=key):
                    return change(r, group_id="private-answer") if key == "independent_unit" else r

                base = q.repurpose(
                    panel(
                        "incumbent",
                        [0, 1],
                        prefix="base",
                        cohort="development",
                        modify=lambda _, moved=moved: moved,
                        row_change=assign,
                        proposal="all" if key == "stratum_field" else "private-answer",
                    ),
                    "baseline",
                )
                check_error(
                    "protocol_mismatch",
                    "baseline.manifest.context.definition.decision." + key,
                    lambda base=base: q.replay(
                        p, change(e, baseline=base), baseline_digest=base.sample_digest
                    ),
                )
            else:
                r = ev.MetricDesignContextV1.from_context(moved)
                check_error(
                    "protocol_mismatch",
                    field + ".context.definition.decision." + key,
                    lambda field=field, r=r: change(p, **{field: r}),
                )


def test_live_groups_reserved_at_both_boundaries():
    def make(prefix):
        return q.qualification(
            baseline=q.repurpose(panel("old", [0, 1], scope="live", prefix=prefix), "baseline")
        )

    check_error(
        "partition_overlap", "reference.rows[0].group_id", lambda: ev.qualify_metric(*make("cal"))
    )
    p, e = make("test")
    proof = ev.qualify_metric(p, e).commitment(p, e)
    assert set(proof.cases) == {f"cal-{i}" for i in range(10)}
    assert set(proof.groups) == set(proof.cases) | {"test-0", "test-1"}
    _, wire = c.fixture()
    check_error(
        "partition_overlap",
        "positions[0].group_id",
        lambda: documents(wire.samples, q=proof),
    )


def test_single_blind_case_is_never_ten_independent_cases():
    for repeated in (False, True):

        def same(r, i, repeated=repeated):
            return change(
                r,
                trial=change(
                    r.trial,
                    case_key="cal-0",
                    repeat=i if repeated else 0,
                    scheduled_id=f"run-{i}" if repeated else "run",
                ),
            )

        p, e = q.qualification(row_change=same)
        r = ev.qualify_metric(p, e)
        assert r.result == "diagnostic_only"
        for gate in (r.quality, r.agreement, r.disagreement):
            check_gate(gate, "abstained", "grouped_method_required")


def test_missing_count_domain_and_boundaries():
    for n, hits in [(20, 19), (5, 0), (5, 4)]:

        def limited(ctx):
            return declared(
                ctx,
                target=1,
                decision=change(ctx.definition.decision, missing_evidence="worst_case"),
            )

        for side, direction in [(1, c.MAX)] if n == 20 else product((0, 1), (c.MIN, c.MAX)):
            outcomes = []
            for fill in (0, 1, None):
                arms = []
                for i, role in enumerate(("incumbent", "candidate")):
                    values = [1] * hits + [0] * (n - 1 - hits) + [fill] if i == side else [0] * n
                    arms.extend(
                        [
                            panel(role, values, kind="count", direction=direction, modify=limited),
                            panel(role, [1] * n, correct=True),
                        ]
                    )
                r = ev.compare_metrics(*documents(arms))
                outcomes.append((r.gain, r.targets[side]))
            for a, b, partial in zip(*outcomes, strict=True):
                if a.status != b.status or a.status == "inconclusive":
                    check_gate(partial, "blocked", "missing_grades")
                else:
                    check_gate(partial, a.status, a.reason)
                    assert partial.interval.estimate is None


def test_previous_correctness_target_and_current_target_are_independent():
    for live in (False, True):
        samples = (
            [
                panel(role, [1] * 3, scope="live", prefix=role, correct=True)
                for role in ("old", "new")
            ]
            if live
            else [panel(role, [1] * 3, correct=True) for role in ("incumbent", "candidate")]
        )
        pairs = []
        for old, new in product((None, "0", "0.2", "1"), repeat=2):
            plan, e = documents(samples, target=new)
            plan = change(plan, previous_target=old)
            r = ev.compare_metrics(
                plan,
                change(
                    e,
                    plan_digest=plan.digest,
                    admission=change(e.admission, plan_digest=plan.digest),
                ),
            )
            assert r.target_values == (old, new)
            for level, gate in zip((old, new), r.targets, strict=True):
                if level is None:
                    check_gate(gate, "abstained", "no_target")
                elif level == "1":
                    check_gate(gate, "inconclusive", "threshold_overlap")
                else:
                    check_gate(gate, "pass", "threshold_met")
            pairs.append(r.gain)
        assert all(g == pairs[0] for g in pairs)


def test_baseline_shape_affects_level_only():
    for scope in ("live", "trial"):
        base = panel(
            "incumbent",
            [0, 1],
            scope=scope,
            prefix="base",
            correct=True,
            grouped=scope == "trial",
            row_change=None if scope == "trial" else lambda r, i: change(r, group_id="one"),
        )
        p, e = q.qualification(correct=True, baseline=q.repurpose(base, "baseline"))
        result = ev.qualify_metric(p, e)
        assert (result.result, result.reasons) == ("qualified", ())
        for gate in (result.quality, result.agreement, result.disagreement):
            assert gate.status == "pass"
        assert result.baseline.decimal == result.pooled_baseline.decimal == "0.5"
        check_gate(result.baseline_level, "abstained", "grouped_method_required")


def rotated(s, **terms):
    m = s.manifest
    ctx = change(m.context, **(terms or {"grant_revision": t.OTHER}))
    manifest = change(
        m,
        context=ctx,
        closure=change(m.closure, roster_digest=ev.metric_intake_fingerprint(ctx, m.roster)),
    )
    return ev.MetricSampleV1.create(manifest, s.contributions)


def test_rotation_preserves_replay_but_never_replaces_pinned_samples():
    p, e = q.qualification()
    initial = ev.qualify_metric(p, e)
    for name in ("reference", "stronger"):
        other = ev.qualify_metric(p, change(e, **{name: rotated(getattr(e, name))}))
        assert other.proof_digest != initial.proof_digest
        assert other.result == initial.result == "qualified"
    check_error(
        "digest_mismatch",
        "baseline_digest",
        lambda: ev.qualify_metric(p, change(e, baseline=rotated(e.baseline))),
    )
    plan, wire = c.fixture()
    before = ev.compare_metrics(plan, wire)
    for i in range(len(wire.samples)):
        items = list(wire.samples)
        items[i] = rotated(items[i])
        after = ev.compare_metrics(plan, change(wire, samples=items))
        assert after.proof_digest != before.proof_digest
        assert after.model_dump(exclude={"proof_digest"}) == before.model_dump(
            exclude={"proof_digest"}
        )


def test_commitment_replays_instead_of_trusting_rewritten_proof():
    p, e = q.qualification(3)
    report = ev.qualify_metric(p, e)
    assert report.result == "diagnostic_only"
    proof = report.commitment(p, e)
    reserved = {f"{prefix}-{i}" for prefix in ("cal", "base") for i in range(3)}
    assert set(proof.cases) == set(proof.groups) == reserved
    edited = change(proof, result="qualified")
    forged = change(report, result="qualified", reasons=(), proof_digest=edited.proof_digest)
    check_error("digest_mismatch", "proof_digest", lambda: forged.commitment(p, e))


def test_protocol_boundaries_and_roster_integrity():
    p, e = c.two([0], [1])
    for code, key, value in [
        ("invalid_range", "repeats", 1),
        ("repeat_policy", "max_disagreement", "0.1"),
        ("invalid_gain", "expected_gain", "0.1"),
    ]:
        check_error(code, key, lambda key=key, value=value: change(p.protocol, **{key: value}))
    check_error("repeat_policy", "max_disagreement", lambda: change(p.protocol, mode="stochastic"))
    check_error(
        "digest_mismatch",
        "fingerprint",
        lambda: change(e.admission.arms[0].objective, fingerprint=t.OTHER),
    )
    frozen = change(p.qualification, protocol=change(p.protocol, correctness_direction=c.MIN))
    check_error(
        "protocol_mismatch",
        "protocol.correctness_direction",
        lambda: change(p, qualification=frozen, qualification_digest=frozen.proof_digest),
    )


def test_scope_roles_guards_and_arm_count():
    def trial(roles=("incumbent", "candidate"), **kw):
        return [panel(role, [1], correct=guard, **kw) for role in roles for guard in (False, True)]

    samples = trial()
    p, e = documents(samples)
    a, b = p.arms
    check_error(
        "role_mismatch",
        "arms[0].objective.context.subject.role",
        lambda: documents(trial(("candidate", "incumbent"))),
    )
    check_error(
        "cohort_mismatch",
        "arms[0].objective.context.scope.cohort",
        lambda: documents(trial(cohort="development")),
    )
    check_error("invalid_range", "arms", lambda: change(p, arms=[a]))
    check_error(
        "live_assignment_mismatch",
        "live_assignment",
        lambda: change(p, live_assignment=["one", "two"]),
    )
    check_error(
        "guard_metric",
        "arms[0].correctness",
        lambda: change(p, arms=[change(a, correctness=None), b]),
    )
    count = panel(
        "incumbent", [1, 0], kind="count", modify=lambda ctx: declared(ctx, id="custom.guard")
    )
    for guard in (a.objective, ev.MetricDesignContextV1.from_context(count.manifest.context)):
        check_error(
            "guard_metric",
            "arms[0].correctness.context.definition",
            lambda guard=guard: change(p, arms=[change(a, correctness=guard), b]),
        )
    for key, val in (("materialization", "different"), ("cohort_revision", t.OTHER)):
        moved = trial(
            ("candidate",),
            modify=lambda ctx, key=key, val=val: change(ctx, scope=change(ctx.scope, **{key: val})),
        )
        check_error(
            "scope_mismatch",
            "arms[1].objective.context.scope." + key,
            lambda moved=moved: documents([*samples[:2], *moved]),
        )
    old, new = [panel(role, [1], prefix=role, scope="live") for role in ("old", "new")]
    live, _ = documents([old, new])
    check_error("seed_mismatch", "seed_subject", lambda: change(live, seed_subject=p.seed_subject))
    check_error("invalid_range", "arms", lambda: change(live, arms=(*live.arms, live.arms[0])))
    check_error(
        "scope_mismatch",
        "arms[1].objective.context.scope.kind",
        lambda: change(p, arms=[a, live.arms[1]]),
    )
    check_error(
        "live_assignment_mismatch",
        "live_assignment",
        lambda: change(live, live_assignment=["old", "new"]),
    )
    other = panel(
        "new",
        [1],
        scope="live",
        prefix="new",
        modify=lambda ctx: change(ctx, scope=change(ctx.scope, serving_scope="other")),
    )
    check_error(
        "scope_mismatch",
        "arms[1].objective.context.scope.serving_scope",
        lambda: documents([old, other]),
    )
    check_error("protocol_mismatch", "previous_target", lambda: change(p, previous_target="1"))
    check_error(
        "sample_set_mismatch",
        "samples",
        lambda: ev.compare_metrics(p, change(e, samples=[*samples[:3], samples[1]])),
    )


def test_calibration_roles_revisions_and_currencies():
    p, e = q.qualification(2)
    check_error(
        "role_mismatch",
        "reference.context.subject.role",
        lambda: change(p, reference=p.stronger, stronger=p.reference),
    )

    def rosters(**kw):
        return [
            ev.MetricDesignContextV1.from_context(
                panel(role, [0, 1], prefix="cal", **kw).manifest.context
            )
            for role in ("incumbent", "candidate")
        ]

    for opts in (dict(cohort="development"), dict(scope="live")):
        ref, best = rosters(**opts)
        check_error(
            "cohort_mismatch",
            "reference.context.scope.cohort",
            lambda ref=ref, best=best: change(p, reference=ref, stronger=best),
        )
    check_error(
        "currency_mismatch",
        "prices.currency",
        lambda: change(p, prices=change(p.prices, currency="EUR")),
    )
    check_error(
        "currency_mismatch",
        "extra_spend.currency",
        lambda: ev.qualify_metric(p, change(e, extra_spend=change(e.extra_spend, currency="EUR"))),
    )

    def wrong(s):
        return ev.MetricSampleV1.create(
            change(s.manifest, spend=change(s.manifest.spend, currency="EUR")), s.contributions
        )

    check_error(
        "currency_mismatch",
        "samples[0].manifest.spend.currency",
        lambda: ev.qualify_metric(p, change(e, stronger=wrong(e.stronger))),
    )
    plan, wire = documents(
        [
            panel(role, [0], correct=guard)
            for role in ("incumbent", "candidate")
            for guard in (False, True)
        ]
    )
    check_error(
        "currency_mismatch",
        "samples[0].manifest.spend.currency",
        lambda: ev.compare_metrics(
            plan, change(wire, samples=(wrong(wire.samples[0]), *wire.samples[1:]))
        ),
    )
    source = dict(kind="release_window", release="wrong", start=t.START, end=t.END)
    check_error(
        "baseline_mismatch",
        "baseline.manifest.context",
        lambda: q.replay(p, e, intended=declared(p.intended, baseline=source)),
    )
    bad = change(e, plan_digest=t.OTHER)
    check_error(
        "digest_mismatch", "plan_digest", lambda: ev.qualify_metric(p, e).commitment(p, bad)
    )
    check_error(
        "purpose_mismatch", "baseline.manifest.purpose", lambda: replace_purpose(p, e, "baseline")
    )
    for role in ("reference", "stronger"):
        check_error(
            "purpose_mismatch",
            role + ".manifest.purpose",
            lambda role=role: replace_purpose(p, e, role),
        )
    ctx = change(p.intended, observer_revision=t.OTHER)
    check_error("capture_mismatch", "intended.observer_revision", lambda: change(p, intended=ctx))


def replace_purpose(p, e, role):
    item = q.repurpose(getattr(e, role), "measurement")
    return q.replay(
        p,
        change(e, **{role: item}),
        baseline_digest=item.sample_digest if role == "baseline" else p.baseline_digest,
    )


def test_sample_must_match_its_own_roster_on_every_other_field():
    plan, e = c.two([0, 1], [1, 1])
    ctx = e.samples[0].manifest.context
    for leaf, value in (
        ("work_id", "other"),
        ("proof", t.OTHER),
        ("intake_at", t.START),
        ("unit_id", "other"),
        ("group_id", "other"),
    ):
        item = panel(
            "incumbent",
            [0, 1],
            correct=True,
            row_change=lambda r, i, leaf=leaf, value=value: r if i else change(r, **{leaf: value}),
        )
        check_error(
            "roster_mismatch",
            "samples[0].manifest.roster[0]." + leaf,
            lambda item=item: ev.compare_metrics(plan, change(e, samples=(item, e.samples[1]))),
        )
    shorter = panel("incumbent", [0], correct=True)
    check_error(
        "roster_mismatch",
        "samples[0].manifest.roster",
        lambda: ev.compare_metrics(plan, change(e, samples=(shorter, e.samples[1]))),
    )
    shifted = panel(
        "incumbent", [0, 1], correct=True, modify=lambda _: change(ctx, observer_revision=t.OTHER)
    )
    check_error(
        "context_mismatch",
        "samples[0].manifest.context.observer_revision",
        lambda: ev.compare_metrics(plan, change(e, samples=(shifted, e.samples[1]))),
    )


def test_unavailable_baseline_and_check_outcomes():
    for proof, reason in [(True, "incomplete"), (False, "unknown_coverage")]:
        base = q.repurpose(
            panel("incumbent", [0, None], prefix="base", cohort="development", proof=proof),
            "baseline",
        )
        p, e = q.qualification(baseline=base)
        r = ev.qualify_metric(p, e)
        assert (r.result, r.reasons) == ("diagnostic_only", ("baseline_unavailable",))
        check_gate(r.baseline_level, "blocked", reason)
        assert r.baseline_level.message == (
            "Restore missing baseline grades or supply a complete baseline."
            if proof
            else "Supply independent closure evidence for the eligible roster."
        )
    p, e = q.qualification()
    r = ev.qualify_metric(p, e)
    assert (r.baseline_level.status, r.baseline_level.reason) == ("pass", "level_estimated")

    # A general ratio can leave its domain even though exact counts cannot.
    def general(ctx):
        return declared(ctx, reducer=change(ctx.definition.reducer, basis="general"))

    for values, reason in [
        ([], "no_eligible_work"),
        ([2, 2], "outside_metric_domain"),
        ([0], "zero_denominator"),
    ]:
        baseline = q.repurpose(
            panel("incumbent", values, prefix="base", cohort="development", modify=general),
            "baseline",
        )
        if reason == "zero_denominator":
            m = baseline.manifest
            baseline = ev.MetricSampleV1.create(m, [t.grade(m.context, m.roster[0], 0, 0)])
        p, e = q.qualification(2, baseline=baseline, modify=general)
        r = ev.qualify_metric(p, e)
        assert "baseline_unavailable" in r.reasons
        check_gate(r.baseline_level, "abstained", reason)
    keys = {kind: kind for kind in ("control", "floor")}
    p, e = c.two([1], [1], checks=keys)
    for value in (True, False):
        r = ev.compare_metrics(p, change(e, checks=dict.fromkeys(keys, value)))
        for i, key in enumerate(keys):
            check_gate(r.checks[i], "pass" if value else "fail", key)


def test_projected_members_and_pair_visits(monkeypatch):
    from collections import Counter
    from itertools import combinations

    from cayu.evals import metric_binding as policy

    p, e = q.qualification(2)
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
    panel_roles = [
        ("baseline", "baseline.manifest", 0, c.roster(e.baseline)),
        ("reference", "reference", 0, e.admission.reference),
        ("stronger", "stronger", 1, e.admission.stronger),
    ]
    trial_roles = [
        (role, f"arms[{i}].{field}", i, getattr(arm, field))
        for i, arm in enumerate(trial_wire.admission.arms)
        for role, field in [("objective", "objective"), ("guard", "correctness")]
    ]
    live_roles = [
        (role, f"arms[{i}].objective", i, live_wire.admission.arms[i].objective)
        for i, role in enumerate(("previous", "new"))
    ]
    pairs, groups, projections, visits = [], [], [], []

    class Relations(dict):
        def __getitem__(self, key):
            pairs.append(key)
            return super().__getitem__(key)

    one, match, start = policy._Binder._one, policy._match, policy._Binder.__init__

    def inspect_binding(self, intended, parity, protocol, slots, *args, **kwargs):
        pairs.clear()
        groups.clear()
        visits.clear()
        for slot in slots:
            if isinstance(slot.roster, ev.MetricRosterV1):
                visits.append((slot.role, slot.path, slot.arm, slot.roster.model_dump()))
        start(self, intended, parity, protocol, slots, *args, **kwargs)

    def visit(self, key, value, code, path):
        groups.append((key, path))
        one(self, key, value, code, path)

    def project(a, b, fields, code, path):
        projections.append((path, set(fields)))
        match(a, b, fields, code, path)

    claim = policy._Origins._claim
    claims = []

    def record_claim(self, key, owner, path, *, kind):
        claims.append((self, path, kind))
        claim(self, key, owner, path, kind=kind)

    monkeypatch.setattr(policy._Origins, "_claim", record_claim)
    monkeypatch.setattr(policy, "_RELATIONS", Relations(policy._RELATIONS))
    monkeypatch.setattr(policy._Binder, "__init__", inspect_binding)
    monkeypatch.setattr(policy._Binder, "_one", visit)
    monkeypatch.setattr(policy, "_match", project)

    for replay, plan, wire, roles, partitions in [
        (ev.qualify_metric, p, e, panel_roles, ["baseline", "panel", "panel"]),
        (ev.compare_metrics, trial, trial_wire, trial_roles, ["sealed"] * 6),
        (ev.compare_metrics, live, live_wire, live_roles, ["previous", "new"]),
    ]:
        projections.clear()
        claims.clear()
        replay(plan, wire)
        assert len({index for index, _, _ in claims}) == 1
        assert Counter((path, kind) for _, path, kind in claims) == Counter(
            (
                f"{path}.rows[{k}]"
                if kind == "unit"
                else f"{role if plan is p else f'samples[{j}]'}.contributions[{k}].evidence",
                kind,
            )
            for j, (role, path, _, r) in enumerate(roles)
            for k in range(len(r.rows))
            for kind in (
                ("unit", "event", "receipt")
                if r.context.definition.id == "correctness"
                else ("unit", "event")
            )
        )
        assert visits == [(role, path, i, r.model_dump()) for role, path, i, r in roles]
        assert Counter(pairs) == Counter(tuple(sorted(x)) for x in combinations(partitions, 2))
        expected = []
        for role, path, _, _r in roles:
            if role != "baseline":
                expected.extend(
                    [
                        (
                            path + ".context",
                            set(ev.MetricContextV1.model_fields) - {"subject", "grant_revision"},
                        ),
                        (
                            path + ".context.subject",
                            set(ev.MetricSubjectV1.model_fields) - {"store_generation"},
                        ),
                    ]
                )
        for j, (role, _path, _i, r) in enumerate(roles):
            prefix = role if plan is p else f"samples[{j}]"
            expected.append(
                (
                    prefix + ".manifest.context",
                    set(type(r.context).model_fields) - {"grant_revision"},
                )
            )
            for k, row in enumerate(r.rows):
                expected.append((f"{prefix}.manifest.roster[{k}]", set(type(row).model_fields)))
        assert projections == expected
        members = []
        for role, path, i, r in [("intended", "", 0, None), *roles]:
            ctx = r.context if r else (p.intended if plan is p else plan.qualification.intended)
            prefix = path + ".context" if path else "intended"
            endpoint = "guard" if role == "guard" else "objective"

            def add(key, fields, at="", prefix=prefix, members=members):
                for term in fields:
                    leaf = {
                        "measurement_fingerprint": "definition",
                        "input_schema_revision": "fields",
                    }.get(term, term)
                    members.append(((*key, term), prefix + at + "." + leaf))

            add(("owner",), ("organization", "agent"), ".subject")
            add(
                ("metric", endpoint),
                (
                    "measurement_fingerprint",
                    "input_schema_revision",
                    "scorer_revision",
                    "judgment_revision",
                    "reducer_revision",
                ),
            )
            add(("adapter", endpoint, ctx.scope.kind), ev.MetricAdapterV1.model_fields)
            if hasattr(ctx.definition, "decision"):
                add(
                    ("assignment", endpoint),
                    ("independent_unit", "stratum_field"),
                    ".definition.decision",
                )
            if role not in ("objective", "guard", "reference", "stronger"):
                continue
            experiment = "trial" if plan is trial else "panel"
            if experiment == "trial":
                for term in ("scope", "subject"):
                    add(("arm", i, term), type(getattr(ctx, term)).model_fields, "." + term)
            add(("scope", experiment), type(ctx.scope).model_fields, ".scope")
            members.append((("pairs", experiment), path + ".rows"))
            for k, row in enumerate(r.rows):
                position = (experiment, (row.trial.case_key, row.trial.repeat, row.unit_id))
                for key, leaf in [
                    (("schedule", position, i), "trial.scheduled_id"),
                    (("conditions", position), "trial.conditions"),
                    (("group", position), "group_id"),
                ]:
                    members.append((key, f"{path}.rows[{k}].{leaf}"))
        assert Counter(groups) == Counter(members)


def test_paired_roles_require_a_seed_and_trial_positions_before_panel_validation():
    from cayu.evals.metric_binding import _Binder, _Slot

    plan, _ = c.two([0], [1])
    check_error("seed_mismatch", "seed_subject", lambda: change(plan, seed_subject=None))

    # A later cohort check on the panel plan would mask a missing paired row check.
    p, _ = q.qualification(2)
    slots = [
        _Slot(role, role, c.roster(panel(profile, [0, 1], scope="live")), i)
        for i, (role, profile) in enumerate([("reference", "incumbent"), ("stronger", "candidate")])
    ]
    check_error(
        "cohort_mismatch",
        "reference.context.scope.cohort",
        lambda: _Binder(p.intended, p.parity, p.protocol, slots),
    )


def scale_plans(correct=False):
    from test_metric_timeline import positions

    design, _ = q.qualification(2, correct=correct)
    comparison, _ = c.two([0, 0], [1, 1]) if correct else c.fixture()

    def constructors(definition, **terms):
        protocol = change(design.protocol, **terms)
        intended = change(design.intended, definition=definition)
        proof = change(comparison.qualification, intended=intended, protocol=protocol)
        n = getattr(getattr(definition, "reducer", None), "exposure", 20)
        return (
            lambda: change(
                design,
                intended=intended,
                protocol=protocol,
                positions=positions(n, "cal"),
                reference=change(design.reference, definition=definition),
                stronger=change(design.stronger, definition=definition),
            ),
            lambda: change(
                comparison,
                positions=positions(n, "sealed"),
                qualification=proof,
                qualification_digest=proof.proof_digest,
                arms=[
                    change(a, objective=change(a.objective, definition=definition))
                    for a in comparison.arms
                ],
            ),
        )

    return constructors


def test_binary_scale_requires_a_fraction_even_for_small_targets():
    plans = scale_plans()
    binary = t.context().definition
    for direction, target, gain, domain in [
        # Refuse before twenty errors can meet a 1.5% target or twenty
        # successes over zero can miss a 90% target and five-point gain.
        (c.MIN, "1.5", "0.3", dict(min=0, max=100)),
        (c.MAX, "90", "5", dict(min=0, max=100)),
        (c.MIN, "0.5", "0.1", dict(min=0, max=100)),
        *[
            (direction, "0.5", "0.1", domain)
            for direction, domain in product(
                (c.MIN, c.MAX),
                (dict(min=0, max=1), dict(min=0, max="0.8"), dict(min=0), dict(max=1)),
            )
        ],
    ]:
        terms = dict(direction=direction, target=target, minimum_gain=gain)
        for unit in ("percent", "share"):
            definition = change(binary, unit=unit, domain=domain, **terms)
            for build in plans(definition, **terms):
                error = check_error("binary_scale", "intended.definition.unit", build)
                assert error.fix == (
                    'Set unit = "fraction" and domain = { min = 0, max = 1 } '
                    "and express targets and gains as fractions."
                )


def test_count_scale_requires_both_exposure_bounds_regardless_of_name():
    plans = scale_plans()
    for n, direction, target, gain, unit, domain in [
        # Reject before eight of twenty can clear 15% or a move from
        # 40 to 78 of 400 can clear 50% and a ten-point improvement.
        (20, c.MIN, "15", "1", "items", dict(min=0, max=100)),
        (400, c.MAX, "50", "10", "percent", dict(min=0, max=100)),
        *[
            (10, direction, "2", "0.5", "hits", domain)
            for direction, domain in product(
                (c.MIN, c.MAX),
                (
                    dict(min=0, max=9),
                    dict(min=1, max=10),
                    dict(min=-1, max=10),
                    dict(min=0, max=11),
                    dict(min=0),
                    dict(max=10),
                ),
            )
        ],
    ]:
        terms = dict(direction=direction, target=target, minimum_gain=gain)
        definition = change(
            t.context(reducer="count", size=n).definition, unit=unit, domain=domain, **terms
        )
        for build in plans(definition, **terms):
            error = check_error("count_scale", "intended.definition.domain", build)
            assert (
                error.fix
                == "Set domain = { min = 0, max = N } and give the target and gains in hits of N."
            )


def test_correctness_scale_bounds_targets_and_strict_minimum_gain():
    plans = scale_plans(correct=True)
    definition = t.context(reducer="correctness").definition
    for field, value in [
        ("target", "-1"),
        ("target", "1.01"),
        ("minimum_gain", "1"),
        ("minimum_gain", "5"),
    ]:
        for build in plans(definition, **{field: value}):
            error = check_error("correctness_scale", "protocol." + field, build)
            assert (
                error.fix
                == "Use a correctness target from 0 to 1 or null and a minimum gain strictly between 0 and 1."
            )
    for value in (None, "0", "1"):
        for build in plans(definition, target=value, minimum_gain="0.99"):
            assert build().protocol.target == value


def test_count_scale_labels_come_from_exposure():
    for direction, name in product(
        (c.MIN, c.MAX), ("orders", "errors", "percent", "tickets", "fraction")
    ):
        n = 1 if name == "fraction" else 3

        def rename(ctx, name=name, n=n):
            return declared(
                ctx,
                unit=name,
                reducer=change(ctx.definition.reducer, exposure=n),
                domain=dict(min=0, max=n),
            )

        p, e = c.comparison(
            [[0] * n, [1] * n, [0] * n], [[1] * n] * 3, direction, kind="count", modify=rename
        )
        r = ev.compare_metrics(p, e)
        label = f"hits, of exposure {n}"
        assert r.protocol.gain_unit == r.unit == r.gain.interval.unit == label
        assert all(g.interval.unit == label for g in r.targets)
        assert r.incumbent_loss.interval.unit == r.protocol.rate_unit == "fraction"
        assert r.gain.interval.estimate.decimal == str(n if direction == c.MAX else -n)

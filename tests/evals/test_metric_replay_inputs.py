"""Exercise the evidence rules that analysis readers inherit."""

import test_metric_evidence as t
from test_metric_comparison import change, check_error
from test_metric_qualification import qualification

from cayu import evals as ev
from cayu.evals import metric_evidence as m


def test_design_requires_a_resolved_context():
    ctx = t.context(scope="trial")
    design = ev.MetricDesignContextV1.from_context(ctx)
    for model in (design, ctx):
        for field, code, terms in [
            (
                "subject.role",
                "assignment_mismatch",
                dict(subject=change(model.subject, role=None, artifact=None)),
            ),
            ("observer", "measurement_mismatch", dict(observer="wrong")),
            ("fields", "invalid_metric_view", dict(fields={})),
            ("fields", "invalid_metric_view", dict(fields=dict(model.fields, question="integer"))),
        ]:
            check_error(code, field, lambda model=model, terms=terms: change(model, **terms))
    builtin = ev.MetricDesignContextV1.from_context(t.context(reducer="correctness"))
    check_error("invalid_metric_view", "fields", lambda: change(builtin, fields={"extra": "text"}))
    check_error("assignment_mismatch", "role", lambda: change(ctx.subject, role=None))
    check_error(
        "assignment_mismatch", "materialization", lambda: change(ctx.scope, materialization=None)
    )
    live = t.context()
    check_error("assignment_mismatch", "end", lambda: change(live.scope, end=t.START))


def test_rosters_compile_every_identity_before_analysis():
    ctx = t.context(scope="trial")
    a = t.admission(ctx, 0)
    b = t.admission(ctx, 1)

    def trial(row, **terms):
        return change(row, trial=change(row.trial, **terms))

    for rows, path, code in [
        ([change(a, trial=None)], "0].trial", "assignment_mismatch"),
        ([a, change(a, work_id="retry")], "1]", "duplicate_admission"),
        ([change(a, stratum="other")], "0].stratum", "unknown_stratum"),
        ([trial(a, arm="seed")], "0].trial.arm", "assignment_mismatch"),
        ([a, trial(b, scheduled_id=a.trial.scheduled_id)], "1]", "assignment_mismatch"),
        ([a, trial(b, case_key=a.trial.case_key)], "1]", "assignment_mismatch"),
        (
            [a, trial(change(b, unit_id=a.unit_id), case_key=a.trial.case_key, repeat=1)],
            "1]",
            "assignment_mismatch",
        ),
        ([change(a, group_id="wrong")], "0]", "assignment_mismatch"),
    ]:
        check_error(code, "roster[" + path, lambda rows=rows: ev.MetricRosterV1.freeze(ctx, rows))
    live = t.context()
    row = change(t.admission(live, 0), intake_at=t.END)
    check_error("assignment_mismatch", "roster[0]", lambda: ev.MetricRosterV1.freeze(live, [row]))
    r = ev.MetricRosterV1.freeze(ctx, [a])
    check_error(
        "assignment_mismatch", "roster[0]", lambda: change(r, rows=[change(a, group_id="other")])
    )
    from test_metric_comparison import stratify

    ctx2 = stratify("0.5", "0.5")(ctx)
    check_error(
        "assignment_mismatch",
        "roster[1]",
        lambda: ev.MetricRosterV1.freeze(
            ctx2, [change(a, stratum="x"), change(b, group_id=a.group_id, stratum="y")]
        ),
    )


def test_closure_and_spend_in_analysis_inputs():
    def manifest(ctx):
        return t.manifest(ctx, [t.admission(ctx, i) for i in range(2)])

    x = manifest(t.context())
    check_error("closure_mismatch", "closed_at", lambda: change(x, closed_at=t.START))
    check_error(
        "assignment_mismatch",
        "roster[0]",
        lambda: change(x, roster=[change(x.roster[0], intake_at=t.END)]),
    )
    y = manifest(t.context(scope="trial"))
    check_error(
        "closure_mismatch",
        "closed_at",
        lambda: change(y, roster=[change(y.roster[0], intake_at=t.CLOSE)], closed_at=t.END),
    )
    check_error(
        "closure_mismatch", "closure.count", lambda: change(x, closure=change(x.closure, count=1))
    )
    check_error(
        "digest_mismatch",
        "closure.roster_digest",
        lambda: change(x, closure=change(x.closure, roster_digest=t.OTHER)),
    )
    check_error(
        "closure_mismatch",
        "closure",
        lambda: change(manifest(t.context(reducer="count")), closure=None),
    )
    check_error(
        "measurement_mismatch",
        "spend.currency",
        lambda: change(manifest(t.context(reducer="cost")), spend=change(x.spend, currency="EUR")),
    )
    check_error("invalid_field", "grading", lambda: change(x.spend, grading="-1"))


def test_output_records_must_retain_their_proofs():
    _, e = qualification(1)
    g = e.reference.contributions[0]
    v = g.evidence
    check_error(
        "digest_mismatch", "sample_digest", lambda: change(e.reference, sample_digest=t.OTHER)
    )
    check_error("digest_mismatch", "score_digest", lambda: change(g, score_digest=t.OTHER))
    check_error("digest_mismatch", "capture_revision", lambda: change(v, capture_revision=t.OTHER))
    check_error("digest_mismatch", "evidence_digest", lambda: change(v, evidence_digest=t.OTHER))
    check_error("field_required", "source_event_id", lambda: change(v, source_event_id=None))
    check_error("invalid_metric_view", "view", lambda: change(v, state="recorder_gap"))
    out = t.outcome(1)
    out["requests"][0]["waiting_ms"] = None
    check_error("invalid_field", "outcome.requests[0].waiting_ms", lambda: change(v, outcome=out))
    out = t.outcome(1)
    out["attempts"][1] = dict(out["attempts"][0], cost_micros=51)
    check_error("evidence_conflict", "outcome.attempts[1].id", lambda: change(v, outcome=out))


def test_reconciliation_checks_each_side_of_the_observation():
    ctx = t.context()
    a, b = [t.admission(ctx, i) for i in range(2)]
    s = t.sample(ctx, [a], [t.grade(ctx, a)])
    g = s.contributions[0]

    def reject(grade, code, leaf, base=s):
        check_error(
            code, "contributions[0].evidence." + leaf, lambda: change(base, contributions=[grade])
        )

    reject(t.grade(ctx, b), "unmatched_evidence", "deduplication_key")
    reject(t.grade(ctx, change(a, proof=t.OTHER)), "measurement_mismatch", "intake_revision")
    reject(
        t.grade(change(ctx, mapping_revision=t.OTHER), a),
        "capture_mismatch",
        "capture_terms.mapping_revision",
    )
    reject(t.grade(ctx, a, occurred_at="2026-02-01T00:00:00Z"), "unmatched_evidence", "occurred_at")
    check_error(
        "evidence_conflict",
        "contributions",
        lambda: change(s, contributions=[g, t.grade(ctx, a, 0)]),
    )
    check_error(
        "evidence_conflict",
        "contributions",
        lambda: change(s, contributions=[g, t.grade(ctx, a, occurred_at=t.START)]),
    )

    # Resign malformed observations so replay reaches the semantic checks.
    def observed(base, **changes):
        original = base.contributions[0]
        event = original.evidence.model_dump(mode="json", exclude={"evidence_digest"}) | changes
        event["evidence_digest"] = m._digest(original.evidence.kind, event)
        return signed(original, evidence=event)

    reject(observed(s, occurred_at="2025-12-31T23:59:59Z"), "event_before_intake", "occurred_at")
    for values, code in [
        ({"question": "other"}, "assignment_mismatch"),
        ({"proposal": 1}, "invalid_metric_view"),
        ({"extra": True}, "invalid_metric_view"),
    ]:
        reject(observed(s, view=dict(g.evidence.view, **values)), code, "view")
    conn = t.context("connection")
    other = t.sample(conn, [a], [t.grade(conn, a)])
    reject(observed(other, source_event_id="different"), "assignment_mismatch", "view", other)
    builtin = t.context(reducer="correctness")
    built = t.sample(builtin, [a], [t.builtin(builtin, a, **t.outcome(0))])
    reject(observed(built, outcome=None), "invalid_metric_view", "outcome", built)
    # A validated event cannot have a stale capture hash. Exercise the
    # defensive check with a trusted Python copy bypassing validation.
    check_error(
        "digest_mismatch",
        "capture_revision",
        lambda: m._check_evidence(
            s.manifest._intake, g.evidence.model_copy(update={"capture_revision": t.OTHER})
        ),
    )


def signed(grade, **changes):
    body = grade.model_dump(mode="json", exclude={"score_digest"}) | changes
    return type(grade).model_validate(dict(body, score_digest=m._digest(grade.kind, body)))


def test_replayed_score_must_follow_the_reducer():
    for kind in ("binary_per_unit", "count", "mean", "correctness"):
        ctx = t.context(reducer=kind)
        a, b = [t.admission(ctx, i) for i in range(2)]
        g = t.builtin(ctx, a, **t.outcome(0)) if kind == "correctness" else t.grade(ctx, a)
        s = t.sample(ctx, [a, b], [g])

        def reject(result, leaf="", code="invalid_metric_result", g=g, s=s):
            check_error(
                code,
                "contributions[0].result" + leaf,
                lambda: change(s, contributions=[signed(g, result=result)]),
            )

        gap = dict(kind="unavailable", reason="recorder_gap")
        result = g.result.model_dump()
        if kind == "binary_per_unit":
            reject(gap)
            reject(dict(kind="count", contribution=dict(name="ready", value="1")), ".kind")
            for field, value in (("name", "other"), ("value", "2")):
                reject(dict(result, numerator=dict(result["numerator"], **{field: value})))
            missing = t.grade(ctx, a, state="recorder_gap")
            reject(result, g=missing)
            # No wire variant can match a reducer's tag but have the
            # wrong runtime class. Pin the final defensive branch too.
            from types import SimpleNamespace

            check_error(
                "invalid_metric_result",
                "result",
                lambda g=g, ctx=ctx: m._check_result(
                    ctx, g.model_copy(update={"result": SimpleNamespace(kind="ratio_of_sums")})
                ),
            )
        elif kind == "correctness":
            reject(dict(kind="unavailable", reason="unverified"))
        else:
            reject(dict(result, contribution=dict(name="other", value="1")))
            reject(
                dict(result, contribution=dict(name="ready", value="2")),
                ".contribution.value",
                "outside_metric_domain" if kind == "mean" else "invalid_metric_result",
            )


def test_strict_reader_boundaries():
    import json

    import pytest
    from pydantic import TypeAdapter, ValidationError

    root = ev.MetricComparisonPlanV1
    size = m.EVAL_CORPUS_MAX_BYTES
    for raw, code in [
        (None, "invalid_json"),
        (" " * (size + 1), "sample_too_large"),
        ("é" * size, "sample_too_large"),
    ]:
        check_error(code, "$", lambda raw=raw: root.model_validate_json(raw))

    def adapter():
        with pytest.raises(ValidationError) as caught:
            TypeAdapter(root).validate_json("{}")
        raise m._diagnose(caught.value)

    check_error("implicit_decoding", "$", adapter)
    from unittest.mock import patch

    from test_metric_comparison import two

    p, _ = two([0], [1])
    raw = p.model_dump(mode="json")
    del raw["arms"][0]["objective"]["scope"]["start"]
    compact = json.dumps(raw, separators=(",", ":")).encode()
    assert len(root.model_validate_json(compact).to_json()) > len(compact)
    with patch.object(m, "EVAL_CORPUS_MAX_BYTES", len(compact)):
        check_error("sample_too_large", "$", lambda: root.model_validate_json(compact))
        check_error("sample_too_large", "$", p.to_json)

"""A shared replay contract for live and trial capture. No host adapters run here."""

from __future__ import annotations

import itertools
import json
import tomllib
from decimal import localcontext
from pathlib import Path

import pytest
from test_project_metrics import METRICS

from cayu.evals import (
    MetricContextV1,
    MetricEvidenceError,
    MetricEvidenceV1,
    MetricIntakeV1,
    MetricManifestV1,
    MetricSampleV1,
    load_metric_sample,
    metric_intake_fingerprint,
    metric_sample_fingerprint,
    metric_sample_from_json,
    metric_sample_to_json,
    reduce_metric,
    score_metric_unit,
    validate_metric_sample,
)

REV = "sha256:" + "a" * 64
OTHER = "sha256:" + "b" * 64
START, END, CLOSE = (f"2026-01-01T00:00:0{i}Z" for i in range(3))
SOURCES = ("named_check", "host_scorer", "connection")
REDUCERS = ("binary_per_unit", "general", "mean", "count")
SCOPES = ("trial", "live")


def context(source="named_check", scope="live", reducer="binary_per_unit", size=2):
    definition = tomllib.loads(METRICS)["metrics"][0]
    fields = {"question": "text", "closed": "boolean", "proposal": "text"}
    binding = definition["source"]
    binding["kind"] = source
    if source == "host_scorer":
        binding["scorer"] = binding.pop("check")
    if source == "connection":
        binding.update(
            connection="orders", resource="order", observed_field="proposal", event_id="event"
        )
        binding["evidence_fields"].append("event")
        fields["event"] = "text"
    if reducer in ("mean", "count"):
        definition["reducer"] = dict(kind=reducer, contribution="ready")
        if reducer == "count":
            definition["reducer"].update(
                population_id="panel", exposure_revision="v1", exposure=size
            )
            definition.update(unit="items", domain={"min": 0, "max": size}, target=1)
    elif reducer in REDUCERS:
        definition["reducer"]["basis"] = reducer
    else:
        definition = dict(
            id=reducer,
            currency="USD",
            boundary_revision=REV,
            price_revision=REV,
            verifier_revision=REV,
        )
        fields = {}
    subject = dict(organization="org", agent="agent", release="release", store_generation="store")
    selection = dict(kind="live", serving_scope="service", start=START, end=END)
    if scope == "trial":
        subject.update(artifact=REV, role="candidate")
        selection = dict(
            kind="trial", materialization="panel", cohort="sealed", cohort_revision=REV
        )
    return MetricContextV1.model_validate(
        dict(
            subject=subject,
            scope=selection,
            definition=definition,
            fields=fields,
            source_namespace="service",
            observer=f"{scope}-observer",
            observer_revision=REV,
            scorer_revision=REV,
            judgment_revision=REV,
            reducer_revision=REV,
            mapping_revision=REV,
            dependency_revision=REV,
            grant_revision=REV,
            dataset_revision=REV,
        )
    )


def admission(ctx, i):
    row = dict(
        work_id="work",
        unit_id=f"private-{i}",
        group_id=f"private-{i}",
        stratum="all",
        intake_at=START,
        proof=REV,
    )
    if ctx.scope.kind == "trial":
        row["trial"] = dict(
            scheduled_id=f"run-{i}", case_key=f"case-{i}", repeat=0, conditions=REV, arm="candidate"
        )
    return MetricIntakeV1.model_validate(row)


def manifest(ctx, rows, *, proof=True):
    close = (
        dict(
            population_id="panel",
            exposure_revision="v1",
            count=len(rows),
            roster_digest=metric_intake_fingerprint(ctx, rows),
            proof=REV,
        )
        if proof
        else None
    )
    return MetricManifestV1.model_validate(
        dict(
            sample_id="private-sample",
            purpose="measurement",
            context=ctx,
            roster=rows,
            closure=close,
            closed_at=CLOSE,
            cursor="private-cursor",
            spend=dict(currency="USD", workload="0.5", grading="0.05", observation="0.01"),
        )
    )


def capture(ctx, row, state="observed", **changes):
    view = dict(question=row.unit_id, closed=True, proposal="private-answer")
    if "event" in ctx.fields:
        view["event"] = row.unit_id
    data = dict(
        state=state,
        source_event_id=row.unit_id,
        occurred_at=END,
        provenance=REV,
        view=view if state == "observed" else None,
        outcome=None,
    )
    return MetricEvidenceV1.capture(ctx, row, **(data | changes))


def grade(ctx, row, value=1, denominator=1, state="observed", judgment=REV, **changes):
    evidence = capture(ctx, row, state, **changes)

    def scorer(definition, observation):
        kind = definition.reducer.kind
        amount = dict(name="ready", value=value)
        if kind == "ratio_of_sums":
            return dict(
                kind=kind, numerator=amount, denominator=dict(name="eligible", value=denominator)
            )
        return dict(kind=kind, contribution=amount)

    return score_metric_unit(ctx, row, evidence, scorer=scorer, judgment_revision=judgment)


def sample(ctx, rows, grades, **kwargs):
    return MetricSampleV1.create(manifest(ctx, rows, **kwargs), grades)


@pytest.mark.parametrize("source,scope,reducer", itertools.product(SOURCES, SCOPES, REDUCERS))
def test_shared_fixture_contract(source, scope, reducer, tmp_path):
    ctx = context(source, scope, reducer)
    a, b = rows = [admission(ctx, i) for i in range(2)]
    grades = [grade(ctx, a), grade(ctx, b, 0)]
    bundle = sample(ctx, rows, grades)
    data = metric_sample_to_json(bundle)
    path = tmp_path / "sample.json"
    path.write_bytes(data)
    assert (
        load_metric_sample(path) == metric_sample_from_json(data) == validate_metric_sample(bundle)
    )
    assert metric_sample_fingerprint(bundle) == bundle.sample_digest
    report = reduce_metric(bundle)
    assert report.value.decimal == ("1" if reducer == "count" else "0.5")
    assert report.coverage.decimal == "1"
    assert "private" not in report.model_dump_json()
    assert report.provenance == "local_unverified"
    for order in itertools.permutations([*grades, grades[0]]):
        assert metric_sample_to_json(sample(ctx, rows[::-1], order)) == data
        assert (
            reduce_metric(itertools.chain(order[:1], order[1:]), manifest=bundle.manifest) == report
        )


@pytest.mark.parametrize(
    "reducer,x,y,d,expected",
    [
        ("general", 1, 1, 9, "0.2"),
        ("mean", "0.1", "0.2", 1, "0.15"),
        ("count", 0, 0, 1, "0"),
        ("general", "1" * 64, "1" * 64, "9" * 64, "0." + "2" * 64),
    ],
)
def test_exact_reduction(reducer, x, y, d, expected):
    ctx = context(reducer=reducer)
    a, b = rows = [admission(ctx, i) for i in range(2)]
    with localcontext() as decimal:
        decimal.prec = 1
        report = reduce_metric(sample(ctx, rows, [grade(ctx, a, x), grade(ctx, b, y, d)]))
    assert report.value.decimal == expected
    assert report.status == "measured"


@pytest.mark.parametrize("source,scope,reducer", itertools.product(SOURCES, SCOPES, REDUCERS))
def test_observation_product_and_reconciliation(source, scope, reducer):
    ctx = context(source, scope, reducer, size=3)
    rows = [admission(ctx, i) for i in range(3)]
    a, b, c = rows
    for state in ("confirmed_absence", "recorder_gap", "observed"):
        result = grade(ctx, b, 0, state=state)
        if state != "observed":
            with pytest.raises(MetricEvidenceError):
                capture(ctx, b, state, view={"proposal": "x"})
        report = reduce_metric(sample(ctx, rows, [grade(ctx, a), result]))
        assert report.status == "incomplete" and report.eligible == 3
        assert report.missing["missing_observation"] == 1
        assert report.scored == report.observed == (1 if state == "recorder_gap" else 2)
    scores = [
        grade(ctx, a),
        grade(ctx, b, 0, state="confirmed_absence"),
        grade(ctx, c, state="recorder_gap"),
    ]
    report = reduce_metric(sample(ctx, rows, scores))
    assert report.coverage.model_dump() == {"numerator": "2", "denominator": "3", "decimal": None}
    assert report.missing == {"recorder_gap": 1}
    if reducer == "count":
        assert report.value is None
    else:
        assert report.value.decimal == "0.5"
    assert report.spend.observation == "0.01" and report.spend.grading == "0.05"
    view = dict(scores[0].evidence.view)
    for name in view:
        for replacement in (None, 1, [], {}, 1.0):
            malformed = view.copy()
            if replacement is None:
                del malformed[name]
            else:
                malformed[name] = replacement
            with pytest.raises(MetricEvidenceError):
                capture(ctx, a, view=malformed)
    for changed in (
        grade(ctx, a, 0),
        grade(ctx, a, occurred_at=CLOSE),
        grade(ctx, a, view=view | {"proposal": "late correction"}),
    ):
        assert scores[0].evidence.deduplication_key == changed.evidence.deduplication_key
        for order in ([changed, scores[0]], [scores[0], changed]):
            with pytest.raises(MetricEvidenceError, match="evidence_conflict"):
                sample(ctx, rows, order)


# Test the nearest model as well as the wire digest so a stale hash cannot mask
# coercion of an invalid field. Optional nulls may be omitted.
def _check_fields(record):
    from cayu._validation import MAX_PORTABLE_JSON_INTEGER as limit

    for key, field in type(record).model_fields.items():
        value = getattr(record, key)
        if field.is_required():
            with pytest.raises(ValueError):
                type(record).model_validate(record.model_dump(exclude={key}))
        with pytest.raises(ValueError):
            type(record).model_validate(record.model_dump() | {key: [False, {}]})
        if type(value) is int:
            for invalid in (True, "1", 1.0, -1, -limit - 1, limit + 1):
                with pytest.raises(ValueError):
                    type(record).model_validate(record.model_dump() | {key: invalid})
        for nested in value if isinstance(value, tuple) else [value]:
            if hasattr(nested, "model_dump"):
                _check_fields(nested)


def _objects(value):
    if isinstance(value, list):
        for item in value:
            yield from _objects(item)
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _objects(item)


@pytest.mark.parametrize("source,scope,reducer", itertools.product(SOURCES, SCOPES, REDUCERS))
def test_every_field_absent_wrong_type_or_extra(source, scope, reducer):
    ctx = context(source, scope, reducer, size=1)
    row = admission(ctx, 0)
    bundle = sample(ctx, [row], [grade(ctx, row)])
    doc = json.loads(metric_sample_to_json(bundle))

    _check_fields(bundle)
    _check_fields(reduce_metric(bundle))
    for obj in list(_objects(doc)):
        obj["private-extra"] = "private"
        with pytest.raises(MetricEvidenceError) as caught:
            metric_sample_from_json(json.dumps(doc))
        assert "private" not in str(caught.value)
        del obj["private-extra"]


def test_strict_wire_and_tamper_detection(tmp_path):
    from cayu.evals.corpus import EVAL_CORPUS_MAX_BYTES

    ctx = context()
    a = admission(ctx, 0)
    record = sample(ctx, [a], [grade(ctx, a)])
    data = metric_sample_to_json(record)
    for token in (
        b"true",
        b"1.0",
        b"NaN",
        b"Infinity",
        b'"1"',
        b"9007199254740992",
        b'"\\ud800"',
        b'1,"schema_version":1',
    ):
        with pytest.raises(MetricEvidenceError):
            metric_sample_from_json(
                data.replace(b'"schema_version":1', b'"schema_version":' + token)
            )
    for bad in (
        data.replace(b"private-answer", b"modified"),
        data.replace(b"private-cursor", b"changed"),
        data.replace(REV.encode(), OTHER.encode()),
        b"[" * 3000,
        b"\xff",
        b"[" * 65 + b"]" * 65,
    ):
        with pytest.raises(MetricEvidenceError):
            metric_sample_from_json(bad)
    with pytest.raises(MetricEvidenceError):
        reduce_metric(record.model_copy(update={"sample_digest": OTHER}))
    with pytest.raises(MetricEvidenceError, match="sample_too_large"):
        path = tmp_path / "oversize"
        path.write_bytes(data.ljust(EVAL_CORPUS_MAX_BYTES + 1))
        load_metric_sample(path)
    with pytest.raises(MetricEvidenceError):
        load_metric_sample(tmp_path / "private-name")


@pytest.mark.parametrize(
    "reducer,value,d",
    [
        ("binary_per_unit", 2, 1),
        ("binary_per_unit", 1, 2),
        ("general", 1, -1),
        ("count", "0.1", 1),
        ("mean", 2, 1),
        ("mean", True, 1),
        ("mean", 0.1, 1),
        ("mean", "0.10", 1),
        ("mean", 2**53, 1),
        ("mean", "-0", 1),
    ],
)
def test_reject_invalid_contributions(reducer, value, d):
    ctx = context(reducer=reducer)
    with pytest.raises(MetricEvidenceError):
        grade(ctx, admission(ctx, 0), value, d)


def test_closure_is_independent_and_count_requires_common_exposure():
    ctx = context(reducer="count")
    a, b = rows = [admission(ctx, i) for i in range(2)]
    close = manifest(ctx, rows)
    for key, value in (
        ("population_id", "elsewhere"),
        ("exposure_revision", "v2"),
        ("count", 1),
        ("roster_digest", REV),
    ):
        with pytest.raises(ValueError):
            manifest_data = close.model_dump()
            manifest_data["closure"][key] = value
            MetricManifestV1.model_validate(manifest_data)
    for subset, proof in (([a], True), (rows, False), ([a, a], True)):
        with pytest.raises(ValueError):
            manifest(ctx, subset, proof=proof)
    with pytest.raises(MetricEvidenceError):
        sample(ctx, rows, [grade(ctx, b).model_copy(update={"unit": "fraction"})])


def test_unmeasured_and_missing_proof():
    ctx = context(reducer="general")
    a = admission(ctx, 0)
    for rows, scores, proof, status in (
        ([], [], True, "no_eligible_work"),
        ([a], [grade(ctx, a, 0, 0)], True, "zero_denominator"),
        ([a], [], True, "incomplete"),
        ([a], [grade(ctx, a)], False, "unknown_coverage"),
    ):
        report = reduce_metric(sample(ctx, rows, scores, proof=proof))
        assert report.status == status
        if not proof:
            assert report.coverage is None
        else:
            assert report.value is None
    assert reduce_metric(sample(ctx, [a], [grade(ctx, a, 1, 3)])).value.model_dump() == {
        "numerator": "1",
        "denominator": "3",
        "decimal": None,
    }
    outside = reduce_metric(sample(ctx, [a], [grade(ctx, a, 2, 1)]))
    assert outside.status == "outside_metric_domain"
    assert (outside.value.decimal, outside.coverage.decimal) == ("2", "1")
    assert (outside.numerator_total.decimal, outside.denominator_total.decimal) == ("2", "1")
    mean = context(reducer="mean")
    with pytest.raises(MetricEvidenceError, match="outside_metric_domain"):
        grade(mean, admission(mean, 0), 2)


def outcome(i, verdict="correct", simulated=False):
    attempt = dict(
        id=f"a{i}",
        cost_micros=300000 if not i else 200000,
        currency="USD",
        elapsed_ms=12000 if not i else 8000,
    )
    request = dict(
        id="approval", mandatory=True, simulated=simulated, waiting_ms=None if simulated else 1250
    )
    return dict(
        verdict=verdict,
        review="corrected" if i else "unreviewed",
        attempts=[attempt, attempt],
        requests=[request, request] if i else [],
    )


def builtin(ctx, row, **data):
    evidence = capture(ctx, row, view=None, outcome=data)
    return score_metric_unit(ctx, row, evidence, judgment_revision=REV)


@pytest.mark.parametrize(
    "scope,metric,verdict,simulated",
    itertools.product(
        SCOPES,
        ("correctness", "cost", "time", "attention"),
        ("correct", "incorrect", "unverified"),
        (True, False),
    ),
)
def test_burden_includes_failed_attempts_and_unique_requests(scope, metric, verdict, simulated):
    ctx = context(scope=scope, reducer=metric)
    a, b = rows = [admission(ctx, i) for i in range(2)]
    grades = [
        builtin(ctx, a, **outcome(0, "incorrect")),
        builtin(ctx, b, **outcome(1, verdict, simulated)),
    ]
    bundle = sample(ctx, rows, grades)
    report = reduce_metric(metric_sample_from_json(metric_sample_to_json(bundle)))
    _check_fields(bundle)
    assert all(g.currency == report.currency for g in grades)
    assert report.mandatory_requests == 1
    assert report.waiting_seconds is None if simulated else report.waiting_seconds.decimal == "1.25"
    assert report.review_coverage.decimal == "0.5" and report.correction_rate.decimal == "1"
    assert report.verified_correct == (verdict == "correct")
    assert report.verified_incorrect == 1 + (verdict == "incorrect")
    if verdict == "correct":
        assert (
            report.value.decimal
            == {"correctness": "0.5", "cost": "0.5", "time": "20", "attention": "1"}[metric]
        )
    elif verdict == "unverified":
        assert report.value is None and report.status == "incomplete"
    elif metric == "correctness":
        assert report.value.decimal == "0"
    else:
        assert report.value is None and report.status == "zero_denominator"
    wrong = outcome(0)
    wrong["attempts"][0]["currency"] = "EUR"
    with pytest.raises(MetricEvidenceError):
        builtin(ctx, a, **wrong)
    for key in ("attempts", "requests"):
        broken = outcome(1)
        broken[key][-1] = broken[key][-1] | (
            {"mandatory": False} if key == "requests" else {"elapsed_ms": 9}
        )
        with pytest.raises(MetricEvidenceError):
            builtin(ctx, b, **broken)
    same_scope = b.model_copy(update={"trial": a.trial})
    with pytest.raises(MetricEvidenceError, match="evidence_conflict"):
        sample(ctx, [a, same_scope], [grades[0], builtin(ctx, same_scope, **outcome(0))])


def test_first_answer_and_observer_failures():
    ctx = context()
    row = admission(ctx, 0)
    calls = []

    def first_answer(definition, event):
        calls.append(definition.id)
        ready = event.view is not None and event.view["proposal"] == "42 kg"
        return dict(
            kind="ratio_of_sums",
            numerator=dict(name="ready", value=int(ready)),
            denominator=dict(name="eligible", value=1),
        )

    for answer in ("42 kg", "42", "41 kg", None):
        event = (
            capture(ctx, row, view={"question": row.unit_id, "closed": True, "proposal": answer})
            if answer
            else capture(ctx, row, "confirmed_absence")
        )
        score = score_metric_unit(ctx, row, event, scorer=first_answer, judgment_revision=REV)
        replay = metric_sample_from_json(metric_sample_to_json(sample(ctx, [row], [score, score])))
        assert reduce_metric(replay).value.decimal == str(int(answer == "42 kg"))
        assert (
            score_metric_unit(ctx, row, event, judgment_revision=REV).result.reason
            == "scorer_unavailable"
        )
    gap = score_metric_unit(
        ctx, row, capture(ctx, row, "recorder_gap"), scorer=first_answer, judgment_revision=REV
    )
    assert gap.result.reason == "recorder_gap" and len(calls) == 4
    event = capture(ctx, row)
    with pytest.raises(TypeError):
        event.view["proposal"] = "42 kg"

    def fail(*args):
        raise RuntimeError("private-answer")

    with pytest.raises(MetricEvidenceError, match="^scorer_failed "):
        score_metric_unit(ctx, row, event, scorer=fail, judgment_revision=REV)


def test_subject_assignment_and_cursor_are_not_delivery_ids():
    ctx = context()
    row = admission(ctx, 0)
    original = grade(ctx, row)
    for key in ("organization", "agent", "release", "store_generation"):
        changed = ctx.model_dump()
        changed["subject"][key] = "another"
        with pytest.raises(MetricEvidenceError):
            sample(MetricContextV1.model_validate(changed), [row], [original])
    for changed in (
        row.model_copy(update={"intake_at": END}),
        admission(context(scope="trial"), 0),
    ):
        with pytest.raises(MetricEvidenceError):
            capture(ctx, changed)
    with pytest.raises(MetricEvidenceError):
        capture(ctx, row.model_copy(update={"group_id": "other"}))
    later = ctx.model_dump()
    later["scope"]["end"] = CLOSE
    assert (
        grade(MetricContextV1.model_validate(later), row).evidence.deduplication_key
        == original.evidence.deduplication_key
    )
    assert (
        grade(ctx, row, source_event_id="redelivery").evidence.deduplication_key
        == original.evidence.deduplication_key
    )
    with pytest.raises(MetricEvidenceError):
        sample(ctx, [row], [grade(ctx, row, occurred_at="2026-01-01T00:00:03Z")])
    with pytest.raises(MetricEvidenceError):
        sample(ctx, [row], [original.model_copy(update={"scorer_revision": OTHER})])


def test_fixed_exposure_in_declaration_and_measurement():
    from cayu.evals import metric_measurement_fingerprint, project_metrics_from_toml

    raw = METRICS.replace(
        'kind = "ratio_of_sums"\nbasis = "binary_per_unit"\nnumerator = "ready"\ndenominator = "eligible"',
        'kind = "count"\ncontribution = "ready"\npopulation_id = "panel"\nexposure_revision = "v1"\nexposure = 1',
    )
    metric = project_metrics_from_toml(raw).metrics[0]
    assert metric.reducer.kind == "count"
    for key, value in (
        ("population_id", '"panel"'),
        ("exposure_revision", '"v1"'),
        ("exposure", "1"),
    ):
        for wrong in ("", "false", "[]", "0"):
            line = f"{key} = {value}"
            with pytest.raises(ValueError):
                project_metrics_from_toml(raw.replace(line, f"{key} = {wrong}" if wrong else ""))
        other = raw.replace(
            f"{key} = {value}", f"{key} = " + ('"changed"' if key != "exposure" else "2")
        )
        assert metric_measurement_fingerprint(metric) != metric_measurement_fingerprint(
            project_metrics_from_toml(other).metrics[0]
        )


def test_recorded_result_cannot_be_reattached_or_edited():
    ctx = context()
    a, b = rows = [admission(ctx, i) for i in range(2)]
    hit, miss = grade(ctx, a), grade(ctx, b, 0)
    for replacement in (
        {"evidence": miss.evidence},
        {"result": miss.result},
        {"judgment_revision": OTHER},
    ):
        with pytest.raises(MetricEvidenceError):
            reduce_metric([hit.model_copy(update=replacement)], manifest=manifest(ctx, rows))


def test_disputed_wire_record_is_reported_as_a_conflict():
    ctx = context()
    a = admission(ctx, 0)
    original = sample(ctx, [a], [grade(ctx, a)])
    doc = json.loads(metric_sample_to_json(original))
    doc["contributions"].append(grade(ctx, a, 0).model_dump(mode="json"))
    with pytest.raises(MetricEvidenceError, match="evidence_conflict"):
        metric_sample_from_json(json.dumps(doc))


def test_inline_size_and_normalized_size_are_independent_of_roster_size(monkeypatch):
    from cayu.evals import metric_evidence as evidence

    ctx = context()
    rows = [admission(ctx, i) for i in range(257)]
    bundle = sample(ctx, rows, [grade(ctx, rows[0])])
    data = metric_sample_to_json(bundle)
    assert len(metric_sample_from_json(data).manifest.roster) == 257
    # Replacing canonical amounts by equivalent integers shortens the wire record.
    shorter = data.replace(b'"value":"1"', b'"value":1')
    assert len(shorter) < len(data)
    monkeypatch.setattr(evidence, "EVAL_CORPUS_MAX_BYTES", len(shorter))
    with pytest.raises(MetricEvidenceError, match="reduce_metric"):
        metric_sample_from_json(shorter)
    with pytest.raises(MetricEvidenceError, match="reduce_metric"):
        metric_sample_to_json(bundle)
    assert reduce_metric(bundle.contributions, manifest=bundle.manifest).eligible == len(rows)
    monkeypatch.setattr(evidence, "ASSERTION_EVIDENCE_MAX_BYTES", 1)
    with pytest.raises(MetricEvidenceError):
        capture(ctx, rows[0])


def test_repeated_case_has_a_fresh_schedule_and_one_group():
    ctx = context(scope="trial")
    row = admission(ctx, 0)
    repeat = row.model_copy(
        update={"trial": row.trial.model_copy(update={"repeat": 1, "scheduled_id": "retry-panel"})}
    )
    originals = [grade(ctx, row), grade(ctx, repeat, source_event_id="second-event")]
    report = reduce_metric(sample(ctx, [row, repeat], originals))
    assert (report.groups, report.scheduled_trials, report.repeated_trials) == (1, 2, 2)
    with pytest.raises(ValueError):
        manifest(
            ctx,
            [
                row,
                repeat.model_copy(update={"trial": repeat.trial.model_copy(update={"repeat": 0})}),
            ],
        )


@pytest.mark.parametrize("source,scope", itertools.product(SOURCES, SCOPES))
def test_recorded_text_reaches_scorer_and_replays_verbatim(source, scope):
    ctx = context(source, scope)
    row = admission(ctx, 0)
    view = dict(capture(ctx, row).view)
    for text in ("42 kg\nHere is my calculation", "\t42 kg\r\n", "e\u0301\u200b", ""):
        seen = []

        def scorer(definition, observation, seen=seen):
            seen.append(observation.view["proposal"])
            return dict(
                kind="ratio_of_sums",
                numerator=dict(name="ready", value=0),
                denominator=dict(name="eligible", value=1),
            )

        event = capture(ctx, row, view=view | {"proposal": text})
        score = score_metric_unit(ctx, row, event, scorer=scorer, judgment_revision=REV)
        replay = metric_sample_from_json(metric_sample_to_json(sample(ctx, [row], [score])))
        assert seen == [text] and replay.contributions[0].evidence.view["proposal"] == text
        assert reduce_metric(replay).value.decimal == "0"
    for invalid in ("\ud800", "a\x00b"):
        with pytest.raises(MetricEvidenceError):
            capture(ctx, row, view=view | {"proposal": invalid})
    definition = ctx.definition.model_dump()
    for key in ("display_name", "meaning"):
        with pytest.raises(ValueError):
            type(ctx.definition).model_validate(definition | {key: "two\nlines"})
    with pytest.raises(ValueError):
        MetricIntakeV1.model_validate(row.model_dump() | {"group_id": "two\nlines"})


@pytest.mark.parametrize("source,scope,reducer", itertools.product(SOURCES, SCOPES, REDUCERS))
def test_integer_view_contract(source, scope, reducer):
    from cayu._validation import MAX_PORTABLE_JSON_INTEGER as limit

    raw = context(source, scope, reducer, size=1).model_dump()
    raw["fields"]["position"] = "integer"
    raw["definition"]["source"]["evidence_fields"] += ("position",)
    ctx = MetricContextV1.model_validate(raw)
    row = admission(ctx, 0)
    view = dict(question=row.unit_id, closed=True, proposal="42 kg")
    if source == "connection":
        view["event"] = row.unit_id
    with pytest.raises(MetricEvidenceError):
        capture(ctx, row, view=view)
    for invalid in (None, True, 1.0, "1", [], {}, -limit - 1, limit + 1, limit + 2):
        with pytest.raises(MetricEvidenceError):
            capture(ctx, row, view=view | {"position": invalid})
    for valid in (-limit, 0, limit):
        score = grade(ctx, row, view=view | {"position": valid})
        data = metric_sample_to_json(sample(ctx, [row], [score]))
        assert metric_sample_from_json(data).contributions[0].evidence.view["position"] == valid


def test_count_diagnostics_include_unattainable_target_and_strict_gain():
    from test_project_metrics import _issues

    text = METRICS.replace('unit = "fraction"', 'unit = "items"').replace("max = 1", "max = 100")
    text = text.replace('target = "0.9"', "target = 90").replace(
        'minimum_gain = "0.05"', "minimum_gain = 10"
    )
    text = (
        text[: text.index("[metrics.reducer]")]
        + """[metrics.reducer]
kind = "count"
contribution = "ready"
population_id = "panel"
exposure_revision = "v1"
exposure = 10
"""
        + text[text.index("[metrics.source]") :]
    )
    problems = _issues(text)
    assert {d.code for d in problems} == {"metric_target_out_of_domain", "metric_gain_invalid"}
    assert all("exposure" in d.fix for d in problems)


def test_count_limits_match_enumerated_outcomes():
    from fractions import Fraction

    metric = context(reducer="count").definition
    terms = metric.model_dump()
    for size, domain, direction in itertools.product(
        (1, 3, 10),
        (
            {"min": -3},
            {"max": 20},
            {"min": "0.5", "max": "3.9"},
            {"min": 2, "max": 20},
            {"min": "0.1", "max": "0.9"},
            {"max": -1},
        ),
        ("maximize", "minimize"),
    ):
        possible = [
            i
            for i in range(size + 1)
            if Fraction(domain.get("min", 0)) <= i <= Fraction(domain.get("max", size))
        ]
        for target, gain in itertools.product((-1, 0, 1, 2, 3, 4, 10, 11), ("0.5", 1, 2, 3, 10)):
            data = terms | dict(
                domain=domain,
                direction=direction,
                target=target,
                minimum_gain=gain,
                reducer=terms["reducer"] | {"exposure": size},
            )
            if (
                possible
                and min(possible) <= target <= max(possible)
                and Fraction(gain) < max(possible) - min(possible)
            ):
                type(metric).model_validate(data)
            else:
                with pytest.raises(ValueError):
                    type(metric).model_validate(data)


def _invalid_roster(base, rows, code):
    ctx = base.manifest.context
    changed = base.manifest.model_copy(update={"roster": tuple(rows)})
    copied = base.model_copy(update={"manifest": changed})
    doc = base.model_dump(mode="json")
    doc["manifest"]["roster"] = [
        r.model_dump(mode="json") if hasattr(r, "model_dump") else r for r in rows
    ]
    # The intake decision must precede any stale closure or sample digest.
    for call in (
        lambda: metric_intake_fingerprint(ctx, rows),
        lambda: MetricSampleV1.create(changed, []),
        lambda: validate_metric_sample(copied),
        lambda: metric_sample_from_json(json.dumps(doc)),
        lambda: reduce_metric(copied),
        lambda: reduce_metric([], manifest=changed),
    ):
        with pytest.raises(MetricEvidenceError, match=f"^{code} "):
            call()


def _check_grades(ctx, rows, grades, expected):
    original = sample(ctx, rows, grades[:1])
    doc = json.loads(metric_sample_to_json(original))
    doc["contributions"] = [g.model_dump(mode="json") for g in grades]
    changed = original.model_copy(update={"contributions": tuple(grades)})
    if isinstance(expected, str):
        for call in (
            lambda: sample(ctx, rows, grades),
            lambda: validate_metric_sample(changed),
            lambda: metric_sample_from_json(json.dumps(doc)),
            lambda: reduce_metric(changed),
            lambda: reduce_metric(grades, manifest=original.manifest),
        ):
            with pytest.raises(MetricEvidenceError, match=f"^{expected} "):
                call()
        return
    batch = sample(ctx, rows, grades)
    report = reduce_metric(batch)
    assert report == reduce_metric(grades, manifest=batch.manifest)
    assert report == reduce_metric(metric_sample_from_json(metric_sample_to_json(batch)))
    assert (report.eligible, report.scored, report.groups, report.repeated_trials) == expected


@pytest.mark.parametrize("source,scope", itertools.product(SOURCES, SCOPES))
def test_identity_product(source, scope):
    ctx = context(source, scope)
    trial = scope == "trial"
    a, other = [admission(ctx, i) for i in range(2)]
    first = grade(ctx, a)
    base = sample(ctx, [a], [first])
    for case in (
        "retry",
        "replay",
        "competing",
        "repeat",
        "event",
        "cross_work",
        "contradiction",
        "absent_contradiction",
        "confirmed_absence",
        "gap_contradiction",
    ):
        b, state, event_id, code = a, "observed", a.unit_id, None
        if case == "retry":
            b = a.model_copy(update={"work_id": "retry"})
            event_id = "retry-event"
            code = "duplicate_admission" if trial or source == "connection" else None
        elif case == "repeat":
            b = a.model_copy(
                update={
                    "trial": a.trial.model_copy(update={"repeat": 1, "scheduled_id": "second"})
                    if trial
                    else admission(context(scope="trial"), 0).trial
                }
            )
            code = None if trial else "assignment_mismatch"
        elif case in ("event", "cross_work"):
            b = other.model_copy(
                update={
                    "work_id": "second" if case == "cross_work" else a.work_id,
                    "trial": a.trial,
                }
            )
        elif case.endswith("contradiction"):
            b = other.model_copy(update={"group_id": a.group_id})
            state = {
                "absent_contradiction": "confirmed_absence",
                "gap_contradiction": "recorder_gap",
            }.get(case, "observed")
            code = "assignment_mismatch"
        elif case == "confirmed_absence":
            state = "confirmed_absence"

        # Mutate each required admission field, including the nested schedule.
        fields = [(False, k) for k, f in MetricIntakeV1.model_fields.items() if f.is_required()]
        if b.trial:
            fields.extend((True, k) for k in type(b.trial).model_fields)
        for (nested, key), defect in itertools.product(fields, ("absent", "wrong_type")):
            broken = b.model_dump(mode="json")
            part = broken["trial"] if nested else broken
            if defect == "absent":
                del part[key]
            else:
                part[key] = False
            malformed = (
                [broken] if case in ("replay", "competing", "confirmed_absence") else [a, broken]
            )
            if defect == "absent":
                fault = "field_required"
            else:
                fault = {"arm": "invalid_choice", "repeat": "integer_required"}.get(
                    key, "text_required"
                )
            _invalid_roster(base, malformed, fault)
            with pytest.raises(MetricEvidenceError, match=f"^{fault} "):
                MetricEvidenceV1.capture(ctx, broken, state=state)
        if code:
            _invalid_roster(base, [a, b], code)
            if code == "assignment_mismatch":
                with pytest.raises(MetricEvidenceError, match=f"^{code} "):
                    capture(ctx, b, state)
            else:
                assert grade(ctx, b).evidence.deduplication_key == first.evidence.deduplication_key
            continue

        changes = {"source_event_id": event_id}
        if source == "connection" and state == "observed":
            changes["view"] = dict(capture(ctx, b).view) | {"event": event_id}
        second = grade(
            ctx, b, int(case not in ("competing", "confirmed_absence")), state=state, **changes
        )
        if case in ("replay", "confirmed_absence"):
            _check_grades(ctx, [b], [second, second], (1, 1, 1, 0))
        elif case == "competing":
            _check_grades(ctx, [a], [first, second], "evidence_conflict")
        elif case in ("event", "cross_work"):
            _check_grades(ctx, [a, b], [first, second], "event_reused")
        else:
            _check_grades(ctx, [a, b], [first, second], (2, 2, 1, 2 if trial else 0))


def test_two_schedules_are_two_repeats_of_one_group():
    raw = context("connection", "trial").model_dump()
    raw["definition"]["source"]["event_id"] = "question"
    ctx = MetricContextV1.model_validate(raw)
    row = admission(ctx, 0)
    repeat = row.model_copy(
        update={"trial": row.trial.model_copy(update={"scheduled_id": "again", "repeat": 1})}
    )
    _check_grades(ctx, [row, repeat], [grade(ctx, row), grade(ctx, repeat)], (2, 2, 1, 2))
    for state in ("confirmed_absence", "recorder_gap"):
        capture(ctx, row, state, source_event_id="placeholder")


@pytest.mark.parametrize("scope", SCOPES)
def test_receipt_ownership_is_scoped_but_each_id_binds_one_kind_and_value(scope):
    ctx = context(scope=scope, reducer="attention")
    a, b = [admission(ctx, i) for i in range(2)]
    first = builtin(ctx, a, **outcome(1))
    for change in ("none", "amount", "duration", "waiting", "mandatory", "kind"):
        data = outcome(1)
        attempt, request = data["attempts"][0], data["requests"][0]
        if change == "amount":
            attempt["cost_micros"] += 1
        elif change == "duration":
            attempt["elapsed_ms"] += 1
        elif change == "waiting":
            request["waiting_ms"] += 1
        elif change == "mandatory":
            request["mandatory"] = False
        elif change == "kind":
            attempt["id"], request["id"] = request["id"], attempt["id"]
        second = builtin(ctx, b, **data)
        expected = (2, 2, 2, 0) if scope == "trial" and change == "none" else "evidence_conflict"
        for order in itertools.permutations([first, second]):
            _check_grades(ctx, [a, b], order, expected)

    mixed = outcome(1)
    mixed["requests"][0]["id"] = mixed["attempts"][0]["id"]
    with pytest.raises(MetricEvidenceError, match="^evidence_conflict ") as caught:
        builtin(ctx, a, **mixed)
    assert caught.value.unit_ids == (a.unit_id,)
    assert caught.value.field == "outcome.requests[0].id"


def _unavailable(ctx, row, evidence, reason):
    return score_metric_unit(
        ctx,
        row,
        evidence,
        judgment_revision=REV,
        scorer=lambda *_: {"kind": "unavailable", "reason": reason},
    )


@pytest.mark.parametrize(
    "reason", ["scorer_unavailable", "missing_reference", "infrastructure_failure"]
)
def test_regrading_cannot_replace_the_first_proposal(reason):
    ctx = context()
    row = admission(ctx, 0)
    event = capture(ctx, row, view=dict(question=row.unit_id, closed=True, proposal="41 kg"))
    first = (
        score_metric_unit(ctx, row, event, judgment_revision=REV)
        if reason == "scorer_unavailable"
        else _unavailable(ctx, row, event, reason)
    )
    correction = grade(ctx, row, view=dict(event.view, proposal="42 kg"))
    for order in itertools.permutations([first, correction]):
        _check_grades(ctx, [row], order, "evidence_conflict")


@pytest.mark.parametrize(
    "failed,retry,expected,mandatory",
    [(5_000_000, 1_000_000, "6", 0), (300_000, 200_000, "0.5", 1)],
)
def test_verification_cannot_discard_attempts_or_requests(failed, retry, expected, mandatory):
    ctx = context(reducer="cost")
    row = admission(ctx, 0)
    first = outcome(0, "unverified")
    if mandatory:
        first["requests"] = outcome(1)["requests"]
    first["attempts"][0]["cost_micros"] = failed
    later = outcome(1) | dict(requests=[])
    later["attempts"][0]["cost_micros"] = retry
    whole = later | dict(attempts=first["attempts"] + later["attempts"], requests=first["requests"])
    report = reduce_metric(sample(ctx, [row], [builtin(ctx, row, **whole)]))
    assert (report.value.decimal, report.mandatory_requests) == (expected, mandatory)
    # A changed verdict conflicts even if the second record retains every receipt.
    revised_amount = later | dict(attempts=[later["attempts"][0] | dict(id="a0")])
    for replacement in (later, revised_amount, whole, first | dict(verdict="correct")):
        for order in itertools.permutations(
            [builtin(ctx, row, **first), builtin(ctx, row, **replacement)]
        ):
            _check_grades(ctx, [row], order, "evidence_conflict")


@pytest.mark.parametrize("source,scope", itertools.product(SOURCES, SCOPES))
def test_only_a_gap_can_yield_to_different_evidence(source, scope):
    from cayu.evals.metric_evidence import _reconcile

    ctx = context(source, scope)
    row = admission(ctx, 0)
    roster = manifest(ctx, [row])
    reasons = ("unverified", "missing_reference", "scorer_unavailable", "infrastructure_failure")
    cases = []
    for state, when in itertools.product(
        ("observed", "confirmed_absence", "recorder_gap"), (END, CLOSE)
    ):
        event = capture(ctx, row, state, occurred_at=when)
        if state == "recorder_gap":
            records = [score_metric_unit(ctx, row, event, judgment_revision=REV)]
        else:
            records = [grade(ctx, row, value, state=state, occurred_at=when) for value in (0, 1)]
            records.extend(_unavailable(ctx, row, event, reason) for reason in reasons)
        for record in records:
            assert record.evidence == event
            cases.append(((state, when), record))

    # Ordered pairs include both delivery orders and every valid state/result combination.
    for (left, a), (right, b) in itertools.product(cases, repeat=2):
        assert (left == right) == (a.evidence.evidence_digest == b.evidence.evidence_digest)
        witnessed = {key for key in (left, right) if key[0] != "recorder_gap"}
        grades = [r for r in (a, b) if r.result.kind != "unavailable"]
        if len(witnessed) > 1 or (len(grades) == 2 and a.result != b.result):
            with pytest.raises(MetricEvidenceError, match="^evidence_conflict "):
                _reconcile(roster, (a, b))
        else:
            expected = (
                grades[0]
                if grades
                else min(
                    (a, b),
                    key=lambda r: (
                        (*reasons, "recorder_gap").index(r.result.reason),
                        r.score_digest,
                    ),
                )
            )
            assert _reconcile(roster, (a, b)) == (expected,)


@pytest.mark.parametrize("source,scope", itertools.product(SOURCES, SCOPES))
def test_replay_selection_is_independent_of_delivery_order(source, scope):
    ctx = context(source, scope)
    a, b = [admission(ctx, i) for i in range(2)]
    hit, miss = grade(ctx, a), grade(ctx, a, 0)
    unavailable = [
        _unavailable(ctx, a, hit.evidence, reason)
        for reason in (
            "unverified",
            "missing_reference",
            "scorer_unavailable",
            "infrastructure_failure",
        )
    ]
    unavailable.extend(
        grade(ctx, a, state="recorder_gap", occurred_at=when) for when in (END, CLOSE)
    )
    for left, right in itertools.product([hit, *unavailable], repeat=2):
        expected = min(
            (left, right),
            key=lambda g: (
                (
                    "graded",
                    "unverified",
                    "missing_reference",
                    "scorer_unavailable",
                    "infrastructure_failure",
                    "recorder_gap",
                ).index(getattr(g.result, "reason", "graded")),
                g.score_digest,
            ),
        )
        winner = sample(ctx, [a], [expected])
        doc = json.loads(metric_sample_to_json(winner))
        doc["contributions"] = [s.model_dump(mode="json") for s in (left, right)]
        assert metric_sample_from_json(json.dumps(doc)) == winner
        assert reduce_metric([right, left], manifest=winner.manifest) == reduce_metric(winner)
    for order in itertools.permutations([hit, miss, unavailable[0]]):
        with pytest.raises(MetricEvidenceError, match="evidence_conflict"):
            sample(ctx, [a], order)
    for state in ("recorder_gap", "confirmed_absence"):
        for event_id in ("placeholder", None):
            records = [grade(ctx, row, 0, state=state, source_event_id=event_id) for row in (a, b)]
            report = reduce_metric(sample(ctx, [a, b], records))
            assert report.scored == (2 if state == "confirmed_absence" else 0)


@pytest.mark.parametrize("source,scope", itertools.product(SOURCES, SCOPES))
def test_judgment_and_namespace_contract(source, scope):
    ctx = context(source, scope)
    row = admission(ctx, 0)
    event = capture(ctx, row)
    called = []
    with pytest.raises(MetricEvidenceError, match="judgment_mismatch"):
        score_metric_unit(
            ctx, row, event, scorer=lambda *_: called.append(True), judgment_revision=OTHER
        )
    assert not called
    for key, value in (
        ("grant_revision", OTHER),
        ("judgment_revision", OTHER),
        ("source_namespace", "new-pin"),
    ):
        updated = MetricContextV1.model_validate(ctx.model_dump() | {key: value})
        changed = capture(updated, row)
        assert (changed.deduplication_key == event.deduplication_key) == (key != "source_namespace")
        assert changed.capture_revision == event.capture_revision


@pytest.mark.parametrize("source,scope", itertools.product(SOURCES, SCOPES))
def test_assignment_functions_do_not_depend_on_recording(source, scope):
    raw = context(source, scope).model_dump()
    decision = raw["definition"]["decision"]
    decision.update(
        independent_unit="family",
        stratum_field="segment",
        strata=[dict(id=name, weight="0.5") for name in ("alpha", "beta")],
    )
    raw["fields"].update(family="text", segment="text")
    raw["definition"]["source"]["evidence_fields"] += ("family", "segment")
    ctx = MetricContextV1.model_validate(raw)
    a, b = [
        admission(ctx, i).model_copy(update={"group_id": "pair", "stratum": "alpha"})
        for i in range(2)
    ]
    base = sample(ctx, [a], [])
    _invalid_roster(base, [a, b.model_copy(update={"stratum": "beta"})], "assignment_mismatch")
    if a.trial:
        repeat = a.model_copy(
            update={
                "trial": a.trial.model_copy(update={"repeat": 1, "scheduled_id": "again"}),
                "group_id": "other",
            }
        )
        _invalid_roster(base, [a, repeat], "assignment_mismatch")
    for name in ("family", "question"):
        decision["stratum_field"] = name
        alias = MetricContextV1.model_validate(raw)
        for state in ("observed", "recorder_gap", "confirmed_absence"):
            with pytest.raises(MetricEvidenceError, match="assignment_mismatch"):
                capture(alias, a, state)


def test_every_evidence_boundary_uses_the_intake_index(monkeypatch):
    from cayu.evals.metric_evidence import _IntakeIndex

    ctx = context(scope="trial")
    row = admission(ctx, 0)
    observed = grade(ctx, row)
    batch = sample(ctx, [row], [observed])
    data = metric_sample_to_json(batch)
    original = _IntakeIndex.__init__

    def refuse(*args):
        raise MetricEvidenceError("index_refusal")

    monkeypatch.setattr(_IntakeIndex, "__init__", refuse)
    for call in (
        lambda: metric_intake_fingerprint(ctx, [row]),
        lambda: MetricManifestV1.model_validate(batch.manifest),
        lambda: capture(ctx, row),
        lambda: score_metric_unit(ctx, row, observed.evidence, judgment_revision=REV),
        lambda: validate_metric_sample(batch),
        lambda: metric_sample_from_json(data),
        lambda: metric_sample_to_json(batch),
        lambda: reduce_metric(batch),
        lambda: reduce_metric(batch.contributions, manifest=batch.manifest),
    ):
        with pytest.raises(ValueError, match="index_refusal"):
            call()

    monkeypatch.setattr(_IntakeIndex, "__init__", original)
    batch = sample(ctx, [admission(ctx, i) for i in range(3)], [observed])

    def marked(index, *args):
        original(index, *args)
        index.groups, index.scheduled_trials, index.repeated_trials = 1, 2, 2

    monkeypatch.setattr(_IntakeIndex, "__init__", marked)
    report = reduce_metric(batch)
    assert (report.groups, report.scheduled_trials, report.repeated_trials) == (1, 2, 2)


@pytest.mark.parametrize("source", SOURCES)
def test_pair_coordinates_are_independent_of_arm_and_schedule(source):
    ctx = context(source, "trial")
    row = admission(ctx, 0)

    def coordinates(arm, **changes):
        subject = ctx.subject.model_copy(update={"role": arm})
        assigned = ctx.model_copy(update={"subject": subject})
        trial = row.trial.model_copy(update={"arm": arm, "scheduled_id": arm, **changes})
        panel = manifest(assigned, [row.model_copy(update={"trial": trial})])
        return next(iter(panel._intake.by_key.values())).pair

    pair = coordinates("candidate")
    assert pair == (("case-0", 0, row.unit_id), REV)
    for arm in ("seed", "incumbent"):
        assert coordinates(arm) == pair
        assert coordinates(arm, conditions=OTHER) != pair
        assert coordinates(arm, repeat=1) != pair


@pytest.mark.parametrize("state", ("confirmed_absence", "recorder_gap"))
def test_no_event_has_no_placeholder_identity(state):
    ctx = context("connection")
    row = admission(ctx, 0)
    absent = MetricEvidenceV1.capture(
        ctx, row, state=state, occurred_at=END, provenance=REV, view=None, outcome=None
    )
    assert absent == capture(ctx, row, state, source_event_id="placeholder")
    assert absent.source_event_id is None


@pytest.mark.parametrize("scope,source", itertools.product(SCOPES, SOURCES))
def test_replay_of_an_admission_is_idempotent(scope, source):
    ctx = context(source, scope)
    row = admission(ctx, 0)
    bundle = sample(ctx, [row], [grade(ctx, row)])
    assert metric_intake_fingerprint(ctx, [row, row]) == bundle.manifest.closure.roster_digest
    doc = json.loads(metric_sample_to_json(bundle))
    doc["manifest"]["roster"] *= 2
    assert metric_sample_from_json(json.dumps(doc)) == bundle
    changed = row.model_copy(update={"proof": OTHER})
    _invalid_roster(bundle, [row, changed], "duplicate_admission")
    if row.trial:
        changed = row.model_copy(
            update={"trial": row.trial.model_copy(update={"conditions": OTHER})}
        )
        _invalid_roster(bundle, [row, changed], "duplicate_admission")


def test_evidence_survives_objective_edits_only():
    ctx = context()
    row = admission(ctx, 0)
    hit = grade(ctx, row)
    for key, value in (("display_name", "Updated"), ("target", "0.8"), ("meaning", "Another task")):
        raw = ctx.model_dump()
        raw["definition"][key] = value
        changed = MetricContextV1.model_validate(raw)
        if key == "meaning":
            with pytest.raises(MetricEvidenceError, match="measurement_mismatch"):
                sample(changed, [row], [hit])
        else:
            assert hit == grade(changed, row)
            assert reduce_metric(sample(changed, [row], [hit])).value.decimal == "1"


def test_all_observation_disputes_precede_grade_selection(monkeypatch):
    from cayu.evals import metric_evidence

    ctx = context()
    rows = [admission(ctx, i) for i in range(3)]
    records = [grade(ctx, row, occurred_at=when) for row in rows for when in (END, CLOSE)]
    base = sample(ctx, rows, [])
    doc = json.loads(metric_sample_to_json(base))
    monkeypatch.setattr(metric_evidence, "_check_result", lambda *_: pytest.fail("read a grade"))
    for order in (records, records[::-1]):
        doc["contributions"] = [s.model_dump(mode="json") for s in order]
        for run in (
            lambda order=order: reduce_metric(order, manifest=base.manifest),
            lambda: metric_sample_from_json(json.dumps(doc)),
        ):
            with pytest.raises(MetricEvidenceError) as caught:
                run()
            error = caught.value
            assert error.code == "evidence_conflict"
            assert error.unit_ids == tuple(r.unit_id for r in rows)
            assert "private" not in str(error)


def test_correctness_denominator_includes_missing_units_and_aggregate_checks():
    ctx = context(reducer="correctness")
    a, _ = rows = [admission(ctx, i) for i in range(2)]
    result = reduce_metric(sample(ctx, rows, [builtin(ctx, a, **outcome(0))]))
    assert result.status == "incomplete" and result.denominator_total.decimal == "2"
    for key, bad in (
        ("scored", 99),
        ("observed", 0),
        ("missing", {}),
        ("groups", 3),
        ("status", "measured"),
        ("verified_correct", 2),
        ("coverage", dict(numerator="3", denominator="2", decimal="1.5")),
    ):
        with pytest.raises(MetricEvidenceError) as caught:
            type(result).model_validate(result.model_dump() | {key: bad})
        assert caught.value.code == "inconsistent_aggregate"


def test_sample_path_must_be_regular(tmp_path):
    import os

    pipe = tmp_path / "pipe"
    os.mkfifo(pipe)
    # Buffer more than the read limit so a regression fails without waiting.
    fd = os.open(pipe, os.O_RDWR | os.O_NONBLOCK)
    try:
        os.write(fd, b"x" * 16)
        from unittest.mock import patch

        import cayu.evals.metric_evidence as module

        with patch.object(module, "EVAL_CORPUS_MAX_BYTES", 8):
            for path in (pipe, tmp_path, tmp_path / "missing"):
                with pytest.raises(MetricEvidenceError) as caught:
                    load_metric_sample(path)
                assert caught.value.code == "sample_file_invalid"
                assert caught.value.field == "path" and "regular file" in caught.value.fix
    finally:
        os.close(fd)


def _wire_fields(value, path=""):
    if isinstance(value, list):
        for index, entry in enumerate(value):
            yield value, index, f"{path}[{index}]"
            yield from _wire_fields(entry, f"{path}[{index}]")
    if isinstance(value, dict):
        for key, part in value.items():
            field = f"{path}.{key}".lstrip(".")
            yield value, key, field
            yield from _wire_fields(part, field)


@pytest.mark.parametrize("reducer", ["binary_per_unit", "mean", "count", "cost", "general"])
def test_wire_faults_have_safe_actionable_paths(reducer):
    ctx = context(scope="trial", reducer=reducer, size=1)
    row = admission(ctx, 0)
    score = builtin(ctx, row, **outcome(1)) if reducer == "cost" else grade(ctx, row)
    doc = json.loads(metric_sample_to_json(sample(ctx, [row], [score])))
    for parent, key, field in list(_wire_fields(doc)):
        original = parent[key]
        # Map keys come from the sample. Report the enclosing schema field only.
        expected = field.split(".view.")[0] + ".view" if ".view." in field else field
        if ".fields." in field:
            expected = field.split(".fields.")[0] + ".fields"
        for wrong in (
            [] if ".view." in field or type(original) is bool else False,
            1.5,
            9007199254740993,
            "private\x00value",
        ):
            parent[key] = wrong
            with pytest.raises(MetricEvidenceError) as caught:
                metric_sample_from_json(json.dumps(doc))
            error = caught.value
            assert error.field == expected, (field, error)
            if isinstance(wrong, str):
                assert error.code == "invalid_text"
            assert error.code != "invalid_metric_evidence" and error.message and error.fix
            assert error.fix in str(error) and "private" not in str(error)
        parent[key] = original
        if isinstance(parent, dict):
            del parent[key]
            try:
                replayed = metric_sample_from_json(json.dumps(doc))
            except MetricEvidenceError as error:
                assert error.code != "invalid_metric_evidence" and error.fix
                if error.code != "digest_mismatch":
                    assert error.field == expected, (field, error)
            else:
                assert replayed == sample(ctx, [row], [score])
            finally:
                parent[key] = original


def test_constructor_diagnostics_and_documented_codes():
    from pathlib import Path

    from cayu.evals import metric_evidence

    for call in (lambda: MetricIntakeV1(work_id=[]), lambda: MetricIntakeV1.model_validate({})):
        with pytest.raises(MetricEvidenceError) as caught:
            call()
        assert caught.value.field == "work_id" and caught.value.fix
        assert caught.value.code in ("text_required", "field_required")
    guide = (Path(__file__).parents[2] / "docs/evals.md").read_text()
    for code in metric_evidence._REFUSALS:
        assert f"| `{code}` |" in guide


def test_batch_diagnostics_locate_bad_grade_and_late_event():
    ctx = context()
    rows = [admission(ctx, i) for i in range(2)]
    first = grade(ctx, rows[0])
    second = grade(ctx, rows[1])
    late = grade(ctx, rows[1], occurred_at="2026-01-01T00:00:03Z")
    for bad, expected in (
        (second.model_copy(update={"score_digest": OTHER}), "score_digest"),
        (late, "evidence.occurred_at"),
    ):
        with pytest.raises(MetricEvidenceError) as caught:
            sample(ctx, rows, [first, bad])
        assert caught.value.field == f"contributions[1].{expected}"


@pytest.mark.parametrize(
    "field",
    ["observer_revision", "mapping_revision", "dependency_revision", "dataset_revision", "fields"],
)
def test_capture_binding_refuses_changed_execution_terms(field):
    ctx = context()
    row = admission(ctx, 0)
    original = grade(ctx, row, view=dict(question=row.unit_id, closed=True, proposal="42"))
    new_value = dict(ctx.fields, proposal="decimal") if field == "fields" else OTHER
    changed = MetricContextV1.model_validate(ctx.model_dump() | {field: new_value})
    # The answer is valid under both schemas. Only the capture provenance differs.
    updated = grade(changed, row, view=dict(original.evidence.view))
    assert updated.evidence.deduplication_key == original.evidence.deduplication_key
    with pytest.raises(MetricEvidenceError) as caught:
        reduce_metric([original], manifest=manifest(changed, [row]))
    assert caught.value.code == "capture_mismatch"
    assert caught.value.field == f"contributions[0].evidence.capture_terms.{field}"
    assert OTHER not in str(caught.value)
    with pytest.raises(MetricEvidenceError, match="capture_mismatch"):
        score_metric_unit(changed, row, original.evidence, judgment_revision=REV)
    assert updated.evidence.capture_revision != original.evidence.capture_revision


def test_context_classification_covers_every_field_once():
    from cayu.evals.metric_evidence import _CONTEXT_BINDINGS

    classified = list(itertools.chain.from_iterable(_CONTEXT_BINDINGS.values()))
    assert len(classified) == len(set(classified))
    assert set(classified) == set(MetricContextV1.model_fields)
    assert _CONTEXT_BINDINGS["free"] == {"reducer_revision", "grant_revision"}


@pytest.mark.parametrize("scope", SCOPES)
@pytest.mark.parametrize("field", list(MetricContextV1.model_fields))
def test_context_binding_matrix(scope, field):
    from cayu.evals.metric_evidence import _CONTEXT_BINDINGS

    # The observer of a custom metric is already fixed by its declaration.
    ctx = context(scope=scope, reducer="cost" if field == "observer" else "binary_per_unit")
    row = admission(ctx, 0)
    raw = ctx.model_dump()
    if field == "subject":
        raw[field]["release"] = "another"
    elif field == "scope":
        raw[field]["serving_scope" if scope == "live" else "materialization"] = "another"
    elif field == "definition":
        raw[field]["meaning"] = "New measurement"
    elif field == "fields":
        raw[field]["proposal"] = "decimal"
    elif field in ("observer", "source_namespace"):
        raw[field] = "another"
    else:
        raw[field] = OTHER
    changed = MetricContextV1.model_validate(raw)
    assert [k for k in type(ctx).model_fields if getattr(ctx, k) != getattr(changed, k)] == [field]
    original = (
        builtin(ctx, row, **outcome(0))
        if field == "observer"
        else grade(ctx, row, view=dict(question=row.unit_id, closed=True, proposal="42"))
    )
    new = capture(changed, row, view=original.evidence.view, outcome=original.evidence.outcome)
    (binding,) = [role for role, names in _CONTEXT_BINDINGS.items() if field in names]
    assert (new.deduplication_key != original.evidence.deduplication_key) == (
        binding == "unit" or field == "definition"
    )
    assert (new.capture_revision != original.evidence.capture_revision) == (binding == "capture")
    if binding == "free":
        assert original.evidence == new
        assert sample(changed, [row], [original]).contributions == (original,)
    else:
        code = {
            "unit": "unmatched_evidence",
            "grade": "judgment_mismatch"
            if field == "judgment_revision"
            else "measurement_mismatch",
            "capture": "measurement_mismatch" if field == "definition" else "capture_mismatch",
        }[binding]
        _check_grades_for_context(changed, row, original, code)


def _check_grades_for_context(ctx, row, original, code):
    empty = sample(ctx, [row], [])
    doc = json.loads(metric_sample_to_json(empty))
    doc["contributions"] = [original.model_dump(mode="json")]
    for run in (
        lambda: sample(ctx, [row], [original]),
        lambda: reduce_metric([original], manifest=empty.manifest),
        lambda: metric_sample_from_json(json.dumps(doc)),
    ):
        with pytest.raises(MetricEvidenceError) as caught:
            run()
        assert caught.value.code == code


def test_each_free_term_preserves_the_exact_record():
    ctx = context()
    row = admission(ctx, 0)
    original = grade(ctx, row)
    for section, field, value in (
        ("definition", "target", "0.8"),
        ("definition", "display_name", "Another label"),
        ("definition", "minimum_gain", "0.04"),
        ("definition", "baseline", dict(kind="sample", sample="other")),
        ("definition", "decision", ctx.definition.decision.model_dump() | {"risk": "0.1"}),
        ("scope", "start", "2025-12-31T23:59:59Z"),
        ("scope", "end", CLOSE),
    ):
        raw = ctx.model_dump()
        raw[section][field] = value
        changed = MetricContextV1.model_validate(raw)
        assert changed != ctx
        assert grade(changed, row) == original
        assert reduce_metric(sample(changed, [row], [original])).value.decimal == "1"


def test_capture_terms_and_digest_must_agree():
    ctx = context()
    row = admission(ctx, 0)
    event = capture(ctx, row)
    for field in ("capture_terms", "capture_revision"):
        raw = event.model_dump()
        if field == "capture_terms":
            raw[field]["observer_revision"] = OTHER
        else:
            raw[field] = OTHER
        with pytest.raises(MetricEvidenceError) as caught:
            MetricEvidenceV1.model_validate(raw)
        assert caught.value.code == "digest_mismatch"
        assert caught.value.field == "capture_revision"


def test_status_precedence_for_every_combination():
    from fractions import Fraction

    from cayu.evals.metric_reduction import _status

    # Include even mutually exclusive conditions to pin every pair in isolation.
    for flags in itertools.product((False, True), repeat=5):
        unknown, empty, missing, zero, outside = flags
        expected = next(
            name
            for name, applies in (
                ("unknown_coverage", unknown),
                ("no_eligible_work", empty),
                ("incomplete", missing),
                ("zero_denominator", zero),
                ("outside_metric_domain", outside),
                ("measured", True),
            )
            if applies
        )
        assert (
            _status(not unknown, int(not empty), missing, Fraction(not zero), outside) == expected
        )


def test_partial_ratio_preserves_totals_without_claiming_a_complete_result():
    ctx = context(reducer="general")
    a, b, c = [admission(ctx, i) for i in range(3)]
    scores = [grade(ctx, a, 5), grade(ctx, b, 0)]
    for rows, proof, expected in (
        ([a, b], True, "outside_metric_domain"),
        ([a, b, c], True, "incomplete"),
        ([a, b], False, "unknown_coverage"),
        ([a, b, c], False, "unknown_coverage"),
    ):
        report = reduce_metric(sample(ctx, rows, scores, proof=proof))
        assert report.status == expected
        assert (
            report.value.decimal,
            report.numerator_total.decimal,
            report.denominator_total.decimal,
        ) == ("2.5", "5", "2")
        assert report.missing.get("missing_observation", 0) == len(rows) - 2
        assert (report.coverage is not None) == proof
        if expected != "outside_metric_domain":
            with pytest.raises(MetricEvidenceError, match="inconsistent_aggregate status"):
                type(report).model_validate(
                    report.model_dump() | {"status": "outside_metric_domain"}
                )


def test_aggregate_rejects_a_canonical_value_that_disagrees_with_totals():
    ctx = context()
    a, b = rows = [admission(ctx, i) for i in range(2)]
    report = reduce_metric(sample(ctx, rows, [grade(ctx, a), grade(ctx, b, 0)]))
    assert report.value.decimal == "0.5"
    changed = report.model_dump() | {"value": dict(numerator="1", denominator="4", decimal="0.25")}
    with pytest.raises(MetricEvidenceError, match="inconsistent_aggregate value"):
        type(report).model_validate(changed)


@pytest.fixture(params=["sample", "grade", "evidence", "aggregate"])
def record(request):
    ctx = context(reducer="cost")
    row = admission(ctx, 0)
    score = builtin(ctx, row, **outcome(0))
    batch = sample(ctx, [row], [score])
    roots = dict(sample=batch, grade=score, evidence=score.evidence, aggregate=reduce_metric(batch))
    return roots[request.param]


def test_public_json_methods_accept_clean_records_and_keep_the_schema_closed(record, tmp_path):
    cls = type(record)
    wire = record.model_dump_json()
    path = tmp_path / "record.json"
    path.write_text(wire, encoding="utf-8")
    assert cls.model_validate_json(wire) == cls.parse_raw(wire) == cls.parse_file(path) == record
    with pytest.raises(MetricEvidenceError, match="unknown_field"):
        cls.model_validate_json('{"extra":1,' + wire[1:], strict=False, extra="ignore")


@pytest.mark.parametrize("fault", ["first", "last", "same", "padding", "integer", "float", "text"])
def test_all_json_entry_points_refuse_the_same_wire_faults(record, fault, tmp_path):
    from cayu.evals import metric_evidence

    cls = type(record)
    raw = record.model_dump_json()
    field, value = ("eligible", "1") if hasattr(record, "eligible") else ("cost_micros", "300000")
    member = f'"{field}":{value}'
    other = f'"{field}":999999'
    changed, code = {
        "first": (f"{other},{member}", "invalid_json"),
        "last": (f"{member},{other}", "invalid_json"),
        "same": (f"{member},{member}", "invalid_json"),
        "integer": (f'"{field}":9007199254740993', "invalid_number"),
        "float": (f'"{field}":1.0', "invalid_number"),
        "text": (f'"{field}":"\\u0000"', "invalid_text"),
        "padding": (member, "sample_too_large"),
    }[fault]
    assert raw.count(member) == 1
    bad = raw.replace(member, changed).encode()
    if fault == "padding":
        bad = b" " * metric_evidence.EVAL_CORPUS_MAX_BYTES + bad
    path = tmp_path / "record.json"
    path.write_bytes(bad)
    readers = [cls.model_validate_json, cls.parse_raw, lambda _: cls.parse_file(path)]
    if cls is MetricSampleV1:
        readers.extend([metric_sample_from_json, lambda _: load_metric_sample(path)])
    for read in readers:
        with pytest.raises(MetricEvidenceError, match=code):
            read(bad)


def test_every_root_checks_normalized_size(record, monkeypatch):
    from cayu.evals import metric_evidence

    cls = type(record)
    if hasattr(record, "eligible"):
        record = cls.model_validate(
            record.model_dump() | {"spend": record.spend.model_dump() | {"workload": "0"}}
        )
        optional, shorter = b'"workload":"0"', b'"workload":0'
    else:
        ctx = context()
        row = admission(ctx, 0)
        gap = grade(ctx, row, state="recorder_gap")
        record = next(
            r for r in (gap, gap.evidence, sample(ctx, [row], [gap])) if isinstance(r, cls)
        )
        optional, shorter = b'"source_event_id":null,', b""
    wire = record.model_dump_json().encode()
    compact = wire.replace(optional, shorter)
    assert len(compact) < len(wire)
    assert cls.model_validate_json(bytearray(compact)) == record
    monkeypatch.setattr(metric_evidence, "EVAL_CORPUS_MAX_BYTES", len(compact))
    with pytest.raises(MetricEvidenceError, match="sample_too_large"):
        cls.model_validate_json(compact)


@pytest.mark.parametrize("scope", SCOPES)
def test_disputes_identify_all_and_only_admissions_in_the_failing_phase(scope):
    ctx = context(scope=scope)
    first = admission(ctx, 0)
    update = (
        {"work_id": "another"}
        if scope == "live"
        else {"trial": first.trial.model_copy(update={"scheduled_id": "another", "repeat": 1})}
    )
    rows = [first, first.model_copy(update=update)]
    scores = [grade(ctx, row, source_event_id=str(i)) for i, row in enumerate(rows)]
    base = sample(ctx, rows, scores)
    for faults in itertools.product(["none", "observation", "grade"], repeat=2):
        if faults == ("none", "none"):
            continue
        phase = "observation" if "observation" in faults else "grade"
        expected = tuple(
            sorted(scores[i].evidence.deduplication_key for i, f in enumerate(faults) if f == phase)
        )
        changes = [
            grade(
                ctx,
                rows[i],
                0,
                source_event_id=str(i),
                occurred_at=CLOSE if f == "observation" else END,
            )
            for i, f in enumerate(faults)
            if f != "none"
        ]
        for records in (scores + changes, (scores + changes)[::-1]):
            doc = base.model_dump(mode="json") | {
                "contributions": [s.model_dump(mode="json") for s in records]
            }
            for run in (
                lambda records=records: reduce_metric(records, manifest=base.manifest),
                lambda records=records: MetricSampleV1.create(base.manifest, records),
                lambda doc=doc: metric_sample_from_json(json.dumps(doc)),
            ):
                with pytest.raises(MetricEvidenceError, match="evidence_conflict") as caught:
                    run()
                error = caught.value
                assert error.unit_ids == (first.unit_id,)
                assert error.admission_keys == expected
                assert all(
                    key not in str(error) + repr(error) for key in (*expected, first.unit_id)
                )


def test_guide_builds_first_answer_and_cost_samples(monkeypatch, tmp_path):
    guide = (Path(__file__).parents[2] / "docs/evals.md").read_text(encoding="utf-8")
    before, after = guide.split('id = "custom.first_ready"', 1)
    declaration = (
        before.rsplit("```toml\n", 1)[1] + 'id = "custom.first_ready"' + after.split("```", 1)[0]
    )
    monkeypatch.chdir(tmp_path)
    Path("metrics.toml").write_text(declaration, encoding="utf-8")
    code = (
        guide.split("##### Record a first answer", 1)[1]
        .split("```python\n", 1)[1]
        .split("```", 1)[0]
    )
    example = {}
    exec(compile(code, "docs/evals.md", "exec"), example)
    assert example["ready"].value.decimal == "1"
    assert example["cost"].value.decimal == "0.3"


@pytest.mark.parametrize("fault", ["clean", "duplicate", "padding"])
def test_implicit_json_cannot_construct_evidence_records(record, fault):
    from pydantic import Json, RootModel, TypeAdapter, ValidationError, create_model

    from cayu.evals import metric_evidence

    root = type(record)
    raw = record.model_dump_json()
    if fault == "duplicate":
        key = "eligible" if hasattr(record, "eligible") else "cost_micros"
        member = f'"{key}":'
        assert raw.count(member) == 1
        raw = raw.replace(member, member + "999999," + member)
    if fault == "padding":
        raw = " " * metric_evidence.EVAL_CORPUS_MAX_BYTES + raw
    single = create_model("Single", item=(root, ...))
    many = create_model("Many", items=(list[root], ...))
    for read, payload in (
        (TypeAdapter(root).validate_json, raw),
        (TypeAdapter(list[root]).validate_json, "[" + raw + "]"),
        (single.model_validate_json, '{"item":' + raw + "}"),
        (many.model_validate_json, '{"items":[' + raw + "]}"),
        (RootModel[root].model_validate_json, raw),
        (TypeAdapter(Json[root]).validate_python, raw),
    ):
        with pytest.raises(ValidationError, match="model_validate_json"):
            read(payload)


def test_trusted_python_inputs_remain_separate_from_string_validation(record):
    from pydantic import RootModel, TypeAdapter, ValidationError, create_model

    root = type(record)
    data = record.model_dump(mode="json")
    adapter = TypeAdapter(root)
    host = create_model("Host", item=(root, ...), items=(list[root], ...))
    assert root.model_validate(data) == adapter.validate_python(data) == record
    assert RootModel[root].model_validate(data).root == record
    parsed = host.model_validate({"item": data, "items": [data]})
    assert parsed.item == parsed.items[0] == record
    assert root.model_validate_json(record.model_dump_json().encode()) == record
    if root is MetricSampleV1:
        assert reduce_metric(data["contributions"], manifest=data["manifest"]) == reduce_metric(
            record
        )
    for read in (adapter.validate_strings, root.model_validate_strings):
        with pytest.raises(ValidationError, match="model_validate_json"):
            read(data)


def test_forwarding_constructors_receive_trusted_python_data(record):
    from pydantic import BaseModel, TypeAdapter

    from cayu.evals import metric_evidence

    root = type(record)

    class Forwarded(root):
        def __init__(self, **data):
            super().__init__(**data)

    class Host(BaseModel):
        item: root

        def __init__(self, **data):
            super().__init__(**data)

    # The constructor receives a dictionary after duplicate keys and padding have gone.
    raw = record.model_dump_json().encode()
    key = b'"eligible":' if hasattr(record, "eligible") else b'"cost_micros":'
    duplicate = raw.replace(key, key + b"999999," + key, 1)
    padded = b" " * metric_evidence.EVAL_CORPUS_MAX_BYTES + raw
    for wire, code in ((duplicate, "invalid_json"), (padded, "sample_too_large")):
        assert Host.model_validate_json(b'{"item":' + wire + b"}").item == record
        assert TypeAdapter(Forwarded).validate_json(wire).model_dump() == record.model_dump()
        with pytest.raises(MetricEvidenceError, match=code):
            Forwarded.model_validate_json(wire)

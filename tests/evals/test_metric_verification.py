"""Saved comparisons replay from strict JSON, including local diagnostic findings."""

import json
from pathlib import Path

import pytest
from test_metric_comparison import check_error, documents, fixture, panel, two

from cayu import evals as ev
from cayu.evals.corpus import EVAL_CORPUS_MAX_BYTES


@pytest.mark.parametrize("scope", ["trial", "live"])
def test_archived_report_matches_full_replay(scope):
    verify = ev.verify_metric_comparison_v1
    saved = (
        Path(__file__).parent / "fixtures" / "metric_comparison_v1" / f"{scope}.json"
    ).read_bytes()
    plan, evidence = (
        fixture()
        if scope == "trial"
        else documents(
            [panel(r, [i] * 10, scope="live", prefix=r) for i, r in enumerate(("old", "new"))]
        )
    )
    assert ev.compare_metrics(plan, evidence).to_json() == saved
    report = verify(saved, plan.to_json(), evidence.to_json())
    assert report.to_json() == saved
    assert report.provenance == "local_unverified"

    # Whitespace, object order and an omitted default do not change the canonical report.
    data = json.loads(saved)
    del data["gain"]["message"]
    reformatted = json.dumps(dict(reversed(data.items())), indent=2)
    assert verify(reformatted, plan.to_json(), evidence.to_json()).to_json() == saved


def test_unchanged_proof_cannot_hide_report_edits():
    verify = ev.verify_metric_comparison_v1
    plan, evidence = two([0], [1])
    report = ev.compare_metrics(plan, evidence)
    original = json.loads(report.to_json())
    for edit in (
        {"host_checks": original["host_checks"][::-1]},
        {"host_checks": [*original["host_checks"], "issue_order"]},
        {"gain": dict(original["gain"], status="pass")},
        {"gain": dict(original["gain"], message="private text")},
        {"ties": 1},
        {"checks": []},
        {"spend": dict(original["spend"], decimal="1", numerator="1", denominator="1")},
    ):
        saved = json.dumps(original | edit)
        assert ev.MetricComparisonV1.model_validate_json(saved).proof_digest == report.proof_digest
        error = check_error(
            "comparison_mismatch",
            "saved",
            lambda saved=saved: verify(saved, plan.to_json(), evidence.to_json()),
        )
        assert "private text" not in str(error)


def test_each_document_uses_the_strict_reader():
    verify = ev.verify_metric_comparison_v1
    plan, evidence = two([0], [1])
    documents = [ev.compare_metrics(plan, evidence).to_json(), plan.to_json(), evidence.to_json()]
    for i, role in enumerate(("saved", "plan", "evidence")):
        raw = documents[i]
        for bad, code, suffix in (
            (b'{"schema_version":1,' + raw[1:], "invalid_json", ""),
            (b'{"extra":1,' + raw[1:], "unknown_field", ""),
            (
                json.dumps(dict(json.loads(raw), schema_version=2)),
                "invalid_choice",
                ".schema_version",
            ),
            (raw.ljust(EVAL_CORPUS_MAX_BYTES + 1), "sample_too_large", ""),
            (json.loads(raw), "invalid_json", ""),
            (b'{"extra":9007199254740993,' + raw[1:], "invalid_number", ""),
            (b"\xff", "invalid_json", ""),
        ):
            args = documents.copy()
            args[i] = bad
            check_error(code, role + suffix, lambda args=args: verify(*args))


def test_replay_binds_inputs_and_preserves_blocked_results():
    verify = ev.verify_metric_comparison_v1
    plan, evidence = two([None], [1])
    saved = ev.compare_metrics(plan, evidence).to_json()
    assert verify(saved, plan.to_json(), evidence.to_json()).gain.status == "blocked"
    # Changing a check produces a different comparison for the same frozen plan.
    changed = evidence.model_copy(update={"checks": {"safety": False}})
    check_error(
        "comparison_mismatch", "saved", lambda: verify(saved, plan.to_json(), changed.to_json())
    )
    other, _ = two([0, 0], [1, 1])
    check_error(
        "digest_mismatch", "plan_digest", lambda: verify(saved, other.to_json(), evidence.to_json())
    )


def test_canonical_encoding_failure_on_either_report_stops_verification():
    from unittest.mock import patch

    from cayu.evals import metric_evidence, metric_exact

    plan, evidence = two([0], [1])
    args = ev.compare_metrics(plan, evidence).to_json(), plan.to_json(), evidence.to_json()

    # Both inputs already fit the reader limit. Exercise each encoder's refusal
    # independently, without changing the limits while reading the documents.
    for fail_at in (1, 2):
        calls = 0

        def encode(record, fail_at=fail_at):
            nonlocal calls
            calls += 1
            if calls == fail_at:
                with patch.object(metric_evidence, "EVAL_CORPUS_MAX_BYTES", 1):
                    return metric_evidence._wire(record)
            return metric_evidence._wire(record)

        with patch.object(metric_exact, "_wire", encode):
            check_error("sample_too_large", "$", lambda: ev.verify_metric_comparison_v1(*args))


def test_result_is_the_recomputed_record(monkeypatch):
    from cayu.evals import metric_comparison

    plan, evidence = two([0], [1])
    replay = ev.compare_metrics(plan, evidence)
    monkeypatch.setattr(metric_comparison, "compare_metrics", lambda *_: replay)
    assert (
        ev.verify_metric_comparison_v1(replay.to_json(), plan.to_json(), evidence.to_json())
        is replay
    )

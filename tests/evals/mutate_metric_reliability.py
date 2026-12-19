"""Run with uv run python tests/evals/mutate_metric_reliability.py.

Delete every executable statement in both helpers, then change individual
decisions and arithmetic. Run the original tests first. Replay each mutation
against tests that exercised it, without changing the checkout.
"""

from __future__ import annotations

import ast
import copy
import inspect
from unittest.mock import patch

import pytest
import test_metric_binding as binding
import test_metric_qualification as panel
import test_metric_timeline as timeline

from cayu.evals import metric_qualification as subject


def variants(fn):
    source, first = inspect.getsourcelines(fn)
    tree = ast.parse("".join(source))
    for node in ast.walk(tree):
        if not isinstance(node, ast.stmt) or isinstance(node, ast.FunctionDef):
            continue
        # A complete statement includes its continuations and comprehensions.
        changed = copy.deepcopy(tree, {id(node): ast.copy_location(ast.Pass(), node)})
        yield f"delete {first + node.lineno - 1}", changed
    for old, new in (
        ("(e.reference, e.stronger)", "(e.reference,)"),
        ("(*panel, e.baseline)", "panel"),
        ("(*o.attempts, *o.requests)", "o.attempts"),
        ("(*o.attempts, *o.requests)", "o.requests"),
        ("i < p.protocol.repeats", "i <= p.protocol.repeats"),
        ("and i not in series", "or i not in series"),
        ("i != 0 or", "i == 0 or"),
        ("[v[i] for", "[v[0] for"),
        ("outputs.pop(", "outputs.get("),
        ("max(p.prepared_at, event.occurred_at)", "p.prepared_at"),
        ("max(p.prepared_at, event.occurred_at)", "event.occurred_at"),
        ("= label.label", "= not label.label"),
        ("(e.admission.reference, e.admission.stronger)", "(e.admission.reference,)"),
        ("any(s.manifest.closure", "all(s.manifest.closure"),
        ("any(key not in", "all(key not in"),
        ("None in grades[key]", "grades[key][0] is None"),
        ("stop, stop, missing", "stop, stop, 1"),
        ("all(grades[k][0]", "any(grades[k][0]"),
        ("grades[k][0] ==", "grades[k][-1] =="),
        ("any(len(set(", "all(len(set("),
        ("len(set(grades[k])) > 1", "grades[k][0] != grades[k][1]"),
        ("F(p.protocol.cell_risk[cell]) / 2", "F(p.protocol.cell_risk[cell])"),
        ("weight, (F(k, n)", "F(1,len(data)), (F(k, n)"),
        ("upper=upper", "upper=not upper"),
        ("any(any(cell)", "all(any(cell)"),
        ("any(any(cell)", "any(all(cell)"),
        ("p.protocol.max_disagreement, True", "p.protocol.min_agreement, True"),
        ("p.protocol.min_agreement, False", "p.protocol.max_disagreement, False"),
        ("r * (r - 1)", "r * r"),
        ("r * len(keys)", "r"),
        ("(n - 1) if n > 1", "n if n > 1"),
        ("n > 1 else None", "n > 1 else F(0)"),
    ):
        text = "".join(source)
        if old in text and (old != "(e.reference, e.stronger)" or fn.__name__ == "_grades"):
            yield old + " -> " + new, ast.parse(text.replace(old, new, 1))


def outcome(fn, args):
    try:
        return fn(*args)
    except subject.MetricEvidenceError as exc:
        return exc.code, exc.field


def exercise(fn):
    # Capture a control run to skip tests whose inputs cannot distinguish a
    # mutant. Only a failure of the actual test counts as detecting a change.
    cases = {}
    for test in (
        panel.test_one_case_has_no_sample_variance_between_cases,
        panel.test_stratified_reliability_uses_each_label_against_repeat_zero,
        panel.test_both_outputs_must_match_their_own_label,
        panel.test_missing_labels_and_grades_count_distinct_cases,
        panel.test_exact_repeat_series,
        panel.test_attempt_or_request_in_any_sample,
        panel.test_regrade_only_the_stronger_output,
        panel.test_case_level_reliability_and_label_index,
        panel.test_either_output_and_any_repeat,
        panel.test_one_changed_repeat_in_one_stratum_fails_deterministic_grading,
        timeline.test_labels_cannot_cite_future_outputs_even_after_design,
        panel.test_plan_links,
        binding.test_single_blind_case_is_never_ten_independent_cases,
        timeline.test_calibration_times_follow_each_digest,
    ):
        calls = []

        def record(*args, calls=calls):
            calls.append(args)
            return fn(*args)

        with patch.object(subject, fn.__name__, record):
            test()
        cases[test] = [(args, outcome(fn, args)) for args in calls]
    for description, tree in variants(fn):
        namespace = vars(subject).copy()
        exec(compile(tree, inspect.getfile(fn), "exec"), namespace)
        mutant = namespace[fn.__name__]
        for test, examples in cases.items():
            try:
                if all(outcome(mutant, args) == expected for args, expected in examples):
                    continue
            except Exception:
                pass  # Confirm with the public entry point below.
            with patch.object(subject, fn.__name__, mutant):
                try:
                    test()
                except (Exception, pytest.fail.Exception) as error:
                    print("caught", description, test.__name__, type(error).__name__, flush=True)
                    break
        else:
            print("survived", fn.__name__, description, flush=True)
            yield description


if __name__ == "__main__":
    survivors = [s for fn in (subject._grades, subject._reliability) for s in exercise(fn)]
    if survivors:
        raise SystemExit(f"Undetected changes: {survivors}")

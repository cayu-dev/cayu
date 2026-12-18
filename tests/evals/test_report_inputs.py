"""Every report must preserve inputs even when collecting their names fails."""

from __future__ import annotations

import json
import sys
from argparse import Namespace

import pytest

from cayu.cli.metrics import run_metrics
from cayu.cli.objectives import run_objectives
from cayu.evals.metric_validation import MetricDeclarationError

_REFUSED = "Fix the declaration or run again without --output."
_PROJECT = """[tool.cayu.improvement]
objectives = "goals.toml"
metrics = "m.toml"
eval_targets = ["checks:run"]
corpora = ["cases"]
benchmark_packages = ["bench"]
evaluator_only_paths = ["private"]
[tool.cayu.improvement.host_scorers."checks:run"]
entry_point = "score:grade"
withheld = [
  "answers",
]
[tool.cayu.improvement.held_out."checks:run"]
split = "split"
"""
_GOALS = 'schema_version=1\n[mutable_surfaces]\nbody_paths=["prompt.txt"]\n'
_METRICS = '[[metrics]]\nsource.eval_target="extra:run"\n'


def _args(root, output=None, mode="json"):
    return Namespace(project=str(root), output=str(output) if output else None, output_format=mode)


def _prepare(root):
    (root / "pyproject.toml").write_text(_PROJECT)
    (root / "goals.toml").write_text(_GOALS)
    (root / "m.toml").write_text(_METRICS)
    for name in (
        "checks.py",
        "score.py",
        "extra.py",
        "prompt.txt",
        "cases",
        "split",
        "answers",
        "private/one",
        "bench/benchmark.json",
        "bench/data",
        "data/c.json",
        "data/d.json",
        "zqonly/mod.py",
        "sealed/one",
        "alternate.toml",
        "report",
    ):
        path = root / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"original")


def _snapshot(path):
    if not path.exists():
        return None
    stat = path.stat()
    return path.read_bytes(), stat.st_mtime_ns, stat.st_ino


def _assert_inexact(root, targets, capsys):
    for command in (run_metrics, run_objectives):
        for mode in ("json", "table"):
            assert command(_args(root, mode=mode)) == 2
            terminal = capsys.readouterr()
            for target in targets:
                before = _snapshot(target)
                assert command(_args(root, target, mode)) == 2
                result = capsys.readouterr()
                assert _snapshot(target) == before
                if mode == "json":
                    actual, expected = json.loads(result.out), json.loads(terminal.out)
                    message = actual["error"]["message"]
                    if "error" in expected:
                        assert message.startswith(expected["error"]["message"])
                        actual["error"]["message"] = expected["error"]["message"]
                    else:
                        del actual["error"]
                    assert actual == expected
                else:
                    assert result.out == terminal.out
                    assert result.err.startswith(terminal.err)
                    message = result.err
                assert f"The report was not written to {target}" in message
                assert _REFUSED in message


@pytest.mark.parametrize(
    ("document", "text", "target"),
    [
        ("pyproject.toml", 'objectives="goals.toml', "goals.toml"),
        ("pyproject.toml", 'objectives="goals.toml', "prompt.txt"),
        ("pyproject.toml", 'corpora=["data/c.json" "data/d.json"]', "data/d.json"),
        ("pyproject.toml", 'corpora=["data/c.json",', "data/c.json"),
        ("pyproject.toml", 'corpora=["data/c.json"] x', "data/c.json"),
        ("pyproject.toml", """evaluator_only_paths=["sealed']""", "sealed/one"),
        (
            "pyproject.toml",
            '[tool.cayu.improvement.host_scorers."checks:run"\nentry_point="score:grade"',
            "score.py",
        ),
        ("goals.toml", '[mutable_surfaces\nbody_paths=["prompt.txt"]', "prompt.txt"),
        ("m.toml", '[[metrics]]\n[metrics.source\neval_target="extra:run"', "extra.py"),
        ("pyproject.toml", '[\nmetrics="m.toml"\nbad=[', "extra.py"),
        ("m.toml", _METRICS + "a.b.c.d.e=1", "extra.py"),
        ("pyproject.toml", 'objectives="agents/..//goals.toml"', "prompt.txt"),
        ("pyproject.toml", 'objectives="goals.toml "', "prompt.txt"),
        ("pyproject.toml", r'objectives=".\\goals.toml"', "prompt.txt"),
        ("pyproject.toml", 'objectives="goals.toml"\nobjectives="alternate.toml"', "prompt.txt"),
        ("pyproject.toml", 'objectives=["goals.toml","alternate.toml"]', "prompt.txt"),
        ("pyproject.toml", 'eval_targets=[" zqonly.mod:run"]', "zqonly/mod.py"),
        ("pyproject.toml", 'eval_targets=["zqonly/mod.py:run"]', "zqonly/mod.py"),
        ("pyproject.toml", 'eval_targets=["zqonly.mod :run"]', "zqonly/mod.py"),
        ("pyproject.toml", 'metrics="missing.toml"', "missing.toml"),
        ("pyproject.toml", 'corpora=[["cases"]]', "cases"),
        ("pyproject.toml", 'corpora=[{name="cases"}]', "cases"),
        ("pyproject.toml", 'host_scorers=[{entry_point="score:grade"}]', "score.py"),
        ("pyproject.toml", 'held_out=[{split="split"}]', "split"),
        ("pyproject.toml", 'held_out."x".split="split"', "split"),
        ("pyproject.toml", 'host_scorers."x:y".withheld="answers"', "answers"),
        ("m.toml", 'metrics.source.eval_target="extra:run"', "extra.py"),
        ("m.toml", '[[metrics]]\nsource=[{eval_target="extra:run"}]', "extra.py"),
        ("m.toml", '[[metrics]]\nsource.eval_target=["extra:run"]', "extra.py"),
        ("goals.toml", 'mutable_surfaces.body_paths="prompt.txt"', "prompt.txt"),
        ("goals.toml", 'mutable_surfaces.body_paths=["prompt.txt",false]', "prompt.txt"),
    ],
)
def test_inexact_documents_refuse_every_destination(tmp_path, capsys, document, text, target):
    _prepare(tmp_path)
    if document == "pyproject.toml":
        text = "[tool.cayu.improvement]\n" + text
    (tmp_path / document).write_text(text)
    _assert_inexact(tmp_path, [tmp_path / name for name in (target, "report", "new")], capsys)


@pytest.mark.parametrize("document", ["pyproject.toml", "goals.toml", "m.toml"])
@pytest.mark.parametrize("defect", ["line", "size", "decode", "permissions"])
def test_document_read_failures(tmp_path, capsys, document, defect):
    import os

    _prepare(tmp_path)
    path = tmp_path / document
    if defect == "permissions":
        if not hasattr(os, "geteuid") or os.geteuid() == 0:
            pytest.skip("requires unprivileged read permissions")
        path.chmod(0)
    else:
        extra = {
            "line": b"#" * 10241 + b"\nbad=[",
            "size": b"#\n" * (1 << 19) + b"bad=[",
            "decode": b"#" + b"\xff" * 350000,
        }[defect]
        path.write_bytes(path.read_bytes() + extra)
    try:
        _assert_inexact(
            tmp_path, [tmp_path / "extra.py", tmp_path / "prompt.txt", tmp_path / "new"], capsys
        )
    finally:
        path.chmod(0o600)


@pytest.mark.parametrize("document", ["goals.toml", "m.toml"])
def test_oversized_declaration_refuses_file_output_even_when_parseable(tmp_path, capsys, document):
    _prepare(tmp_path)
    with (tmp_path / document).open("ab") as stream:
        stream.write(b"#" * (1 << 20))
    _assert_inexact(
        tmp_path, [tmp_path / "extra.py", tmp_path / "prompt.txt", tmp_path / "new"], capsys
    )


def test_prefix_limit_after_metric_source(tmp_path, capsys):
    from cayu.evals.metric_validation import _MAX_TABLE_PREFIXES

    _prepare(tmp_path)
    (tmp_path / "m.toml").write_text(_METRICS + "x.y=1\n" * (_MAX_TABLE_PREFIXES + 1))
    _assert_inexact(tmp_path, [tmp_path / "extra.py", tmp_path / "report"], capsys)


def test_nearer_broken_project_refuses_outer_targets(tmp_path, capsys):
    _prepare(tmp_path)
    child = tmp_path / "child"
    child.mkdir()
    (child / "pyproject.toml").write_text("bad=[\n")
    _assert_inexact(child, [tmp_path / "extra.py", tmp_path / "goals.toml", child / "new"], capsys)


@pytest.mark.parametrize(
    "state", ["readable", "bad-project", "bad-objectives", "bad-metrics", "bad-pointer"]
)
def test_exact_or_refuse_across_all_destinations(tmp_path, capsys, state):
    _prepare(tmp_path)
    # All are schema-invalid. Only the first has a complete set of inputs.
    if state == "bad-pointer":
        (tmp_path / "m.toml").write_text(_METRICS.replace("extra:run", "extra.run"))
    elif state != "readable":
        filename = {
            "bad-project": "pyproject.toml",
            "bad-objectives": "goals.toml",
            "bad-metrics": "m.toml",
        }[state]
        with (tmp_path / filename).open("a") as stream:
            stream.write("bad=[\n")
    paths = [
        tmp_path / name
        for name in (
            "pyproject.toml",
            "goals.toml",
            "m.toml",
            "checks.py",
            "extra.py",
            "score.py",
            "prompt.txt",
            "cases",
            "private/one",
            "answers",
            "split",
            "bench/data",
            "bench/benchmark.json",
            "src/checks.py",
            "report",
            "new",
        )
    ]
    if state != "readable":
        _assert_inexact(tmp_path, paths, capsys)
        return
    for command in (run_metrics, run_objectives):
        for mode in ("json", "table"):
            assert command(_args(tmp_path, mode=mode)) == 2
            terminal = capsys.readouterr()
            for target in paths:
                before = _snapshot(target)
                assert command(_args(tmp_path, target, mode)) == 2
                result = capsys.readouterr()
                if target.name in {"new", "report"}:
                    assert result.out == "" and result.err == terminal.err
                    assert target.read_text() == terminal.out
                else:
                    assert _snapshot(target) == before
                    assert "must not overwrite" in result.out + result.err


def test_each_capture_boundary_fails_closed(tmp_path, monkeypatch, capsys):
    import cayu.cli.objectives as cli

    _prepare(tmp_path)
    paths = [p for p in tmp_path.rglob("*") if p.is_file()] + [tmp_path / "new"]
    original = {p: _snapshot(p) for p in paths}
    # Use the same path through the CLI as an actual error report, including
    # the decision before open. Never let even a failing test truncate an input.
    assert run_metrics(_args(tmp_path)) == 2
    capsys.readouterr()

    def forbid_open(path):
        pytest.fail(f"attempted to open {path} during {fault}")

    monkeypatch.setattr(cli, "output_destination", forbid_open)
    seen = set()
    fault = None
    injected = False
    active = None

    def trace(frame, event, arg):
        nonlocal active, injected
        if event == "return" and frame is active:
            active = None
        if event != "call":
            return
        module = frame.f_globals.get("__name__", "")
        code = frame.f_code
        if active is None:
            if code.co_name not in {
                "_discover_improvement",
                "report_inputs",
            } or not module.startswith("cayu."):
                return
            active = frame
        caller = frame.f_back
        # Capture each Runtime call site and its direct parser, filesystem
        # and import boundaries. Distinguish the two nested document reads.
        if not (
            module.startswith("cayu.") or caller.f_globals.get("__name__", "").startswith("cayu.")
        ):
            return
        scope = frame.f_locals.get("scope") or caller.f_locals.get("scope")
        site = (code.co_qualname, caller.f_code.co_qualname, caller.f_lineno, scope)
        seen.add(site)
        if site == fault:
            injected = True
            raise error(()) if error is MetricDeclarationError else error("unavailable")

    def run(path):
        nonlocal active, injected
        active = None
        injected = False
        previous = sys.getprofile()
        try:
            sys.setprofile(trace)
            status = run_metrics(_args(tmp_path, path))
        finally:
            sys.setprofile(previous)
        result = capsys.readouterr()
        assert status == 2, (fault, path)
        return json.loads(result.out)["error"]["message"]

    # A protected path reaches the complete capture without a file open.
    assert "must not overwrite" in run(tmp_path / "prompt.txt")
    names = {site[0].split(".")[-1] for site in seen}
    assert {
        "report_inputs",
        "loads",
        "find_spec",
        "_check_table_limits",
        "_resolve_module",
        "_pointers",
        "_project_path",
        "_module_attribute",
    } <= names
    cases = 0
    sites = sorted(seen, key=str)
    for fault in sites:
        for error in (
            ValueError,
            MetricDeclarationError,
            RecursionError,
            RuntimeError,
            OSError,
            UnicodeError,
            MemoryError,
        ):
            for path in paths:
                message = run(path)
                assert injected and _REFUSED in message, (fault, error, path, message)
                cases += 1
    assert {p: _snapshot(p) for p in paths} == original
    print(
        f"Checked {len(sites)} capture boundaries and {len(paths)} destinations in {cases} cases."
    )


def test_metric_limit_without_an_objectives_pointer(tmp_path, capsys):
    (tmp_path / "pyproject.toml").write_text('[tool.cayu.improvement]\nmetrics="m.toml"\n')
    (tmp_path / "m.toml").write_text(_METRICS + "a.b.c.d.e=1\n")
    (tmp_path / "extra.py").write_text("original")
    _assert_inexact(tmp_path, [tmp_path / "extra.py", tmp_path / "new"], capsys)


@pytest.mark.parametrize("document", ["goals.toml", "m.toml"])
def test_linked_document_prevents_file_output(tmp_path, capsys, document):
    _prepare(tmp_path)
    path = tmp_path / document
    path.symlink_to(path.rename(tmp_path / "actual"))
    _assert_inexact(
        tmp_path, [tmp_path / "extra.py", tmp_path / "prompt.txt", tmp_path / "new"], capsys
    )


@pytest.mark.parametrize("command", [["objectives", "validate"], ["metrics", "list"]])
def test_help_explains_when_error_reports_are_written(command, capsys):
    from cayu.cli import main

    with pytest.raises(SystemExit) as exit_info:
        main([*command, "--help"])
    assert exit_info.value.code == 0
    help_text = " ".join(capsys.readouterr().out.split())
    assert "Schema errors" in help_text
    assert "could replace an input" in help_text

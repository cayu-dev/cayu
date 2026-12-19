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
    assert "exits 2" in help_text
    assert "older file" in help_text
    assert "refusal message" in help_text


def _older_notice(path: str) -> str:
    return f"An older file at {path} was left unchanged. It is not from this run."


def test_refused_output_notes_older_file_only_when_present_across_reasons(tmp_path, capsys):
    import os

    _prepare(tmp_path)
    older = tmp_path / "report"
    older_before = _snapshot(older)
    missing = tmp_path / "absent.json"
    existing_dir = tmp_path / "existing_dir"
    existing_dir.mkdir()

    # 1. Protected existing file vs missing file under a protected directory.
    protected_file = tmp_path / "goals.toml"
    protected_missing = tmp_path / "private" / "new.json"
    for command in (run_objectives, run_metrics):
        assert command(_args(tmp_path, mode="table")) == 2
        baseline = capsys.readouterr()

        assert command(_args(tmp_path, protected_file, "table")) == 2
        res = capsys.readouterr()
        assert res.out == ""
        assert res.err == (
            baseline.err
            + f"error: --output must not overwrite {protected_file}. Choose another report path. "
            f"{_older_notice(str(protected_file))}\n"
        )

        assert command(_args(tmp_path, protected_file, "json")) == 2
        doc = json.loads(capsys.readouterr().out)
        assert set(doc["error"]) == {"code", "message"}
        assert doc["error"]["message"] == (
            f"--output must not overwrite {protected_file}. Choose another report path. "
            f"{_older_notice(str(protected_file))}"
        )

        assert command(_args(tmp_path, protected_missing, "table")) == 2
        res = capsys.readouterr()
        assert res.out == ""
        assert res.err == (
            baseline.err + f"error: --output must not overwrite {tmp_path / 'private'}. "
            "Choose another report path.\n"
        )

    # 2. Multiple hard links on an existing file.
    assert run_objectives(_args(tmp_path, mode="table")) == 2
    baseline_obj = capsys.readouterr()
    linked = tmp_path / "report_link"
    os.link(older, linked)
    assert run_objectives(_args(tmp_path, linked, "table")) == 2
    res = capsys.readouterr()
    assert res.err == (
        baseline_obj.err + "error: --output must not overwrite a file with multiple hard links. "
        f"Choose another report path. {_older_notice(str(linked))}\n"
    )
    assert run_objectives(_args(tmp_path, linked, "json")) == 2
    doc = json.loads(capsys.readouterr().out)
    assert set(doc["error"]) == {"code", "message"}
    assert doc["error"]["message"] == (
        "--output must not overwrite a file with multiple hard links. "
        f"Choose another report path. {_older_notice(str(linked))}"
    )

    # 3. NUL byte in --output: byte-for-byte unchanged, no older-file notice.
    assert run_objectives(_args(tmp_path, f"{tmp_path}/bad\x00.json", "table")) == 2
    assert (
        capsys.readouterr().err == baseline_obj.err + "error: Remove the NUL byte from --output.\n"
    )

    # 4. Destination-check exception: symlink loop (older entry exists) vs file path component.
    loop_a = tmp_path / "loop_a"
    loop_b = tmp_path / "loop_b"
    loop_a.symlink_to(loop_b)
    loop_b.symlink_to(loop_a)
    assert run_objectives(_args(tmp_path, loop_a, "table")) == 2
    res = capsys.readouterr()
    assert res.err.endswith(
        f"error: The report was not written to {loop_a} because the report destination could not "
        f"be checked. Choose another report path or run again without --output. "
        f"{_older_notice(str(loop_a))}\n"
    )

    # 5. Inexact inputs: older file gets the notice; missing file and directory are unchanged.
    (tmp_path / "pyproject.toml").write_text("[tool.cayu.improvement]\nbad=[\n")
    for command in (run_objectives, run_metrics):
        for mode in ("table", "json"):
            assert command(_args(tmp_path, older, mode)) == 2
            res = capsys.readouterr()
            assert _snapshot(older) == older_before
            expected_suffix = (
                f"The report was not written to {older} because "
                f"the project file could not be read and parsed. {_REFUSED} "
                f"{_older_notice(str(older))}"
            )
            if mode == "table":
                assert res.err.endswith(f"error: {expected_suffix}\n")
            else:
                doc = json.loads(res.out)
                assert set(doc["error"]) == {"code", "message"}
                assert doc["error"]["message"].endswith(f"\n{expected_suffix}")

            for absent_like in (missing, existing_dir):
                assert command(_args(tmp_path, absent_like, mode)) == 2
                res = capsys.readouterr()
                exact_refusal = (
                    f"The report was not written to {absent_like} because "
                    f"the project file could not be read and parsed. {_REFUSED}"
                )
                if mode == "table":
                    assert res.err.endswith(f"error: {exact_refusal}\n")
                    assert "An older file at" not in res.err
                else:
                    doc = json.loads(res.out)
                    assert doc["error"]["message"].endswith(f"\n{exact_refusal}")
                    assert "An older file at" not in doc["error"]["message"]


def test_older_file_notice_special_paths_and_sanitization(tmp_path, monkeypatch, capsys):
    import os

    from cayu.cli._output import terminal_safe

    _prepare(tmp_path)
    (tmp_path / "pyproject.toml").write_text("[tool.cayu.improvement]\nbad=[\n")

    # Symlink to existing file (lstat must not follow it).
    target = tmp_path / "older.txt"
    target.write_text("prior")
    link = tmp_path / "link.txt"
    link.symlink_to(target)
    assert run_objectives(_args(tmp_path, link, "table")) == 2
    assert _older_notice(str(link)) in capsys.readouterr().err
    assert target.read_text() == "prior"

    # Dangling symlink: lstat sees the link itself without following.
    dangling = tmp_path / "dangling.txt"
    dangling.symlink_to(tmp_path / "nowhere.txt")
    assert run_objectives(_args(tmp_path, dangling, "table")) == 2
    assert _older_notice(str(dangling)) in capsys.readouterr().err
    assert dangling.is_symlink()

    # FIFO: lstat must not open or block.
    if hasattr(os, "mkfifo"):
        fifo = tmp_path / "report.fifo"
        os.mkfifo(fifo)
        assert run_objectives(_args(tmp_path, fifo, "table")) == 2
        assert _older_notice(str(fifo)) in capsys.readouterr().err

    # Trailing slash on an existing file: Path(output) strips it when writing, so lstat must too.
    trailing = f"{target}/"
    before_target = _snapshot(target)
    assert run_objectives(_args(tmp_path, trailing, "table")) == 2
    assert _older_notice(trailing) in capsys.readouterr().err
    assert _snapshot(target) == before_target

    # Path component that is a regular file: lstat raises NotADirectoryError -> notice omitted.
    blocker = tmp_path / "blocker"
    blocker.write_text("not a dir")
    under_file = blocker / "report.json"
    assert run_objectives(_args(tmp_path, under_file, "table")) == 2
    err = capsys.readouterr().err
    assert err.endswith(
        f"error: The report was not written to {under_file} because "
        f"the project file could not be read and parsed. {_REFUSED}\n"
    )
    assert "An older file at" not in err

    # Control characters and newlines in --output are inert in the new notice in both modes,
    # while an absent tricky path keeps the pre-existing refusal text untouched.
    tricky = tmp_path / "old\n\x1b[31m.json"
    tricky.write_text("prior")
    safe_tricky = terminal_safe(str(tricky))
    assert "\n" not in safe_tricky and "\x1b" not in safe_tricky
    assert run_objectives(_args(tmp_path, tricky, "table")) == 2
    err = capsys.readouterr().err
    assert _older_notice(safe_tricky) in err
    assert "\x1b" not in err
    assert run_objectives(_args(tmp_path, tricky, "json")) == 2
    json_msg = json.loads(capsys.readouterr().out)["error"]["message"]
    assert _older_notice(safe_tricky) in json_msg

    absent_tricky = tmp_path / "new\n\t\x1b[31m\x9b.json"
    assert run_objectives(_args(tmp_path, absent_tricky, "json")) == 2
    absent_json = json.loads(capsys.readouterr().out)["error"]["message"]
    assert f"The report was not written to {absent_tricky} because " in absent_json
    assert "An older file at" not in absent_json

    # Non-UTF-8 filename (POSIX surrogateescape): lstat succeeds without crashing, real CLI
    # prints cleanly, and absent non-UTF-8 leaves the pre-existing refusal unchanged.
    if sys.platform != "win32":
        import subprocess

        raw_path = os.fsencode(tmp_path) + b"/old\xff.json"
        try:
            fd = os.open(raw_path, os.O_CREAT | os.O_WRONLY, 0o600)
        except OSError:
            pass
        else:
            os.close(fd)
            non_utf8 = os.fsdecode(raw_path)
            expected_non_utf8 = f"{tmp_path}/old\\xff.json"
            assert run_objectives(_args(tmp_path, non_utf8, "json")) == 2
            doc = json.loads(capsys.readouterr().out)
            assert _older_notice(expected_non_utf8) in doc["error"]["message"]

            cli_present = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "cayu",
                    "objectives",
                    "validate",
                    str(tmp_path),
                    "--output",
                    non_utf8,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="backslashreplace",
                check=False,
            )
            assert cli_present.returncode == 2
            assert _older_notice(expected_non_utf8) in cli_present.stderr

            # Absent non-UTF-8 name: lstat raises FileNotFoundError -> notice omitted cleanly.
            missing_non_utf8 = os.fsdecode(os.fsencode(tmp_path) + b"/absent\xfe.json")
            assert run_objectives(_args(tmp_path, missing_non_utf8, "json")) == 2
            absent_doc = json.loads(capsys.readouterr().out)
            assert (
                f"The report was not written to {missing_non_utf8} because "
                in absent_doc["error"]["message"]
            )
            assert "An older file at" not in absent_doc["error"]["message"]

            cli_absent = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "cayu",
                    "objectives",
                    "validate",
                    str(tmp_path),
                    "--output",
                    missing_non_utf8,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="backslashreplace",
                check=False,
            )
            assert cli_absent.returncode == 2
            assert "An older file at" not in cli_absent.stderr

    # Any unexpected lstat error simply omits the notice without altering the refusal.
    def fail_lstat(_path):
        raise PermissionError("blocked")

    monkeypatch.setattr(os, "lstat", fail_lstat)
    assert run_objectives(_args(tmp_path, target, "table")) == 2
    err = capsys.readouterr().err
    assert err.endswith(
        f"error: The report was not written to {target} because "
        f"the project file could not be read and parsed. {_REFUSED}\n"
    )
    assert "An older file at" not in err


@pytest.mark.parametrize("kind", ["file", "missing"])
@pytest.mark.parametrize("command", [run_objectives, run_metrics])
def test_non_directory_project_output_refusal_exact_text(tmp_path, capsys, kind, command):
    _prepare(tmp_path)
    project_arg = tmp_path / ("pyproject.toml" if kind == "file" else "missing-project")
    dest = tmp_path / "out.txt"
    expected_refusal = (
        f"The report was not written to {dest} because the project path is not a directory. "
        "Pass a project directory or run again without --output."
    )

    assert command(_args(project_arg, dest, "table")) == 2
    res = capsys.readouterr()
    assert not dest.exists()
    assert res.out == ""
    assert res.err == f"error: {project_arg} is not a directory.\nerror: {expected_refusal}\n"

    assert command(_args(project_arg, dest, "json")) == 2
    res = capsys.readouterr()
    assert not dest.exists()
    assert res.err == ""
    doc = json.loads(res.out)
    assert doc["error"]["message"] == f"{project_arg} is not a directory.\n{expected_refusal}"


@pytest.mark.parametrize(
    "kind", ["under_file", "symlink_loop", "name_too_long", "unsearchable_dir"]
)
@pytest.mark.parametrize("command", [run_objectives, run_metrics])
def test_uninspectable_destination_refusal_exact_text(tmp_path, capsys, kind, command):
    import os

    _prepare(tmp_path)
    cleanup = None
    if kind == "under_file":
        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory")
        dest = blocker / "report.txt"
    elif kind == "symlink_loop":
        loop_a = tmp_path / "loop_a"
        loop_b = tmp_path / "loop_b"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)
        dest = loop_a
    elif kind == "name_too_long":
        dest = tmp_path / ("a" * 300)
        try:
            dest.resolve(strict=True)
        except FileNotFoundError:
            pytest.skip("filesystem accepts 300-character filenames")
        except OSError:
            pass
    else:
        if not hasattr(os, "geteuid") or os.geteuid() == 0:
            pytest.skip("requires unprivileged directory permissions")
        locked = tmp_path / "locked"
        locked.mkdir()
        locked.chmod(0)
        cleanup = locked
        dest = locked / "report.txt"

    expected_refusal = (
        f"The report was not written to {dest} because the report destination could not be checked. "
        "Choose another report path or run again without --output."
    )
    if kind == "symlink_loop":
        expected_refusal = f"{expected_refusal} {_older_notice(str(dest))}"
    try:
        assert command(_args(tmp_path, mode="table")) == 2
        baseline_table = capsys.readouterr()
        assert command(_args(tmp_path, dest, "table")) == 2
        res = capsys.readouterr()
        assert res.out == baseline_table.out
        assert res.err == f"{baseline_table.err}error: {expected_refusal}\n"
        assert "Fix the declaration" not in res.err

        assert command(_args(tmp_path, mode="json")) == 2
        baseline_json = json.loads(capsys.readouterr().out)
        assert command(_args(tmp_path, dest, "json")) == 2
        res = capsys.readouterr()
        assert res.err == ""
        doc = json.loads(res.out)
        assert doc["error"]["message"] == f"{baseline_json['error']['message']}\n{expected_refusal}"
        assert "Fix the declaration" not in doc["error"]["message"]
    finally:
        if cleanup is not None:
            cleanup.chmod(0o700)


def test_every_output_refusal_reason_pinned_in_text_and_json(tmp_path, capsys):
    import os

    _prepare(tmp_path)
    assert run_objectives(_args(tmp_path, mode="table")) == 2
    baseline_err = capsys.readouterr().err

    def assert_refusal(dest, expected):
        assert run_objectives(_args(tmp_path, dest, "table")) == 2
        assert capsys.readouterr().err == f"{baseline_err}error: {expected}\n"
        assert run_objectives(_args(tmp_path, dest, "json")) == 2
        assert json.loads(capsys.readouterr().out)["error"]["message"] == expected

    # 1. NUL byte in --output.
    assert_refusal(f"{tmp_path}/bad\x00.txt", "Remove the NUL byte from --output.")

    # 2. Hard-linked destination.
    linked = tmp_path / "linked_report"
    os.link(tmp_path / "report", linked)
    assert_refusal(
        linked,
        "--output must not overwrite a file with multiple hard links. Choose another report path. "
        f"{_older_notice(str(linked))}",
    )

    # 3. Protected input destination.
    protected = tmp_path / "goals.toml"
    assert_refusal(
        protected,
        f"--output must not overwrite {protected}. Choose another report path. "
        f"{_older_notice(str(protected))}",
    )

    # 4. Unreadable/broken project file keeps the declaration-fix wording.
    (tmp_path / "pyproject.toml").write_text("[tool.cayu.improvement]\nbad=[\n")
    dest = tmp_path / "out.txt"
    expected = (
        f"The report was not written to {dest} because the project file could not be read and parsed. "
        "Fix the declaration or run again without --output."
    )
    assert run_objectives(_args(tmp_path, mode="table")) == 2
    broken_err = capsys.readouterr().err
    assert run_objectives(_args(tmp_path, dest, "table")) == 2
    assert capsys.readouterr().err == f"{broken_err}error: {expected}\n"
    assert run_objectives(_args(tmp_path, mode="json")) == 2
    broken_msg = json.loads(capsys.readouterr().out)["error"]["message"]
    assert run_objectives(_args(tmp_path, dest, "json")) == 2
    assert json.loads(capsys.readouterr().out)["error"]["message"] == f"{broken_msg}\n{expected}"


def test_uninspectable_destination_on_valid_project_exact_text(tmp_path, capsys):
    import shutil
    from pathlib import Path

    example = Path(__file__).resolve().parents[2] / "examples" / "improvement_objectives"
    project = tmp_path / "project"
    shutil.copytree(example, project)
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory")
    dest = blocker / "report.txt"
    expected = (
        f"The report was not written to {dest} because the report destination could not be checked. "
        "Choose another report path or run again without --output."
    )

    for command in (run_objectives, run_metrics):
        assert command(_args(project, mode="table")) == 0
        baseline_out = capsys.readouterr().out
        assert command(_args(project, dest, "table")) == 2
        res = capsys.readouterr()
        assert res.out == baseline_out
        assert res.err == f"error: {expected}\n"

        assert command(_args(project, dest, "json")) == 2
        res = capsys.readouterr()
        assert res.err == ""
        doc = json.loads(res.out)
        assert doc["error"]["message"] == expected


@pytest.mark.parametrize("state", ["valid", "with_problems"])
@pytest.mark.parametrize("destination_kind", ["under_file", "symlink_loop"])
@pytest.mark.parametrize("command", [run_objectives, run_metrics])
def test_loaded_declaration_refusal_prints_nonempty_text_report(
    tmp_path, capsys, state, destination_kind, command
):
    import shutil
    from pathlib import Path

    example = Path(__file__).resolve().parents[2] / "examples" / "improvement_objectives"
    project = tmp_path / "project"
    shutil.copytree(example, project)
    expected_baseline_rc = 0
    if state == "with_problems":
        (project / "evals" / "improvement.json").unlink()
        expected_baseline_rc = 2

    if destination_kind == "under_file":
        blocker = tmp_path / "blocker"
        blocker.write_text("not a directory")
        dest = blocker / "report.txt"
        expected_refusal = (
            f"The report was not written to {dest} because "
            "the report destination could not be checked. "
            "Choose another report path or run again without --output."
        )
    else:
        loop_a = tmp_path / "loop_a"
        loop_b = tmp_path / "loop_b"
        loop_a.symlink_to(loop_b)
        loop_b.symlink_to(loop_a)
        dest = loop_a
        expected_refusal = (
            f"The report was not written to {dest} because "
            "the report destination could not be checked. "
            "Choose another report path or run again without --output. "
            f"{_older_notice(str(dest))}"
        )

    assert command(_args(project, mode="table")) == expected_baseline_rc
    terminal = capsys.readouterr()
    assert terminal.out != ""
    if state == "with_problems":
        assert terminal.out.startswith(
            f"Invalid improvement declaration in {project / 'pyproject.toml'}:\n"
        )
    elif command is run_objectives:
        assert terminal.out.startswith("Valid improvement declaration ")
    else:
        assert terminal.out.startswith("Declared metrics\n")

    assert command(_args(project, dest, "table")) == 2
    res = capsys.readouterr()
    assert res.out == terminal.out
    assert res.out != ""
    assert res.err == f"{terminal.err}error: {expected_refusal}\n"


@pytest.mark.parametrize(
    ("table_name", "entry", "expected_field"),
    [
        ("host_scorers", '{entry_point = "score:grade"}', "host_scorers.*.entry_point"),
        ("held_out", '{split = "split"}', "held_out.@key"),
    ],
)
def test_per_target_tables_above_limit_refuse_output_exact_text(
    tmp_path, capsys, table_name, entry, expected_field
):
    from cayu.evals._objective_fields import _MAX_ENTRIES

    assert _MAX_ENTRIES == 256
    _prepare(tmp_path)
    header = (
        "[tool.cayu.improvement]\n"
        'objectives = "goals.toml"\n'
        'metrics = "m.toml"\n'
        'eval_targets = ["checks:run"]\n'
        f"[tool.cayu.improvement.{table_name}]\n"
    )
    entries_over = "".join(f'"t{i}:r" = {entry}\n' for i in range(_MAX_ENTRIES + 1))
    (tmp_path / "pyproject.toml").write_text(header + entries_over)

    existing = tmp_path / "report"
    absent = tmp_path / "new"
    _assert_inexact(tmp_path, [tmp_path / "prompt.txt", existing, absent], capsys)

    for command in (run_objectives, run_metrics):
        assert command(_args(tmp_path, mode="table")) == 2
        terminal_table = capsys.readouterr()
        assert command(_args(tmp_path, mode="json")) == 2
        baseline_json = json.loads(capsys.readouterr().out)

        for dest, has_older in ((absent, False), (existing, True)):
            before = _snapshot(dest)
            expected = (
                f"The report was not written to {dest} because "
                f"{expected_field} has more than 256 targets. {_REFUSED}"
            )
            if has_older:
                expected = f"{expected} {_older_notice(str(dest))}"

            assert command(_args(tmp_path, dest, "table")) == 2
            res = capsys.readouterr()
            assert _snapshot(dest) == before
            assert res.out == terminal_table.out
            assert res.err == f"{terminal_table.err}error: {expected}\n"

            assert command(_args(tmp_path, dest, "json")) == 2
            res = capsys.readouterr()
            assert _snapshot(dest) == before
            assert res.err == ""
            doc = json.loads(res.out)
            assert doc["error"]["message"] == f"{baseline_json['error']['message']}\n{expected}"

    # Exactly 256 entries stays within the per-target mapping limit and writes the report.
    entries_at_limit = "".join(f'"t{i}:r" = {entry}\n' for i in range(_MAX_ENTRIES))
    (tmp_path / "pyproject.toml").write_text(header + entries_at_limit)
    for idx, command in enumerate((run_objectives, run_metrics)):
        at_limit = tmp_path / f"at_limit_{idx}.txt"
        assert command(_args(tmp_path, at_limit, "table")) == 2
        res = capsys.readouterr()
        assert at_limit.exists()
        assert "has more than 256 targets" not in res.err

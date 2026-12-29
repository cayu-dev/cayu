"""Report destinations must never replace declaration inputs."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

from cayu.cli import main
from cayu.evals import ProjectImprovementConfigV1, ProjectMetricsV1, ProjectObjectivesV1


def _leaves(root, schema, path=""):
    if "$ref" in schema:
        yield from _leaves(root, root["$defs"][schema["$ref"].split("/")[-1]], path)
    elif "properties" in schema:
        for key, child in schema["properties"].items():
            yield from _leaves(root, child, f"{path}.{key}" if path else key)
    elif isinstance(schema.get("additionalProperties"), dict):
        yield path + ".@key"
        yield from _leaves(root, schema["additionalProperties"], path + ".*")
    elif "items" in schema:
        yield from _leaves(root, schema["items"], path)
    elif "oneOf" in schema or "anyOf" in schema:
        for child in schema.get("oneOf", schema.get("anyOf")):
            yield from _leaves(root, child, path)
    elif schema.get("type") != "null":
        yield path


def test_all_declaration_fields_are_classified_for_output_protection():
    from cayu.evals.objectives import _INPUT_POINTERS

    # Every new leaf needs review, including discriminator variants and map keys.
    # No naming heuristic can distinguish paths from ordinary string fields.
    for scope, model, ordinary in (
        ("improvement", ProjectImprovementConfigV1, ""),
        (
            "objectives",
            ProjectObjectivesV1,
            """
            approval_rules.autonomy_grant approval_rules.body_paths
            approval_rules.execution_profile approval_rules.model_per_step
            correctness_floor.metrics correctness_floor.suite_id
            mandatory_controls.approval_gate mandatory_controls.tool_name
            mutable_surfaces.execution_profile mutable_surfaces.model_per_step mutable_surfaces.scope
            sampled_review_rate_bps schema_version targets.cost_per_verified_completion.amount
            targets.cost_per_verified_completion.currency
            targets.human_attention_requests_per_verified_completion
            targets.seconds_per_verified_completion
        """,
        ),
        (
            "metrics",
            ProjectMetricsV1,
            """
            correctness_target schema_version metrics.baseline.end metrics.baseline.kind
            metrics.baseline.release metrics.baseline.sample metrics.baseline.start
            metrics.currency metrics.decision.independent_unit metrics.decision.max_correctness_loss
            metrics.decision.max_spend.amount metrics.decision.max_spend.currency
            metrics.decision.missing_evidence metrics.decision.power metrics.decision.risk
            metrics.decision.strata.id metrics.decision.strata.weight metrics.decision.stratum_field
            metrics.direction metrics.display_name metrics.domain.max metrics.domain.min
            metrics.id metrics.meaning metrics.minimum_gain metrics.population.completion
            metrics.population.eligible metrics.population.failure metrics.population.unit_id
            metrics.reducer.exposure metrics.reducer.exposure_revision metrics.reducer.population_id
            metrics.reducer.basis metrics.reducer.contribution metrics.reducer.denominator
            metrics.reducer.kind metrics.reducer.numerator metrics.source.binding
            metrics.source.check metrics.source.connection metrics.source.event_id
            metrics.source.evidence_fields metrics.source.kind metrics.source.live_observer
            metrics.source.observed_field metrics.source.reference_revision metrics.source.resource
            metrics.source.revision metrics.source.scorer metrics.source.trial_observer
            metrics.target metrics.unit
        """,
        ),
    ):
        schema = model.model_json_schema()
        pointers = {key.replace("[]", "") for key in _INPUT_POINTERS[scope]}
        assert pointers.isdisjoint(ordinary.split())
        assert set(_leaves(schema, schema)) == pointers | set(ordinary.split())


_CONFIG = """[tool.cayu.improvement]
objectives = "goals.toml"
metrics = "measures.toml"
eval_targets = ["checks:run"]
evaluator_only_paths = ["private"]
[tool.cayu.improvement.host_scorers."checks:run"]
entry_point = "score:grade"
withheld = ["private/one", "private/two"]
[tool.cayu.improvement.held_out."checks:run"]
split = "private/split.toml"
"""
_GOALS = """schema_version = 1
sampled_review_rate_bps = 0
[[correctness_floor]]
suite_id = "answers"
[mutable_surfaces]
body_paths = ["prompt.txt", "body"]
"""


@pytest.fixture
def checkout(tmp_path):
    (tmp_path / "pyproject.toml").write_text(_CONFIG)
    (tmp_path / "goals.toml").write_text(_GOALS)
    (tmp_path / "measures.toml").write_text("schema_version=1\ncorrectness_target=1\n")
    (tmp_path / "private").mkdir()
    (tmp_path / "body").mkdir()
    for name in (
        "private/one",
        "private/two",
        "private/split.toml",
        "checks.py",
        "score.py",
        "prompt.txt",
    ):
        (tmp_path / name).write_bytes(b"original")
    return tmp_path


_REFUSED = "Fix the declaration or run again without --output."
_DESTINATION_REFUSED = "Choose another report path or run again without --output."


def _refuses(root, target, capsys, *, inexact=False):
    def snapshot():
        if not target.exists():
            return None
        stat = target.stat()
        return target.read_bytes(), stat.st_ino, stat.st_mtime_ns

    original = snapshot()
    for command in (["objectives", "validate"], ["metrics", "list"]):
        for flags in ([], ["--json"]):
            assert main([*command, str(root), *flags, "--output", str(target)]) == 2
            output = capsys.readouterr()
            assert snapshot() == original
            message = json.loads(output.out)["error"]["message"] if flags else output.err
            assert (_REFUSED if inexact else "--output must not overwrite") in message


@pytest.mark.parametrize("name", ["one", "two", "split.toml"])
@pytest.mark.parametrize(
    "state", ["valid", "missing-directory", "syntax", "bad-objectives", "bad-metrics"]
)
def test_nested_files_are_independent_inputs(checkout, name, state, capsys):
    config = _CONFIG
    if state in ("missing-directory", "syntax"):
        config = config.replace('evaluator_only_paths = ["private"]', "")
    if state == "syntax":
        config += "broken = [\n"
    if state in ("bad-objectives", "bad-metrics"):
        (checkout / ("goals.toml" if state == "bad-objectives" else "measures.toml")).write_text(
            "x=["
        )
    (checkout / "pyproject.toml").write_text(config)
    # A hard link outside the directory tests the file in its own right.
    alias = checkout / "alias"
    alias.hardlink_to(checkout / "private" / name)
    _refuses(checkout, alias, capsys, inexact=state not in {"valid", "missing-directory"})


@pytest.mark.parametrize("field", ["held_out", "host_scorers", "metrics"])
def test_module_references_are_protected_even_if_not_in_eval_targets(checkout, field, capsys):
    module = checkout / "extra.py"
    module.write_bytes(b"original")
    if field == "metrics":
        (checkout / "measures.toml").write_text(
            'schema_version=1\n[[metrics]]\nsource.eval_target="extra:run"\n'
        )
    else:
        config = _CONFIG.replace(f'{field}."checks:run"', f'{field}."extra:run"')
        (checkout / "pyproject.toml").write_text(config)
    _refuses(checkout, module, capsys)


def test_output_protects_named_body_files_but_allows_separate_reports(checkout, capsys):
    _refuses(checkout, checkout / "prompt.txt", capsys)
    report = checkout / "body" / "report"
    assert main(["objectives", "validate", str(checkout), "--output", str(report)]) == 0
    assert report.read_bytes()


@pytest.mark.parametrize("key", ["private/./one", "private/../private/one"])
def test_noncanonical_private_file_still_names_an_input(checkout, key, capsys):
    config = _CONFIG.replace('evaluator_only_paths = ["private"]', "").replace("private/one", key)
    (checkout / "pyproject.toml").write_text(config)
    _refuses(checkout, checkout / "private/one", capsys, inexact=True)


def test_intact_map_key_survives_a_broken_first_assignment(checkout, capsys):
    config = _CONFIG + '\n[tool.cayu.improvement.held_out."extra:run"]\nsplit = [\n'
    (checkout / "pyproject.toml").write_text(config)
    module = checkout / "extra.py"
    module.write_bytes(b"original")
    _refuses(checkout, module, capsys, inexact=True)


def test_unregistered_metric_reference_survives_broken_documents(checkout, capsys):
    (checkout / "pyproject.toml").write_text(_CONFIG + "\nbroken=[\n")
    (checkout / "measures.toml").write_text(
        'schema_version=1\n[[metrics]]\n[metrics.source]\neval_target="extra:run"\nbroken=[\n'
    )
    module = checkout / "extra.py"
    module.write_bytes(b"original")
    _refuses(checkout, module, capsys, inexact=True)


def test_broken_project_cannot_replace_the_implicit_manifest(checkout, capsys):
    config = _CONFIG.replace("eval_targets =", 'benchmark_packages=["bench"]\neval_targets =')
    (checkout / "pyproject.toml").write_text(config + "\nbroken=[\n")
    (checkout / "bench").mkdir()
    path = checkout / "bench/benchmark.json"
    path.write_bytes(b"original")
    alias = checkout / "alias"
    alias.hardlink_to(path)
    _refuses(checkout, alias, capsys, inexact=True)


def test_an_accidental_array_of_tables_prevents_output(checkout, capsys):
    config = _CONFIG.replace("[tool.cayu.improvement]", "[[tool.cayu.improvement]]")
    (checkout / "pyproject.toml").write_text(config)
    _refuses(checkout, checkout / "private/split.toml", capsys, inexact=True)


def test_broken_project_with_multiline_private_paths_prevents_output(checkout, capsys):
    config = _CONFIG.replace('evaluator_only_paths = ["private"]', "")
    config = config.replace(
        '["private/one", "private/two"]', '[\n"private/a]=b",\n"private/two"\n]'
    )
    (checkout / "pyproject.toml").write_text(config + "\nbroken = [\n")
    _refuses(checkout, checkout / "private/two", capsys, inexact=True)


@pytest.mark.parametrize("broken", [False, True])
@pytest.mark.parametrize(
    ("files", "reserved"),
    [
        ((), ("sample_eval", "sample_eval.py", "src/sample_eval.py", "sample_eval/__init__.py")),
        (
            ("sample_eval/__init__.py",),
            ("sample_eval/sub", "sample_eval/sub.py", "sample_eval/sub/__init__.py"),
        ),
        (
            ("sample_eval/__init__.py", "sample_eval/sub/__init__.py"),
            ("sample_eval/sub/check", "sample_eval/sub/check.py"),
        ),
        (("sample_eval/__init__.py", "sample_eval/sub.py"), ("sample_eval/sub/__init__.py",)),
        (("sample_eval/__init__.py", "sample_eval/sub"), ("sample_eval/sub.py",)),
    ],
    ids=["first", "middle", "last", "module-not-package", "file-not-package"],
)
def test_partial_module_inputs_survive_failed_lookup(checkout, capsys, files, reserved, broken):
    from cayu.evals import load_project_improvement, validate_project_improvement

    config = _CONFIG.replace("checks:run", "sample_eval.sub.check:run")
    (checkout / "pyproject.toml").write_text(config + ("broken=[\n" if broken else ""))
    (checkout / "src").mkdir()
    for name in files:
        path = checkout / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("raise AssertionError()")
    if not broken:
        problems = validate_project_improvement(load_project_improvement(checkout))
        assert any("sample_eval.sub.check:run cannot be found" in p for p in problems)
    for name in (*files, *reserved):
        _refuses(checkout, checkout / name, capsys, inexact=broken)
    if files:
        alias = checkout / "alias"
        alias.hardlink_to(checkout / files[0])
        _refuses(checkout, alias, capsys, inexact=broken)
        report = checkout / "sample_eval/report"
        report.write_bytes(b"stale")
        assert main(["metrics", "list", str(checkout), "--output", str(report)]) == 2
        assert (report.read_bytes() == b"stale") == broken


@pytest.mark.parametrize("broken", [False, True])
def test_nested_namespace_keeps_all_search_locations_without_importing(checkout, capsys, broken):
    config = _CONFIG.replace("checks:run", "sample_space.sub.check:run")
    (checkout / "pyproject.toml").write_text(config + ("broken=[\n" if broken else ""))
    for base in (checkout, checkout / "src"):
        (base / "sample_space/sub").mkdir(parents=True)
    for base in (checkout, checkout / "src"):
        for name in (
            "sample_space/__init__.py",
            "sample_space/sub/__init__.py",
            "sample_space/sub/check.py",
        ):
            _refuses(checkout, base / name, capsys, inexact=broken)
    module = checkout / "src/sample_space/sub/check.py"
    module.write_bytes(b"original")
    _refuses(checkout, module, capsys, inexact=broken)
    if not broken:
        assert main(["objectives", "validate", str(checkout)]) == 0


@pytest.mark.parametrize("field", ["scorer", "held_out", "host_scorers", "metric"])
def test_partial_references_in_each_nested_pointer(checkout, capsys, field):
    config = _CONFIG
    target = "incomplete.missing:run"
    if field == "metric":
        (checkout / "measures.toml").write_text(f'[[metrics]]\nsource.eval_target="{target}"\n')
    elif field == "scorer":
        config = config.replace("score:grade", target)
    else:
        config = config.replace(f'{field}."checks:run"', f'{field}."{target}"')
    (checkout / "pyproject.toml").write_text(config)
    (checkout / "incomplete").mkdir()
    init = checkout / "incomplete/__init__.py"
    init.write_bytes(b"original")
    _refuses(checkout, init, capsys)
    _refuses(checkout, init.with_name("missing.py"), capsys)


def test_partial_file_directory_and_package_inputs(checkout, capsys):
    config = _CONFIG.replace(
        "eval_targets =", 'corpora=["absent.json"]\nbenchmark_packages=["bench"]\neval_targets ='
    )
    (checkout / "pyproject.toml").write_text(config + "broken=[\n")
    (checkout / "bench").mkdir()
    (checkout / "private/one").unlink()
    for name in (
        "absent.json",
        "bench/benchmark.json",
        "bench/other",
        "private/one",
        "private/other",
    ):
        _refuses(checkout, checkout / name, capsys, inexact=True)


def test_bad_module_suffix_prevents_output(checkout, capsys):
    config = _CONFIG.replace("checks:run", "partial_suite.bad-name:run")
    (checkout / "pyproject.toml").write_text(config)
    (checkout / "partial_suite").mkdir()
    init = checkout / "partial_suite/__init__.py"
    init.write_bytes(b"original")
    _refuses(checkout, init, capsys, inexact=True)


def test_missing_package_manifest_keeps_the_existing_package_inputs(checkout, capsys):
    config = _CONFIG.replace(
        "eval_targets =", 'benchmark_packages=["bench/benchmark.json"]\neval_targets ='
    )
    (checkout / "pyproject.toml").write_text(config)
    (checkout / "bench").mkdir()
    data = checkout / "bench/input"
    data.write_bytes(b"original")
    _refuses(checkout, data, capsys)


def test_missing_leaf_without_metrics_keeps_the_package_initializer(checkout, capsys):
    from cayu.evals import load_project_improvement

    (checkout / "pyproject.toml").write_text(
        '[tool.cayu.improvement]\nobjectives="goals.toml"\neval_targets=["pkg.missing:run"]\n'
    )
    (checkout / "pkg").mkdir()
    init = checkout / "pkg/__init__.py"
    init.write_bytes(b"original")
    declaration = load_project_improvement(checkout)
    assert "pkg/__init__.py" in declaration.protected_paths
    _refuses(checkout, init, capsys)
    _refuses(checkout, checkout / "pkg/missing.py", capsys)


def test_objectives_inspection_error_cannot_erase_metrics(checkout, monkeypatch, capsys):
    from pathlib import Path

    original = Path.is_file

    def deny(path, *args, **kwargs):
        if path == checkout / "goals.toml":
            raise PermissionError("restricted")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "is_file", deny)
    _refuses(checkout, checkout / "measures.toml", capsys)


def test_inaccessible_objectives_directory_keeps_the_metrics_file(checkout, capsys):
    import os

    if not hasattr(os, "geteuid") or os.geteuid() == 0:
        pytest.skip("requires unprivileged directory permissions")
    directory = checkout / "restricted"
    directory.mkdir()
    (checkout / "goals.toml").rename(directory / "goals.toml")
    (checkout / "pyproject.toml").write_text(_CONFIG.replace("goals.toml", "restricted/goals.toml"))
    directory.chmod(0)
    try:
        _refuses(checkout, checkout / "measures.toml", capsys, inexact=True)
    finally:
        directory.chmod(0o700)


@pytest.mark.parametrize("field", ["output", "objectives", "metrics", "withheld", "eval_target"])
def test_nul_in_destination_or_pointer_prevents_output(checkout, field, capsys):
    destination = checkout / "report"
    destination.write_bytes(b"old report")
    if field == "output":
        destination = checkout / "report\x00"
    else:
        name = {
            "objectives": "goals.toml",
            "metrics": "measures.toml",
            "withheld": "private/one",
            "eval_target": "checks:run",
        }[field]
        (checkout / "pyproject.toml").write_text(_CONFIG.replace(name, name + r"\u0000"))
    for command in (["objectives", "validate"], ["metrics", "list"]):
        for flags in ([], ["--json"]):
            assert main([*command, str(checkout), *flags, "--output", str(destination)]) == 2
            output = capsys.readouterr()
            message = json.loads(output.out)["error"]["message"] if flags else output.err
            if field == "output":
                assert "NUL" in message and "--output" in message
            else:
                assert _REFUSED in message
                assert destination.read_bytes() == b"old report"


def test_lexical_protection_when_a_pointer_cannot_be_inspected(checkout, capsys, monkeypatch):
    from pathlib import Path

    path = checkout / "private"
    child = path / "unnamed"
    child.write_bytes(b"sealed")
    for attr in ("resolve", "is_dir", "stat"):
        real = getattr(Path, attr)

        def deny(self, *args, real=real, **kwargs):
            if self == path:
                raise PermissionError("restricted")
            return real(self, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, attr, deny)
            _refuses(checkout, child, capsys, inexact=attr == "stat")


@pytest.mark.parametrize("error", [RecursionError, MemoryError, KeyboardInterrupt])
def test_unexpected_loader_failure_never_opens_a_declared_input(
    checkout, capsys, monkeypatch, error
):
    import cayu.evals.objectives as objectives

    def fail(*args):
        raise error("interrupted")

    monkeypatch.setattr(objectives, "_declaration", fail)
    path = checkout / "measures.toml"
    if error is RecursionError:
        _refuses(checkout, path, capsys)
    else:
        before = path.read_bytes()
        with pytest.raises(error):
            main(["metrics", "list", str(checkout), "--output", str(path)])
        assert path.read_bytes() == before


def test_injected_filesystem_failures_preserve_all_inputs(checkout, monkeypatch, capsys):
    import os
    from argparse import Namespace
    from pathlib import Path

    import cayu.cli.project as project
    import cayu.evals.objectives as objectives
    from cayu.cli.metrics import run_metrics
    from cayu.cli.objectives import run_objectives

    config = _CONFIG.replace(
        "eval_targets =", 'corpora=["cases.json"]\nbenchmark_packages=["bench"]\neval_targets ='
    )
    (checkout / "pyproject.toml").write_text(config)
    (checkout / "bench").mkdir()
    for name in ("cases.json", "bench/benchmark.json", "bench/data", "private/other"):
        (checkout / name).write_bytes(b"{}")
    paths = sorted(p for p in checkout.rglob("*") if p.is_file())

    def snapshot():
        return [(p.read_bytes(), p.stat().st_mtime_ns, p.stat().st_ino) for p in paths]

    original = snapshot()
    discover = project.discover_cayu_project_configuration
    load = objectives._declaration
    active = False
    loaded = False
    trace = []
    fault = None

    def begin(*args, **kwargs):
        nonlocal active, loaded
        result = discover(*args, **kwargs)
        active, loaded = True, False
        return result

    def loaded_declaration(*args, **kwargs):
        nonlocal loaded
        result = load(*args, **kwargs)
        loaded = True
        return result

    monkeypatch.setattr(project, "discover_cayu_project_configuration", begin)
    monkeypatch.setattr(objectives, "_declaration", loaded_declaration)

    def visit(name, path):
        nonlocal active
        # Trace every occurrence through loading. Include directory traversal
        # during validation and readlink when checking a linked destination.
        if not active or (loaded and name not in {"is_dir", "scandir", "readlink"}):
            return
        trace.append((name, str(path)))
        if fault and len(trace) == fault[0]:
            active = False
            if fault[1] is UnicodeDecodeError:
                raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid")
            raise fault[1]("unavailable")

    def wrap(owner, name):
        real = getattr(owner, name)

        def call(path, *args, **kwargs):
            visit(name, path)
            result = real(path, *args, **kwargs)
            if active and name == "open":
                read = result.read

                def checked_read(*args, **kwargs):
                    visit("read", path)
                    return read(*args, **kwargs)

                result.read = checked_read
            return result

        monkeypatch.setattr(owner, name, call)

    for name in ("stat", "lstat", "is_symlink", "is_file", "is_dir", "exists", "resolve", "open"):
        wrap(Path, name)
    for name in ("lstat", "readlink", "scandir"):
        wrap(os, name)

    report = checkout / "report"
    report.touch()
    link = checkout / "link"
    link.symlink_to(report)
    args = Namespace(project=str(checkout), output_format="table", output=str(link))
    run_metrics(args)
    active = False
    capsys.readouterr()
    calls = trace.copy()
    # The look for a database follows the link once more, before a cleared destination is
    # opened. Every destination below is an input, which is refused before that.
    assert calls.pop() == ("readlink", str(link))
    assert {
        "stat",
        "lstat",
        "is_file",
        "is_dir",
        "open",
        "read",
        "resolve",
        "scandir",
        "readlink",
    } <= {name for name, _ in calls}
    cases = 0
    for index, (name, path) in enumerate(calls, 1):
        errors = [PermissionError, OSError]
        if name in ("open", "read"):
            errors.extend((IsADirectoryError, UnicodeDecodeError))
        for exc in errors:
            for command in (run_objectives, run_metrics):
                for dest in paths:
                    trace.clear()
                    fault = index, exc
                    if name == "readlink":
                        link.unlink()
                        link.symlink_to(dest)
                    args.output = str(link if name == "readlink" else dest)
                    status = command(args)
                    cases += 1
                    output = capsys.readouterr()
                    case = (name, path, index, exc, command.__name__, dest)
                    assert len(trace) == index and trace[-1] == (name, path), case
                    expected_refusal = (
                        _DESTINATION_REFUSED in output.err
                        if name == "readlink"
                        else (_REFUSED in output.err or "--output must not overwrite" in output.err)
                    )
                    assert status == 2 and expected_refusal, case
                    assert snapshot() == original, case
    print(f"Checked {len(calls)} filesystem calls and {len(paths)} inputs in {cases} cases.")


@pytest.mark.parametrize("error", [OSError, PermissionError])
def test_output_link_resolution_failure_refuses_the_link(checkout, monkeypatch, capsys, error):
    import os
    from pathlib import Path

    link = checkout / "output"
    target = checkout / "private/unlisted"
    target.write_bytes(b"sealed")
    link.symlink_to(target)
    real = os.readlink
    failures = 0

    def deny(path, *args, **kwargs):
        nonlocal failures
        if Path(path) == link:
            failures += 1
            raise error("cannot inspect link")
        return real(path, *args, **kwargs)

    monkeypatch.setattr(os, "readlink", deny)
    for command in (["objectives", "validate"], ["metrics", "list"]):
        for flags in ([], ["--json"]):
            before = failures
            assert main([*command, str(checkout), *flags, "--output", str(link)]) == 2
            output = capsys.readouterr()
            message = json.loads(output.out)["error"]["message"] if flags else output.err
            assert failures > before
            assert (
                f"The report was not written to {link} because the report destination could not "
                f"be checked. {_DESTINATION_REFUSED}"
            ) in message
            assert _REFUSED not in message
            assert target.read_bytes() == b"sealed"


def test_loader_cannot_drop_previously_readable_nested_inputs(checkout, monkeypatch, capsys):
    import cayu.evals.objectives as objectives

    def fail(*args):
        # Once loading starts even reopening a file may no longer work.
        monkeypatch.setattr(objectives, "_input_document", lambda *args: {})
        raise PermissionError("cannot reopen the declaration")

    monkeypatch.setattr(objectives, "_declaration", fail)
    path = checkout / "prompt.txt"
    assert main(["metrics", "list", str(checkout), "--output", str(path)]) == 2
    assert path.read_bytes() == b"original"
    assert "--output must not overwrite" in capsys.readouterr().err


def test_inaccessible_input_cannot_be_replaced_through_a_hard_link(checkout, capsys, monkeypatch):
    import os

    original = checkout / "measures.toml"
    alias = checkout / "report"
    alias.hardlink_to(original)
    before = original.read_bytes()
    samefile = os.path.samefile

    def unavailable(destination, path):
        if path == original:
            raise PermissionError("cannot inspect the input")
        return samefile(destination, path)

    monkeypatch.setattr(os.path, "samefile", unavailable)
    for command in (["objectives", "validate"], ["metrics", "list"]):
        status = main([*command, str(checkout), "--output", str(alias)])
        assert original.read_bytes() == before
        assert status == 2 and "Choose another report path" in capsys.readouterr().err


def test_namespace_report_cannot_displace_a_resolved_evaluator(tmp_path, capsys):
    from cayu.evals import load_project_improvement

    (tmp_path / "ns").mkdir()
    (tmp_path / "src/ns").mkdir(parents=True)
    (tmp_path / "src/ns/check.py").touch()
    (tmp_path / "pyproject.toml").write_text(
        '[tool.cayu.improvement]\nobjectives="goals.toml"\neval_targets=["ns.check:run"]\n'
    )
    (tmp_path / "goals.toml").write_text(_GOALS.split("[mutable_surfaces]")[0])
    before = load_project_improvement(tmp_path)
    assert "src/ns/check.py" in before.protected_paths
    destination = tmp_path / "ns/check.py"
    status = main(["metrics", "list", str(tmp_path), "--output", str(destination)])
    after = load_project_improvement(tmp_path)
    assert after.protected_paths == before.protected_paths
    assert after.declaration_fingerprint == before.declaration_fingerprint
    assert status == 2 and not destination.exists()
    assert "--output" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("target", "locations", "package_depth"),
    [
        ("sample_check", 1, 0),
        ("sample_check", 2, 0),
        ("sample_space.check", 2, 1),
        ("sample_space.check", 2, 0),
        ("sample_space.inner.check", 2, 0),
        ("sample_space.inner.check", 3, 0),
        ("sample_space.inner.check", 3, 2),
    ],
    ids=["flat", "src", "package", "namespace", "nested", "three-roots", "mixed"],
)
def test_accepted_reports_preserve_resolution_and_fingerprint(
    checkout, monkeypatch, capsys, target, locations, package_depth
):
    from importlib import invalidate_caches
    from importlib.machinery import PathFinder, all_suffixes

    from cayu.evals import load_project_improvement

    roots = [checkout, checkout / "src", checkout / "third"][:locations]
    if locations == 3:
        monkeypatch.syspath_prepend(str(roots[-1]))
    parts = target.split(".")
    for root in roots:
        root.joinpath(*parts[:-1]).mkdir(parents=True, exist_ok=True)
    if package_depth:
        (roots[-1].joinpath(*parts[:package_depth]) / "__init__.py").touch()
    roots[-1].joinpath(*parts).with_suffix(".py").write_text("raise AssertionError()")
    config = _CONFIG.replace("checks:run", f"{target}:run")
    (checkout / "pyproject.toml").write_text(config)

    def snapshot():
        # Walk the finder independently. A fingerprint alone cannot detect a
        # different file supplying the same dotted name.
        invalidate_caches()
        declaration = load_project_improvement(checkout)
        resolved = []
        for module in (target, "score"):
            search = list(map(str, roots))
            for part in module.split("."):
                spec = PathFinder.find_spec(part, search)
                assert spec is not None
                search = list(spec.submodule_search_locations or ())
                resolved.append((spec.origin, tuple(search)))
        files = []
        for name in (
            *declaration.protected_paths,
            "private/one",
            "private/two",
            "private/split.toml",
            "prompt.txt",
        ):
            path = checkout / name
            if path.is_file():
                files.append((name, path.stat().st_ino, path.read_bytes()))
        return declaration.declaration_fingerprint, resolved, files

    # Include every module, package and bare component at each lookup, even
    # when there is already a winner. A regular package narrows the next search.
    competing = set()
    parents = roots
    for depth, part in enumerate(parts, 1):
        for parent in parents:
            stem = parent / part
            competing.add(stem)
            for suffix in all_suffixes():
                competing.add(parent / (part + suffix))
                competing.add(stem / ("__init__" + suffix))
        parents = [parent / part for parent in parents]
        if depth == package_depth:
            parents = parents[-1:]
    for folder in ("reports", "other"):
        (checkout / folder).mkdir()
    ordinary = {
        checkout / name
        for name in (
            "report.json",
            "reports/new.txt",
            "other/report",
            "other/pyproject.toml",
            "body/report",
            "py.typed",
            "conftest.py",
            "sample_check.pth",
        )
    }
    ordinary.add(roots[0].joinpath(*parts[:-1]) / "unrelated.py")
    before = snapshot()
    for path in sorted(ordinary | competing):
        if path.is_dir() or not path.parent.is_dir():
            continue
        for command in (["metrics", "list"], ["objectives", "validate"]):
            status = main([*command, str(checkout), "--output", str(path)])
            result = capsys.readouterr()
            if status == 0:
                assert path.is_file() and snapshot() == before, path
                assert path in ordinary, path
                path.unlink()
            else:
                assert status == 2 and "--output" in result.err and path in competing, path
    assert snapshot() == before


def test_dangling_competitor_cannot_start_resolving_to_a_report(checkout, capsys):
    (checkout / "checks.py").unlink()
    (checkout / "src").mkdir()
    (checkout / "src/checks.py").touch()
    (checkout / "checks.py").symlink_to("report")
    _refuses(checkout, checkout / "report", capsys)


def test_lookup_error_cannot_expose_a_module_below_a_package(checkout, monkeypatch, capsys):
    from importlib.machinery import PathFinder

    original = PathFinder.find_spec

    def fail(name, *args, **kwargs):
        if name == "sample_space":
            raise OSError("unavailable")
        return original(name, *args, **kwargs)

    (checkout / "pyproject.toml").write_text(
        _CONFIG.replace("checks:run", "sample_space.inner.check:run")
    )
    module = checkout / "sample_space/inner/check.py"
    module.parent.mkdir(parents=True)
    module.write_text("raise AssertionError()")
    monkeypatch.setattr(PathFinder, "find_spec", fail)
    _refuses(checkout, module, capsys, inexact=True)
    _refuses(checkout, checkout / "sample_space/inner/__init__.pyc", capsys, inexact=True)


def test_file_blocking_a_package_stays_protected_through_other_names(checkout, capsys):
    (checkout / "pyproject.toml").write_text(
        _CONFIG.replace("checks:run", "sample_space.inner.check:run")
    )
    (checkout / "sample_space").mkdir()
    blocking = checkout / "sample_space/inner"
    blocking.write_text("original")
    alias = checkout / "report"
    alias.hardlink_to(blocking)
    _refuses(checkout, alias, capsys)


@pytest.mark.parametrize(
    ("target", "provider", "destination"),
    [
        ("pk.check", "src/pk/check.py", "pk.py"),
        ("pk.check", "src/pk/check.py", "pk/__init__.py"),
        ("single", "src/single.py", "single.py"),
        ("pk.check", "pk/check.py", "pk/check/__init__.py"),
        ("ns.check", "src/ns/check.py", "ns/check.py"),
    ],
)
def test_report_cannot_shadow_a_module_or_package(checkout, capsys, target, provider, destination):
    (checkout / "pyproject.toml").write_text(_CONFIG.replace("checks:run", f"{target}:run"))
    module = checkout / provider
    module.parent.mkdir(parents=True)
    module.touch()
    if target.startswith("pk."):
        (module.parent / "__init__.py").touch()
    path = checkout / destination
    path.parent.mkdir(exist_ok=True, parents=True)
    _refuses(checkout, path, capsys)


def test_missing_module_keeps_every_import_suffix_but_allows_json(checkout, capsys):
    from importlib.machinery import all_suffixes

    (checkout / "pyproject.toml").write_text(_CONFIG.replace("checks:run", "report:run"))
    for suffix in ["", *all_suffixes()]:
        _refuses(checkout, checkout / ("report" + suffix), capsys)
    ordinary = checkout / "report.json"
    assert main(["metrics", "list", str(checkout), "--json", "--output", str(ordinary)]) == 2
    assert "report:run" in ordinary.read_text()


@pytest.mark.parametrize("directory", ["private", "corpus", "bench/cases", "ordinary"])
@pytest.mark.parametrize("broken", [False, True])
def test_multiply_linked_reports_are_never_opened(checkout, directory, broken, capsys):
    config = _CONFIG
    if directory == "corpus":
        config = config.replace("eval_targets =", 'corpora=["corpus"]\neval_targets =')
    if directory == "bench/cases":
        config = config.replace("eval_targets =", 'benchmark_packages=["bench"]\neval_targets =')
    (checkout / "pyproject.toml").write_text(config + ("invalid=[\n" if broken else ""))
    original = checkout / directory / "unlisted.json"
    original.parent.mkdir(parents=True, exist_ok=True)
    original.write_bytes(b"unchanged")
    report = checkout / "body" / "report"
    report.hardlink_to(original)
    _refuses(checkout, report, capsys, inexact=broken)
    assert original.read_bytes() == b"unchanged"


@pytest.mark.parametrize("pointer", ["measures.toml", "prompt.txt", "score.py", "private/one"])
def test_non_utf8_project_refuses_all_reports(checkout, pointer, capsys):
    (checkout / "pyproject.toml").write_bytes(b"# \xe9\n" + _CONFIG.encode())
    _refuses(checkout, checkout / pointer, capsys, inexact=True)
    report = checkout / "report"
    assert main(["metrics", "list", str(checkout), "--json", "--output", str(report)]) == 2
    assert (
        not report.exists() and _REFUSED in json.loads(capsys.readouterr().out)["error"]["message"]
    )


@pytest.mark.parametrize(
    ("pointer", "name"),
    [
        ('corpora = [[["nested.json"]]]', "nested.json"),
        ('corpora = [{bad = ["nested.json"]}]', "nested.json"),
        ('evaluator_only_paths = [["hidden"]]', "hidden/items"),
        ('[[tool.cayu.improvement.host_scorers]]\nentry_point="nested:run"', "nested.py"),
        ('[[tool.cayu.improvement.host_scorers]]\nwithheld=[["answers"]]', "answers"),
        ('[[tool.cayu.improvement.held_out]]\nsplit="items.toml"', "items.toml"),
    ],
)
@pytest.mark.parametrize("broken", [False, True])
def test_malformed_containers_keep_nested_pointers(checkout, pointer, name, broken, capsys):
    config = '[tool.cayu.improvement]\nobjectives="goals.toml"\n' + pointer + "\n"
    (checkout / "pyproject.toml").write_text(config + ("invalid=[\n" if broken else ""))
    target = checkout / name
    target.parent.mkdir(exist_ok=True)
    target.write_bytes(b"original")
    _refuses(checkout, target, capsys, inexact=True)


def test_failed_capture_stops_an_ordinary_report(checkout, monkeypatch, capsys):
    import cayu.evals.objectives as objectives

    def fail(self):
        raise OSError("incomplete")

    monkeypatch.setattr(objectives._ImprovementSource, "report_inputs", fail)
    ordinary = checkout / "report"
    ordinary.write_bytes(b"old")
    assert main(["metrics", "list", str(checkout), "--output", str(ordinary)]) == 2
    assert ordinary.read_bytes() == b"old"
    assert _REFUSED in capsys.readouterr().err


def test_uninspectable_package_prevents_output(checkout, monkeypatch, capsys):
    from pathlib import Path

    config = _CONFIG.replace("eval_targets =", 'benchmark_packages=["bench/file"]\neval_targets =')
    (checkout / "pyproject.toml").write_text(config)
    (checkout / "bench").mkdir()
    original = Path.stat

    def deny(path, *args, **kwargs):
        if path == checkout / "bench/file":
            raise PermissionError("unavailable")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", deny)
    _refuses(checkout, checkout / "bench/unlisted", capsys, inexact=True)


@pytest.mark.parametrize("by_name", [True, False])
def test_directory_protection_checks_each_side_of_a_link(checkout, capsys, by_name):
    other = checkout / "other"
    other.mkdir()
    if by_name:
        (checkout / "private/link").symlink_to(other, target_is_directory=True)
        destination = checkout / "private/link/report"
    else:
        (checkout / "alias").symlink_to(other, target_is_directory=True)
        (checkout / "pyproject.toml").write_text(
            _CONFIG.replace('["private"]', '["private", "alias"]')
        )
        destination = other / "report"
    _refuses(checkout, destination, capsys)


@pytest.mark.parametrize("header", ["[[tool.cayu]]", "[[tool]]"])
def test_skipped_project_arrays_still_protect_readable_pointers(checkout, capsys, header):
    prefix = "cayu." if header == "[[tool]]" else ""
    (checkout / "pyproject.toml").write_text(
        f'{header}\n{prefix}improvement.objectives = "goals.toml"\n'
    )
    _refuses(checkout, checkout / "goals.toml", capsys, inexact=True)
    _refuses(checkout, checkout / "prompt.txt", capsys, inexact=True)
    report = checkout / "report"
    assert main(["objectives", "validate", str(checkout), "--output", str(report), "--json"]) == 2
    assert (
        not report.exists() and _REFUSED in json.loads(capsys.readouterr().out)["error"]["message"]
    )


def test_nested_lists_of_improvement_tables_keep_their_pointers(checkout, capsys):
    (checkout / "pyproject.toml").write_text(
        '[tool.cayu]\nimprovement = [[{objectives="goals.toml"}]]\n'
    )
    _refuses(checkout, checkout / "goals.toml", capsys, inexact=True)


def test_missing_siblings_share_parent_resolution(tmp_path, monkeypatch):
    from pathlib import Path

    missing = tmp_path / "missing"
    missing.mkdir()
    (tmp_path / "pyproject.toml").write_text(
        "[tool.cayu.improvement]\ncorpora=" + json.dumps([f"missing/{i}" for i in range(100)])
    )
    original = Path.resolve
    visits = []

    def count(path, *args, **kwargs):
        if path == missing or path.parent == missing:
            visits.append(path)
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, "resolve", count)
    report = tmp_path / "report"
    assert main(["objectives", "validate", str(tmp_path), "--output", str(report)]) == 2
    assert report.exists()
    assert visits == [missing]


@pytest.mark.parametrize("project_first", [False, True], ids=["first", "after-project"])
@pytest.mark.parametrize(
    "state",
    [
        "invalid",
        "bom",
        "stray-prefix",
        "stray-suffix",
        "missing-bracket",
        "inside-bracket",
        "before-comment",
        "missing-opening",
        "equals-prefix",
        "bracket-in-array",
        "zero-width",
        "nested",
        "integer",
        "list-as-string",
        "string-as-list",
        "parent",
        "dot",
        "slash",
        "absolute",
        "loop",
        "restricted",
        "long",
    ],
)
def test_all_project_errors_preserve_inputs(checkout, capsys, project_first, state):
    import os

    project = checkout / "pyproject.toml"
    (checkout / "cases").write_text("original")
    header = "[tool.cayu.improvement]"
    pointer = {
        "parent": "body/../cases",
        "dot": "./cases",
        "slash": "cases/",
        "absolute": str(checkout / "cases"),
    }.get(state, "cases")
    corpora = [pointer]
    if state == "loop":
        (checkout / "loop").symlink_to("loop")
        corpora.append("loop")
    if state == "long":
        corpora.append("x" * 5000)
    locked = checkout / "restricted"
    if state == "restricted":
        if not hasattr(os, "geteuid") or os.geteuid() == 0:
            pytest.skip("requires directory search permissions")
        locked.mkdir()
        (locked / "hidden").touch()
        (checkout / "linked").symlink_to(locked / "hidden")
        corpora.append("linked")
    value = json.dumps(pointer if state == "string-as-list" else corpora)
    config = _CONFIG.replace(header, f"{header}\ncorpora={value}")
    if state == "list-as-string":
        config = config.replace('"goals.toml"', '["goals.toml"]')
    damaged = {
        "stray-prefix": "!" + header,
        "stray-suffix": header + "?",
        "missing-bracket": header[:-1],
        "inside-bracket": header[:-1] + "!]",
        "before-comment": header[:-1] + " # settings",
        "missing-opening": header[1:],
        "equals-prefix": "=" + header,
        "zero-width": "\u200b\u200c\u2060" + header,
    }
    config = config.replace(header, damaged.get(state, header))
    if state == "bracket-in-array":
        config = config.replace('corpora=["cases"]', 'corpora=[\n"cases", "[data]"\n]') + "bad=[\n"
    if project_first:
        config = '[project]\nname="example"\n' + config
    if state == "bom":
        config = "\ufeff" + config
    if state == "nested":
        config += "bad=" + "[" * 3000 + "]" * 3000 + "\n"
    if state == "integer":
        config += "bad=" + "9" * 5000 + "\n"
    if state == "invalid":
        config += "bad=[\n"
    project.write_text(config)
    if state == "restricted":
        locked.chmod(0)
    try:
        for name in (
            "pyproject.toml",
            "goals.toml",
            "measures.toml",
            "prompt.txt",
            "cases",
            "checks.py",
            "score.py",
            "private/one",
            "private/two",
            "private/split.toml",
        ):
            _refuses(checkout, checkout / name, capsys, inexact=True)
        report = checkout / "report"
        assert main(["metrics", "list", str(checkout), "--json", "--output", str(report)]) == 2
        assert not report.exists()
        assert _REFUSED in json.loads(capsys.readouterr().out)["error"]["message"]
    finally:
        if state == "restricted":
            locked.chmod(0o700)


@pytest.mark.parametrize("state", ["valid", "missing", "broken", "objectives", "metrics"])
def test_directory_destination_reports_a_directory_error(checkout, capsys, state):
    import errno
    import os

    if state == "missing":
        (checkout / "pyproject.toml").write_text("")
    elif state == "broken":
        (checkout / "pyproject.toml").write_text(_CONFIG + "bad=[\n")
    elif state == "objectives":
        (checkout / "goals.toml").write_text("bad=[")
    elif state == "metrics":
        (checkout / "measures.toml").write_text("bad=[")
    destination = checkout / "reports"
    (destination / "nested").mkdir(parents=True)
    for command in (["metrics", "list"], ["objectives", "validate"]):
        for flags in ([], ["--json"]):
            assert main([*command, str(checkout), *flags, "--output", str(destination)]) == 2
            result = capsys.readouterr()
            if state in {"valid", "missing"}:
                assert "could not write output" in result.err
                assert os.strerror(errno.EISDIR) in result.err
            else:
                assert _REFUSED in result.out + result.err
            assert "hard link" not in result.err + result.out


@pytest.mark.parametrize("document", ["pyproject.toml", "goals.toml", "measures.toml"])
@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-16-be", "utf-32-le", "utf-32-be", "nul"])
def test_ambiguous_encoding_refuses_file_output(checkout, capsys, document, encoding):
    path = checkout / document
    source = path.read_text()
    path.write_bytes(
        source.encode("utf-16-le") if encoding == "nul" else ("\ufeff" + source).encode(encoding)
    )
    report = checkout / "report"
    report.write_bytes(b"old")
    for command in (["metrics", "list"], ["objectives", "validate"]):
        for flags in ([], ["--json"]):
            assert main([*command, str(checkout), *flags, "--output", str(report)]) == 2
            result = capsys.readouterr()
            message = json.loads(result.out)["error"]["message"] if flags else result.err
            assert _REFUSED in message
            assert report.read_bytes() == b"old"


@pytest.mark.parametrize("scope", ["objectives", "metrics"])
@pytest.mark.parametrize("defect", ["latin", "bom", "zero-width", "oversize"])
def test_unreadable_documents_prevent_writes_to_nested_inputs(checkout, capsys, scope, defect):
    if scope == "objectives":
        path = checkout / "goals.toml"
        raw = b'[mutable_surfaces]\nbody_paths=["only.txt"]\n'
        target = checkout / "only.txt"
    else:
        path = checkout / "measures.toml"
        raw = b'[[metrics]]\nsource.eval_target="only:run"\n'
        target = checkout / "only.py"
    target.write_bytes(b"original")
    prefix = {
        "latin": b"# \xe9\n",
        "bom": b"\xef\xbb\xbf",
        "zero-width": "\u200b".encode(),
        "oversize": b"#\n" * (1 << 19),
    }[defect]
    path.write_bytes(prefix + raw)
    _refuses(checkout, target, capsys, inexact=True)
    _refuses(checkout, checkout / "unrelated", capsys, inexact=True)


def test_nested_body_limit_refuses_an_ordinary_report(checkout, capsys):
    paths = [f"body/{i}" for i in range(257)]
    (checkout / "goals.toml").write_text("[mutable_surfaces]\nbody_paths=" + json.dumps(paths))
    report = checkout / "report"
    report.write_bytes(b"old")
    for command in (["metrics", "list"], ["objectives", "validate"]):
        for flags in ([], ["--json"]):
            assert main([*command, str(checkout), *flags, "--output", str(report)]) == 2
            result = capsys.readouterr()
            assert report.read_bytes() == b"old"
            message = json.loads(result.out)["error"]["message"] if flags else result.err
            assert "256" in message and _REFUSED in message


def test_missing_candidate_in_linked_source_directory(checkout, capsys):
    source = checkout / "sources"
    source.mkdir()
    (checkout / "src").symlink_to(source, target_is_directory=True)
    (checkout / "pyproject.toml").write_text(_CONFIG.replace('["checks:run"]', '["absent:run"]'))
    _refuses(checkout, source / "absent.py", capsys)


@pytest.mark.parametrize("linked_input", [False, True])
def test_name_protection_when_parent_traversal_follows_a_link(
    checkout, capsys, linked_input, monkeypatch
):
    # The normalized name is prompt.txt, but following jump before .. selects
    # other/prompt.txt. File identity and resolved paths alone cannot match.
    child = checkout / "other/child"
    child.mkdir(parents=True)
    (checkout / "jump").symlink_to(child, target_is_directory=True)
    (checkout / "other/prompt.txt").write_bytes(b"other")
    if linked_input:
        from pathlib import Path

        original = Path.lstat

        def deny(path, *args, **kwargs):
            if path == checkout / "prompt.txt":
                raise PermissionError("use the destination name before probing aliases")
            return original(path, *args, **kwargs)

        monkeypatch.setattr(Path, "lstat", deny)
        report = checkout / "alias"
        report.symlink_to(checkout / "prompt.txt")
    else:
        report = checkout / "jump/../prompt.txt"
    _refuses(checkout, report, capsys)


@pytest.mark.parametrize("contents", ["comments", "dependencies", "nearer-project"])
@pytest.mark.parametrize("metrics", [True, False])
@pytest.mark.parametrize("command", [["objectives", "validate"], ["metrics", "list"]])
def test_large_project_file_allows_reports_and_keeps_inputs(
    checkout, capsys, contents, metrics, command
):
    size = 6 * (1 << 20) // 5  # 1.2 MiB
    metadata = '[project]\nname="example"\nversion="1"\n'
    if contents == "dependencies":
        dependencies = ",\n".join(f'"example-{i:05}-{"a" * 80}>=1"' for i in range(12000))
        metadata += f"dependencies=[{dependencies}]\n"
    config = _CONFIG if metrics else _CONFIG.replace('metrics = "measures.toml"\n', "")
    start = checkout
    if contents == "nearer-project":
        # A nearer file without Cayu settings must not block the upward search.
        (checkout / "pyproject.toml").write_text(config)
        start = checkout / "subdir"
        start.mkdir()
        config = ""
    project = start / "pyproject.toml"
    padding = "#" * (size - len(metadata) - len(config) - 1)
    project.write_bytes(f"{metadata}{padding}\n{config}".encode())
    assert project.stat().st_size == size
    args = [*command, str(start), "--json"]
    assert main(args) == 0
    terminal = capsys.readouterr().out
    report = start / "report.json"
    assert main([*args, "--output", str(report)]) == 0
    assert report.read_text() == terminal
    assert not capsys.readouterr().out

    for path in (project, checkout / ("measures.toml" if metrics else "goals.toml")):
        before = path.read_bytes()
        assert main([*args, "--output", str(path)]) == 2
        assert path.read_bytes() == before
        assert "must not overwrite" in json.loads(capsys.readouterr().out)["error"]["message"]


@pytest.mark.parametrize("name", ["benchmark.json", "custom.json"])
def test_root_manifest_refuses_every_output(tmp_path, capsys, name):
    from cayu.evals.benchmark_package import load_benchmark_package
    from cayu.evals.benchmark_synthetic import write_synthetic_benchmark_package

    root = tmp_path / "project"
    manifest = write_synthetic_benchmark_package(root).rename(root / name)
    data = root / load_benchmark_package(manifest).package.files[0].path
    (root / "pyproject.toml").write_text(
        f'[tool.cayu.improvement]\nobjectives="goals.toml"\nbenchmark_packages=["{name}"]\n'
    )
    (root / "goals.toml").write_text(_GOALS.split("[mutable_surfaces]")[0])
    for target in (data, manifest, root / "report", tmp_path / "outside"):
        _refuses(root, target, capsys, inexact=True)


def _reference_is_normalized_relative_posix_path(value: str) -> bool:
    from pathlib import PurePosixPath

    path = PurePosixPath(value)
    return not (
        path.is_absolute()
        or "\\" in value
        or ":" in value
        or any(part in {"", ".", ".."} for part in value.split("/"))
        or path.as_posix() != value
    )


def _reference_report_inputs(source):
    from cayu.evals.benchmark_package import _BENCHMARK_MANIFEST_NAME, _benchmark_manifest_path
    from cayu.evals.objectives import (
        _InexactInputs,
        _input_document,
        _module_attribute,
        _pointers,
        _project_path,
        _ReportInputs,
        _resolve_module,
    )

    root = source.pyproject.parent
    paths: dict[Path, bool] = {}
    lookups: set[Path] = set()
    modules: set[str] = set()
    documents = [("improvement", source.improvement)]
    while documents:
        scope, table = documents.pop()
        for kind, value in _pointers(scope, table):
            if kind == "module":
                try:
                    modules.add(_module_attribute(value, "eval target"))
                except ValueError as exc:
                    raise _InexactInputs(
                        "a module reference must use module:attribute syntax"
                    ) from exc
            else:
                try:
                    path = root / _project_path(value, "input")
                except ValueError as exc:
                    raise _InexactInputs(
                        "an input is not a normalized project-relative path"
                    ) from exc
                tree = kind in {"path", "private", "package"}
                paths[path] = paths.get(path, False) or tree
                if kind in {"objectives", "metrics"}:
                    documents.append((kind, _input_document(root, value, kind)))
                else:
                    try:
                        path.stat()
                    except (FileNotFoundError, NotADirectoryError):
                        present = False
                    else:
                        present = True
                    if kind == "package":
                        manifest = (
                            _benchmark_manifest_path(path)
                            if present or path.name == _BENCHMARK_MANIFEST_NAME
                            else path / _BENCHMARK_MANIFEST_NAME
                        )
                        if manifest.parent == root:
                            raise _InexactInputs(
                                "a benchmark manifest at the project root needs its own directory"
                            )
                        paths[manifest.parent] = True
                        paths.setdefault(manifest, False)
    for target in modules:
        for path in _resolve_module(root, target, lookups=lookups).files:
            paths[path] = True
    return _ReportInputs(paths, lookups)


def _reference_output_refusal(output: str, start: Path, inputs) -> str | None:
    import stat

    from cayu.cli.objectives import _DestinationCheckError

    if "\x00" in output:
        return "Remove the NUL byte from --output."
    requested = Path(os.path.abspath(output))
    try:
        try:
            destination = Path(output).resolve(strict=True)
            info = destination.stat()
            if not stat.S_ISDIR(info.st_mode) and info.st_nlink > 1:
                return "--output must not overwrite a file with multiple hard links. Choose another report path."
        except FileNotFoundError:
            info = None
            destination = Path(output).resolve()
    except Exception as exc:
        raise _DestinationCheckError() from exc
    directory = start.resolve()
    project_files = ((p / "pyproject.toml", False) for p in (directory, *directory.parents))

    def protected(snapshot):
        yield from snapshot.paths.items()
        for path in snapshot.candidates():
            if path.name not in (requested.name, destination.name):
                try:
                    mode = path.lstat().st_mode
                except (FileNotFoundError, NotADirectoryError):
                    continue
                if not stat.S_ISLNK(mode):
                    continue
            yield path, False

    parents: dict[Path, Path] = {}

    def check(paths):
        for path, tree in paths:
            lexical = Path(os.path.abspath(path))
            conflict = requested == lexical or destination == lexical
            if tree:
                conflict |= requested.is_relative_to(lexical) or destination.is_relative_to(lexical)
            if not conflict:
                try:
                    path.lstat()
                except (FileNotFoundError, NotADirectoryError):
                    parent = path.parent
                    if parent not in parents:
                        parents[parent] = parent.resolve()
                    resolved = Path(os.path.abspath(parents[parent] / path.name))
                else:
                    resolved = path.resolve()
                    if info is not None:
                        try:
                            conflict = os.path.samestat(info, path.stat())
                        except FileNotFoundError:
                            conflict = False
                conflict |= destination == resolved or (
                    tree and destination.is_relative_to(resolved)
                )
            if conflict:
                return f"--output must not overwrite {path}. Choose another report path."
        return None

    return check(project_files) or check(protected(inputs))


def _trace_filesystem_calls(monkeypatch, fn, *fn_args):
    """Run ``fn(*fn_args)`` while recording filesystem inspection calls and arguments in order."""
    trace: list[tuple[object, ...]] = []
    orig_stat = os.stat
    orig_lstat = os.lstat
    orig_readlink = os.readlink
    orig_realpath = os.path.realpath
    orig_resolve = Path.resolve
    orig_samestat = os.path.samestat
    orig_scandir = os.scandir
    orig_listdir = os.listdir

    def fmt_arg(value):
        return os.fspath(value) if isinstance(value, (str, bytes, os.PathLike)) else value

    def wrapped_stat(path, *args, **kwargs):
        trace.append(("os.stat", fmt_arg(path), kwargs.get("follow_symlinks", True)))
        return orig_stat(path, *args, **kwargs)

    def wrapped_lstat(path, *args, **kwargs):
        trace.append(("os.lstat", fmt_arg(path)))
        return orig_lstat(path, *args, **kwargs)

    def wrapped_readlink(path, *args, **kwargs):
        trace.append(("os.readlink", fmt_arg(path)))
        return orig_readlink(path, *args, **kwargs)

    def wrapped_realpath(path, *args, **kwargs):
        trace.append(("os.path.realpath", fmt_arg(path), kwargs.get("strict", False)))
        return orig_realpath(path, *args, **kwargs)

    def wrapped_resolve(self, strict=False):
        trace.append(("Path.resolve", str(self), strict))
        return orig_resolve(self, strict=strict)

    def wrapped_samestat(s1, s2):
        trace.append(("os.path.samestat", (s1.st_dev, s1.st_ino), (s2.st_dev, s2.st_ino)))
        return orig_samestat(s1, s2)

    def wrapped_scandir(path="."):
        trace.append(("os.scandir", fmt_arg(path)))
        return orig_scandir(path)

    def wrapped_listdir(path="."):
        trace.append(("os.listdir", fmt_arg(path)))
        return orig_listdir(path)

    with monkeypatch.context() as mp:
        mp.setattr(os, "stat", wrapped_stat)
        mp.setattr(os, "lstat", wrapped_lstat)
        mp.setattr(os, "readlink", wrapped_readlink)
        mp.setattr(os.path, "realpath", wrapped_realpath)
        mp.setattr(Path, "resolve", wrapped_resolve)
        mp.setattr(os.path, "samestat", wrapped_samestat)
        mp.setattr(os, "scandir", wrapped_scandir)
        mp.setattr(os, "listdir", wrapped_listdir)
        try:
            outcome = ("ok", fn(*fn_args))
        except Exception as exc:
            outcome = ("exc", type(exc), str(exc))
    return outcome, trace


def test_output_guard_matches_reference_filesystem_call_trace(tmp_path, monkeypatch):
    import random

    from cayu.cli.objectives import _output_refusal
    from cayu.evals.objectives import _discover_improvement

    rng = random.Random(17)
    outside = tmp_path / "outside.txt"
    outside.write_text("external", encoding="utf-8")
    outside_hard = tmp_path / "hard_a.txt"
    outside_hard.write_text("two links", encoding="utf-8")
    outside_hard_b = tmp_path / "hard_b.txt"
    os.link(outside_hard, outside_hard_b)

    comparisons = 0
    for tree_index in range(4):
        root = tmp_path / f"tree_{tree_index}"
        root.mkdir()
        (root / "goals.toml").write_text(_GOALS, encoding="utf-8")
        (root / "metrics.toml").write_text(
            "schema_version = 1\n"
            "[[metrics]]\n"
            'id = "m1"\n'
            'kind = "pass_rate"\n'
            'source = { kind = "eval_target", eval_target = "pkg.mod:fn" }\n',
            encoding="utf-8",
        )
        (root / "pkg").mkdir()
        (root / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (root / "pkg" / "mod.py").write_text("fn = None\n", encoding="utf-8")
        (root / "data").mkdir()
        (root / "data-old").mkdir()
        (root / "data.old").mkdir()
        (root / "dataX").mkdir()
        (root / "corpus.json").write_text("{}", encoding="utf-8")
        (root / "bench").mkdir()
        (root / "bench" / "benchmark.json").write_text("{}", encoding="utf-8")

        withheld: list[str] = []
        for idx in range(12):
            sub = rng.choice(["data", "data/sub", "data/deep/nested"])
            rel = f"{sub}/item_{idx}.txt"
            withheld.append(rel)
            target = root / rel
            kind = rng.choice(["missing", "file", "symlink_file", "dangling", "hardlink"])
            if kind == "file":
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(f"val-{idx}", encoding="utf-8")
            elif kind == "symlink_file" and sys.platform != "win32":
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(outside)
            elif kind == "dangling" and sys.platform != "win32":
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(tmp_path / f"dangling_{tree_index}_{idx}.txt")
            elif kind == "hardlink":
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tmp_path / f"linked_src_{tree_index}_{idx}.txt"
                src.write_text("shared", encoding="utf-8")
                os.link(src, target)
        # Repeat an entry across scorers and overlap a module path with a corpus/body path.
        withheld_dup = [withheld[0], withheld[-1]]

        body_paths = ["pkg/mod.py"] if tree_index % 2 == 0 else []
        if body_paths:
            (root / "goals.toml").write_text(
                _GOALS.replace(
                    'body_paths = ["prompt.txt", "body"]', 'body_paths = ["pkg/mod.py"]'
                ),
                encoding="utf-8",
            )

        (root / "pyproject.toml").write_text(
            "[tool.cayu.improvement]\n"
            'objectives = "goals.toml"\n'
            'metrics = "metrics.toml"\n'
            'corpora = ["corpus.json"]\n'
            'benchmark_packages = ["bench", "missing_bench"]\n'
            'evaluator_only_paths = ["data"]\n'
            'eval_targets = ["pkg.mod:fn"]\n'
            '[tool.cayu.improvement.host_scorers."pkg.mod:fn"]\n'
            'entry_point = "pkg.mod:fn"\n'
            f"withheld = {json.dumps(withheld)}\n"
            '[tool.cayu.improvement.host_scorers."other.mod:fn"]\n'
            'entry_point = "other.mod:fn"\n'
            f"withheld = {json.dumps(withheld_dup)}\n"
            '[tool.cayu.improvement.held_out."pkg.mod:fn"]\n'
            f'split = "{withheld[0]}"\n',
            encoding="utf-8",
        )

        source = _discover_improvement(root, report_issues=[])
        assert source is not None

        # Warm PathFinder cache so module discovery does not differ between first and second run.
        _ = source.report_inputs()

        ref_in_outcome, ref_in_trace = _trace_filesystem_calls(
            monkeypatch, _reference_report_inputs, source
        )
        act_in_outcome, act_in_trace = _trace_filesystem_calls(monkeypatch, source.report_inputs)
        assert ref_in_outcome[0] == "ok" and act_in_outcome[0] == "ok"
        assert act_in_trace == ref_in_trace
        assert not any(call[0] in {"os.scandir", "os.listdir"} for call in act_in_trace)

        ref_inputs = ref_in_outcome[1]
        act_inputs = act_in_outcome[1]

        outputs = [
            str(tmp_path / f"report_{tree_index}.json"),
            str(outside),
            str(outside_hard),
            str(root / "data-old" / "report.json"),
            str(root / "data.old" / "report.json"),
            str(root / "dataX" / "report.json"),
            str(root / "data" / "new_report.json"),
            str(root / withheld[0]),
            str(root / withheld[-1]),
            str(root / "pyproject.toml"),
            str(root / "pkg" / "mod.py"),
            str(root / "bench" / "nested.json"),
            str(root / "missing_bench" / "benchmark.json"),
            str(root / "data" / ".." / "data-old" / "ok.json"),
            str(root / "data" / ".." / "data" / "blocked.json"),
            str(root),
            "bad\x00out.json",
        ]
        if sys.platform != "win32":
            outputs.append(str(tmp_path / f"dangling_{tree_index}_0.txt"))

        for output in outputs:
            ref_out, ref_trace = _trace_filesystem_calls(
                monkeypatch, _reference_output_refusal, output, root, ref_inputs
            )
            act_out, act_trace = _trace_filesystem_calls(
                monkeypatch, _output_refusal, output, root, act_inputs
            )
            assert act_out == ref_out, f"decision mismatch for {output!r}"
            assert act_trace == ref_trace, f"trace mismatch for {output!r}"
            assert not any(call[0] in {"os.scandir", "os.listdir"} for call in act_trace)
            comparisons += 1

    if sys.platform != "win32":
        loop_root = tmp_path / "loop_tree"
        loop_root.mkdir()
        (loop_root / "goals.toml").write_text(_GOALS, encoding="utf-8")
        (loop_root / "data").mkdir()
        loop = loop_root / "data" / "loop.txt"
        loop.symlink_to(loop)
        (loop_root / "pyproject.toml").write_text(
            "[tool.cayu.improvement]\n"
            'objectives = "goals.toml"\n'
            'evaluator_only_paths = ["data"]\n'
            '[tool.cayu.improvement.host_scorers."s:run"]\n'
            'entry_point = "s:run"\n'
            'withheld = ["data/loop.txt"]\n',
            encoding="utf-8",
        )
        loop_source = _discover_improvement(loop_root, report_issues=[])
        assert loop_source is not None
        ref_err, ref_err_trace = _trace_filesystem_calls(
            monkeypatch, _reference_report_inputs, loop_source
        )
        act_err, act_err_trace = _trace_filesystem_calls(monkeypatch, loop_source.report_inputs)
        assert act_err[0] == "exc" and act_err == ref_err
        assert act_err_trace == ref_err_trace
        assert not any(call[0] in {"os.scandir", "os.listdir"} for call in act_err_trace)

    assert comparisons >= 68


def test_path_logic_matches_reference_over_generated_cases(tmp_path):
    import random
    import unicodedata

    from cayu.cli.objectives import _output_refusal
    from cayu.evals.benchmark_package import _is_normalized_relative_posix_path
    from cayu.evals.objectives import _ReportInputs

    rng = random.Random(2026)

    # 1. Normalized relative POSIX path oracle (explicit edge cases + 2,500 seeded random strings).
    deep_valid = "/".join(f"d{i}" for i in range(45))
    deep_dot = "/".join([*(f"d{i}" for i in range(40)), ".", "leaf"])
    deep_dotdot = "/".join([*(f"d{i}" for i in range(40)), "..", "leaf"])
    deep_empty = "/".join([*(f"d{i}" for i in range(40)), "", "leaf"])
    nfc = unicodedata.normalize("NFC", "caf\u00e9")
    nfd = unicodedata.normalize("NFD", "caf\u00e9")
    raw_bytes_name = os.fsdecode(b"bad\xffname")
    raw_bytes_dir = os.fsdecode(b"dir\xfe/leaf\xff")

    explicit_paths = [
        "",
        "/",
        "//",
        "///",
        ".",
        "..",
        "...",
        "./a",
        "a/.",
        "a/./b",
        "a/..",
        "a/../b",
        "a//b",
        "a/",
        "/a",
        "a\\b",
        "c:a",
        ".hidden",
        "a/.hidden",
        "a/..b",
        "a/b..",
        "data",
        "data-old",
        "data.old",
        "dataX",
        "Data/File.txt",
        "data/file.txt",
        "DATA/FILE.TXT",
        f"{nfc}/file.txt",
        f"{nfd}/file.txt",
        raw_bytes_name,
        raw_bytes_dir,
        deep_valid,
        deep_dot,
        deep_dotdot,
        deep_empty,
    ]
    alphabet = [
        "data",
        "data-old",
        "data.old",
        "dataX",
        "Data",
        "DATA",
        "/",
        ".",
        "..",
        "\\",
        ":",
        "",
        " ",
        "\x00",
        nfc,
        nfd,
        raw_bytes_name,
    ]
    generated_paths = ["".join(rng.choices(alphabet, k=rng.randint(0, 8))) for _ in range(2500)]
    path_samples = [*explicit_paths, *generated_paths]
    for value in path_samples:
        assert _is_normalized_relative_posix_path(value) == (
            _reference_is_normalized_relative_posix_path(value)
        ), repr(value)

    # 2. _output_refusal lexical, ancestor, normcase, symlink, deep-path, NFC/NFD, non-UTF-8 oracle.
    root = tmp_path / "proj"
    root.mkdir()
    (root / "pyproject.toml").write_text("", encoding="utf-8")
    deep_rel = "/".join(f"p{i}" for i in range(42))
    (root / deep_rel).parent.mkdir(parents=True, exist_ok=True)
    (root / deep_rel).write_text("deep", encoding="utf-8")

    protected_rels: dict[str, bool] = {
        "data": True,
        "data/secret.txt": False,
        "Data/upper.txt": True,
        f"{nfc}/a.txt": True,
        f"{nfd}/b.txt": False,
        deep_rel: False,
        "/".join(f"p{i}" for i in range(30)): True,
    }
    for rel in ("data", "data-old", "data.old", "dataX", "Data", "DATA"):
        (root / rel).mkdir(exist_ok=True)
    (root / "data" / "secret.txt").write_text("s", encoding="utf-8")
    if sys.platform != "win32":
        raw_dir = os.fsdecode(b"dir\xfe")
        protected_rels[raw_dir] = True
        protected_rels[raw_bytes_dir] = False
        try:
            raw_parent = root / raw_dir
            raw_parent.mkdir(exist_ok=True)
            (raw_parent / os.fsdecode(b"leaf\xff")).write_text("raw", encoding="utf-8")
        except OSError:
            pass

    ref_inputs = _ReportInputs({root / rel: tree for rel, tree in protected_rels.items()}, set())
    act_inputs = _ReportInputs({}, set(), root=root, relative_paths=dict(protected_rels))

    candidate_outputs: list[str] = [
        str(root),
        str(Path(root.anchor)),
        f"{root}/",
        f"{root}//data//secret.txt",
        f"{root}/./data/secret.txt",
        f"{root}/data/sub/../secret.txt",
        f"{root}/data/sub/report.json",
        f"{root}/data-old/report.json",
        f"{root}/data.old/report.json",
        f"{root}/dataX/report.json",
        f"{root}/Data/upper.txt",
        f"{root}/Data/upper.txt/child",
        f"{root}/data/upper.txt",
        f"{root}/DATA/upper.txt",
        f"{root}/{nfc}/a.txt",
        f"{root}/{nfc}/a.txt/child",
        f"{root}/{nfd}/a.txt",
        f"{root}/{nfd}/b.txt",
        f"{root}/{nfc}/b.txt",
        f"{root}/{deep_rel}",
        f"{root}/" + "/".join(f"p{i}" for i in range(30)) + "/extra.json",
        f"{root}/" + "/".join(f"p{i}" for i in range(29)) + "/p30-old/extra.json",
        f"{root}/data/..",
        f"{root}/data//",
        f"{root}/data-old/../data/secret.txt",
    ]
    if sys.platform != "win32":
        raw_other = os.fsdecode(b"dir\xfe/other\xfd")
        raw_lookalike = os.fsdecode(b"dir\xfe-old/report.json")
        candidate_outputs.extend(
            [
                f"{root}/{raw_bytes_dir}",
                f"{root}/{raw_bytes_dir}/nested",
                f"{root}/{raw_other}",
                f"{root}/{raw_lookalike}",
                f"{root}/{raw_bytes_name}",
            ]
        )

    # Generate 200 seeded path combinations with look-alike prefixes, dots, slashes, and case variants.
    segments = [
        "data",
        "data-old",
        "data.old",
        "dataX",
        "Data",
        "DATA",
        "secret.txt",
        "upper.txt",
        nfc,
        nfd,
        "a.txt",
        "b.txt",
        ".",
        "..",
        "",
        "p0",
    ]
    for _ in range(200):
        parts = rng.choices(segments, k=rng.randint(1, 5))
        joined = "/".join(parts)
        if rng.random() < 0.25:
            joined += "/"
        candidate_outputs.append(f"{root}/{joined}")

    def refusal_outcome(fn):
        try:
            return ("ok", fn())
        except Exception as exc:
            return ("exc", type(exc), str(exc))

    for output in candidate_outputs:
        assert refusal_outcome(
            lambda output=output: _output_refusal(output, root, act_inputs)
        ) == refusal_outcome(
            lambda output=output: _reference_output_refusal(output, root, ref_inputs)
        ), repr(output)


def test_cli_refusals_and_filesystem_errors_match_reference_byte_for_byte(
    tmp_path, capsys, monkeypatch
):
    from cayu.cli import objectives as cli_objectives
    from cayu.evals.objectives import _ImprovementSource

    def run_pair(
        argv: list[str],
        out_path: Path,
        older_bytes: bytes | None = None,
        *,
        reset_file: bool = True,
    ):
        results = []
        for use_reference in (False, True):
            if reset_file:
                if out_path.exists() or out_path.is_symlink():
                    out_path.unlink()
                if older_bytes is not None:
                    out_path.write_bytes(older_bytes)
            with monkeypatch.context() as mp:
                if use_reference:
                    mp.setattr(_ImprovementSource, "report_inputs", _reference_report_inputs)
                    mp.setattr(cli_objectives, "_output_refusal", _reference_output_refusal)
                code = main(argv)
            captured = capsys.readouterr()
            after_bytes = out_path.read_bytes() if out_path.exists() else None
            results.append((code, captured.out, captured.err, after_bytes))
        actual, reference = results
        assert actual == reference, f"CLI mismatch for {argv!r}"
        return actual

    # 1. Direct and tree refusals, plus symlink loop (ELOOP) and over-limit component (ENAMETOOLONG).
    root = tmp_path / "project"
    root.mkdir()
    (root / "goals.toml").write_text(_GOALS, encoding="utf-8")
    (root / "metrics.toml").write_text("schema_version = 1\nmetrics = []\n", encoding="utf-8")
    (root / "private").mkdir()
    (root / "private" / "secret.txt").write_text("sealed", encoding="utf-8")

    def write_pyproject(withheld: list[str]):
        (root / "pyproject.toml").write_text(
            "[tool.cayu.improvement]\n"
            'objectives = "goals.toml"\n'
            'metrics = "metrics.toml"\n'
            'evaluator_only_paths = ["private"]\n'
            '[tool.cayu.improvement.host_scorers."s:run"]\n'
            'entry_point = "s:run"\n'
            f"withheld = {json.dumps(withheld)}\n",
            encoding="utf-8",
        )

    write_pyproject(["private/secret.txt"])
    for cmd in (["objectives", "validate"], ["metrics", "list"]):
        for fmt_args in ([], ["--json"]):
            # Direct refusal on existing withheld file.
            out_secret = root / "private" / "secret.txt"
            res = run_pair(
                [*cmd, str(root), *fmt_args, "--output", str(out_secret)], out_secret, b"sealed"
            )
            assert res[0] == 2 and res[3] == b"sealed"
            # Tree refusal inside evaluator_only_paths (new file + older file).
            out_tree = root / "private" / "report.out"
            res = run_pair(
                [*cmd, str(root), *fmt_args, "--output", str(out_tree)], out_tree, b"older"
            )
            assert res[0] == 2 and res[3] == b"older"
            res = run_pair([*cmd, str(root), *fmt_args, "--output", str(out_tree)], out_tree, None)
            assert res[0] == 2 and res[3] is None

    # Over-limit component name (ENAMETOOLONG).
    write_pyproject([f"private/{'a' * 300}.txt"])
    out_ok = tmp_path / "report_enametoolong.out"
    for cmd in (["objectives", "validate"], ["metrics", "list"]):
        for fmt_args in ([], ["--json"]):
            res = run_pair([*cmd, str(root), *fmt_args, "--output", str(out_ok)], out_ok, b"older")
            assert res[0] == 2 and res[3] == b"older"

    # Symlink loop (ELOOP).
    if sys.platform != "win32":
        loop = root / "private" / "loop.txt"
        loop.symlink_to(loop)
        write_pyproject(["private/loop.txt"])
        out_loop = tmp_path / "report_eloop.out"
        try:
            for cmd in (["objectives", "validate"], ["metrics", "list"]):
                for fmt_args in ([], ["--json"]):
                    res = run_pair(
                        [*cmd, str(root), *fmt_args, "--output", str(out_loop)], out_loop, b"older"
                    )
                    assert res[0] == 2 and res[3] == b"older"
        finally:
            loop.unlink()

    # 2. POSIX directory modes: 0444 (readable, non-searchable), 0000 (unreadable), 0111 (execute-only).
    if sys.platform != "win32" and getattr(os, "geteuid", lambda: 1)() != 0:
        guarded = root / "guarded"
        guarded.mkdir()
        (guarded / "item.txt").write_text("sealed", encoding="utf-8")
        write_pyproject(["guarded/item.txt"])
        out_dir_mode = tmp_path / "report_dir_mode.out"
        try:
            for mode, expect_written in ((0o444, False), (0o000, False), (0o111, True)):
                os.chmod(guarded, mode)
                for cmd in (["objectives", "validate"], ["metrics", "list"]):
                    for fmt_args in ([], ["--json"]):
                        res = run_pair(
                            [*cmd, str(root), *fmt_args, "--output", str(out_dir_mode)],
                            out_dir_mode,
                            b"older",
                        )
                        assert res[0] == 2
                        if expect_written:
                            assert res[3] is not None and res[3] != b"older"
                        else:
                            assert res[3] == b"older"
            # Under 0111 (execute-only), writing to the withheld file itself is still refused.
            os.chmod(guarded, 0o111)
            for cmd in (["objectives", "validate"], ["metrics", "list"]):
                for fmt_args in ([], ["--json"]):
                    res = run_pair(
                        [*cmd, str(root), *fmt_args, "--output", str(guarded / "item.txt")],
                        guarded / "item.txt",
                        reset_file=False,
                    )
                    assert res[0] == 2 and res[3] == b"sealed"
        finally:
            os.chmod(guarded, 0o755)


def test_max_withheld_paths_guard_protects_and_allows(tmp_path):
    from cayu.cli.objectives import _output_refusal
    from cayu.evals.objectives import _discover_improvement

    root = tmp_path / "project"
    root.mkdir()
    (root / "goals.toml").write_text(_GOALS)
    (root / "private").mkdir()
    lines = [
        "[tool.cayu.improvement]",
        'objectives = "goals.toml"',
        'evaluator_only_paths = ["private"]',
    ]
    for scorer in range(256):
        entries = [f"private/w_{scorer}_{i}.txt" for i in range(256)]
        lines.append(f'[tool.cayu.improvement.host_scorers."s{scorer}:run"]')
        lines.append(f'entry_point = "s{scorer}:run"')
        lines.append("withheld = " + json.dumps(entries))
    (root / "pyproject.toml").write_text("\n".join(lines) + "\n")

    source = _discover_improvement(root, report_issues=[])
    assert source is not None
    inputs = source.report_inputs()
    assert len(inputs.relative_paths) == 256 * 256 + 4
    assert _output_refusal(str(tmp_path / "report.json"), root, inputs) is None
    assert "must not overwrite" in (
        _output_refusal(str(root / "private" / "w_255_255.txt"), root, inputs) or ""
    )


def test_output_guard_matches_reference_with_windows_path_normalization(monkeypatch):
    import ntpath
    from pathlib import PureWindowsPath

    from cayu.cli import objectives as cli_objectives
    from cayu.evals.objectives import _ReportInputs

    cwd = r"C:\proj"
    link_map = {
        ntpath.normcase(r"C:\proj\link"): r"C:\real_private",
        ntpath.normcase(r"C:\proj\dir.\link"): r"C:\real_dir",
    }

    def win_abspath(value: str | os.PathLike[str]) -> str:
        raw = os.fspath(value)
        drive, rest = ntpath.splitdrive(raw)
        if not drive:
            joined = ntpath.join(cwd, raw)
        elif not rest.startswith(("\\", "/")):
            # Drive-relative form like "C:private\\answers." resolves against cwd on that drive.
            base = cwd if drive.lower() == "c:" else f"{drive}\\"
            joined = ntpath.join(base, rest)
        else:
            joined = raw
        norm = ntpath.normpath(joined)
        head, tail = ntpath.split(norm)
        # Windows GetFullPathNameW strips trailing dots and spaces from the final component.
        stripped = tail.rstrip(" .")
        if stripped and stripped != tail:
            return ntpath.join(head, stripped)
        return norm

    class _WinPath(PureWindowsPath):
        def lstat(self):
            raise FileNotFoundError(str(self))

        def stat(self):
            raise FileNotFoundError(str(self))

        def resolve(self, strict: bool = False):
            if strict:
                raise FileNotFoundError(str(self))
            full = win_abspath(str(self))
            key = ntpath.normcase(full)
            for src, dst in link_map.items():
                if key == src:
                    return _WinPath(dst)
                if key.startswith(src + "\\"):
                    return _WinPath(dst + full[len(src) :])
            return _WinPath(full)

    protected_rels: dict[str, bool] = {
        "private/answers.": False,
        "private/spaced ": False,
        "link/answers.": False,
        "dir./answers.": False,
        "dir./link/leaf ": False,
        "dir": True,
        "dir.": True,
        "Data/Tree": True,
    }
    outputs = [
        r"private\answers",
        r"private\answers.",
        r"C:\proj\private\answers",
        r"C:/proj/private\answers",
        r"C:\PROJ\PRIVATE\ANSWERS",
        r"private\spaced",
        r"private\spaced ",
        r"C:\real_private\answers",
        r"C:\real_private\answers.",
        r"C:\proj\dir.\answers",
        r"C:\proj\dir.\answers.",
        r"C:\real_dir\leaf",
        r"C:\proj\dir.\report.json",
        r"C:\proj\dir\report.json",
        r"C:\proj\dir-old\report.json",
        r"C:/proj/data/tree/nested.json",
        r"C:private\answers",
        r"C:private\answers.",
        r"C:dir.\answers",
        r"D:\other\report.json",
    ]

    this_module = sys.modules[__name__]
    with monkeypatch.context() as mp:
        mp.setattr(os.path, "abspath", win_abspath)
        mp.setattr(os.path, "normcase", ntpath.normcase)
        mp.setattr(os, "sep", "\\")
        mp.setattr(cli_objectives, "Path", _WinPath)
        mp.setattr(this_module, "Path", _WinPath)

        for root in (_WinPath(r"C:\proj"), _WinPath("C:")):
            start = _WinPath(r"C:\proj")
            ref_inputs = _ReportInputs(
                {root / rel: tree for rel, tree in protected_rels.items()}, set()
            )
            rel_inputs = _ReportInputs({}, set(), root=root, relative_paths=dict(protected_rels))
            paths_inputs = _ReportInputs(
                {root / rel: tree for rel, tree in protected_rels.items()}, set()
            )
            for output in outputs:
                ref = _reference_output_refusal(output, start, ref_inputs)
                act_rel = cli_objectives._output_refusal(output, start, rel_inputs)
                act_one = cli_objectives._output_refusal(output, start, paths_inputs)
                assert act_rel == ref, (
                    f"check_relative mismatch for root={root!r}, output={output!r}"
                )
                assert act_one == ref, f"check_one mismatch for root={root!r}, output={output!r}"

            # Explicitly confirm the key Windows trailing-dot/space and middle-dot decisions
            # through both check_relative and check_one.
            for act_inputs in (rel_inputs, paths_inputs):
                assert "must not overwrite" in (
                    cli_objectives._output_refusal(r"private\answers", start, act_inputs) or ""
                )
                assert "must not overwrite" in (
                    cli_objectives._output_refusal(r"C:\real_private\answers", start, act_inputs)
                    or ""
                )
                assert "must not overwrite" in (
                    cli_objectives._output_refusal(r"C:\proj\dir.\answers", start, act_inputs) or ""
                )
                assert "must not overwrite" in (
                    cli_objectives._output_refusal(r"C:private\answers", start, act_inputs) or ""
                )
                assert (
                    cli_objectives._output_refusal(r"C:\proj\dir.\report.json", start, act_inputs)
                    is None
                )


def test_report_inputs_preserves_tree_protection_across_overlapping_pointers(tmp_path):
    from cayu.cli.objectives import _output_refusal
    from cayu.evals.objectives import _discover_improvement

    # Overlap every way a tree=True pointer meets a tree=False pointer in report_inputs():
    # - body_paths=["pkg"] (tree=False) + eval_targets=["pkg.sub:run"] (missing pkg -> tree=True)
    # - evaluator_only_paths=["shared"] (tree=True) + body_paths=["shared"] (tree=False)
    # - body_paths=["bench"] (tree=False) + benchmark_packages=["bench/benchmark.json"] (parent tree=True)
    # - corpora=["bench2/benchmark.json"] (tree=True, visited before benchmark_packages)
    #   + benchmark_packages=["bench2"] (setdefault False must preserve True)
    root = tmp_path / "overlap_module"
    root.mkdir()
    (root / "goals.toml").write_text(
        _GOALS.replace(
            'body_paths = ["prompt.txt", "body"]',
            'body_paths = ["pkg", "shared", "bench"]',
        ),
        encoding="utf-8",
    )
    (root / "shared").mkdir()
    (root / "bench").mkdir()
    (root / "bench" / "benchmark.json").write_text("{}", encoding="utf-8")
    (root / "pyproject.toml").write_text(
        "[tool.cayu.improvement]\n"
        'objectives = "goals.toml"\n'
        'corpora = ["bench2/benchmark.json"]\n'
        'eval_targets = ["pkg.sub:run"]\n'
        'evaluator_only_paths = ["shared"]\n'
        'benchmark_packages = ["bench/benchmark.json", "bench2"]\n',
        encoding="utf-8",
    )

    source = _discover_improvement(root, report_issues=[])
    assert source is not None
    ref_inputs = _reference_report_inputs(source)
    act_inputs = source.report_inputs()

    assert act_inputs.relative_paths["pkg"] is True
    assert act_inputs.relative_paths["shared"] is True
    assert act_inputs.relative_paths["bench"] is True
    assert act_inputs.relative_paths["bench2"] is True
    assert act_inputs.relative_paths["bench2/benchmark.json"] is True

    for target in (
        root / "pkg" / "other.json",
        root / "shared" / "other.json",
        root / "bench" / "other.json",
        root / "bench2" / "benchmark.json" / "child.json",
    ):
        ref = _reference_output_refusal(str(target), root, ref_inputs)
        act = _output_refusal(str(target), root, act_inputs)
        assert act == ref and act is not None and "must not overwrite" in act


def test_report_output_cannot_change_a_scorer_dependency(checkout, capsys):
    (checkout / "pyproject.toml").write_text(_CONFIG.replace('metrics = "measures.toml"', ""))
    (checkout / "score.py").write_text("from body import verdict")
    (checkout / "body/verdict.py").write_text("grade = 1")
    (checkout / "goals.toml").write_text(
        _GOALS.replace("[mutable_surfaces]", '[mutable_surfaces]\nscope = "restricted"')
    )
    _refuses(checkout, checkout / "body/verdict.py", capsys)

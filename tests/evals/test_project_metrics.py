from __future__ import annotations

import copy
import json
import tomllib
from pathlib import Path

import pytest

from cayu.cli import main
from cayu.evals import (
    load_project_improvement,
    project_improvement_fingerprint,
    validate_project_improvement,
)

METRICS = """schema_version = 1
[[metrics]]
id = "custom.first_ready"
display_name = "First answer ready"
meaning = "Share of first answers that match the reference and requested format."
unit = "fraction"
domain = { min = 0, max = 1 }
direction = "maximize"
baseline = { kind = "sample", sample = "reviewed-panel" }
target = "0.9"
minimum_gain = "0.05"
[metrics.population]
eligible = "Questions with a reference and a requested format at intake."
unit_id = "question"
completion = "closed"
failure = "Wrong, misformatted or verified absent first proposal."
[metrics.reducer]
kind = "ratio_of_sums"
basis = "binary_per_unit"
numerator = "ready"
denominator = "eligible"
[metrics.source]
kind = "named_check"
check = "answer-format"
binding = "first-proposal"
revision = "v1"
reference_revision = "reference-v1"
eval_target = "checks:run"
trial_observer = "trial-observer"
live_observer = "live-observer"
evidence_fields = ["question", "closed", "proposal"]
[metrics.decision]
independent_unit = "question"
strata = [{ id = "all", weight = "1" }]
risk = "0.05"
power = "0.8"
max_correctness_loss = "0"
max_spend = { amount = "50", currency = "USD" }
missing_evidence = "require_complete"
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.cayu.improvement]\nobjectives = "goals.toml"\neval_targets = ["checks:run"]\n'
        'metrics = "rules/metrics.toml"\n'
    )
    (tmp_path / "goals.toml").write_text(
        'schema_version = 1\nsampled_review_rate_bps = 0\n[[correctness_floor]]\nsuite_id = "answers"\n'
    )
    (tmp_path / "checks.py").write_text("raise AssertionError('must not import')")
    (tmp_path / "rules").mkdir()
    (tmp_path / "rules/metrics.toml").write_text(METRICS)
    return tmp_path


def test_catalog_and_fingerprint_boundaries(project: Path):
    from cayu.evals import project_metric_catalog

    def read(text):
        (project / "rules/metrics.toml").write_text(text)
        declaration = load_project_improvement(project)
        assert validate_project_improvement(declaration) == ()
        assert "rules/metrics.toml" in declaration.protected_paths
        assert declaration.declaration_fingerprint == project_improvement_fingerprint(
            declaration.config, declaration.objectives, metrics=declaration.metrics
        )
        row = project_metric_catalog(declaration).model_dump(mode="json")["metrics"][-1]
        return (
            declaration.declaration_fingerprint,
            row["objective_fingerprint"],
            row["measurement_fingerprint"],
        )

    base = read(METRICS)
    assert (
        read(
            METRICS.replace('"question", "closed"', '"closed", "question"').replace(
                "max = 1", 'max = "1"'
            )
        )
        == base
    )
    for old, new, count in (
        ("First answer ready", "Label", 1),
        ('"0.9"', '"0.85"', 2),
        ("reviewed-panel", "panel-b", 2),
        ("reference-v1", "reference-v2", 3),
        ("the reference and requested format", "the required syntax", 3),
        ("binary_per_unit", "general", 3),
        ('"v1"', '"v2"', 3),
    ):
        changed = read(METRICS.replace(old, new))
        assert [a != b for a, b in zip(base, changed, strict=True)] == [i < count for i in range(3)]
    dec = load_project_improvement(project)
    with pytest.raises(ValueError):
        project_improvement_fingerprint(dec.config, dec.objectives)


@pytest.mark.parametrize(
    "replacement",
    [
        'kind = "host_scorer"\nscorer = "reviewed"',
        'kind = "connection"\nconnection = "ledger"\nresource = "events"\nobserved_field = "proposal"\nevent_id = "question"\ncheck = "verified"',
    ],
)
def test_other_sources_and_release_baseline(replacement):
    from cayu.evals import project_metrics_from_toml

    text = METRICS.replace('kind = "named_check"\ncheck = "answer-format"', replacement).replace(
        'kind = "sample", sample = "reviewed-panel"',
        'kind = "release_window", release = "example", start = "2025-01-01T00:00:00Z", end = "2025-01-02T00:00:00Z"',
    )
    model = project_metrics_from_toml(text)
    assert model.metrics[0].source.kind in ("connection", "host_scorer")
    assert model == type(model).model_validate_json(model.model_dump_json())


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("id", "custom.bad-"),
        ("id", "cost"),
        ("target", True),
        ("target", 0.9),
        ("target", "0.90"),
        ("target", 2),
        ("minimum_gain", "0"),
        ("minimum_gain", 1),
        ("baseline", 123),
        ("domain", {"min": 1, "max": 0}),
        ("currency", "USD"),
        ("direction", "up"),
        ("source.live_observer", ""),
        ("source.evidence_fields", ["closed"]),
        ("decision.risk", 1),
        ("decision.strata", [{"id": "all", "weight": "0.7"}]),
        ("reducer.numerator", "eligible"),
    ],
)
def test_rejects_invalid_terms(key, value):
    from cayu.evals import ProjectMetricsV1

    data = tomllib.loads(METRICS)
    item = data["metrics"][0]
    *path, field = key.split(".")
    for part in path:
        item = item[part]
    item[field] = value
    with pytest.raises(ValueError):
        ProjectMetricsV1.model_validate(data)


def test_every_problem_has_an_example_and_no_input_leaks(project, capsys):
    path = project / "rules/metrics.toml"
    path.write_text(
        METRICS.replace('target = "0.9"', "target = 2")
        .replace('power = "0.8"', "power = true")
        .replace('risk = "0.05"', 'unexpected = "do-not-echo"')
        .replace('live_observer = "live-observer"', "")
        .replace('minimum_gain = "0.05"', 'minimum_gain = "0"')
    )
    for flag in ([], ["--json"]):
        assert main(["objectives", "validate", str(project), *flag]) == 2
        captured = capsys.readouterr()
        text = captured.out + captured.err
        assert "do-not-echo" not in text
        for field in (
            "target",
            "minimum_gain",
            "decision.risk",
            "decision.power",
            "source.live_observer",
            "decision.unexpected",
        ):
            assert "metrics[0]." + field in text
        if flag:
            errors = json.loads(text)["metric_diagnostics"]
            assert all(e["code"] and e["fix"] and e["example"] for e in errors)
    original = path.read_bytes()
    assert main(["objectives", "validate", str(project), "--output", str(path)]) == 2
    assert path.read_bytes() == original


def test_local_commands_explain_authority_and_no_metrics(project, capsys):
    for args in (["objectives", "validate"], ["metrics", "list"]):
        assert main([*args, str(project)]) == 0
        text = capsys.readouterr().out
        assert "custom.first_ready" in text and "host" in text.lower()
        assert main([*args, str(project), "--json"]) == 0
        report = json.loads(capsys.readouterr().out)
        if args[0] == "objectives":
            assert report["pending_host_checks"]
            assert "only a host" in report["authority"].lower()
        else:
            assert [r["id"] for r in report["metrics"]] == [
                "correctness",
                "cost",
                "time",
                "attention",
                "custom.first_ready",
            ]
            assert report["metrics"][0]["target"] is None
            assert report["metrics"][-1]["target"] == "0.9"
    config = project / "pyproject.toml"
    config.write_text(config.read_text().split("metrics =")[0])
    assert main(["metrics", "list", str(project), "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)["metrics"]) == 4
    assert main(["objectives", "validate", str(project), "--json"]) == 0
    assert "pending_host_checks" not in json.loads(capsys.readouterr().out)


def test_metrics_file_must_stay_outside_mutable_roots(project):
    with (project / "goals.toml").open("a") as stream:
        stream.write('[mutable_surfaces]\nbody_paths = ["rules"]\n')
    problems = validate_project_improvement(load_project_improvement(project))
    assert any("rules/metrics.toml" in p and "overlap" in p for p in problems)


def test_incomplete_entries_report_nested_requirements_and_conditional_fields(project, capsys):
    path = project / "rules/metrics.toml"
    path.write_text(
        'schema_version = 1\n[[metrics]]\nid="custom.a"\n[metrics.source]\n'
        'kind="connection"\neval_target="other:run"\n[[metrics]]\nid="custom.a"\n'
    )
    assert main(["objectives", "validate", str(project), "--json"]) == 2
    report = json.loads(capsys.readouterr().out)
    fields = {e["field"] for e in report["metric_diagnostics"]}
    for field in (
        "decision.power",
        "decision.max_spend.amount",
        "population.unit_id",
        "source.event_id",
        "source.resource",
        "source.trial_observer",
        "source.live_observer",
        "source.eval_target",
        "domain",
        "baseline.kind",
    ):
        assert "metrics[0]." + field in fields
    assert "metrics[1].id" in fields and "metrics[1].decision.strata" in fields
    assert "only a host" in report["authority"].lower()


def test_only_correctness_and_built_in_targets(project, capsys):
    (project / "rules/metrics.toml").write_text('schema_version = 1\ncorrectness_target = "0.95"\n')
    with (project / "goals.toml").open("a") as stream:
        stream.write(
            '[targets]\ncost_per_verified_completion = { amount = "0.1", currency = "EUR" }\n'
            'seconds_per_verified_completion = 90\nhuman_attention_requests_per_verified_completion = "0"\n'
        )
    assert main(["metrics", "list", str(project), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["metrics"]
    assert [r["target"] for r in rows] == ["0.95", "0.1", 90, "0"]
    assert rows[1]["currency"] == "EUR" and rows[0]["suite_floor"]


def test_mean_and_signed_or_unbounded_units():
    from cayu.evals import ProjectMetricsV1

    data = tomllib.loads(METRICS)
    metric = data["metrics"][0]
    metric.update(
        unit="items",
        domain={"min": "-2.5"},
        target=10,
        minimum_gain=1,
        reducer={"kind": "mean", "contribution": "value"},
    )
    assert ProjectMetricsV1.model_validate(data).metrics[0].target == "10"
    metric["decision"]["missing_evidence"] = "worst_case"
    with pytest.raises(ValueError, match="finite bounds"):
        ProjectMetricsV1.model_validate(data)


def test_documented_example_matches_the_public_parser():
    from cayu.evals import project_metrics_from_toml

    guide = (Path(__file__).parents[2] / "docs/evals.md").read_text()
    section = guide.split("### Declare and inspect metrics", 1)[1]
    example = section.split("```toml\n")[2].split("```")[0]
    parsed = project_metrics_from_toml(example)
    assert parsed.correctness_target == "0.95"
    assert parsed.metrics == project_metrics_from_toml(METRICS).metrics


def test_a_symlinked_metrics_file_is_rejected(project, capsys):
    path = project / "rules/metrics.toml"
    target = path.rename(path.with_suffix(".other"))
    path.symlink_to(target)
    assert main(["metrics", "list", str(project), "--json"]) == 2
    assert "symbolic links" in json.loads(capsys.readouterr().out)["error"]["message"]
    assert target.read_text() == METRICS


def test_unknown_evaluator_and_bad_windows_do_not_leak_input(project, capsys):
    path = project / "rules/metrics.toml"
    path.write_text(METRICS.replace("checks:run", "missing:run"))
    assert main(["objectives", "validate", str(project), "--json"]) == 2
    assert (
        json.loads(capsys.readouterr().out)["metric_diagnostics"][0]["code"]
        == "metric_eval_target_unknown"
    )
    path.write_text(
        METRICS.replace(
            'kind = "sample", sample = "reviewed-panel"',
            'kind = "release_window", release = "example", start = "do-not-echo", end = "also-invalid"',
        )
    )
    assert main(["objectives", "validate", str(project), "--json"]) == 2
    text = capsys.readouterr().out
    assert "do-not-echo" not in text
    assert "baseline.start" in text and "baseline.end" in text


def _inline(value):
    if isinstance(value, dict):
        return "{ " + ", ".join(f"{k} = {_inline(v)}" for k, v in value.items()) + " }"
    if isinstance(value, list):
        return "[" + ", ".join(map(_inline, value)) + "]"
    return json.dumps(value)


def _issues(source):
    from cayu.evals.metric_validation import MetricDeclarationError, project_metrics_from_toml

    with pytest.raises(MetricDeclarationError) as caught:
        project_metrics_from_toml(source)
    issues = caught.value.diagnostics
    assert issues and all(d.fix and d.example for d in issues)
    return issues


def _variants():
    base = tomllib.loads(METRICS)["metrics"][0]
    yield base
    for kind in ("host_scorer", "connection"):
        entry = copy.deepcopy(base)
        source = entry["source"]
        source["kind"] = kind
        if kind == "host_scorer":
            source["scorer"] = source.pop("check")
        else:
            source.update(
                connection="ledger",
                resource="entries",
                observed_field="proposal",
                event_id="question",
            )
        entry.update(
            unit="money",
            currency="USD",
            reducer={"kind": "mean", "contribution": "score"},
            baseline={
                "kind": "release_window",
                "release": "example",
                "start": "2025-01-01T00:00:00Z",
                "end": "2025-01-02T00:00:00Z",
            },
        )
        entry["decision"].update(
            stratum_field="proposal",
            strata=[{"id": "a", "weight": "0.3"}, {"id": "b", "weight": "0.7"}],
        )
        yield entry


def _terms(obj, path=()):
    if isinstance(obj, dict):
        for key, value in obj.items():
            yield (*path, key)
            yield from _terms(value, (*path, key))
    if isinstance(obj, list):
        for i, item in enumerate(obj):
            yield from _terms(item, (*path, i))


def test_single_faults_only_name_the_broken_term_or_its_missing_children():
    from cayu.evals import project_metrics_from_toml

    count = 0
    for entry in _variants():
        prefix = "schema_version=1\nmetrics = "
        project_metrics_from_toml(prefix + _inline([entry]))
        for keys in _terms(entry):
            path = "metrics[0]" + "".join(f"[{k}]" if isinstance(k, int) else f".{k}" for k in keys)
            for remove in (True, False):
                if remove and keys[0] == "domain" and len(keys) > 1 and entry["unit"] != "fraction":
                    continue
                data = copy.deepcopy(entry)
                parent = data
                for key in keys[:-1]:
                    parent = parent[key]
                if remove:
                    del parent[keys[-1]]
                else:
                    parent[keys[-1]] = False
                issues = _issues(prefix + _inline([data]))
                fields = [d.field for d in issues]
                assert path in fields and all(
                    f == path or (remove and f.startswith(path + ".")) for f in fields
                ), (path, fields)
                assert all(
                    d.metric_id == (None if keys == ("id",) else entry["id"]) for d in issues
                )
                count += 1
        for keys in [
            (),
            ("population",),
            ("domain",),
            ("reducer",),
            ("source",),
            ("baseline",),
            ("decision",),
            ("decision", "max_spend"),
            ("decision", "strata", 0),
        ]:
            data = copy.deepcopy(entry)
            parent = data
            for key in keys:
                parent = parent[key]
            parent["typo"] = 1
            (issue,) = _issues(prefix + _inline([data]))
            assert issue.field.endswith(".typo") and issue.code == "metric_field_unknown"
    assert count >= 250
    assert _issues(METRICS.split("\n", 1)[1])[0].field == "schema_version"


def test_metric_contract_and_specific_remedies():
    from cayu.evals import project_metrics_from_toml

    for old, new, field, remedy in (
        ("schema_version = 1", "schema_version = 2", "schema_version", "integer 1"),
        ('"custom.first_ready"', '"time"', "id", "reserved"),
        ('"custom.first_ready"', '"first_ready"', "id", "custom."),
        ('"custom.first_ready"', '"custom.a..b"', "id", "segment"),
        ('"ratio_of_sums"', '"sum"', "reducer.kind", "exposure_revision"),
        ('"binary_per_unit"', '"unknown"', "reducer.basis", "binary_per_unit"),
        ('{ kind = "sample", sample = "reviewed-panel" }', "123", "baseline", "table"),
        ('"maximize"', '"other"', "direction", "minimize"),
        ('minimum_gain = "0.05"', "minimum_gain = 0", "minimum_gain", "absolute"),
        (
            'max_correctness_loss = "0"',
            "max_correctness_loss = 2",
            "decision.max_correctness_loss",
            "inclusive",
        ),
        (
            'independent_unit = "question"',
            'stratum_field = "absent"\nindependent_unit = "question"',
            "decision.stratum_field",
            "evidence_fields",
        ),
    ):
        (issue,) = _issues(METRICS.replace(old, new))
        assert issue.field.endswith(field) and remedy in issue.fix, issue
        if new == '"time"':
            assert issue.code == "metric_id_reserved"
    for release, start, term, hint in [
        ("bad name", '"2025-01-01T00:00:00Z"', "release", "ID"),
        ("example", "2025-01-01T00:00:00Z", "start", "quote"),
    ]:
        text = METRICS.replace(
            'kind = "sample", sample = "reviewed-panel"',
            f'kind = "release_window", release = "{release}", start = {start}, end = "2025-01-02T00:00:00Z"',
        )
        (issue,) = _issues(text)
        assert issue.field.endswith(term) and hint in issue.fix
    assert project_metrics_from_toml(METRICS.replace('"50"', "50")) == project_metrics_from_toml(
        METRICS
    )
    assert _issues(METRICS.replace('"50"', "-1"))[0].field.endswith(".amount")
    assert "UTF-8 text" in _issues(42)[0].fix
    assert "byte-order mark" in _issues("\ufeff" + METRICS)[0].fix
    assert "line 2, column" in _issues("schema_version=1\nx=]")[0].fix
    assert "Remove" in _issues("oops=1\n" + METRICS)[0].fix


def test_units_use_portable_ids():
    from cayu.evals import project_metrics_from_toml

    for unit in ("Fraction", "items per order", "items..count", "a" * 129):
        (issue,) = _issues(METRICS.replace('"fraction"', f'"{unit}"'))
        assert issue.field == "metrics[0].unit"
        assert "lowercase" in issue.fix and "128" in issue.fix
    document = project_metrics_from_toml(METRICS.replace('"fraction"', '"items.per_order-v2"'))
    assert document.metrics[0].unit == "items.per_order-v2"


def test_text_and_currency_rules():
    for entry in _variants():
        for key in ("display_name", "meaning", "unit", "eligible", "failure"):
            for char in (
                "e\u0301",
                "\u200b",
                "\u200d",
                "\ufeff",
                "\t",
                "\n",
                "\x1b",
                "\u00ad",
                "\ufe0f",
            ):
                data = copy.deepcopy(entry)
                (data if key in data else data["population"])[key] = "a" + char + "b"
                (issue,) = _issues("schema_version=1\nmetrics=" + _inline([data]))
                assert issue.field.endswith(key)
        if entry["unit"] == "money":
            for currency in (
                " USD",
                "not a codeUSD",
                "a" * 37 + "USD",
                "us dollarsUSD",
                "\nUSD",
                "usd",
            ):
                entry["currency"] = entry["decision"]["max_spend"]["currency"] = currency
                issues = _issues("schema_version=1\nmetrics=" + _inline([entry]))
                assert {i.field for i in issues} == {
                    "metrics[0].currency",
                    "metrics[0].decision.max_spend.currency",
                }
                assert all("uppercase" in i.fix and "16" in i.fix for i in issues)


def test_public_variants_duplicate_ids_and_omitted_terms(project):
    import cayu.evals as api

    doc = api.project_metrics_from_toml(METRICS)
    assert api.MetricDeclarationError is not None
    for model in (api.ProjectMetricsV1, api.MetricCatalogV1):
        for name in model.model_json_schema()["$defs"]:
            assert not name.startswith("_") and getattr(api, name)
    row = doc.model_dump(mode="json")["metrics"][0]
    assert "currency" not in row and "stratum_field" not in row["decision"]
    assert api.MetricDomainV1(min="0").model_dump() == {"min": "0"}
    for sep in ("_", ".", "-"):
        other = dict(row, id=f"custom.first{sep}ready")
        with pytest.raises(ValueError):
            api.ProjectMetricsV1.model_validate({"schema_version": 1, "metrics": [row, other]})
        (issue,) = _issues("schema_version=1\nmetrics=" + _inline([row, other]))
        assert issue.code == "metric_duplicate" and issue.field == "metrics[1].id"
    dec = load_project_improvement(project)
    rows = api.project_metric_catalog(dec).model_dump(mode="json")["metrics"]
    assert all("currency" not in r for r in rows)
    assert all("suite_floor" not in r for r in rows[1:])


def test_hash_purposes_and_floor(project, monkeypatch):
    import cayu.evals.metric_catalog as catalog
    import cayu.evals.metrics as models
    from cayu.evals.corpus import _content_revision

    preimages = []

    def record(payload, label):
        preimages.append(payload)
        return _content_revision(payload, label)

    monkeypatch.setattr(catalog, "_content_revision", record)
    monkeypatch.setattr(models, "_content_revision", record)

    def fingerprints():
        dec = load_project_improvement(project)
        row = catalog.project_metric_catalog(dec).metrics[-1]
        return dec.metrics_fingerprint, row.measurement_fingerprint, row.objective_fingerprint

    first = fingerprints()
    assert [p["purpose"] for p in preimages] == [
        "project_metrics",
        "metric_measurement",
        "metric_objective",
    ]
    assert all(p["schema_version"] == 1 for p in preimages)
    goals = project / "goals.toml"
    goals.write_text(goals.read_text().replace("answers", "other"))
    second = fingerprints()
    assert first[:2] == second[:2] and first[2] != second[2]


def test_every_declaration_input_is_protected_on_failure(project, capsys):
    config = project / "pyproject.toml"
    original = config.read_text()
    for invalid in (
        original,
        original + "typo=true\n",
        original.replace("checks:run", "checks.run"),
        original + "bad = [\n",
        "bad = ]\n" + original,
        original + "large = " + "9" * 5000,
        original.replace('metrics = "rules/metrics.toml"', 'metrics = """\nrules/metrics.toml"""')
        + "bad = [\n",
        original.replace('metrics = "rules/metrics.toml"', 'metrics = """rules/\\\nmetrics.toml"""')
        + "bad = [\n",
    ):
        config.write_text(invalid)
        for command in (["metrics", "list"], ["objectives", "validate"]):
            for name in ("pyproject.toml", "goals.toml", "rules/metrics.toml"):
                path = project / name
                before = path.read_bytes()
                assert main([*command, str(project), "--json", "--output", str(path)]) == 2
                assert path.read_bytes() == before
                message = json.loads(capsys.readouterr().out)["error"]["message"]
                assert (
                    "overwrite"
                    if invalid in (original, original + "typo=true\n")
                    else "without --output"
                ) in message


def test_output_protects_aliases_after_load_errors(project, capsys):
    metrics = project / "rules/metrics.toml"
    alias = project / "previous"
    alias.hardlink_to(metrics)
    goals = project / "goals.toml"
    goals.write_text("invalid = [")
    config = project / "pyproject.toml"
    original = config.read_text()
    for text in (original, original + "typo=true\n", original + "bad = [\n"):
        config.write_text(text)
        assert main(["objectives", "validate", str(project), "--json", "--output", str(alias)]) == 2
        assert metrics.read_text() == METRICS
        assert "without --output" in json.loads(capsys.readouterr().out)["error"]["message"]


def test_metrics_pointer_and_hard_link_errors(project, capsys):
    from cayu.evals import ProjectImprovementConfigV1

    config = project / "pyproject.toml"
    original = config.read_text()
    for name in (
        "../metrics.toml",
        "/metrics.toml",
        "goals.toml",
        "PYPROJECT.toml",
        "rules/../bad",
    ):
        with pytest.raises(ValueError):
            ProjectImprovementConfigV1(
                objectives="goals.toml", eval_targets=("checks:run",), metrics=name
            )
        config.write_text(original.replace("rules/metrics.toml", name))
        assert main(["objectives", "validate", str(project), "--json"]) == 2
        assert (
            json.loads(capsys.readouterr().out)["metric_diagnostics"][0]["code"]
            == "metric_path_invalid"
        )
    path = project / "rules/metrics.toml"
    config.write_text(original)
    (project / "body").mkdir()
    with (project / "goals.toml").open("a") as stream:
        stream.write('[mutable_surfaces]\nbody_paths=["body"]\n')
    (project / "body/alias").hardlink_to(path)
    assert main(["metrics", "list", str(project), "--json"]) == 2
    assert "hard link" in json.loads(capsys.readouterr().out)["error"]["message"]
    path.unlink()
    assert main(["metrics", "list", str(project), "--json"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["metric_diagnostics"][0]["code"] == "metrics_file_missing"
    assert "metrics" in report["improvement_readiness"]["missing"][0]["fix"]


def test_terminal_paths_and_invalid_list_shape(project, capsys):
    config = project / "pyproject.toml"
    for name in ("goals.toml", "rules/metrics.toml"):
        (project / name).rename(project / (name + "\x1b\x07"))
        config.write_text(config.read_text().replace(name, name + "\\u001b\\u0007"))
    assert main(["objectives", "validate", str(project)]) == 0
    text = capsys.readouterr().out
    protected = next(line for line in text.splitlines() if line.startswith("Protected paths "))
    for filename in ("goals.toml", "rules/metrics.toml"):
        escaped = filename + r"\x1b\x07"
        assert escaped in protected and text.count(escaped) == 2
    assert "\x1b" not in text and "\x07" not in text
    with (project / "goals.toml\x1b\x07").open("a") as stream:
        stream.write('[mutable_surfaces]\nbody_paths=["rules"]\n')
    assert main(["metrics", "list", str(project), "--json"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert (
        "metrics" not in report and report["metric_diagnostics"][0]["code"] == "metric_path_overlap"
    )
    assert main(["metrics", "list", str(project)]) == 2
    output = capsys.readouterr()
    assert "\x1b" not in output.out + output.err


def test_empty_sources_and_host_check_scope(project, capsys):
    path = project / "rules/metrics.toml"
    for table in ("", "binding='valid'"):
        path.write_text("schema_version=1\n[[metrics]]\n[metrics.source]\n" + table)
        assert main(["objectives", "validate", str(project), "--json"]) == 2
        report = json.loads(capsys.readouterr().out)
        assert not {"connection_authority", "scorer_isolation"} & {
            c["code"] for c in report["pending_host_checks"]
        }
        fields = [d["field"] for d in report["metric_diagnostics"]]
        assert fields.count("metrics[0].source.binding") == int(not table)
        assert fields.count("metrics[0].source.kind") == 1
        assert "metrics" not in fields
    path.write_text("schema_version=1\ncorrectness_target=1\n")
    assert main(["objectives", "validate", str(project)]) == 0
    assert "Only a host" not in capsys.readouterr().out


def test_multi_stratum_decision_requires_assignment_even_in_python():
    from cayu.evals import (
        MetricDecisionV1,
        ProjectMetricsV1,
        ProjectObjectivesV1,
        metric_measurement_fingerprint,
        metric_objective_fingerprint,
    )

    entry = list(_variants())[1]
    decision = dict(entry["decision"])
    del decision["stratum_field"]
    with pytest.raises(ValueError, match="stratum_field"):
        MetricDecisionV1.model_validate(decision)
    objectives = ProjectObjectivesV1.model_validate(
        {
            "schema_version": 1,
            "sampled_review_rate_bps": 0,
            "correctness_floor": [{"suite_id": "answers"}],
        }
    )

    def identities():
        row = ProjectMetricsV1.model_validate({"schema_version": 1, "metrics": [entry]}).metrics[0]
        return metric_measurement_fingerprint(row), metric_objective_fingerprint(row, objectives)

    before = identities()
    entry["decision"]["stratum_field"] = "question"
    after = identities()
    assert before[0] == after[0] and before[1] != after[1]


def test_invalid_values_do_not_blame_valid_dependents():
    for old, new, key in (
        ('unit = "fraction"', 'unit = "money"\ncurrency = "USD"', None),
        ('"question", "closed"', 'false, "closed"', "source.evidence_fields[0]"),
        ("min = 0", "min = 1", "domain.min"),
        ("max = 1", "max = 0", "domain.max"),
    ):
        source = METRICS.replace(old, new)
        if key is None:
            source = source.replace('unit = "money"', 'unit = " "')
            key = "unit"
        issues = _issues(source)
        assert {d.field for d in issues} == {"metrics[0]." + key}


def test_path_newline_cannot_inject_a_status_line(project, capsys):
    path = project / "goals.toml"
    path.rename(project / "goals\nINJECTED.toml")
    config = project / "pyproject.toml"
    config.write_text(config.read_text().replace("goals.toml", "goals\\nINJECTED.toml"))
    assert main(["objectives", "validate", str(project)]) == 0
    text = capsys.readouterr().out
    assert r"goals\x0aINJECTED.toml" in text
    assert "Protected paths " in text
    assert "goals\nINJECTED.toml" not in text


def test_end_of_document_and_oversized_numbers_keep_structured_diagnostics():
    (syntax,) = _issues('schema_version=1\nname="unfinished')
    assert "line 2, column 17" in syntax.fix
    (number,) = _issues("schema_version=1\ncorrectness_target=" + "9" * 5000)
    assert number.code in {"metrics_file_invalid", "metric_field_invalid"}


def test_direct_reader_reports_missing_files(tmp_path):
    from cayu.evals import MetricDeclarationError, load_project_metrics

    with pytest.raises(MetricDeclarationError) as error:
        load_project_metrics(tmp_path / "absent.toml")
    assert error.value.diagnostics[0].code == "metrics_file_missing"


@pytest.mark.parametrize("failure", ["metrics", "objectives", "table", "syntax"])
def test_output_protects_directory_contents_even_when_loading_fails(project, capsys, failure):
    config = project / "pyproject.toml"
    text = (
        config.read_text()
        + 'evaluator_only_paths = [\n  "hidden",\n]\n'
        + 'benchmark_packages = ["bench", "package/benchmark.json"]\n'
        + '[tool.cayu.improvement.host_scorers."checks:run"]\nentry_point = "score:run"\n'
    )
    if failure == "metrics":
        (project / "rules/metrics.toml").write_text(
            'schema_version = 1\ncorrectness_target = "1.5"'
        )
    elif failure == "objectives":
        (project / "goals.toml").write_text("schema_version = 0")
    elif failure == "table":
        text += "typo = true\n"
    else:
        text += "bad = [\n"
    config.write_text(text)
    for name in ("hidden", "bench", "package"):
        (project / name).mkdir()
    (project / "package/benchmark.json").write_text("{}")
    (project / "alias").symlink_to(project / "bench", target_is_directory=True)
    (project / "hidden/link").symlink_to(project / "outside")
    for target in (
        "hidden/link",
        "hidden/split.jsonl",
        "alias/answer",
        "rules/../package/answer",
        "checks.py",
        "score.py",
    ):
        path = project / target
        path.write_bytes(b"unchanged")
        for command in (["objectives", "validate"], ["metrics", "list"]):
            for flags in ([], ["--json"]):
                assert main([*command, str(project), *flags, "--output", str(path)]) == 2
                output = capsys.readouterr()
                assert path.read_bytes() == b"unchanged"
                assert (
                    "without --output" if failure == "syntax" else "--output must not overwrite"
                ) in (output.out if flags else output.err)


def test_raw_array_limits_precede_model_and_relationship_checks(monkeypatch):
    import cayu.evals.metric_validation as validation

    def unexpected(*args, **kwargs):
        pytest.fail("oversized arrays reached validation")

    monkeypatch.setattr(validation.ProjectMetricsV1, "model_validate", unexpected)
    monkeypatch.setattr(validation, "_relationships", unexpected)
    # Stop before validation even on a regression. These inputs stay below 61 KiB.
    for size in (2_000, 20_000):
        (issue,) = _issues("schema_version=1\nmetrics=[" + "{}," * size + "]")
        assert issue.field == "metrics" and str(size) in issue.message
    entries = "[" + "{}," * 257 + "]"
    for source, paths in (
        ("metrics=" + entries, ["metrics"]),
        (
            f"[[metrics]]\nsource.evidence_fields={entries}\ndecision.strata={entries}",
            ["metrics[0].source.evidence_fields", "metrics[0].decision.strata"],
        ),
        ("unknown.nested=" + entries, ["unknown.nested"]),
        (
            "[[metrics]]\nsource.evidence_fields=[" + "0," * 257 + "]",
            ["metrics[0].source.evidence_fields"],
        ),
    ):
        issues = _issues("schema_version=1\n" + source)
        assert [d.field for d in issues] == paths
        assert all(d.code == "metric_array_too_long" for d in issues)
        assert all("257" in d.message and "256" in d.message for d in issues)


@pytest.mark.parametrize("command", [["objectives", "validate"], ["metrics", "list"]])
def test_diagnostic_budget_counts_omitted_errors_in_both_formats(project, capsys, command):
    path = project / "rules/metrics.toml"
    per_entry = len(_issues("schema_version=1\nmetrics=[{}]"))
    path.write_text("schema_version=1\nmetrics=[" + "{}," * 10 + "]")
    assert main([*command, str(project), "--json"]) == 2
    report = json.loads(capsys.readouterr().out)
    issues = report["metric_diagnostics"]
    assert len(issues) == 256
    last = issues[-1]
    assert last["code"] == "metric_diagnostics_omitted"
    assert last["message"] == f"{10 * per_entry - 255} more diagnostics omitted."
    assert last["message"] in report["error"]["message"].splitlines()[-1]
    assert main([*command, str(project)]) == 2
    assert capsys.readouterr().err.count(last["message"]) == 1


def test_many_unknown_keys_and_long_paths_have_bounded_diagnostics():
    source = "schema_version=1\ncorrectness_target=1\n"
    keys = ["a" * 4096 + str(i) for i in range(3)] + [f"x{i}" for i in range(300)]
    issues = _issues(source + "".join(f"{k}=0\n" for k in keys))
    assert len(issues) == 256
    assert issues[-1].message == "48 more diagnostics omitted."
    assert all(len(d.field) <= 512 for d in issues)
    assert len({d.field for d in issues[:3]}) == 3


def test_deep_metric_tables_stop_at_the_nesting_limit():
    (issue,) = _issues("schema_version=1\ncorrectness_target=1\n" + "a." * 65 + "b=0")
    assert issue.code == "metrics_file_invalid" and "nesting" in issue.fix


def test_invalid_strata_are_validated_one_metric_at_a_time(monkeypatch):
    import cayu.evals.metric_validation as validation

    original = validation._schema_issues

    def bounded(error, *args, **kwargs):
        # One stratum can lack both id and weight. Only one entry's errors fit here.
        assert error.error_count() < 3 * 256
        return original(error, *args, **kwargs)

    monkeypatch.setattr(validation, "_schema_issues", bounded)
    entry = tomllib.loads(METRICS)["metrics"][0]
    entry["decision"]["strata"] = [{}] * 256
    entry["decision"]["stratum_field"] = "question"
    issues = _issues("schema_version=1\nmetrics=" + _inline([entry, dict(entry, id="custom.two")]))
    assert len(issues) == 256
    assert issues[-1].message == f"{2 * 256 * 2 - 255} more diagnostics omitted."


def test_python_array_bounds_do_not_depend_on_valid_children():
    from pydantic import ValidationError

    from cayu.evals import MetricDecisionV1, MetricNamedCheckV1, ProjectMetricsV1

    data = tomllib.loads(METRICS)
    entry = data["metrics"][0]
    for model, original, name in (
        (ProjectMetricsV1, data, "metrics"),
        (MetricDecisionV1, entry["decision"], "strata"),
        (MetricNamedCheckV1, entry["source"], "evidence_fields"),
    ):
        with pytest.raises(ValidationError) as caught:
            model.model_validate({**original, name: [{}] * 257})
        assert caught.value.error_count() == 1
        assert "257" in str(caught.value) and "256" in str(caught.value)


def test_nesting_guard_ignores_toml_comments_and_quoted_text():
    from cayu.evals import project_metrics_from_toml

    punctuation = "a." * 70 + "[" * 70
    source = METRICS.replace('"First answer ready"', '"""' + punctuation + '"""')
    project_metrics_from_toml("#" + punctuation + "\n" + source)


def test_dotted_key_depth_is_checked_before_toml_allocates_prefixes(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("deep keys reached the TOML parser")

    monkeypatch.setattr(tomllib, "loads", unexpected)
    for key in ("a." * 4, "a." * 65, '"a" . ' * 65, "'a'. " * 65):
        (issue,) = _issues(key + "b=1")
        assert "nesting" in issue.fix


def test_broken_project_is_parsed_once_even_with_output(project, monkeypatch, capsys):
    parse = tomllib.loads
    sizes = []

    def counted(source, **kwargs):
        sizes.append(len(source))
        return parse(source, **kwargs)

    source = "[tool.cayu.improvement]" + " " * 1000 + "\n" + "bad=1\n" * 100
    source += 'metrics="rules/metrics.toml"\n'
    (project / "pyproject.toml").write_text(source)
    monkeypatch.setattr(tomllib, "loads", counted)
    path = project / "rules/metrics.toml"
    assert main(["metrics", "list", str(project), "--output", str(path)]) == 2
    assert path.read_text() == METRICS
    assert "without --output" in capsys.readouterr().err
    assert sizes == [len(source)]


@pytest.mark.parametrize("target", ["checks.run", "checks:", "checks:bad-name", "checks"])
def test_invalid_eval_target_still_protects_resolvable_module(project, target, capsys):
    config = project / "pyproject.toml"
    config.write_text(config.read_text().replace("checks:run", target))
    module = project / "checks.py"
    before = module.read_bytes()
    for command in (["objectives", "validate"], ["metrics", "list"]):
        for flags in ([], ["--json"]):
            assert main([*command, str(project), *flags, "--output", str(module)]) == 2
            assert module.read_bytes() == before
            output = capsys.readouterr()
            assert "without --output" in (output.out if flags else output.err)


def test_ceiling_applies_before_building_diagnostic_messages(monkeypatch):
    import cayu.evals.metric_validation as validation

    original = validation._issue
    built = 0

    def count(*args, **kwargs):
        nonlocal built
        built += 1
        assert built <= 256
        return original(*args, **kwargs)

    monkeypatch.setattr(validation, "_issue", count)
    for value in ("{}," * 256, "0," * 2000):
        built = 0
        issues = _issues("schema_version=1\nmetrics=[" + value + "]")
        assert issues[-1].code in {"metric_array_too_long", "metric_diagnostics_omitted"}


def test_diagnostic_ceiling_is_inclusive_for_unknown_keys():
    for count in (256, 257):
        source = "schema_version=1\ncorrectness_target=1\n"
        issues = _issues(source + "".join(f"k{i}=1\n" for i in range(count)))
        assert len(issues) == 256
        if count == 256:
            assert issues[-1].field == "k255"
        else:
            assert issues[-1].message == "2 more diagnostics omitted."


def test_overflow_counts_missing_terms_without_formatting_their_remedies(monkeypatch):
    import cayu.evals.metric_validation as validation

    def unexpected(*args, **kwargs):
        pytest.fail("formatted an omitted remedy")

    monkeypatch.setattr(validation, "_remedy", unexpected)
    # The missing terms fill the report before the lower-priority value error.
    issues = _issues("schema_version=1\nmetrics=[" + "{}," * 8 + "0]")
    assert issues[-1].message == "34 more diagnostics omitted."


def test_distinct_table_prefixes_are_bounded_before_parsing(monkeypatch):
    import cayu.evals.metric_validation as validation

    def unexpected(*args, **kwargs):
        pytest.fail("excessive table prefixes reached the parser")

    # Simulate a small budget without allocating a large document.
    monkeypatch.setattr(validation, "_MAX_TABLE_PREFIXES", 12)
    monkeypatch.setattr(tomllib, "loads", unexpected)
    for template in ("[{i}.a.b.c]", "{i}.a.b.c=[]", "{i}.a.b.c=0", "{i}={{}}"):
        (issue,) = _issues("\n".join(template.format(i=i) for i in range(14)))
        assert "table prefixes" in issue.fix


@pytest.mark.parametrize(
    ("value", "column"), [("One. Two. Three. Four.", 34), ("metrics.example.host.test.net", 41)]
)
def test_unclosed_dotted_strings_report_the_toml_position(value, column):
    (issue,) = _issues(f'[[metrics]]\nmeaning = "{value}\n')
    assert issue.fix == f"Correct the TOML syntax at line 2, column {column}."


def test_unterminated_escaped_quotes_are_scanned_once():
    from cayu.evals.metric_validation import _check_table_limits

    class CountedText(str):
        visits = 0

        def __iter__(self):
            for char in super().__iter__():
                self.visits += 1
                yield char

        def startswith(self, prefix, *args):
            # Lookahead must have fixed width, even on a malformed string.
            assert len(prefix) <= 5
            self.visits += len(prefix)
            return super().startswith(prefix, *args)

    for pairs in (512, 4096):
        source = '# ....\nmeaning = "' + '\\"' * pairs
        (issue,) = _issues(source)
        assert issue.fix == f"Correct the TOML syntax at line 2, column {12 + 2 * pairs}."
        counted = CountedText(source)
        _check_table_limits(counted)
        assert len(source) <= counted.visits <= 6 * len(source)


@pytest.mark.parametrize(
    "line",
    ["a.b.c.d.e=1", "  [[a.b.c.d.e]]", 'meaning = One. Two. Three. Four."', "host=a.b.c.d.e"],
)
def test_fourth_unquoted_dot_names_the_position_and_both_repairs(line):
    (issue,) = _issues("# first line\r\n" + line)
    assert f"line 2, column {line.rindex('.') + 1}" in issue.fix
    assert "four" in issue.fix and "or quote the text" in issue.fix


def test_unclosed_single_line_string_leaves_later_dots_to_the_parser():
    # The next line must be ignored whether or not it contains a closing quote.
    for later in ("[a.b.c.d.e]", '"a.b.c.d.e'):
        (issue,) = _issues('meaning = "missing\n' + later)
        assert issue.fix == "Correct the TOML syntax at line 1, column 19."


@pytest.mark.parametrize(
    "prefix",
    [
        'value = "a.b.c.d.e"',
        "value = 'a.b.c.d.e'",
        'value = """a\n.b.c.d.e"""""',
        "value = '''a\n.b.c.d.e'''''",
        r'value = "\"a.b.c.d.e\\"',
        'value = "a#b.c.d.e.f"',
        'value = 1 # "a.b.c.d.e',
        'value = """a\r\n.b.c.d.e""" # "\r\nother = 1',
    ],
)
def test_dotted_key_bound_after_toml_strings_and_comments(prefix):
    from cayu.evals.metric_validation import MetricDeclarationError, _check_table_limits

    for suffix in ("", ".extra"):
        text = prefix + "\r\n" + 'a."b.b.b.b.b".c.d' + suffix + " = 1"
        assert tomllib.loads(text)
        if suffix:
            with pytest.raises(MetricDeclarationError, match="nesting"):
                _check_table_limits(text)
        else:
            _check_table_limits(text)


def test_seeded_key_depth_scan_agrees_with_tomllib():
    import random

    from cayu.evals.metric_validation import MetricDeclarationError, _check_table_limits

    rng = random.Random(326)
    for _ in range(400):
        newline = rng.choice(("\n", "\r\n"))
        parts = rng.choices(
            ("k", "2020-02-02", "42", '"a.b.c.d.e"', "'#...'", r'"a\".b"'), k=rng.randint(1, 6)
        )
        key = rng.choice((".", " . ", "\t.")).join(parts)
        value = rng.choice(
            (
                '["a.b.c.d.e", 1.5]',
                "'''a\n# ...\nb'''",
                '"""a\n...b""""',
                r'"a\".b.c.d.e"',
                "'a#b.c.d.e.f'",
                "1",
            )
        )
        text = rng.choice(
            (
                f"{key}={value}",
                f"[{key}]\nitem={value}",
                f"[[{key}]]\nitem={value}",
                f"wrapper={{ {key}={value} }}",
            )
        )
        text = ("# \"'...\n" + text + ' # .".\n').replace("\n", newline)
        parsed = tomllib.loads(text)
        # The generated document has one chain of tables. Count the key
        # components tomllib decoded, excluding the wrapper and header payload.
        node = parsed.get("wrapper", parsed)
        depth = 0
        while isinstance(node, dict) and "item" not in node:
            depth += 1
            node = next(iter(node.values()))
            if isinstance(node, list):
                node = node[0]
        if depth <= 4:
            _check_table_limits(text)
        else:
            with pytest.raises(MetricDeclarationError, match="nesting"):
                _check_table_limits(text)


def test_decoded_depth_limit_counts_levels_after_parsing():
    for levels in (64, 65):
        source = (
            "schema_version=1\ncorrectness_target=1\nextra="
            + "[" * (levels - 1)
            + "1"
            + "]" * (levels - 1)
        )
        (issue,) = _issues(source)
        if levels == 64:
            assert issue.code == "metric_field_unknown"
        else:
            assert issue.code == "metrics_file_invalid" and "nesting" in issue.fix


def test_field_paths_escape_line_breaks_and_show_empty_keys():
    unknown = _issues('schema_version=1\n""=1\n[[metrics]]\n""=1\n"line\\nnext\\rreturn"=1\n')
    assert [issue.field for issue in unknown if issue.code == "metric_field_unknown"] == [
        '""',
        'metrics[0].""',
        r"metrics[0].line\nnext\rreturn",
    ]


def test_known_term_in_wrong_table_is_an_unknown_key():
    (issue,) = _issues(METRICS + 'display_name = "wrong table"\n')
    assert issue.field == "metrics[0].decision.display_name"
    assert issue.code == "metric_field_unknown"


@pytest.mark.parametrize("command", [["objectives", "validate"], ["metrics", "list"]])
def test_priority_survives_unknown_key_overflow_in_both_formats(project, capsys, command):
    source = "".join(f"unknown{i}=0\n" for i in range(300))
    source += (
        METRICS.replace("schema_version = 1", "")
        .replace("checks:run", "other:run")
        .replace('target = "0.9"', 'target = "2"')
        .replace('direction = "maximize"', 'direction = "invalid"')
    )
    (project / "rules/metrics.toml").write_text(source)
    assert main([*command, str(project), "--json"]) == 2
    report = json.loads(capsys.readouterr().out)
    issues = report["metric_diagnostics"]
    assert len(issues) == 256
    assert [issue["field"] for issue in issues[:5]] == [
        "metrics[0].source.eval_target",
        "metrics[0].target",
        "schema_version",
        "metrics[0].direction",
        "unknown0",
    ]
    assert issues[-1]["message"] == "49 more diagnostics omitted."
    assert main([*command, str(project)]) == 2
    text = capsys.readouterr().err
    for output in (text, report["error"]["message"]):
        positions = [output.index(" " + issue["field"] + " —") for issue in issues[:5]]
        assert positions == sorted(positions)
        assert issues[-1]["message"] in output


def test_late_target_error_displaces_missing_terms_but_keeps_the_exact_total():
    source = "schema_version=1\nmetrics=[" + "{}," * 8 + "{target=false}]"
    issues = _issues(source)
    assert issues[0].field == "metrics[8].target"
    assert issues[1].code == "metric_field_required"
    assert issues[-1].message == "69 more diagnostics omitted."


def test_single_wrong_target_and_missing_version_precede_three_hundred_unknown_keys():
    source = "".join(f"k{i}=0\n" for i in range(300))
    issues = _issues(source + 'correctness_target="2"')
    assert [issue.field for issue in issues[:3]] == ["correctness_target", "schema_version", "k0"]
    assert issues[-1].message == "47 more diagnostics omitted."

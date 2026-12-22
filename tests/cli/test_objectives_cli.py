from __future__ import annotations

import json
import shutil
from pathlib import Path

from cayu.cli import main
from cayu.evals import load_project_improvement

_EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "improvement_objectives"


def test_objectives_validate_prints_the_fingerprint_of_a_valid_project(capsys) -> None:
    declaration = load_project_improvement(_EXAMPLE)

    assert main(["objectives", "validate", str(_EXAMPLE / "prompts")]) == 0
    assert capsys.readouterr().out.startswith(
        f"Valid improvement declaration {declaration.declaration_fingerprint}\n"
        f"Objectives {declaration.objectives_fingerprint} (cayu-objectives.toml)\n"
        "Not ready for improvement missions on Cayu Cloud:\n- no_eval_target: "
    )


def test_objectives_validate_json_describes_the_declaration(tmp_path: Path, capsys) -> None:
    output = tmp_path / "declaration.json"

    assert main(["objectives", "validate", str(_EXAMPLE), "--json", "--output", str(output)]) == 0
    document = json.loads(output.read_text(encoding="utf-8"))

    assert document["objectives_fingerprint"].startswith("sha256:")
    assert document["declaration_fingerprint"] == (
        load_project_improvement(_EXAMPLE).declaration_fingerprint
    )
    assert document["improvement"]["corpora"] == ["evals/improvement.json"]
    assert document["improvement"]["evaluator_only_paths"] == ["evals/reference"]
    assert document["objectives"]["sampled_review_rate_bps"] == 500
    assert document["objectives"]["mandatory_controls"][1] == {
        "tool_name": "issue_refund",
        "approval_gate": "refund-over-limit",
    }
    assert document["problems"] == []
    assert document["improvement_readiness"]["ready_for_missions"] is False
    assert [item["code"] for item in document["improvement_readiness"]["missing"]] == [
        "no_eval_target"
    ]
    assert capsys.readouterr().out == ""


def test_objectives_validate_exits_two_with_every_problem(tmp_path: Path, capsys) -> None:
    root = tmp_path / "project"
    shutil.copytree(_EXAMPLE, root)
    shutil.rmtree(root / "evals" / "reference")

    assert main(["objectives", "validate", str(root)]) == 2
    assert "- evaluator-only path evals/reference does not exist." in capsys.readouterr().out

    assert main(["objectives", "validate", str(root), "--json"]) == 2
    assert json.loads(capsys.readouterr().out)["problems"] == [
        "evaluator-only path evals/reference does not exist."
    ]


def test_objectives_validate_reports_a_project_without_a_declaration(
    tmp_path: Path, capsys
) -> None:
    (tmp_path / "pyproject.toml").write_text(
        '[tool.cayu]\nfactory = "app:build_app"\n', encoding="utf-8"
    )

    assert main(["objectives", "validate", str(tmp_path)]) == 2
    assert "[tool.cayu.improvement]" in capsys.readouterr().err

    assert main(["objectives", "validate", str(tmp_path), "--json"]) == 2
    document = json.loads(capsys.readouterr().out)
    assert document["schema_version"] == 1
    assert document["error"]["code"] == "OBJECTIVES_COMMAND_FAILED"
    assert "[tool.cayu.improvement]" in document["error"]["message"]
    readiness = document["improvement_readiness"]
    assert readiness["ready_for_missions"] is False
    assert [item["code"] for item in readiness["missing"]] == ["no_improvement_declaration"]


def test_objectives_validate_rejects_a_project_dir_that_does_not_exist(capsys) -> None:
    missing = _EXAMPLE / "does" / "not" / "exist"

    assert main(["objectives", "validate", str(missing)]) == 2
    assert f"{missing} is not a directory." in capsys.readouterr().err


def test_objectives_validate_rewrites_the_output_file_when_invalid(tmp_path: Path) -> None:
    root = tmp_path / "project"
    shutil.copytree(_EXAMPLE, root)
    report = tmp_path / "report.txt"

    assert main(["objectives", "validate", str(root), "--output", str(report)]) == 0
    assert report.read_text(encoding="utf-8").startswith("Valid improvement declaration")

    shutil.rmtree(root / "evals" / "reference")
    assert main(["objectives", "validate", str(root), "--output", str(report)]) == 2
    assert "- evaluator-only path evals/reference does not exist." in report.read_text(
        encoding="utf-8"
    )


def test_multiline_problems_keep_line_breaks_and_escape_controls(tmp_path: Path, capsys) -> None:
    root = tmp_path / "project"
    shutil.copytree(_EXAMPLE, root)
    corpus = root / "evals" / "improvement.json"
    version = json.loads(corpus.read_text(encoding="utf-8"))["schema_version"]
    corpus.write_text(json.dumps({"schema_version": version}), encoding="utf-8")
    commands = ["objectives", "validate", str(root)]
    assert main([*commands, "--json"]) == 2
    problem = json.loads(capsys.readouterr().out)["problems"][0]
    assert "\n" in problem
    assert main(commands) == 2
    assert f"- {problem}\n" in capsys.readouterr().out

    link = root / "prompts" / "bad\nINJECTED\x1b\x07"
    link.symlink_to(corpus)
    assert main(commands) == 2
    output = capsys.readouterr().out
    assert r"bad\x0aINJECTED\x1b\x07" in output
    assert "\nINJECTED" not in output and "\x1b" not in output


def test_unloaded_project_only_replaces_reports_when_inputs_are_known(
    tmp_path: Path, capsys
) -> None:
    report = tmp_path / "report.toml"
    (tmp_path / "loop").symlink_to("loop")
    for config in (
        '[tool.cayu.improvement]\nobjectives = "loop"\ntypo = true\n',
        '[tool.cayu.improvement]\nobjectives = "' + "a" * 700 + '"\ntypo = true\n',
        '[tool.cayu]\nfactory = "app:create"\n',
        "bad = [\n",
        '[tool.cayu.improvement]\nobjectives = "."\n',
        '[tool.cayu.improvement]\nobjectives = "goals.toml"\nbad = [\n[other]\nmetrics = "report.toml"\n',
    ):
        (tmp_path / "pyproject.toml").write_text(config, encoding="utf-8")
        for command in (["objectives", "validate"], ["metrics", "list"]):
            for flags in ([], ["--json"]):
                args = [*command, str(tmp_path), *flags]
                assert main(args) == 2
                expected = capsys.readouterr()
                report.write_text("stale success", encoding="utf-8")
                assert main([*args, "--output", str(report)]) == 2
                actual = capsys.readouterr()
                if "factory" in config:
                    assert actual.out == "" and actual.err == expected.err
                    assert report.read_text(encoding="utf-8") == expected.out
                else:
                    assert report.read_text() == "stale success"
                    assert "without --output" in actual.out + actual.err
                    if flags:
                        message = json.loads(actual.out)["error"]["message"]
                        assert message.startswith(json.loads(expected.out)["error"]["message"])
                    else:
                        assert actual.err.startswith(expected.err)


def test_objectives_validate_refuses_to_overwrite_an_input(tmp_path: Path, capsys) -> None:
    root = tmp_path / "project"
    shutil.copytree(_EXAMPLE, root)
    objectives = root / "cayu-objectives.toml"
    reference = root / "evals" / "reference" / "expected_states.json"
    original = {path: path.read_bytes() for path in (objectives, reference)}

    for output in (objectives, reference):
        assert main(["objectives", "validate", str(root), "--output", str(output)]) == 2
        assert "--output must not overwrite" in capsys.readouterr().err

    assert {path: path.read_bytes() for path in original} == original

    bare = tmp_path / "bare"
    bare.mkdir()
    pyproject = bare / "pyproject.toml"
    pyproject.write_text('[tool.cayu]\nfactory = "app:build_app"\n', encoding="utf-8")
    assert main(["objectives", "validate", str(bare), "--json", "--output", str(pyproject)]) == 2
    assert pyproject.read_text(encoding="utf-8") == '[tool.cayu]\nfactory = "app:build_app"\n'
    assert "--output must not overwrite" in json.loads(capsys.readouterr().out)["error"]["message"]


def test_objectives_validate_reports_scorers_and_splits_for_undeclared_targets(
    tmp_path: Path, capsys
) -> None:
    root = tmp_path / "project"
    shutil.copytree(_EXAMPLE, root)
    with (root / "pyproject.toml").open("a", encoding="utf-8") as stream:
        stream.write('\n[tool.cayu.improvement.held_out."evals.questions:build_eval"]\n')
        stream.write('split = "evals/reference/held-out.toml"\n')

    assert main(["objectives", "validate", str(root)]) == 2
    assert (
        "`held_out` names evals.questions:build_eval, which is not one of `eval_targets`."
        in capsys.readouterr().err
    )


def _with_eval_target(root: Path, tables: str = "") -> None:
    pyproject = root / "pyproject.toml"
    text = pyproject.read_text(encoding="utf-8")
    text = text.replace(
        "[tool.cayu.improvement]\n",
        '[tool.cayu.improvement]\neval_targets = ["evals.agent:build_eval"]\n',
        1,
    )
    pyproject.write_text(text + tables, encoding="utf-8")
    (root / "evals" / "__init__.py").write_text("", encoding="utf-8")
    (root / "evals" / "agent.py").write_text("def build_eval(): ...\n", encoding="utf-8")
    (root / "evals" / "agent_scorer.py").write_text("def build_scorer(): ...\n", encoding="utf-8")


def _readiness(root: Path, capsys) -> tuple[int, dict]:
    status = main(["objectives", "validate", str(root), "--json"])
    return status, json.loads(capsys.readouterr().out)["improvement_readiness"]


def test_objectives_validate_reports_what_an_improvement_mission_still_needs(
    tmp_path: Path, capsys
) -> None:
    root = tmp_path / "project"
    shutil.copytree(_EXAMPLE, root)
    _with_eval_target(root)

    # Neither a host scorer nor a held-out split is a validation error.
    status, readiness = _readiness(root, capsys)
    assert status == 0
    assert readiness["ready_for_missions"] is False
    assert [(item["code"], item["eval_target"]) for item in readiness["missing"]] == [
        ("no_host_scorer", "evals.agent:build_eval"),
        ("no_held_out_split", "evals.agent:build_eval"),
    ]
    assert all(item["message"] and item["fix"] for item in readiness["missing"])

    assert main(["objectives", "validate", str(root)]) == 0
    text = capsys.readouterr().out
    assert "Not ready for improvement missions on Cayu Cloud:" in text
    assert "- no_host_scorer evals.agent:build_eval: " in text
    assert "cayu guide improvable-agents" in text


def test_objectives_validate_reports_a_project_ready_for_missions(tmp_path: Path, capsys) -> None:
    root = tmp_path / "project"
    shutil.copytree(_EXAMPLE, root)
    _with_eval_target(
        root,
        '\n[tool.cayu.improvement.host_scorers."evals.agent:build_eval"]\n'
        'entry_point = "evals.agent_scorer:build_scorer"\n'
        '\n[tool.cayu.improvement.held_out."evals.agent:build_eval"]\n'
        'split = "evals/reference/held-out.toml"\n',
    )
    split = root / "evals" / "reference" / "held-out.toml"

    # A split that is declared but missing is a problem and a missing item.
    status, readiness = _readiness(root, capsys)
    assert status == 2
    assert [item["code"] for item in readiness["missing"]] == [
        "invalid_improvement_declaration",
        "held_out_split_missing",
    ]

    split.write_text('sealed = ["case-b"]\nsubmission_limit = 2\n', encoding="utf-8")
    assert _readiness(root, capsys) == (0, {"ready_for_missions": True, "missing": []})
    assert main(["objectives", "validate", str(root)]) == 0
    assert "Ready for improvement missions on Cayu Cloud." in capsys.readouterr().out


def test_default_scope_is_a_request_pending_host_authorization(tmp_path: Path, capsys) -> None:
    root = tmp_path / "project"
    shutil.copytree(_EXAMPLE, root)
    goals = root / "cayu-objectives.toml"
    goals.write_text(goals.read_text().replace('body_paths = ["prompts"]', ""))
    command = ["objectives", "validate", str(root)]
    assert main(command) == 0
    report = capsys.readouterr().out
    assert "Requested file scope whole_agent (project)" in report
    assert "The host must authorize edits" in report
    assert main([*command, "--json"]) == 0
    document = json.loads(capsys.readouterr().out)
    assert document["editing_scope"]["requested"] == "whole_agent"
    assert "evals/reference" in document["editing_scope"]["protected_paths"]
    assert document["improvement_readiness"]["missing"][0]["code"] == "host_verification_required"
    (root / "alias").hardlink_to(root / "evals/improvement.json")
    assert main(command) == 2
    assert "hard link at alias" in capsys.readouterr().out


def test_whole_project_report_preserves_existing_files(tmp_path: Path, capsys) -> None:
    root = tmp_path / "project"
    shutil.copytree(_EXAMPLE, root)
    goals = root / "cayu-objectives.toml"
    goals.write_text(goals.read_text().replace('body_paths = ["prompts"]', ""))
    existing = root / "notes.txt"
    existing.write_text("Keep this file")
    command = ["objectives", "validate", str(root), "--output"]
    # The writer uses Path, so all three spellings open the same file.
    for path in (str(existing), f"{existing}/", f"{existing}/."):
        assert main([*command, path]) == 2
        assert "must not overwrite" in capsys.readouterr().err
        assert existing.read_text() == "Keep this file"
    assert main([*command, str(root / "new-report.txt")]) == 0
    outside = tmp_path / "report.txt"
    outside.write_text("old")
    assert main([*command, str(outside)]) == 0
    assert "whole_agent" in outside.read_text()


def test_scope_report_survives_an_unrelated_schema_error(tmp_path, capsys) -> None:
    root = tmp_path / "project"
    shutil.copytree(_EXAMPLE, root)
    goals = root / "cayu-objectives.toml"
    goals.write_text(
        goals.read_text()
        .replace('body_paths = ["prompts"]', 'scope = "whole_agent"')
        .replace("sampled_review_rate_bps = 500", "sampled_review_rate_bps = 10001")
    )
    report = tmp_path / "report.json"
    report.write_text("old")
    assert main(["objectives", "validate", str(root), "--json", "--output", str(report)]) == 2
    assert "sampled_review_rate_bps" in json.loads(report.read_text())["error"]["message"]

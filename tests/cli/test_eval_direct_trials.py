"""Several trials per case for a suite the project keeps in its own code."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_evals_corpus_cli import _corpus, _corpus_eval_plan
from test_process_execution import _finished, _project, _start

from cayu import _validation
from cayu._validation import DurableJsonLimits
from cayu.agents import AgentSpec
from cayu.applications import CayuApp
from cayu.cli import main
from cayu.cli._eval_processes import _process_run_metadata
from cayu.cli.evals import _coerce_plan
from cayu.evals import agent_run_eval_target, execution_reporting
from cayu.evals._admission import LaunchScheduling, summarize_scheduling
from cayu.evals.assertions import FinalOutputContains
from cayu.evals.corpus import eval_corpus_to_json
from cayu.evals.reporting import load_eval_run
from cayu.evals.runner import EvalCase, EvalPlan, EvalSuite, run_eval_plan
from cayu.evals.trial_policy import EvalSuiteTrialPolicyV1
from cayu.messages import Message
from cayu.providers.base import ModelProvider, ModelStreamEvent
from cayu.runtime import ExecutionProfileBehaviorIdentity
from cayu.sessions.requests import RunRequest

CALLS: list[int] = []


class _VaryingProvider(ModelProvider):
    """Answers correctly in the first three of every five calls."""

    name = "varying"

    @property
    def execution_profile_identity(self) -> ExecutionProfileBehaviorIdentity:
        # A workflow target builds one per trial and checks that they're the same.
        return ExecutionProfileBehaviorIdentity(
            name="tests.varying", behavior_version="1", implementation_version="1"
        )

    async def stream(self, request):
        CALLS.append(1)
        yield ModelStreamEvent.text_delta("right" if (len(CALLS) - 1) % 5 < 3 else "wrong")
        yield ModelStreamEvent.completed({"finish_reason": "stop"})


def _app() -> CayuApp:
    app = CayuApp(enable_logging=False)
    app.register_provider(_VaryingProvider(), default=True)
    app.register_agent(AgentSpec(name="agent", model="fake-model"))
    return app


def _suite() -> EvalSuite:
    request = RunRequest(agent_name="agent", messages=[Message.text("user", "go")], max_steps=1)
    return EvalSuite(
        id="varying",
        cases=[EvalCase(id="case", request=request, assertions=[FinalOutputContains("right")])],
    )


def _policy(count: int = 3, minimum: int = 2, concurrency: int = 1) -> EvalSuiteTrialPolicyV1:
    return EvalSuiteTrialPolicyV1.create(
        trial_count=count, minimum_passed_trials=minimum, max_concurrency=concurrency
    )


def build_plain() -> EvalPlan:
    return EvalPlan(app=_app(), suite=_suite())


def build_declared() -> EvalPlan:
    return EvalPlan(app=_app(), suite=_suite(), trial_policy=_policy(concurrency=2))


def build_workflow() -> EvalPlan:
    target = agent_run_eval_target(_app, key="varying", agent_name="agent")
    return EvalPlan(workflow_target=target, suite=_suite(), trial_policy=_policy())


@pytest.fixture(autouse=True)
def _no_calls():
    CALLS.clear()


def _run(tmp_path: Path, target: str, *options: str):
    output = tmp_path / "run.json"
    code = main(["eval", "run", f"{__name__}:{target}", "--output", str(output), *options])
    return code, load_eval_run(output)


def _refused(capsys: pytest.CaptureFixture[str], target: str, *options: str) -> str:
    assert main(["eval", "run", f"{__name__}:{target}", *options]) == 2
    assert CALLS == []
    return json.loads(capsys.readouterr().out)["error"]["message"]


@pytest.mark.parametrize(
    ("target", "options", "expected"),
    [
        ("build_plain", (), (1, 1, 1)),
        ("build_plain", ("--trials", "5"), (5, 5, 1)),
        ("build_plain", ("--trials", "5", "--minimum-passed-trials", "3"), (5, 3, 1)),
        ("build_plain", ("--minimum-passed-trials", "1"), (1, 1, 1)),
        ("build_declared", (), (3, 2, 2)),
        ("build_declared", ("--trials", "3"), (3, 2, 2)),
        ("build_declared", ("--trials", "5"), (5, 5, 2)),
        ("build_declared", ("--trials", "1"), (1, 1, 2)),
        ("build_declared", ("--minimum-passed-trials", "3"), (3, 3, 2)),
        ("build_declared", ("--trials", "4", "--minimum-passed-trials", "3"), (4, 3, 2)),
        ("build_declared", ("--max-concurrency", "1"), (3, 2, 1)),
        ("build_declared", ("--max-concurrency", "3"), (3, 2, 3)),
        ("build_workflow", (), (3, 2, 1)),
        ("build_workflow", ("--trials", "5", "--minimum-passed-trials", "3"), (5, 3, 1)),
    ],
)
def test_the_command_line_wins_over_the_plan_and_the_plan_over_the_default(
    tmp_path: Path, target: str, options: tuple[str, ...], expected: tuple[int, int, int]
) -> None:
    code, run = _run(tmp_path, target, *options)

    count, minimum, concurrency = expected
    (case,) = run.cases
    assert case.trial_policy == _policy(count, minimum, concurrency)
    assert len(case.trials) == len(CALLS) == count
    # The provider answers three of five correctly.
    assert code == (0 if min(count, 3) >= minimum else 1)


def test_the_reports_show_how_many_trials_passed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    html = tmp_path / "run.html"
    options = ("--trials", "5", "--minimum-passed-trials", "3", "--html-output", str(html))
    code, run = _run(tmp_path, "build_plain", *options)

    assert code == 0
    assert "<td>3 of 5 passed, 3 required</td>" in html.read_text()
    assert capsys.readouterr().err == "case: passed, trials: 3 of 5 passed, 3 required\n"
    case = run.model_dump(mode="json")["cases"][0]
    assert [trial["status"] for trial in case["trials"]] == ["passed"] * 3 + ["failed"] * 2
    assert case["trial_policy"]["minimum_passed_trials"] == 3
    assert case["assertions"][0]["metadata"]["pass_count"] == 3


def test_a_single_trial_reports_as_before(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    html = tmp_path / "run.html"
    assert _run(tmp_path, "build_plain", "--html-output", str(html))[0] == 0
    assert "<td>1</td>" in html.read_text()
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize(
    ("target", "options", "message"),
    [
        ("build_plain", ("--trials", "0"), "--trials must be between 1 and 100."),
        ("build_plain", ("--trials", "101"), "--trials must be between 1 and 100."),
        (
            "build_plain",
            ("--minimum-passed-trials", "2"),
            "minimum_passed_trials 2 cannot be reached: trials is 1.",
        ),
        (
            "build_declared",
            ("--minimum-passed-trials", "4"),
            "minimum_passed_trials 4 cannot be reached: trials is 3.",
        ),
        (
            "build_declared",
            ("--trials", "2", "--minimum-passed-trials", "3"),
            "minimum_passed_trials 3 cannot be reached: trials is 2.",
        ),
        (
            "build_plain",
            ("--trials", "2", "--processes", "2"),
            "Process execution runs each case once; omit --processes to use --trials or "
            "--minimum-passed-trials.",
        ),
        (
            "build_plain",
            ("--trials", "2", "--max-steps", "3"),
            "Benchmark campaign options require --package PATH.",
        ),
        (
            "build_plain",
            ("--case", "case"),
            "Benchmark campaign options require --package PATH.",
        ),
    ],
)
def test_impossible_or_foreign_options_are_refused_before_any_model_call(
    capsys: pytest.CaptureFixture[str], target: str, options: tuple[str, ...], message: str
) -> None:
    assert _refused(capsys, target, *options) == message


def build_corpus() -> EvalPlan:
    return _corpus_eval_plan()


def test_a_corpus_keeps_its_own_trials(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    corpus = tmp_path / "corpus.json"
    corpus.write_text(eval_corpus_to_json(_corpus()), encoding="utf-8")
    for option in ("--trials", "--minimum-passed-trials"):
        assert _refused(capsys, "build_corpus", "--corpus", str(corpus), option, "2") == (
            "Corpus trials come from the corpus; omit --trials and --minimum-passed-trials."
        )
    with pytest.raises(ValueError, match="requires the plan's own suite"):
        EvalPlan(corpus_target=build_corpus().corpus_target, trial_policy=_policy())
    with pytest.raises(ValueError, match="requires the plan's own suite"):
        EvalPlan(workflow_target=build_workflow().workflow_target, trial_policy=_policy())


def test_a_corpus_plan_refuses_a_minimum_in_python() -> None:
    run = run_eval_plan(build_corpus(), corpus=_corpus(), suite_id="any", minimum_passed_trials=1)
    with pytest.raises(ValueError, match="come only from the corpus contract"):
        asyncio.run(run)


def test_every_target_form_keeps_its_policy() -> None:
    plan = build_declared()
    workflow = build_workflow()
    direct = {"app": plan.app, "suite": plan.suite, "trial_policy": plan.trial_policy}
    flow = {
        "workflow_target": workflow.workflow_target,
        "suite": workflow.suite,
        "trial_policy": workflow.trial_policy,
    }
    for value in (plan, direct, SimpleNamespace(**direct)):
        assert _coerce_plan(value).trial_policy == plan.trial_policy
    for value in (workflow, flow, SimpleNamespace(**flow)):
        assert _coerce_plan(value).trial_policy == workflow.trial_policy
    corpus = {"corpus_target": build_corpus().corpus_target, "trial_policy": plan.trial_policy}
    for value in (corpus, SimpleNamespace(**corpus)):
        with pytest.raises(ValueError, match="requires the plan's own suite"):
            _coerce_plan(value)
    with pytest.raises(TypeError, match="exact EvalSuiteTrialPolicyV1"):
        _coerce_plan({**direct, "trial_policy": {"trial_count": 3}})


@pytest.mark.parametrize(
    ("options", "reason"),
    [
        (("--trials", "3"), "trials changed from 1 of 1 required to 3 of 3 required"),
        (
            ("--trials", "3", "--minimum-passed-trials", "2"),
            "trials changed from 1 of 1 required to 2 of 3 required",
        ),
    ],
)
def test_runs_with_different_trials_are_not_the_same_measurement(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], options: tuple[str, ...], reason: str
) -> None:
    baseline = tmp_path / "baseline.json"
    current = tmp_path / "current.json"
    target = f"{__name__}:build_plain"
    assert main(["eval", "run", target, "--output", str(baseline)]) == 0
    CALLS.clear()
    assert main(["eval", "run", target, "--output", str(current), *options]) == 0
    capsys.readouterr()

    assert main(["eval", "compare", str(baseline), str(current)]) == 2
    captured = capsys.readouterr()
    assert json.loads(captured.out)["incomparable_cases"] == ["case"]
    assert reason in captured.err
    assert "different trial settings" in captured.err


def test_concurrency_alone_does_not_prevent_a_comparison(tmp_path: Path) -> None:
    files = []
    for concurrency in ("1", "3"):
        CALLS.clear()
        files.append(str(tmp_path / f"{concurrency}.json"))
        options = ("--trials", "3", "--max-concurrency", concurrency, "--output", files[-1])
        assert main(["eval", "run", f"{__name__}:build_plain", *options]) == 0
    assert main(["eval", "compare", *files]) == 0


@pytest.mark.parametrize("stagger", ["0", "0.001"])
def test_a_run_with_many_trials_is_written_whatever_its_metadata_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stagger: str
) -> None:
    # One admission record per trial would need over 2 KiB here.
    monkeypatch.setattr(_validation, "DURABLE_METADATA_LIMITS", DurableJsonLimits(1024, 1000))
    html = tmp_path / "run.html"
    options = ("--trials", "20", "--stagger-seconds", stagger, "--html-output", str(html))
    code, run = _run(tmp_path, "build_plain", *options)

    assert code == 1  # The verdict: twelve of twenty passed.
    assert len(run.cases[0].trials) == len(CALLS) == 20
    assert "<td>12 of 20 passed, 20 required</td>" in html.read_text()
    scheduling = run.metadata["cayu_launch_scheduling"]
    assert scheduling["stagger_seconds"] == float(stagger)
    assert scheduling["admission_count"] == 20
    assert scheduling["minimum_interval_seconds"] >= float(stagger)


def build_full_metadata() -> EvalPlan:
    suite = _suite()
    suite.metadata["note"] = "x" * (256 * 1024 - 100)
    return EvalPlan(app=_app(), suite=suite)


def test_what_would_lose_a_finished_run_is_refused_before_the_first_trial(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert "leaves no room" in _refused(capsys, "build_full_metadata")
    blocked = tmp_path / "file"
    blocked.write_text("")
    for option in ("--output", "--html-output"):
        for path in (tmp_path, blocked / "run.json"):
            message = _refused(capsys, "build_plain", option, str(path))
            assert message.startswith(f"{option} can't be written")
    assert _run(tmp_path / "new" / "folder", "build_plain")[0] == 0


class _BlocksOutput(FinalOutputContains):
    async def evaluate(self, context):
        Path(os.environ["TEST_BLOCKED_OUTPUT"]).mkdir()
        return await super().evaluate(context)


def build_blocks_output() -> EvalPlan:
    suite = _suite()
    suite.cases[0].assertions = [_BlocksOutput("right")]
    return EvalPlan(app=_app(), suite=suite)


def test_a_result_file_lost_during_the_run_keeps_the_other_and_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    output, html = tmp_path / "run.json", tmp_path / "run.html"
    command = ["eval", "run", f"{__name__}:build_blocks_output"]
    command += ["--output", str(output), "--html-output", str(html)]

    monkeypatch.setenv("TEST_BLOCKED_OUTPUT", str(output))
    assert main(command) == 2
    captured = capsys.readouterr()
    assert json.loads(captured.out)["status"] == "passed"
    assert "--output could not be written" in captured.err
    assert "Cayu Eval Report" in html.read_text()

    output.rmdir()
    html.unlink()
    CALLS.clear()
    monkeypatch.setenv("TEST_BLOCKED_OUTPUT", str(html))
    assert main(command) == 2
    assert load_eval_run(output).status == "passed"
    assert "--html-output could not be written" in capsys.readouterr().err


def test_a_corpus_result_is_written_without_scheduling_that_does_not_fit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    corpus = tmp_path / "corpus.json"
    corpus.write_text(eval_corpus_to_json(_corpus()), encoding="utf-8")
    output = tmp_path / "result.json"
    command = ["eval", "run", f"{__name__}:build_corpus", "--corpus", str(corpus)]
    command += ["--output", str(output)]
    assert main(command) == 0
    size = output.stat().st_size
    assert "launch_scheduling" in json.loads(output.read_text())
    monkeypatch.setattr(execution_reporting, "CORPUS_EXECUTION_RESULT_MAX_JSON_BYTES", size - 100)

    assert main(command) == 0
    assert "launch_scheduling" not in json.loads(output.read_text())
    assert "leaves out launch_scheduling" in capsys.readouterr().err


def test_a_process_result_drops_worker_case_lists_that_do_not_fit(
    capsys: pytest.CaptureFixture[str],
) -> None:
    scheduling = summarize_scheduling(LaunchScheduling(stagger_seconds=0))
    identity = {"metadata": {"kept": True}, "fingerprint": "f"}
    small = [{"index": 0, "case_ids": ["a"]}]
    assert (
        _process_run_metadata(identity, scheduling, 1, small)["cayu_process_execution"]["workers"]
        == small
    )
    assert capsys.readouterr().err == ""
    large = [{"index": 0, "case_ids": [f"case-{number:06}" for number in range(20_000)]}]
    metadata = _process_run_metadata(identity, scheduling, 1, large)
    assert metadata["cayu_process_execution"]["workers"] == [{"index": 0}]
    assert metadata["kept"] is True
    assert "leaves out which cases each worker ran" in capsys.readouterr().err

    # A list that fits alone also leaves room for the memory key entry added after it.
    identity["metadata"] = {"note": ""}
    size = len(json.dumps(_process_run_metadata(identity, scheduling, 1, small)))
    identity["metadata"] = {"note": "x" * (256 * 1024 - size - 20)}
    metadata = _process_run_metadata(identity, scheduling, 1, small)
    assert metadata["cayu_process_execution"]["workers"] == [{"index": 0}]


@pytest.mark.process
@pytest.mark.skipif(os.name != "posix", reason="POSIX process backend")
def test_process_execution_refuses_a_plan_with_several_trials(tmp_path: Path) -> None:
    _project(
        tmp_path,
        """
from cayu.evals.trial_policy import EvalSuiteTrialPolicyV1
from dataclasses import replace
_single = build_eval
def build_eval():
    return replace(_single(), trial_policy=EvalSuiteTrialPolicyV1.create(trial_count=3))
""",
    )
    options = ("--processes", "2", "--max-concurrency", "2", "--process-directory", "workers")
    process = _start(tmp_path, "eval", "run", *options)
    stdout, stderr = _finished(process, 120)

    assert process.returncode == 2, (stdout, stderr)
    assert "asks for 3 trials per case" in stdout
    assert not (tmp_path / "workers" / "claims.json").exists()
    status = _start(tmp_path, "eval", "status", "workers")
    stdout, stderr = _finished(status, 120)
    assert status.returncode == 0, (stdout, stderr)

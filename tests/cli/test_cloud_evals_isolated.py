"""`cayu cloud eval run` runs isolated by default: Cayu Cloud's evaluation service runs the
corpus suite against a Release in allocations of its own, and the live Agent is never asked
anything. `runs list|show|cancel` read those evaluations by id."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

import pytest
from tests.evals.test_corpus_execution import _corpus

from cayu.cli import cloud as cloud_cli
from cayu.cli import main
from cayu.cli._cloud_eval_isolated import receipt_summary, render_isolated_run
from cayu.evals.corpus import eval_corpus_to_json

_AGENT = "month-end-agent"
_RELEASE = "dep_selected"
_FAST = ("--poll-seconds", "0.01", "--wait-seconds", "5")

_RECEIPT = {
    "record_type": "cayu-cloud.evaluation-receipt",
    "status": "completed",
    "case_facts": [
        {"case_id": "refund-approval", "outcome": "pass"},
        {"case_id": "refund-denial", "outcome": "unstable"},
    ],
    "metrics": {"accuracy": 0.5, "case_count": 2},
    "fingerprint": "3f9a",
}


class _EvaluationsCloud:
    """Cayu Cloud's evaluation service, as the CLI calls it; it never serves the Agent."""

    def __init__(self, *, settle: str = "completed", polls: int = 2) -> None:
        self.requests: list[str] = []
        self.submitted: list[dict[str, Any]] = []
        self.settle = settle
        self.polls = polls
        self.evaluations: dict[str, dict[str, Any]] = {}
        self.receipt: dict[str, Any] = _RECEIPT
        self.keys: dict[str, str] = {}
        self.catalog_queries: list[dict[str, str]] = []
        self.catalog: dict[str, Any] = {
            "release_id": _RELEASE,
            "version": "2.1",
            "selected": True,
            "eval_targets": ["evals.agent:build_eval"],
            "model_access_problem": None,
            "execution": {"available": True, "reason": None},
        }

    def request(
        self,
        method: str,
        path: str,
        *,
        payload: dict[str, object] | None = None,
        idempotency_key: str | None = None,
        query: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        self.requests.append(f"{method} {path}")
        base = f"/v1/applications/{_AGENT}"
        if path == "/v1/applications":
            return {"items": [{"id": _AGENT, "name": "Month end"}]}
        if path == base and method == "GET":
            return {"id": _AGENT, "current_deployment_id": _RELEASE}
        if path == f"{base}/evaluations" and method == "POST":
            assert payload is not None
            self.submitted.append(payload)
            key = str(payload["idempotency_key"])
            if key not in self.keys:
                evaluation_id = f"evl_{len(self.keys) + 1}"
                self.keys[key] = evaluation_id
                self.evaluations[evaluation_id] = {
                    "id": evaluation_id,
                    "status": "queued",
                    "release_id": payload["release_id"],
                    "suite": (
                        {"kind": "corpus", "suite_id": payload["suite"]["suite_id"]}
                        if "corpus" in payload["suite"]
                        else payload["suite"]
                    ),
                    "created_at": "2026-11-16T10:00:00+00:00",
                    "failure": None,
                    "environment": {"database": "postgres", "isolation": "trial", "databases": []},
                    "_polls": 0,
                }
            return self._public(self.keys[key])
        if path == f"{base}/evaluation-catalog" and method == "GET":
            self.catalog_queries.append(dict(query or {}))
            return self.catalog
        if path == f"{base}/evaluations" and method == "GET":
            return {
                "items": [self._public(item) for item in reversed(self.evaluations)],
                "next_cursor": None,
            }
        if path.startswith(f"{base}/evaluations/evl_"):
            evaluation_id, _, action = path.removeprefix(f"{base}/evaluations/").partition("/")
            evaluation = self.evaluations[evaluation_id]
            if action == "receipt":
                assert evaluation["status"] in {"completed", "failed", "cancelled"}
                return self.receipt
            if action == "cancel":
                evaluation["status"] = "cancelling"
                return self._public(evaluation_id)
            evaluation["_polls"] += 1
            if evaluation["_polls"] >= self.polls and evaluation["status"] in {"queued", "running"}:
                evaluation["status"] = self.settle
                evaluation["environment"]["databases"] = [{"name": "db", "state": "dropped"}]
                if self.settle == "failed":
                    evaluation["failure"] = {
                        "code": "seed_failed",
                        "message": "The Release's seed evals.seed:load failed (exit code 1).",
                    }
            elif evaluation["status"] == "queued":
                evaluation["status"] = "running"
            return self._public(evaluation_id)
        raise AssertionError(f"unexpected Cloud request {method} {path}")

    def _public(self, evaluation_id: str) -> dict[str, Any]:
        return {
            key: value for key, value in self.evaluations[evaluation_id].items() if key[0] != "_"
        }


@pytest.fixture
def cloud(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> _EvaluationsCloud:
    fake = _EvaluationsCloud()
    monkeypatch.setenv("CAYU_CLOUD_CONFIG", str(tmp_path / "cloud-config.json"))
    monkeypatch.delenv("CAYU_CLOUD_CONTEXT", raising=False)
    monkeypatch.setattr(cloud_cli, "_cloud_client", lambda *_args, **_kwargs: fake)
    return fake


def _corpus_file(tmp_path: Path) -> Path:
    path = tmp_path / "evals.json"
    path.write_text(eval_corpus_to_json(_corpus(trials=2)), encoding="utf-8")
    return path


def _eval(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, dict, str]:
    code = main(["cloud", "eval", *argv, "--json"])
    captured = capsys.readouterr()
    return code, json.loads(captured.out), captured.err


def _run(tmp_path: Path, *extra: str) -> tuple[str, ...]:
    return (
        *("run", "--application", _AGENT, "--corpus", str(_corpus_file(tmp_path))),
        *("--suite", "refund-regressions", *_FAST, *extra),
    )


def test_a_run_is_isolated_by_default_and_never_asks_the_live_agent(
    tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    receipt = tmp_path / "receipt.json"
    code, answer, progress = _eval(capsys, *_run(tmp_path, "--output", str(receipt)))

    assert code == 0, answer
    result = answer["result"]
    assert (answer["operation"], result["on"]) == ("eval.run", "isolated")
    assert result["run"]["status"] == "completed"
    assert result["summary"] == {
        "status": "completed",
        "accuracy": 0.5,
        "cases": {"pass": 1, "unstable": 1},
        "fingerprint": "3f9a",
    }
    assert json.loads(receipt.read_text()) == _RECEIPT
    assert result["output"] == str(receipt)
    (body,) = cloud.submitted
    # The selected Release, the corpus inline and the one suite, under the printed key.
    assert body["release_id"] == _RELEASE
    assert body["suite"]["suite_id"] == "refund-regressions"
    assert body["suite"]["corpus"] == json.loads(eval_corpus_to_json(_corpus(trials=2)))
    assert "eval_target" not in body["suite"]
    assert (body["trials"], body["max_concurrency"], body["purpose"]) == (1, 1, "development")
    assert "environment" not in body
    assert body["idempotency_key"] == result["operation_id"]
    assert result["bound"]["total_trials"] == 2
    # Only Cloud's evaluation routes: no Agent address, login or service.
    assert not [item for item in cloud.requests if "/service" in item or "operator" in item]
    assert "Isolated evaluation of Release dep_selected" in progress
    assert "nothing reaches the live Agent's stores" in progress
    assert "executes on the live Agent" not in progress


@pytest.mark.parametrize("target", ["evals.agent:build_eval", "evals.agent:Suite.build_eval"])
def test_plain_evaluation_continues_with_the_same_release_target_and_cost_limit(
    target: str, tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    receipt = tmp_path / "receipt.json"
    code, answer, progress = _eval(
        capsys,
        "run",
        "--application",
        _AGENT,
        "--target",
        target,
        "--max-run-cost",
        "2.50",
        "--output",
        str(receipt),
        "--no-wait",
    )
    assert code == 0, answer
    result = answer["result"]
    assert result["on"] == "isolated" and result["corpus_revision"] is None
    assert result["receipt"] is None and not receipt.exists()
    assert result["bound"]["eval_target"] == target
    assert "total_trials" not in result["bound"]
    assert target in progress and _RELEASE in progress and "1 allocation" in progress
    assert "at most 1 trial at a time" in progress and "2.50 USD" in progress
    (body,) = cloud.submitted
    assert body["suite"] == {"eval_target": target}
    assert body["release_id"] == _RELEASE
    assert body["max_run_cost"] == {"amount": "2.50", "currency": "USD"}
    assert body["idempotency_key"] == result["operation_id"]
    again = shlex.split(result["commands"]["continue"])
    assert "--release" in again and "--suite" not in again and "--corpus" not in again
    code, repeated, _ = _eval(capsys, *again[3:], *_FAST)
    assert code == 0, repeated
    assert cloud.submitted == [body, body] and len(cloud.keys) == 1
    assert repeated["result"]["receipt"] == json.loads(receipt.read_text()) == _RECEIPT
    assert repeated["result"]["summary"]["accuracy"] == 0.5


@pytest.mark.parametrize(
    "options",
    [
        (),
        ("--target", "bad-target"),
        ("--target", "evals.agent:build_eval", "--suite", "example"),
        ("--target", "evals.agent:build_eval", "--corpus", "missing.json"),
        ("--target", "evals.agent:build_eval", "--on", "live"),
    ],
)
def test_incomplete_or_live_plain_runs_are_refused_before_contacting_cloud(
    options: tuple[str, ...], cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    code, answer, _ = _eval(capsys, "run", "--application", _AGENT, *options)
    assert code == 2 and answer["error"]["category"] == "invalid_input"
    assert cloud.requests == []


def test_a_runs_options_reach_its_request_and_its_continuation_repeats_it(
    tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    options = (
        *("--release", "dep_candidate", "--target", "evals.agent:build_eval"),
        *("--trials", "3", "--max-concurrency", "4", "--isolation", "run"),
        *("--database", "postgres", "--max-parallel-trials", "2", "--no-wait"),
    )
    code, answer, progress = _eval(capsys, *_run(tmp_path, *options))

    assert code == 0, answer
    result = answer["result"]
    assert result["run"]["status"] == "queued" and result["summary"] is None
    # A run sharing one database runs its allocations one at a time, whatever it asks.
    assert "run at once" not in progress
    (body,) = cloud.submitted
    assert body["release_id"] == "dep_candidate"
    assert body["suite"]["eval_target"] == "evals.agent:build_eval"
    assert (body["trials"], body["max_concurrency"], body["max_parallel_trials"]) == (3, 4, 2)
    assert body["environment"] == {"database": "postgres", "isolation": "run"}
    # The continuation repeats the same request under the same key: nothing new starts.
    again = shlex.split(result["commands"]["continue"])
    assert again[:3] == ["cayu", "cloud", "eval"]
    for option in (
        *("--release", "--target", "--trials", "--isolation", "--database"),
        "--max-parallel-trials",
    ):
        assert option in again
    code, repeated, _ = _eval(capsys, *again[3:], *_FAST)
    assert code == 0, repeated
    assert repeated["result"]["run"]["id"] == result["run"]["id"]
    assert len(cloud.keys) == 1
    assert result["commands"]["show"].endswith(f"runs show --application {_AGENT} evl_1")


def test_trial_counts_are_sent_as_given_for_cloud_to_judge(
    tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    options = ("--trials", "50", "--max-parallel-trials", "40", "--max-concurrency", "64")
    code, answer, _ = _eval(capsys, *_run(tmp_path, *options, "--max-run-cost", "250000"))

    assert code == 0, answer
    (body,) = cloud.submitted
    assert (body["trials"], body["max_parallel_trials"], body["max_concurrency"]) == (50, 40, 64)
    assert body["max_run_cost"] == {"amount": "250000", "currency": "USD"}
    for option in ("--trials", "--max-concurrency", "--max-parallel-trials"):
        assert _eval(capsys, *_run(tmp_path, option, "0"))[0] == 2
    assert len(cloud.submitted) == 1


def test_runs_list_of_one_status_follows_the_cursor_to_the_end(
    cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    queries: list[dict[str, str]] = []
    original = cloud.request

    def listed(method: str, path: str, **options: Any) -> dict[str, Any]:
        if not path.endswith("/evaluations"):
            return original(method, path, **options)
        query = dict(options.get("query") or {})
        queries.append(query)
        page = int(query.get("cursor", "0"))
        if page < 40:
            item = {"id": f"evl_{page}", "status": "running"}
            return {"items": [item], "next_cursor": str(page + 1)}
        return {"items": [{"id": "evl_last", "status": "cancelled"}], "next_cursor": None}

    monkeypatch.setattr(cloud, "request", listed)
    code, listed_runs, _ = _eval(
        capsys, "runs", "list", "--application", _AGENT, "--status", "cancelled"
    )

    assert code == 0, listed_runs
    assert [item["id"] for item in listed_runs["result"]["items"]] == ["evl_last"]
    assert listed_runs["result"]["has_more"] is False
    assert len(queries) == 41 and all("limit" not in query for query in queries)


def test_runs_list_stops_on_a_repeated_cursor(
    cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    reads: list[str] = []
    original = cloud.request

    def listed(method: str, path: str, **options: Any) -> dict[str, Any]:
        if not path.endswith("/evaluations"):
            return original(method, path, **options)
        reads.append(path)
        return {"items": [{"id": "evl_1", "status": "running"}], "next_cursor": "same"}

    monkeypatch.setattr(cloud, "request", listed)
    code, answer, _ = _eval(capsys, "runs", "list", "--application", _AGENT, "--status", "failed")

    assert code != 0
    assert answer["error"]["category"] == "api_response_invalid"
    assert len(reads) == 2


def test_runs_list_takes_a_limit_past_the_live_agents_page(
    cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    code, listed_runs, _ = _eval(capsys, "runs", "list", "--application", _AGENT, "--limit", "500")
    assert code == 0, listed_runs

    code, refused, _ = _eval(
        capsys, "runs", "list", "--application", _AGENT, "--on", "live", "--limit", "500"
    )
    assert code == 2 and "--on live" in refused["error"]["message"]


def test_a_validation_refusal_of_a_run_is_shown_in_clouds_words(
    tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    import httpx

    from cayu.cli._cloud_api import _rejection

    original = cloud.request
    detail = [{"loc": ["body", "trials"], "msg": "Too many trials", "type": "invalid"}]

    def refusing(method: str, path: str, **options: Any) -> dict[str, Any]:
        if method == "POST" and path.endswith("/evaluations"):
            raise _rejection(httpx.Response(422, json={"detail": detail}))
        return original(method, path, **options)

    monkeypatch.setattr(cloud, "request", refusing)
    code, answer, _ = _eval(capsys, *_run(tmp_path, "--trials", "50"))

    assert code == 2, answer
    assert answer["error"]["message"].endswith("(trials): Too many trials")


def test_each_place_refuses_the_options_only_the_other_takes(
    tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    for extra, named in (
        (("--max-cost", "0.5"), "--max-cost"),
        (("--execution-profile-revision", "sha256:" + "a" * 64), "--execution-profile-revision"),
        (("--on", "live", "--release", "dep_x"), "--release"),
        (("--on", "live", "--trials", "2"), "--trials"),
        (("--on", "live", "--isolation", "run"), "--isolation"),
        (("--on", "live", "--max-parallel-trials", "2"), "--max-parallel-trials"),
        (("--on", "live", "--max-run-cost", "5"), "--max-run-cost"),
    ):
        code, answer, _ = _eval(capsys, *_run(tmp_path, *extra))
        assert code == 2, answer
        assert answer["error"]["category"] == "invalid_input"
        assert named in answer["error"]["message"]
    assert cloud.requests == []


def test_a_failed_evaluation_fails_the_command_with_its_reason(
    tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud.settle = "failed"
    code, answer, _ = _eval(capsys, *_run(tmp_path))

    assert code != 0
    error = answer["error"]
    assert error["category"] == "eval_run_failed"
    assert "seed_failed" in error["message"]
    assert not [item for item in cloud.requests if item.endswith("/receipt")]


def test_runs_lists_and_shows_and_cancels_isolated_runs_by_id(
    tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _eval(capsys, *_run(tmp_path))[0] == 0
    assert _eval(capsys, *_run(tmp_path, "--no-wait"))[0] == 0

    code, listed, _ = _eval(capsys, "runs", "list", "--application", _AGENT)
    assert code == 0, listed
    items = listed["result"]["items"]
    assert [(item["id"], item["on"], item["status"]) for item in items] == [
        ("evl_2", "isolated", "queued"),
        ("evl_1", "isolated", "completed"),
    ]
    code, shown, _ = _eval(capsys, "runs", "show", "--application", _AGENT, "evl_1")
    assert code == 0, shown
    assert shown["result"]["summary"]["cases"] == {"pass": 1, "unstable": 1}
    code, cancelled, _ = _eval(capsys, "runs", "cancel", "--application", _AGENT, "evl_2")
    assert code == 0, cancelled
    assert cancelled["result"]["run"]["status"] == "cancelling"
    assert f"POST /v1/applications/{_AGENT}/evaluations/evl_2/cancel" in cloud.requests
    # The live Agent's runs need --on live.
    code, refused, _ = _eval(
        capsys, "runs", "list", "--application", _AGENT, "--target-key", "refund-agent"
    )
    assert code == 2 and "--on live" in refused["error"]["message"]


def test_the_human_output_names_the_evaluation_its_cases_and_its_databases(
    tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["cloud", "eval", *_run(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "Evaluation evl_1: completed" in out
    assert "Cases: 1 pass, 1 unstable (accuracy 0.5)" in out
    assert "Eval databases: 1 (dropped)" in out


_INCOMPLETE_RECEIPT = {
    **_RECEIPT,
    "case_facts": [
        {"case_id": "refund-approval", "outcome": "pass"},
        {
            "case_id": "refund-denial",
            "outcome": "incomplete",
            "incomplete_count": 3,
            "scientific_trial_count": 3,
            "incomplete_reasons": [
                {
                    "status": "error",
                    "category": "provider_failure",
                    "code": "execution_failed",
                    "error_type": "ModelProviderError",
                    "provider": "example",
                    "provider_status": "503",
                    "provider_code": "overloaded",
                    "trial_count": 2,
                },
                {
                    "status": "error",
                    "category": "setup_failure",
                    "error_type": "RuntimeError",
                    "message": "seed table missing",
                    "trial_count": 1,
                },
            ],
        },
        {
            "case_id": "refund-escalation",
            "outcome": "incomplete",
            "incomplete_count": 1,
            "scientific_trial_count": 1,
            "incomplete_reasons": [
                {"status": "error", "category": "limit_reached", "limit": "max_steps"}
            ],
        },
    ],
}


def _shown(receipt: dict[str, Any], *, spend: object = None) -> dict[str, Any]:
    evaluation: dict[str, Any] = {"id": "evl_1", "status": "completed"}
    if spend is not None:
        evaluation["spend"] = spend
    return {
        "on": "isolated",
        "run": evaluation,
        "summary": receipt_summary(receipt),
        "receipt": receipt,
        "output": None,
        "commands": {"show": "-"},
    }


def test_runs_show_names_incomplete_cases_why_and_the_spend(
    tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud.receipt = _INCOMPLETE_RECEIPT
    assert _eval(capsys, *_run(tmp_path, "--no-wait"))[0] == 0
    cloud.evaluations["evl_1"] |= {
        "status": "completed",
        "spend": {
            "label": "evaluation",
            "amount": "0.42",
            "currency": "USD",
            "reserved": {"amount": "0.05", "currency": "USD"},
            "final": True,
        },
    }
    assert main(["cloud", "eval", "runs", "show", "--application", _AGENT, "evl_1"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "Evaluation evl_1: completed, 2 of 3 cases incomplete",
        "Cases: 2 incomplete, 1 pass (accuracy 0.5)",
        "Case refund-denial: 3 of 3 trials incomplete",
        "  error, provider_failure, execution_failed: example 503 overloaded: "
        "ModelProviderError (2 trials)",
        "  error, setup_failure: RuntimeError: seed table missing",
        "Case refund-escalation: 1 of 1 trial incomplete",
        "  error, limit_reached, max_steps",
        "Spend: 0.42 USD measured, 0.05 USD reserved (final; the reserved amount is held for "
        "calls whose outcome is unknown)",
    ]
    # The JSON answer carries Cloud's fields as they came.
    code, shown, _ = _eval(capsys, "runs", "show", "--application", _AGENT, "evl_1")
    assert code == 0, shown
    assert shown["result"]["receipt"]["case_facts"][1]["incomplete_reasons"][0]["trial_count"] == 2
    assert shown["result"]["run"]["spend"]["final"] is True
    assert shown["result"]["run"]["spend"]["reserved"] == {"amount": "0.05", "currency": "USD"}


def test_a_spend_says_whether_it_is_final() -> None:
    def spend_line(spend: object) -> str:
        return render_isolated_run(_shown(_RECEIPT, spend=spend)).splitlines()[-1]

    measured = {"amount": "0.42", "currency": "USD"}
    nothing_held = {"amount": "0", "currency": "USD"}
    assert (
        spend_line({**measured, "reserved": {"amount": "0.1", "currency": "USD"}, "final": False})
        == "Spend: 0.42 USD measured, 0.1 USD reserved (not final yet)"
    )
    assert (
        spend_line({**measured, "reserved": nothing_held, "final": True})
        == "Spend: 0.42 USD measured, 0 USD reserved (final)"
    )
    # A Cloud that doesn't say whether it is final.
    assert (
        spend_line({**measured, "reserved": nothing_held})
        == "Spend: 0.42 USD measured, 0 USD reserved"
    )


def test_an_answer_without_reasons_or_spend_renders_as_before() -> None:
    assert render_isolated_run(_shown(_RECEIPT)).splitlines() == [
        "Evaluation evl_1: completed",
        "Cases: 1 pass, 1 unstable (accuracy 0.5)",
    ]
    # An incomplete case Cloud gives no reasons for adds only the count to the status line.
    receipt = {**_RECEIPT, "case_facts": [{"case_id": "refund-denial", "outcome": "incomplete"}]}
    assert render_isolated_run(_shown(receipt)).splitlines() == [
        "Evaluation evl_1: completed, 1 of 1 cases incomplete",
        "Cases: 1 incomplete (accuracy 0.5)",
    ]


@pytest.mark.parametrize(
    ("reasons", "spend"),
    [
        ("error", "0.42"),
        ([None, 3, "error", {"status": 7, "trial_count": "two", "message": ["x"]}], []),
        ([{"code": "\x1b[2Jcleared", "trial_count": True}], {"amount": 1, "final": "yes"}),
        ([{}], {"amount": "0.42", "reserved": "0.1", "final": True}),
        ([], {"amount": "0.42", "reserved": {"amount": "NaN"}, "final": True}),
    ],
)
def test_malformed_reasons_and_spend_never_break_the_output(reasons: object, spend: object) -> None:
    receipt = {
        **_RECEIPT,
        "case_facts": [
            {"case_id": "refund-denial", "outcome": "incomplete", "incomplete_count": "1"},
            {"case_id": "refund-escalation", "incomplete_reasons": reasons},
            "not a fact",
        ],
    }
    out = render_isolated_run(_shown(receipt, spend=spend))
    assert out.startswith("Evaluation evl_1: completed, 1 of 1 cases incomplete")
    assert "\x1b" not in out


def _runner_result(trial: int, exit_code: int, **fields: Any) -> dict[str, Any]:
    return {
        "trial": trial,
        "exit_code": exit_code,
        "timed_out": False,
        "outputs": [
            {"kind": "report", "path": "native-report.json", "state": "stored", "bytes": 900},
            {"kind": "cli_log", "path": "cli.log", "state": "stored", "bytes": 4000},
        ],
        "runtime": {"cayu_version": "9.9.0", "cayu_commit": None},
        **fields,
    }


def _runner_receipt(*results: dict[str, Any], requested: int, elapsed: int) -> dict[str, Any]:
    return {
        "status": "completed",
        "case_facts": [],
        "diagnostics": {"trial_errors": []},
        "execution": {
            "elapsed_milliseconds": elapsed,
            "infrastructure_attempt_count": len(results),
            "scientific_trial_count": 0,
        },
        "provider": "example-microvm",
        "runner_results": list(results),
        "trials_finished": len(results),
        "trials_requested": requested,
    }


_KILLED_RECEIPT = _runner_receipt(
    _runner_result(
        1,
        -9,
        outputs=[
            {"kind": "report", "path": "native-report.json", "state": "missing", "bytes": 0},
            {"kind": "cli_log", "path": "cli.log", "state": "stored", "bytes": 0},
        ],
    ),
    requested=1,
    elapsed=58_200,
)


def test_runs_show_says_a_killed_runner_left_no_trial_and_why(
    tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud.receipt = _KILLED_RECEIPT
    assert _eval(capsys, *_run(tmp_path, "--no-wait"))[0] == 0
    cloud.evaluations["evl_1"]["status"] = "completed"
    assert main(["cloud", "eval", "runs", "show", "--application", _AGENT, "evl_1"]) == 2
    assert capsys.readouterr().out.splitlines() == [
        "Evaluation evl_1: completed, no trial produced a result",
        "Cases: none",
        "Trials: 0 of 1 produced a result (1 started)",
        "Trial 1: runner exited -9 (ended by signal 9), did not time out, after 58.2 s",
        "  report native-report.json: missing",
        "  cli_log cli.log: empty",
        "Ran on: example-microvm, Cayu 9.9.0",
    ]
    # The JSON answer is Cloud's receipt as it came, with the same exit status.
    code, shown, _ = _eval(capsys, "runs", "show", "--application", _AGENT, "evl_1")
    assert code == 2, shown
    assert shown["ok"] is True
    assert shown["result"]["receipt"] == _KILLED_RECEIPT


_PARTIAL_RECEIPT = _runner_receipt(
    _runner_result(1, 0), _runner_result(2, -15, timed_out=True), requested=2, elapsed=9_000
)
_SCORED_NOTHING_RECEIPT = {
    **_RECEIPT,
    "case_facts": [],
    "metrics": {},
    "execution": {"infrastructure_attempt_count": 2, "scientific_trial_count": 0},
    "trials_finished": 2,
    "trials_requested": 2,
}


@pytest.mark.parametrize(
    ("status", "receipt", "exit_status"),
    [
        # Still going: nothing to judge yet.
        ("running", _KILLED_RECEIPT, 0),
        ("cancelling", _KILLED_RECEIPT, 0),
        # Completed with a result, from every trial or from some of them.
        ("completed", _RECEIPT, 0),
        ("completed", _runner_receipt(_runner_result(1, 0), requested=1, elapsed=9_000), 0),
        ("completed", _PARTIAL_RECEIPT, 0),
        ("completed", _INCOMPLETE_RECEIPT, 0),
        # Ended without a result, as `eval run` exits for a failed or cancelled run.
        ("completed", _KILLED_RECEIPT, 2),
        ("completed", _SCORED_NOTHING_RECEIPT, 2),
        ("failed", _RECEIPT, 2),
        ("cancelled", _RECEIPT, 2),
    ],
)
def test_runs_show_exits_2_once_a_run_ended_without_a_result_in_either_format(
    tmp_path: Path,
    cloud: _EvaluationsCloud,
    capsys: pytest.CaptureFixture[str],
    status: str,
    receipt: dict[str, Any],
    exit_status: int,
) -> None:
    cloud.receipt = receipt
    # Cloud's fake never moves the run on by itself here.
    cloud.polls = 1_000
    assert _eval(capsys, *_run(tmp_path, "--no-wait"))[0] == 0
    cloud.evaluations["evl_1"]["status"] = status
    show = ("runs", "show", "--application", _AGENT, "evl_1")
    assert main(["cloud", "eval", *show]) == exit_status
    assert capsys.readouterr().out.startswith(f"Evaluation evl_1: {status}")
    code, shown, _ = _eval(capsys, *show)
    assert code == exit_status, shown
    assert shown["ok"] is True
    assert shown["result"]["run"]["status"] == status
    if status in {"completed", "failed", "cancelled"}:
        assert shown["result"]["receipt"] == receipt
    else:
        assert shown["result"]["receipt"] is None


def test_a_timed_out_runner_is_named_beside_the_trials_that_produced_a_result() -> None:
    receipt = _runner_receipt(
        _runner_result(1, 0),
        _runner_result(2, -15, timed_out=True),
        requested=2,
        elapsed=3_725_000,
    )
    assert render_isolated_run(_shown(receipt)).splitlines() == [
        "Evaluation evl_1: completed",
        "Cases: none",
        "Trials: 1 of 2 produced a result (2 started, 1 h 2 min in all)",
        "Trial 2: runner exited -15 (ended by signal 15), timed out",
        "Ran on: example-microvm, Cayu 9.9.0",
    ]


def test_a_runner_that_exited_0_without_its_report_produced_no_result() -> None:
    receipt = _runner_receipt(
        _runner_result(
            1,
            0,
            outputs=[
                {"kind": "report", "path": "native-report.json", "state": "missing", "bytes": 0},
                {"kind": "cli_log", "path": "cli.log", "state": "stored", "bytes": 120},
            ],
        ),
        requested=1,
        elapsed=4_000,
    )
    assert render_isolated_run(_shown(receipt)).splitlines() == [
        "Evaluation evl_1: completed, no trial produced a result",
        "Cases: none",
        "Trials: 0 of 1 produced a result (1 started)",
        "Trial 1: runner exited 0, did not time out, after 4.0 s",
        "  report native-report.json: missing",
        "Ran on: example-microvm, Cayu 9.9.0",
    ]


def test_a_successful_run_adds_only_where_it_ran() -> None:
    receipt = _runner_receipt(
        _runner_result(1, 0), _runner_result(2, 0), requested=2, elapsed=9_000
    )
    assert render_isolated_run(_shown(receipt)).splitlines() == [
        "Evaluation evl_1: completed",
        "Cases: none",
        "Ran on: example-microvm, Cayu 9.9.0",
    ]
    scored = {
        **_RECEIPT,
        "execution": {"elapsed_milliseconds": 9_000, "scientific_trial_count": 4},
        "provider": "example-microvm",
        "trials_finished": 2,
        "trials_requested": 2,
    }
    assert render_isolated_run(_shown(scored)).splitlines() == [
        "Evaluation evl_1: completed",
        "Cases: 1 pass, 1 unstable (accuracy 0.5)",
        "Ran on: example-microvm",
    ]


def test_a_scored_run_whose_trials_all_failed_says_so_with_clouds_error_codes() -> None:
    receipt = {
        **_RECEIPT,
        "case_facts": [],
        "metrics": {},
        "diagnostics": {
            "trial_errors": [
                {"code": "subject_run_failed", "trial": 1},
                {"code": "trial_interrupted", "trial": 2},
            ]
        },
        "execution": {"infrastructure_attempt_count": 2, "scientific_trial_count": 0},
        "trials_finished": 1,
        "trials_requested": 2,
    }
    assert render_isolated_run(_shown(receipt)).splitlines() == [
        "Evaluation evl_1: completed, no trial produced a result",
        "Cases: none",
        "Trials: 0 of 2 produced a result (2 started)",
        "Trial 1: error subject_run_failed",
        "Trial 2: error trial_interrupted",
    ]


def test_the_run_time_is_one_runners_only_when_one_trial_started() -> None:
    receipt = {
        **_KILLED_RECEIPT,
        "diagnostics": {"trial_errors": [{"code": "trial_interrupted", "trial": 2}]},
        "execution": {**_KILLED_RECEIPT["execution"], "infrastructure_attempt_count": 2},
        "trials_requested": 2,
    }
    assert render_isolated_run(_shown(receipt)).splitlines()[2:5] == [
        "Trials: 0 of 2 produced a result (2 started, 58.2 s in all)",
        "Trial 1: runner exited -9 (ended by signal 9), did not time out",
        "  report native-report.json: missing",
    ]


@pytest.mark.parametrize(
    "fields",
    [
        {"runner_results": [{}], "execution": None, "provider": None},
        {"runner_results": "none", "execution": [], "diagnostics": {"trial_errors": "x"}},
        {
            "runner_results": [
                None,
                {
                    "trial": True,
                    "exit_code": "-9",
                    "timed_out": "no",
                    "outputs": [None, {"state": "missing"}, {"bytes": False}],
                    "runtime": {"cayu_version": 9},
                },
            ],
            "trials_requested": "1",
            "diagnostics": {"trial_errors": [None, {"trial": -1}, {"trial": 3, "code": 7}]},
            "provider": "\x1b[2Jcleared",
        },
    ],
)
def test_older_or_unexpected_runner_fields_never_break_the_output(fields: dict[str, Any]) -> None:
    out = render_isolated_run(_shown({**_RECEIPT, **fields}))
    assert out.startswith("Evaluation evl_1: completed\nCases: 1 pass, 1 unstable")
    assert "\x1b" not in out


def test_a_cloud_without_isolated_corpus_runs_says_to_run_live(
    tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    from cayu.cli._cloud_api import CloudApiError

    original = cloud.request

    def refusing(method: str, path: str, **options: Any) -> dict[str, Any]:
        if method == "POST" and path.endswith("/evaluations"):
            raise CloudApiError(
                "api_request_rejected",
                "Cayu Cloud API returned HTTP 422.",
                status_code=422,
                code="suite_kind_unsupported",
            )
        return original(method, path, **options)

    monkeypatch.setattr(cloud, "request", refusing)
    code, answer, _ = _eval(capsys, *_run(tmp_path))
    assert code == 2, answer
    assert answer["error"]["category"] == "isolated_runs_unavailable"
    assert "--on live" in answer["error"]["message"]

    code, answer, _ = _eval(capsys, "run", "--application", _AGENT, "--target", "evals:run")
    assert code == 2 and answer["error"]["category"] == "isolated_runs_unavailable"
    assert "--on live" not in answer["error"]["message"]


def test_the_api_client_keeps_the_refusals_eval_run_explains() -> None:
    import httpx

    from cayu.cli._cloud_api import _rejection

    for status, code in (
        (422, "suite_kind_unsupported"),
        (503, "evaluations_unavailable"),
        (409, "database_unsupported"),
    ):
        response = httpx.Response(status, json={"detail": {"code": code, "message": "refused"}})
        assert _rejection(response).code == code


def test_a_read_cloud_cant_answer_for_a_while_is_read_again(
    tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    from cayu.cli._cloud_api import CloudApiError

    original = cloud.request
    failures = iter([True, True])

    def flaky(method: str, path: str, **options: Any) -> dict[str, Any]:
        if method == "GET" and path.endswith("/evaluations/evl_1") and next(failures, False):
            raise CloudApiError(
                "api_unavailable", "Cayu Cloud API returned HTTP 502.", status_code=502
            )
        return original(method, path, **options)

    monkeypatch.setattr(cloud, "request", flaky)
    code, answer, progress = _eval(capsys, *_run(tmp_path))
    assert code == 0, answer
    assert answer["result"]["run"]["status"] == "completed"
    assert progress.count("goes on in Cayu Cloud; reading it again") == 1


def test_a_read_cloud_refuses_names_the_evaluation_that_goes_on(
    tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    from cayu.cli._cloud_api import CloudApiError

    original = cloud.request

    def refusing(method: str, path: str, **options: Any) -> dict[str, Any]:
        if method == "GET" and path.endswith("/evaluations/evl_1"):
            raise CloudApiError(
                "api_request_rejected", "Cayu Cloud API returned HTTP 403.", status_code=403
            )
        return original(method, path, **options)

    monkeypatch.setattr(cloud, "request", refusing)
    code, answer, _ = _eval(capsys, *_run(tmp_path))
    assert code != 0
    assert "evl_1" in answer["error"]["message"]
    assert "runs show" in answer["error"]["message"]


def test_a_status_filter_reads_further_pages_until_it_has_enough(
    tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    pages = {
        None: {"items": [{"id": "evl_3", "status": "completed"}], "next_cursor": "c1"},
        "c1": {"items": [{"id": "evl_2", "status": "completed"}], "next_cursor": "c2"},
        "c2": {"items": [{"id": "evl_1", "status": "failed"}], "next_cursor": None},
    }
    original = cloud.request
    queries: list[dict[str, str]] = []

    def paged(method: str, path: str, **options: Any) -> dict[str, Any]:
        if method == "GET" and path.endswith("/evaluations"):
            query = options.get("query") or {}
            queries.append(dict(query))
            return pages[query.get("cursor")]
        return original(method, path, **options)

    monkeypatch.setattr(cloud, "request", paged)
    code, listed, _ = _eval(
        capsys, "runs", "list", "--application", _AGENT, "--status", "failed", "--limit", "1"
    )
    assert code == 0, listed
    assert [item["id"] for item in listed["result"]["items"]] == ["evl_1"]
    assert listed["result"]["has_more"] is False
    assert [query.get("cursor") for query in queries] == [None, "c1", "c2"]


def _mission_runs(cloud: _EvaluationsCloud, monkeypatch: pytest.MonkeyPatch) -> list[dict]:
    """A Release's evaluations: two a mission submitted (with a runner) and a corpus run.
    Returns the list queries Cloud got."""

    from cayu.cli._cloud_api import CloudApiError

    arena = {"kind": "arena", "invocation_sha256": "0" * 64}
    items = [
        {"id": "evl_running", "status": "running", "trials": 1, "trials_finished": 0},
        {"id": "evl_killed", "status": "completed", "trials": 2, "trials_finished": 2},
        {"id": "evl_unread", "status": "completed", "trials": 1, "trials_finished": 1},
        {"id": "evl_passed", "status": "completed", "trials": 1, "trials_finished": 1},
        {"id": "evl_corpus", "status": "completed", "trials": 1, "trials_finished": 1},
    ]
    for item in items[:4]:
        item["runner"] = arena
    receipts = {
        "evl_killed": [
            {"trial": 0, "exit_code": -9, "timed_out": False, "outputs": []},
            {"trial": 1, "exit_code": 0, "timed_out": True, "outputs": []},
        ],
        "evl_passed": [{"trial": 0, "exit_code": 0, "timed_out": False, "outputs": []}],
    }
    queries: list[dict] = []
    original = cloud.request

    def listed(method: str, path: str, **options: Any) -> dict[str, Any]:
        if "/evaluations" not in path:
            return original(method, path, **options)
        assert method == "GET", path
        if path.endswith("/evaluations"):
            queries.append(dict(options.get("query") or {}))
            return {"items": items, "next_cursor": None}
        evaluation_id = path.removesuffix("/receipt").rpartition("/")[2]
        assert path.endswith("/receipt") and evaluation_id != "evl_running", path
        if evaluation_id == "evl_unread":
            raise CloudApiError("api_error", "Cayu Cloud API returned HTTP 404.", status_code=404)
        return {"status": "completed", "runner_results": receipts.get(evaluation_id, [])}

    monkeypatch.setattr(cloud, "request", listed)
    return queries


def test_runs_list_shows_trials_and_a_missions_runner_exits_of_one_release(
    cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    queries = _mission_runs(cloud, monkeypatch)

    code, listed, _ = _eval(
        capsys, "runs", "list", "--application", _AGENT, "--release", "dep_example"
    )

    assert code == 0, listed
    # Cloud's own page size: the CLI asks for none.
    assert queries == [{"release_id": "dep_example"}]
    shown = {
        item["id"]: (
            item["trials_finished"],
            item["trials"],
            item["runner_kind"],
            item["runner_results"],
        )
        for item in listed["result"]["items"]
    }
    assert shown == {
        "evl_running": (0, 1, "arena", None),
        "evl_killed": (
            2,
            2,
            "arena",
            [
                {"trial": 0, "exit_code": -9, "timed_out": False},
                {"trial": 1, "exit_code": 0, "timed_out": True},
            ],
        ),
        "evl_unread": (1, 1, "arena", None),
        "evl_passed": (1, 1, "arena", [{"trial": 0, "exit_code": 0, "timed_out": False}]),
        "evl_corpus": (1, 1, None, None),
    }

    assert main(["cloud", "eval", "runs", "list", "--application", _AGENT]) == 0
    rows = {
        line.split()[0]: " ".join(line.split()[1:]) for line in capsys.readouterr().out.splitlines()
    }
    assert rows["RUN"].startswith("STATUS TRIALS RUNNER SUITE")
    assert rows["evl_running"].startswith("running 0/1 arena -")
    assert rows["evl_killed"].startswith("completed 2/2 arena: exit -9 (2 of 2 failed)")
    assert rows["evl_unread"].startswith("completed 1/1 arena: receipt unread")
    assert rows["evl_passed"].startswith("completed 1/1 arena: exit 0")
    assert rows["evl_corpus"].startswith("completed 1/1 - -")


def test_runs_list_release_is_isolated_only(
    cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    code, refused, _ = _eval(
        capsys, "runs", "list", "--application", _AGENT, "--on", "live", "--release", "dep_x"
    )
    assert code == 2 and "--release" in refused["error"]["message"]
    assert not [request for request in cloud.requests if "/evaluations" in request]


def test_a_run_without_parallel_trials_sends_none_and_says_so_when_asked(
    tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _eval(capsys, *_run(tmp_path, "--no-wait"))[0] == 0
    assert "max_parallel_trials" not in cloud.submitted[-1]
    code, _, progress = _eval(
        capsys, *_run(tmp_path, "--trials", "4", "--max-parallel-trials", "3", "--no-wait")
    )
    assert code == 0
    assert "Up to 3 allocations run at once" in progress


def test_a_run_cost_cap_reaches_the_request_its_bound_and_its_continuation(
    tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    code, answer, progress = _eval(capsys, *_run(tmp_path, "--max-run-cost", "2.50", "--no-wait"))
    assert code == 0, answer
    (body,) = cloud.submitted
    assert body["max_run_cost"] == {"amount": "2.50", "currency": "USD"}
    assert "at most 2.50 USD on model calls" in progress
    again = shlex.split(answer["result"]["commands"]["continue"])
    assert again[again.index("--max-run-cost") + 1] == "2.50"
    # Without it, nothing is capped and the request says nothing of it.
    assert _eval(capsys, *_run(tmp_path, "--no-wait"))[0] == 0
    assert "max_run_cost" not in cloud.submitted[-1]


def test_a_run_cost_cap_outside_clouds_bounds_is_refused_before_any_request(
    tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    for amount in ("0", "-1", "nan", "five"):
        code, answer, _ = _eval(capsys, *_run(tmp_path, "--max-run-cost", amount))
        assert code == 2, (amount, answer)
        assert "--max-run-cost" in answer["error"]["message"]
    assert cloud.requests == []


def test_a_cloud_that_cant_hold_a_cap_says_to_run_without_it(
    tmp_path: Path, cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str], monkeypatch
) -> None:
    original = cloud.request

    def refusing(method: str, path: str, **options: Any) -> dict[str, Any]:
        from cayu.cli._cloud_api import CloudApiError

        if method == "POST" and path.endswith("/evaluations"):
            raise CloudApiError(
                "api_request_rejected",
                "Cayu Cloud API returned HTTP 409.",
                status_code=409,
                code="run_cost_unsupported",
            )
        return original(method, path, **options)

    monkeypatch.setattr(cloud, "request", refusing)
    code, answer, _ = _eval(capsys, *_run(tmp_path, "--max-run-cost", "1"))
    assert code != 0
    assert answer["error"]["category"] == "run_cost_unsupported"
    assert "without --max-run-cost" in answer["error"]["message"]


_ENVIRONMENT = {
    "default_eval_target": "evals.agent:build_eval",
    "seed": {"target": "evals.seed:load_demo_book", "timeout_seconds": 120},
    "seed_problem": None,
    "fixtures": ["demo-data/"],
    "database": "postgres",
    "databases_available": True,
    "eval_only_variables": [
        {"name": "BROKER_KEY", "secret": True},
        {"name": "STUB_URL", "secret": False},
    ],
    "brokered_credentials": ["OPENAI_API_KEY"],
    "limits": {"max_trials": 10, "max_parallel_trials": 4, "max_concurrency": 64},
}


def test_environment_show_says_what_an_isolated_run_would_get(
    cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    cloud.catalog["environment"] = _ENVIRONMENT
    code, answer, _ = _eval(
        capsys, "environment", "show", "--application", _AGENT, "--release", "dep_candidate"
    )

    assert code == 0, answer
    assert answer["operation"] == "eval.environment.show"
    assert answer["result"]["environment"] == _ENVIRONMENT
    assert cloud.catalog_queries == [{"release_id": "dep_candidate"}]
    # Text names the variables, never a value, and says what each trial gets.
    assert main(["cloud", "eval", "environment", "show", "--application", _AGENT]) == 0
    text = capsys.readouterr().out
    assert cloud.catalog_queries[-1] == {}
    assert "Seed: evals.seed:load_demo_book, up to 120s" in text
    assert "Eval-only variables: BROKER_KEY (secret), STUB_URL" in text
    assert "Model keys brokered to trials: OPENAI_API_KEY" in text
    assert "its own PostgreSQL database for each allocation" in text
    assert not [item for item in cloud.requests if "/service" in item]


def test_environment_show_on_a_cloud_that_doesnt_describe_it_yet(
    cloud: _EvaluationsCloud, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["cloud", "eval", "environment", "show", "--application", _AGENT]) == 0
    text = capsys.readouterr().out
    assert "doesn't describe its eval environments yet" in text
    assert "evals.agent:build_eval" in text

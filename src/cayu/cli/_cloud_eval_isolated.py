"""`cayu cloud eval run --on isolated`: run a Release's evaluation or a corpus suite.

An isolated run never touches the deployed Agent. Cloud runs each trial in its own allocation
of one of the Agent's Releases (its selected Release unless `--release` names another), with
the Release's own code and migrations, no live secret, and, where the install gives one, a
database of its own that is dropped when the trial or run ends. Nothing it does lands in the
live Agent's sessions, tasks, inbox, knowledge or usage.

The command checks any supplied corpus locally, states the run's bound and submits one
evaluation under an idempotency key (`--operation-id`, or a fresh one it prints
in a continuation command: the same key and request answer with the evaluation it already
started), waits for it to finish and reads its receipt. `runs list|show|cancel` read and cancel
these evaluations by id; ids starting with `evl_` are Cloud's, others the Agent's own runs.
"""

from __future__ import annotations

import argparse
import json
import secrets
import shlex
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING, Any
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiError
from cayu.cli._cloud_compass import _invalid_here
from cayu.cli._output import note, refuse_database_output, terminal_safe

if TYPE_CHECKING:
    from cayu.cli._cloud_api import CloudApiClient
    from cayu.evals.corpus import EvalCorpusDocument, EvalCorpusSuiteInspectionV1

SCHEMA_VERSION = 1
EVALUATION_PREFIX = "evl_"
TERMINAL = frozenset({"completed", "failed", "cancelled"})
# `runs show`'s exit status for an evaluation that ended without a result: what `eval run`
# exits with for a failed or cancelled one (its eval_run_failed and eval_run_cancelled
# refusals, which exit as every `cayu cloud` refusal does).
NO_RESULT_EXIT = 2
# A Cayu Cloud whose evaluation service predates corpus suites, or that runs none, refuses one so.
_NOT_OFFERED = frozenset({"suite_kind_unsupported", "evaluations_unavailable"})
# A read that may succeed later: Cloud's API was out of reach, deploying or overloaded.
_TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})


def is_isolated_run(run_id: str) -> bool:
    return run_id.startswith(EVALUATION_PREFIX)


def run_isolated(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: str,
    corpus: EvalCorpusDocument | None,
    suite: EvalCorpusSuiteInspectionV1 | None,
    recovery_arguments: Sequence[str],
    sleep: Callable[[float], None],
    monotonic: Callable[[], float],
    error: Callable[..., Exception],
) -> dict[str, Any]:
    """Submit the suite as one evaluation of the Agent's Release, wait for it and read its
    receipt. ``error(category, message, details=...)`` makes the command's refusals."""

    release_id = arguments.release or _selected_release(client, application_id, error=error)
    operation_id = arguments.operation_id or f"cayu-cli-eval-{secrets.token_hex(16)}"
    suite_request: dict[str, Any] = {}
    if corpus is not None:
        assert suite is not None
        suite_request.update(corpus=corpus.model_dump(mode="json"), suite_id=suite.id)
    if arguments.target is not None:
        suite_request["eval_target"] = arguments.target
    body: dict[str, Any] = {
        "release_id": release_id,
        "suite": suite_request,
        "trials": arguments.trials,
        "purpose": "development",
        "idempotency_key": operation_id,
        "max_concurrency": arguments.max_concurrency,
    }
    if arguments.max_parallel_trials is not None:
        body["max_parallel_trials"] = arguments.max_parallel_trials
    if arguments.max_run_cost is not None:
        body["max_run_cost"] = {"amount": arguments.max_run_cost, "currency": "USD"}
    environment = {
        name: value
        for name, value in (("database", arguments.database), ("isolation", arguments.isolation))
        if value is not None
    }
    if environment:
        body["environment"] = environment
    bound: dict[str, Any] = {
        "release_id": release_id,
        "allocations": arguments.trials,
        # A run sharing one database runs its allocations one at a time, whatever it asks.
        "parallel_allocations": 1
        if arguments.isolation == "run"
        else min(arguments.max_parallel_trials or 1, arguments.trials),
        "max_concurrency": arguments.max_concurrency,
        "environment": environment or None,
        "max_run_cost": arguments.max_run_cost,
    }
    if suite is None:
        bound["eval_target"] = arguments.target
    else:
        bound.update(
            suite_id=suite.id,
            cases=suite.case_count,
            trials_per_case=suite.trials,
            total_trials=suite.case_count * suite.trials * arguments.trials,
            timeout_seconds_per_trial=suite.timeout_seconds,
        )
    note(_bound_text(bound))
    commands = _continuation(
        arguments,
        application_id=application_id,
        release_id=release_id,
        operation_id=operation_id,
        recovery_arguments=recovery_arguments,
    )
    note(
        f"Starting the evaluation with operation ID {operation_id}. If this command stops before "
        f"it names the evaluation, `{commands['continue']}` starts nothing new and continues."
    )
    try:
        evaluation = client.request(
            "POST", f"/v1/applications/{quote(application_id, safe='')}/evaluations", payload=body
        )
    except CloudApiError as exc:
        if exc.code in _NOT_OFFERED:
            raise error(
                "isolated_runs_unavailable",
                f"This Cayu Cloud can't run this isolated evaluation ({exc.code})."
                if corpus is None
                else "This Cayu Cloud doesn't run corpus suites in an isolated environment yet "
                f"({exc.code}); run the suite on the live Agent with --on live.",
                details={"code": exc.code},
            ) from None
        if exc.code == "run_cost_unsupported":
            raise error(
                "run_cost_unsupported",
                "This Cayu Cloud can't hold an isolated run to --max-run-cost: its trials don't "
                "call a Gateway of its own. Run it without --max-run-cost.",
                details={"code": exc.code},
            ) from None
        if exc.code == "database_unsupported":
            raise error(
                "database_unsupported",
                "This Cayu Cloud gives eval environments no database of their own; run without "
                "--database postgres, or with --database none.",
                details={"code": exc.code},
            ) from None
        raise _invalid_here(exc) or exc from None
    evaluation_id = _evaluation_id(evaluation, error=error)
    commands |= run_commands(application_id, evaluation_id, recovery_arguments)
    result: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "application_id": application_id,
        "on": "isolated",
        "operation_id": operation_id,
        "corpus_revision": corpus.revision if corpus is not None else None,
        "bound": bound,
        "run": evaluation,
        "summary": None,
        "receipt": None,
        "output": None,
        "commands": commands,
    }
    if arguments.no_wait:
        return {"operation": "eval.run", "result": result}
    try:
        evaluation = _wait(
            client,
            application_id,
            evaluation,
            wait_seconds=arguments.wait_seconds,
            poll_seconds=arguments.poll_seconds,
            sleep=sleep,
            monotonic=monotonic,
        )
    except CloudApiError as exc:
        # The evaluation goes on in Cloud whatever this read did; name it.
        raise error(
            exc.category,
            f"{exc} Evaluation {evaluation_id} goes on in Cayu Cloud; `{commands['show']}` "
            "shows it.",
            details={"run_id": evaluation_id, "commands": commands},
        ) from None
    result["run"] = evaluation
    if evaluation.get("status") not in TERMINAL:
        raise error(
            "eval_run_still_running",
            f"Evaluation {evaluation_id} hasn't finished; `{commands['show']}` shows its progress.",
            details={"run_id": evaluation_id, "commands": commands},
        )
    if evaluation["status"] != "completed":
        failure = evaluation.get("failure") or {}
        raise error(
            "eval_run_failed" if evaluation["status"] == "failed" else "eval_run_cancelled",
            f"Evaluation {evaluation_id} {evaluation['status']}"
            + (
                f" ({failure.get('code')}): {failure.get('message')}"
                if isinstance(failure, dict) and failure.get("code")
                else "."
            ),
            details={"run_id": evaluation_id, "failure": failure or None, "commands": commands},
        )
    receipt = client.request("GET", _evaluation_path(application_id, evaluation_id) + "/receipt")
    result["receipt"] = receipt
    result["summary"] = receipt_summary(receipt)
    if arguments.output is not None:
        refuse_database_output(arguments.output)
        Path(arguments.output).write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        result["output"] = str(arguments.output)
    return {"operation": "eval.run", "result": result}


def list_isolated(
    client: CloudApiClient,
    application_id: str,
    *,
    limit: int,
    status: str | None,
    release_id: str | None = None,
) -> dict[str, Any]:
    """The Agent's newest ``limit`` evaluations, of ``status`` when given, in the shape `runs
    list` prints. Cloud filters by nothing but Release, so a status filter reads further pages
    until it has ``limit`` runs or the list ends.
    ``release_id`` is that Release filter. A finished run with a runner (a Compound mission's)
    gets its runner results from its receipt: its status says only that each trial ended.
    Each page is the size Cloud gives when none is asked for."""

    path = f"/v1/applications/{quote(application_id, safe='')}/evaluations"
    items: list[dict[str, Any]] = []
    cursor: str | None = None
    # A cursor seen before means the list doesn't advance; a valid list is read to its end.
    seen: set[str] = set()
    while True:
        query: dict[str, str] = {}
        if cursor is not None:
            query["cursor"] = cursor
        if release_id is not None:
            query["release_id"] = release_id
        page = client.request("GET", path, query=query or None)
        for item in page.get("items") or []:
            if isinstance(item, dict) and (status is None or item.get("status") == status):
                items.append(item)
        next_cursor = page.get("next_cursor")
        cursor = next_cursor if isinstance(next_cursor, str) and next_cursor else None
        if cursor is None or len(items) >= limit:
            break
        if cursor in seen:
            raise CloudApiError("api_response_invalid", "Cloud's evaluations repeat a cursor.")
        seen.add(cursor)
    return {
        "on": "isolated",
        "items": [_listed(client, application_id, item) for item in items[:limit]],
        "has_more": len(items) > limit or cursor is not None,
    }


def show_isolated(client: CloudApiClient, application_id: str, run_id: str) -> dict[str, Any]:
    evaluation = client.request("GET", _evaluation_path(application_id, run_id))
    receipt = None
    if evaluation.get("status") in TERMINAL:
        receipt = client.request("GET", _evaluation_path(application_id, run_id) + "/receipt")
    return {
        "on": "isolated",
        "run": evaluation,
        "summary": None if receipt is None else receipt_summary(receipt),
        "receipt": receipt,
    }


def shown_exit_status(shown: Mapping[str, Any]) -> int:
    """What `runs show` exits with for an evaluation: 0 while it runs and once it has a result;
    ``NO_RESULT_EXIT`` once it has ended without one (failed, cancelled, or completed with no
    trial that produced a result), whatever the output format."""

    status = shown["run"].get("status")
    if status in {"failed", "cancelled"}:
        return NO_RESULT_EXIT
    if status == "completed" and _trial_lines(shown.get("receipt"))[0]:
        return NO_RESULT_EXIT
    return 0


def cancel_isolated(client: CloudApiClient, application_id: str, run_id: str) -> dict[str, Any]:
    return {
        "on": "isolated",
        "run": client.request("POST", _evaluation_path(application_id, run_id) + "/cancel"),
    }


def receipt_summary(receipt: Mapping[str, Any]) -> dict[str, Any]:
    """What a receipt says of the run: its cases' outcomes and its accuracy, never content."""

    outcomes: dict[str, int] = {}
    for fact in receipt.get("case_facts") or []:
        if isinstance(fact, dict) and isinstance(fact.get("outcome"), str):
            outcomes[fact["outcome"]] = outcomes.get(fact["outcome"], 0) + 1
    metrics = receipt.get("metrics")
    if not isinstance(metrics, dict):
        metrics = {}
    return {
        "status": receipt.get("status"),
        "accuracy": metrics.get("accuracy"),
        "cases": outcomes,
        "fingerprint": receipt.get("fingerprint"),
    }


def run_commands(
    application_id: str, run_id: str, recovery_arguments: Sequence[str]
) -> dict[str, str]:
    prefix = ["cayu", "cloud", *recovery_arguments, "eval", "runs"]
    suffix = ["--application", application_id, run_id]
    return {action: shlex.join([*prefix, action, *suffix]) for action in ("show", "cancel")}


def render_isolated_run(result: Mapping[str, Any]) -> str:
    run = result["run"]
    lines = [f"Evaluation {_text(run.get('id'))}: {_text(run.get('status'))}"]
    summary = result.get("summary")
    if summary is not None:
        cases = summary["cases"]
        accuracy = summary.get("accuracy")
        # A completed evaluation says only that every trial produced a result.
        if cases.get("incomplete"):
            lines[0] += f", {cases['incomplete']} of {sum(cases.values())} cases incomplete"
        lines.append(
            "Cases: "
            + (
                ", ".join(f"{count} {outcome}" for outcome, count in sorted(cases.items()))
                or "none"
            )
            + ("" if accuracy is None else f" (accuracy {accuracy:g})")
        )
        lines += _incomplete_lines(result.get("receipt"))
        produced_nothing, trial_lines = _trial_lines(result.get("receipt"))
        if produced_nothing:
            lines[0] += ", no trial produced a result"
        lines += trial_lines
    spend = _spend_line(run.get("spend"))
    if spend is not None:
        lines.append(spend)
    databases = (run.get("environment") or {}).get("databases") or []
    if databases:
        states = ", ".join(sorted({str(item.get("state")) for item in databases}))
        lines.append(f"Eval databases: {len(databases)} ({states})")
    if result.get("output") is not None:
        lines.append(f"Receipt: {_text(result['output'])}")
    elif summary is None:
        lines.append(f"Progress: {result['commands']['show']}")
    return "\n".join(lines)


def _incomplete_lines(receipt: Any) -> list[str]:
    """Each case with incomplete trials and why, one line per reason Cloud's receipt gives (a
    receipt from a Cloud that names none adds nothing)."""

    facts = receipt.get("case_facts") if isinstance(receipt, dict) else None
    lines: list[str] = []
    for fact in facts if isinstance(facts, list) else []:
        reasons = fact.get("incomplete_reasons") if isinstance(fact, dict) else None
        if not isinstance(reasons, list):
            continue
        texts = [_reason_text(reason) for reason in reasons if isinstance(reason, dict)]
        if not texts:
            continue
        incomplete, trials = fact.get("incomplete_count"), fact.get("scientific_trial_count")
        lines.append(
            f"Case {_text(fact.get('case_id'))}: "
            + (
                f"{incomplete} of {count(trials, 'trial')} incomplete"
                if _is_count(incomplete) and _is_count(trials)
                else "incomplete"
            )
        )
        lines += [f"  {text}" for text in texts]
    return lines


def _trial_lines(receipt: Any) -> tuple[bool, list[str]]:
    """Whether no trial produced a result, and lines saying how the trials ended: how many of
    those requested produced one, each runner that failed or left an output missing or empty,
    each trial Cloud records an error for, and where the trials ran. Only what the receipt
    holds is said: a receipt from a Cloud that records none of it adds nothing."""

    if not isinstance(receipt, dict):
        return False, []
    execution = receipt.get("execution")
    if not isinstance(execution, dict):
        execution = {}
    requested = receipt.get("trials_requested")
    started = execution.get("infrastructure_attempt_count")
    elapsed = execution.get("elapsed_milliseconds")
    listed = receipt.get("runner_results")
    results = (
        [item for item in listed if isinstance(item, dict)] if isinstance(listed, list) else None
    )
    # The evaluation's run time is its one trial's when only one started and finished.
    one_trial = (
        _is_count(started)
        and started == 1
        and receipt.get("trials_finished") == 1
        and results is not None
        and len(results) == 1
    )
    lines: list[str] = []
    produced: int | None = None
    if results is not None:
        # A runner's receipt: Cloud scores no case, so a trial produced a result when its
        # runner exited 0 in time and left its report.
        produced = 0
        for result in results:
            failed = _runner_failed(result)
            gaps = _output_gaps(result.get("outputs"))
            if not failed and not any(kind == "report" for kind, _ in gaps):
                produced += 1
            if failed or gaps:
                lines.append(_runner_text(result, elapsed if one_trial else None))
                lines += [f"  {text}" for _, text in gaps]
    elif _is_count(scientific := execution.get("scientific_trial_count")) and scientific == 0:
        produced = 0
    shown = {result.get("trial") for result in results or []}
    errors = receipt.get("diagnostics")
    errors = errors.get("trial_errors") if isinstance(errors, dict) else None
    for error in errors if isinstance(errors, list) else []:
        if (
            isinstance(error, dict)
            and _is_count(error.get("trial"))
            and error["trial"] not in shown
        ):
            code = error.get("code")
            text = f"Trial {error['trial']}: error"
            lines.append(text + (f" {_text(code)}" if isinstance(code, str) and code else ""))
    short = _is_count(requested) and produced is not None and produced < requested
    if produced is not None and (lines or produced == 0 or short):
        line = f"Trials: {produced}" + (f" of {requested}" if _is_count(requested) else "")
        line += " produced a result"
        notes = [f"{started} started"] if _is_count(started) else []
        if (duration := _duration(elapsed)) is not None and not one_trial:
            notes.append(f"{duration} in all")
        lines.insert(0, line + (f" ({', '.join(notes)})" if notes else ""))
    versions = sorted(
        {
            runtime["cayu_version"]
            for result in results or []
            if isinstance(runtime := result.get("runtime"), dict)
            and isinstance(runtime.get("cayu_version"), str)
            and runtime["cayu_version"]
        }
    )
    provider = receipt.get("provider")
    ran_on = ([provider] if isinstance(provider, str) and provider else []) + [
        f"Cayu {version}" for version in versions
    ]
    if ran_on:
        lines.append("Ran on: " + _text(", ".join(ran_on)))
    return produced == 0 and requested != 0, lines


def _runner_failed(result: Mapping[str, Any]) -> bool:
    code = result.get("exit_code")
    return (type(code) is int and code != 0) or result.get("timed_out") is True


def _runner_text(result: Mapping[str, Any], elapsed: object) -> str:
    """``Trial 1: runner exited -9 (ended by signal 9), did not time out, after 61.2 s``."""

    trial, code, timed_out = result.get("trial"), result.get("exit_code"), result.get("timed_out")
    parts = []
    if type(code) is int:
        # A negative code is the runner's process ended by that signal, as POSIX reports it.
        parts.append(f"runner exited {code}" + (f" (ended by signal {-code})" if code < 0 else ""))
    if timed_out is True:
        parts.append("timed out")
    elif timed_out is False:
        parts.append("did not time out")
    if (duration := _duration(elapsed)) is not None:
        parts.append(f"after {duration}")
    label = f"Trial {trial}" if _is_count(trial) else "A trial"
    return f"{label}: " + (", ".join(parts) or "runner")


def _output_gaps(outputs: Any) -> list[tuple[object, str]]:
    """Each output a runner left missing or empty, with its kind: ``report native-report.json:
    missing``, ``cli_log cli.log: empty``."""

    gaps: list[tuple[object, str]] = []
    for output in outputs if isinstance(outputs, list) else []:
        if not isinstance(output, dict):
            continue
        if output.get("state") == "missing":
            gap = "missing"
        elif output.get("bytes") == 0 and type(output.get("bytes")) is int:
            gap = "empty"
        else:
            continue
        kind, path = output.get("kind"), output.get("path")
        name = " ".join(_text(value) for value in (kind, path) if isinstance(value, str) and value)
        gaps.append((kind, f"{name or 'output'}: {gap}"))
    return gaps


def _duration(milliseconds: object) -> str | None:
    if type(milliseconds) is not int or milliseconds < 0:
        return None
    seconds = milliseconds / 1000
    if seconds < 60:
        return f"{seconds:.1f} s"
    minutes, seconds = divmod(int(seconds), 60)
    if minutes < 60:
        return f"{minutes} min {seconds} s"
    return f"{minutes // 60} h {minutes % 60} min"


def _reason_text(reason: Mapping[str, Any]) -> str:
    """``error, provider_failure, session_failed: example 503 overloaded: ModelProviderError``,
    then the message and ``(2 trials)`` when the reason has them."""

    def field(name: str) -> str | None:
        value = reason.get(name)
        return _text(value) if isinstance(value, str) and value else None

    codes = [field(name) for name in ("status", "category", "limit", "code")]
    call = [field(name) for name in ("provider", "provider_status", "provider_code")]
    failed_call = " ".join(item for item in call if item)
    evidence = [failed_call, field("error_type"), field("message")]
    text = ", ".join(item for item in codes if item) or "no reason given"
    if any(evidence):
        text += ": " + ": ".join(item for item in evidence if item)
    trials = reason.get("trial_count")
    if type(trials) is int and trials > 1:
        text += f" ({count(trials, 'trial')})"
    return text


def _spend_line(spend: Any) -> str | None:
    """What the evaluation's own Gateway keys spent (measured) and still hold (reserved)."""

    if not isinstance(spend, dict):
        return None
    amount = _money(spend)
    if amount is None:
        return None
    line = f"Spend: {amount} measured"
    reserved = spend.get("reserved")
    if not isinstance(reserved, dict):
        reserved = {}
    held = _money(reserved)
    if held is not None:
        line += f", {held} reserved"
    final = spend.get("final")
    if final is True:
        line += (
            " (final; the reserved amount is held for calls whose outcome is unknown)"
            if _positive(reserved.get("amount"))
            else " (final)"
        )
    elif final is False:
        line += " (not final yet)"
    return line


def _money(value: Mapping[str, Any]) -> str | None:
    amount, currency = value.get("amount"), value.get("currency")
    if not isinstance(amount, str) or not amount:
        return None
    return _text(amount) + (f" {_text(currency)}" if isinstance(currency, str) and currency else "")


def _positive(amount: object) -> bool:
    try:
        number = Decimal(amount) if isinstance(amount, str) else None
    except InvalidOperation:
        return False
    return number is not None and number.is_finite() and number > 0


def _is_count(value: object) -> bool:
    return type(value) is int and value >= 0


def _listed(client: CloudApiClient, application_id: str, item: Mapping[str, Any]) -> dict[str, Any]:
    suite = item.get("suite")
    if not isinstance(suite, dict):
        suite = {}
    runner = item.get("runner")
    runner_kind = runner.get("kind") if isinstance(runner, dict) else None
    return {
        "id": item.get("id"),
        "on": "isolated",
        "status": item.get("status"),
        "suite_id": suite.get("suite_id") or suite.get("eval_target"),
        "release_id": item.get("release_id"),
        "created_at": item.get("created_at"),
        "failure": item.get("failure"),
        "trials": item.get("trials") if _is_count(item.get("trials")) else None,
        "trials_finished": (
            item.get("trials_finished") if _is_count(item.get("trials_finished")) else None
        ),
        "runner_kind": runner_kind if isinstance(runner_kind, str) else None,
        "runner_results": (
            _runner_results(client, application_id, item.get("id"))
            if runner is not None and item.get("status") in TERMINAL
            else None
        ),
    }


def _runner_results(
    client: CloudApiClient, application_id: str, evaluation_id: object
) -> list[dict[str, Any]] | None:
    """Each trial's runner exit, as the run's receipt records it; None when it can't be read,
    so one unreadable receipt leaves the rest of the list as it is."""

    if not isinstance(evaluation_id, str) or not is_isolated_run(evaluation_id):
        return None
    try:
        receipt = client.request(
            "GET", _evaluation_path(application_id, evaluation_id) + "/receipt"
        )
    except CloudApiError:
        return None
    results = receipt.get("runner_results")
    if not isinstance(results, list):
        return None
    return [
        {
            "trial": result.get("trial"),
            "exit_code": result.get("exit_code"),
            "timed_out": result.get("timed_out"),
        }
        for result in results
        if isinstance(result, dict)
    ]


def _selected_release(
    client: CloudApiClient, application_id: str, *, error: Callable[..., Exception]
) -> str:
    application = client.request("GET", f"/v1/applications/{quote(application_id, safe='')}")
    selected = application.get("current_deployment_id")
    if not isinstance(selected, str) or not selected:
        raise error(
            "release_not_found",
            f"Agent {application_id} has no selected Release to evaluate; pass --release.",
        )
    return selected


def _evaluation_id(evaluation: Mapping[str, Any], *, error: Callable[..., Exception]) -> str:
    evaluation_id = evaluation.get("id")
    if not isinstance(evaluation_id, str) or not is_isolated_run(evaluation_id):
        raise error("api_response_invalid", "Cayu Cloud did not name the evaluation it started.")
    return evaluation_id


def _wait(
    client: CloudApiClient,
    application_id: str,
    evaluation: dict[str, Any],
    *,
    wait_seconds: float,
    poll_seconds: float,
    sleep: Callable[[float], None],
    monotonic: Callable[[], float],
) -> dict[str, Any]:
    """Read the evaluation until it ends or the wait does; a read Cloud can't answer for a
    while (its API deploying, say) is read again, since the evaluation goes on regardless."""

    deadline = monotonic() + wait_seconds
    path = _evaluation_path(application_id, str(evaluation["id"]))
    unreachable = False
    while evaluation.get("status") not in TERMINAL and monotonic() < deadline:
        sleep(min(poll_seconds, max(0.0, deadline - monotonic())))
        try:
            evaluation = client.request("GET", path)
        except CloudApiError as exc:
            if not _transient(exc):
                raise
            if not unreachable:
                note(
                    f"{exc} Evaluation {evaluation['id']} goes on in Cayu Cloud; reading it again."
                )
            unreachable = True
        else:
            unreachable = False
    return evaluation


def _transient(exc: CloudApiError) -> bool:
    return exc.category == "api_unavailable" or exc.status_code in _TRANSIENT_STATUSES


def _evaluation_path(application_id: str, evaluation_id: str) -> str:
    return (
        f"/v1/applications/{quote(application_id, safe='')}/evaluations/"
        f"{quote(evaluation_id, safe='')}"
    )


def _continuation(
    arguments: argparse.Namespace,
    *,
    application_id: str,
    release_id: str,
    operation_id: str,
    recovery_arguments: Sequence[str],
) -> dict[str, str]:
    """The `eval run` that repeats this submission exactly (the same Release, so a deploy in
    between changes nothing), and the `runs list` that shows it."""

    command = [
        *("cayu", "cloud", *recovery_arguments, "eval", "run"),
        "--application",
        application_id,
    ]
    for option, value in (
        ("--corpus", arguments.corpus),
        ("--suite", arguments.suite),
        ("--release", release_id),
        ("--trials", arguments.trials),
        ("--max-concurrency", arguments.max_concurrency),
        ("--max-parallel-trials", arguments.max_parallel_trials),
        ("--max-run-cost", arguments.max_run_cost),
        ("--target", arguments.target),
        ("--database", arguments.database),
        ("--isolation", arguments.isolation),
        ("--output", arguments.output),
    ):
        if value is not None:
            command += [option, str(value)]
    command += ["--operation-id", operation_id]
    listing = [
        *("cayu", "cloud", *recovery_arguments, "eval", "runs", "list"),
        *("--application", application_id),
    ]
    return {"continue": shlex.join(command), "list": shlex.join(listing)}


def _bound_text(bound: Mapping[str, Any]) -> str:
    environment = bound["environment"] or {}
    database = environment.get("database")
    where = (
        "its own eval database"
        if database == "postgres"
        else "no database of its own"
        if database == "none"
        else "an eval database where the install gives one"
    )
    isolation = environment.get("isolation") or "trial"
    parallel = bound.get("parallel_allocations") or 1
    at_once = (
        ""
        if parallel == 1
        else f" Up to {parallel} allocations run at once, as far as the install allows."
    )
    cap = bound.get("max_run_cost")
    capped = (
        ""
        if cap is None
        else f" The whole run may spend at most {cap} USD on model calls; Cloud's Gateway "
        "refuses calls past it."
    )
    if "eval_target" in bound:
        workload = (
            f"target {bound['eval_target']}, {count(bound['allocations'], 'allocation')}, "
            f"at most {count(bound['max_concurrency'], 'trial')} at a time in each allocation.\n"
            "The Release defines the cases and timeouts."
        )
    else:
        workload = (
            f"suite {bound['suite_id']}: "
            f"{count(bound['cases'], 'case')} x {count(bound['trials_per_case'], 'trial')}"
            f" x {count(bound['allocations'], 'allocation')} = "
            f"{count(bound['total_trials'], 'trial')}, at most {bound['max_concurrency']} "
            "running at a time in each allocation.\n"
            f"Each trial: {bound['timeout_seconds_per_trial']}s."
        )
    return (
        f"Isolated evaluation of Release {bound['release_id']}, {workload} "
        f"Each allocation gets {where} (isolation {isolation}); "
        f"nothing reaches the live Agent's stores.{at_once}{capped}"
    )


def environment_show(
    client: CloudApiClient, application_id: str, *, release_id: str | None
) -> dict[str, Any]:
    """What an isolated evaluation of the Release (default: the Agent's selected one) would
    get, from Cloud's evaluation catalog: names and limits, never a value."""

    query = {} if release_id is None else {"release_id": release_id}
    catalog = client.request(
        "GET",
        f"/v1/applications/{quote(application_id, safe='')}/evaluation-catalog",
        query=query,
    )
    execution = catalog.get("execution")
    return {
        "release_id": catalog.get("release_id"),
        "version": catalog.get("version"),
        "selected": catalog.get("selected"),
        "eval_targets": list(catalog.get("eval_targets") or []),
        # None from a Cloud that doesn't report it yet.
        "environment": catalog.get("environment"),
        "execution": execution if isinstance(execution, dict) else None,
        "model_access_problem": catalog.get("model_access_problem"),
    }


def _names(items: Sequence[object]) -> str:
    return ", ".join(_text(item) for item in items) or "none"


def render_environment(result: Mapping[str, Any]) -> str:
    lines = [
        f"Release {_text(result['release_id'])} (version {_text(result['version'])}"
        + (", selected)" if result.get("selected") else ")")
    ]
    execution = result.get("execution") or {}
    if execution.get("available") is False:
        lines.append(f"Isolated runs unavailable: {_text(execution.get('reason'))}")
    targets = _names(result["eval_targets"])
    environment = result.get("environment")
    if not isinstance(environment, dict):
        lines.append(
            f"This Cayu Cloud doesn't describe its eval environments yet. Eval targets: {targets}."
        )
        return "\n".join(lines)
    seed = environment.get("seed")
    variables = [
        str(item.get("name")) + (" (secret)" if item.get("secret") else "")
        for item in environment.get("eval_only_variables") or []
        if isinstance(item, dict)
    ]
    limits = environment.get("limits") or {}
    lines += [
        f"Eval targets: {targets}"
        + (
            f" (default {_text(environment['default_eval_target'])})"
            if environment.get("default_eval_target")
            else ""
        ),
        "Database: "
        + (
            "its own PostgreSQL database for each allocation by default"
            if environment.get("database") == "postgres"
            else "none (this install gives no eval databases)"
            if not environment.get("databases_available")
            else "none by default"
        ),
        "Seed: "
        + (
            f"{_text(seed.get('target'))}, up to {_text(seed.get('timeout_seconds'))}s"
            if isinstance(seed, dict)
            else _text(environment.get("seed_problem") or "none declared")
        ),
        "Fixtures: " + _names(environment.get("fixtures") or []),
        "Eval-only variables: " + _names(variables),
        "Model keys brokered to trials: " + _names(environment.get("brokered_credentials") or []),
        f"Limits: {_text(limits.get('max_trials'))} trials, "
        f"{_text(limits.get('max_parallel_trials'))} at once, "
        f"concurrency {_text(limits.get('max_concurrency'))} in each.",
    ]
    if result.get("model_access_problem"):
        lines.append(_text(result["model_access_problem"]))
    return "\n".join(lines)


def count(number: object, noun: str) -> str:
    return f"{number} {noun}" + ("" if number == 1 else "s")


def _text(value: object) -> str:
    return terminal_safe(str(value))

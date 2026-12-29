from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import re
import sys
from collections.abc import Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from cayu.cli._output import (
    OutputIsDatabase,
    add_output_options,
    refuse_database_output,
    terminal_safe,
)
from cayu.cli._targets import TargetResolutionError, load_target
from cayu.cli.project import project_context, resolve_eval_project

if TYPE_CHECKING:
    from cayu.evals._admission import LaunchAdmission
    from cayu.evals.corpus import EvalCorpusDocument
    from cayu.evals.execution import CorpusExecutionResult
    from cayu.evals.memory_reporting import MemoryExperimentReport
    from cayu.evals.models import EvalRun, EvalStatus
    from cayu.evals.results import CapturedEvaluationResultV1
    from cayu.evals.runner import EvalPlan


def add_eval_parser(subparsers: Any) -> None:
    from cayu.runtime._process_workers import positive_process_count

    eval_parser = subparsers.add_parser(
        "eval",
        help="Run and report Cayu runtime-native evals.",
        description=(
            "Run and report Cayu runtime-native evals. Start with `cayu eval run` "
            "for the project-configured hermetic proof."
        ),
    )
    inner = eval_parser.add_subparsers(dest="eval_command", required=True)

    run = inner.add_parser(
        "run",
        help="Run a configured or explicit eval plan.",
        description=(
            "Run a configured or explicit eval plan and emit a stable JSON result. "
            "Use `--output FILE` to save it."
        ),
    )
    run.add_argument(
        "target",
        nargs="?",
        help=(
            "Python target that returns a direct-suite or corpus-target EvalPlan. "
            "Defaults to [tool.cayu].eval_target."
        ),
    )
    add_output_options(run, formats=("json",))
    run.add_argument("--html-output", metavar="FILE", help="Also write an HTML report to FILE.")
    run.add_argument(
        "--corpus",
        metavar="FILE",
        help="Run a portable corpus through the target's trusted CorpusTarget.",
    )
    run.add_argument(
        "--suite",
        metavar="SUITE_ID",
        help="Corpus suite to run (optional only when the corpus has one suite).",
    )
    run.add_argument(
        "--max-concurrency",
        type=int,
        default=None,
        metavar="COUNT",
        help=(
            "Maximum concurrently executing trials (default: the plan's trial policy, otherwise 1)."
        ),
    )
    run.add_argument(
        "--stagger-seconds",
        type=float,
        default=0,
        metavar="SECONDS",
        help="Minimum interval between case admissions (default: 0); 2 minutes = 120 seconds.",
    )
    run.add_argument(
        "--processes",
        type=positive_process_count,
        default=1,
        metavar="COUNT",
        help="Fresh Python worker processes for native direct suites (default: 1).",
    )
    run.add_argument(
        "--process-directory",
        metavar="DIRECTORY",
        help="New private directory for process admission, logs, and worker results.",
    )
    run.add_argument(
        "--case-timeout-seconds",
        type=float,
        default=None,
        metavar="SECONDS",
        help="Limit each direct-suite case to SECONDS; corpus timeouts are declared in JSON.",
    )

    from cayu.cli._benchmark_campaigns import add_benchmark_arguments

    add_benchmark_arguments(run, inner)
    from cayu.cli._eval_report_arguments import add_report_arguments

    add_report_arguments(run, inner)

    for command in ("status", "failures"):
        inspection = inner.add_parser(
            command,
            help=(
                "Inspect process-run progress."
                if command == "status"
                else "Inspect recorded case failures and session diagnostics."
            ),
            description=(
                "Read native process receipts without importing the target or starting work. "
                "Session observations use explicit read-only store links. "
                "Admission and recent events do not prove worker liveness."
            ),
        )
        inspection.add_argument("directory", metavar="PROCESS_DIRECTORY")
        inspection.add_argument(
            "--sessions",
            action=argparse.BooleanOptionalAction,
            default=command == "failures",
            help="Include bounded live session observations (default: enabled for failures).",
        )
        inspection.add_argument(
            "--session-evidence",
            metavar="FILE",
            help="Explicit launch- and case-bound session locators for an older run.",
        )
        inspection.add_argument("--max-sessions", type=int, default=100)
        inspection.add_argument("--max-diagnostics", type=int, default=20)
        inspection.add_argument("--case", dest="case_id", metavar="CASE_ID")
        add_output_options(inspection, formats=("json", "table"), default="table")

    export = inner.add_parser(
        "export",
        help="Export validated process receipts and results to a new private ZIP.",
        description=(
            "Export exact inspected receipt and result bytes with hashes. "
            "This does not snapshot session stores or include application files and logs."
        ),
    )
    export.add_argument("directory", metavar="PROCESS_DIRECTORY")
    export.add_argument("--output", "-o", required=True, metavar="NEW_ZIP")

    report = inner.add_parser(
        "report",
        help="Render a JSON or HTML report from eval results.",
        description=(
            "Render saved eval results as HTML by default or JSON explicitly. "
            "Use `--output FILE` to save the report."
        ),
    )
    report.add_argument("input", metavar="RESULTS_JSON", help="Eval JSON results file.")
    add_output_options(report, formats=("html", "json"), default="html")

    memory_report = inner.add_parser(
        "memory-report",
        help="Build a paired repeated-trial memory experiment report.",
        description=(
            "Validate an exact memory experiment request and build its deterministic "
            "fixed-candidate report without launching additional work."
        ),
    )
    memory_report.add_argument(
        "input",
        metavar="REQUEST_JSON",
        help="Memory experiment report request JSON file.",
    )
    add_output_options(memory_report, formats=("html", "json"), default="json")

    compare = inner.add_parser(
        "compare",
        help="Compare baseline and current eval results.",
        description=(
            "Compare baseline and current eval results. JSON is the default; "
            "a nonzero exit reports regressions."
        ),
    )
    compare.add_argument("baseline", metavar="BASELINE_JSON")
    compare.add_argument("current", metavar="CURRENT_JSON")
    add_output_options(compare, formats=("html", "json"))
    compare.add_argument(
        "--score-tolerance",
        type=float,
        default=0.0,
        metavar="DELTA",
        help="Allowed score drop before a regression is flagged (default: 0.0).",
    )

    validate = inner.add_parser(
        "validate",
        help="Validate a portable eval corpus.",
        description=(
            "Validate one bounded portable eval corpus. Without a target, no application "
            "code is loaded. With a target, the corpus is also compiled against that "
            "target's trusted CorpusTarget or WorkflowEvalTarget, which rejects unknown "
            "model-judge and application-evaluator keys."
        ),
    )
    validate.add_argument("corpus", metavar="CORPUS_JSON")
    validate.add_argument(
        "target",
        nargs="?",
        help=(
            "Optional Python target that returns a corpus-target or workflow-target "
            "EvalPlan, in the same module:attribute form as `cayu eval run`."
        ),
    )
    add_output_options(validate, formats=("json", "table"), default="table")

    inspect_parser = inner.add_parser(
        "inspect",
        help="Inspect a validated portable eval corpus.",
        description=(
            "Show the target, suites, cases, assertions, and expanded result count for one "
            "validated corpus."
        ),
    )
    inspect_parser.add_argument("corpus", metavar="CORPUS_JSON")
    add_output_options(inspect_parser, formats=("json", "table"), default="table")

    merge = inner.add_parser(
        "merge",
        help="Atomically merge portable eval corpora.",
        description=(
            "Validate and merge compatible corpus files, then atomically replace the destination."
        ),
    )
    merge.add_argument("destination", metavar="DESTINATION_JSON")
    merge.add_argument("inputs", nargs="+", metavar="CORPUS_JSON")
    merge.add_argument(
        "--replace-conflicts",
        action="store_true",
        help="Replace same-ID content conflicts in command-line order.",
    )
    add_output_options(merge, formats=("json", "table"), default="table")

    from cayu.cli._eval_curation import add_curation_parsers

    add_curation_parsers(inner)


def run_eval_command(args: argparse.Namespace) -> int:
    from cayu.cli import _eval_curation as curation
    from cayu.cli._eval_memory_key import MemoryEvidenceKeyRequired

    if args.eval_command in curation.COMMANDS:
        return curation.run_curation_command(args)
    try:
        if args.eval_command == "publish":
            from cayu.cli._eval_reporting import publish_saved

            return asyncio.run(publish_saved(args))
        if args.eval_command == "run":
            return asyncio.run(_run(args))
        if args.eval_command == "package":
            from cayu.cli._benchmark_campaigns import package_command

            return package_command(args)
        if args.eval_command in {"resume", "retry", "cancel", "rescore"}:
            from cayu.cli._benchmark_campaigns import maintain_benchmark

            return asyncio.run(maintain_benchmark(args))
        if args.eval_command in {"status", "failures"}:
            if (Path(args.directory) / "campaign.json").is_file() or Path(args.directory).is_file():
                from cayu.cli._benchmark_campaigns import inspect_benchmark

                return asyncio.run(inspect_benchmark(args))
            return asyncio.run(_inspect_process(args))
        if args.eval_command == "export":
            if (Path(args.directory) / "campaign.json").is_file():
                from cayu.evals.benchmark_inspection import export_benchmark_campaign

                snapshot = asyncio.run(export_benchmark_campaign(args.directory, args.output))
                print(f"Exported {snapshot.campaign.id} to {args.output}")
                return 0
            from cayu.evals.process_inspection import export_process_eval_run

            snapshot = export_process_eval_run(args.directory, args.output)
            print(f"Exported {snapshot.launch_id} ({snapshot.phase}) to {args.output}")
            return 0
        if args.eval_command == "report":
            return _report(args)
        if args.eval_command == "memory-report":
            return _memory_report(args)
        if args.eval_command == "compare":
            return _compare(args)
        if args.eval_command == "validate":
            return _validate_corpus(args)
        if args.eval_command == "inspect":
            return _inspect_corpus(args)
        if args.eval_command == "merge":
            return _merge_corpora(args)
    except Exception as exc:
        if getattr(args, "output_format", None) == "json":
            code = exc.code if isinstance(exc, MemoryEvidenceKeyRequired) else "EVAL_COMMAND_FAILED"
            print(
                json.dumps(
                    {
                        "schema_version": "1",
                        "error": {"code": code, "message": str(exc)},
                    },
                    sort_keys=True,
                )
            )
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2


async def _inspect_process(args: argparse.Namespace) -> int:
    from cayu.evals.models import EvalStatus, candidate_run_failure_text
    from cayu.evals.process_inspection import inspect_process_eval_run

    if args.output is not None and Path(args.output).resolve().is_relative_to(
        Path(args.directory).resolve()
    ):
        raise ValueError("Inspection output must be outside the process receipt directory.")
    _reject_output_path_aliases(
        outputs=(("--output", args.output),),
        protected=(("--session-evidence", args.session_evidence),),
    )
    snapshot = await inspect_process_eval_run(
        args.directory,
        include_sessions=args.sessions,
        session_evidence=args.session_evidence,
        max_sessions=args.max_sessions,
        max_diagnostics=args.max_diagnostics,
        case_id=args.case_id,
    )
    if args.output is not None:
        # Include all bindings before case/failure filtering, even when live
        # session reads are disabled. SQLite sidecars are durable evidence too.
        protected_paths = set()
        for case in snapshot.cases:
            if case.session is None or case.session.sqlite_path is None:
                continue
            database = Path(case.session.sqlite_path)
            for path in (database, database.resolve()):
                protected_paths.update(
                    str(path) + suffix for suffix in ("", "-wal", "-shm", "-journal")
                )
        receipt_names = {"launch.json", "start.json", "completed.json", "incomplete.json"}
        receipt_names.update(
            f"{kind}-{worker.index}.json"
            for worker in snapshot.workers
            for kind in ("ready", "progress", "result")
        )
        protected_paths.update(str(Path(args.directory) / name) for name in receipt_names)
        _reject_output_path_aliases(
            outputs=(("--output", args.output),),
            protected=tuple(("inspection source", path) for path in sorted(protected_paths)),
        )
    selected = snapshot.cases
    if args.case_id is not None:
        selected = tuple(case for case in selected if case.case_id == args.case_id)
        if not selected:
            raise ValueError("Requested case is not in the admitted process run.")
    if args.eval_command == "failures":
        selected = tuple(
            case
            for case in selected
            if case.result_status in {EvalStatus.FAILED, EvalStatus.ERROR, EvalStatus.UNAVAILABLE}
            or case.observed_trial_status
            in {EvalStatus.FAILED, EvalStatus.ERROR, EvalStatus.UNAVAILABLE}
            or case.observed_state == "interrupted"
            or (case.session_inspection is not None and case.session_inspection.diagnostics)
            or case.limitations
            or (case.session_inspection is not None and case.session_inspection.limitations)
        )
    snapshot = snapshot.model_copy(update={"cases": selected})
    if args.output_format == "json":
        content = snapshot.model_dump_json(indent=2) + "\n"
    else:
        lines = [
            f"Launch: {snapshot.launch_id}",
            f"Phase: {snapshot.phase}; owner liveness: not checked; automatic replay: no",
            f"Workers: {len(snapshot.workers)}; case concurrency: {snapshot.max_concurrency}",
            f"Recorded results: {snapshot.counts['results_recorded']}/{snapshot.counts['assigned']}; "
            f"passed: {snapshot.counts.get('passed', 0)}; failed: {snapshot.counts.get('failed', 0)}; "
            f"errors: {snapshot.counts.get('error', 0)}; unavailable: {snapshot.counts.get('unavailable', 0)}",
        ]
        if snapshot.incomplete_exception_type:
            lines.append(f"Incomplete: {snapshot.incomplete_exception_type}")
        for case in selected:
            status = "not recorded" if case.result_status is None else case.result_status.value
            lines.append(
                f"{_inspection_text(case.case_id)}: result={status}; observation={case.observed_state}; worker={case.worker_index}"
            )
            if case.observed_error:
                lines.append(
                    f"  Observed error (provisional): {_inspection_text(case.observed_error)}"
                )
            if case.observed_exception_type:
                lines.append(
                    f"  Observed exception (provisional): {_inspection_text(case.observed_exception_type)}"
                )
            if case.execution_failure_category is not None:
                text = candidate_run_failure_text(
                    case.execution_failure_category, case.execution_limit
                )
                lines.append(f"  {text.removesuffix('.')}")
            if case.error:
                lines.append(f"  Error: {_inspection_text(case.error)}")
            if case.unavailable_reason:
                lines.append(f"  Unavailable: {_inspection_text(case.unavailable_reason)}")
            for assertion in case.assertion_failures:
                lines.append(
                    f"  {_inspection_text(assertion['name'])}: {assertion['outcome']}; {_inspection_text(assertion['message'] or '')}"
                )
            if case.session_inspection is not None:
                for session in case.session_inspection.sessions:
                    if session.activity != "terminal":
                        lines.append(
                            f"  {_inspection_text(session.agent)}: {session.status}, activity={session.activity}, pending={session.pending_action_count}, settlement_reported={session.manual_settlement_reported}"
                        )
                if args.eval_command == "failures":
                    for diagnostic in case.session_inspection.diagnostics:
                        lines.append(
                            f"  {diagnostic.event_type} [{_inspection_text(diagnostic.session_id)}#{diagnostic.sequence}] {_inspection_text(diagnostic.code or '')} {_inspection_text(diagnostic.message or '')}"
                        )
                for limitation in case.session_inspection.limitations:
                    lines.append(f"  Limitation: {limitation}")
            for limitation in case.limitations:
                lines.append(f"  Limitation: {limitation}")
        for limitation in snapshot.limitations:
            lines.append(f"Limitation: {limitation}")
        if args.eval_command == "failures" and not selected:
            lines.append("No failures found in the inspected evidence.")
        content = "\n".join(lines) + "\n"
    _write_or_print(content, args.output)
    return 0


def _inspection_text(value: str) -> str:
    # Event excerpts are data, never terminal control sequences.
    return "".join(character if character.isprintable() else " " for character in value)[:512]


async def _run(args: argparse.Namespace) -> int:
    from cayu.cli._benchmark_campaigns import require_package_for_benchmark_options, run_benchmark
    from cayu.cli._eval_reporting import prepare_report_request
    from cayu.evals._admission import LaunchAdmission, admission_scope

    if getattr(args, "package", None) is not None:
        prepare_report_request(args)
        if args.max_concurrency is None:
            args.max_concurrency = 1
        return await run_benchmark(args)
    require_package_for_benchmark_options(args)
    _require_trial_options(args)
    admission = LaunchAdmission(getattr(args, "stagger_seconds", 0))
    with admission_scope(admission):
        return await _run_with_admission(args, admission)


def _require_trial_options(args: argparse.Namespace) -> None:
    """Refuse trial options this command can't honor, before any project code loads."""

    from cayu.evals.trial_policy import EVAL_SUITE_MAX_TRIALS

    options = (("--trials", args.trials), ("--minimum-passed-trials", args.minimum_passed_trials))
    if all(value is None for _, value in options):
        return
    if args.corpus is not None:
        raise ValueError(
            "Corpus trials come from the corpus; omit --trials and --minimum-passed-trials."
        )
    if args.processes > 1:
        raise ValueError(
            "Process execution runs each case once; omit --processes to use --trials or "
            "--minimum-passed-trials."
        )
    for option, value in options:
        if value is not None and not 1 <= value <= EVAL_SUITE_MAX_TRIALS:
            raise ValueError(f"{option} must be between 1 and {EVAL_SUITE_MAX_TRIALS}.")


async def _run_with_admission(args: argparse.Namespace, admission: LaunchAdmission) -> int:
    from cayu.cli._eval_memory_key import MEMORY_EVIDENCE_KEY_METADATA, eval_memory_evidence_key
    from cayu.cli._eval_output import prepare_output_files, require_metadata_room, write_results
    from cayu.cli._eval_reporting import (
        finish_report,
        prepare_report_request,
        report_request_context,
    )
    from cayu.evals._admission import summarize_scheduling
    from cayu.evals.corpus import load_eval_corpus
    from cayu.evals.execution import CorpusExecutionResult
    from cayu.evals.execution_reporting import (
        corpus_execution_result_to_json,
        render_corpus_execution_html,
    )
    from cayu.evals.models import EvalRun
    from cayu.evals.reporting import case_trials_text, eval_run_to_json, render_html_report
    from cayu.evals.runner import run_eval_plan

    project = resolve_eval_project(args.target)
    label = (
        "Command-line eval target"
        if args.target is not None
        else f"Configured eval target from {project.root / 'pyproject.toml'}"
    )
    with (
        project_context(project.root),
        eval_memory_evidence_key(project.root) as memory_key,
    ):
        report_request = prepare_report_request(args)
        # Relative eval paths are interpreted from the resolved project root,
        # so collision checks must run in that same filesystem context.
        _reject_output_path_aliases(
            outputs=(
                ("--output", args.output),
                ("--html-output", args.html_output),
                ("--report-file", None if report_request is None else str(report_request.file)),
            ),
            protected=(
                ("--corpus", args.corpus),
                (
                    "--report-token-file",
                    None
                    if report_request is None or report_request.credential_file is None
                    else str(report_request.credential_file),
                ),
            ),
        )
        result_files = (("--output", args.output), ("--html-output", args.html_output))
        if getattr(args, "processes", 1) > 1:
            if args.corpus is not None or args.suite is not None:
                raise ValueError("Process eval execution currently supports native direct suites.")
            from uuid import uuid4

            from cayu.cli._eval_processes import run_process_eval

            directory = Path(
                getattr(args, "process_directory", None) or f".cayu/evals/process-runs/{uuid4()}"
            ).resolve()
            for output_path in (args.output, args.html_output):
                if output_path is not None and Path(output_path).resolve().is_relative_to(
                    directory
                ):
                    raise ValueError(
                        "Eval report output must be outside its private process directory."
                    )
            prepare_output_files(*result_files)
            process_result = await run_process_eval(
                target=project.target,
                project_root=project.root,
                directory=directory,
                processes=args.processes,
                stagger_seconds=admission.stagger_seconds,
                max_concurrency=1 if args.max_concurrency is None else args.max_concurrency,
                case_timeout_seconds=args.case_timeout_seconds,
                reporting=report_request is not None,
                reporting_context=None
                if report_request is None
                else report_request_context(report_request, project.target),
            )
            from cayu.cli._eval_process_reporting import ReportedProcessEvalRun

            if isinstance(process_result, ReportedProcessEvalRun):
                run, projected = process_result.run, process_result.report
            else:
                run, projected = process_result, None
            run.metadata = _with_memory_key(run.metadata, memory_key)
            written = write_results(
                eval_run_to_json(run),
                output=args.output,
                html_output=args.html_output,
                render_html=partial(render_html_report, run),
                write=_write_or_print,
            )
            reported = await finish_report(
                report_request,
                run,
                program_key=project.target,
                projected=projected,
            )
            return _status_exit_code(run.status) if reported and written else 2
        if getattr(args, "process_directory", None) is not None:
            raise ValueError("--process-directory requires --processes greater than one.")
        plan = await _load_eval_plan(project.target, label=label)
        max_concurrency = args.max_concurrency
        if max_concurrency is None and plan.trial_policy is None:
            max_concurrency = 1
        if plan.suite is not None:
            for key in ("cayu_launch_scheduling", MEMORY_EVIDENCE_KEY_METADATA):
                if key in plan.suite.metadata:
                    raise ValueError(f"Suite metadata reserves {key} for CLI evidence.")
            require_metadata_room(plan.suite.metadata)
        if args.corpus is None:
            if plan.corpus_target is not None or (
                plan.workflow_target is not None and plan.suite is None
            ):
                raise ValueError("Corpus EvalPlan execution requires --corpus FILE.")
            if args.suite is not None:
                raise ValueError("--suite requires --corpus FILE.")
            from cayu.cli.project_control_plane import project_eval_price_book

            prepare_output_files(*result_files)
            run = await run_eval_plan(
                plan,
                max_concurrency=max_concurrency,
                case_timeout_seconds=args.case_timeout_seconds,
                trials=args.trials,
                minimum_passed_trials=args.minimum_passed_trials,
                # A workflow target prices with its own price book.
                price_book=None if plan.app is None else project_eval_price_book(project.root),
            )
            if type(run) is not EvalRun:
                raise TypeError("Direct EvalPlan returned an unexpected corpus result.")
            run.metadata = _with_memory_key(
                {
                    **run.metadata,
                    "cayu_launch_scheduling": summarize_scheduling(admission.evidence()).model_dump(
                        mode="json"
                    ),
                },
                memory_key,
            )
            written = write_results(
                eval_run_to_json(run),
                output=args.output,
                html_output=args.html_output,
                render_html=partial(render_html_report, run),
                write=_write_or_print,
            )
            for case in run.cases:
                if len(case.trials) > 1:
                    print(
                        f"{terminal_safe(case.case_id)}: {case.status.value}, trials: "
                        f"{case_trials_text(case)}",
                        file=sys.stderr,
                    )
            reported = await finish_report(
                report_request, run, program_key=project.target, plan=plan
            )
            return _status_exit_code(run.status) if reported and written else 2

        if plan.corpus_target is None and plan.workflow_target is None:
            raise ValueError(
                "--corpus requires an EvalPlan configured with corpus_target or workflow_target."
            )
        if args.case_timeout_seconds is not None:
            raise ValueError("Corpus timeout comes from the corpus; omit --case-timeout-seconds.")
        corpus = load_eval_corpus(args.corpus)
        suite_id = _selected_suite_id(corpus, args.suite)
        prepare_output_files(*result_files)
        result = await run_eval_plan(
            plan,
            corpus=corpus,
            suite_id=suite_id,
            max_concurrency=max_concurrency,
        )
        if type(result) is not CorpusExecutionResult:
            raise TypeError("Corpus EvalPlan returned an unexpected direct result.")
        try:
            scheduled = CorpusExecutionResult.create(
                target=result.target,
                run=result.run,
                external_trials=result.external_trials,
                launch_scheduling=admission.evidence(),
            )
            content = corpus_execution_result_to_json(scheduled)
        except ValueError as exc:
            # The result itself may still fit the document's bound.
            content = corpus_execution_result_to_json(result)
            print(
                "cayu eval run: the result leaves out launch_scheduling, which doesn't fit "
                f"({terminal_safe(str(exc))}).",
                file=sys.stderr,
            )
        else:
            result = scheduled
        written = write_results(
            content,
            output=args.output,
            html_output=args.html_output,
            render_html=partial(render_corpus_execution_html, result),
            write=_write_or_print,
        )
        reported = await finish_report(
            report_request, result, program_key=project.target, plan=plan
        )
        return _status_exit_code(result.run.status) if reported and written else 2


def _with_memory_key(metadata: dict[str, Any], source: str | None) -> dict[str, Any]:
    """Record which memory evidence key a memory project's run used."""

    from cayu.cli._eval_memory_key import MEMORY_EVIDENCE_KEY_METADATA

    if source is None:
        return metadata
    return {**metadata, MEMORY_EVIDENCE_KEY_METADATA: {"source": source}}


async def _load_eval_plan(target: str, *, label: str) -> EvalPlan:
    try:
        loaded = load_target(target, label=label)
    except TargetResolutionError:
        raise
    except Exception as exc:
        raise RuntimeError(f"{label} could not be loaded ({type(exc).__name__}): {exc}") from exc

    try:
        if callable(loaded):
            loaded = loaded()
        if inspect.isawaitable(loaded):
            loaded = await loaded
    except Exception as exc:
        raise RuntimeError(f"{label} failed ({type(exc).__name__}): {exc}") from exc

    try:
        return _coerce_plan(loaded)
    except Exception as exc:
        raise TypeError(f"{label} returned an invalid eval plan: {exc}") from exc


def _report(args: argparse.Namespace) -> int:
    from cayu.evals.execution import CorpusExecutionResult
    from cayu.evals.execution_reporting import (
        eval_result_report_to_json,
        render_corpus_execution_html,
        render_eval_result_html,
    )
    from cayu.evals.memory_reporting import (
        MemoryExperimentReport,
        memory_experiment_report_to_json,
        render_memory_experiment_report_html,
    )
    from cayu.evals.models import EvalRun
    from cayu.evals.reporting import eval_run_to_json, render_html_report
    from cayu.evals.results import CapturedEvaluationResultV1

    if (Path(args.input) / "campaign.json").is_file():
        from cayu.cli._benchmark_campaigns import _protect_outputs, benchmark_protected_stores
        from cayu.evals.benchmark_inspection import (
            inspect_benchmark_campaign,
            render_benchmark_campaign_html,
        )

        snapshot = asyncio.run(inspect_benchmark_campaign(args.input))
        protected = benchmark_protected_stores(snapshot)
        _protect_outputs(args, Path(args.input), protected)
        output = (
            snapshot.model_dump_json(indent=2)
            if args.output_format == "json"
            else render_benchmark_campaign_html(snapshot)
        )
        _write_or_print(output, args.output)
        return 0
    result = _load_saved_eval_result(args.input)
    if type(result) is CapturedEvaluationResultV1:
        output = (
            eval_result_report_to_json(result)
            if args.output_format == "json"
            else render_eval_result_html(result)
        )
        _write_or_print(output, args.output)
        return 0
    if type(result) is CorpusExecutionResult:
        output = (
            eval_result_report_to_json(result)
            if args.output_format == "json"
            else render_corpus_execution_html(result)
        )
        _write_or_print(output, args.output)
        return 0
    if type(result) is MemoryExperimentReport:
        output = (
            memory_experiment_report_to_json(result)
            if args.output_format == "json"
            else render_memory_experiment_report_html(result)
        )
        _write_or_print(output, args.output)
        return 0
    if type(result) is not EvalRun:
        raise TypeError("Unsupported eval result document type.")
    output = (
        eval_run_to_json(result) if args.output_format == "json" else render_html_report(result)
    )
    _write_or_print(output, args.output)
    return 0


def _memory_report(args: argparse.Namespace) -> int:
    from cayu.evals.memory_reporting import (
        MEMORY_EXPERIMENT_REPORT_MAX_BYTES,
        build_memory_experiment_report,
        memory_experiment_report_to_json,
        memory_experiment_request_from_json,
        render_memory_experiment_report_html,
    )

    with Path(args.input).open("rb") as handle:
        request = memory_experiment_request_from_json(
            handle.read(MEMORY_EXPERIMENT_REPORT_MAX_BYTES + 1)
        )
    report = build_memory_experiment_report(request)
    output = (
        memory_experiment_report_to_json(report)
        if args.output_format == "json"
        else render_memory_experiment_report_html(report)
    )
    _write_or_print(output, args.output)
    return 0


def _compare(args: argparse.Namespace) -> int:
    from cayu.evals.execution import CorpusExecutionResult
    from cayu.evals.execution_comparison import compare_eval_results
    from cayu.evals.execution_reporting import (
        corpus_execution_comparison_to_json,
        render_corpus_execution_comparison_html,
    )
    from cayu.evals.models import EvalRun, EvalStatus
    from cayu.evals.reporting import (
        compare_eval_runs,
        comparison_to_json,
        render_comparison_html,
        trial_rules_differ,
    )
    from cayu.evals.result_presentation import present_eval_result
    from cayu.evals.results import CapturedEvaluationResultV1

    if (Path(args.baseline) / "campaign.json").is_file() or (
        Path(args.current) / "campaign.json"
    ).is_file():
        import html

        from cayu.cli._benchmark_campaigns import _protect_outputs, benchmark_protected_stores
        from cayu.evals.benchmark_comparison import compare_benchmark_campaigns
        from cayu.evals.benchmark_inspection import inspect_benchmark_campaign

        for directory in (args.baseline, args.current):
            snapshot = asyncio.run(inspect_benchmark_campaign(directory, include_successors=False))
            _protect_outputs(args, Path(directory), benchmark_protected_stores(snapshot))
        comparison = asyncio.run(
            compare_benchmark_campaigns(
                args.baseline, args.current, score_tolerance=args.score_tolerance
            )
        )
        output = json.dumps(comparison, indent=2)
        if args.output_format == "html":
            output = (
                "<!doctype html><meta charset=utf-8><title>Benchmark comparison</title><pre>"
                + html.escape(output)
                + "</pre>"
            )
        _write_or_print(output, args.output)
        return (
            2
            if comparison["compatibility"] != "comparable"
            else 1
            if comparison["regressions"]
            else 0
        )
    baseline = _load_saved_eval_result(args.baseline)
    current = _load_saved_eval_result(args.current)
    published_types = {CorpusExecutionResult, CapturedEvaluationResultV1}
    if type(baseline) in published_types and type(current) in published_types:
        baseline_result = cast(
            "CorpusExecutionResult | CapturedEvaluationResultV1",
            baseline,
        )
        current_result = cast(
            "CorpusExecutionResult | CapturedEvaluationResultV1",
            current,
        )
        comparison = compare_eval_results(
            baseline_result,
            current_result,
            score_tolerance=args.score_tolerance,
        )
        output = (
            corpus_execution_comparison_to_json(comparison)
            if args.output_format == "json"
            else render_corpus_execution_comparison_html(comparison)
        )
        _write_or_print(output, args.output)
        if not comparison.compatibility.comparable:
            return _inconclusive(
                [
                    "the results aren't comparable: "
                    + ", ".join(reason.value for reason in comparison.compatibility.reasons)
                ]
            )
        inconclusive: list[str] = []
        for kind, state in (
            ("structured judge", comparison.structured_judge_comparison_state),
            ("tool JSON", comparison.tool_json_comparison_state),
        ):
            if state in {"observation_identity_mismatch", "source_detail_unavailable"}:
                inconclusive.append(f"{kind} comparison is {state}")
        for side, status in (
            ("baseline", comparison.baseline.status),
            ("current", comparison.current.status),
        ):
            if _status_exit_code(status) == 2:
                inconclusive.append(f"{side} run {status}")
        for side, published_result in (("baseline", baseline_result), ("current", current_result)):
            dimensions = present_eval_result(published_result).dimensions
            for name, value, undecided in (
                ("evaluator health", dimensions.evaluator_health, {"error", "unavailable"}),
                ("runtime", dimensions.runtime, {"failed", "unavailable"}),
                ("evidence", dimensions.evidence, {"incomplete", "unavailable"}),
            ):
                if value in undecided:
                    inconclusive.append(f"{side} {name} {value}")
        if inconclusive:
            return _inconclusive(inconclusive)
        current_exit = _status_exit_code(comparison.current.status)
        if (
            current_exit == 1
            or comparison.regressions
            or any(item.regressed for item in comparison.structured_judgments)
            or any(item.regressed for item in comparison.tool_json_assertions)
        ):
            return 1
        return 0

    if type(baseline) is not type(current):
        raise ValueError(
            "Cannot compare direct EvalRun and captured/fresh published result documents."
        )

    if type(baseline) is not EvalRun or type(current) is not EvalRun:
        raise TypeError("Unsupported eval result document type.")
    comparison = compare_eval_runs(
        baseline,
        current,
        score_tolerance=args.score_tolerance,
    )
    output = (
        comparison_to_json(comparison)
        if args.output_format == "json"
        else render_comparison_html(comparison)
    )
    _write_or_print(output, args.output)
    if comparison.incomparable_cases:
        return _inconclusive(
            comparison.inconclusive_reasons,
            summary=(
                f"{len(comparison.incomparable_cases)} of {len(comparison.cases)} cases ran on "
                + (
                    "different trial settings or a different workspace fixture, "
                    if trial_rules_differ(baseline, current)
                    else "a different workspace fixture, "
                )
                + "so the runs are not compared."
            ),
        )
    if _status_exit_code(baseline.status) == 2 or _status_exit_code(current.status) == 2:
        decided = {EvalStatus.PASSED, EvalStatus.FAILED}
        comparable = [
            case
            for case in comparison.cases
            if case.baseline_status in decided and case.current_status in decided
        ]
        regressed = sum(bool(case.regressions) for case in comparable)
        improved = sum(bool(case.improvements) for case in comparable)
        return _inconclusive(
            comparison.inconclusive_reasons,
            summary=(
                f"compared {comparison.comparable_cases} of {len(comparison.cases)} cases: "
                f"{regressed} regressed, {improved} improved."
            ),
        )
    if _status_exit_code(current.status) == 1 or comparison.regressions:
        return 1
    return 0


def _inconclusive(reasons: Sequence[str], *, summary: str | None = None) -> int:
    """Say on standard error why a comparison decided nothing, and return its exit code.

    The reasons repeat text from the compared files, so control characters are escaped.
    """

    print(f"cayu eval compare: inconclusive: {terminal_safe('; '.join(reasons))}", file=sys.stderr)
    if summary is not None:
        print(f"cayu eval compare: {summary}", file=sys.stderr)
    return 2


def _status_exit_code(status: EvalStatus | str) -> int:
    from cayu.evals.models import EvalStatus

    value = status.value if isinstance(status, EvalStatus) else status
    if value == "passed":
        return 0
    if value == "failed":
        return 1
    return 2


def _load_saved_eval_result(
    path: str,
) -> EvalRun | CorpusExecutionResult | CapturedEvaluationResultV1 | MemoryExperimentReport:
    from cayu.evals.execution_reporting import (
        CORPUS_EXECUTION_RESULT_MAX_JSON_BYTES,
        load_corpus_execution_result,
    )
    from cayu.evals.memory_reporting import memory_experiment_report_from_json
    from cayu.evals.reporting import load_eval_run
    from cayu.evals.result_presentation import (
        EVAL_RESULT_REPORT_MAX_BYTES,
        eval_result_report_from_json,
    )
    from cayu.evals.results import captured_evaluation_result_from_json

    result_path = Path(path)
    with result_path.open("rb") as handle:
        raw = handle.read(
            max(CORPUS_EXECUTION_RESULT_MAX_JSON_BYTES, EVAL_RESULT_REPORT_MAX_BYTES) + 1
        )
    if len(raw) > EVAL_RESULT_REPORT_MAX_BYTES:
        raise ValueError(f"Eval result JSON exceeds {EVAL_RESULT_REPORT_MAX_BYTES} bytes.")
    try:
        document = json.loads(raw.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise ValueError("Eval result JSON must be UTF-8.") from exc
    if not isinstance(document, dict):
        raise ValueError("Eval result JSON must be an object.")
    if document.get("record_type") == "cayu.eval-result-report":
        return eval_result_report_from_json(raw).result
    if document.get("origin") == "captured_session":
        return captured_evaluation_result_from_json(raw.decode("utf-8"))
    if document.get("record_type") == "cayu.memory-experiment-report":
        return memory_experiment_report_from_json(raw)
    if document.get("schema_version") == 1 or {"target", "run"} <= set(document):
        return load_corpus_execution_result(result_path)
    return load_eval_run(result_path)


def _validate_corpus(args: argparse.Namespace) -> int:
    from cayu.evals.corpus import (
        eval_corpus_inspection_to_json,
        inspect_eval_corpus,
        load_eval_corpus,
    )

    _reject_output_path_aliases(
        outputs=(("--output", args.output),),
        protected=(("corpus input", args.corpus),),
    )
    corpus = load_eval_corpus(args.corpus)
    inspection = inspect_eval_corpus(corpus)
    target_note = ""
    if args.target is not None:
        target_key = asyncio.run(_validate_corpus_for_target(corpus, args.target))
        target_note = f" for target {target_key}"
    output = (
        eval_corpus_inspection_to_json(inspection)
        if args.output_format == "json"
        else f"Valid eval corpus {inspection.revision}{target_note}\n"
    )
    _write_or_print(output, args.output)
    return 0


async def _validate_corpus_for_target(corpus: EvalCorpusDocument, target: str) -> str:
    """Compile every runnable suite against the trusted target an eval plan returns."""

    from cayu.evals.execution import _validate_corpus_target_compatibility

    project = resolve_eval_project(target, command="cayu eval validate")
    with project_context(project.root):
        plan = await _load_eval_plan(project.target, label="Command-line eval target")
        portable_target = plan.corpus_target or plan.workflow_target
        if portable_target is None:
            raise ValueError(
                "Corpus validation requires an EvalPlan configured with corpus_target or "
                "workflow_target."
            )
        _validate_corpus_target_compatibility(corpus, portable_target)
        return portable_target.key


def _inspect_corpus(args: argparse.Namespace) -> int:
    from cayu.evals.corpus import (
        eval_corpus_inspection_to_json,
        inspect_eval_corpus,
        load_eval_corpus,
    )

    _reject_output_path_aliases(
        outputs=(("--output", args.output),),
        protected=(("corpus input", args.corpus),),
    )
    inspection = inspect_eval_corpus(load_eval_corpus(args.corpus))
    output = (
        eval_corpus_inspection_to_json(inspection)
        if args.output_format == "json"
        else _corpus_inspection_table(inspection)
    )
    _write_or_print(output, args.output)
    return 0


def _merge_corpora(args: argparse.Namespace) -> int:
    from cayu.evals.corpus import (
        eval_corpus_inspection_to_json,
        inspect_eval_corpus,
        merge_eval_corpus_files,
    )

    _reject_output_path_aliases(
        outputs=(("--output", args.output),),
        protected=(
            ("merge destination", args.destination),
            *(("merge input", path) for path in args.inputs),
        ),
    )
    corpus = merge_eval_corpus_files(
        args.destination,
        tuple(args.inputs),
        replace_conflicts=args.replace_conflicts,
    )
    inspection = inspect_eval_corpus(corpus)
    output = (
        eval_corpus_inspection_to_json(inspection)
        if args.output_format == "json"
        else _corpus_inspection_table(inspection)
    )
    _write_or_print(output, args.output)
    return 0


def _selected_suite_id(corpus: EvalCorpusDocument, requested: str | None) -> str:
    if requested is not None:
        if not any(suite.id == requested for suite in corpus.suites):
            raise ValueError(f"Eval corpus does not contain suite {requested!r}.")
        return requested
    if len(corpus.suites) != 1:
        choices = ", ".join(suite.id for suite in corpus.suites)
        raise ValueError(f"--suite is required; available corpus suites: {choices}.")
    return corpus.suites[0].id


def _corpus_inspection_table(inspection: Any) -> str:
    lines = [
        f"Corpus: {inspection.revision}",
        f"Target: {inspection.target_key}",
        f"Suites: {inspection.suite_count}",
        f"Cases: {inspection.case_count}",
        f"Assertions: {inspection.assertion_count}",
        f"Expanded results: {inspection.expanded_assertion_result_count}",
        "",
    ]
    lines.extend(
        f"{suite.id}: {suite.case_count} case(s), {suite.assertion_count} assertion(s), "
        f"{suite.trials} trial(s), {suite.timeout_seconds}s timeout"
        for suite in inspection.suites
    )
    return "\n".join(lines) + "\n"


def _coerce_plan(value: Any) -> EvalPlan:
    from cayu.evals.execution import WorkflowEvalTarget
    from cayu.evals.runner import EvalPlan

    if type(value) is EvalPlan:
        if value.corpus_target is not None:
            return EvalPlan(
                corpus_target=value.corpus_target,
                execution_profile_policy=value.execution_profile_policy,
            )
        if value.workflow_target is not None:
            return EvalPlan(
                workflow_target=value.workflow_target,
                suite=value.suite,
                execution_profile_policy=value.execution_profile_policy,
                trial_policy=value.trial_policy,
            )
        return _validate_plan(value.app, value.suite, value.trial_policy)
    if type(value) is WorkflowEvalTarget:
        return EvalPlan(workflow_target=value)
    if isinstance(value, tuple | list) and len(value) == 2:
        app, suite = value
        return _validate_plan(app, suite)
    app = getattr(value, "app", None)
    suite = getattr(value, "suite", None)
    corpus_target = getattr(value, "corpus_target", None)
    workflow_target = getattr(value, "workflow_target", None)
    execution_profile_policy = getattr(value, "execution_profile_policy", None)
    trial_policy = getattr(value, "trial_policy", None)
    configured = sum((app is not None, corpus_target is not None, workflow_target is not None))
    if configured > 1:
        raise ValueError("Eval target cannot configure multiple execution target modes.")
    if workflow_target is not None:
        return _validate_workflow_plan(
            workflow_target, suite, execution_profile_policy, trial_policy
        )
    if app is not None or suite is not None:
        return _validate_plan(app, suite, trial_policy)
    if corpus_target is not None:
        return _validate_corpus_plan(corpus_target, execution_profile_policy, trial_policy)
    if isinstance(value, dict):
        has_direct = "app" in value
        has_corpus = "corpus_target" in value
        has_workflow = "workflow_target" in value
        if sum((has_direct, has_corpus, has_workflow)) > 1:
            raise ValueError("Eval target cannot configure multiple execution target modes.")
        if has_workflow:
            return _validate_workflow_plan(
                value["workflow_target"],
                value.get("suite"),
                value.get("execution_profile_policy"),
                value.get("trial_policy"),
            )
        if has_direct:
            return _validate_plan(value.get("app"), value.get("suite"), value.get("trial_policy"))
        if has_corpus:
            return _validate_corpus_plan(
                value["corpus_target"],
                value.get("execution_profile_policy"),
                value.get("trial_policy"),
            )
    raise TypeError(
        "Eval target must return EvalPlan, (CayuApp, EvalSuite), app/suite attributes, "
        "a corpus_target attribute, or a workflow_target attribute."
    )


def _validate_plan(app: Any, suite: Any, trial_policy: Any = None) -> EvalPlan:
    from cayu.applications import CayuApp
    from cayu.evals.runner import EvalPlan, EvalSuite

    if not isinstance(app, CayuApp):
        raise TypeError("Eval plan app must be a CayuApp.")
    if type(suite) is not EvalSuite:
        suite = EvalSuite.model_validate(suite)
    return EvalPlan(app=app, suite=suite, trial_policy=trial_policy)


def _validate_corpus_plan(
    target: Any, execution_profile_policy: Any = None, trial_policy: Any = None
) -> EvalPlan:
    from cayu.evals.execution import CorpusTarget
    from cayu.evals.runner import EvalPlan

    if type(target) is not CorpusTarget:
        raise TypeError("Eval plan corpus_target must be an exact CorpusTarget.")
    return EvalPlan(
        corpus_target=target,
        execution_profile_policy=execution_profile_policy,
        trial_policy=trial_policy,
    )


def _validate_workflow_plan(
    target: Any,
    suite: Any = None,
    execution_profile_policy: Any = None,
    trial_policy: Any = None,
) -> EvalPlan:
    from cayu.evals.execution import WorkflowEvalTarget
    from cayu.evals.runner import EvalPlan, EvalSuite

    if type(target) is not WorkflowEvalTarget:
        raise TypeError("Eval plan workflow_target must be an exact WorkflowEvalTarget.")
    if suite is not None and type(suite) is not EvalSuite:
        suite = EvalSuite.model_validate(suite)
    return EvalPlan(
        workflow_target=target,
        suite=suite,
        execution_profile_policy=execution_profile_policy,
        trial_policy=trial_policy,
    )


# Control characters a terminal would act on; line breaks and tabs stay.
_TERMINAL_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def _write_or_print(content: str, path: str | None) -> None:
    if path is None:
        # Reports repeat text from results (errors, reasons, outputs). A control character
        # reaches the terminal as a \uXXXX escape, which stays valid JSON (serialized with
        # ensure_ascii=False, JSON keeps C1 controls literal) and is inert in HTML and text.
        print(
            _TERMINAL_CONTROLS.sub(lambda match: f"\\u{ord(match.group()):04x}", content),
            end="",
        )
        return
    refuse_database_output(path)
    Path(path).write_text(content, encoding="utf-8")


def _reject_output_path_aliases(
    *,
    outputs: tuple[tuple[str, str | None], ...],
    protected: tuple[tuple[str, str | None], ...],
) -> None:
    selected_outputs = tuple((label, path) for label, path in outputs if path is not None)
    for index, (label, path) in enumerate(selected_outputs):
        for other_label, other_path in selected_outputs[index + 1 :]:
            if _paths_alias(path, other_path):
                raise ValueError(f"{label} and {other_label} must use different files.")
        for protected_label, protected_path in protected:
            if protected_path is not None and _paths_alias(path, protected_path):
                raise ValueError(f"{label} must not overwrite {protected_label}.")
    for label, path in selected_outputs:
        try:
            refuse_database_output(path)
        except OutputIsDatabase as exc:
            raise ValueError(f"{label} must not overwrite a database: {exc}.") from None
        except OSError as exc:
            raise ValueError(f"{label} can't be written: {exc}.") from None


def _paths_alias(first: str, second: str) -> bool:
    first_path = Path(first)
    second_path = Path(second)
    try:
        if (
            first_path.exists()
            and second_path.exists()
            and os.path.samefile(
                first_path,
                second_path,
            )
        ):
            return True
    except OSError:
        pass
    try:
        return first_path.resolve(strict=False) == second_path.resolve(strict=False)
    except OSError:
        return Path(os.path.abspath(first_path)) == Path(os.path.abspath(second_path))

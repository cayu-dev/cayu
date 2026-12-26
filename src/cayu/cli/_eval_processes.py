"""Fresh-process execution for trusted native direct eval target factories."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import signal
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from cayu.budgets.pricing import PriceBook
from cayu.build_provenance import current_runtime_build_provenance
from cayu.cli._eval_memory_key import MEMORY_EVIDENCE_KEY_METADATA
from cayu.cli._eval_output import metadata_has_room, require_metadata_room
from cayu.cli._eval_process_reporting import (
    ReportedProcessEvalRun,
    combine_worker_reports,
    save_worker_report,
)
from cayu.cli.project_control_plane import project_eval_price_book
from cayu.evals._admission import (
    LaunchAdmission,
    LaunchScheduling,
    LaunchSchedulingSummary,
    admission_scope,
    summarize_scheduling,
    validate_stagger_seconds,
)
from cayu.evals._inspection_documents import write_process_document as _write_json
from cayu.evals._process_progress import ProcessEvalProgress
from cayu.evals.capacity import EVAL_MAX_CONCURRENCY
from cayu.evals.corpus import pricing_profile_identity
from cayu.evals.models import EvalRun, aggregate_eval_score, aggregate_eval_status
from cayu.evals.reporting import eval_run_to_json
from cayu.evals.runner import EvalPlan, EvalSuite, run_eval_suite, run_workflow_eval_suite
from cayu.evals.trial_policy import EvalSuiteTrialPolicyV1
from cayu.runtime._process_workers import (
    ProcessWorkerCommand,
    process_worker_environment,
    supervise_process_workers,
    supervisor_watchdog,
    watch_supervisor,
)

_MAX_DOCUMENT_BYTES = 64 * 1024 * 1024
_METADATA_KEY = "cayu_process_execution"


def _read_json(path: Path):
    with path.open("rb") as stream:
        data = stream.read(_MAX_DOCUMENT_BYTES + 1)
    if len(data) > _MAX_DOCUMENT_BYTES:
        raise ValueError("Process eval document exceeds its 64 MiB bound.")
    return json.loads(data)


def _worker_price_book(plan: EvalPlan) -> PriceBook | None:
    """The book a worker's runs are priced with, which joins its plan identity.

    A workflow target prices with its own book; an app plan with the project's
    ``[tool.cayu.evals] price_book``, read from the project root workers run in.
    """

    if plan.workflow_target is not None:
        return plan.workflow_target.price_book
    return project_eval_price_book(Path.cwd())


async def _plan_identity(plan: EvalPlan, price_book: PriceBook | None) -> dict:
    if plan.suite is None or plan.corpus_target is not None:
        raise ValueError("Process execution currently requires a native direct EvalSuite.")
    for key in (_METADATA_KEY, "cayu_launch_scheduling", MEMORY_EVIDENCE_KEY_METADATA):
        if key in plan.suite.metadata:
            raise ValueError(f"Suite metadata reserves {key!r} for process provenance.")
    target = plan.workflow_target
    app = target.app if target is not None else plan.app
    if app is None:
        raise ValueError("Process eval requires an application.")
    if target is not None and target.instance_scope.value != "per_trial":
        raise ValueError("Process workflow eval requires per_trial instance scope.")
    cases = []
    for case in plan.suite.cases:
        assertions = []
        for assertion in case.assertions:
            cls = type(assertion)
            revision = assertion.assertion_revision
            definition = None
            if revision is None:
                if cls.__module__ != "cayu.evals.assertions":
                    raise ValueError(
                        "Custom assertions in process evals require assertion_revision."
                    )
                # Built-in declarative assertions may use JSON-representable state.
                # Do not pickle or guess at arbitrary application objects.
                try:
                    definition = json.loads(json.dumps(vars(assertion), allow_nan=False))
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Assertion {cls.__name__} has no process-portable definition."
                    ) from exc
            assertions.append(
                {
                    "type": f"{cls.__module__}:{cls.__qualname__}",
                    "name": assertion.name,
                    "revision": revision,
                    "definition": definition,
                }
            )
        cases.append(
            {
                "id": case.id,
                "request": case.request.model_dump(mode="json"),
                "assertions": assertions,
                "metadata": case.metadata,
            }
        )
    requests = (
        [target.request_base] if target is not None else [c.request for c in plan.suite.cases]
    )
    profiles = [await app.inspect_run_execution_profile(request) for request in requests]
    material = {
        "suite_id": plan.suite.id,
        "metadata": plan.suite.metadata,
        "cases": cases,
        "application": app.describe().fingerprint,
        "target": None if target is None else target.identity().model_dump(mode="json"),
        "profiles": profiles,
        "pricing": None if price_book is None else pricing_profile_identity(price_book).fingerprint,
    }
    fingerprint = hashlib.sha256(
        json.dumps(material, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    return {
        "fingerprint": fingerprint,
        "suite_id": plan.suite.id,
        "case_ids": [case.id for case in plan.suite.cases],
        "metadata": plan.suite.metadata,
    }


def _process_evidence(identity: dict, max_concurrency: int, workers: list[dict]) -> dict:
    return {
        _METADATA_KEY: {
            "schema_version": 1,
            "plan_fingerprint": identity["fingerprint"],
            "max_concurrency": max_concurrency,
            "workers": workers,
        }
    }


def _process_run_metadata(
    identity: dict,
    scheduling: LaunchSchedulingSummary,
    max_concurrency: int,
    workers: list[dict],
) -> dict:
    """The run's metadata, without each worker's case ids when they don't fit in it."""

    evidence = _process_evidence(identity, max_concurrency, workers)
    if not metadata_has_room({**identity["metadata"], **evidence}):
        print(
            "cayu eval run: the result leaves out which cases each worker ran, because the list "
            "is too long for run metadata; the process directory's result-N.json files have it.",
            file=sys.stderr,
        )
        evidence = _process_evidence(
            identity,
            max_concurrency,
            [
                {key: value for key, value in worker.items() if key != "case_ids"}
                for worker in workers
            ],
        )
    return {
        **identity["metadata"],
        "cayu_launch_scheduling": scheduling.model_dump(mode="json"),
        **evidence,
    }


async def run_process_eval(
    *,
    target: str,
    project_root: Path,
    directory: Path,
    processes: int,
    max_concurrency: int,
    case_timeout_seconds: float | None,
    stagger_seconds: float = 0,
    reporting: bool = False,
    reporting_context: dict | None = None,
    startup_timeout_seconds: float = 120,
    shutdown_grace_seconds: float = 30,
) -> EvalRun | ReportedProcessEvalRun:
    stagger_seconds = validate_stagger_seconds(stagger_seconds)
    if os.name != "posix":
        raise ValueError("Multi-process Cayu execution currently requires POSIX.")
    if type(processes) is not int or not 1 <= processes <= 256:
        raise ValueError("processes must be between 1 and 256.")
    if type(max_concurrency) is not int or not 1 <= max_concurrency <= EVAL_MAX_CONCURRENCY:
        raise ValueError(f"max_concurrency must be between 1 and {EVAL_MAX_CONCURRENCY}.")
    from math import isfinite

    for value in (case_timeout_seconds, startup_timeout_seconds, shutdown_grace_seconds):
        if value is not None and (not isfinite(value) or value <= 0):
            raise ValueError("Process eval timeouts must be finite and positive.")
    count = min(processes, max_concurrency)
    directory = directory.resolve()
    directory.mkdir(mode=0o700, parents=True, exist_ok=False)
    launch_id = str(uuid4())
    started_at = datetime.now(UTC)
    manifest = {
        "schema_version": 3,
        "launch_id": launch_id,
        "started_at": started_at.isoformat(),
        "supervisor_pid": os.getpid(),
        "automatic_replay": False,
        "python_version": sys.version.split()[0],
        "runtime_build_provenance": current_runtime_build_provenance().model_dump(mode="json"),
        "target": target,
        "processes": count,
        "max_concurrency": max_concurrency,
        "case_timeout_seconds": case_timeout_seconds,
        "stagger_seconds": stagger_seconds,
        "startup_timeout_seconds": startup_timeout_seconds,
        "shutdown_grace_seconds": shutdown_grace_seconds,
    }
    context_json = ""
    if reporting:
        manifest["reporting"] = True
        context_json = json.dumps(reporting_context, sort_keys=True, separators=(",", ":"))
        manifest["reporting_context_hash"] = hashlib.sha256(context_json.encode()).hexdigest()
    _write_json(directory / "launch.json", manifest)
    print(f"Eval process launch {launch_id}: {directory}", file=sys.stderr, flush=True)
    commands = [
        ProcessWorkerCommand(
            argv=(sys.executable, "-m", "cayu.cli._eval_processes", str(directory), str(index)),
            cwd=project_root,
            environment={
                **process_worker_environment(index, count),
                **({"CAYU_EVAL_REPORT_CONTEXT": context_json} if reporting else {}),
            },
            log_path=directory / f"worker-{index}.log",
        )
        for index in range(count)
    ]
    identity = None
    assignments = []

    async def admit(children) -> None:
        nonlocal identity, assignments
        async with asyncio.timeout(startup_timeout_seconds):
            paths = [directory / f"ready-{index}.json" for index in range(count)]
            while not all(path.is_file() for path in paths):
                if any(child.returncode is not None for child in children):
                    raise RuntimeError("An eval worker exited during admission.")
                await asyncio.sleep(0.02)
            prepared = [_read_json(path) for path in paths]
            for item in prepared:
                if "trial_count" in item:
                    raise ValueError(
                        f"The plan's trial_policy asks for {item['trial_count']} trials per case, "
                        "and process execution runs each case once; omit --processes. "
                        "Nothing dispatched."
                    )
            identity = prepared[0]["identity"]
            for index, item in enumerate(prepared):
                if (
                    item["launch_id"] != launch_id
                    or item["index"] != index
                    or item["pid"] != children[index].pid
                    or item["identity"] != identity
                ):
                    raise RuntimeError(
                        "Eval worker target/case admission differs; nothing dispatched."
                    )
            # Worker rows as long as any: process ids and run ids have a fixed longest form.
            rows = [
                {"index": index, "pid": sys.maxsize, "run_id": f"eval_run_{uuid4()}"}
                for index in range(count)
            ]
            require_metadata_room(
                {**identity["metadata"], **_process_evidence(identity, max_concurrency, rows)}
            )
            from cayu.evals._process_claims import initialize_claims

            initialize_claims(directory, manifest, identity)
            assignments = [[] for _ in range(count)]
            _write_json(
                directory / "start.json",
                {
                    "launch_id": launch_id,
                    "fingerprint": identity["fingerprint"],
                    "assignments": assignments,
                    "scheduling": "dynamic_claims",
                },
            )

    try:
        outcome = await supervise_process_workers(
            commands,
            shutdown_grace_seconds=shutdown_grace_seconds + 1,
            ready=admit,
        )
        if outcome.exit_code:
            raise RuntimeError(
                f"Process eval incomplete (exit {outcome.exit_code}); "
                f"worker evidence retained in {directory}. No automatic replay."
            )
        if identity is None:
            raise RuntimeError("Process eval never reached admission.")
        from types import SimpleNamespace

        from cayu.evals._inspection_documents import ProcessDocuments
        from cayu.evals._process_claims import read_claim_results, validate_claims

        claims = validate_claims(
            _read_json(directory / "claims.json"),
            SimpleNamespace(**manifest),
            SimpleNamespace(**identity),
        )
        if any(row["state"] != "completed" for row in claims["cases"]):
            raise RuntimeError("Process eval retains incomplete case claims; no automatic replay")
        committed_runs = read_claim_results(
            ProcessDocuments(directory),
            claims["cases"],
            SimpleNamespace(**identity),
            max_concurrency,
        )
        committed_cases = {case.case_id: case for run in committed_runs for case in run.cases}
        assignments = [
            [row["case_id"] for row in claims["cases"] if row["worker"] == index]
            for index in range(count)
        ]
        cases = {}
        provenance = []
        admissions = []
        for index, expected in enumerate(assignments):
            if not expected:
                continue
            run = EvalRun.model_validate(_read_json(directory / f"result-{index}.json"))
            if (
                [case.case_id for case in run.cases] != expected
                or run.suite_id != identity["suite_id"]
                or run.metadata != identity["metadata"]
                or run.run_contract is not None
            ):
                raise RuntimeError("Eval worker result does not match its admitted cases.")
            worker_scheduling = LaunchScheduling.model_validate(
                _read_json(directory / f"admissions-{index}.json")
            )
            if worker_scheduling.stagger_seconds != stagger_seconds or sorted(
                (item.case_id, item.trial_number) for item in worker_scheduling.admissions
            ) != sorted((case_id, 1) for case_id in expected):
                raise RuntimeError("Eval worker scheduling does not match its assigned cases.")
            admissions.extend(worker_scheduling.admissions)
            for case in run.cases:
                if case.model_dump(mode="json") != committed_cases[case.case_id].model_dump(
                    mode="json"
                ):
                    raise RuntimeError("Worker aggregate differs from committed case results")
                if case.case_id in cases:
                    raise RuntimeError("Duplicate case in process eval results.")
                cases[case.case_id] = case
            provenance.append(
                {
                    "index": index,
                    "pid": outcome.pids[index],
                    "run_id": run.run_id,
                    "case_ids": expected,
                }
            )
        if set(cases) != set(identity["case_ids"]):
            raise RuntimeError("Process eval results are incomplete.")
        scheduling = LaunchScheduling(
            stagger_seconds=stagger_seconds,
            admissions=tuple(sorted(admissions, key=lambda item: item.monotonic_seconds)),
        )
        ordered = tuple(cases[key] for key in identity["case_ids"])
        completed_at = datetime.now(UTC)
        result = EvalRun(
            run_id=launch_id,
            suite_id=identity["suite_id"],
            cases=ordered,
            status=aggregate_eval_status(case.status for case in ordered),
            score=aggregate_eval_score(case.score for case in ordered),
            started_at=started_at,
            completed_at=completed_at,
            duration_ms=int((completed_at - started_at).total_seconds() * 1000),
            metadata=_process_run_metadata(
                identity, summarize_scheduling(scheduling), max_concurrency, provenance
            ),
        )
        _write_json(directory / "completed.json", {"launch_id": launch_id})
        if reporting:
            return ReportedProcessEvalRun(
                result, combine_worker_reports(directory, assignments, launch_id, result)
            )
        return result
    except BaseException as exc:
        _write_json(
            directory / "incomplete.json",
            {
                "launch_id": launch_id,
                "exception_type": type(exc).__name__,
                "automatic_replay": False,
            },
        )
        raise


async def _worker(directory: Path, index: int) -> None:
    from cayu.cli.evals import _load_eval_plan

    launch = _read_json(directory / "launch.json")
    current = asyncio.current_task()
    assert current is not None
    loop = asyncio.get_running_loop()
    stop_requested = False

    def stop(_signum: int) -> None:
        nonlocal stop_requested
        if stop_requested:
            return
        stop_requested = True
        current.cancel()
        loop.call_later(launch["shutdown_grace_seconds"], os._exit, 124)

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, stop, sig)
    watcher = asyncio.create_task(watch_supervisor(stop))
    try:
        plan = await _load_eval_plan(launch["target"], label="Process eval target")
        price_book = _worker_price_book(plan)
        identity = await _plan_identity(plan, price_book)
        _write_json(
            directory / f"ready-{index}.json",
            {
                "launch_id": launch["launch_id"],
                "index": index,
                "pid": os.getpid(),
                "identity": identity,
                # The launching process refuses it, where the person sees why.
                **(
                    {"trial_count": plan.trial_policy.trial_count}
                    if plan.trial_policy is not None and plan.trial_policy.trial_count > 1
                    else {}
                ),
            },
        )
        async with asyncio.timeout(launch["startup_timeout_seconds"]):
            while not (directory / "start.json").exists():
                await asyncio.sleep(0.02)
        admission = _read_json(directory / "start.json")
        if (
            admission["launch_id"] != launch["launch_id"]
            or admission["fingerprint"] != identity["fingerprint"]
        ):
            raise RuntimeError("Process eval admission identity changed.")
        assert plan.suite is not None
        if launch["schema_version"] == 3:
            if admission.get("scheduling") != "dynamic_claims" or any(admission["assignments"]):
                raise RuntimeError("Dynamic case launch has inconsistent admission")
            await _dynamic_worker(directory, index, launch, identity, plan, price_book)
            return
        assigned = admission["assignments"][index]
        expected = identity["case_ids"][index :: launch["processes"]]
        if assigned != expected:
            raise RuntimeError("Process eval case assignment changed.")
        if not assigned:
            return
        by_id = {case.id: case for case in plan.suite.cases}
        suite = EvalSuite(
            id=plan.suite.id,
            cases=[by_id[key] for key in assigned],
            metadata=plan.suite.metadata,
        )
        base, extra = divmod(launch["max_concurrency"], launch["processes"])
        capacity = base + (index < extra)
        policy = EvalSuiteTrialPolicyV1.create(
            trial_count=1,
            max_concurrency=launch["max_concurrency"],
        )
        progress = ProcessEvalProgress(
            directory,
            launch_id=launch["launch_id"],
            index=index,
            fingerprint=identity["fingerprint"],
            case_ids=tuple(assigned),
        )
        pacing = LaunchAdmission(
            launch.get("stagger_seconds", 0), directory=directory, worker=index
        )
        with progress.activate(), admission_scope(pacing):
            if plan.workflow_target is not None:
                result = await run_workflow_eval_suite(
                    plan.workflow_target,
                    suite,
                    max_concurrency=capacity,
                    case_timeout_seconds=launch["case_timeout_seconds"],
                    trial_policy=policy,
                )
            else:
                assert plan.app is not None
                result = await run_eval_suite(
                    plan.app,
                    suite,
                    max_concurrency=capacity,
                    case_timeout_seconds=launch["case_timeout_seconds"],
                    trial_policy=policy,
                    price_book=price_book,
                )
            if await _plan_identity(plan, price_book) != identity:
                raise RuntimeError("Process eval target changed during execution.")
            _write_json(directory / f"result-{index}.json", json.loads(eval_run_to_json(result)))
            save_worker_report(directory, index, launch, plan, result)
    finally:
        watcher.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher


async def _dynamic_worker(directory, index, launch, identity, plan, price_book):
    from types import SimpleNamespace

    from cayu.evals._inspection_documents import ProcessDocuments
    from cayu.evals._process_claims import (
        ProcessClaims,
        combine_claim_results,
        read_claim_results,
        validate_claims,
    )
    from cayu.evals.runner import _run_workflow_eval_suite, _WorkflowInstanceTracker

    claims = ProcessClaims(
        directory, launch_id=launch["launch_id"], fingerprint=identity["fingerprint"], worker=index
    )
    by_id = {case.id: case for case in plan.suite.cases}
    base, extra = divmod(launch["max_concurrency"], launch["processes"])
    capacity = base + (index < extra)
    policy = EvalSuiteTrialPolicyV1.create(trial_count=1, max_concurrency=launch["max_concurrency"])
    progress = ProcessEvalProgress(
        directory,
        launch_id=launch["launch_id"],
        index=index,
        fingerprint=identity["fingerprint"],
        case_ids=tuple(by_id),
    )
    pacing = LaunchAdmission(launch.get("stagger_seconds", 0), directory=directory, worker=index)

    # One ownership history covers sequential claims and every concurrent slot.
    workflow_instance_tracker = (
        None
        if plan.workflow_target is None
        else _WorkflowInstanceTracker(plan.workflow_target.instance_scope.value)
    )

    async def run_case(suite):
        if plan.workflow_target is not None:
            return await _run_workflow_eval_suite(
                plan.workflow_target,
                suite,
                workflow_instance_tracker=workflow_instance_tracker,
                max_concurrency=1,
                case_timeout_seconds=launch["case_timeout_seconds"],
                trial_policy=policy,
            )
        assert plan.app is not None
        return await run_eval_suite(
            plan.app,
            suite,
            max_concurrency=1,
            case_timeout_seconds=launch["case_timeout_seconds"],
            trial_policy=policy,
            price_book=price_book,
        )

    worker_task = asyncio.current_task()
    assert worker_task is not None

    async def slot_loop(slot):
        slot_task = asyncio.current_task()
        assert slot_task is not None
        case_id = None

        def check_cancelled():
            # An awaited case may suppress cancellation during settlement. The
            # long-lived owners still retain the request and must stop dispatch.
            if slot_task.cancelling() or worker_task.cancelling():
                raise asyncio.CancelledError

        try:
            while True:
                check_cancelled()
                case_id = await claims.claim(slot)
                if case_id is None:
                    return
                suite = EvalSuite(
                    id=plan.suite.id, cases=[by_id[case_id]], metadata=plan.suite.metadata
                )
                check_cancelled()
                await claims.dispatch(case_id, slot)
                check_cancelled()
                # TaskGroup failures can leave cancellation counts on Python
                # 3.11/3.12. Keep those counts local to this case, while ordinary
                # await propagation still cancels and settles it with its owner.
                result = await asyncio.create_task(run_case(suite))
                check_cancelled()
                if await _plan_identity(plan, price_book) != identity:
                    raise RuntimeError("Process eval target changed during execution")
                await claims.complete(case_id, slot, result)
                case_id = None
        except asyncio.CancelledError as error:
            diagnostic = (
                f"Process eval slot cancelled: worker={index}, slot={slot}, "
                f"outstanding_claim={case_id!r}; no automatic replay."
            )
            print(diagnostic, file=sys.stderr, flush=True)
            # TaskGroup otherwise accepts a cancelled slot as normal completion.
            # Preserve caller/sibling shutdown, but surface independent slot loss.
            if not worker_task.cancelling():
                raise RuntimeError(diagnostic) from error
            raise

    with progress.activate(), admission_scope(pacing):
        async with asyncio.TaskGroup() as group:
            for slot in range(capacity):
                group.create_task(slot_loop(slot))
    documents = ProcessDocuments(directory)
    snapshot = validate_claims(
        documents.read("claims.json", required=True),
        SimpleNamespace(**launch),
        SimpleNamespace(**identity),
    )
    rows = [row for row in snapshot["cases"] if row["worker"] == index]
    result = combine_claim_results(
        read_claim_results(documents, rows, SimpleNamespace(**identity), launch["max_concurrency"]),
        str(uuid4()),
    )
    if result is not None:
        _write_json(directory / f"result-{index}.json", result.model_dump(mode="json"))
        save_worker_report(directory, index, launch, plan, result)


if __name__ == "__main__":
    try:
        launch_directory = Path(sys.argv[1])
        grace = _read_json(launch_directory / "launch.json")["shutdown_grace_seconds"]
        with supervisor_watchdog(grace):
            asyncio.run(_worker(launch_directory, int(sys.argv[2])))
    except BaseException as error:
        print(f"Process eval worker failed ({type(error).__name__}).", file=sys.stderr)
        sys.exit(2)

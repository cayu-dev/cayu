"""`cayu cloud compass`: enroll an Agent in Compass and review what it finds.

The commands mirror Cayu Cloud's operator `compass` commands and call the same
customer API routes (`/v1/compass/agents/...`, and the paged `/v1/compass/findings` and
`/v1/compass/passes`) with the `cayu cloud login` (or a selected context's API key). Compass routes need a developer or an organization
administrator. `grants` (`_cloud_compass_grants`) reads and decides the grants Compass
proposes. `model-runs` and `probe` (`_cloud_compass_probes`) let a signed-in person allow
Compass to run the model on an Agent and plan, start and read probes. Writes take
`--idempotency-key`; without one a fresh key is chosen
and printed, on an error too, so a write whose answer was lost can be repeated
with it.

`verify` and `pass` on a disabled enrollment are refused by Compass with 409 `disabled`, which
Cloud passes on with a message about the request's state; the command keeps the code and says
instead that the enrollment is disabled and that `enroll` enables it again (`_disabled`).

An enrollment lets Compass read the Agent's sessions and prepare findings and missions, never
run the model: a person starts a fork that does. `enroll` no longer takes `--allow-model-runs`
or `--fork-budget-usd`, and refuses either one, before anything is sent, saying so. `show` and
`agents` print what Cloud answers, so an enrollment saved before keeps showing that it allowed
model runs until it is saved again.

Turning continuous improvement off pauses the Organization's own Compass and its enrollments,
and turning it on brings them back as they were. Meanwhile Cloud refuses every Compass call,
enrolling included, with 409 `compass_paused`, and `agents` and `show` answer from Cloud's own
records with `compass_error` `paused` and each enrollment's `paused` (why, the feature, who
changed it and when). Both print Cloud's JSON as it is and say on standard error, in plain
words, that Compass is paused and how it comes back (`paused_notes`). A Cloud from before
pausing sends neither field, and nothing more is said.
"""

from __future__ import annotations

import argparse
import secrets
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import quote

from cayu.cli import _cloud_compass_findings as findings_cli
from cayu.cli import _cloud_compass_grants as grants_cli
from cayu.cli import _cloud_compass_passes as passes_cli
from cayu.cli import _cloud_compass_probes as probes_cli
from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_features import _reworded, resume_command
from cayu.cli._cloud_mission_cost import MISSION_COST_NOTE
from cayu.cli._cloud_settings import _cell
from cayu.cli._output import terminal_safe

WAIT_DEFAULT_POLL_SECONDS = 5.0
WAIT_DEFAULT_SECONDS = 30 * 60.0
# A job's statuses once Compass's worker has finished with it; `failed` carries its `error`.
_JOB_FAILED = "failed"
_JOB_ENDED = frozenset({"succeeded", _JOB_FAILED})
# `enroll` options and the request fields they set; an option left out takes Cloud's default.
_ENROLL_FIELDS = (
    ("agents", "agents"),
    ("max_forks", "max_forks"),
    ("min_runs", "min_runs"),
    ("lookback_days", "lookback_days"),
    ("mission_budget_usd", "mission_budget_usd"),
    ("monthly_budget_usd", "monthly_budget_usd"),
    ("release", "release_id"),
    ("api_path", "api_path"),
)
# `enroll` options that let Compass run the model, which Cloud no longer takes.
_RETIRED_ENROLL_OPTIONS = ("--allow-model-runs", "--fork-budget-usd")
_RETIRED_MODEL_RUNS = (
    "An enrollment can't allow model runs: it lets Compass read and prepare only, and a person "
    "starts a fork that runs the model. Enroll without {options}."
)
# What `agents` and `show` say when Cloud answers from its own records because the
# Organization's Compass is paused (`compass_error` `paused`).
_COMPASS_PAUSED = (
    "Compass is paused because continuous improvement is turned off for this Organization, so "
    "this is Cayu Cloud's own record of each enrollment, without Compass's counts and passes. "
    "Nothing about an enrollment is lost: each comes back as it was when an Organization admin "
    "turns the feature on again ({command})."
)
# `findings accept` options, which set the request fields of the same names.
_ACCEPT_TEXT = ("note", "requirement", "hypothesis", "expected_effect", "risk")
_MISSION_STATUSES = ("ready", "starting", "started", "failed", "unknown", "ended")
# `withdrawn` and `resolved` are Compass retiring a finding that no longer holds; `findings list`
# leaves them out unless --status names one.
_FINDING_STATUSES = ("proposed", "accepted", "dismissed", "withdrawn", "resolved")
# `findings dismiss` options that pick findings by what they are rather than by id.
_BULK_OPTIONS = ("rule", "agent", "dimension", "min_score", "tool")


class CompassWriteError(CloudApiError):
    """A refused or unanswered Compass write, with the key to repeat it under, and the jobs
    it queued when only waiting for them failed."""

    def __init__(
        self,
        error: CloudApiError,
        *,
        idempotency_key: str,
        job_ids: list[str] | None = None,
        details: dict[str, object] | None = None,
    ) -> None:
        super().__init__(
            error.category,
            str(error),
            status_code=error.status_code,
            detail=error.detail,
            code=error.code,
            rejected_fields=error.rejected_fields,
            body=error.body,
            transport_error=error.transport_error,
            request=error.request,
            retry_after=error.retry_after,
            validation_messages=error.validation_messages,
        )
        self.idempotency_key = idempotency_key
        self.details: dict[str, object] = {"idempotency_key": idempotency_key}
        if job_ids:
            self.details["job_ids"] = job_ids
        self.details.update(details or {})


def add_compass_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
    *,
    application: Callable[[str], str],
    seconds: Callable[[str], float],
) -> None:
    """Add `compass` to `cayu cloud`; ``application`` and ``seconds`` parse those arguments."""

    compass = commands.add_parser(
        "compass",
        help="Enroll Agents in Compass and review its findings.",
        description=(
            "Enroll an Agent in Compass, which watches how it runs and proposes changes a "
            "person accepts or dismisses. Needs a developer or organization administrator."
        ),
    )
    actions = compass.add_subparsers(dest="compass_command", required=True)
    actions.add_parser("agents", description="Every Agent, with its Compass enrollment.")
    actions.add_parser(
        "show", description="One Agent's enrollment, schedule, recent passes and counts."
    ).add_argument("application", type=application)

    enroll = actions.add_parser(
        "enroll",
        description=(
            "Enroll an Agent, or change its enrollment. Compass judges findings by the "
            "objectives the Agent's Release declares under [tool.cayu.improvement] "
            "(`cayu guide evals-production#objectives-for-compass`). Each enroll sets the "
            "whole enrollment: options left out take Cloud's defaults. An enrollment lets "
            "Compass read and prepare findings and missions, never run the model: a person "
            "starts a fork that does."
        ),
    )
    enroll.add_argument("application", type=application)
    enroll.add_argument(
        "--agent",
        action="append",
        dest="agents",
        required=True,
        metavar="NAME",
        help=(
            "A Cayu agent inside the Agent that Compass watches; repeat for each. Each "
            "must be one the Agent registers: an Agent whose fork controller names another "
            "doesn't start. Name every agent to keep: one left out is no longer watched."
        ),
    )
    # Retired: an enrollment lets Compass read and prepare only, so Cloud refuses both. They stay
    # hidden so a script that still passes one is told why, before anything is sent.
    enroll.add_argument(
        "--allow-model-runs", action="store_const", const=True, help=argparse.SUPPRESS
    )
    enroll.add_argument("--fork-budget-usd", help=argparse.SUPPRESS)
    enroll.set_defaults(_cloud_preflight=refuse_retired_enroll_options)
    enroll.add_argument(
        "--max-forks",
        type=int,
        help="Forks Compass may open; left out, Cayu Cloud decides.",
    )
    enroll.add_argument(
        "--min-runs",
        type=int,
        help="Runs a step needs before a finding rests on it; left out, Cayu Cloud decides.",
    )
    enroll.add_argument(
        "--lookback-days",
        type=int,
        help="The window each pass reads, in days; left out, Cayu Cloud decides.",
    )
    enroll.add_argument(
        "--mission-budget-usd",
        help=(
            "Highest stop limit Compass can request for one mission, in US dollars. "
            f"{MISSION_COST_NOTE} "
            "If omitted, Cloud uses the default when available. Above the ceiling an admin sets (`cayu cloud "
            "organizations limits show`), Cloud refuses the enrollment."
        ),
    )
    enroll.add_argument(
        "--monthly-budget-usd",
        help=(
            "Compass checks this calendar month's budget for room for another mission. "
            "Set this to at least one mission's budget."
        ),
    )
    enroll.add_argument(
        "--release", help="The Release whose objectives judge findings (default: the selected one)."
    )
    enroll.add_argument(
        "--api-path",
        choices=("/api", "/cayu/api"),
        help=(
            "Where the Agent serves the Cayu API: /api under cayu serve (the default), "
            "/cayu/api when it mounts Cayu with mount_cayu."
        ),
    )
    enroll.add_argument("--idempotency-key")

    actions.add_parser(
        "disable",
        description="Disable the Agent's enrollment and remove Compass's fork controller from it.",
    ).add_argument("application", type=application)

    for name, what in (
        ("verify", "Ask Compass to check the Agent's consent again."),
        ("pass", "Ask Compass for a pass over the schedule's window now."),
    ):
        job = actions.add_parser(
            name,
            description=(
                f"{what} Prints the first job Compass queued, with one per watched agent in jobs."
            ),
        )
        job.add_argument("application", type=application)
        job.add_argument("--agent", help="Only this watched agent (default: every one).")
        job.add_argument("--idempotency-key")
        job.add_argument(
            "--wait",
            action="store_true",
            help=(
                "Wait until every job succeeds or fails, and print them then; a failed job "
                "fails the command with its error."
            ),
        )
        job.add_argument("--poll-seconds", type=seconds, default=WAIT_DEFAULT_POLL_SECONDS)
        job.add_argument("--wait-seconds", type=seconds, default=WAIT_DEFAULT_SECONDS)

    show_job = actions.add_parser("job", description="One verify or pass job of the Agent's.")
    show_job.add_argument("application", type=application)
    show_job.add_argument("job_id")

    missions = actions.add_parser(
        "missions",
        description=(
            "The Compound missions Compass made ready, newest first, each with Cloud's start "
            "of it, and why Cloud starts none of the Agent's now, if it doesn't."
        ),
    )
    missions.add_argument("application", type=application)
    missions.add_argument("--status", choices=_MISSION_STATUSES)

    passes = actions.add_parser("passes", description="The passes Compass made over the Agent.")
    pass_actions = passes.add_subparsers(dest="passes_command", required=True)
    pass_listing = pass_actions.add_parser(
        "list",
        description=(
            "Every pass Compass made over the Agent, newest first, a page at a time: when it "
            "ran, the sessions it read, the findings it proposed and left waiting, and the "
            "mission it made ready, or why it made none."
        ),
    )
    pass_listing.add_argument("application", type=application)
    passes_cli.add_passes_arguments(pass_listing)

    grants_cli.add_grants_parser(actions, application=application)
    probes_cli.add_model_runs_parser(actions, application=application)
    probes_cli.add_probe_parser(
        actions,
        application=application,
        seconds=seconds,
        poll_seconds=WAIT_DEFAULT_POLL_SECONDS,
        wait_seconds=WAIT_DEFAULT_SECONDS,
    )

    findings = actions.add_parser("findings", description="What Compass found, and its review.")
    finding_actions = findings.add_subparsers(dest="findings_command", required=True)
    listing = finding_actions.add_parser(
        "list",
        description=(
            "Findings, strongest first, narrowed by the options given; --summary counts them "
            "by rule and tool instead. Narrowed by no more than --status and --kind, --limit "
            "and --cursor page them: the answer's next_cursor goes on after the last one."
        ),
    )
    listing.add_argument("application", type=application)
    listing.add_argument("--status", choices=_FINDING_STATUSES)
    findings_cli.add_filter_arguments(listing)
    findings_cli.add_list_arguments(listing)
    findings_cli.add_output_argument(listing)
    for name, what in (
        ("show", "One finding."),
        ("accept", "Accept a finding, optionally sharpening it."),
        (
            "dismiss",
            "Dismiss a finding, saying why; or, with --rule instead of FINDING_ID, every "
            "proposed finding of that rule (narrowed by the other options). A bulk dismiss "
            "shows what it will dismiss and asks first, unless --yes. Findings already "
            "reviewed are left as they are, so repeating it dismisses nothing more.",
        ),
    ):
        finding = finding_actions.add_parser(name, description=what)
        finding.add_argument("application", type=application)
        finding.add_argument("finding_id", nargs="?" if name == "dismiss" else None)
        if name == "accept":
            for option in _ACCEPT_TEXT:
                finding.add_argument(f"--{option.replace('_', '-')}")
            finding.add_argument(
                "--anatomy",
                action="append",
                dest="affected_anatomy",
                metavar="PATH",
                help="A part of the Agent the finding affects; repeat for each.",
            )
            finding.add_argument(
                "--case",
                action="append",
                dest="development_cases",
                metavar="CASE_ID",
                help="An Arena development case the finding cites; repeat for each.",
            )
        if name == "dismiss":
            finding.add_argument("--note", required=True)
            findings_cli.add_filter_arguments(finding)
            finding.add_argument(
                "--yes", action="store_true", help="Dismiss them without asking first."
            )
            findings_cli.add_output_argument(finding)
        if name != "show":
            finding.add_argument("--idempotency-key")
    sessions = finding_actions.add_parser(
        "sessions",
        description=(
            "Every session behind a finding, across every pass, latest first: when each last "
            "showed it and the Release it ran on. A finding cites only some of them; this lists "
            "them all (--limit for fewer)."
        ),
    )
    sessions.add_argument("application", type=application)
    sessions.add_argument("finding_id")
    sessions.add_argument(
        "--limit",
        type=findings_cli._positive,
        help="List at most this many, the latest first (default: every one).",
    )


def refuse_retired_enroll_options(arguments: argparse.Namespace) -> None:
    """Refuse `--allow-model-runs` and `--fork-budget-usd` before anything is sent."""

    given = [
        option
        for option in _RETIRED_ENROLL_OPTIONS
        if getattr(arguments, option.removeprefix("--").replace("-", "_")) is not None
    ]
    if given:
        raise ValueError(_RETIRED_MODEL_RUNS.format(options=" and ".join(given)))


def _agent_path(application: str) -> str:
    return f"/v1/compass/agents/{quote(application, safe='')}"


def compass_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    is_transient: Callable[[CloudApiError], bool],
    transient_limit: int,
    validate_wait: Callable[[float, float], None],
    recovery_arguments: Sequence[str] = (),
) -> dict[str, Any]:
    """Run one `cayu cloud compass` command and return its JSON answer. ``recovery_arguments``
    are the command's own ``--context``, ``--api-key-file`` and ``--organization``, which a
    command it suggests keeps, so a copied one acts where this one read."""

    try:
        return _run(
            arguments,
            client=client,
            is_transient=is_transient,
            transient_limit=transient_limit,
            validate_wait=validate_wait,
            recovery_arguments=recovery_arguments,
        )
    except CloudApiError as exc:
        raise _paused_here(exc, recovery_arguments) or _invalid_here(exc) or exc from None


def _invalid_here(exc: CloudApiError) -> CloudApiError | None:
    """Cloud's validation refusal (an HTTP 422 with no code) in its own words: the CLI sends a
    value as the person gave it, so Cloud's messages are what name the bound it broke. None for
    any other error."""

    if exc.status_code != 422 or exc.code is not None or not exc.validation_messages:
        return None
    # Each message is already bounded and filtered as the client kept it.
    reason = "; ".join(exc.validation_messages)
    fields = ", ".join(dict.fromkeys(path.removeprefix("body.") for path, _ in exc.rejected_fields))
    named = f" ({fields})" if fields else ""
    message = f"Cayu Cloud refused the request{named}: {reason}"
    if isinstance(exc, CompassWriteError):
        reworded = CompassWriteError(_reworded(exc, message), idempotency_key=exc.idempotency_key)
        reworded.details = exc.details
        return reworded
    return _reworded(exc, message)


def _paused_here(exc: CloudApiError, recovery_arguments: Sequence[str]) -> CloudApiError | None:
    """Cloud's `compass_paused` refusal, which names a plain `cayu cloud features enable
    improvement`, with that command for the Cloud and Organization this one acted in when they
    differ from the saved login's, so a copied one turns the feature on where it is off. None
    for any other error, or a command that named neither."""

    if exc.status_code != 409 or exc.code != "compass_paused":
        return None
    here = resume_command("improvement", "feature_off", recovery_arguments)
    if here is None or here == resume_command("improvement", "feature_off"):
        return None
    message = f"{exc} Where this command acted, that is `{terminal_safe(here)}`."
    if isinstance(exc, CompassWriteError):
        reworded = CompassWriteError(_reworded(exc, message), idempotency_key=exc.idempotency_key)
        reworded.details = exc.details
        return reworded
    return _reworded(exc, message)


def _run(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    is_transient: Callable[[CloudApiError], bool],
    transient_limit: int,
    validate_wait: Callable[[float, float], None],
    recovery_arguments: Sequence[str],
) -> dict[str, Any]:
    action = arguments.compass_command
    if action == "agents":
        answer = _answer("agents", client.request("GET", "/v1/compass/agents"))
        return _said_if_paused(answer, recovery_arguments)
    path = _agent_path(arguments.application)
    if action == "show":
        return _said_if_paused(_answer(action, client.request("GET", path)), recovery_arguments)
    if action == "disable":
        return _answer(action, client.request("DELETE", path))
    if action == "job":
        return _answer(action, client.request("GET", _job_path(path, arguments.job_id)))
    if action == "passes":
        return passes_cli.list_passes(client, arguments.application, arguments)
    if action == "grants":
        return _grants(client, arguments, path)
    if action in {"model-runs", "probe"}:
        return _probes(
            client,
            arguments,
            path,
            is_transient=is_transient,
            transient_limit=transient_limit,
            validate_wait=validate_wait,
        )
    if action == "missions":
        query = _query(status=arguments.status)
        return _answer(action, client.request("GET", f"{path}/missions", query=query))
    if action == "enroll":
        payload: dict[str, object] = {
            field: getattr(arguments, option)
            for option, field in _ENROLL_FIELDS
            if getattr(arguments, option) is not None
        }
        return _enroll(client, arguments, path, payload)
    if action in {"verify", "pass"}:
        if arguments.wait:
            validate_wait(arguments.poll_seconds, arguments.wait_seconds)
        route = "verify" if action == "verify" else "passes"
        try:
            answer = _write(
                client,
                action,
                arguments,
                "POST",
                f"{path}/{route}",
                None,
                query=_query(agent=arguments.agent),
            )
        except CompassWriteError as exc:
            raise _disabled(exc, arguments.application) or exc from None
        if arguments.wait:
            try:
                answer["result"] = _wait_for_jobs(
                    client,
                    arguments,
                    answer["result"],
                    path=path,
                    is_transient=is_transient,
                    transient_limit=transient_limit,
                )
            except CloudApiError as exc:
                # The jobs are queued: repeating the command with this key answers them again
                # instead of queueing more, and `compass job` reads each.
                raise CompassWriteError(
                    exc,
                    idempotency_key=answer["idempotency_key"],
                    job_ids=_job_ids(answer["result"]),
                ) from None
            _raise_for_failed_jobs(answer)
        return answer
    finding_action = arguments.findings_command
    operation = f"findings.{finding_action}"
    if finding_action == "list":
        paging = [
            f"--{option}"
            for option in ("limit", "cursor")
            if getattr(arguments, option) is not None
        ]
        if arguments.summary and paging:
            raise ValueError(
                f"--summary counts every matching finding; leave out {' and '.join(paging)}."
            )
        listed = findings_cli.list_matching(
            client, arguments.application, path, arguments, limit=arguments.limit
        )
        if not arguments.summary:
            return _answer(operation, listed)
        summary = {"groups": findings_cli.summarize(listed["items"]), "total": listed["total"]}
        return _answer("findings.summary", summary)
    if finding_action == "dismiss":
        bulk = [
            f"--{option.replace('_', '-')}"
            for option in _BULK_OPTIONS
            if getattr(arguments, option) is not None
        ]
        if arguments.finding_id is not None and bulk:
            raise ValueError(f"Give FINDING_ID or --rule, not both ({', '.join(bulk)}).")
        if arguments.finding_id is None:
            if arguments.rule is None:
                raise ValueError(
                    "Give FINDING_ID, or --rule to dismiss every proposed finding of a rule."
                )
            return _dismiss_by_rule(client, arguments, path)
    finding = f"{path}/findings/{quote(arguments.finding_id, safe='')}"
    if finding_action == "show":
        return _answer(operation, findings_cli.with_sample(client.request("GET", finding)))
    if finding_action == "sessions":
        return _answer(
            operation, findings_cli.finding_sessions(client, finding, limit=arguments.limit)
        )
    if finding_action == "accept":
        review: dict[str, object] = {
            option: getattr(arguments, option)
            for option in (*_ACCEPT_TEXT, "affected_anatomy", "development_cases")
            if getattr(arguments, option) is not None
        }
    else:
        review = {"note": arguments.note}
    return _write(client, operation, arguments, "POST", f"{finding}/{finding_action}", review)


def _grants(client: CloudApiClient, arguments: argparse.Namespace, path: str) -> dict[str, Any]:
    def write(operation: str, target: str, payload: dict[str, object]) -> dict[str, Any]:
        try:
            return _write(client, operation, arguments, "POST", target, payload)
        except CompassWriteError as exc:
            missing = grants_cli.unavailable(exc)
            now = grants_cli.changed_proposal(exc)
            if missing is None and now is None:
                raise
            raise CompassWriteError(
                missing or exc,
                idempotency_key=exc.idempotency_key,
                details=None if now is None else {"proposal": now},
            ) from None

    return grants_cli.grants_command(client, arguments, path, answer=_answer, write=write)


def _probes(
    client: CloudApiClient,
    arguments: argparse.Namespace,
    path: str,
    *,
    is_transient: Callable[[CloudApiError], bool],
    transient_limit: int,
    validate_wait: Callable[[float, float], None],
) -> dict[str, Any]:
    """`model-runs` and `probe`, with Cloud's refusals a person can act on in plain words.
    `probe plan|run --wait` follow the job Compass queued (`_follow_probe_job`)."""

    action = arguments.compass_command
    waits = action == "probe" and arguments.probe_command != "show" and arguments.wait
    if waits:
        validate_wait(arguments.poll_seconds, arguments.wait_seconds)

    def write(
        operation: str, target: str, payload: dict[str, object], query: dict[str, str] | None
    ) -> dict[str, Any]:
        return _write(client, operation, arguments, "POST", target, payload, query=query)

    try:
        if action == "model-runs":
            return probes_cli.model_runs_command(client, arguments, answer=_answer)
        answer = probes_cli.probe_command(client, arguments, path, answer=_answer, write=write)
    except CloudApiError as exc:
        message = probes_cli.refusal(exc, action, arguments.application)
        reworded = (
            probes_cli.not_found(exc, arguments) if message is None else _reworded(exc, message)
        )
        if reworded is None:
            raise
        if isinstance(exc, CompassWriteError):
            raise CompassWriteError(reworded, idempotency_key=exc.idempotency_key) from None
        raise reworded from None
    if not waits:
        return answer
    return _follow_probe_job(
        client,
        arguments,
        answer,
        path=path,
        is_transient=is_transient,
        transient_limit=transient_limit,
    )


def _follow_probe_job(
    client: CloudApiClient,
    arguments: argparse.Namespace,
    answer: dict[str, Any],
    *,
    path: str,
    is_transient: Callable[[CloudApiError], bool],
    transient_limit: int,
) -> dict[str, Any]:
    """`probe plan|run --wait`: the answer once the queued job is done, with the job's
    ``result`` (the plan's checkpoints, or the probe) as its own and the job's id beside it.
    A failed job fails the command with Compass's error and `error_code`, as `verify` does."""

    key = answer["idempotency_key"]
    queued = answer["result"].get("job")
    if not isinstance(queued, dict):
        raise CompassWriteError(
            CloudApiError("api_response_invalid", "Cayu Cloud answered without the probe's job."),
            idempotency_key=key,
        )
    try:
        job = _wait_for_jobs(
            client,
            arguments,
            queued,
            path=path,
            is_transient=is_transient,
            transient_limit=transient_limit,
        )
    except CloudApiError as exc:
        # The job is queued: repeating the command with this key answers it again instead of
        # queueing another, and `compass job` reads it.
        raise CompassWriteError(exc, idempotency_key=key, job_ids=_job_ids(queued)) from None
    if job.get("status") == _JOB_FAILED:
        raise CompassWriteError(
            CloudApiError("compass_job_failed", f"Job {_job_failure(job)}"),
            idempotency_key=key,
            job_ids=_job_ids(job),
            details={"job": job, "error_code": job.get("error_code")},
        )
    return {
        **answer,
        "result": job.get("result") or {},
        "agent": answer["result"].get("agent"),
        "job_id": job.get("job_id"),
    }


def _disabled(exc: CompassWriteError, application: str) -> CompassWriteError | None:
    """Compass's refusal of a job on a disabled enrollment (409 `disabled`), which Cloud passes
    on in words that don't say so, as what it is and the command that enables it again."""

    if exc.status_code != 409 or exc.code != "disabled":
        return None
    message = (
        f"Agent {application}'s Compass enrollment is disabled, so Compass neither checks its "
        f"consent nor passes over it. Enroll it again to enable it: `cayu cloud compass enroll "
        f"{application} --agent NAME`, naming each agent Compass should watch."
    )
    return CompassWriteError(_reworded(exc, message), idempotency_key=exc.idempotency_key)


def _dismiss_by_rule(
    client: CloudApiClient, arguments: argparse.Namespace, path: str
) -> dict[str, Any]:
    key = arguments.idempotency_key or f"compass-findings.dismiss-{secrets.token_hex(12)}"
    try:
        result = findings_cli.dismiss_by_rule(client, path, arguments, key=key)
    except findings_cli.BulkDismissError as exc:
        raise CompassWriteError(
            exc, idempotency_key=key, details={"dismissed": exc.dismissed}
        ) from None
    return {**_answer("findings.dismiss", result), "idempotency_key": key}


def _answer(operation: str, result: dict[str, Any]) -> dict[str, Any]:
    return {"operation": f"compass.{operation}", "result": result}


def _said_if_paused(
    answer: dict[str, Any], recovery_arguments: Sequence[str] = ()
) -> dict[str, Any]:
    """``answer`` as Cloud gave it, after saying on standard error what `paused_notes` says."""

    for note in paused_notes(answer["operation"], answer["result"], recovery_arguments):
        print(f"cayu cloud: {note}", file=sys.stderr)
    return answer


def paused_notes(
    operation: str, result: Mapping[str, Any], recovery_arguments: Sequence[str] = ()
) -> list[str]:
    """What `agents` or `show` says about a paused Compass, in plain words: once when
    ``compass_error`` is ``paused`` (Cloud answered from its own records), and once for each
    enrollment that carries ``paused``. A Cloud from before pausing sends neither, and nothing
    is said. Each command it names keeps ``recovery_arguments``."""

    rows = result.get("items") if operation == "compass.agents" else [result]
    if not isinstance(rows, list):
        return []
    rows = [row for row in rows if isinstance(row, dict)]
    notes = []
    if any(row.get("compass_error") == "paused" for row in rows):
        command = resume_command("improvement", "feature_off", recovery_arguments)
        assert command is not None
        notes.append(_COMPASS_PAUSED.format(command=f"`{terminal_safe(command)}`"))
    for row in rows:
        enrollment = row.get("enrollment")
        pause = enrollment.get("paused") if isinstance(enrollment, dict) else None
        if isinstance(pause, dict):
            notes.append(_enrollment_paused(row.get("application_id"), pause, recovery_arguments))
    return notes


def _enrollment_paused(
    application: object, pause: Mapping[str, Any], recovery_arguments: Sequence[str]
) -> str:
    reason = pause.get("reason")
    command = resume_command(pause.get("feature"), reason, recovery_arguments)
    named = "the feature" if command is None else f"the {pause['feature']} feature"
    by, at = pause.get("changed_by"), pause.get("changed_at")
    who = "" if by is None else f" by {_cell(by)}"
    if reason == "feature_off":
        why = f"{named} was turned off{who}"
        back = "turns the feature on again"
    elif reason == "not_in_level":
        why = f"{named} was set to a level without Compass{who}"
        back = "sets the feature to a level that includes Compass"
    else:
        why = f"of {named} ({_cell(reason)}){who}"
        back = "turns the feature on again"
    since = "" if at is None else f" since {_cell(at)}"
    shown = "" if command is None else f" (`{terminal_safe(command)}`)"
    return (
        f"{_cell(application)}'s Compass enrollment is paused{since}, because {why}. It comes "
        f"back as it was when an Organization admin {back}{shown}."
    )


def _query(**parameters: str | None) -> dict[str, str] | None:
    given = {name: value for name, value in parameters.items() if value is not None}
    return given or None


def _job_path(path: str, job_id: str) -> str:
    return f"{path}/jobs/{quote(job_id, safe='')}"


def _write(
    client: CloudApiClient,
    operation: str,
    arguments: argparse.Namespace,
    method: str,
    path: str,
    payload: dict[str, object] | None,
    *,
    query: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Send one write under the given or a fresh key, and print the key either way."""

    key = arguments.idempotency_key or f"compass-{operation}-{secrets.token_hex(12)}"
    try:
        result = client.request(method, path, payload=payload, idempotency_key=key, query=query)
    except CloudApiError as exc:
        raise CompassWriteError(exc, idempotency_key=key) from None
    return {**_answer(operation, result), "idempotency_key": key}


def _enroll(
    client: CloudApiClient, arguments: argparse.Namespace, path: str, payload: dict[str, object]
) -> dict[str, Any]:
    """Enroll with `agents`, falling back to `agent` on a Cloud that predates several agents.

    Such a Cloud refuses the `agents` field while validating the request, before it records
    anything under the key, so the same key is safe to send again with `agent`.
    """

    try:
        return _write(client, "enroll", arguments, "PUT", path, payload)
    except CompassWriteError as exc:
        if ("body.agents", "extra_forbidden") not in exc.rejected_fields:
            raise
        agents = payload["agents"]
        assert isinstance(agents, list)
        if len(agents) != 1:
            raise CompassWriteError(
                CloudApiError(
                    "api_request_rejected",
                    "This Cayu Cloud lets Compass watch one agent per Agent; pass --agent once.",
                    status_code=exc.status_code,
                ),
                idempotency_key=exc.idempotency_key,
            ) from None
        single = {key: value for key, value in payload.items() if key != "agents"}
        single["agent"] = agents[0]
        arguments.idempotency_key = exc.idempotency_key
        return _write(client, "enroll", arguments, "PUT", path, single)


def _job_ids(queued: dict[str, Any]) -> list[str]:
    listed = queued.get("jobs")
    jobs = [item for item in listed if isinstance(item, dict)] if isinstance(listed, list) else []
    ids = [job.get("job_id") for job in jobs or [queued]]
    return [job_id for job_id in ids if isinstance(job_id, str) and job_id]


def _wait_for_jobs(
    client: CloudApiClient,
    arguments: argparse.Namespace,
    queued: dict[str, Any],
    *,
    path: str,
    is_transient: Callable[[CloudApiError], bool],
    transient_limit: int,
) -> dict[str, Any]:
    """The queued jobs once Compass's worker has finished each, riding out brief API outages.

    Cloud queues one job per watched agent and answers the first job's fields with every job
    in ``jobs``; a Cloud that predates several agents answers the one job alone. The answer
    keeps that shape: the first finished job's fields, and ``jobs`` when Cloud sent it. Each
    round reads every unfinished job and then sleeps once, so watching more agents doesn't
    use up the wait.
    """

    listed = queued.get("jobs")
    sent = [item for item in listed if isinstance(item, dict)] if isinstance(listed, list) else []
    jobs = [{key: value for key, value in job.items() if key != "jobs"} for job in sent or [queued]]
    job_ids = []
    for job in jobs:
        job_id = job.get("job_id")
        if not isinstance(job_id, str) or not job_id:
            raise CloudApiError("api_response_invalid", "Compass job is missing its job_id.")
        job_ids.append(job_id)
    deadline = time.monotonic() + arguments.wait_seconds
    failures = 0
    while unfinished := [
        index for index, job in enumerate(jobs) if job.get("status") not in _JOB_ENDED
    ]:
        if time.monotonic() >= deadline:
            waiting = ", ".join(job_ids[index] for index in unfinished)
            jobs_word, pronoun = ("Jobs", "each") if len(unfinished) > 1 else ("Job", "it")
            raise CloudApiError(
                "wait_timeout",
                f"{jobs_word} {waiting} didn't finish within {arguments.wait_seconds:g} seconds; "
                f"read {pronoun} later with `cayu cloud compass job {arguments.application} "
                "JOB_ID`, or repeat the command with its idempotency key.",
            )
        time.sleep(arguments.poll_seconds)
        try:
            for index in unfinished:
                # A wait for a starting Compass ends with the command's own.
                waiting = client.waiting_for_start_at_most(deadline - time.monotonic())
                jobs[index] = waiting.request("GET", _job_path(path, job_ids[index]))
            failures = 0
        except CloudApiError as exc:
            if not is_transient(exc) or failures >= transient_limit:
                raise
            failures += 1
    if not sent:
        return jobs[0]
    return {**jobs[0], "jobs": jobs}


def _raise_for_failed_jobs(answer: dict[str, Any]) -> None:
    """Make a waited command's outcome its jobs': raise when any of them failed.

    The error names each failed job with its agent and Compass's reason, and carries every
    finished job as ``jobs``, the key to repeat the command with and the queued job ids.
    """

    finished = answer["result"]
    listed = finished.get("jobs")
    jobs = [item for item in listed if isinstance(item, dict)] if isinstance(listed, list) else []
    jobs = jobs or [{key: value for key, value in finished.items() if key != "jobs"}]
    failed = [job for job in jobs if job.get("status") == _JOB_FAILED]
    if not failed:
        return
    if len(jobs) == 1:
        message = f"Job {_job_failure(failed[0])}"
    else:
        listed_failures = "; ".join(_job_failure(job) for job in failed)
        message = f"{len(failed)} of {len(jobs)} jobs failed. {listed_failures}"
    raise CompassWriteError(
        CloudApiError("compass_job_failed", message),
        idempotency_key=answer["idempotency_key"],
        job_ids=_job_ids(finished),
        details={"jobs": jobs},
    )


def _job_failure(job: dict[str, Any]) -> str:
    """``JOB_ID (agent NAME) failed: ERROR``, leaving out what the job doesn't say."""

    agent = job.get("agent")
    named = str(job.get("job_id"))
    if isinstance(agent, str) and agent:
        named += f" (agent {agent})"
    error = job.get("error")
    reason = error.strip() if isinstance(error, str) else ""
    return f"{named} failed: {reason}" if reason else f"{named} failed."

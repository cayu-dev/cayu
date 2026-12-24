"""`cayu cloud cases write` and `cayu cloud cases writes list|show`: Compass writes an Agent's cases.

While case review is on for an Agent and the Organization's Compass watches it, a person asks
Compass to write eval cases from the Agent's sessions over a window and propose them for review.
Each case writer is a fork of one session that runs the Agent's model under the model-run
allowance (`cayu cloud compass model-runs allow`), so it spends the Agent's money:

- `write` reads Cloud's estimate (`GET /v1/applications/{id}/case-review/writes/estimate`): the
  window and what writing cases there can spend, up to about, which is the least of what the
  allowance has left and the forks Compass's enrollment has left at the per-fork cap. It prints
  it and asks before it starts anything, unless `--yes` with `--at-most-usd`, the most the person
  agrees to; it never starts a job whose estimate is above that. The start
  (`POST .../case-review/writes`) carries the figure the person confirmed
  (`confirmed_at_most_usd`), and Cloud refuses a new job whose figure grew past it
  (`case_writes_cost_changed`, with the new estimate, which is shown and asked about again).
- The start posts the estimate's own window, never a new "now". Each start is kept on this
  computer before it is sent (`_cloud_case_state`: `pending_guarded_writes` for guarded starts,
  `unverified_writes` for unguarded starts) and dropped once Cloud answers cleanly. When the
  answer is lost, the entry stays kept and is never sent again as a purchase automatically: legacy
  `unverified_writes` stop `--yes` / non-interactive runs until `write --forget` clears them (and
  ask to dismiss at a terminal); kept guarded confirmations are looked up with `resolve_only: true`
  (never buying in the same run).
- When `--after-job` is given, `write` reads and validates the predecessor after any recovery check
  and before estimating or buying, adopting its exact window for a default window and requiring
  the exact fixed command on explicit relative or differing fixed bounds.
- `--wait` follows the job until it succeeds or fails; Ctrl-C stops waiting, not the job.
- `writes show` reads one job (`GET .../case-review/writes/{job_id}`). Cloud has no route that
  lists an Agent's jobs, so `writes list` reads again each job this computer started or was
  answered (and warns if any kept unverified or guarded confirmations remain).
- A job whose writers won't run again by themselves says so (`case_proposals.retry_writers`), with
  Cloud's sentence and, when a retry would reach them, the action that asks for one, which each
  job printed turns into its `cases retry-writers` command (`retry_command`, `_cloud_case_retry`)
  and the `cases write` over the job's own window that runs them once marked
  (`retried_write_command`): a writer runs only at a job whose window holds its session.

All three routes need a developer or admin signed in with `cayu cloud login`; Cloud refuses an
API key with `person_required`. A job that failed, or finished with no case proposed or waiting
(`agent_refused`, `case_writers_failed` and the like), exits 1; a refusal or a usage error exits
2; a held start or an earlier-only recovery run where the requested start was not sent exits 3; a
finished job whose result Cloud couldn't read exits 4.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import re
import shlex
import sys
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

from cayu._validation import MAX_SESSION_ID_BYTES
from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_case_retry import (
    action_command,
    cloud_options,
    option_words,
    window_write_command,
)
from cayu.cli._cloud_case_state import CaseReviewState, SignedIn, UnverifiedWritesPendingError
from cayu.cli._cloud_compass_probes import _clouds_message, _usd
from cayu.cli._cloud_features import _reworded
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_settings import _cell
from cayu.cli._output import note

#: Statuses of a job Compass has finished; `failed` carries its `error`.
FINISHED = frozenset({"succeeded", "failed"})
#: How often `--wait` reads the job, and the longest it waits between reads after network or
#: server errors, doubling from the first.
POLL_SECONDS = 3.0
BACKOFF_SECONDS = 30.0
#: How long `--wait` follows a job: as long as `cayu cloud compass ... --wait` follows one.
WAIT_SECONDS = 30 * 60.0
#: The exit status of a job that failed or finished with no case proposed or waiting: it ran
#: and achieved nothing, as `cayu cloud session chain-check` exits when nothing was checked.
NOTHING_CAME_EXIT = 1
#: The exit status when this command did not start the requested job (an unfinished job blocked
#: the start with `held` true, or recovery settled an earlier kept confirmation instead): never
#: adopts another job's outcome or exit status.
HELD_EXIT = 3
#: The exit status when a job finished (`status` is `succeeded`), but Cayu Cloud couldn't read
#: what came of it (`outcome` is `unknown`). Distinct from `1` (`failed` / `no_cases`) and `3`
#: (request not started).
RESULT_UNKNOWN_EXIT = 4
#: Finished outcomes Cayu Cloud reports directly on `job["outcome"]`.
_FINISHED_OUTCOMES = frozenset({"cases_proposed", "cases_waiting", "no_cases", "unknown"})
#: How often `--wait` says a job is still under way when nothing about it changed.
_STILL_SECONDS = 60.0
#: Transport errors before the request was sent (`_cloud_api._TRANSPORT_ERRORS`).
_NEVER_SENT = frozenset({"connect_failed", "connect_timeout", "pool_timeout"})
#: Closed allowlist of registered `(status_code, code)` Cloud refusals that prove Compass was not
#: asked to start a new job. Any status or code not listed here (including `409 request_unresolved`,
#: `409 case_writes_recovery_unresolved`, `409 compass_refused`, `422 invalid_request`, `502
#: invalid_compass_record`, `503 compass_unavailable`, `504 compass_outcome_unknown`, and every
#: unknown or unregistered code) keeps the entry and blocks subsequent starts.
_PRE_DISPATCH_REFUSALS = frozenset(
    {
        (403, "agent_refused"),
        (403, "compass_disabled"),
        (403, "developer_required"),
        (403, "key_scope_required"),
        (403, "person_required"),
        (404, "agent_not_watched"),
        (404, "application_not_found"),
        (404, "case_review_not_set_up"),
        (404, "compass_record_not_found"),
        (404, "not_enrolled"),
        (409, "agent_inactive"),
        (409, "agent_quarantined"),
        (409, "builtin_agent"),
        (409, "case_proposals_not_granted"),
        (409, "case_review_changing"),
        (409, "case_review_no_release"),
        (409, "case_review_not_enabled"),
        (409, "case_review_off"),
        (409, "case_review_paused"),
        (409, "case_review_setting_up"),
        (409, "case_writes_admission_unavailable"),
        (409, "case_writes_cost_changed"),
        (409, "case_writes_enrollment_changed"),
        (409, "case_writes_target_mismatch"),
        (409, "case_writes_unpriced"),
        (409, "case_writes_unsupported"),
        (409, "compass_not_enrolled"),
        (409, "compass_not_watching"),
        (409, "compass_paused"),
        (409, "cost_budget_unpriced"),
        (409, "disabled"),
        (409, "forks_used_up"),
        (409, "model_runs_not_allowed"),
        (409, "model_runs_used_up"),
        (409, "model_unpriced"),
        (409, "not_forkable"),
        (422, "agent_required"),
        (422, "invalid_case_window"),
        (503, "case_review_unavailable"),
        (503, "case_writes_running_unknown"),
        (503, "case_writes_unconfigured"),
    }
)
_TRANSIENT_STATUSES = frozenset({429, 500, 502, 503, 504})
# Any whole number of days, hours or minutes back; one past the earliest time Python's datetime
# holds is refused here, and Cloud judges the rest.
_DURATION = re.compile(r"(\d+)([dhm])")
_UNITS = {"d": "days", "h": "hours", "m": "minutes"}
_LABEL_WIDTH = len("Sources unwritten:")

NOT_OFFERED = (
    "This Cayu Cloud doesn't offer writing cases for an Agent yet; it may be older than it. "
    "Nothing was started."
)

# The clock and the sleep `--wait` uses.
_sleep = time.sleep
_monotonic = time.monotonic


def _agent_argument(value: str) -> str:
    """``--agent`` as given, refusing an empty or whitespace-only value before any request."""

    if not value.strip():
        raise argparse.ArgumentTypeError(
            "was given without a name; name the watched agent, or leave --agent out"
        )
    return value


def _when_argument(value: str) -> str:
    """``--since`` or ``--until`` as given, once it reads as one (`_when`). The text is kept, so
    a retry of ``--since 3d`` is known for the same command though "now" has moved."""

    text = value.strip()
    _when(text)
    return text


def _when(text: str) -> str:
    """An ISO 8601 time with its zone, or a duration back from now (``3d``, ``12h``, ``30m``),
    as the UTC time Cloud takes."""

    duration = _DURATION.fullmatch(text)
    if duration is not None:
        try:
            amount = timedelta(**{_UNITS[duration.group(2)]: int(duration.group(1))})
            moment = datetime.now(UTC).replace(microsecond=0) - amount
        except OverflowError:
            raise argparse.ArgumentTypeError(
                "is before the earliest time this CLI can write"
            ) from None
    else:
        try:
            moment = datetime.fromisoformat(text.replace("Z", "+00:00"))
        except ValueError:
            raise argparse.ArgumentTypeError(
                "must be a time with its zone, such as 2026-12-01T00:00:00Z, or a duration back "
                "from now, such as 3d, 12h or 30m"
            ) from None
        if moment.tzinfo is None:
            raise argparse.ArgumentTypeError("must include a time zone, such as Z or +00:00")
    return _instant(moment)


def _instant(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")


def _same_instant(left: object, right: object) -> bool:
    try:
        first = datetime.fromisoformat(str(left).replace("Z", "+00:00"))
        second = datetime.fromisoformat(str(right).replace("Z", "+00:00"))
    except ValueError:
        return False
    if first.tzinfo is None or second.tzinfo is None:
        return False
    return first.astimezone(UTC).replace(microsecond=0) == second.astimezone(UTC).replace(
        microsecond=0
    )


def _parse_window_bounds(window: object) -> tuple[str, str] | None:
    bounds = _mapping(window)
    start, end = bounds.get("start"), bounds.get("end")
    if not (isinstance(start, str) and start and isinstance(end, str) and end):
        return None
    try:
        start_dt = datetime.fromisoformat(start.replace("Z", "+00:00"))
        end_dt = datetime.fromisoformat(end.replace("Z", "+00:00"))
    except ValueError:
        return None
    if start_dt.tzinfo is None or end_dt.tzinfo is None or start_dt >= end_dt:
        return None
    return start, end


def _prepare_after_job(
    arguments: argparse.Namespace,
    client: CloudApiClient,
    path: str,
    *,
    application_id: str,
    state: CaseReviewState,
    words: _Words,
    estimate_query: dict[str, str],
    ceiling: Decimal | None,
) -> dict[str, str | None] | None:
    """Read and validate ``--after-job`` before any estimate, prompt, or POST.

    With a default window, adopts the predecessor's exact window and agent. Stops before sending
    anything if the predecessor cannot be read, lacks usable bounds, belongs to another person,
    or conflicts with an explicit ``--agent``, explicit relative bound, or differing fixed bound.
    """

    after_job = arguments.after_job
    if after_job is None:
        return None
    try:
        read = client.request("GET", f"{path}/{quote(after_job, safe='')}")
    except CloudApiError as exc:
        raise _explained_job(exc, application_id, after_job) from None
    job = read.get("job")
    bounds = _parse_window_bounds(job.get("window")) if isinstance(job, dict) else None
    if not isinstance(job, dict) or bounds is None:
        raise _command_error(
            "invalid_after_job",
            f"Cayu Cloud couldn't read a valid window for --after-job {_cell(after_job)}. "
            "Nothing was started.",
        )
    j_start, j_end = bounds
    j_agent_raw = read.get("agent")
    j_agent = j_agent_raw.strip() if isinstance(j_agent_raw, str) and j_agent_raw.strip() else None
    starter = job.get("started_by")
    if state.person is not None and (
        not isinstance(starter, str) or starter != f"user:{state.person}"
    ):
        raise _command_error(
            "after_job_foreign",
            f"--after-job {_cell(after_job)} was not started by your account "
            f"({_cell(starter)}). Nothing was started. Omit --after-job or name a job you "
            "started.",
        )
    exact_cmd = words.write(
        {"start": j_start, "end": j_end, "after_job_id": after_job},
        confirmed=_plain(ceiling) if arguments.yes and ceiling is not None else None,
        agent=j_agent,
    )
    if arguments.agent is not None and j_agent is not None and arguments.agent.strip() != j_agent:
        raise _command_error(
            "after_job_agent_mismatch",
            f"--after-job {_cell(after_job)} belongs to agent {_cell(j_agent)}, not "
            f"{_cell(arguments.agent)}. Nothing was started. Run `{exact_cmd}`.",
        )
    if arguments.since is None and arguments.until is None:
        estimate_query["start"] = j_start
        estimate_query["end"] = j_end
        if j_agent is not None:
            estimate_query["agent"] = j_agent
        return {"agent": j_agent, "start": j_start, "end": j_end}
    has_relative = bool(
        (arguments.since is not None and _DURATION.fullmatch(arguments.since))
        or (arguments.until is not None and _DURATION.fullmatch(arguments.until))
    )
    if (
        not has_relative
        and arguments.since is not None
        and arguments.until is not None
        and _same_instant(estimate_query.get("start"), j_start)
        and _same_instant(estimate_query.get("end"), j_end)
    ):
        estimate_query["start"] = j_start
        estimate_query["end"] = j_end
        if j_agent is not None:
            estimate_query["agent"] = j_agent
        return {"agent": j_agent, "start": j_start, "end": j_end}
    asked_parts = [
        *([] if arguments.since is None else [f"--since {_cell(arguments.since)}"]),
        *([] if arguments.until is None else [f"--until {_cell(arguments.until)}"]),
    ]
    asked = (
        f"{utc_time(estimate_query.get('start'))} to {utc_time(estimate_query.get('end'))}"
        if not has_relative and arguments.since is not None and arguments.until is not None
        else " ".join(asked_parts)
    )
    raise _command_error(
        "after_job_window_mismatch",
        f"--after-job {_cell(after_job)} must name a job of the exact same window: you asked "
        f"for {asked}, while that job's window is {utc_time(j_start)} to {utc_time(j_end)}. "
        f"Nothing was started. To write that job's window again, run `{exact_cmd}` (or omit "
        "--after-job for a different window).",
    )


def add_write_parsers(
    actions: argparse._SubParsersAction[argparse.ArgumentParser],
    *,
    seconds: Callable[[str], float],
    render: Callable[..., str],
) -> None:
    """Add `write` and `writes` to `cayu cloud cases`."""

    write = actions.add_parser(
        "write",
        help="Have Compass write cases from an Agent's sessions, priced first.",
        description=(
            "Have the Organization's Compass write eval cases from the Agent's sessions over a "
            "window and propose them for review. Each case writer is a fork of one session "
            "that runs the Agent's model under its model-run allowance, so this prints what it "
            "can spend, up to about, and asks before it starts, unless --yes with --at-most-usd. "
            "Needs case review on for the Agent, Compass watching it and allowed to propose "
            "its cases, and model runs allowed (`cayu cloud compass model-runs allow`); and a "
            "developer or admin signed in with `cayu cloud login`. A job that failed, or finished "
            "with no case proposed or waiting, exits 1; a held or earlier-only run exits 3; a "
            "finished job whose result Cloud couldn't read exits 4."
        ),
    )
    write.add_argument("--application", required=True, help=APPLICATION_HELP)
    write.add_argument(
        "--since",
        type=_when_argument,
        metavar="WHEN",
        help=(
            "The window's start: a time with its zone (2026-12-01T00:00:00Z) or a duration "
            "back from now (3d, 12h, 30m). Left out, as far back as Compass's passes read."
        ),
    )
    write.add_argument(
        "--until",
        type=_when_argument,
        metavar="WHEN",
        help="The window's end, the same way; left out, now. It can't be in the future.",
    )
    write.add_argument(
        "--agent",
        type=_agent_argument,
        metavar="NAME",
        help="The watched agent; needed only when Compass watches several of the Agent's.",
    )
    write.add_argument(
        "--after-job",
        metavar="JOB_ID",
        help=(
            "Ask again for a window you already have a job of: a new job after that one (must "
            "name your own job of that window; without --since/--until, uses that job's exact "
            "window). Without it, repeating the same agent and exact window replays the first "
            "job while Compass retains its receipt, both at a terminal and with --yes."
        ),
    )
    write.add_argument(
        "--at-most-usd",
        type=_usd,
        metavar="AMOUNT",
        help=(
            "The most you agree to spend, in US dollars: nothing starts when the estimate is "
            "above it, and Cloud starts no job whose figure has grown past it."
        ),
    )
    write.add_argument(
        "--yes",
        action="store_true",
        help="Start without asking; needs --at-most-usd.",
    )
    write.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the window and what it can spend, and start nothing.",
    )
    write.add_argument(
        "--forget",
        action="store_true",
        help=(
            "Clear all kept requests whose answer was lost for this Agent on this computer "
            "(cannot cancel work already started); start nothing."
        ),
    )
    _add_wait_arguments(write, seconds)
    add_output_argument(write, render)

    writes = actions.add_parser(
        "writes",
        help="List or show Compass's case-writing jobs for an Agent.",
        description=(
            "Read Compass's case-writing jobs for the Agent: what came of each, or why it "
            "failed. Needs a developer or admin signed in with `cayu cloud login`."
        ),
    )
    jobs = writes.add_subparsers(dest="writes_command", required=True)
    listed = jobs.add_parser(
        "list",
        help="The jobs this computer started, read again.",
        description=(
            "Read again each case-writing job this computer started or was answered for the "
            "Agent, newest first. Cayu Cloud has no route that lists an Agent's jobs, so jobs "
            "started elsewhere (in the portal, or on another computer) aren't listed; read one "
            "by its id with `writes show`."
        ),
    )
    listed.add_argument("--application", required=True, help=APPLICATION_HELP)
    add_output_argument(listed, render)
    show = jobs.add_parser(
        "show",
        help="One job: its status and what came of it.",
        description=(
            "One case-writing job: its status, who asked, its window, and once it finished "
            "what came of it or why it failed. A job that failed, or finished with no case "
            "proposed or waiting, exits 1; a finished job whose result Cloud couldn't read exits 4."
        ),
    )
    show.add_argument("--application", required=True, help=APPLICATION_HELP)
    show.add_argument("job_id", metavar="JOB_ID")
    _add_wait_arguments(show, seconds)
    add_output_argument(show, render)


def _add_wait_arguments(command: argparse.ArgumentParser, seconds: Callable[[str], float]) -> None:
    command.add_argument(
        "--wait",
        action="store_true",
        help="Follow the job until it succeeds or fails; Ctrl-C stops waiting, not the job.",
    )
    command.add_argument("--poll-seconds", type=seconds, default=POLL_SECONDS)
    command.add_argument(
        "--wait-seconds",
        type=seconds,
        default=WAIT_SECONDS,
        help="How long --wait follows the job before it gives up (default 30 minutes).",
    )


def _writes_path(application_id: str) -> str:
    return f"/v1/applications/{quote(application_id, safe='')}/case-review/writes"


def write_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: str,
    state: CaseReviewState,
    recovery_arguments: Sequence[str] = (),
) -> dict[str, Any]:
    """`cases write`: check for any kept unverified starts, then the estimate, the person's yes,
    and the start (see the module)."""

    if arguments.forget:
        return {"operation": "cases.write.forget", "result": {"dropped": state.forget_writes()}}
    if arguments.agent is not None and not arguments.agent.strip():
        raise _command_error(
            "invalid_agent",
            "--agent was given without a name. Name the watched agent, or leave --agent out. "
            "Nothing was started.",
        )
    ceiling = None if arguments.at_most_usd is None else Decimal(arguments.at_most_usd)
    if arguments.yes and ceiling is None and not arguments.dry_run:
        raise _command_error(
            "ceiling_required",
            "--yes starts spending without asking, so it needs --at-most-usd AMOUNT, the most "
            "you agree to spend. Nothing was started.",
        )
    if arguments.wait:
        _validate_wait(arguments.poll_seconds, arguments.wait_seconds)
    path = _writes_path(application_id)
    query = None if arguments.agent is None else {"agent": arguments.agent}
    estimate_query = {
        **(query or {}),
        **({} if arguments.since is None else {"start": _when(arguments.since)}),
        **({} if arguments.until is None else {"end": _when(arguments.until)}),
    }
    words = _Words(application_id, arguments.agent, recovery_arguments, person=state.person)
    unverified = state.unverified_writes()
    if unverified:
        if arguments.dry_run:
            note(f"cayu cloud: {_unverified_warning(unverified, words)}")
        elif arguments.yes or not sys.stdin.isatty():
            raise _unverified_pending_error(unverified, words)
        else:
            note(f"cayu cloud: {_unverified_warning(unverified, words)}")
            if not _yes(
                "Dismiss these kept records and check a fresh estimate, knowing even an empty "
                "job history cannot rule out a payment and a new confirmation may pay again?"
            ):
                raise _command_error("not_confirmed", "The kept records stay; nothing was sent.")
            state.drop_unverified_writes([str(item["id"]) for item in unverified])
    guarded_kept = state.guarded_writes()
    if guarded_kept and arguments.dry_run:
        note(f"cayu cloud: {_guarded_dry_run_notice(guarded_kept, words)}")
    elif guarded_kept:
        earlier: list[dict[str, Any]] = []
        resolved: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
        for entry in guarded_kept:
            note(f"cayu cloud: checking earlier kept request for {_describe_kept(entry)} first.")
            found = _resolve_guarded(client, path, entry, state=state, words=words)
            earlier.append(found["earlier"])
            resolved.append((entry, found))
        matched = next(
            (
                (entry, found)
                for entry, found in resolved
                if _same_request(
                    arguments,
                    entry,
                    start=estimate_query.get("start"),
                    end=estimate_query.get("end"),
                )
            ),
            None,
        )
        if matched is None:
            return {
                "operation": "cases.write",
                "result": {},
                "started": False,
                "replayed": False,
                "held": False,
                "start_unknown": False,
                "checked_earlier_only": True,
                "earlier_requests": earlier,
                "_exit_status": HELD_EXIT,
                "_text_only": {"cases_list_command": words.cases_list()},
            }
        chosen_entry, chosen = matched
        output = _started(
            arguments,
            client,
            chosen["answer"],
            words=words,
            request=chosen_entry,
            adopt_exit=True,
            wait=True,
        )
        output["earlier_requests"] = earlier
        return output
    pinned_predecessor = _prepare_after_job(
        arguments,
        client,
        path,
        application_id=application_id,
        state=state,
        words=words,
        estimate_query=estimate_query,
        ceiling=ceiling,
    )
    if pinned_predecessor is not None and pinned_predecessor["agent"] is not None:
        query = {"agent": pinned_predecessor["agent"]}
    try:
        estimate = client.request("GET", f"{path}/estimate", query=estimate_query or None)
    except CloudApiError as exc:
        raise _explained(exc) from None
    cost = _cost(estimate)
    window = estimate.get("window")
    if not isinstance(window, dict) or not all(
        isinstance(window.get(name), str) for name in ("start", "end")
    ):
        raise CloudApiError("api_response_invalid", "Cayu Cloud's estimate has no window.")
    guarded_start = _read_guarded_start(estimate)
    if guarded_start is None:
        raise _command_error(
            "case_writes_mode_unknown",
            "Cayu Cloud couldn't check how this install starts Write cases just now. "
            "Nothing was sent; run the command again.",
        )
    binding, resolved_agent = estimate.get("estimate_binding"), estimate.get("agent")
    if pinned_predecessor is not None and (
        not _same_instant(window["start"], pinned_predecessor["start"])
        or not _same_instant(window["end"], pinned_predecessor["end"])
        or (
            pinned_predecessor["agent"] is not None
            and resolved_agent != pinned_predecessor["agent"]
        )
    ):
        raise _command_error(
            "after_job_estimate_mismatch",
            f"Cayu Cloud's estimate ({utc_time(window['start'])} to {utc_time(window['end'])}, "
            f"agent {_cell(resolved_agent)}) doesn't match --after-job "
            f"{_cell(arguments.after_job)} ({utc_time(pinned_predecessor['start'])} to "
            f"{utc_time(pinned_predecessor['end'])}, agent {_cell(pinned_predecessor['agent'])}). "
            "Nothing was started.",
        )
    _check_estimate_agent(arguments.agent, resolved_agent)
    if guarded_start and not (
        isinstance(binding, str) and binding and isinstance(resolved_agent, str) and resolved_agent
    ):
        raise CloudApiError(
            "api_response_invalid",
            "Cayu Cloud promised a guarded start without target identity data. Nothing was started.",
        )
    figure = Decimal(str(cost["at_most_usd"]))
    if arguments.dry_run:
        return {
            "operation": "cases.write",
            "result": estimate,
            "started": False,
            "write_command": words.write(
                {**window, "after_job_id": arguments.after_job},
                confirmed=_plain(figure if ceiling is None else ceiling),
            ),
        }
    _check_ceiling(application_id, figure, ceiling)
    if not arguments.yes:
        note(render_estimate(estimate))
        question = (
            f"Write cases for Agent {_cell(application_id)}, spending up to about "
            f"{_plain(figure)} USD?"
        )
        if not _yes(question):
            raise _command_error("not_confirmed", "Nothing was started.")
    request: dict[str, Any] = {
        "agent": resolved_agent if guarded_start else arguments.agent,
        "requested_agent": arguments.agent,
        "start": window["start"],
        "end": window["end"],
        "after_job_id": arguments.after_job,
        "since": arguments.since,
        "until": arguments.until,
        # The ceiling the person gave, else the figure they saw and said yes to.
        "confirmed": _plain(figure if ceiling is None else ceiling),
        "expires_at": cost.get("allowance_expires_at"),
    }
    pinned_agent = (
        resolved_agent
        if isinstance(resolved_agent, str) and resolved_agent.strip()
        else (query.get("agent") if query else None)
    )
    if guarded_start:
        request["estimate_binding"] = binding
        answer = _start_guarded(
            client, path, request, state=state, words=words, ceiling=ceiling, asks=not arguments.yes
        )
    else:
        answer = _start(
            client,
            path,
            query,
            request,
            state=state,
            words=words,
            ceiling=ceiling,
            asks=not arguments.yes,
            pinned_agent=pinned_agent,
        )
    return _started(arguments, client, answer, words=words, request=request)


def forget_command(directory: Path, signed_in: SignedIn, reference: str) -> dict[str, Any]:
    """`cases write --forget`: clear all kept requests for the Agent on this computer alone
    (cannot cancel work already started). ``reference`` is the Agent's id or a name it was used
    by, as given; Cloud is not asked, so it works while Cloud can't answer."""

    dropped = [
        request
        for state in CaseReviewState.matching(directory, signed_in, reference)
        for request in state.forget_writes()
    ]
    return {"operation": "cases.write.forget", "result": {"dropped": dropped}}


def _body(request: Mapping[str, Any]) -> dict[str, object]:
    body: dict[str, object] = {
        "start": request["start"],
        "end": request["end"],
        "confirmed_at_most_usd": request["confirmed"],
    }
    if request.get("after_job_id") is not None:
        body["after_job_id"] = request["after_job_id"]
    return body


def _describe_kept(request: Mapping[str, Any]) -> str:
    agent, confirmed, kept_at = (
        request.get("agent"),
        request.get("confirmed"),
        request.get("kept_at"),
    )
    return (
        f"window {utc_time(request.get('start'))} to {utc_time(request.get('end'))}"
        + ("" if not isinstance(agent, str) else f", agent {_cell(agent)}")
        + ("" if confirmed is None else f", confirmed up to about {_cell(confirmed)} USD")
        + ("" if kept_at is None else f", kept {utc_time(kept_at)}")
    )


def _unverified_advice(words: _Words) -> str:
    return (
        "Check Case review job history before confirming again. A new confirmation may pay again. "
        "This computer kept the request details and will not send it again automatically. Running "
        f"`{words.forget()}` clears all kept requests for this Agent and cannot cancel work "
        "already started."
    )


def _unverified_warning(entries: Sequence[Mapping[str, Any]], words: _Words) -> str:
    listed = "; ".join(_describe_kept(entry) for entry in entries)
    return (
        f"Kept unverified request(s): {listed}. The job may still start or may already have run. "
        f"{_unverified_advice(words)}"
    )


def _guarded_advice(words: _Words) -> str:
    return (
        "Check Case review job history before confirming again. A new confirmation may pay again. "
        "This computer kept the confirmation and will not send a new purchase automatically; the "
        "next `write` looks it up with Cayu Cloud first (without buying). Running "
        f"`{words.forget()}` clears all kept requests for this Agent and cannot cancel work "
        "already started."
    )


def _guarded_warning(entries: Sequence[Mapping[str, Any]], words: _Words) -> str:
    listed = "; ".join(_describe_kept(entry) for entry in entries)
    return (
        f"Kept guarded confirmation(s): {listed}. The job may still start or may already have "
        f"run. {_guarded_advice(words)}"
    )


def _unverified_pending_error(entries: Sequence[Mapping[str, Any]], words: _Words) -> Exception:
    return _command_error("case_writes_unverified_pending", _unverified_warning(entries, words))


def _job_of(answer: Mapping[str, Any]) -> dict[str, Any]:
    job = answer.get("job")
    job_id = job.get("job_id") if isinstance(job, dict) else None
    if not isinstance(job, dict) or not isinstance(job_id, str) or not job_id.strip():
        raise CloudApiError("api_response_invalid", "Cayu Cloud answered without the job.")
    return job


def _lost(
    exc: CloudApiError, request: Mapping[str, Any], words: _Words, *, guarded: bool = False
) -> CloudApiError:
    explained = exc if _positive_route_missing(exc) else _explained(exc)
    advice = _guarded_advice(words) if guarded else _unverified_advice(words)
    return _reworded(
        explained,
        f"{explained} The job may still start or may already have run ({_describe_kept(request)}). "
        f"{advice}",
        category="case_writes_outcome_unknown",
    )


def _confirmation_id(state: CaseReviewState, entry: Mapping[str, Any]) -> str:
    """Deterministic UUID4 derived from the exact guarded request terms without the spending
    ceiling, in both terminal and --yes modes."""

    scope = state.scope or {}
    material = json.dumps(
        [
            "cayu.case-writes.confirm.v1",
            scope.get("api_url"),
            scope.get("organization_id"),
            scope.get("user_id"),
            scope.get("application_id"),
            entry["agent"],
            entry["start"],
            entry["end"],
            entry["estimate_binding"],
            entry.get("after_job_id"),
        ],
        separators=(",", ":"),
    ).encode("utf-8")
    return str(uuid.UUID(bytes=hashlib.sha256(material).digest()[:16], version=4))


def _guarded_body(entry: Mapping[str, Any], *, resolve_only: bool = False) -> dict[str, object]:
    body: dict[str, object] = {
        **_body(entry),
        "if_running": "return",
        "confirmation_id": entry["confirmation_id"],
        "estimate_binding": entry["estimate_binding"],
    }
    if resolve_only:
        body["resolve_only"] = True
    return body


def _guarded_disposition(answer: Mapping[str, Any]) -> str:
    true = [
        name
        for name in ("held", "start_unknown", "started", "replayed")
        if answer.get(name) is True
    ]
    if len(true) != 1:
        raise CloudApiError(
            "api_response_invalid", "Cayu Cloud answered with an ambiguous start disposition."
        )
    return true[0]


def _note_post_state_error(job_id: str, state: CaseReviewState, exc: Exception) -> None:
    note(
        f"cayu cloud: Cloud answered job {_cell(job_id)}, but this computer couldn't update its "
        f"kept state ({state.path}: {exc}). Inspect or remove that file after checking Case "
        "review job history; the job stands."
    )


def _duration_seconds(raw: object) -> int | None:
    if not isinstance(raw, str):
        return None
    match = _DURATION.fullmatch(raw)
    if match is None:
        return None
    return int(timedelta(**{_UNITS[match.group(2)]: int(match.group(1))}).total_seconds())


def _same_bound(given: str | None, parsed: str | None, asked: object, instant: object) -> bool:
    if given is None:
        return asked is None
    if not isinstance(asked, str):
        return False
    given_seconds = _duration_seconds(given)
    asked_seconds = _duration_seconds(asked)
    if given_seconds is not None or asked_seconds is not None:
        return given_seconds is not None and given_seconds == asked_seconds
    return parsed is not None and _same_instant(parsed, instant) and _same_instant(parsed, asked)


def _same_request(
    arguments: argparse.Namespace,
    kept: Mapping[str, Any],
    *,
    start: str | None = None,
    end: str | None = None,
) -> bool:
    """Whether the new command repeats ``kept`` in resolved agent, ``--after-job`` and both window
    bounds (floored to whole seconds; durations compared in common units; omitted bounds match only
    omitted bounds). Used only to choose the message, exit status and whether ``--wait`` follows
    the recovered job; a recovery run never purchases regardless of this check."""

    return (
        (arguments.agent is None or arguments.agent.strip() == str(kept.get("agent") or "").strip())
        and _same_bound(arguments.since, start, kept.get("since"), kept["start"])
        and _same_bound(arguments.until, end, kept.get("until"), kept["end"])
        and arguments.after_job == kept.get("after_job_id")
    )


def _settle_guarded(
    state: CaseReviewState, cid: str, job: Mapping[str, Any], answer: Mapping[str, Any]
) -> None:
    try:
        state.drop_guarded_write(cid)
        state.remember_job(
            job["job_id"], agent=answer.get("agent"), window=answer.get("window") or {}
        )
    except Exception as state_exc:
        _note_post_state_error(job["job_id"], state, state_exc)


def _guarded_dry_run_notice(entries: Sequence[Mapping[str, Any]], words: _Words) -> str:
    listed = "; ".join(_describe_kept(entry) for entry in entries)
    return (
        f"Kept guarded confirmation(s): {listed}. `--dry-run` did not look them up or dismiss "
        f"them. Running `{words.forget()}` clears all kept requests for this Agent and cannot "
        "cancel work already started."
    )


def _guarded_kept_error(
    exc: CloudApiError, entry: Mapping[str, Any], words: _Words, *, extra: str = ""
) -> CloudApiError:
    refused = exc if _positive_route_missing(exc) else _explained(exc)
    detail = f" {extra}" if extra else ""
    return _reworded(
        refused,
        f"{refused}{detail} The job may still start or may already have run "
        f"({_describe_kept(entry)}). Check Case review job history before confirming again. A new "
        "confirmation may pay again. This computer kept the confirmation; running "
        f"`{words.forget()}` clears all kept requests for this Agent and cannot cancel work "
        "already started.",
        category="case_writes_outcome_unknown",
    )


def _resolve_guarded(
    client: CloudApiClient,
    path: str,
    entry: Mapping[str, Any],
    *,
    state: CaseReviewState,
    words: _Words,
) -> dict[str, Any]:
    safe_client = _same_identity_client(client, state)
    cid = str(entry["confirmation_id"])
    try:
        answer = safe_client.request(
            "POST",
            path,
            payload=_guarded_body(entry, resolve_only=True),
            query={"agent": str(entry["agent"])},
        )
        job = _job_of(answer)
        if _guarded_disposition(answer) != "replayed":
            raise CloudApiError(
                "api_response_invalid", "Cayu Cloud answered a lookup without a verified replay."
            )
    except CloudApiError as exc:
        reason = (
            exc.body.get("reason")
            if exc.code == "case_writes_recovery_unresolved" and isinstance(exc.body, dict)
            else None
        )
        extra = "Never drop or replace --after-job." if reason == "predecessor_unverified" else ""
        raise _guarded_kept_error(exc, entry, words, extra=extra) from None
    _settle_guarded(state, cid, job, answer)
    note(
        f"cayu cloud: earlier confirmation had started: job {_cell(job['job_id'])} "
        f"({_headline(job)}). Follow it with `{words.show(job['job_id'])}`."
    )
    resolved_agent = answer.get("agent") if isinstance(answer.get("agent"), str) else words.agent
    window = _mapping(answer.get("window"))
    return {
        "answer": answer,
        "earlier": {
            "request": dict(entry),
            "started": True,
            "job_id": job["job_id"],
            "agent": resolved_agent,
            "window": window,
            "job": job,
            "outcome": outcome(job),
            "follow_command": words.show(job["job_id"]),
            "again_command": words.write(
                {**window, "after_job_id": job["job_id"]},
                confirmed=None,
                agent=resolved_agent,
            ),
            "retry_command": words.retry(job),
            "retried_write_command": words.retried_write(job),
        },
    }


def _same_identity_client(client: CloudApiClient, state: CaseReviewState) -> CloudApiClient:
    from cayu.cli._cloud_auth import (
        CloudAuthError,
        CloudAuthStore,
        _cached_organization_credentials,
    )

    replace, login = client.rejected_api_key_provider, client.login
    if replace is None or login is None:
        return dataclasses.replace(client, rejected_api_key_provider=None)
    scope = state.scope or {}
    if (client.api_url.rstrip("/"), login.organization_id, login.user_id) != (
        scope.get("api_url"),
        scope.get("organization_id"),
        scope.get("user_id"),
    ):
        return dataclasses.replace(client, rejected_api_key_provider=None)
    store = CloudAuthStore(login.path)
    try:
        initial = store.load()
    except (CloudAuthError, OSError):
        return dataclasses.replace(client, rejected_api_key_provider=None)
    if (
        initial is None
        or initial.api_url.rstrip("/") != client.api_url.rstrip("/")
        or initial.user_id != login.user_id
    ):
        return dataclasses.replace(client, rejected_api_key_provider=None)
    expected_authority = (
        initial.api_url.rstrip("/"),
        initial.workos_api_hostname,
        initial.workos_client_id,
        initial.user_id,
    )
    allowed_saved_orgs = {login.organization_id, initial.organization_id}

    def guarded_replace(rejected: str) -> str:
        try:
            renewed = replace(rejected)
            current = store.load()
        except (CloudAuthError, OSError):
            return rejected
        if (
            current is None
            or (
                current.api_url.rstrip("/"),
                current.workos_api_hostname,
                current.workos_client_id,
                current.user_id,
            )
            != expected_authority
            or current.organization_id not in allowed_saved_orgs
        ):
            return rejected
        if current.organization_id != login.organization_id:
            cached = _cached_organization_credentials(store, current, login.organization_id)
            if cached is not None and (
                (
                    cached.api_url.rstrip("/"),
                    cached.workos_api_hostname,
                    cached.workos_client_id,
                    cached.user_id,
                )
                != expected_authority
                or cached.organization_id != login.organization_id
            ):
                return rejected
        return renewed

    return dataclasses.replace(client, rejected_api_key_provider=guarded_replace)


def _prompt_reconfirm(
    exc: CloudApiError, estimate: Mapping[str, Any], figure: Decimal, words: _Words
) -> None:
    note(f"cayu cloud: {_clouds_message(exc) or exc}")
    note(render_estimate(estimate))
    if not _yes(
        f"Write cases for Agent {_cell(words.application)}, spending up to about "
        f"{_plain(figure)} USD?"
    ):
        raise _command_error("not_confirmed", "Nothing was started.") from None


def _start_guarded(
    client: CloudApiClient,
    path: str,
    request: dict[str, Any],
    *,
    state: CaseReviewState,
    words: _Words,
    ceiling: Decimal | None,
    asks: bool,
) -> dict[str, Any]:
    safe_client = _same_identity_client(client, state)
    for _attempt in range(3):
        entry = {
            **request,
            "if_running": "return",
            "kept_at": _instant(datetime.now(UTC).replace(microsecond=0)),
        }
        entry["confirmation_id"] = _confirmation_id(state, entry)
        try:
            cid = state.keep_guarded_write(entry, require_clear=True)
        except UnverifiedWritesPendingError as pending:
            raise _unverified_pending_error(pending.entries, words) from None
        try:
            answer = safe_client.request(
                "POST", path, payload=_guarded_body(entry), query={"agent": str(entry["agent"])}
            )
            job = _job_of(answer)
            _guarded_disposition(answer)
        except CloudApiError as exc:
            if not _proven_not_dispatched(exc, purchase=True):
                raise _lost(exc, entry, words, guarded=True) from None
            try:
                state.drop_guarded_write(cid)
            except Exception as state_exc:
                note(
                    f"cayu cloud: couldn't update kept state ({state.path}) after Cloud's refusal "
                    f"({state_exc}). Inspect or remove that file after checking Case review job "
                    "history."
                )
            if (
                exc.status_code == 409
                and exc.code == "case_writes_recovery_unresolved"
                and isinstance(exc.body, dict)
                and exc.body.get("reason") == "predecessor_unverified"
            ):
                raise _reworded(
                    exc,
                    f"Cayu Cloud couldn't verify --after-job {_cell(entry.get('after_job_id'))} "
                    "for this agent, window, and account (predecessor_unverified). Nothing was "
                    "started. Check Case review job history and pass the job's exact --since "
                    "and --until, or omit --after-job for a different window.",
                    category="predecessor_unverified",
                ) from None
            if exc.code not in {"case_writes_cost_changed", "case_writes_target_mismatch"}:
                raise _explained(exc) from None
            estimate = exc.body.get("estimate") if isinstance(exc.body, dict) else None
            if not isinstance(estimate, dict):
                raise _explained(exc) from None
            _check_reprice_mode(estimate, expected_guarded=True)
            _check_reprice_terms(request, estimate, pinned_agent=str(request["agent"]))
            figure = Decimal(str(_cost(estimate)["at_most_usd"]))
            _check_ceiling(words.application, figure, ceiling)
            if not asks:
                raise _explained(exc) from None
            if _attempt == 2:
                if exc.code == "case_writes_target_mismatch":
                    raise _command_error(
                        "case_writes_target_changing",
                        "The Case review target kept changing while you confirmed it. Nothing was "
                        "started; run the command again.",
                    ) from None
                break
            binding, agent, window = (
                estimate.get("estimate_binding"),
                estimate.get("agent"),
                estimate.get("window"),
            )
            if not (
                isinstance(binding, str)
                and binding
                and isinstance(agent, str)
                and agent
                and isinstance(window, dict)
                and isinstance(window.get("start"), str)
                and isinstance(window.get("end"), str)
            ):
                raise CloudApiError(
                    "api_response_invalid",
                    "Cayu Cloud's updated estimate lacks guarded target data. Nothing was started.",
                ) from None
            _prompt_reconfirm(exc, estimate, figure, words)
            request = {
                **request,
                "agent": agent,
                "start": window["start"],
                "end": window["end"],
                "estimate_binding": binding,
                "confirmed": _plain(figure if ceiling is None else ceiling),
            }
            continue
        _settle_guarded(state, cid, job, answer)
        return answer
    raise _command_error(
        "case_writes_cost_changing",
        "What writing cases can spend kept growing while you confirmed it. Nothing was started; "
        "run the command again.",
    )


def _start(
    client: CloudApiClient,
    path: str,
    query: dict[str, str] | None,
    request: dict[str, Any],
    *,
    state: CaseReviewState,
    words: _Words,
    ceiling: Decimal | None,
    asks: bool = False,
    pinned_agent: str | None = None,
) -> dict[str, Any]:
    """POST the request, kept on this computer under a unique local id until Cloud answers
    cleanly. When Cloud refuses because the figure grew past the one confirmed, show the new one
    and ask again (a person at a terminal, within ``ceiling``); a script with --yes gets the
    refusal."""

    safe_client = _same_identity_client(client, state)
    for _attempt in range(3):
        kept = {**request, "kept_at": _instant(datetime.now(UTC).replace(microsecond=0))}
        try:
            local_id = state.keep_unverified_write(kept, require_clear=True)
        except UnverifiedWritesPendingError as pending:
            raise _unverified_pending_error(pending.entries, words) from None
        try:
            answer = safe_client.request("POST", path, payload=_body(request), query=query)
            job = _job_of(answer)
        except CloudApiError as exc:
            if not _proven_not_dispatched(exc):
                raise _lost(exc, kept, words) from None
            try:
                state.drop_unverified_writes([local_id])
            except Exception as state_exc:
                note(
                    f"cayu cloud: couldn't update kept state ({state.path}) after Cloud's refusal "
                    f"({state_exc}). Inspect or remove that file after checking Case review job "
                    "history."
                )
            if exc.code != "case_writes_cost_changed":
                raise _explained(exc) from None
            estimate = exc.body.get("estimate") if isinstance(exc.body, dict) else None
            if not isinstance(estimate, dict):
                raise _explained(exc) from None
            _check_reprice_mode(estimate, expected_guarded=False)
            _check_reprice_terms(request, estimate, pinned_agent=pinned_agent)
            figure = Decimal(str(_cost(estimate)["at_most_usd"]))
            _check_ceiling(words.application, figure, ceiling)
            if not asks:
                raise _explained(exc) from None
            if _attempt == 2:
                break
            _prompt_reconfirm(exc, estimate, figure, words)
            request = {**request, "confirmed": _plain(figure if ceiling is None else ceiling)}
            continue
        try:
            state.drop_unverified_writes([local_id])
            state.remember_job(
                job["job_id"], agent=answer.get("agent"), window=answer.get("window") or {}
            )
        except Exception as state_exc:
            _note_post_state_error(job["job_id"], state, state_exc)
        return answer
    raise _command_error(
        "case_writes_cost_changing",
        "What writing cases can spend kept growing while you confirmed it. Nothing was started; "
        "run the command again.",
    )


def _how_answered(answer: Mapping[str, Any], request: Mapping[str, Any]) -> str:
    """Whether this request `started` a job, Cloud `replayed` the job the same request started
    before, answered `held` (an unfinished job blocked this start), or `start_unknown` (Compass
    accepted the job, but Cloud couldn't confirm attribution). Explicit fields take precedence over
    legacy inference."""

    if answer.get("held") is True:
        return "held"
    if answer.get("start_unknown") is True:
        return "start_unknown"
    job_id = _mapping(answer.get("job")).get("job_id")
    if answer.get("started") is True:
        return "started"
    if answer.get("replayed") is True:
        return "replayed"
    if answer.get("cost") is not None and "started" not in answer:
        return "started"
    if job_id is not None and job_id == request.get("after_job_id"):
        return "held"
    return "replayed"


def _started(
    arguments: argparse.Namespace,
    client: CloudApiClient,
    answer: dict[str, Any],
    *,
    words: _Words,
    request: Mapping[str, Any],
    adopt_exit: bool = True,
    wait: bool = True,
) -> dict[str, Any]:
    job = answer["job"]
    job_id = job["job_id"]
    answered = _how_answered(answer, request)
    resolved_agent = answer.get("agent") if isinstance(answer.get("agent"), str) else None
    output: dict[str, Any] = {
        "operation": "cases.write",
        "result": answer,
        "started": answered == "started",
        "replayed": answered == "replayed",
        "held": answered == "held",
        "start_unknown": answered == "start_unknown",
        "follow_command": words.show(job_id),
        "again_command": None
        if answered == "held"
        else words.write(
            {**(answer.get("window") or {}), "after_job_id": job_id},
            confirmed=None,
            agent=resolved_agent,
        ),
    }
    if answered == "held":
        # Never follow or adopt another unfinished job's outcome or exit status as our start.
        if HELD_EXIT != 0:
            output["_exit_status"] = HELD_EXIT
        return _with_outcome(output, answer["job"], words, adopt_exit=False)
    if arguments.wait and wait and job.get("status") not in FINISHED:
        final, stopped = _follow(
            client,
            f"{_writes_path(words.application)}/{quote(job_id, safe='')}",
            job,
            poll=arguments.poll_seconds,
            wait=arguments.wait_seconds,
            show=words.show(job_id),
        )
        answer["job"] = final
        output["stopped_waiting"] = stopped
    return _with_outcome(output, answer["job"], words, adopt_exit=adopt_exit)


def writes_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: str,
    state: CaseReviewState,
    recovery_arguments: Sequence[str] = (),
) -> dict[str, Any]:
    """`cases writes list|show`."""

    words = _Words(application_id, None, recovery_arguments, person=state.person)
    path = _writes_path(application_id)
    if arguments.writes_command == "list":
        unverified = state.unverified_writes()
        if unverified:
            note(f"cayu cloud: {_unverified_warning(unverified, words)}")
        guarded_kept = state.guarded_writes()
        if guarded_kept:
            note(f"cayu cloud: {_guarded_warning(guarded_kept, words)}")
        items = []
        for kept in state.jobs():
            job_id = kept["job_id"]
            try:
                read = client.request("GET", f"{path}/{quote(job_id, safe='')}")
                job = read.get("job")
                items.append(
                    {
                        "job_id": job_id,
                        "job": job,
                        "outcome": outcome(_mapping(job)),
                        "retry_command": words.retry(_mapping(job)),
                        "retried_write_command": words.retried_write(_mapping(job)),
                        "error": None,
                    }
                )
            except CloudApiError as exc:
                error = _explained_job(exc, application_id, job_id)
                items.append(
                    {
                        "job_id": job_id,
                        "job": None,
                        "outcome": None,
                        "retry_command": None,
                        "retried_write_command": None,
                        "error": {
                            "category": error.category,
                            "code": error.code,
                            "message": str(error),
                        },
                    }
                )
        return {
            "operation": "cases.writes.list",
            "result": {"items": items},
            "_text_only": {"cases_list_command": words.cases_list()},
        }
    if arguments.wait:
        _validate_wait(arguments.poll_seconds, arguments.wait_seconds)
    job_path = f"{path}/{quote(arguments.job_id, safe='')}"
    try:
        read = client.request("GET", job_path)
    except CloudApiError as exc:
        raise _explained_job(exc, application_id, arguments.job_id) from None
    job = read.get("job")
    if not isinstance(job, dict):
        raise CloudApiError("api_response_invalid", "Cayu Cloud answered without the job.")
    output: dict[str, Any] = {"operation": "cases.writes.show", "result": read}
    if arguments.wait and job.get("status") not in FINISHED:
        final, stopped = _follow(
            client,
            job_path,
            job,
            poll=arguments.poll_seconds,
            wait=arguments.wait_seconds,
            show=words.show(arguments.job_id),
        )
        read["job"] = final
        output["stopped_waiting"] = stopped
    return _with_outcome(output, read["job"], words)


def _reported_outcome(job: Mapping[str, Any]) -> str | None:
    """Cloud's own finished outcome on a `succeeded` job, or None when absent or unrecognized."""

    if job.get("status") != "succeeded":
        return None
    reported = job.get("outcome")
    return reported if isinstance(reported, str) and reported in _FINISHED_OUTCOMES else None


def outcome(job: Mapping[str, Any]) -> str:
    """What came of a job: `unknown` when Cloud couldn't read its status or result, `running`
    until it finishes, `failed`, `cases_proposed`, `cases_waiting`, else `no_cases`."""

    status = job.get("status")
    if status == "unknown" or (status is None and job.get("outcome") == "unknown"):
        return "unknown"
    if status not in FINISHED:
        return "running"
    if status == "failed":
        return "failed"
    if (reported := _reported_outcome(job)) is not None:
        return reported
    cases = _mapping(_mapping(job.get("case_proposals")).get("cases"))
    if _count(cases.get("proposed")) > 0:
        return "cases_proposed"
    if _count(cases.get("waiting")) > 0:
        return "cases_waiting"
    return "no_cases"


def _count(value: object) -> int:
    return value if type(value) is int else 0


def _with_outcome(
    output: dict[str, Any], job: Mapping[str, Any], words: _Words, *, adopt_exit: bool = True
) -> dict[str, Any]:
    output["outcome"] = outcome(job)
    output["retry_command"] = words.retry(job)
    output["retried_write_command"] = words.retried_write(job)
    output["_text_only"] = {"cases_list_command": words.cases_list()}
    if adopt_exit:
        if output["outcome"] in {"failed", "no_cases"}:
            output["_exit_status"] = NOTHING_CAME_EXIT
        elif job.get("status") == "succeeded" and output["outcome"] == "unknown":
            output["_exit_status"] = RESULT_UNKNOWN_EXIT
    return output


def _follow(
    client: CloudApiClient,
    path: str,
    job: dict[str, Any],
    *,
    poll: float,
    wait: float,
    show: str,
) -> tuple[dict[str, Any], bool]:
    """The job once Compass finished it, read every ``poll`` seconds, backing off to
    `BACKOFF_SECONDS` after network or server errors; and whether Ctrl-C stopped the wait.
    Each change of status is said on standard error, and once a minute that it's still under
    way; nothing more is known of a job's progress until it finishes."""

    deadline = _monotonic() + wait
    delay = poll
    headline = _headline(job)
    said = _monotonic()
    note(f"cayu cloud: job {job.get('job_id')}: {headline}.")
    try:
        while job.get("status") not in FINISHED:
            if _monotonic() >= deadline:
                raise CloudApiError(
                    "wait_timeout",
                    f"Job {job.get('job_id')} didn't finish within {wait:g} seconds; it goes on. "
                    f"Follow it with `{show}`.",
                )
            _sleep(max(0.0, min(delay, deadline - _monotonic())))
            try:
                read = client.request("GET", path)
            except CloudApiError as exc:
                if not _transient(exc):
                    raise
                delay = min(delay * 2, BACKOFF_SECONDS)
                note(f"cayu cloud: couldn't read the job ({exc}); reading it again in {delay:g} s.")
                continue
            delay = poll
            found = read.get("job")
            if not isinstance(found, dict):
                raise CloudApiError("api_response_invalid", "Cayu Cloud answered without the job.")
            job = found
            current = _headline(job)
            if current != headline:
                headline = current
                said = _monotonic()
                note(f"cayu cloud: job {job.get('job_id')}: {headline}.")
            elif _monotonic() - said >= _STILL_SECONDS:
                said = _monotonic()
                note(f"cayu cloud: job {job.get('job_id')}: still {headline}.")
    except KeyboardInterrupt:
        note(f"cayu cloud: stopped waiting; the job goes on. Follow it with `{show}`.")
        return job, True
    return job, False


def _transient(exc: CloudApiError) -> bool:
    return exc.category in {"api_unavailable", "agent_starting"} or (
        exc.status_code in _TRANSIENT_STATUSES
    )


def _validate_wait(poll_seconds: float, wait_seconds: float) -> None:
    if not 0 < poll_seconds <= wait_seconds:
        raise CloudApiError(
            "invalid_wait", "poll-seconds and wait-seconds must be positive and ordered."
        )


def _cost(answer: Mapping[str, Any]) -> dict[str, Any]:
    cost = answer.get("cost")
    if not isinstance(cost, dict):
        raise CloudApiError("api_response_invalid", "Cayu Cloud's estimate has no cost.")
    try:
        figure = Decimal(str(cost.get("at_most_usd")))
    except InvalidOperation:
        figure = None
    if figure is None or not figure.is_finite() or figure < 0:
        raise CloudApiError("api_response_invalid", "Cayu Cloud's estimate has no figure.")
    return cost


def _read_guarded_start(estimate: Mapping[str, Any]) -> bool | None:
    if "guarded_start" not in estimate:
        return False
    raw = estimate["guarded_start"]
    if raw is None:
        return None
    if not isinstance(raw, bool):
        raise CloudApiError(
            "api_response_invalid",
            "Cayu Cloud answered with an invalid guarded_start value. Nothing was sent.",
        )
    return raw


def _check_reprice_mode(estimate: Mapping[str, Any], *, expected_guarded: bool) -> None:
    if "guarded_start" not in estimate:
        return
    if estimate["guarded_start"] is not expected_guarded:
        raise _command_error(
            "case_writes_mode_changed",
            "The way this install starts Write cases changed or couldn't be checked while "
            "the request was being repriced. Nothing was started; run the command again.",
        )


def _check_reprice_terms(
    request: Mapping[str, Any], estimate: Mapping[str, Any], *, pinned_agent: str | None
) -> None:
    agent = estimate.get("agent")
    if request.get("requested_agent") is not None:
        _check_estimate_agent(request.get("requested_agent"), agent, updated=True)
    expected_start, expected_end = request["start"], request["end"]
    bounds = _parse_window_bounds(estimate.get("window"))
    agent_ok = (
        isinstance(agent, str) and bool(agent.strip()) and agent == pinned_agent
        if pinned_agent is not None
        else agent is None
    )
    window_ok = (
        bounds is not None
        and _same_instant(bounds[0], expected_start)
        and _same_instant(bounds[1], expected_end)
    )
    if agent_ok and window_ok:
        return
    actual_window = (
        f"{utc_time(bounds[0])} to {utc_time(bounds[1])}"
        if bounds is not None
        else "unreadable window"
    )
    actual_agent = (
        f"agent {_cell(agent)!r}" if isinstance(agent, str) and agent.strip() else "no agent"
    )
    expected_agent = f"agent {_cell(pinned_agent)!r}" if pinned_agent is not None else "no agent"
    category = (
        "after_job_estimate_mismatch"
        if request.get("after_job_id") is not None
        else "case_writes_reprice_mismatch"
    )
    raise _command_error(
        category,
        f"Cayu Cloud's updated estimate ({actual_window}, {actual_agent}) is for something "
        f"else than was asked ({utc_time(expected_start)} to {utc_time(expected_end)}, "
        f"{expected_agent}). Nothing was started; run the command again.",
    )


def _check_estimate_agent(requested: object, resolved: object, *, updated: bool = False) -> None:
    if requested is None:
        return
    if not isinstance(requested, str) or not requested.strip():
        raise _command_error(
            "invalid_agent",
            "--agent was given without a name. Name the watched agent, or leave --agent out. "
            "Nothing was started.",
        )
    if not isinstance(resolved, str) or not resolved.strip() or resolved != requested:
        kind = "updated estimate" if updated else "estimate"
        actual = (
            f"agent {_cell(resolved)!r}"
            if isinstance(resolved, str) and resolved.strip()
            else "no agent"
        )
        raise _command_error(
            "case_writes_agent_mismatch",
            f"Cayu Cloud's {kind} is for {actual}, not --agent {_cell(requested)!r}. "
            "Nothing was started.",
        )


def _check_ceiling(application_id: str, figure: Decimal, ceiling: Decimal | None) -> None:
    if ceiling is not None and figure > ceiling:
        raise _command_error(
            "case_writes_over_ceiling",
            f"Writing cases for Agent {_cell(application_id)} could spend up to about "
            f"{_plain(figure)} USD, more than --at-most-usd {_plain(ceiling)}. Nothing was "
            "started. Run it with a higher --at-most-usd, or a shorter window, to write cases.",
        )


def _plain(value: Decimal) -> str:
    text = format(value, "f")
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _yes(question: str) -> bool:
    if not sys.stdin.isatty():
        raise _command_error(
            "confirmation_required",
            "Writing cases spends the Agent's money and needs a yes: run it at a terminal, or "
            "pass --yes with --at-most-usd AMOUNT. Nothing was started.",
        )
    print(f"{question} [y/N] ", end="", file=sys.stderr, flush=True)
    return sys.stdin.readline().strip().lower() in {"y", "yes"}


def _positive_route_missing(exc: CloudApiError) -> bool:
    """Positive FastAPI missing-route evidence only: unstructured 404 'Not Found' or 405
    'Method Not Allowed'. Never matches structured errors or empty/absent detail."""

    return (
        not exc.structured
        and exc.code is None
        and (
            (exc.status_code == 404 and exc.detail == "Not Found")
            or (exc.status_code == 405 and exc.detail == "Method Not Allowed")
        )
    )


def _proven_not_dispatched(exc: CloudApiError, *, purchase: bool = False) -> bool:
    """The single decision for whether a failure proves Compass was not asked to start a job.

    Closed allowlist:
    - connect-stage transport errors (`_NEVER_SENT`),
    - unstructured FastAPI 422 schema validation errors with `rejected_fields`,
    - registered structured `(status_code, code)` pairs in `_PRE_DISPATCH_REFUSALS`, and
    - on a guarded purchase (`purchase=True`), `409 case_writes_recovery_unresolved` with
      `reason == "predecessor_unverified"` (checked before Compass admission).

    Every other failure — including any unknown or unregistered code on any status 400..599,
    structured or unstructured 404/405 (missing-route checks belong to GET `/estimate` and GET
    `/writes/{id}`, before any POST), `409 request_unresolved`, `409
    case_writes_recovery_unresolved` (any other reason), `409 compass_refused`, coded `422
    invalid_request`, `502
    invalid_compass_record`, `503 compass_unavailable`, `504 compass_outcome_unknown`, invalid 2xx
    answers, and post-send transport errors — returns False so the kept entry stays and blocks
    subsequent starts."""

    if exc.category == "api_response_invalid":
        return False
    if exc.transport_error is not None:
        return exc.transport_error in _NEVER_SENT
    if exc.status_code is None:
        return False
    if exc.structured:
        if (
            purchase
            and exc.status_code == 409
            and exc.code == "case_writes_recovery_unresolved"
            and isinstance(exc.body, dict)
            and exc.body.get("reason") == "predecessor_unverified"
        ):
            return True
        return exc.code is not None and (exc.status_code, exc.code) in _PRE_DISPATCH_REFUSALS
    return exc.status_code == 422 and exc.code is None and bool(exc.rejected_fields)


def _explained(exc: CloudApiError) -> CloudApiError:
    """Cloud's refusal with its own sentence and code, and what to do where the CLI knows."""

    if _positive_route_missing(exc):
        return _reworded(exc, NOT_OFFERED, category="case_writes_not_offered")
    if exc.status_code == 403 and exc.code == "person_required":
        return _reworded(
            exc,
            "Only a person asks Compass to write cases, since its case writers spend the "
            "Agent's money and name who asked; an Organization API key can't "
            "(person_required). Sign in with `cayu cloud login` and run the command again "
            "without an API key (no --api-key-file, and no context that holds one).",
        )
    said = _clouds_message(exc)
    if exc.code is None or said is None:
        return exc
    message = f"{said} ({exc.code})"
    agents = exc.body.get("agents") if isinstance(exc.body, dict) else None
    if exc.code == "agent_required" and isinstance(agents, list):
        named = ", ".join(_cell(agent) for agent in agents if isinstance(agent, str))
        if named:
            message += f" Name one with --agent: {named}."
    return _reworded(exc, message)


def _explained_job(exc: CloudApiError, application_id: str, job_id: str) -> CloudApiError:
    if exc.status_code == 404 and exc.code is None:
        return _reworded(
            exc,
            f"Compass has no case-writing job {_cell(job_id)} of Agent "
            f"{_cell(application_id)}'s watched agents, or this Cayu Cloud doesn't offer "
            "writing cases yet.",
            category="case_write_job_not_found",
        )
    return _explained(exc)


def _command_error(category: str, message: str) -> Exception:
    from cayu.cli.cloud import CloudCommandError

    return CloudCommandError(category, message)


class _Words:
    """The commands `cases write` suggests, acting where this one did. They never name an API
    key file: only a person writes cases, and a key would take precedence over a login."""

    def __init__(
        self,
        application: str,
        agent: str | None,
        recovery_arguments: Sequence[str],
        *,
        person: str | None = None,
    ) -> None:
        self.application = application
        self.agent = agent
        self.person = person
        scope = list(recovery_arguments)
        if "--api-key-file" in scope:
            index = scope.index("--api-key-file")
            del scope[index : index + 2]
        self._scope = scope

    def _cases(self, *words: str) -> str:
        return shlex.join(["cayu", "cloud", *cloud_options(self._scope), "cases", *words])

    def write(
        self, request: Mapping[str, Any], *, confirmed: object, agent: str | None = None
    ) -> str:
        words = ["write", *option_words("--application", self.application)]
        chosen_agent = self.agent if agent is None else agent
        if chosen_agent is not None:
            words += option_words("--agent", chosen_agent)
        if isinstance(request.get("start"), str):
            words += option_words("--since", request["start"])
        if isinstance(request.get("end"), str):
            words += option_words("--until", request["end"])
        if isinstance(request.get("after_job_id"), str):
            words += option_words("--after-job", request["after_job_id"])
        if confirmed is not None:
            words += [*option_words("--at-most-usd", str(confirmed)), "--yes"]
        return self._cases(*words)

    def forget(self) -> str:
        return self._cases("write", *option_words("--application", self.application), "--forget")

    def cases_list(self) -> str:
        return self._cases("list", *option_words("--application", self.application))

    def show(self, job_id: str) -> str:
        # A job id that could be read as an option comes last, after `--`.
        return self._cases(
            "writes",
            "show",
            *option_words("--application", self.application),
            *(("--wait", "--", job_id) if job_id.startswith("-") else (job_id, "--wait")),
        )

    def retry(self, job: Mapping[str, Any]) -> str | None:
        """The `cases retry-writers` command for the job's writers that won't run again by
        themselves, from the action Cloud names for them; None when it names none."""

        retry = _mapping(_mapping(job.get("case_proposals")).get("retry_writers"))
        return action_command(retry.get("action"), self._scope)

    def retried_write(self, job: Mapping[str, Any]) -> str | None:
        """The `cases write` over the job's own window, after it, that runs the writers its
        retry marks (`window_write_command`); None when its retry names no action."""

        retry = _mapping(_mapping(job.get("case_proposals")).get("retry_writers"))
        return window_write_command(
            retry.get("action"), job, self._scope, signed_in_person=self.person
        )


def _mapping(value: object) -> Mapping[str, Any]:
    """``value`` when it is a JSON object, else an empty one."""

    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


# --- What the commands print -------------------------------------------------------------


def utc_time(value: object) -> str:
    """An instant in UTC, as `cayu cloud activity` prints one (``2026-12-01 09:00:00Z``); text
    that isn't an instant with its zone is shown as given."""

    try:
        moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return _cell(value)
    if moment.tzinfo is None:
        return _cell(value)
    return moment.astimezone(UTC).strftime("%Y-%m-%d %H:%M:%SZ")


def render_estimate(estimate: Mapping[str, Any]) -> str:
    """The window and what writing cases there can spend, up to about, and what bounds it."""

    window = _mapping(estimate.get("window"))
    cost = _mapping(estimate.get("cost"))
    agent = estimate.get("agent")
    lines = [
        f"Write cases for Agent {_cell(estimate.get('application_id'))}"
        + ("" if not isinstance(agent, str) else f", agent {_cell(agent)}")
    ]
    span = f"{utc_time(window.get('start'))} to {utc_time(window.get('end'))}"
    days = window.get("lookback_days")
    if type(days) is int and _days(window) == days:
        span += f" (the {days} days Compass's passes read)"
    fields = [("Window", span)]
    figure = cost.get("at_most_usd")
    fields.append(("Up to about", f"{_cell(figure)} USD, {_bound(cost)}"))
    fields.append(
        (
            "Per fork",
            f"at most {_cell(cost.get('fork_budget_usd'))} USD; Compass's enrollment has "
            f"{_cell(cost.get('forks_left'))} of its {_cell(cost.get('max_forks'))} forks left",
        )
    )
    fields.append(
        (
            "Allowance",
            f"{_cell(cost.get('total_left_usd'))} of {_cell(cost.get('total_budget_usd'))} USD "
            f"left, until {utc_time(cost.get('allowance_expires_at'))}",
        )
    )
    lines += [f"  {(label + ':').ljust(_LABEL_WIDTH)} {value}" for label, value in fields]
    summary = cost.get("summary")
    if isinstance(summary, str):
        lines += ["", _cell(summary, limit=1000)]
    return "\n".join(lines)


def _days(window: Mapping[str, Any]) -> float | None:
    try:
        start = datetime.fromisoformat(str(window.get("start")).replace("Z", "+00:00"))
        end = datetime.fromisoformat(str(window.get("end")).replace("Z", "+00:00"))
    except ValueError:
        return None
    return (end - start) / timedelta(days=1)


def _bound(cost: Mapping[str, Any]) -> str:
    """What bounds the figure: what the allowance has left, or the forks left at the per-fork
    cap (Cloud's figure is the least of the two)."""

    try:
        figure = Decimal(str(cost.get("at_most_usd")))
        left = Decimal(str(cost.get("total_left_usd")))
    except InvalidOperation:
        return "the least of what the allowance has left and the forks left at the per-fork cap"
    if figure == left:
        return "what the model-run allowance has left"
    return (
        f"{_cell(cost.get('forks_left'))} forks left at the per-fork cap of "
        f"{_cell(cost.get('fork_budget_usd'))} USD"
    )


def _headline(job: Mapping[str, Any]) -> str:
    came = outcome(job)
    if came == "unknown":
        if job.get("status") == "succeeded":
            return "finished, but its result couldn't be read"
        return "unknown"
    reported = _reported_outcome(job)
    cases = _mapping(_mapping(job.get("case_proposals")).get("cases"))
    if came == "cases_proposed":
        if reported is not None:
            return "finished, cases proposed for review"
        return f"finished, {_cell(cases.get('proposed'))} proposed for review"
    if came == "cases_waiting":
        if reported is not None:
            return "finished, any unsent cases wait at Compass"
        return f"finished, {_cell(cases.get('waiting'))} waiting to be proposed"
    if came == "no_cases":
        return "finished, but no case came of it"
    return _cell(job.get("status"))


def _writer_rows(proposals: Mapping[str, Any]) -> list[tuple[str, str]]:
    rows: list[tuple[str, str]] = []
    outcomes = proposals.get("writer_outcomes")
    explained = 0
    for item in outcomes if isinstance(outcomes, list) else ():
        outcome = _mapping(item)
        writer = {
            key: value for key, value in outcome.items() if isinstance(value, str) and value.strip()
        }
        session, source = writer.get("session_id"), writer.get("source_id")
        parts = [f"Session {_cell(session, limit=MAX_SESSION_ID_BYTES)}"] if session else []
        if not parts and source:
            parts.append(f"Source {_cell(source, limit=MAX_SESSION_ID_BYTES)}")
        if writer.get("state"):
            parts.append(_cell(writer["state"]))
        count = outcome.get("cases")
        if type(count) is int and count >= 0:
            parts.append("1 case" if count == 1 else f"{count} cases")
        if outcome.get("read_back") is True:
            parts.append("from an earlier job")
        # A previously failed writer can be skipped and still count as a failure.
        if writer.get("state") in {"failed", "skipped"} and (
            writer.get("error") or writer.get("error_code")
        ):
            explained += 1
        for key in ("error_code", "error"):
            if writer.get(key):
                parts.append(_cell(writer[key], limit=1000))
        if parts:
            rows.append(("Writer", " · ".join(parts)))
        dropped = outcome.get("dropped")
        if isinstance(dropped, list):
            for drop in dropped:
                reason = _mapping(drop).get("reason")
                if isinstance(reason, str) and reason:
                    rows.append(("Dropped case", _cell(reason, limit=1000)))
    omitted = _count(proposals.get("writer_outcomes_omitted"))
    if omitted > 0:
        rows.append(
            ("Writers omitted", f"{omitted} more " + ("result" if omitted == 1 else "results"))
        )
    if _count(proposals.get("writers_failed")) > explained:
        rows.append(
            (
                "Failed writers",
                "the job doesn't say why each failed; each writer is a Compass probe, "
                "which keeps its error (`cayu cloud compass probe show`)",
            )
        )
    return rows


def render_job(
    job: Mapping[str, Any],
    retry_command: object = None,
    write_command: object = None,
    cases_list_command: object = None,
    *,
    reading_job: bool = False,
) -> list[str]:
    """A job's lines; ``retry_command`` is the `cases retry-writers` command its
    `retry_writers` action makes, offered after Cloud's sentence, and ``write_command`` the
    `cases write` over the job's own window that runs those writers once marked."""

    came = outcome(job)
    reported = _reported_outcome(job)
    outcome_message = job.get("outcome_message")
    note = outcome_message.strip() if isinstance(outcome_message, str) else ""
    proposals = job.get("case_proposals")
    proposals_message = (
        proposals.get("message").strip()
        if isinstance(proposals, dict) and isinstance(proposals.get("message"), str)
        else ""
    )
    lines = [f"Case-writing job {_cell(job.get('job_id'))}: {_headline(job)}"]
    fields: list[tuple[str, str]] = []
    if job.get("started_by") is not None:
        fields.append(("Asked by", _cell(job.get("started_by"))))
    window = _mapping(job.get("window"))
    if window.get("start") is not None or window.get("end") is not None:
        fields.append(
            ("Window", f"{utc_time(window.get('start'))} to {utc_time(window.get('end'))}")
        )
    if job.get("created_at") is not None:
        fields.append(("Asked at", utc_time(job.get("created_at"))))
    if job.get("finished_at") is not None:
        fields.append(("Finished", utc_time(job.get("finished_at"))))
    if job.get("status") == "unknown" and isinstance(outcome_message, str):
        fields.append(("Status", _cell(outcome_message, limit=1000)))
    elif job.get("status") is None and came == "unknown" and note:
        fields.append(("Status", _cell(note, limit=1000)))
    shown_result = False
    if reported is not None:
        if came == "unknown" and not note:
            note = "Cayu Cloud couldn't read what came of this job."
        if note and note != proposals_message:
            fields.append(("Result", _cell(note, limit=1000)))
            shown_result = True
    if isinstance(proposals, dict):
        # Each part only when the job carries it: a job refused before its writers ran has none.
        writers, failed = proposals.get("writers"), proposals.get("writers_failed")
        if writers is not None or failed is not None:
            fields.append(("Writers", f"{_cell(writers)} run, {_cell(failed)} failed"))
        fields.extend(_writer_rows(proposals))
        if proposals.get("unwritten") is not None:
            fields.append(("Sources unwritten", _cell(proposals.get("unwritten"))))
        cases = _mapping(proposals.get("cases"))
        suite = proposals.get("suite_id")
        if cases:
            fields.append(
                (
                    "Agent cases" if reported is not None else "Cases",
                    f"{_cell(cases.get('proposed'))} proposed, {_cell(cases.get('waiting'))} "
                    f"waiting, {_cell(cases.get('refused'))} refused"
                    + ("" if not isinstance(suite, str) else f" (suite {_cell(suite)})"),
                )
            )
        code, message = proposals.get("code"), proposals.get("message")
        if code is not None or message is not None:
            fields.append(
                (
                    "Why",
                    _cell(message if message is not None else "Compass gave no reason.", limit=1000)
                    + ("" if code is None else f" ({_cell(code)})"),
                )
            )
        elif came == "no_cases" and not shown_result:
            fields.append(("Why", "Compass proposed no case and gave no reason."))
        retry = proposals.get("retry_writers")
        if isinstance(retry, dict) and retry.get("message") is not None:
            fields.append(("Retry writers", _cell(retry.get("message"), limit=1000)))
    error = job.get("error")
    if isinstance(error, dict):
        fields.append(
            (
                "Failed",
                f"{_cell(error.get('message'), limit=1000)}"
                + ("" if error.get("code") is None else f" ({_cell(error.get('code'))})"),
            )
        )
    lines += [f"  {(label + ':').ljust(_LABEL_WIDTH)} {value}" for label, value in fields]
    if job.get("status") == "succeeded" and came == "unknown":
        check = (
            f"run `{_cell(cases_list_command, limit=2000)}`"
            if isinstance(cases_list_command, str)
            else "run `cayu cloud cases list`"
        )
        if reading_job:
            note_line = (
                "This job is finished, so running the command again won't change this job's "
                f"answer; {check} to see proposed cases waiting for review."
            )
        else:
            note_line = f"{check[0].upper()}{check[1:]} to see proposed cases waiting for review."
        lines += ["", note_line]
    if isinstance(retry_command, str):
        lines += [
            "",
            f"To mark those writers to run again, run `{_cell(retry_command, limit=2000)}`; it "
            "runs nothing and spends nothing. A later Write cases whose window holds their "
            "sessions runs them"
            + (
                f", such as this job's window again: `{_cell(write_command, limit=2000)}`, which "
                "prints its estimate and asks first."
                if isinstance(write_command, str)
                else "; it prints its estimate and asks first."
            ),
        ]
    return lines


def render_writes(output: Mapping[str, Any]) -> str:
    """What `write` and `writes list|show` print without `--json`."""

    operation = output["operation"]
    result = output["result"]
    cases_list_command = _mapping(output.get("_text_only")).get("cases_list_command")
    if operation == "cases.writes.list":
        items = result["items"]
        if not items:
            return (
                "This computer hasn't started a case-writing job for the Agent. Jobs started "
                "elsewhere aren't listed; read one with `cayu cloud cases writes show`."
            )
        blocks = []
        for item in items:
            job = item.get("job")
            if isinstance(job, dict):
                blocks.append(
                    "\n".join(
                        render_job(
                            job,
                            item.get("retry_command"),
                            item.get("retried_write_command"),
                            cases_list_command,
                            reading_job=True,
                        )
                    )
                )
            else:
                error = item.get("error") or {}
                blocks.append(
                    f"Case-writing job {_cell(item.get('job_id'))}: couldn't read it: "
                    f"{_cell(error.get('message'), limit=1000)}"
                )
        return "\n\n".join(blocks)
    if operation == "cases.writes.show":
        lines = render_job(
            result["job"],
            output.get("retry_command"),
            output.get("retried_write_command"),
            cases_list_command,
            reading_job=True,
        )
        if output.get("stopped_waiting"):
            lines += ["", "Stopped waiting; the job goes on."]
        return "\n".join(lines)
    if operation == "cases.write.forget":
        dropped = result["dropped"]
        if not dropped:
            return "No request whose answer was lost is kept for this Agent."
        return "\n".join(
            [
                *(
                    f"Cleared the kept request for {_describe_kept(request)}."
                    for request in dropped
                ),
                "Cleared all kept requests for this Agent on this computer; this cannot cancel "
                "work already started.",
            ]
        )
    if output.get("checked_earlier_only"):
        earlier_items = output.get("earlier_requests")
        latest = (
            _mapping(earlier_items[-1]) if isinstance(earlier_items, list) and earlier_items else {}
        )
        job = _mapping(latest.get("job"))
        window = _mapping(latest.get("window"))
        span = f"{utc_time(window.get('start'))} to {utc_time(window.get('end'))}"
        again = latest.get("again_command")
        next_step = (
            f"Run the command again to start it, or run `{again}` to write the earlier window "
            "again on purpose."
            if isinstance(again, str)
            else "Run the command again to start it, or pass --after-job "
            f"{_cell(job.get('job_id'))} to start another on purpose."
        )
        lines = [
            f"An earlier kept request for {span} was still open; it started job "
            f"{_cell(job.get('job_id'))} ({_cell(job.get('status'))}). Your new request was NOT "
            f"started. {next_step}",
            "",
            *render_job(
                job,
                latest.get("retry_command"),
                latest.get("retried_write_command"),
                cases_list_command,
            ),
        ]
        if job.get("status") not in FINISHED and isinstance(latest.get("follow_command"), str):
            lines += ["", f"Follow it with `{latest['follow_command']}`."]
        return "\n".join(lines)
    if not isinstance(result.get("job"), dict):
        command = output.get("write_command")
        return (
            render_estimate(result)
            + "\n\nNothing was started (--dry-run)."
            + ("" if not isinstance(command, str) else f" To start it: `{command}`")
        )
    job = result["job"]
    lines = []
    if output.get("held"):
        lines += [
            "An unfinished job blocked this start. Nothing new was queued. It may have finished "
            f"since; follow it with `{output['follow_command']}` and ask again once it has "
            "finished.",
            "",
        ]
    elif output.get("start_unknown"):
        cost = _mapping(result.get("cost"))
        lines += [
            f"Compass accepted job {_cell(job.get('job_id'))} (up to about "
            f"{_cell(cost.get('at_most_usd'))} USD), but Cayu Cloud couldn't confirm whether "
            "this request started it.",
            "",
        ]
    elif output.get("replayed"):
        lines += [
            f"This is the job your earlier request started: job {_cell(job.get('job_id'))} "
            f"({_cell(job.get('status'))}). To write this window again, run "
            f"`{output['again_command']}`.",
            "",
        ]
    else:
        cost = _mapping(result.get("cost"))
        lines += [
            f"Asked Compass to write cases for Agent {_cell(result.get('application_id'))}, "
            f"spending up to about {_cell(cost.get('at_most_usd'))} USD.",
            "",
        ]
    lines += render_job(
        job,
        output.get("retry_command"),
        output.get("retried_write_command"),
        cases_list_command,
    )
    if output.get("stopped_waiting"):
        lines += ["", "Stopped waiting; the job goes on."]
    if job.get("status") not in FINISHED and not output.get("held"):
        lines += ["", f"Follow it with `{output['follow_command']}`."]
    return "\n".join(lines)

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
- The start posts the estimate's own window, never a new "now". Cloud names a request by its
  window, the person and the job the request says it holds (`after_job_id`, `--after-job`), and
  answers a request it has seen with the job it started, before it prices anything. The request
  is kept on this computer before it is sent (`_cloud_case_state`) and dropped once Cloud
  answers. When the answer is lost, the next `write` for the Agent first shows the kept request
  and sends it again without a confirmed figure (`_ask_about`): Cloud answers the job it started,
  or, having seen no such request, refuses it with `case_writes_cost_changed` and starts
  nothing. So a lost answer never starts a job the person didn't confirm in that run. A kept
  request expires with the allowance it was confirmed under, and `write --forget` drops it.
- `--wait` follows the job until it succeeds or fails; Ctrl-C stops waiting, not the job.
- `writes show` reads one job (`GET .../case-review/writes/{job_id}`). Cloud has no route that
  lists an Agent's jobs, so `writes list` reads again each job this computer started or was
  answered.
- A job whose writers won't run again by themselves says so (`case_proposals.retry_writers`), with
  Cloud's sentence and, when a retry would reach them, the action that asks for one, which each
  job printed turns into its `cases retry-writers` command (`retry_command`, `_cloud_case_retry`)
  and the `cases write` over the job's own window that runs them once marked
  (`retried_write_command`): a writer runs only at a job whose window holds its session.

All three routes need a developer or admin signed in with `cayu cloud login`; Cloud refuses an
API key with `person_required`. A job that failed, or finished with no case proposed or waiting
(`agent_refused`, `case_writers_failed` and the like), exits 1; a refusal or a usage error exits 2.
"""

from __future__ import annotations

import argparse
import re
import shlex
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_case_retry import (
    action_command,
    cloud_options,
    option_words,
    window_write_command,
)
from cayu.cli._cloud_case_state import CaseReviewState, SignedIn
from cayu.cli._cloud_compass_probes import _clouds_message, _usd
from cayu.cli._cloud_features import _reworded
from cayu.cli._cloud_gateway import _route_missing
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
#: How often `--wait` says a job is still under way when nothing about it changed.
_STILL_SECONDS = 60.0
#: Transport errors before the request was sent (`_cloud_api._TRANSPORT_ERRORS`).
_NEVER_SENT = frozenset({"connect_failed", "connect_timeout", "pool_timeout"})
#: Cloud's refusals of a start that prove it started nothing for the request, from the order in
#: which Cayu Cloud's start route (`CaseWrites.start`) checks it:
#:
#: | Before Cloud looks for the request's job (proves nothing) | After it, for a request it never saw |
#: | --- | --- |
#: | the role gate (`person_required`, `developer_required`), the Agent (`agent_not_found`, `builtin_agent`, `agent_quarantined`), `case_writes_unconfigured`, `case_review_off`, the case service (`case_review_paused`, `case_review_setting_up`, `case_review_not_enabled`, `case_review_unavailable`), `compass_not_watching`, `case_proposals_not_granted`, `agent_required`, Compass's own refusals | `model_runs_not_allowed`, `case_writes_unpriced`, `cost_budget_unpriced`, `model_runs_used_up`, `forks_used_up`, `case_writes_cost_changed` |
#:
#: `invalid_case_window` comes before too, but a kept request names both ends of a window Cloud
#: took once, so it refuses that request as it would have the first time, when it started
#: nothing. Any refusal not listed is taken as proving nothing.
STARTED_NOTHING = frozenset(
    {
        "case_writes_cost_changed",
        "model_runs_not_allowed",
        "case_writes_unpriced",
        "cost_budget_unpriced",
        "model_runs_used_up",
        "forks_used_up",
        "invalid_case_window",
    }
)
#: Cloud's server errors after which Compass may have queued the job (`_answer_lost`).
_MAY_HAVE_STARTED = frozenset({"compass_outcome_unknown", "compass_unavailable"})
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
        return datetime.fromisoformat(str(left).replace("Z", "+00:00")) == datetime.fromisoformat(
            str(right).replace("Z", "+00:00")
        )
    except ValueError:
        return False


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
            "developer or admin signed in with `cayu cloud login`."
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
        metavar="NAME",
        help="The watched agent; needed only when Compass watches several of the Agent's.",
    )
    write.add_argument(
        "--after-job",
        metavar="JOB_ID",
        help=(
            "Ask again for a window you already have a job of: a new job after that one. "
            "Without it, a request for the same window answers its first job."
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
            "Drop the requests whose answer was lost, kept on this computer, without asking "
            "Cayu Cloud about them; start nothing."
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
            "proposed or waiting, exits 1."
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
    """`cases write`: settle any request whose answer was lost, then the estimate, the person's
    yes, and the start (see the module)."""

    if arguments.forget:
        return {"operation": "cases.write.forget", "result": {"dropped": state.forget_writes()}}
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
    words = _Words(application_id, arguments.agent, recovery_arguments)
    live, expired = state.pending_writes()
    for request in expired:
        note(
            "cayu cloud: dropped an earlier request whose answer was lost, for the window "
            f"{utc_time(request.get('start'))} to {utc_time(request.get('end'))}: the model-run "
            "allowance it was confirmed under has expired, so no job it started still spends."
        )
    earlier: list[dict[str, Any]] = []
    if live and arguments.dry_run:
        note(
            "cayu cloud: the answer to an earlier request was lost; the next `cases write` asks "
            "Cayu Cloud whether it started that job before anything else (it starts nothing)."
        )
    elif live:
        for request in live:
            found = _ask_about(client, path, request, state=state, words=words)
            earlier.append(found["earlier"])
            if found["answer"] is not None and _asks_again(arguments, request):
                # This command asks for that very request: Cloud's answer is its answer.
                output = _started(arguments, client, found["answer"], words=words, request=request)
                output["earlier_requests"] = earlier
                return output
    estimate_query = {
        **(query or {}),
        **({} if arguments.since is None else {"start": _when(arguments.since)}),
        **({} if arguments.until is None else {"end": _when(arguments.until)}),
    }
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
    request = {
        "agent": arguments.agent,
        "start": window["start"],
        "end": window["end"],
        "after_job_id": arguments.after_job,
        "since": arguments.since,
        "until": arguments.until,
        # The ceiling the person gave, else the figure they saw and said yes to.
        "confirmed": _plain(figure if ceiling is None else ceiling),
        "expires_at": cost.get("allowance_expires_at"),
    }
    answer = _start(
        client,
        path,
        query,
        request,
        state=state,
        words=words,
        ceiling=ceiling,
        asks=not arguments.yes,
    )
    output = _started(arguments, client, answer, words=words, request=request)
    if earlier:
        output["earlier_requests"] = earlier
    return output


def forget_command(directory: Path, signed_in: SignedIn, reference: str) -> dict[str, Any]:
    """`cases write --forget`: drop this person's kept requests for the Agent, read from this
    computer alone. ``reference`` is the Agent's id or a name it was used by, as given; Cloud
    is not asked, so it works while Cloud can't answer."""

    dropped = [
        request
        for state in CaseReviewState.matching(directory, signed_in, reference)
        for request in state.forget_writes()
    ]
    return {"operation": "cases.write.forget", "result": {"dropped": dropped}}


def _asks_again(arguments: argparse.Namespace, kept: Mapping[str, Any]) -> bool:
    """Whether this command asks for the kept request: the same watched agent, and no window end
    or job named that differs from it. An end is the same when it is given as it was (``3d``
    again) or names the same instant; one left out is taken as the kept one."""

    def same(given: str | None, asked: object, instant: object) -> bool:
        return given is None or given == asked or _same_instant(_when(given), instant)

    return (
        kept.get("agent") == arguments.agent
        and same(arguments.since, kept.get("since"), kept["start"])
        and same(arguments.until, kept.get("until"), kept["end"])
        and (arguments.after_job is None or arguments.after_job == kept.get("after_job_id"))
    )


def _body(request: Mapping[str, Any], *, confirmed: object) -> dict[str, object]:
    body: dict[str, object] = {"start": request["start"], "end": request["end"]}
    if request.get("after_job_id") is not None:
        body["after_job_id"] = request["after_job_id"]
    if confirmed is not None:
        body["confirmed_at_most_usd"] = confirmed
    return body


def _ask_about(
    client: CloudApiClient,
    path: str,
    request: Mapping[str, Any],
    *,
    state: CaseReviewState,
    words: _Words,
) -> dict[str, Any]:
    """Ask Cloud whether a kept request started its job, starting nothing.

    The request goes again exactly as it was, but without the figure confirmed for it. Cloud
    names a start by its window, the person and the job it holds, and answers a request it has
    seen with the job it started, whatever the figure; a request it hasn't seen is priced, and
    with no figure confirmed it is refused (409 `case_writes_cost_changed`) before anything is
    queued. So the answer is the job, or a refusal saying nothing was started. Either way the
    kept request is dropped; a lost answer again keeps it, and stops the command."""

    agent = request.get("agent")
    note(
        "cayu cloud: the answer to an earlier request was lost (kept "
        f"{utc_time(request.get('kept_at'))}): the window {utc_time(request.get('start'))} to "
        f"{utc_time(request.get('end'))}"
        + ("" if not isinstance(agent, str) else f" for agent {_cell(agent)}")
        + f", confirmed up to about {_cell(request.get('confirmed'))} USD. Asking Cayu Cloud "
        "whether it started that job; this starts nothing."
    )
    query = {"agent": agent} if isinstance(agent, str) else None
    try:
        answer = client.request("POST", path, payload=_body(request, confirmed=None), query=query)
    except CloudApiError as exc:
        if _answer_lost(exc):
            raise _lost(exc, request, words) from None
        if exc.code in STARTED_NOTHING:
            state.drop_write(request)
            note(f"cayu cloud: Cayu Cloud started nothing for it ({exc.code}); it is dropped.")
            return {"answer": None, "earlier": {"request": dict(request), "started": False}}
        # Refused before Cloud looked for the job: it may still have started one, so the
        # request stays kept until Cloud can answer it, or the person forgets it.
        refused = _explained(exc)
        raise _reworded(
            refused,
            f"{refused} That came before Cayu Cloud could say whether an earlier request "
            "whose answer was lost (the window "
            f"{utc_time(request['start'])} to {utc_time(request['end'])}) started a job, so it "
            "stays kept, and the next `cases write` asks again. Nothing was started now. To "
            f"drop it without asking, run `{words.forget()}`.",
        ) from None
    state.drop_write(request)
    job = _job_of(answer)
    state.remember_job(job["job_id"], agent=answer.get("agent"), window=answer.get("window") or {})
    note(
        f"cayu cloud: it had started: job {_cell(job['job_id'])} ({_headline(job)}). Follow it "
        f"with `{words.show(job['job_id'])}`."
    )
    return {
        "answer": answer,
        "earlier": {"request": dict(request), "started": True, "job_id": job["job_id"]},
    }


def _job_of(answer: Mapping[str, Any]) -> dict[str, Any]:
    job = answer.get("job")
    if not isinstance(job, dict) or not isinstance(job.get("job_id"), str):
        raise CloudApiError("api_response_invalid", "Cayu Cloud answered without the job.")
    return job


def _lost(exc: CloudApiError, request: Mapping[str, Any], words: _Words) -> CloudApiError:
    return _reworded(
        exc,
        f"{exc} Cayu Cloud may have started the job. The request is kept on this computer: the "
        "next `cases write` for this Agent asks Cayu Cloud whether it started that job (the "
        f"window {utc_time(request['start'])} to {utc_time(request['end'])}) before anything "
        "else, and that starts nothing new. To drop it without asking, run "
        f"`{words.forget()}`.",
        category="case_writes_outcome_unknown",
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
) -> dict[str, Any]:
    """POST the request, kept on this computer until Cloud answers it. When Cloud refuses
    because the figure grew past the one confirmed, show the new one and ask again (a person at a
    terminal, within ``ceiling``); a script with --yes gets the refusal."""

    for _attempt in range(3):
        kept = {**request, "kept_at": _instant(datetime.now(UTC).replace(microsecond=0))}
        state.keep_write(kept)
        try:
            answer = client.request(
                "POST", path, payload=_body(request, confirmed=request["confirmed"]), query=query
            )
        except CloudApiError as exc:
            if _answer_lost(exc):
                raise _lost(exc, request, words) from None
            state.drop_write(request)
            if exc.code != "case_writes_cost_changed":
                raise _explained(exc) from None
            estimate = exc.body.get("estimate") if isinstance(exc.body, dict) else None
            if not isinstance(estimate, dict):
                raise _explained(exc) from None
            figure = Decimal(str(_cost(estimate)["at_most_usd"]))
            _check_ceiling(words.application, figure, ceiling)
            if not asks:
                raise _explained(exc) from None
            note(f"cayu cloud: {_clouds_message(exc) or exc}")
            note(render_estimate(estimate))
            if not _yes(
                f"Write cases for Agent {_cell(words.application)}, spending up to about "
                f"{_plain(figure)} USD?"
            ):
                raise _command_error("not_confirmed", "Nothing was started.") from None
            request = {**request, "confirmed": _plain(figure if ceiling is None else ceiling)}
            continue
        state.drop_write(request)
        job = _job_of(answer)
        state.remember_job(
            job["job_id"], agent=answer.get("agent"), window=answer.get("window") or {}
        )
        return answer
    raise _command_error(
        "case_writes_cost_changing",
        "What writing cases can spend kept growing while you confirmed it. Nothing was started; "
        "run the command again.",
    )


def _how_answered(answer: Mapping[str, Any], request: Mapping[str, Any]) -> str:
    """Whether this request `started` a job, Cloud `replayed` the job the same request started
    before, or it answered the job the request named as `held` (still running). A Cloud that
    says so (`started`, `replayed`) is taken at its word; otherwise a start carries its cost,
    and the held job is the one the request named."""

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
) -> dict[str, Any]:
    job = answer["job"]
    job_id = job["job_id"]
    answered = _how_answered(answer, request)
    output: dict[str, Any] = {
        "operation": "cases.write",
        "result": answer,
        "started": answered == "started",
        "replayed": answered == "replayed",
        "held": answered == "held",
        "follow_command": words.show(job_id),
        # A new job after this one; none while the job named is the one still running.
        "again_command": None
        if answered == "held"
        else words.write({**(answer.get("window") or {}), "after_job_id": job_id}, confirmed=None),
    }
    if arguments.wait and job.get("status") not in FINISHED:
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
    return _with_outcome(output, answer["job"], words)


def writes_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: str,
    state: CaseReviewState,
    recovery_arguments: Sequence[str] = (),
) -> dict[str, Any]:
    """`cases writes list|show`."""

    words = _Words(application_id, None, recovery_arguments)
    path = _writes_path(application_id)
    if arguments.writes_command == "list":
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
        return {"operation": "cases.writes.list", "result": {"items": items}}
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


def outcome(job: Mapping[str, Any]) -> str:
    """What came of a job: `running` until it finishes, `failed`, `cases_proposed` when it
    proposed a case, `cases_waiting` when its cases wait to be proposed (the case service or
    Compass is paused), else `no_cases`: it finished and no case came of it."""

    status = job.get("status")
    if status not in FINISHED:
        return "running"
    if status == "failed":
        return "failed"
    cases = _mapping(_mapping(job.get("case_proposals")).get("cases"))
    if _count(cases.get("proposed")) > 0:
        return "cases_proposed"
    if _count(cases.get("waiting")) > 0:
        return "cases_waiting"
    return "no_cases"


def _count(value: object) -> int:
    return value if type(value) is int else 0


def _with_outcome(output: dict[str, Any], job: Mapping[str, Any], words: _Words) -> dict[str, Any]:
    output["outcome"] = outcome(job)
    output["retry_command"] = words.retry(job)
    output["retried_write_command"] = words.retried_write(job)
    if output["outcome"] in {"failed", "no_cases"}:
        output["_exit_status"] = NOTHING_CAME_EXIT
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
    status = job.get("status")
    said = _monotonic()
    note(f"cayu cloud: job {job.get('job_id')}: {_headline(job)}.")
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
            if job.get("status") != status:
                status = job.get("status")
                said = _monotonic()
                note(f"cayu cloud: job {job.get('job_id')}: {_headline(job)}.")
            elif _monotonic() - said >= _STILL_SECONDS:
                said = _monotonic()
                note(f"cayu cloud: job {job.get('job_id')}: still {_headline(job)}.")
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


def _answer_lost(exc: CloudApiError) -> bool:
    """Whether the start may have reached Compass and its answer was lost: a timeout or a cut
    connection after it was sent, a server error without Cloud's code (a proxy's, or Cloud
    failing part way), or Cloud saying Compass's outcome is unknown or that Compass didn't
    answer, which Cloud can say after Compass queued the job. A server error with any other
    code of Cloud's (`case_writes_unconfigured`, `case_review_unavailable` and the like) is a
    refusal Cloud gives before it asks Compass for anything."""

    if exc.transport_error is not None:
        return exc.transport_error not in _NEVER_SENT
    if exc.status_code is None or exc.status_code < 500:
        return False
    return exc.code is None or exc.code in _MAY_HAVE_STARTED


def _explained(exc: CloudApiError) -> CloudApiError:
    """Cloud's refusal with its own sentence and code, and what to do where the CLI knows."""

    if _route_missing(exc):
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
        self, application: str, agent: str | None, recovery_arguments: Sequence[str]
    ) -> None:
        self.application = application
        self.agent = agent
        scope = list(recovery_arguments)
        if "--api-key-file" in scope:
            index = scope.index("--api-key-file")
            del scope[index : index + 2]
        self._scope = scope

    def _cases(self, *words: str) -> str:
        return shlex.join(["cayu", "cloud", *cloud_options(self._scope), "cases", *words])

    def write(self, request: Mapping[str, Any], *, confirmed: object) -> str:
        words = ["write", *option_words("--application", self.application)]
        if self.agent is not None:
            words += option_words("--agent", self.agent)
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
        return window_write_command(retry.get("action"), job, self._scope)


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
    cases = _mapping(_mapping(job.get("case_proposals")).get("cases"))
    if came == "cases_proposed":
        return f"finished, {_cell(cases.get('proposed'))} proposed for review"
    if came == "cases_waiting":
        return f"finished, {_cell(cases.get('waiting'))} waiting to be proposed"
    if came == "no_cases":
        return "finished, but no case came of it"
    return _cell(job.get("status"))


def render_job(
    job: Mapping[str, Any], retry_command: object = None, write_command: object = None
) -> list[str]:
    """A job's lines; ``retry_command`` is the `cases retry-writers` command its
    `retry_writers` action makes, offered after Cloud's sentence, and ``write_command`` the
    `cases write` over the job's own window that runs those writers once marked."""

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
    proposals = job.get("case_proposals")
    if isinstance(proposals, dict):
        # Each part only when the job carries it: a job refused before its writers ran has none.
        writers, failed = proposals.get("writers"), proposals.get("writers_failed")
        if writers is not None or failed is not None:
            fields.append(("Writers", f"{_cell(writers)} run, {_cell(failed)} failed"))
        if _count(failed) > 0:
            # The job counts the writers that failed but doesn't say why each did; each writer
            # is a fork Compass keeps as a probe, with its error.
            fields.append(
                (
                    "Failed writers",
                    "the job doesn't say why each failed; each writer is a Compass probe, "
                    "which keeps its error (`cayu cloud compass probe show`)",
                )
            )
        if proposals.get("unwritten") is not None:
            fields.append(("Sources unwritten", _cell(proposals.get("unwritten"))))
        cases = _mapping(proposals.get("cases"))
        suite = proposals.get("suite_id")
        if cases:
            fields.append(
                (
                    "Cases",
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
        elif outcome(job) == "no_cases":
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
                            job, item.get("retry_command"), item.get("retried_write_command")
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
            result["job"], output.get("retry_command"), output.get("retried_write_command")
        )
        if output.get("stopped_waiting"):
            lines += ["", "Stopped waiting; the job goes on."]
        return "\n".join(lines)
    if operation == "cases.write.forget":
        dropped = result["dropped"]
        if not dropped:
            return "No request whose answer was lost is kept for this Agent."
        return "\n".join(
            f"Dropped the kept request for the window {utc_time(request.get('start'))} to "
            f"{utc_time(request.get('end'))} without asking Cayu Cloud about it."
            for request in dropped
        )
    if not isinstance(result.get("job"), dict):
        command = output.get("write_command")
        return (
            render_estimate(result)
            + "\n\nNothing was started (--dry-run)."
            + ("" if not isinstance(command, str) else f" To start it: `{command}`")
        )
    job = result["job"]
    lines: list[str] = []
    if output.get("held"):
        lines += [
            f"Job {_cell(job.get('job_id'))}, which you named with --after-job, is still under "
            "way, so nothing new was started. Follow it with "
            f"`{output['follow_command']}`, and ask for the window again once it has finished.",
            "",
        ]
    elif output.get("replayed"):
        lines += [
            f"This request was already started: showing that job ({_cell(job.get('job_id'))}, "
            f"{_cell(job.get('status'))}). To write this window again, run the same command "
            f"with --after-job {_cell(job.get('job_id'))}.",
            "",
        ]
    else:
        cost = _mapping(result.get("cost"))
        lines += [
            f"Asked Compass to write cases for Agent {_cell(result.get('application_id'))}, "
            f"spending up to about {_cell(cost.get('at_most_usd'))} USD.",
            "",
        ]
    lines += render_job(job, output.get("retry_command"), output.get("retried_write_command"))
    if output.get("stopped_waiting"):
        lines += ["", "Stopped waiting; the job goes on."]
    if job.get("status") not in FINISHED and not output.get("held"):
        lines += ["", f"Follow it with `{output['follow_command']}`."]
    return "\n".join(lines)

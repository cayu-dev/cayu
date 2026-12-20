"""`cayu cloud cases retry-writers`: ask again for an Agent's case writers that don't run again.

A case writer whose run ended without a usable result (its answer gave no usable case, its fork
is gone, its run's outcome is unclear, or its run stopped before any model call), or one the Agent
refused for good, is not run again by a later `cases write` unless someone asks; only a refused
one, or one stopped at the fork cap, also runs again by itself once the Agent answers Compass's
check differently. A developer or admin asks the Organization's Compass to run such writers
again (`POST /v1/applications/{id}/case-review/writes/retry-writers`, with `?agent=` naming the
watched agent when Compass watches several of the Agent's). That only marks them: nothing runs
and nothing is spent, and no fork is reserved. A writer marked gets one fresh fork at a later
`cases write` for the same watched agent whose window holds its session, priced and asked
about first as any; one outside that window stays marked.

The request carries an idempotency key, `--idempotency-key` or a fresh one, which the answer and
every error from Cloud or the network name: sent again by the same person under the same key, it
is answered as the first was and marks nothing twice.

Cloud's answer names the next call as an action (`{"method", "path"}`), and a case-writing job
names the retry the same way (`case_proposals.retry_writers.action`). Cloud's sentences name no
CLI command; `action_command` turns such an action into the `cayu cloud cases` command line that
makes the same call, taking the Agent and the watched agent from the action itself, and
`window_write_command` the `cases write` over a job's own window that runs the writers a retry
marks. Every command suggested joins a value that begins with a dash to its flag
(`option_words`), and none carries text the terminal filter (`_cell`) would change.
"""

from __future__ import annotations

import argparse
import re
import shlex
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Any, cast
from urllib.parse import parse_qs, quote, unquote, urlsplit

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_compass_probes import _clouds_message
from cayu.cli._cloud_features import _reworded
from cayu.cli._cloud_gateway import _route_missing
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_settings import _cell
from cayu.cli._cloud_writes import CloudWriteError, add_idempotency_key_argument, write_key

#: Transport errors before the request was sent (`_cloud_api._TRANSPORT_ERRORS`).
_NEVER_SENT = frozenset({"connect_failed", "connect_timeout", "pool_timeout"})
#: Cloud's server errors after which Compass may have marked the writers (`_answer_lost`).
_MAY_HAVE_MARKED = frozenset({"compass_outcome_unknown", "compass_unavailable"})
#: The `cases` command that makes each call Cloud names as an action, by the end of its path.
_ACTION_PATH = re.compile(r"/v1/applications/([^/?#]+)/case-review/writes(/retry-writers)?")
_LABEL_WIDTH = len("Idempotency key:")
#: The lengths Cloud takes for a watched agent's name in the ``agent`` query.
_AGENT_LENGTHS = range(1, 257)

NOT_OFFERED = (
    "This Cayu Cloud doesn't offer retrying case writers yet; it may be older than it. Nothing "
    "was changed."
)


def add_retry_parser(
    actions: argparse._SubParsersAction[argparse.ArgumentParser],
    *,
    render: Callable[..., str],
) -> None:
    """Add `retry-writers` to `cayu cloud cases`."""

    retry = actions.add_parser(
        "retry-writers",
        help="Mark an Agent's case writers that won't run again by themselves to run again.",
        description=(
            "Ask the Organization's Compass to run again the Agent's case writers whose run "
            "ended without a usable result, or that the Agent refused for good, which a later "
            "`cayu cloud cases write` doesn't run by themselves. This only marks them: it runs "
            "nothing, spends nothing and reserves no fork. A later `cayu cloud cases write "
            "--application AGENT` (and the same --agent) whose window holds a marked writer's "
            "session runs it, with one fresh fork as the forks and the model-run allowance "
            "permit; it prints its estimate and asks first. Needs a developer or admin signed "
            "in with `cayu cloud login`."
        ),
    )
    retry.add_argument("--application", required=True, help=APPLICATION_HELP)
    retry.add_argument(
        "--agent",
        metavar="NAME",
        help="The watched agent; needed only when Compass watches several of the Agent's.",
    )
    add_idempotency_key_argument(retry)
    add_output_argument(retry, render)


def retry_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: str,
    recovery_arguments: Sequence[str] = (),
) -> dict[str, Any]:
    """`cases retry-writers`: one request under its idempotency key, and the command that starts
    Write cases for the writers it marked, from Cloud's action."""

    if arguments.agent is not None and len(arguments.agent) not in _AGENT_LENGTHS:
        # Cloud refuses such an `agent` query before reading anything, without a reason.
        raise _command_error(
            "invalid_input",
            "--agent takes the name of a watched agent, 1 to 256 characters; leave it out while "
            "Compass watches only one of the Agent's agents. Nothing was sent.",
        )
    key = write_key(arguments, "cases.retry-writers")
    scope = _scope(recovery_arguments)
    path = f"/v1/applications/{quote(application_id, safe='')}/case-review/writes/retry-writers"
    query = None if arguments.agent is None else {"agent": arguments.agent}
    try:
        answer = client.request("POST", path, idempotency_key=key, query=query)
    except CloudApiError as exc:
        agent = [] if arguments.agent is None else option_words("--agent", arguments.agent)
        again = _cases(
            scope,
            "retry-writers",
            *option_words("--application", application_id),
            *agent,
            *option_words("--idempotency-key", key),
        )
        start = _cases(scope, "write", *option_words("--application", application_id), *agent)
        show = shlex.join(
            ["cayu", "cloud", *cloud_options(scope), "compass", "show", application_id]
        )
        raise CloudWriteError(
            _explained(exc, again=again, start=start, show=show), idempotency_key=key
        ) from None
    return {
        "operation": "cases.retry-writers",
        "result": answer,
        "idempotency_key": key,
        "write_command": action_command(answer.get("action"), recovery_arguments),
    }


def action_command(action: object, recovery_arguments: Sequence[str] = ()) -> str | None:
    """The `cayu cloud cases` command line that makes the call Cloud names as ``action``
    (``{"method": "POST", "path": ...}``): `retry-writers` for a retry of the case writers,
    `write` for a start of Write cases. The Agent is the one the path names and the watched agent
    the one its query names, decoded, never taken from anywhere else. None for no action, or one
    the CLI has no command for; the command never names an API key file, since only a person
    acts here."""

    target = _target(action)
    if target is None:
        return None
    command, application, agent = target
    return _cases(_scope(recovery_arguments), command, *_agent_words(application, agent))


def window_write_command(
    action: object,
    job: Mapping[str, Any],
    recovery_arguments: Sequence[str] = (),
    *,
    signed_in_person: str | None = None,
) -> str | None:
    """For a job whose ``retry_writers.action`` names a retry, the `cases write` that runs the
    writers it marks: a new job over the job's own window (``--since``, ``--until``) for the
    same Agent and watched agent, after this one (``--after-job``), since a request for a window
    the person already asked for answers its first job. A writer runs only at a job whose window
    holds its session, and the default window ends now and reaches back only as far as Compass's
    passes read. None when the action is no retry, the job belongs to another person, or the job
    doesn't give its window and id."""

    target = _target(action)
    window = job.get("window")
    job_id = job.get("job_id")
    if target is None or target[0] != "retry-writers" or not isinstance(window, dict):
        return None
    if signed_in_person is not None and job.get("started_by") != f"user:{signed_in_person}":
        return None
    start, end = window.get("start"), window.get("end")
    if not (_instant(start) and _instant(end) and isinstance(job_id, str) and job_id):
        return None
    assert isinstance(start, str) and isinstance(end, str)
    if _cell(job_id, limit=len(job_id)) != job_id:
        return None
    _, application, agent = target
    return _cases(
        _scope(recovery_arguments),
        "write",
        *_agent_words(application, agent),
        *option_words("--since", start),
        *option_words("--until", end),
        *option_words("--after-job", job_id),
    )


def _target(action: object) -> tuple[str, str, str | None] | None:
    """The `cases` command, Agent and watched agent of the call ``action`` names, or None."""

    if not isinstance(action, dict):
        return None
    call = cast("dict[str, Any]", action)
    if call.get("method") != "POST":
        return None
    path = call.get("path")
    if not isinstance(path, str):
        return None
    parts = urlsplit(path)
    found = _ACTION_PATH.fullmatch(parts.path)
    if found is None or parts.fragment:
        return None
    query = parse_qs(parts.query, keep_blank_values=True)
    agents = query.pop("agent", [])
    if query or len(agents) > 1 or any(not agent for agent in agents):
        return None
    application = unquote(found.group(1))
    named = [application, *agents]
    # Text the terminal filter would change can't be printed as it must be typed.
    if not application or any(_cell(value, limit=len(value)) != value for value in named):
        return None
    command = "retry-writers" if found.group(2) else "write"
    return command, application, agents[0] if agents else None


def _agent_words(application: str, agent: str | None) -> list[str]:
    words = option_words("--application", application)
    return words if agent is None else [*words, *option_words("--agent", agent)]


def _instant(value: object) -> bool:
    """Whether ``value`` is a time with its zone, as `cases write --since` takes one."""

    if not isinstance(value, str) or _cell(value, limit=len(value)) != value:
        return False
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return False
    return moment.tzinfo is not None


def option_words(flag: str, value: str) -> list[str]:
    """``flag`` and its ``value`` as a suggested command spells them. A value that could be
    read as an option (an idempotency key or a watched agent such as ``-canary``) is joined to
    its flag (``--agent=-canary``), as `cayu cloud deploy`'s next steps join one: argparse
    takes a separate ``-canary`` for an option, and the copied command would be a usage error."""

    return [f"{flag}={value}"] if value.startswith("-") else [flag, value]


def _scope(recovery_arguments: Sequence[str]) -> list[str]:
    """The command's own ``--context`` and ``--organization``, without an API key file: only a
    person asks for writers, and a key would take precedence over a login."""

    scope = list(recovery_arguments)
    if "--api-key-file" in scope:
        index = scope.index("--api-key-file")
        del scope[index : index + 2]
    return scope


def _cases(scope: Sequence[str], *words: str) -> str:
    return shlex.join(["cayu", "cloud", *cloud_options(scope), "cases", *words])


def cloud_options(scope: Sequence[str]) -> list[str]:
    """``scope``, `cayu cloud`'s own options as flag and value pairs (``--context``,
    ``--organization``), each spelled by `option_words`."""

    return [
        word
        for flag, value in zip(scope[::2], scope[1::2], strict=False)
        for word in option_words(flag, value)
    ]


def _answer_lost(exc: CloudApiError) -> bool:
    """Whether the request may have reached Compass and its answer was lost: a timeout or a cut
    connection after it was sent, a server error without Cloud's code, or Cloud saying Compass's
    outcome is unknown or that Compass didn't answer. A server error with another code of
    Cloud's (`case_writes_unconfigured`) is a refusal given before Compass was asked."""

    if exc.transport_error is not None:
        return exc.transport_error not in _NEVER_SENT
    if exc.status_code is None or exc.status_code < 500:
        return False
    return exc.code is None or exc.code in _MAY_HAVE_MARKED


def _explained(exc: CloudApiError, *, again: str, start: str, show: str) -> CloudApiError:
    """Cloud's refusal with its own sentence and code, and what to do next where Cloud's
    sentence doesn't say: a Cloud without the route, an API key where a person must ask, a
    Compass still starting (nothing reached it), the watched agents to choose from, a key Cloud
    refused, a disabled enrollment (whose settings ``show`` prints), an install without the case
    services, an answer Cloud couldn't read, and a request whose answer was lost. ``again``
    sends the same request under the same key; ``start`` is Write cases for the same agent."""

    if _route_missing(exc):
        return _reworded(exc, NOT_OFFERED, category="case_writer_retry_not_offered")
    if exc.status_code == 403 and exc.code == "person_required":
        return _reworded(
            exc,
            "Only a person asks for case writers to be retried, since each one gets a fresh "
            "fork that runs the Agent's model at a later Write cases and Compass records who "
            "asked; an Organization API key can't (person_required). Sign in with "
            "`cayu cloud login` and run the command again without an API key (no "
            "--api-key-file, and no context that holds one).",
        )
    if exc.starting:
        # Cloud answered that Compass is starting, after the CLI's own resends if any: the
        # request reached no Compass, so nothing was marked, and the same key is safe later.
        return _reworded(
            exc,
            "The Organization's Compass is still starting, so the request didn't reach it and "
            f"nothing was marked. Send it again in a minute with `{again}`, which keeps its key.",
        )
    if _answer_lost(exc):
        return _reworded(
            exc,
            f"{exc} The Organization's Compass may have marked the writers. Send the same "
            f"request again with `{again}`: sent by you under the same key, it is answered as "
            "the first was, and marks nothing twice.",
            category="case_writer_retry_outcome_unknown",
        )
    said = _clouds_message(exc)
    if exc.code is None or said is None:
        return exc
    message = f"{said} ({exc.code})"
    agents = exc.body.get("agents") if isinstance(exc.body, dict) else None
    if exc.code == "agent_required" and isinstance(agents, list):
        named = [
            f"`{_cell(shlex.join(option_words('--agent', agent)), limit=300)}`"
            for agent in agents
            if isinstance(agent, str)
        ]
        if named:
            message += f" Name one: {', '.join(named)}."
    elif exc.code in _NEXT:
        message += " " + _NEXT[exc.code].format(again=again, start=start, show=show)
    return _reworded(exc, message)


#: What to do next after a refusal whose sentence from Cloud doesn't say it.
_NEXT = {
    "agent_not_watched": "Name one it watches with --agent; nothing was marked.",
    "idempotency_key_required": (
        "Run the command again with such an --idempotency-key, or without one for a fresh key."
    ),
    "disabled": (
        "The Agent's Compass enrollment is disabled, so nothing was marked. Enroll the Agent "
        "again with the settings it has: `{show}` prints them (its watched agents in "
        "`enrollment.agents`, its fork limit in `enrollment.budget.max_forks`, and its "
        "schedule's `monthly_budget` and `mission_budget`, with `lookback_days` and `min_runs` "
        "where they were set). `cayu cloud compass enroll` takes each as an option and sets the "
        "whole enrollment, so an option left out takes Cloud's default, and it needs "
        "--monthly-budget-usd."
    ),
    "case_writes_unconfigured": (
        "Nothing was marked: retrying case writers needs an install that runs both, which "
        "only its operator can set up."
    ),
    "invalid_compass_record": (
        "Compass may or may not have marked writers. Send the same request again with "
        "`{again}`: if Compass marked them, it is answered as the first was and marks nothing "
        "twice; if not, it marks them now. A later Write cases whose window holds their "
        "sessions, such as `{start}` (the default window, ending now), runs any marked, and "
        "prints its estimate and asks first."
    ),
}


def _command_error(category: str, message: str) -> Exception:
    from cayu.cli.cloud import CloudCommandError

    return CloudCommandError(category, message)


def render_retry(output: Mapping[str, Any]) -> str:
    """What `retry-writers` prints without `--json`: Cloud's sentence, the writers marked, and
    the command that runs them."""

    result = output["result"]
    retried = result.get("retried")
    marked = (
        [item for item in retried if isinstance(item, str)] if isinstance(retried, list) else []
    )
    agent = result.get("agent")
    lines = [
        f"Case writers of Agent {_cell(result.get('application_id'))}"
        + ("" if not isinstance(agent, str) else f", agent {_cell(agent)}")
    ]
    fields = [
        ("Writers marked", ", ".join(_cell(item) for item in marked) if marked else "none"),
        ("Idempotency key", _cell(output.get("idempotency_key"), limit=200)),
    ]
    lines += [f"  {(label + ':').ljust(_LABEL_WIDTH)} {value}" for label, value in fields]
    summary = result.get("summary")
    if isinstance(summary, str):
        lines += ["", _cell(summary, limit=1000)]
    command = output.get("write_command")
    if isinstance(command, str):
        lines += [
            "",
            "Retrying ran nothing and spent nothing. A later Write cases whose window holds a "
            f"marked writer's session runs it: `{_cell(command, limit=2000)}` asks for the "
            "default window, which ends now and reaches back as far as Compass's passes read; "
            "give --since and --until for older sessions. It prints its estimate and asks "
            "first.",
        ]
    return "\n".join(lines)

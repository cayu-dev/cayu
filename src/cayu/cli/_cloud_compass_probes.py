"""`cayu cloud compass model-runs` and `cayu cloud compass probe`: probes on Cayu Cloud.

An enrollment lets Compass read and prepare, never run the model. A probe forks a session and
may run the model, so it needs a person twice: a signed-in developer or admin allows model runs
on the Agent, for a set time, under a per-fork cap, a total, both or neither as the person
sets them (`model-runs allow`, through Cloud's `/v1/applications/{agent}/compass/model-runs`);
and a signed-in person plans, starts and reads each probe (`probe plan|run|show`, through
`/v1/compass/agents/{agent}/probes`). Cloud names that person to Compass; an API key is
refused with `person_required`. The allowance ends on its own at its expiry or once its total
is spent, or with `model-runs off`.

`probe run` takes the options of Compass's own `compass probe run`, as request fields of the
same names (`--fact` as `facts`, `--host-tool` as `host_tools`); Cloud passes them on to Compass
as they are. Refusals keep Cloud's `code`; the ones a person can act on are said in plain words
with the command that helps (`refusal`).
"""

from __future__ import annotations

import argparse
import re
from collections.abc import Callable
from datetime import datetime
from decimal import Decimal
from typing import Any
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_compass_grants import _whole_number

MODEL_RUNS_WRITES = ("allow", "off")
PROBE_WRITES = ("plan", "run")
# Compass's limits on a probe request: checkpoints in a plan, a variant's trials in each arm,
# and the facts and host tools one probe names.
_MAX_PLAN = 50
_MAX_TRIALS = 20
_MAX_NAMED = 20
# An allowance lasts 1 to 720 hours, a week when left out.
_MAX_EXPIRY_HOURS = 720
# A cap in US dollars as Cloud takes it: at most 7 whole digits and 6 decimal places.
_USD = re.compile(r"\d{1,7}(\.\d{1,6})?")
# The rule fields that say what a variant's trial did; at most one is given.
_RULES = ("fixed_if", "fixed_unless", "kept_if", "kept_unless")
# `probe run` options and the request fields they set, beside `source_session_id` and `kind`.
_RUN_FIELDS = (
    "cursor",
    "question",
    "instructions",
    "model",
    "trials",
    "role",
    "finish",
    "answer_format",
    "attach_to",
    *_RULES,
    "facts",
    "host_tools",
)

# Sends one write: the operation's name, its path, its body and its query.
Write = Callable[[str, str, dict[str, object], dict[str, str] | None], dict[str, Any]]


def _usd(value: str) -> str:
    text = value.strip()
    if _USD.fullmatch(text) is None or Decimal(text) <= 0:
        raise argparse.ArgumentTypeError(
            "must be an amount of US dollars above 0, such as 2.50, with at most 6 decimal places"
        )
    return text


def _positive_whole_number(value: str) -> int:
    """A whole number above 0; Cloud checks any upper limit."""

    try:
        number = int(value)
    except ValueError:
        raise argparse.ArgumentTypeError("must be a whole number") from None
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def _time(value: str) -> str:
    try:
        moment = datetime.fromisoformat(value.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(
            "must be an ISO 8601 time with its zone, such as 2026-11-19T09:00:00Z"
        ) from None
    if moment.tzinfo is None:
        raise argparse.ArgumentTypeError("must include a time zone, such as Z or +00:00")
    return moment.isoformat()


def add_model_runs_parser(
    actions: argparse._SubParsersAction[argparse.ArgumentParser],
    *,
    application: Callable[[str], str],
) -> None:
    """Add `model-runs` to `cayu cloud compass`."""

    model_runs = actions.add_parser(
        "model-runs",
        description=(
            "Whether Compass may run the model on an Agent, for the probes people start. "
            "Allowing and turning off need a developer or admin signed in with `cayu cloud "
            "login`; each restarts the Agent's live service once."
        ),
    )
    run_actions = model_runs.add_subparsers(dest="model_runs_command", required=True)
    run_actions.add_parser(
        "show",
        description="The allowance on now, if any, and every allowance, newest first.",
    ).add_argument("application", type=application)

    allow = run_actions.add_parser(
        "allow",
        description=(
            "Allow Compass to run the model on the Agent, for probes a person starts, until "
            "the allowance expires or its total is spent. Replaces an allowance that is on."
        ),
    )
    allow.add_argument("application", type=application)
    allow.add_argument(
        "--fork-budget-usd",
        type=_usd,
        metavar="AMOUNT",
        help=(
            "The most one fork may spend, in US dollars; at most the total. Optional: "
            "without it no fork has a cap of its own."
        ),
    )
    allow.add_argument(
        "--total-budget-usd",
        type=_usd,
        metavar="AMOUNT",
        help=(
            "The most all of Compass's forks may spend together, in US dollars. Optional: "
            "without it there is no cap on all of them together."
        ),
    )
    for side in ("input", "output"):
        allow.add_argument(
            f"--reservation-{side}-tokens",
            type=_positive_whole_number,
            metavar="TOKENS",
            help=(
                f"The most {side} tokens one model step of a fork may use, reserved against "
                "the caps before each step. Give it, with the other reservation option, when "
                "Cayu Cloud can't read the Agent's models' limits; otherwise Cloud takes them "
                "from the models."
            ),
        )
    allow.add_argument(
        "--expires-in-hours",
        type=_whole_number(1, _MAX_EXPIRY_HOURS),
        metavar="HOURS",
        help=f"How long the allowance lasts, 1 to {_MAX_EXPIRY_HOURS} (default 168, a week).",
    )

    off = run_actions.add_parser(
        "off", description="Turn the allowance off now. With none on, nothing changes."
    )
    off.add_argument("application", type=application)
    off.add_argument("--note", help="Why, kept with the allowance (1 to 1000 characters).")


def add_probe_parser(
    actions: argparse._SubParsersAction[argparse.ArgumentParser],
    *,
    application: Callable[[str], str],
    seconds: Callable[[str], float],
    poll_seconds: float,
    wait_seconds: float,
) -> None:
    """Add `probe` to `cayu cloud compass`."""

    probe = actions.add_parser(
        "probe",
        description=(
            "Investigate a step of a session, or test a variant of it against a control arm, "
            "in forks. Needs a developer or admin signed in with `cayu cloud login`; running "
            "one also needs model runs allowed on the Agent (`model-runs allow`)."
        ),
    )
    probe_actions = probe.add_subparsers(dest="probe_command", required=True)

    plan = probe_actions.add_parser(
        "plan",
        description=(
            "Rank the steps in a window worth probing, with a suggested kind and question "
            "for each. Spends nothing. Compass plans as a job: prints the job, or with --wait "
            "the plan once the job is done."
        ),
    )
    plan.add_argument("application", type=application)
    plan.add_argument("--start", type=_time, required=True, help="The window's start.")
    plan.add_argument("--end", type=_time, required=True, help="The window's end.")
    plan.add_argument(
        "--limit",
        type=_whole_number(1, _MAX_PLAN),
        help=f"Rank at most this many steps, 1 to {_MAX_PLAN} (default 10).",
    )
    _add_target_arguments(plan, seconds, poll_seconds, wait_seconds)

    run = probe_actions.add_parser(
        "run",
        description=(
            "Start one probe: an investigation asks a question at a step of a session; a "
            "variant reruns the step with a change, in trials beside a control arm. Compass "
            "runs it as a job: prints the job, or with --wait the probe once the job is done."
        ),
    )
    run.add_argument("application", type=application)
    run.add_argument("source_session_id", metavar="SOURCE_SESSION_ID")
    run.add_argument("--kind", choices=("investigation", "variant"), required=True)
    run.add_argument(
        "--cursor",
        type=_whole_number(1, 2**63 - 1),
        help="The checkpoint: the source's transcript position before the model call to rerun.",
    )
    run.add_argument("--question", help="An investigation's question.")
    run.add_argument("--instructions", help="What a variant changes about the step.")
    run.add_argument("--model", help="A variant's model; the Agent must adopt the change.")
    run.add_argument(
        "--fact",
        action="append",
        dest="facts",
        metavar="TEXT",
        help=f"A known fact given as memory; repeat for each (at most {_MAX_NAMED}).",
    )
    run.add_argument(
        "--host-tool",
        action="append",
        dest="host_tools",
        metavar="NAME",
        help=(
            f"A host tool the fork may hold; repeat for each (at most {_MAX_NAMED}). By "
            "default it holds none."
        ),
    )
    run.add_argument(
        "--trials",
        type=_whole_number(1, _MAX_TRIALS),
        help=f"A variant's trials in each arm, the variant and its control (default 3, at "
        f"most {_MAX_TRIALS}).",
    )
    outcome = run.add_mutually_exclusive_group()
    outcome.add_argument(
        "--fixed-if",
        metavar="PATTERN",
        help="A variant's trial fixed the step when its answer matches this regular expression.",
    )
    outcome.add_argument(
        "--fixed-unless",
        metavar="PATTERN",
        help="A variant's trial fixed the step when its answer doesn't match this one.",
    )
    outcome.add_argument(
        "--kept-if",
        metavar="PATTERN",
        help="A guard: its trial kept the original answer when its answer matches this one.",
    )
    outcome.add_argument(
        "--kept-unless",
        metavar="PATTERN",
        help="A guard: its trial kept the original answer when its answer doesn't match this one.",
    )
    run.add_argument(
        "--role",
        choices=("failure", "guard"),
        help=(
            "A variant's checkpoint: a failure (the default) or a guard, where the step went "
            "fine; --kept-if and --kept-unless make it a guard."
        ),
    )
    run.add_argument(
        "--finish",
        help=(
            "The sentence a variant's run ends on, in both arms (default: state the next "
            "action and why)."
        ),
    )
    run.add_argument(
        "--answer-format",
        metavar="PATTERN",
        help=(
            "A regular expression the answer must contain; the rule reads its last match's "
            "'answer' group, and a trial without a match is unformatted."
        ),
    )
    run.add_argument(
        "--attach-to",
        metavar="FINDING_ID",
        help="A finding to attach the probe to once it has run, as you.",
    )
    _add_target_arguments(run, seconds, poll_seconds, wait_seconds)

    show = probe_actions.add_parser(
        "show",
        description=(
            "One probe, or one trial by its fork id: its state, result, who started it and "
            "what it cost, with each arm's trials for a variant."
        ),
    )
    show.add_argument("application", type=application)
    show.add_argument("probe_id")


def _add_target_arguments(
    command: argparse.ArgumentParser,
    seconds: Callable[[str], float],
    poll_seconds: float,
    wait_seconds: float,
) -> None:
    command.add_argument(
        "--agent",
        metavar="NAME",
        help="The watched agent; needed when the enrollment watches several.",
    )
    command.add_argument("--idempotency-key")
    command.add_argument(
        "--wait",
        action="store_true",
        help=(
            "Follow the job until it succeeds or fails and print its result; a failed job "
            "fails the command with its error."
        ),
    )
    command.add_argument("--poll-seconds", type=seconds, default=poll_seconds)
    command.add_argument(
        "--wait-seconds",
        type=seconds,
        default=wait_seconds,
        help="How long --wait follows the job before it gives up (default 30 minutes).",
    )


def _model_runs_path(application: str) -> str:
    return f"/v1/applications/{quote(application, safe='')}/compass/model-runs"


def model_runs_command(
    client: CloudApiClient,
    arguments: argparse.Namespace,
    *,
    answer: Callable[[str, dict[str, Any]], dict[str, Any]],
) -> dict[str, Any]:
    """Run one `model-runs` command and return its JSON answer."""

    action = arguments.model_runs_command
    operation = f"model-runs.{action}"
    path = _model_runs_path(arguments.application)
    if action == "show":
        return answer(operation, client.request("GET", path))
    if action == "allow":
        fork, total = arguments.fork_budget_usd, arguments.total_budget_usd
        if fork is not None and total is not None and Decimal(fork) > Decimal(total):
            raise ValueError(
                "--fork-budget-usd is the most one fork may spend, so it can't be above "
                "--total-budget-usd."
            )
        # Only what was given is sent: a cap left out is no cap, never zero.
        allowance: dict[str, object] = {
            field: value
            for field, value in (
                ("fork_budget_usd", fork),
                ("total_budget_usd", total),
                ("reservation_input_tokens", arguments.reservation_input_tokens),
                ("reservation_output_tokens", arguments.reservation_output_tokens),
                ("expires_in_hours", arguments.expires_in_hours),
            )
            if value is not None
        }
        return answer(operation, client.request("PUT", path, payload=allowance))
    if arguments.note is not None and not 1 <= len(arguments.note) <= 1_000:
        raise ValueError("--note is 1 to 1000 characters.")
    query = None if arguments.note is None else {"note": arguments.note}
    return answer(operation, client.request("DELETE", path, query=query))


def probe_command(
    client: CloudApiClient,
    arguments: argparse.Namespace,
    path: str,
    *,
    answer: Callable[[str, dict[str, Any]], dict[str, Any]],
    write: Write,
) -> dict[str, Any]:
    """Run one `probe` command and return its JSON answer.

    ``path`` is the Agent's `/v1/compass/agents/{agent}`; ``answer`` wraps what a read
    returned, and ``write`` sends a POST under the command's idempotency key.
    """

    action = arguments.probe_command
    operation = f"probe.{action}"
    if action == "show":
        probe = f"{path}/probes/{quote(arguments.probe_id, safe='')}"
        return answer(operation, client.request("GET", probe))
    query = None if arguments.agent is None else {"agent": arguments.agent}
    if action == "plan":
        if datetime.fromisoformat(arguments.start) >= datetime.fromisoformat(arguments.end):
            raise ValueError("--start must be before --end.")
        window: dict[str, object] = {"start": arguments.start, "end": arguments.end}
        if arguments.limit is not None:
            window["limit"] = arguments.limit
        return write(operation, f"{path}/probes/plan", window, query)
    return write(operation, f"{path}/probes", _run_request(arguments), query)


def _run_request(arguments: argparse.Namespace) -> dict[str, object]:
    """The probe `run` asks for: only the options given, under Compass's field names."""

    for option, given in (("--fact", arguments.facts), ("--host-tool", arguments.host_tools)):
        if given is not None and len(given) > _MAX_NAMED:
            raise ValueError(f"Give {option} at most {_MAX_NAMED} times.")
    if arguments.kind == "investigation" and arguments.question is None:
        raise ValueError("An investigation asks a question: give --question.")
    if arguments.kind == "variant" and arguments.cursor is None:
        raise ValueError("A variant reruns one step: give --cursor, the step's checkpoint.")
    request: dict[str, object] = {
        "source_session_id": arguments.source_session_id,
        "kind": arguments.kind,
    }
    for field in _RUN_FIELDS:
        value = getattr(arguments, field)
        if value is not None:
            request[field] = value
    return request


def not_found(exc: CloudApiError, arguments: argparse.Namespace) -> CloudApiError | None:
    """What Cloud's bare 404 means here: for `probe show`, no such probe of the Agent's; for
    the others, no such Agent, or a Cloud from before model runs or probes. Cloud's own codes
    say more."""

    if exc.status_code != 404 or exc.code is not None:
        return None
    application = arguments.application
    if arguments.compass_command == "model-runs":
        return CloudApiError(
            "compass_model_runs_unavailable",
            f"No Agent {application} in this Organization, or this Cayu Cloud can't allow "
            "Compass model runs yet.",
            status_code=404,
        )
    if arguments.probe_command == "show":
        return CloudApiError(
            "compass_probe_not_found",
            f"Compass has no probe {arguments.probe_id} of Agent {application}'s watched "
            f"agents, or there's no Agent {application} in this Organization.",
            status_code=404,
        )
    return CloudApiError(
        "application_not_found",
        f"No Agent {application} in this Organization, or it isn't enrolled in Compass, or "
        "this Cayu Cloud has no Compass probes yet.",
        status_code=404,
    )


def refusal(exc: CloudApiError, action: str, application: str) -> str | None:
    """Cloud's refusal of a `model-runs` or `probe` command in plain words, with what to do
    next, or None to keep Cloud's own message. ``action`` is `model-runs` or `probe`."""

    code = exc.code
    said = _clouds_message(exc)
    if action == "model-runs":
        what = "allow or turn off Compass model runs"
    else:
        what = "plan, start or read a Compass probe"
    allow = (
        f"`cayu cloud compass model-runs allow {application} --fork-budget-usd AMOUNT "
        "--total-budget-usd AMOUNT`"
    )
    if exc.status_code == 403 and code == "person_required":
        return (
            f"Only a person signed in with `cayu cloud login` may {what}; an API key, or an "
            "Agent's or Compass's own credentials, can't."
        )
    if exc.status_code == 403 and code == "developer_required":
        return (
            f"Only a developer or an administrator of the Organization may {what}; a member can't."
        )
    if exc.status_code == 409 and code == "model_runs_not_allowed":
        return (
            f"Compass may not run the model on Agent {application} now: no allowance is on, or "
            "it ended when it expired or its total was spent. A signed-in developer or admin "
            f"allows it with {allow}; `cayu cloud compass model-runs show {application}` shows "
            "the last allowance and how it ended. If one was just allowed, Compass may not "
            f"have seen it yet: `cayu cloud compass verify {application} --wait` has it check "
            "again."
        )
    if exc.status_code == 409 and code == "compass_not_enrolled":
        return (
            f"Agent {application} isn't enrolled in Compass, or its fork controller isn't "
            "Compass's, so Compass can't be allowed to run the model on it. Enroll it first: "
            f"`cayu cloud compass enroll {application} --agent NAME`."
        )
    if exc.status_code == 409 and code == "probes_unsupported":
        return (
            "This Organization's Compass doesn't run probes yet, so nothing was planned or "
            "started. It does once it runs a Compass release that serves them."
        )
    if exc.status_code == 409 and code == "model_unpriced":
        return _with_said(
            f"The model the agent in Agent {application} runs on has no price, so its fork "
            "caps can't hold a fork's spend, and Compass doesn't fork it.",
            said,
        )
    if exc.status_code == 409 and code == "not_forkable":
        return _with_said(
            f"Agent {application} says the agent can't be forked now, so Compass doesn't "
            "start a probe on it.",
            said,
        )
    if exc.status_code == 409 and code == "disabled":
        return (
            f"Agent {application}'s Compass enrollment is disabled, so Compass neither plans "
            f"nor runs probes on it. Enroll it again to enable it: `cayu cloud compass enroll "
            f"{application} --agent NAME`, naming each agent Compass should watch."
        )
    if exc.status_code == 409 and code == "cost_budget_unpriced":
        return _with_said(
            f"Agent {application}'s Compass enrollment caps its cost (max_cost) in a way "
            "Compass on Cayu Cloud can't price, so Compass doesn't run probes on it.",
            said,
        )
    if exc.status_code == 422 and code == "invalid_request":
        return _with_said("Compass can't run the probe as asked; nothing was started.", said)
    if exc.status_code == 422 and code == "agent_required":
        return (
            f"Agent {application}'s Compass enrollment watches several agents: name the one "
            "to probe with --agent NAME."
        )
    return None


def _clouds_message(exc: CloudApiError) -> str | None:
    """The message Cloud gave with its refusal, as the client kept it, or None."""

    prefix = f"Cayu Cloud API returned HTTP {exc.status_code}: "
    text = str(exc)
    return text.removeprefix(prefix) if text.startswith(prefix) else None


def _with_said(message: str, said: str | None) -> str:
    return message if said is None else f"{message} Cayu Cloud said: {said}"

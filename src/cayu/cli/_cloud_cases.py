"""`cayu cloud cases`: Arena case review for one Agent.

`status`, `enable` and `disable` (here) turn case review on or off; `write` and `writes`
(`_cloud_case_writes`) have Compass write cases from the Agent's sessions; `list`, `show`,
`edit`, `confirm` and `discard` (`_cloud_case_proposals`) review the cases proposed. `retry-writers`
(`_cloud_case_retry`) marks the case writers that don't run again by themselves to run again.
`check-output` (`_cloud_case_outputs`) proposes a case for one structured-output field.

Where the Organization runs its own Arena case service (the `case_review` built-in feature),
a signed-in developer or admin turns case review on for an Agent: Cayu Cloud enrolls the
Agent's current Release at that case service, binds the Agent to it, and, where the
Organization's Compass watches the Agent, grants Compass the right to propose cases for it.
Turning it off ends the grant and unbinds the Agent; its cases stay at the case service and
come back when case review is turned on again.

- `status` reads `GET /v1/applications/{id}/case-review`: the state (`off`, `enabling`, `on`,
  `disabling`), who turned it on and when, the Agent's id at Arena, whether Compass watches the
  Agent and may propose its cases, the case service's state and the last refusal. A developer or
  an admin, or an API key that can read.
- `enable` (`PUT`) and `disable` (`DELETE`) need a person signed in with `cayu cloud login`:
  Cloud refuses an API key with `person_required`. Each step is safe to repeat. `enable` again
  finishes a turn-on that stopped, and on an Agent already on only makes Compass's grant;
  `disable` finishes a turn-off that stopped, and also turns off one whose turn-on stopped.
  `disable` asks first unless `--yes`.

Cloud's refusals come through with its own sentence and code. A Cloud without the route (a 404
without a code) says the install doesn't offer case review yet (`case_review_unsupported`).
"""

from __future__ import annotations

import argparse
import dataclasses
import re
import shlex
import sys
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_case_outputs import (
    add_output_case_parser,
    output_case_command,
    render_output_case,
)
from cayu.cli._cloud_case_proposals import add_review_parsers, render_review, review_command
from cayu.cli._cloud_case_retry import (
    add_retry_parser,
    cloud_options,
    option_words,
    render_retry,
    retry_command,
)
from cayu.cli._cloud_case_state import CaseReviewState, SignedIn
from cayu.cli._cloud_case_writes import (
    add_write_parsers,
    render_writes,
    write_command,
    writes_command,
)
from cayu.cli._cloud_compass_probes import _clouds_message
from cayu.cli._cloud_features import _reworded
from cayu.cli._cloud_gateway import _route_missing
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_settings import _cell

#: The `cases` commands that turn case review on or off.
WRITES = ("enable", "disable")
ALLOWANCE_WRITES = (
    "set-portable-allowance",
    "withdraw-portable-allowance",
    "set-sealed-allowance",
    "withdraw-sealed-allowance",
)
POLICY_WRITES = ("set-mission-policy", "withdraw-mission-policy")
_DISCLOSURE = (
    "The evaluator for this Agent is shown the full development roster. "
    "It may be able to tell which groups are held out. Each admission spends one submission "
    "and is never refunded. A new confirmed-case mission needs two free submissions, "
    "one for the original and one for a candidate. Both the sealed and portable limits apply."
)
_SEALED_RAISE = (
    "Sets an admin allowance floor for sealed submissions (1 to 1,000). "
    "The higher of the derived allowance and this raise applies."
)
_SEALED_WITHDRAW = "Returns this agent to its derived sealed submission allowance."
_NO_REFUNDS = "Submissions already used are never refunded."
#: The `cases` commands that change the Agent's: turning case review on or off, starting
#: Compass's case writers or marking them to run again, and deciding a proposed case.
CHANGES = (
    *WRITES,
    *ALLOWANCE_WRITES,
    *POLICY_WRITES,
    "write",
    "retry-writers",
    "check-output",
    "edit",
    "confirm",
    "discard",
    "add-wrong-example",
)
#: The `cases` commands that keep requests on this computer, as the person signed in
#: (`_cloud_case_state`).
KEEPING = ("write", "writes", "list", "show", "edit", "confirm", "discard", "add-wrong-example")

#: How long `enable` and `disable` wait for Cloud's answer, from what one change may take there:
#: the router's wait for a sleeping case service (40 s, Cloud's `WAKE_SECONDS`) and six operator
#: exchanges of at most 60 s each (Cloud's `OPERATOR_SECONDS`): the index read, the enrollment,
#: the binding, the list of proposers, the removal of an old grant's digest and the new grant's
#: registration. A shorter wait would report a failure for a change that went on and finished.
CHANGE_TIMEOUT_SECONDS = 40.0 + 6 * 60.0

UNSUPPORTED = (
    "This Cayu Cloud doesn't offer case review per Agent yet; it may be older than it. "
    "Nothing changed."
)
#: Cloud's refusals after which the same command again finishes what it started.
_REPEATABLE = frozenset(
    {"case_review_changing", "case_review_outcome_unknown", "case_review_unavailable"}
)
_STATES = {
    "off": "off",
    "on": "on",
    "enabling": "turning on, stopped before it finished",
    "disabling": "turning off, stopped before it finished",
}
_SERVICES = {
    "not_enabled": "not turned on for the Organization",
    "setting_up": "being set up",
    "ready": "ready",
    "paused": "paused",
}
#: Transport errors before the request was sent (`_cloud_api._TRANSPORT_ERRORS`).
_NEVER_SENT = frozenset({"connect_failed", "connect_timeout", "pool_timeout"})
_LABEL_WIDTH = len("Last attempt failed:")
_MESSAGE_LIMIT = 500


def add_cases_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
    *,
    seconds: Callable[[str], float],
) -> None:
    """Add `cases` to `cayu cloud`."""

    group = commands.add_parser(
        "cases",
        help="Arena case review for an Agent: turn it on, write cases, review them.",
        description=(
            "Show whether Arena case review is on for one of the Organization's Agents and "
            "turn it on or off, write cases from the Agent's sessions, and review "
            "the cases proposed. Needs the Organization's case review feature "
            "(`cayu cloud features enable case_review`, by an admin)."
        ),
    )
    actions = group.add_subparsers(dest="cases_command", required=True)
    status = actions.add_parser(
        "status",
        help="Show whether case review is on for an Agent.",
        description=(
            "Show whether case review is on for the Agent, who turned it on and when, its id "
            "at Arena, whether the Organization's Compass watches it and may propose its "
            "cases, the case service's state and the last refusal. Needs a developer or an "
            "admin, or an API key that can read."
        ),
    )
    status.add_argument("--application", required=True, help=APPLICATION_HELP)
    add_output_argument(status, render_cases)

    enable = actions.add_parser(
        "enable",
        help="Turn case review on for an Agent.",
        description=(
            "Turn case review on for the Agent: Cayu Cloud enrolls its current Release at the "
            "Organization's case service and binds it, and grants the Organization's Compass "
            "the right to propose its cases where Compass watches the Agent. Safe to repeat: a "
            "turn-on that stopped part way finishes, and on an Agent already on it only makes "
            "the grant, once Compass watches the Agent. Needs a developer or an admin signed "
            "in with `cayu cloud login`; Cloud refuses an API key."
        ),
    )
    enable.add_argument("--application", required=True, help=APPLICATION_HELP)
    add_output_argument(enable, render_cases)

    disable = actions.add_parser(
        "disable",
        help="Turn case review off for an Agent.",
        description=(
            "Turn case review off for the Agent: Cayu Cloud ends Compass's grant to propose "
            "its cases and unbinds it. Its cases stay at the Organization's case service and "
            "come back when case review is turned on again. Safe to repeat, and it also turns "
            "off an Agent whose turn-on stopped. Asks first unless --yes. Needs a developer or "
            "an admin signed in with `cayu cloud login`; Cloud refuses an API key."
        ),
    )
    disable.add_argument("--application", required=True, help=APPLICATION_HELP)
    disable.add_argument("--yes", action="store_true", help="Turn it off without asking first.")
    add_output_argument(disable, render_cases)
    for name, help_text in (
        (
            "mission-policy",
            "Show the approved target, model and per-observation cap for confirmed cases.",
        ),
        (
            "set-mission-policy",
            "Approve private trials as an Organization admin. Both submission allowances are separate.",
        ),
        ("withdraw-mission-policy", "Stop authorizing private trials for this Agent."),
    ):
        command = actions.add_parser(name, help=help_text, description=help_text)
        command.add_argument("--application", required=True, help=APPLICATION_HELP)
        if name == "set-mission-policy":
            command.add_argument("--eval-target", required=True)
            command.add_argument(
                "--model", required=True, help="Gateway model used for evaluations."
            )
            command.add_argument(
                "--cap-usd",
                required=True,
                help="Maximum cost per observation in USD. Each mission reserves two observations.",
            )
        if name in POLICY_WRITES:
            command.add_argument(
                "--version", type=int, required=True, help="Version shown by mission-policy."
            )
            command.add_argument("--yes", action="store_true", help="Confirm the policy change.")
        add_output_argument(command, _render_policy)
    for name, help_text in (
        (
            "set-sealed-allowance",
            "Raise the sealed allowance as a signed-in Organization admin. "
            + _SEALED_RAISE
            + " "
            + _NO_REFUNDS,
        ),
        (
            "withdraw-sealed-allowance",
            "Withdraw the raise as a signed-in Organization admin. "
            + _SEALED_WITHDRAW
            + " "
            + _NO_REFUNDS,
        ),
        (
            "allowance",
            "Show the Agent's sealed and portable submission limits and remaining submissions.",
        ),
        (
            "set-portable-allowance",
            "Set the lifetime portable total as an Organization admin. " + _DISCLOSURE,
        ),
        (
            "withdraw-portable-allowance",
            "Withdraw the Agent's portable approval as an Organization admin.",
        ),
    ):
        command = actions.add_parser(name, help=help_text, description=help_text)
        command.add_argument("--application", required=True, help=APPLICATION_HELP)
        if name in ("set-portable-allowance", "set-sealed-allowance"):
            command.add_argument(
                "--raised-to",
                type=int,
                required=True,
                help="Sealed submission floor, 1 to 1,000."
                if name == "set-sealed-allowance"
                else "Lifetime total, 1 to 1,000.",
            )
            command.add_argument("--reason", help="Optional reason, up to 4,096 characters.")
        if name == "set-portable-allowance":
            command.add_argument(
                "--accept-full-development-roster",
                action="store_true",
                help="Required with --yes. " + _DISCLOSURE,
            )
        if name in ALLOWANCE_WRITES:
            command.add_argument(
                "--yes", action="store_true", help="Confirm this change without a prompt."
            )
        add_output_argument(command, _render_allowance)
    add_write_parsers(actions, seconds=seconds, render=render_writes)
    add_retry_parser(actions, render=render_retry)
    add_output_case_parser(actions, render=render_output_case)
    add_review_parsers(actions, render=render_review)


def cases_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: str,
    recovery_arguments: Sequence[str] = (),
    state_directory: Path | None = None,
    signed_in: SignedIn | None = None,
) -> dict[str, Any]:
    """Run one `cayu cloud cases` command and return its JSON answer. ``recovery_arguments``
    are the command's own ``--context``, ``--api-key-file`` and ``--organization``; the commands
    it suggests keep them, but never the API key file, since only a person changes case
    review. ``state_directory`` is where requests whose answer may be lost are kept
    (`_cloud_case_state`): the CLI's config directory, and ``signed_in`` whose they are."""

    action = arguments.cases_command
    if action == "retry-writers":
        return retry_command(
            arguments,
            client=client,
            application_id=application_id,
            recovery_arguments=recovery_arguments,
        )
    if action == "check-output":
        return output_case_command(
            arguments,
            client=client,
            application_id=application_id,
            recovery_arguments=recovery_arguments,
        )
    if action in KEEPING:
        if state_directory is None or signed_in is None:
            raise ValueError("`cayu cloud cases` needs a directory for its kept requests.")
        state = CaseReviewState.for_agent(
            state_directory,
            signed_in,
            application_id,
            getattr(arguments, "_application_reference", None),
        )
        run = {"write": write_command, "writes": writes_command}.get(action, review_command)
        return run(
            arguments,
            client=client,
            application_id=application_id,
            state=state,
            recovery_arguments=recovery_arguments,
        )
    path = f"/v1/applications/{quote(application_id, safe='')}/case-review"
    if action in ("mission-policy", *POLICY_WRITES):
        return _policy(arguments, client, application_id, path, recovery_arguments)
    if action in ("allowance", *ALLOWANCE_WRITES):
        return _allowance(arguments, client, application_id, path, recovery_arguments)
    if action == "disable" and not arguments.yes and not _confirmed(application_id):
        raise _command_error("not_confirmed", "Nothing was changed.")
    try:
        if action == "status":
            result = client.request("GET", path)
        else:
            changer = dataclasses.replace(
                client, timeout_seconds=max(client.timeout_seconds, CHANGE_TIMEOUT_SECONDS)
            )
            if action == "enable":
                result = changer.request("PUT", path, payload={})
            else:
                result = changer.request("DELETE", path)
    except CloudApiError as exc:
        raise _explained(exc, action, application_id, recovery_arguments) from None
    state = result.get("state")
    return {
        "operation": f"cases.{action}",
        "result": result,
        "again_command": _again_command(state, application_id, recovery_arguments),
        "off_command": (
            _command("disable", application_id, recovery_arguments) if state == "enabling" else None
        ),
        "grant_command": (
            _command("enable", application_id, recovery_arguments)
            if state == "on"
            and result.get("proposal_grant") is None
            and result.get("compass_watching") is True
            else None
        ),
    }


def _policy(arguments, client, agent, path, recovery):
    action = arguments.cases_command
    payload = None
    if action in POLICY_WRITES:
        if not arguments.yes:
            raise _command_error(
                "confirmation_required", "Pass --yes to confirm this change. Nothing changed."
            )
        policy = None
        if action == "set-mission-policy":
            try:
                if not re.fullmatch(r"[0-9]+(?:\.[0-9]{1,9})?", arguments.cap_usd):
                    raise ValueError()
                whole, _, fraction = arguments.cap_usd.partition(".")
                nano = int(whole + fraction.ljust(9, "0"))
                if not 0 < nano <= 2**63 - 1:  # Gateway spend is signed BIGINT nano-USD.
                    raise ValueError()
            except ValueError:
                raise _command_error(
                    "invalid_cap", "Use a positive USD amount with at most nine decimal places."
                ) from None
            policy = dict(
                eval_target=arguments.eval_target, model=arguments.model, cap_nano_usd=nano
            )
        payload = dict(policy=policy, version=arguments.version)
    try:
        result = client.request(
            "PUT" if payload else "GET", path + "/mission-policy", payload=payload
        )
        current = result.get("policy")
        if (
            "policy" not in result
            or type(result.get("version")) is not int
            or type(result.get("maximum_nano_usd")) is not int
            or (
                current is not None
                and (
                    not isinstance(current, dict)
                    or not isinstance(current.get("eval_target"), str)
                    or not isinstance(current.get("model"), str)
                    or type(current.get("cap_nano_usd")) is not int
                )
            )
            or (payload and current != payload["policy"])
        ):
            raise CloudApiError("api_response_invalid", "Cloud returned an invalid mission policy.")
    except CloudApiError as exc:
        if not exc.structured and _route_missing(exc):
            raise _reworded(exc, "This Cloud does not support mission policies.") from None
        if (
            payload
            and not exc.structured
            and (
                _answer_lost(exc)
                or (exc.status_code or 0) >= 500
                or exc.category == "api_response_invalid"
            )
        ):
            read = _command("mission-policy", agent, recovery)
            raise _reworded(
                exc, f"The change may have gone through. Check {read} before changing it again."
            ) from None
        raise
    return dict(
        operation=f"cases.{action}",
        result=result,
        _text_only={"allowance": _command("allowance", agent, recovery)},
    )


def _render_policy(output):
    result = output["result"]
    policy = result["policy"]
    maximum = Decimal(result["maximum_nano_usd"]) / 1_000_000_000
    detail = "Private trials are off."
    if policy:
        cap = Decimal(policy["cap_nano_usd"]) / 1_000_000_000
        detail = f"{_cell(policy['eval_target'])} with {_cell(policy['model'])}, up to ${cap:f} per observation. Check both submission limits with {output['_text_only']['allowance']}."
    detail += " Changes apply to future missions only. Running missions keep their original cap."
    return f"{detail} Install maximum ${maximum:f}. Version {result['version']}."


def _allowance(
    arguments: argparse.Namespace,
    client: CloudApiClient,
    agent: str,
    path: str,
    recovery: Sequence[str],
) -> dict[str, Any]:
    action = arguments.cases_command
    if not arguments.timeout_seconds_given:
        client = dataclasses.replace(
            client, timeout_seconds=max(client.timeout_seconds, CHANGE_TIMEOUT_SECONDS)
        )
    method = "GET"
    payload: dict[str, object] | None = None
    endpoint = "/sealed-budget"
    sealed = action in ("set-sealed-allowance", "withdraw-sealed-allowance")
    if action in ALLOWANCE_WRITES:
        endpoint = "/sealed-allowance" if sealed else "/portable-allowance"
        setting = action.startswith("set-")
        method = "PUT" if setting else "DELETE"
        if setting:
            total = arguments.raised_to
            if not 1 <= total <= 1000 or len(arguments.reason or "") > 4096:
                raise _command_error(
                    "invalid_allowance",
                    "Use a submission limit from 1 to 1,000 and a reason of at most 4,096 characters.",
                )
            payload = {"raised_to": total}
            if arguments.reason:
                payload["reason"] = arguments.reason
            if sealed:
                print(_SEALED_RAISE, _NO_REFUNDS, file=sys.stderr)
                question = f"Set the sealed allowance floor for Agent {_cell(agent)} to {total}?"
            else:
                question = f"Set the portable allowance for Agent {_cell(agent)} to {total}?"
                payload["disclosure"] = "full-development-roster-v1"
                print(_DISCLOSURE, file=sys.stderr)
                if arguments.yes and not arguments.accept_full_development_roster:
                    raise _command_error(
                        "confirmation_required",
                        "With --yes, also pass --accept-full-development-roster to agree. Nothing changed.",
                    )
        elif sealed:
            print(_SEALED_WITHDRAW, _NO_REFUNDS, file=sys.stderr)
            question = f"Withdraw the sealed allowance raise for Agent {_cell(agent)}?"
        else:
            question = f"Withdraw portable approval for Agent {_cell(agent)}? This stops new portable admissions without refunding any submissions."
        if not arguments.yes:
            if not sys.stdin.isatty():
                raise _command_error(
                    "confirmation_required",
                    "Run at a terminal to confirm or see --help for noninteractive confirmation. Nothing changed.",
                )
            print(question + " [y/N] ", end="", file=sys.stderr, flush=True)
            if sys.stdin.readline().strip().lower() not in {"y", "yes"}:
                raise _command_error("not_confirmed", "Nothing was changed.")
    try:
        result = client.request(method, path + endpoint, payload=payload)
        if (
            any(
                type(result.get(key)) is not int or result[key] < 0
                for key in ("allowance", "count", "left")
            )
            or result["left"] != max(0, result["allowance"] - result["count"])
            or "raised_to" not in result
            or (
                sealed
                and (
                    type(result.get("derived_allowance")) is not int
                    or result["derived_allowance"] < 0
                    or (result["raised_to"] is not None and type(result["raised_to"]) is not int)
                    or result["allowance"]
                    != max(result["derived_allowance"], result["raised_to"] or 0)
                )
            )
            or (
                method != "GET"
                and result["raised_to"] != (payload["raised_to"] if payload else None)
            )
        ):
            raise CloudApiError("api_response_invalid", "Cloud returned an invalid allowance.")
    except CloudApiError as exc:
        if method != "GET" and (
            _answer_lost(exc)
            or (exc.code is None and (exc.status_code or 0) >= 500)
            or exc.code == "case_review_outcome_unknown"
            or exc.category == "api_response_invalid"
        ):
            read = _command("allowance", agent, recovery)
            raise _reworded(
                exc,
                f"The change may have gone through. Check `{read}` before deciding whether to change it again.",
            ) from None
        if _route_missing(exc):
            raise _reworded(exc, "This Cloud does not support this allowance command.") from None
        if exc.code == "person_required":
            raise _reworded(
                exc,
                "Sign in with `cayu cloud login` and run without an API key. Only an Organization admin can change this allowance.",
            ) from None
        raise
    return {"operation": f"cases.{action}", "result": result}


def _render_allowance(output: Mapping[str, Any]) -> str:
    result = output["result"]
    used = _cell(result.get("count"))
    if output["operation"] == "cases.allowance" or "sealed-allowance" in output["operation"]:
        floor = result["raised_to"]
        sealed = (
            f"Sealed submissions: {used} used, {_cell(result.get('left'))} left of "
            f"{_cell(result.get('allowance'))}. Admin floor: {_cell(floor) if floor is not None else 'none'}."
        )
        if output["operation"] != "cases.allowance":
            return sealed
        if "portable_left" not in result or "portable_raised_to" not in result:
            return sealed + "\nPortable allowance unavailable on this case service."
        total = result["portable_raised_to"]
        return (
            sealed
            + f"\nPortable approval: {_cell(total) if total is not None else 'none'}, {_cell(result['portable_left'])} left under both limits."
        )
    total = result.get("raised_to")
    approved = (
        f"Portable total set to {_cell(total)}."
        if total is not None
        else "Portable approval withdrawn."
    )
    return f"{approved} {used} used, {_cell(result.get('left'))} left under both limits."


def _confirmed(application_id: str) -> bool:
    """Say what turning case review off does and ask, on standard error; refuse to guess when
    nobody is at a terminal to answer."""

    if not sys.stdin.isatty():
        raise _command_error(
            "confirmation_required",
            "Turning case review off needs a yes: run it at a terminal, or pass --yes. Nothing "
            "was changed.",
        )
    print(
        f"Turn case review off for Agent {_cell(application_id)}? Compass stops proposing its "
        "cases; its cases stay at the Organization's case service and come back when case "
        "review is turned on again.",
        file=sys.stderr,
    )
    print("Turn it off? [y/N] ", end="", file=sys.stderr, flush=True)
    return sys.stdin.readline().strip().lower() in {"y", "yes"}


def _command(action: str, application_id: str, recovery_arguments: Sequence[str]) -> str:
    extra = ["--yes"] if action == "disable" else []
    scope = list(recovery_arguments)
    # Only a person changes case review, and an explicit key would take precedence over a login.
    if "--api-key-file" in scope:
        index = scope.index("--api-key-file")
        del scope[index : index + 2]
    # A value that begins with a dash is joined to its flag (`option_words`).
    return shlex.join(
        [
            "cayu",
            "cloud",
            *cloud_options(scope),
            "cases",
            action,
            *option_words("--application", application_id),
            *extra,
        ]
    )


def _again_command(
    state: object, application_id: str, recovery_arguments: Sequence[str]
) -> str | None:
    """The command that finishes a turn-on or turn-off that stopped part way; None otherwise."""

    if state == "enabling":
        return _command("enable", application_id, recovery_arguments)
    if state == "disabling":
        return _command("disable", application_id, recovery_arguments)
    return None


def _explained(
    exc: CloudApiError, action: str, application_id: str, recovery_arguments: Sequence[str]
) -> CloudApiError:
    """Cloud's refusal with its own sentence and code, and what to do where the CLI knows: a
    Cloud without the route, an API key where a person must act, a step to repeat, and a change
    whose answer never came."""

    if _route_missing(exc):
        return _reworded(exc, UNSUPPORTED, category="case_review_unsupported")
    verb = "on" if action == "enable" else "off"
    if exc.status_code == 403 and exc.code == "person_required":
        return _reworded(
            exc,
            f"Only a person turns case review {verb}, since Cayu Cloud records who did; an "
            "Organization API key can't (person_required). Sign in with `cayu cloud login` "
            "and run the command again without an API key (no --api-key-file, and no context "
            "that holds one).",
        )
    if action in WRITES and exc.code is None and _answer_lost(exc):
        return _reworded(
            exc,
            f"{exc} Turning case review {verb} may have gone on at Cayu Cloud. Every step is "
            f"safe to repeat: run `{_command(action, application_id, recovery_arguments)}` "
            f"to finish it, or `{_command('status', application_id, recovery_arguments)}` "
            "to see where it stands.",
        )
    said = _clouds_message(exc)
    if exc.code is None or said is None:
        return exc
    message = f"{said} ({exc.code})"
    if action in WRITES and exc.code in _REPEATABLE:
        message += f" Run `{_command(action, application_id, recovery_arguments)}` to finish it."
    return _reworded(exc, message)


def _answer_lost(exc: CloudApiError) -> bool:
    """Whether the request may have reached Cloud and its answer was lost: a timeout or a cut
    connection, or a proxy's 502 or 504 in front of Cloud."""

    if exc.status_code in {502, 504}:
        return True
    return exc.transport_error is not None and exc.transport_error not in _NEVER_SENT


def _command_error(category: str, message: str) -> Exception:
    from cayu.cli.cloud import CloudCommandError

    return CloudCommandError(category, message)


def render_cases(output: Mapping[str, Any]) -> str:
    """What every `cases` command prints without `--json`."""

    result = output["result"]
    agent = _cell(result.get("application_id"))
    state = result.get("state")
    lines = [f"Case review for {agent}: {_STATES.get(state, _cell(state))}"]
    fields: list[tuple[str, str]] = []
    if result.get("enabled_by") is not None or result.get("enabled_at") is not None:
        fields.append(
            ("Turned on", f"{_cell(result.get('enabled_at'))} by {_cell(result.get('enabled_by'))}")
        )
    if result.get("arena_agent_id") is not None:
        fields.append(("Arena agent", _cell(result.get("arena_agent_id"))))
    watching = result.get("compass_watching")
    if isinstance(watching, bool):
        fields.append(("Compass", "watches this Agent" if watching else "doesn't watch this Agent"))
    fields.append(("Proposals", _proposals(state, result, output.get("grant_command"))))
    service = result.get("service")
    shown = _SERVICES.get(service, _cell(service))
    message = result.get("service_message")
    if message is not None:
        shown += f": {_cell(message, limit=_MESSAGE_LIMIT)}"
    fields.append(("Case service", shown))
    error = result.get("last_error")
    if isinstance(error, dict):
        fields.append(
            (
                "Last attempt failed",
                f"{_cell(error.get('message'), limit=_MESSAGE_LIMIT)} ({_cell(error.get('code'))})"
                + ("" if error.get("at") is None else f" at {_cell(error.get('at'))}"),
            )
        )
    lines += [f"  {(label + ':').ljust(_LABEL_WIDTH)} {value}" for label, value in fields]
    again = output.get("again_command")
    off = output.get("off_command")
    if isinstance(again, str):
        lines += ["", f"Every step is safe to repeat: run `{again}` to finish it."]
        if isinstance(off, str):
            lines.append(f"To turn it off instead, run `{off}`.")
    elif output["operation"] == "cases.disable" and state == "off":
        lines += [
            "",
            "Its cases stay at the Organization's case service and come back when case review "
            "is turned on again.",
        ]
    return "\n".join(lines)


def _proposals(state: object, result: Mapping[str, Any], grant_command: object) -> str:
    """Whether the Organization's Compass may propose cases for the Agent, in words."""

    if result.get("proposal_grant") is not None:
        return "Compass proposes cases from this Agent's sessions"
    if state != "on":
        return "none"
    if isinstance(grant_command, str):
        return f"Compass doesn't propose cases for this Agent yet; run `{grant_command}` to let it"
    if result.get("compass_watching") is False:
        return "none: Compass doesn't watch this Agent, so it proposes no cases"
    return "none"

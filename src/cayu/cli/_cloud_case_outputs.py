"""`cayu cloud cases check-output`: propose a case that checks one structured-output field.

A case writer turns a decision on a tool call into a case. An agent that returns structured
output has no such decision, so a person says which field they judged and what it should have
been (`POST /v1/applications/{id}/case-review/writes/output-case`). Compass checks that against
the session's own record and proposes the case. It runs no model and spends nothing.

The original request is private, so it is read from redirected standard input and never repeated
in an error or a suggested command.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_case_retry import _cases, _scope, option_words
from cayu.cli._cloud_features import _reworded
from cayu.cli._cloud_gateway import _route_missing
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_settings import _cell
from cayu.cli._cloud_writes import CloudWriteError, add_idempotency_key_argument, write_key


def add_output_case_parser(
    actions: argparse._SubParsersAction[argparse.ArgumentParser],
    *,
    render: Callable[..., str],
) -> None:
    """Add `check-output` to `cayu cloud cases`."""

    check = actions.add_parser(
        "check-output",
        help="Propose a case that checks one field of a session's structured output.",
        description=(
            "Say what one field of a session's structured output should have been, and have the "
            "Organization's Compass propose a case that checks it. Redirect the session's one "
            "user message, exactly as it was sent, from a file. One final newline is dropped. "
            "It runs no model. Review and confirm the case like any other. Needs a developer or "
            "admin signed in with `cayu cloud login`."
        ),
    )
    check.add_argument("--application", required=True, help=APPLICATION_HELP)
    check.add_argument("--session", required=True, help="The session that returned the output.")
    check.add_argument(
        "--field", required=True, metavar="POINTER", help="The field's JSON pointer: /verdict."
    )
    expected = check.add_mutually_exclusive_group(required=True)
    expected.add_argument("--expected", metavar="TEXT", help="What a string field should hold.")
    expected.add_argument(
        "--expected-json", metavar="JSON", help="A number, true or false for any other field."
    )
    check.add_argument(
        "--exact",
        action="store_true",
        help="Check a free-text field word for word. Other wording then fails.",
    )
    check.add_argument(
        "--agent",
        metavar="NAME",
        help="The watched agent; needed only when Compass watches several of the Agent's.",
    )
    add_idempotency_key_argument(check)
    add_output_argument(check, render)


def output_case_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: str,
    recovery_arguments: Sequence[str] = (),
) -> dict[str, Any]:
    """`cases check-output`: one request under its idempotency key, and the commands that follow
    its job and review the case, with the context and the Organization this one was given."""

    body = {
        "session_id": arguments.session,
        "field": arguments.field,
        "expected": _expected(arguments),
        "exact": arguments.exact,
    }
    if not arguments.field.startswith("/"):
        raise ValueError("--field takes a JSON pointer, which starts with a slash: /verdict.")
    body["request"] = _request()
    key = write_key(arguments, "cases.check-output")
    path = f"/v1/applications/{quote(application_id, safe='')}/case-review/writes/output-case"
    try:
        answer = client.request(
            "POST",
            path,
            payload=body,
            idempotency_key=key,
            query=None if arguments.agent is None else {"agent": arguments.agent},
        )
    except CloudApiError as exc:
        if _route_missing(exc):
            exc = _reworded(
                exc,
                "This Cayu Cloud can't check a structured-output field yet; it may be older than "
                "that. Nothing was sent to Compass.",
                category="output_cases_not_offered",
            )
        raise CloudWriteError(exc, idempotency_key=key) from None
    scope = _scope(recovery_arguments)
    application = option_words("--application", application_id)
    job = answer.get("job")
    job_id = job.get("job_id") if isinstance(job, Mapping) else None
    return {
        "operation": "cases.check-output",
        "result": answer,
        "idempotency_key": key,
        "job_command": _cases(scope, "writes", "show", *application, "--wait", job_id)
        if isinstance(job_id, str)
        else None,
        "list_command": _cases(scope, "list", *application),
    }


def _expected(arguments: argparse.Namespace) -> str | bool | int | float:
    if arguments.expected is not None:
        return arguments.expected
    try:
        value = json.loads(arguments.expected_json)
        if type(value) in (bool, int, float) and math.isfinite(value):
            return value
    except (ValueError, OverflowError, RecursionError):
        pass
    raise ValueError("--expected-json takes a number, true or false. Use --expected for text.")


def _request() -> str:
    if sys.stdin.isatty():
        raise ValueError("Redirect the session's user message from a file.")
    try:
        request = sys.stdin.read()
    except (OSError, UnicodeError):
        raise ValueError("Could not read the session's user message as text.") from None
    # The file's own last line ending, whichever kind, and nothing else of the message.
    request = request[:-2] if request.endswith("\r\n") else request.removesuffix("\n")
    if not request.strip():
        raise ValueError("The redirected user message is empty.")
    return request


def render_output_case(output: Mapping[str, Any]) -> str:
    """What `check-output` prints without `--json`."""

    result = output["result"]
    job = result.get("job")
    job = job if isinstance(job, Mapping) else {}
    follow = output.get("job_command")
    review = _cell(output["list_command"], limit=2000)
    return "\n".join(
        [
            f"Structured-output case for Agent {_cell(result.get('application_id'))}",
            f"  Job:             {_cell(job.get('job_id'))}, {_cell(job.get('status'))}",
            f"  Idempotency key: {_cell(output.get('idempotency_key'), limit=200)}",
            "",
            "Compass checks the session and proposes the case without running a model."
            + (f" Follow it with `{_cell(follow, limit=2000)}`." if isinstance(follow, str) else "")
            + f" Then review the case: `{review}` lists it.",
        ]
    )

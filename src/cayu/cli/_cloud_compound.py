"""`cayu cloud compound`: run Compound missions on an Agent without the web app.

Each command calls Cayu Cloud's Compound routes (`/v1/compound/...`) with the `cayu cloud
login` (or a selected context's API key) and prints one JSON document. A mission is started on
one of the Agent's Releases, waits for a person to approve its plan before it spends anything,
asks questions a person answers, and proposes changes a person approves or rejects, and
`changes pull` records a kept change on a branch of a local git checkout
(`_cloud_compound_pull`). Writes
take `--idempotency-key` (`_cloud_writes`).
`obstacles` prints a table instead, and its JSON document with `--json`.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_compass import _invalid_here, _query
from cayu.cli._cloud_compass_findings import DIMENSIONS
from cayu.cli._cloud_compound_pull import pull_change, review_rule_note
from cayu.cli._cloud_compound_review import acknowledge_review, show_review
from cayu.cli._cloud_eval_isolated import _duration
from cayu.cli._cloud_features import _reworded
from cayu.cli._cloud_gateway import _page_query, _route_missing
from cayu.cli._cloud_gateway_amounts import nano_to_dollars
from cayu.cli._cloud_mission_cost import MISSION_COST_NOTE
from cayu.cli._cloud_releases import _when, add_output_argument
from cayu.cli._cloud_service_logs import log_time
from cayu.cli._cloud_settings import _cell, _table
from cayu.cli._cloud_writes import (
    CloudWriteError,
    add_idempotency_key_argument,
    add_message_arguments,
    message_text,
    send_write,
    write_key,
)
from cayu.cli._output import terminal_safe

WATCH_DEFAULT_POLL_SECONDS = 15.0
WATCH_DEFAULT_WAIT_SECONDS = 6 * 60 * 60.0
# A hosted mission's statuses once it has ended for good.
_HOSTED_ENDED = frozenset({"completed", "failed", "stopped"})
# Match the service's repeated-failure warning when an older response only gives a count.
ROOT_FAILURES_NEED_A_PERSON = 3
# The kinds of requirement a brief holds, as Compound's brief model names them: an improvement
# is judged by the Release's existing evals and its objectives, and a must-do cites confirmed
# Arena case ids in evidence.cases (only installs where readiness reports must_do_requirements
# true accept must-do requirements; declared-only missions run only the Release's own tests).
REQUIREMENT_KINDS = ("improvement", "must_do")
# The commands that change a mission, which belongs to one Organization.
MISSION_WRITES = ("approve-plan", "steer", "pause", "resume", "stop")


def add_compound_parser(
    commands: argparse._SubParsersAction[argparse.ArgumentParser],
    *,
    seconds: Callable[[str], float],
) -> None:
    """Add `compound` to `cayu cloud`; ``seconds`` parses the wait arguments."""

    compound = commands.add_parser(
        "compound",
        help="Start, steer and review Compound missions on your Agents.",
        description=(
            "Run Compound missions on an Agent: start one on a Release, approve its plan, "
            "answer what it asks, and approve or reject the changes it keeps. Every command "
            "prints one JSON document."
            " obstacles prints a table unless given --json."
        ),
    )
    actions = compound.add_subparsers(dest="compound_command", required=True)

    start = actions.add_parser(
        "start",
        help="Start a mission on an Agent's Release.",
        description=(
            "Start a mission on one of the Agent's Releases (its selected one by default). "
            "The mission waits for its plan's approval (`approve-plan`) before it spends "
            "anything, unless --without-pre-spend-approval. Includes mission_coverage when "
            "Cloud reports it."
        ),
    )
    start.add_argument("--application", required=True, help="The Agent's name, slug or id.")
    start.add_argument("--release", help="The Release to improve (default: the selected one).")
    asked = start.add_mutually_exclusive_group(required=True)
    asked.add_argument(
        "--brief",
        type=Path,
        help=(
            "The mission's brief, as a JSON file: an object with a non-empty title and "
            "requirements, a list of one or more objects, each with a kind and a non-empty "
            "text. A kind is improvement (judged by the Release's existing evals and its "
            "objectives) or must_do (citing confirmed Arena case ids in evidence.cases; check "
            "readiness for must_do_requirements and mission_coverage, since a declared-only "
            "mission runs only the Release's own tests). A requirement may also name its source "
            "(by default, you), "
            "evidence and finding. agent_id (by default, the Agent's id) and schema_version "
            '(by default, 1) may be left out. For example: {"title": "Fewer manual accruals", '
            '"requirements": [{"kind": "improvement", "text": "Reverse last month\'s accruals '
            'before posting."}]}'
        ),
    )
    asked.add_argument(
        "--requirement",
        action="append",
        metavar="TEXT",
        help="Instead of --brief: one improvement the mission makes (repeatable). Needs --title.",
    )
    start.add_argument("--title", help="With --requirement: the brief's title.")
    start.add_argument(
        "--budget",
        type=Path,
        help=(
            "The mission's resources, as JSON, merged over the install's defaults: for example "
            '{"max_cost_microunits": 50000000, "max_total_tokens": 20000000, '
            '"max_wall_seconds": 86400}. A mission keeps at least one of these limits.'
            f" {MISSION_COST_NOTE} A fresh baseline is charged separately. Evaluations and model "
            "calls in progress can still add charges. A missing bill at the end can leave "
            "the total permanently unknown."
            " Where the install sets none (`readiness` shows every limit in default_budget "
            "null), a start needs --budget naming one, or --unbounded where `readiness` shows "
            "allow_unbounded true."
        ),
    )
    start.add_argument(
        "--unbounded",
        action="store_true",
        help="Start the mission without spend limits, where the install allows it.",
    )
    start.add_argument(
        "--eval-target",
        help="The declared eval target to evaluate on, when the Release declares several.",
    )
    start.add_argument(
        "--acceptance-dimension",
        choices=DIMENSIONS,
        help=(
            "What the mission improves: correctness, or the cost, time or attention it "
            "minimizes while holding correctness, which the Release's objectives must set a "
            "target for. By default, the dimension the brief's Compass findings name, else "
            "correctness."
        ),
    )
    start.add_argument(
        "--case-id",
        help="Choose an eligible case ID from compound readiness. Requires --require-confirmed-cases. Omit when exactly one case is eligible.",
    )
    start.add_argument(
        "--confirmed-case-candidate-limit",
        type=_positive,
        help=(
            "Check at most this many candidates against confirmed cases. Requires "
            "--require-confirmed-cases and a Cloud with this option enabled."
        ),
    )
    start.add_argument(
        "--require-confirmed-cases",
        action="store_true",
        help=(
            "Require confirmed cases alongside the Release's tests. Sign in as a person. "
            "If Cloud cannot attach them, the mission won't start."
        ),
    )
    start.add_argument(
        "--without-pre-spend-approval",
        action="store_true",
        help="Start spending at once where the Compound host can't pause for plan approval.",
    )
    start.add_argument(
        "--adopt",
        dest="adopt_mission_id",
        metavar="MISSION_ID",
        help="After `start_outcome_unknown`: the hosted mission this start submitted.",
    )
    add_idempotency_key_argument(start)

    actions.add_parser(
        "readiness",
        help="Whether a mission can start on an Agent now.",
        description=(
            "Whether a mission can start on the Agent's selected Release: its declared eval "
            "targets, whether the host pauses for plan approval, the install's default spend "
            "limits, mission_coverage, and what would refuse a start. "
            "When a suite has not been observed, an explicit paid cloud eval run "
            "with --target and --max-run-cost can establish it. Readiness never runs an evaluation. "
            f"{MISSION_COST_NOTE}"
        ),
    ).add_argument("--application", required=True, help="The Agent's name, slug or id.")

    evaluation = actions.add_parser(
        "evaluation",
        help="The settings every mission on an Agent gives its evaluation.",
        description="The non-secret settings every mission on an Agent gives its evaluation.",
    )
    evaluation_actions = evaluation.add_subparsers(dest="evaluation_command", required=True)
    evaluation_actions.add_parser(
        "show", description="The Agent's evaluation settings."
    ).add_argument("--application", required=True, help="The Agent's name, slug or id.")
    declare = evaluation_actions.add_parser(
        "set", description="Replace the Agent's evaluation settings with exactly these."
    )
    declare.add_argument("--application", required=True, help="The Agent's name, slug or id.")
    declare.add_argument(
        "--setting",
        action="append",
        default=[],
        metavar="NAME=VALUE",
        help=(
            "A setting the evaluation reads; repeat for each, or leave out to clear them. Kept "
            "as plain text, so never a key, token or password."
        ),
    )

    approve_plan = actions.add_parser(
        "approve-plan",
        help="Approve a mission's plan so it starts spending.",
        description=(
            "Approve a sealed mission's plan (its ceilings and baseline bounds) so it starts. "
            "`status` shows the plan as compound.approval.plan, with its plan_fingerprint."
        ),
    )
    approve_plan.add_argument("mission_id")
    approve_plan.add_argument(
        "--plan",
        required=True,
        dest="plan_fingerprint",
        metavar="FINGERPRINT",
        help="The fingerprint of the plan being approved; a changed plan is refused.",
    )
    approve_plan.add_argument(
        "--confirmed-case-candidate-limit",
        type=_non_negative,
        metavar="COUNT",
        help=(
            "Confirm the number of candidates remaining shown by status while approval is "
            "pending. Cloud refuses approval if fewer candidates fit now."
        ),
    )
    add_idempotency_key_argument(approve_plan)

    listing = actions.add_parser(
        "list", help="Your Organization's missions.", description="Your Organization's missions."
    )
    listing.add_argument("--application", help="Only this Agent's missions.")
    glance = actions.add_parser(
        "at-a-glance",
        help="Each mission's numbers at a glance.",
        description=(
            "Each of your Organization's missions, newest first, with the numbers Cayu Cloud's "
            "pages show for it: where it stands, the changes it kept and those waiting for a "
            "review, what its evaluations cost, and the development scores for its seed and "
            "current head. These scores cover development cases only. A held-out result never "
            "fills in a missing development score."
        ),
    )
    glance.add_argument("--application", help="Only this Agent's missions.")
    obstacles = actions.add_parser(
        "obstacles",
        help="What got in the way of your Organization's missions.",
        description=(
            "What got in the way of your Organization's missions, grouped by kind, component "
            "and error class, the one met last first: how often and in how many missions, the "
            "time and evaluation cost it took, and whether the work went on after it."
        ),
    )
    obstacles.add_argument("--application", help="Only this Agent's missions.")
    obstacles.add_argument("--mission", metavar="MISSION_ID", help="Only this mission.")
    obstacles.add_argument(
        "--since",
        type=log_time,
        metavar="TIME",
        help="Met at or after this time: a span back from now (90m, 12h, 2d) or ISO 8601.",
    )
    obstacles.add_argument(
        "--until",
        type=log_time,
        metavar="TIME",
        help="Met before this time: a span back from now or an ISO 8601 time.",
    )
    obstacles.add_argument(
        "--limit", type=_positive, metavar="N", help="List at most N (default: every one)."
    )
    obstacles.add_argument(
        "--cursor",
        help=(
            "Go on after an earlier listing, from its next_cursor, with the same options. Give "
            "--since and --until as the times it printed, since a span moves with the clock."
        ),
    )
    add_output_argument(obstacles, render_obstacles)
    results = actions.add_parser(
        "production-results",
        help="What production measured of your Organization's promoted changes.",
        description=(
            "What production measured of your Organization's promoted changes, one item for "
            "each check of a change's Release, the latest check first. Each names its Agent, "
            "mission, change and Release, and result holds the measurement with its verdict."
        ),
    )
    results.add_argument("--application", help="Only this Agent's results.")
    results.add_argument("--mission", metavar="MISSION_ID", help="Only this mission's results.")
    actions.add_parser(
        "status",
        help="One mission.",
        description=(
            "One mission: Cloud's record of it and Compound's status. Confirmed-case limits "
            "and remaining candidates are shown on standard error. A mission whose root "
            "turns are failing (hosted.root_failure) is also named on standard error."
            " commands.evaluations lists the Cloud evaluations of the Release it improves, "
            "where its own evaluations are. Includes mission_coverage when Cloud reports it."
        ),
    ).add_argument("mission_id")

    watch = actions.add_parser(
        "watch",
        help="Wait until a mission completes or waits on a person.",
        description=(
            "Wait on a mission until it ends, or with --until waiting (the default) until it "
            "needs attention for a request, change, pause, closed replies, overdue work or a root "
            f"whose last {ROOT_FAILURES_NEED_A_PERSON} turns failed. Says on standard error "
            "when the root starts failing and when it works again. Prints the mission as it "
            "is then."
        ),
    )
    watch.add_argument("mission_id")
    watch.add_argument("--until", choices=("waiting", "completed"), default="waiting")
    watch.add_argument("--poll-seconds", type=seconds, default=WATCH_DEFAULT_POLL_SECONDS)
    watch.add_argument("--wait-seconds", type=seconds, default=WATCH_DEFAULT_WAIT_SECONDS)

    steer = actions.add_parser(
        "steer",
        help="Send the mission a directive.",
        description="Send the mission's root a durable directive.",
    )
    steer.add_argument("mission_id")
    add_message_arguments(steer)
    add_idempotency_key_argument(steer)
    for name in ("pause", "resume"):
        command = actions.add_parser(
            name,
            help=f"{name.capitalize()} the mission.",
            description=f"{name.capitalize()} the mission.",
        )
        command.add_argument("mission_id")
        command.add_argument("--reason")
        add_idempotency_key_argument(command)
    actions.add_parser(
        "stop",
        help="Stop the mission for good.",
        description=(
            "Stop the mission for good: one submitted, waiting for its plan's approval, or "
            "running. Stopping a stopped mission again answers it."
        ),
    ).add_argument("mission_id")

    requests = actions.add_parser(
        "requests",
        help="What the mission asks a person.",
        description="The requests the mission is waiting on a person for, and their answers.",
    )
    request_actions = requests.add_subparsers(dest="requests_command", required=True)
    request_actions.add_parser("list", description="The mission's requests.").add_argument(
        "mission_id"
    )
    answer = request_actions.add_parser("answer", description="Answer one request.")
    answer.add_argument("mission_id")
    answer.add_argument("request_id")
    add_message_arguments(answer)
    add_idempotency_key_argument(answer)

    candidates = actions.add_parser(
        "candidates",
        help="The candidates the mission tried.",
        description="The candidates the mission tried, and what it decided about each.",
    )
    candidate_actions = candidates.add_subparsers(dest="candidates_command", required=True)
    candidate_list = candidate_actions.add_parser("list", description="The mission's candidates.")
    candidate_list.add_argument("mission_id")
    candidate_list.add_argument("--offset", type=_non_negative, default=0)
    candidate_list.add_argument("--limit", type=_positive, default=100)
    candidate_show = candidate_actions.add_parser("show", description="One candidate.")
    candidate_show.add_argument("mission_id")
    candidate_show.add_argument("candidate_id")

    decisions = actions.add_parser(
        "decisions",
        help="The mission's decisions, with reasons.",
        description="Every development decision the mission made, with its reasons.",
    )
    decisions.add_argument("mission_id")
    decisions.add_argument("--offset", type=_non_negative, default=0)
    decisions.add_argument("--limit", type=_positive, default=50)

    changes = actions.add_parser(
        "changes",
        help="The changes the mission kept, and their review.",
        description=(
            "The changes the mission kept. Approving one makes a candidate Release of it that "
            "`cayu cloud deployment promote` can promote; rejecting one says why; pulling "
            "one records it as a commit on a new branch of your git checkout."
        ),
    )
    change_actions = changes.add_subparsers(dest="changes_command", required=True)
    change_actions.add_parser("list", description="The mission's kept changes.").add_argument(
        "mission_id"
    )
    change_show = change_actions.add_parser(
        "show",
        description="Show a kept change. For unverified rules, sign in as a person "
        "to see the full diff on standard error. Showing it records no decision.",
    )
    change_show.add_argument("mission_id")
    change_show.add_argument("change_id")
    change_approve = change_actions.add_parser(
        "approve", description="Approve a kept change, making a candidate Release of it."
    )
    change_approve.add_argument("mission_id")
    change_approve.add_argument("change_id")
    change_approve.add_argument(
        "--expires-in-seconds",
        type=_positive,
        help="How long the candidate Release can be promoted (default 7 days).",
    )
    consent = change_approve.add_mutually_exclusive_group()
    consent.add_argument(
        "--acknowledge-unverified",
        action="store_true",
        help="Review the full diff and confirm the risk of bypassing mandatory review. "
        "Requires a signed-in person at a terminal.",
    )
    consent.add_argument(
        "--approve-controls",
        type=_control_fingerprint,
        metavar="FINGERPRINT",
        help=(
            "Also approve the exact mandatory control changes reviewed with changes show. "
            "Use control_review.fingerprint. This never approves carrying out an action."
        ),
    )
    add_idempotency_key_argument(change_approve)
    change_reject = change_actions.add_parser("reject", description="Reject a kept change.")
    change_reject.add_argument("mission_id")
    change_reject.add_argument("change_id")
    change_reject.add_argument("--reason", required=True)
    change_pull = change_actions.add_parser(
        "pull",
        help="Record a kept change as a commit on a new branch of your git checkout.",
        description=(
            "Apply a kept change to the commit checked out in the git checkout of the project "
            "`cayu cloud deploy` uploads, and record it as one commit on a new branch. Only "
            "git objects and that branch are written: the working tree, the index and the "
            "current branch stay as they are. Review the branch before checking it out, "
            "merging or pushing it. It doesn't push, deploy or change anything in Cayu Cloud."
        ),
    )
    change_pull.add_argument("mission_id")
    change_pull.add_argument("change_id")
    change_pull.add_argument(
        "--path",
        type=Path,
        default=Path("."),
        help="The project directory, as `cayu cloud deploy` takes it (default .).",
    )
    change_pull.add_argument(
        "--branch",
        help="The new branch (default compound/ and the change id's first 12 characters).",
    )


def compound_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: str | None,
    is_transient: Callable[[CloudApiError], bool],
    transient_limit: int,
    validate_wait: Callable[[float, float], None],
    recovery_arguments: Sequence[str] = (),
) -> dict[str, Any]:
    """Run one `cayu cloud compound` command and return its JSON answer.

    ``application_id`` is the Agent `--application` names, already resolved, or None.
    ``recovery_arguments`` are the command's own `--context`, `--api-key-file` and
    `--organization`, which the commands it prints repeat.
    """

    action = arguments.compound_command
    if action == "start":
        assert application_id is not None
        brief, warnings = _brief(arguments, application_id)
        for warning in warnings:
            print(f"cayu cloud: {terminal_safe(warning)}", file=sys.stderr)
        payload: dict[str, object] = {"application_id": application_id, "brief": brief}
        if arguments.release is not None:
            payload["release_id"] = arguments.release
        if arguments.budget is not None:
            payload["budget"] = _json_file(arguments.budget, "budget")
        if arguments.unbounded:
            payload["unbounded"] = True
        if arguments.eval_target is not None:
            payload["eval_target"] = arguments.eval_target
        if arguments.acceptance_dimension is not None:
            payload["acceptance_dimension"] = arguments.acceptance_dimension
        if arguments.case_id is not None:
            if not arguments.require_confirmed_cases or not re.fullmatch(
                r"case-[a-f0-9]{32}", arguments.case_id
            ):
                raise ValueError(
                    "Use --case-id with one ID from compound readiness and --require-confirmed-cases."
                )
            payload["case_id"] = arguments.case_id
        if arguments.confirmed_case_candidate_limit is not None:
            if not arguments.require_confirmed_cases:
                raise ValueError(
                    "Use --confirmed-case-candidate-limit with --require-confirmed-cases."
                )
            payload["confirmed_case_candidate_limit"] = arguments.confirmed_case_candidate_limit
        if arguments.require_confirmed_cases:
            payload["require_confirmed_cases"] = True
        if arguments.without_pre_spend_approval:
            payload["without_pre_spend_approval"] = True
        if arguments.adopt_mission_id is not None:
            payload["adopt_mission_id"] = arguments.adopt_mission_id
        try:
            started = _write(client, arguments, "start", "POST", "/v1/compound/missions", payload)
        except CloudWriteError as exc:
            # Older installs may reject the field with a validation message and no code.
            if arguments.confirmed_case_candidate_limit is not None and (
                invalid := _invalid_here(exc)
            ):
                raise CloudWriteError(invalid, idempotency_key=exc.idempotency_key) from None
            raise
        return {**started, "warnings": warnings} if warnings else started
    if action == "readiness":
        assert application_id is not None
        return _answer(action, client.request("GET", f"{_agent(application_id)}/readiness"))
    if action == "evaluation":
        assert application_id is not None
        path = f"{_agent(application_id)}/evaluation"
        operation = f"evaluation.{arguments.evaluation_command}"
        if arguments.evaluation_command == "show":
            return _answer(operation, client.request("GET", path))
        settings = _settings(arguments.setting)
        return _answer(operation, client.request("PUT", path, payload={"settings": settings}))
    if action in ("list", "at-a-glance"):
        path = "/v1/compound/missions" if action == "list" else "/v1/compound/at-a-glance"
        query = None if application_id is None else {"application_id": application_id}
        return _answer(action, client.request("GET", path, query=query))
    if action == "obstacles":
        return _obstacles(client, arguments, application_id)
    if action == "production-results":
        return _production_results(client, arguments, application_id)
    mission = _mission(arguments.mission_id)
    if action == "status":
        detail = client.request("GET", mission)
        _show_case_capacity(detail)
        _warn_plan_controls(detail)
        for notice in _notices(detail):
            print(notice, file=sys.stderr)
        failure = root_failure(detail)
        if failure is not None and not _root_warning(detail):
            print(_root_failure_line(arguments.mission_id, failure), file=sys.stderr)
        listing = evaluations_command(detail, recovery_arguments)
        if listing is None:
            return _answer(action, detail)
        return {**_answer(action, detail), "commands": {"evaluations": listing}}
    if action == "watch":
        validate_wait(arguments.poll_seconds, arguments.wait_seconds)
        return _answer(
            action,
            _watch(
                client,
                arguments,
                mission,
                is_transient=is_transient,
                transient_limit=transient_limit,
            ),
        )
    if action == "approve-plan":
        path = f"{mission}/approve-plan"
        shown = arguments.confirmed_case_candidate_limit
        approval: dict[str, object] = {"plan_fingerprint": arguments.plan_fingerprint}
        if shown is not None:
            approval["confirmed_case_candidates_shown"] = shown
        try:
            approved = _write(client, arguments, action, "POST", path, approval)
        except CloudWriteError as exc:
            if shown is None:
                raise
            if exc.code == "confirmed_case_count_changed":
                # Cloud gives the new count in its filtered refusal message.
                status = shlex.join(
                    [
                        "cayu",
                        "cloud",
                        *recovery_arguments,
                        "compound",
                        "status",
                        arguments.mission_id,
                    ]
                )
                message = (
                    f"The confirmed-case preview showed {shown}. {exc} "
                    f"Check the current count with `{status}`."
                )
                raise CloudWriteError(
                    _reworded(exc, message), idempotency_key=exc.idempotency_key
                ) from None
            if invalid := _invalid_here(exc):
                raise CloudWriteError(invalid, idempotency_key=exc.idempotency_key) from None
            raise
        _show_case_capacity(approved["result"], approved=True)
        return approved
    if action == "steer":
        directive: dict[str, object] = {"message": message_text(arguments)}
        return _write(client, arguments, action, "POST", f"{mission}/steer", directive)
    if action in {"pause", "resume"}:
        reason: dict[str, object] = {} if arguments.reason is None else {"reason": arguments.reason}
        return _write(client, arguments, action, "POST", f"{mission}/{action}", reason)
    if action == "stop":
        return _answer(action, client.request("POST", f"{mission}/stop"))
    if action == "requests":
        operation = f"requests.{arguments.requests_command}"
        if arguments.requests_command == "list":
            return _answer(operation, client.request("GET", f"{mission}/requests"))
        path = f"{mission}/requests/{quote(arguments.request_id, safe='')}/answer"
        return _write(
            client, arguments, operation, "POST", path, {"message": message_text(arguments)}
        )
    if action == "candidates":
        operation = f"candidates.{arguments.candidates_command}"
        if arguments.candidates_command == "list":
            query = {"offset": str(arguments.offset), "limit": str(arguments.limit)}
            return _answer(operation, client.request("GET", f"{mission}/candidates", query=query))
        path = f"{mission}/candidates/{quote(arguments.candidate_id, safe='')}"
        return _answer(operation, client.request("GET", path))
    if action == "decisions":
        query = {"offset": str(arguments.offset), "limit": str(arguments.limit)}
        return _answer(action, client.request("GET", f"{mission}/decisions", query=query))
    operation = f"changes.{arguments.changes_command}"
    if arguments.changes_command == "list":
        return _answer(operation, client.request("GET", f"{mission}/changes"))
    change = f"{mission}/changes/{quote(arguments.change_id, safe='')}"
    if arguments.changes_command == "show":
        review = client.request("GET", change)
        evidence = _object(review.get("control_review"))
        if client.signed_in_person and evidence.get("status") == "unverified":
            show_review(client, change, arguments.mission_id, arguments.change_id, evidence)
        else:
            _warn_control_changes(review)
        return _answer(operation, review)
    if arguments.changes_command == "pull":
        return _answer(
            operation,
            pull_change(
                client,
                mission_id=arguments.mission_id,
                change_id=arguments.change_id,
                path=arguments.path,
                branch=arguments.branch,
            ),
        )
    if arguments.changes_command == "approve":
        approval: dict[str, object] = {}
        if arguments.acknowledge_unverified:
            approval["control_approval"] = acknowledge_review(
                client, change, arguments.mission_id, arguments.change_id
            )
            approval["acknowledge_unverified"] = True
        elif arguments.approve_controls is not None:
            approval["control_approval"] = arguments.approve_controls
        if arguments.expires_in_seconds is not None:
            approval["expires_in_seconds"] = arguments.expires_in_seconds
        return _write(client, arguments, operation, "POST", f"{change}/approve", approval)
    return _answer(
        operation,
        client.request("POST", f"{change}/reject", payload={"reason": arguments.reason}),
    )


def _obstacles(
    client: CloudApiClient, arguments: argparse.Namespace, application_id: str | None
) -> dict[str, Any]:
    window = {
        name: moment.isoformat()
        for name in ("since", "until")
        if (moment := getattr(arguments, name)) is not None
    }
    query = _query(
        application_id=application_id,
        mission=arguments.mission,
        **window,
        **_page_query(arguments),
    )
    try:
        result = client.request("GET", "/v1/compound/obstacles", query=query)
    except CloudApiError as exc:
        raise _obstacles_unavailable(exc) or _invalid_here(exc) or exc from None
    items = result.get("items")
    if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
        raise CloudApiError("api_response_invalid", "Cayu Cloud's list of obstacles is invalid.")
    answer = _answer("obstacles", result)
    if window and isinstance(result.get("next_cursor"), str):
        # The instants sent: the next page takes the same window, and a span moves.
        answer["window"] = window
    return answer


def _obstacles_unavailable(exc: CloudApiError) -> CloudApiError | None:
    """A Cloud from before the obstacles route, in words; None for any other refusal.

    Such a Cloud takes `obstacles` for the name of one of its older lists, so it refuses the
    path's own `resource`, which this command never sends and the route itself doesn't have."""

    if not _list_missing(exc):
        return None
    message = "This Cayu Cloud can't list what got in the way of missions yet."
    return _reworded(exc, message, category="compound_obstacles_unavailable")


def _list_missing(exc: CloudApiError) -> bool:
    """Whether Cloud is from before the `/v1/compound/...` list this command reads."""

    older = exc.status_code == 422 and any(
        field == "path.resource" for field, _ in exc.rejected_fields
    )
    return older or _route_missing(exc)


def _production_results(
    client: CloudApiClient, arguments: argparse.Namespace, application_id: str | None
) -> dict[str, Any]:
    query = _query(application_id=application_id, mission=arguments.mission)
    try:
        result = client.request("GET", "/v1/compound/production-results", query=query)
    except CloudApiError as exc:
        if _list_missing(exc):
            message = "This Cayu Cloud can't list what production measured of changes yet."
            category = "compound_production_results_unavailable"
            raise _reworded(exc, message, category=category) from None
        raise _invalid_here(exc) or exc from None
    return _answer("production-results", result)


def render_obstacles(output: Mapping[str, Any]) -> str:
    """What `obstacles` prints without `--json`."""

    result = output["result"]
    items = result["items"]
    lines = ["No obstacles to show."]
    if items:
        lines = _table(
            (
                *("KIND", "COMPONENT", "ERROR CLASS", "COUNT", "MISSIONS", "TIME LOST"),
                *("EVAL COST", "WENT ON", "DID NOT", "UNDECIDED", "LAST MET", "REPORTED BY"),
            ),
            [_obstacle_row(item) for item in items],
        )
        total = result.get("total")
        shown = f"{len(items)} of {total}" if type(total) is int else str(len(items))
        lines.extend(["", f"Obstacles shown: {shown}."])
    if withheld := _count(result.get("withheld")):
        lines.append(
            f"Left out of this page: {withheld}, for naming a mission Cayu Cloud doesn't show in "
            "this scope."
        )
    unread = result.get("unread_missions")
    if isinstance(unread, list) and unread:
        names = ", ".join(_cell(mission) for mission in unread)
        lines.append(f"Missions whose records could not be read: {names}.")
    cursor = result.get("next_cursor")
    if isinstance(cursor, str):
        window = output.get("window", {})
        again = "".join(f" --{name} {moment}" for name, moment in window.items())
        same = "the same other options" if window else "the same options"
        lines.append(
            f"More obstacles follow: pass --cursor {terminal_safe(cursor)}{again} with {same}."
        )
    return "\n".join(lines)


def _obstacle_row(item: Mapping[str, Any]) -> tuple[str, ...]:
    missions, seconds = item.get("missions"), item.get("wall_seconds")
    cost = item.get("cost_microunits")
    known = isinstance(seconds, (int, float))
    # Absent or null from a Cloud that doesn't say.
    reporter = item.get("reported_by")
    return (
        *(_cell(item.get(name)) for name in ("kind", "component", "error_class", "count")),
        str(len(missions)) if isinstance(missions, list) else "-",
        (_duration(round(seconds * 1000)) if known else None) or "-",
        # Millionths of a dollar, in the nano-dollars the CLI's amounts are counted in.
        nano_to_dollars(cost * 1000 if type(cost) is int else None),
        *(_cell(item.get(name)) for name in ("went_on", "did_not_go_on", "undecided")),
        _when(item.get("last_at")),
        "" if reporter is None else _cell(reporter),
    )


def _control_fingerprint(value: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", value):
        raise argparse.ArgumentTypeError("expected the 64 lowercase hex digits from changes show")
    return value


def _control_name(control: dict[str, Any]) -> str:
    gate = control.get("approval_gate")
    return f"{control.get('tool_name', '?')} ({gate if gate is not None else 'every gate'})"


def _show_case_capacity(detail: dict[str, Any], *, approved: bool = False) -> None:
    capacity = _object(detail.get("confirmed_case_capacity"))
    limit = _count(capacity.get("candidate_limit"))
    if limit < 1:
        return
    pending = capacity.get("pending_approval") is True
    if approved and not pending:
        print(f"Approved confirmed-case candidate limit: {limit}.", file=sys.stderr)
        return
    remaining = capacity.get("candidates_remaining")
    if type(remaining) is not int or remaining < 0:
        remaining = None
    label = "Requested limit" if pending else "Candidate limit"
    line = (
        f"Confirmed cases. {label}: {limit}. "
        f"Candidates remaining: {remaining if remaining is not None else 'unknown'}. "
        f"Pending approval: {'yes' if pending else 'no'}."
    )
    if pending and remaining:
        line += f" To confirm this count, use approve-plan --confirmed-case-candidate-limit {remaining}."
    print(line, file=sys.stderr)


def _warn_plan_controls(detail: dict[str, Any]) -> None:
    approval = _object(_object(detail.get("compound")).get("approval"))
    plan = _object(approval.get("plan"))
    controls = _object(plan.get("mutation_authority")).get("mandatory_controls")
    if not controls:
        return
    print(
        "Warning: mandatory controls may change. No change is verified at plan review. "
        "Approving this plan cannot approve a control change or an action.",
        file=sys.stderr,
    )
    if isinstance(controls, list):
        for control in controls:
            print(terminal_safe(f"  {_control_name(_object(control))}"), file=sys.stderr)


def _route_summary(routes: list[Any]) -> str:
    if not routes:
        return "no registered route"
    summaries = []
    for item in routes:
        route = _object(item)
        policy = {
            "approval_required": "asks a person",
            "allowed": "allows without asking",
            "denied": "denies the action",
            "conditional": "depends on the request",
        }.get(str(route.get("policy_coverage")), "approval unknown")
        gate = route.get("approval_gate")
        detail = f"{route.get('step', '?')} {policy}"
        if gate is not None:
            detail += f" at gate {gate}"
        if route.get("exposed") is False:
            detail += " (tool hidden)"
        for tools in route.get("final_tools", []):
            detail += f". Must finish with {' or '.join(tools)}"
        if rules := route.get("approval_validity_rules"):
            detail += f". Approval rules include {', '.join(rules)}"
        summaries.append(detail)
    return ", ".join(summaries)


def _strings(value: object) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _has_control_details(item: object) -> bool:
    change = _object(item)
    for key in ("tool_name", "reason"):
        if not isinstance(change.get(key), str) or not change[key].strip():
            return False
    for key in ("before", "after"):
        routes = change.get(key)
        if not isinstance(routes, list):
            return False
        for entry in routes:
            route = _object(entry)
            if not route.get("step") or not route.get("policy_coverage"):
                return False
            rules = route.get("approval_validity_rules", [])
            final = route.get("final_tools", [])
            if not _strings(rules) or not isinstance(final, list) or not all(map(_strings, final)):
                return False
    return True


def _warn_control_changes(review: dict[str, Any]) -> None:
    if "control_review" not in review:
        return
    evidence = _object(review.get("control_review"))
    if evidence.get("status") == "unverified":
        if review.get("stage_refusal") == "unverified_repository_change":
            message = "Review rules cannot be verified for this repository-built Agent. Reject the change and request verifiable rules."
        elif review.get("state") == "approving":
            message = "Mandatory review rules could not be verified. Check the ongoing approval in the portal."
        elif review.get("state") == "approved":
            message = "Mandatory review rules could not be verified. Check the recorded acknowledgement in the portal before promotion."
        elif review.get("state") == "rejected":
            message = "Mandatory review rules could not be verified. This change was rejected."
        else:
            message = "Mandatory review rules could not be verified. Sign in as a person to see the full diff, or approve or reject this change in the portal."
        print(f"Warning: {message}{review_rule_note(evidence)}", file=sys.stderr)
        return
    changes = evidence.get("changes")
    fingerprint = evidence.get("fingerprint")
    if not (
        isinstance(changes, list)
        and changes
        and all(_has_control_details(change) for change in changes)
        and isinstance(fingerprint, str)
        and re.fullmatch(r"[0-9a-f]{64}", fingerprint)
    ):
        print("Warning: mandatory control evidence is incomplete. Do not approve.", file=sys.stderr)
        return
    print(
        "Warning: mandatory control changes observed in the registered tool routes. "
        "Compare the code before approving. Registration alone cannot establish runtime behavior.",
        file=sys.stderr,
    )
    for item in changes:
        change = _object(item)
        for line in (
            _control_name(change),
            f"  Before: {_route_summary(change['before'])}",
            f"  After: {_route_summary(change['after'])}",
            f"  Reason: {change['reason']}",
        ):
            print(terminal_safe(line), file=sys.stderr)
    print(
        f"To approve these changes separately, include --approve-controls {fingerprint} "
        "with changes approve. This never authorizes an action.",
        file=sys.stderr,
    )


def _root_warning(detail: dict[str, Any]) -> bool:
    return _object(detail.get("stuck")).get("kind") == "root_failing"


def _notices(detail: dict[str, Any]) -> tuple[str, ...]:
    """Only service guidance is display text. Keep host reports in the structured result."""
    guidance = _object(detail.get("guidance"))
    lines = []
    message = guidance.get("message")
    if isinstance(message, str) and message.strip():
        lines.append(terminal_safe(message))
    elif (
        detail.get("mission_ended") is True
        and _statuses(detail)[0] != "completed"
        and _statuses(detail)[1] not in _HOSTED_ENDED
    ):
        lines.append("Replies are closed. Check the mission status for its ending.")
    stuck = _object(detail.get("stuck"))
    if _root_warning(detail):
        summary = stuck.get("summary")
        lines.append(
            terminal_safe(summary)
            if isinstance(summary, str) and summary.strip()
            else "The root keeps failing. Wait for recovery or stop the mission."
        )
    elif stuck.get("request_id"):
        lines.append(
            "A question expired unanswered. Steer the mission with what it needs, or stop it."
        )
    elif (
        _object(_object(detail.get("hosted")).get("confirmed_case_check")).get("state") == "expired"
        and not lines
    ):
        lines.append(
            "The confirmed-case check expired. Check the mission results before continuing."
        )
    return tuple(lines)


def watch_satisfied(detail: dict[str, Any], until: str) -> bool:
    """Whether a mission's detail meets ``--until``: ended, or waiting on a person."""

    status, hosted_status = _statuses(detail)
    if status == "completed" or hosted_status in _HOSTED_ENDED:
        return True
    if until == "completed":
        return False
    guidance = _object(detail.get("guidance"))
    check = _object(_object(detail.get("hosted")).get("confirmed_case_check"))
    waiting = detail.get("waiting_on_person")
    counts = waiting.values() if isinstance(waiting, dict) else ()
    return (
        status == "paused"
        or detail.get("mission_ended") is True
        or guidance.get("kind")
        in ("closed", "paused", "progress_overdue", "check_failed", "spending_limit", "unavailable")
        or guidance.get("action") == "review_results"
        or check.get("state") == "expired"
        or bool(_object(detail.get("stuck")).get("request_id"))
        or root_failing_too_long(detail)
        or any(_count(value) > 0 for value in counts)
    )


def root_failure(detail: dict[str, Any]) -> dict[str, Any] | None:
    """Why the mission's root turns are failing (`hosted.root_failure`), or None while they
    succeed."""

    failure = _object(detail.get("hosted")).get("root_failure")
    return cast("dict[str, Any]", failure) if isinstance(failure, dict) else None


def root_failing_too_long(detail: dict[str, Any]) -> bool:
    """Whether the service flags a failing root or consecutive failures reach the threshold."""

    failure = root_failure(detail)
    return _root_warning(detail) or (
        failure is not None
        and _count(failure.get("consecutive_failures")) >= ROOT_FAILURES_NEED_A_PERSON
    )


def _watch(
    client: CloudApiClient,
    arguments: argparse.Namespace,
    path: str,
    *,
    is_transient: Callable[[CloudApiError], bool],
    transient_limit: int,
) -> dict[str, Any]:
    """Read the mission until it meets ``--until``, riding out brief API outages, and say on
    standard error what it waits for whenever the mission's status changes."""

    deadline = _monotonic() + arguments.wait_seconds
    failures = 0
    polls = 0
    said: str | None = None
    notices: tuple[str, ...] = ()
    root_failing = False
    while True:
        try:
            # A wait for a starting Compound ends with the watch's own.
            waiting = client.waiting_for_start_at_most(deadline - _monotonic())
            detail = waiting.request("GET", path)
        except CloudApiError as exc:
            if not is_transient(exc) or failures >= transient_limit:
                raise
            failures += 1
        else:
            failures = 0
            polls += 1
            failure = root_failure(detail)
            warned = _root_warning(detail)
            status, hosted_status = _statuses(detail)
            current = _notices(detail)
            for notice in current:
                if notice not in notices:
                    print(notice, file=sys.stderr)
            notices = current
            if failure is not None and not root_failing and not warned:
                print(_root_failure_line(arguments.mission_id, failure), file=sys.stderr)
            # Compound clears root_failure when a turn succeeds, and for a mission that
            # stopped running, whose status line says so instead.
            elif (
                failure is None
                and not warned
                and root_failing
                and detail.get("mission_ended") is not True
                and status not in ("paused", "completed")
                and hosted_status == "running"
            ):
                print(
                    f"cayu cloud: mission {terminal_safe(arguments.mission_id)}'s root "
                    "works again: its last turn succeeded.",
                    file=sys.stderr,
                )
            root_failing = failure is not None or warned
            if watch_satisfied(detail, arguments.until):
                # Whether the root failing this long is (among) what the mission waits on.
                needs_person = arguments.until == "waiting" and root_failing_too_long(detail)
                if needs_person and not warned:
                    print(
                        f"cayu cloud: mission {terminal_safe(arguments.mission_id)}'s root has "
                        f"failed {ROOT_FAILURES_NEED_A_PERSON} or more turns in a row; it needs "
                        "a person.",
                        file=sys.stderr,
                    )
                _warn_plan_controls(detail)
                return {
                    "mission": detail,
                    "polls": polls,
                    "root_failing": needs_person,
                    "until": arguments.until,
                }
            status = _status_line(detail)
            if notices:
                said = None
            elif status != said:
                print(
                    f"cayu cloud: waiting for mission {terminal_safe(arguments.mission_id)} "
                    f"({'to end' if arguments.until == 'completed' else 'to need a person'}); "
                    f"{status}",
                    file=sys.stderr,
                )
                said = status
        remaining = deadline - _monotonic()
        if remaining <= 0:
            raise CloudApiError(
                "wait_timeout",
                f"Mission {arguments.mission_id} didn't reach '{arguments.until}' within "
                f"{arguments.wait_seconds:g} seconds; run watch again to keep waiting.",
            )
        _sleep(min(arguments.poll_seconds, remaining))


def evaluations_command(detail: dict[str, Any], recovery_arguments: Sequence[str]) -> str | None:
    """The command that lists the Cloud evaluations of the Release a mission improves, newest
    first: its own are among them, each with a runner and created after the mission. Cloud
    records no mission on an evaluation, so nothing narrower names them. None when the
    mission's record lacks its Agent or Release."""

    application_id = detail.get("application_id")
    release_id = detail.get("source_release_id")
    if not (isinstance(application_id, str) and application_id):
        return None
    if not (isinstance(release_id, str) and release_id):
        return None
    return shlex.join(
        [
            *("cayu", "cloud", *recovery_arguments, "eval", "runs", "list"),
            *("--application", application_id, "--release", release_id),
        ]
    )


def _root_failure_line(mission_id: str, failure: dict[str, Any]) -> str:
    """One line saying the root's turns are failing, from Compound's `root_failure`."""

    count = _count(failure.get("consecutive_failures"))
    turns = "its last turn" if count == 1 else f"{count} turns in a row" if count else "turns"
    line = f"cayu cloud: mission {terminal_safe(mission_id)}'s root is failing: {turns} failed"
    failed_at = failure.get("failed_at")
    if isinstance(failed_at, str):
        line += f", the last at {terminal_safe(failed_at)}"
    next_attempt_at = failure.get("next_attempt_at")
    if isinstance(next_attempt_at, str):
        line += f"; it tries again at {terminal_safe(next_attempt_at)}"
    reason = failure.get("provider_protocol_reason")
    stage = failure.get("provider_protocol_stage")
    if isinstance(reason, str):
        where = f" at stage {terminal_safe(stage)}" if isinstance(stage, str) else ""
        line += f"; provider protocol error {terminal_safe(reason)}{where}"
    line += "."
    return line


def _count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def _status_line(detail: dict[str, Any]) -> str:
    status, hosted_status = _statuses(detail)
    return f"it is {terminal_safe(str(status or hosted_status or 'unknown'))}."


def _statuses(detail: dict[str, Any]) -> tuple[object, object]:
    """Compound's status for the mission, and the hosted mission's status in Cloud."""

    compound = _object(detail.get("compound"))
    return _object(compound.get("mission")).get("status"), _object(detail.get("hosted")).get(
        "status"
    )


def _object(value: object) -> dict[str, Any]:
    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


def _brief(arguments: argparse.Namespace, application_id: str) -> tuple[dict[str, Any], list[str]]:
    """The brief a start sends and what to warn about it, refusing one that can't start a
    mission before anything is sent.

    A brief file is sent as written, except that a missing ``agent_id`` is the Agent's id and a
    missing ``schema_version`` is 1, as the web app writes a brief. With ``--requirement`` the
    CLI writes the brief the same way, each requirement an improvement. A requirement kind this
    CLI doesn't know is a warning, not a refusal: Compound decides its kinds, and may add some
    before this CLI knows them."""

    if arguments.requirement is None:
        if arguments.title is not None:
            raise CloudApiError("invalid_input", "--title goes with --requirement, not --brief.")
        brief = _json_file(arguments.brief, "brief")
    elif arguments.title is None:
        raise CloudApiError("invalid_input", "--requirement needs --title, the brief's title.")
    else:
        brief = {
            "title": arguments.title.strip(),
            "requirements": [
                {"kind": "improvement", "text": text.strip()} for text in arguments.requirement
            ],
        }
    return {"schema_version": 1, "agent_id": application_id, **brief}, _brief_warnings(brief)


def _brief_warnings(brief: dict[str, Any]) -> list[str]:
    """Refuse a brief Compound can't start a mission from, naming the field; warnings."""

    def refuse(message: str) -> CloudApiError:
        return CloudApiError("invalid_input", f"The brief's {message}")

    def text(value: object) -> bool:
        return isinstance(value, str) and bool(value.strip())

    if "agent_id" in brief and not text(brief["agent_id"]):
        raise refuse("agent_id must be non-empty text; leave it out to use the Agent's id.")
    if not text(brief.get("title")):
        raise refuse("title must be non-empty text.")
    requirements = brief.get("requirements")
    if not isinstance(requirements, list) or not requirements:
        raise refuse(
            'requirements must be a list of one or more requirements, each {"kind": ..., '
            '"text": ...}.'
        )
    known = ", ".join(REQUIREMENT_KINDS)
    warnings: list[str] = []
    for index, item in enumerate(requirements):
        field = f"requirements[{index}]"
        if not isinstance(item, dict):
            raise refuse(f"{field} must be a JSON object with a kind and a text.")
        requirement = _object(item)
        kind = requirement.get("kind")
        if not text(kind):
            raise refuse(f"{field}.kind must be one of {known}.")
        if not text(requirement.get("text")):
            raise refuse(f"{field}.text must be non-empty text.")
        if kind == "must_do" and not _object(requirement.get("evidence")).get("cases"):
            raise refuse(
                f"{field} is must_do, so its evidence.cases must cite the confirmed Arena case "
                "ids it references."
            )
        if kind not in REQUIREMENT_KINDS:
            warnings.append(
                f"The brief's {field}.kind is {kind!r}, which this CLI doesn't know (it knows "
                f"{known}); it is sent as written, for Compound to accept or refuse."
            )
    return warnings


def _json_file(path: Path, what: str) -> dict[str, Any]:
    try:
        loaded = json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise CloudApiError("invalid_input", f"Could not read the {what} JSON in {path}.") from exc
    if not isinstance(loaded, dict):
        raise CloudApiError("invalid_input", f"The {what} in {path} must be a JSON object.")
    return loaded


def _settings(pairs: list[str]) -> dict[str, str]:
    settings: dict[str, str] = {}
    for pair in pairs:
        name, separator, value = pair.partition("=")
        if not separator or not name:
            raise CloudApiError("invalid_input", f"A setting is NAME=VALUE, not {pair!r}.")
        if name in settings:
            raise CloudApiError("invalid_input", f"The setting {name} is given twice.")
        settings[name] = value
    return settings


def _agent(application_id: str) -> str:
    return f"/v1/compound/agents/{quote(application_id, safe='')}"


def _mission(mission_id: str) -> str:
    return f"/v1/compound/missions/{quote(mission_id, safe='')}"


def _answer(operation: str, result: dict[str, Any]) -> dict[str, Any]:
    return {"operation": f"compound.{operation}", "result": result}


def _write(
    client: CloudApiClient,
    arguments: argparse.Namespace,
    operation: str,
    method: str,
    path: str,
    payload: dict[str, object],
) -> dict[str, Any]:
    key = write_key(arguments, f"compound-{operation}")
    result = send_write(client, method, path, key=key, payload=payload)
    return {**_answer(operation, result), "idempotency_key": key}


def _positive(value: str) -> int:
    number = _integer(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive whole number")
    return number


def _non_negative(value: str) -> int:
    number = _integer(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero or a positive whole number")
    return number


def _integer(value: str) -> int:
    try:
        return int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("must be a whole number") from exc


def _sleep(seconds: float) -> None:
    """Wait; tests replace this name, never the `time` module other code shares."""

    time.sleep(seconds)


def _monotonic() -> float:
    return time.monotonic()

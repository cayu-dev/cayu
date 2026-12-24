"""`cayu cloud cases list|show|edit|confirm|discard`: review the cases proposed for an Agent.

Cases proposed for an Agent (by Compass's case writers, or from the Agent's own eval suite) wait
at the Organization's case service until a developer or admin confirms each one, which makes it a
development case, or discards it with a reason. Cayu Cloud projects the case service's review
routes under `/v1/applications/{id}/case-review`, for a person signed in with `cayu cloud login`
(an API key is refused):

- `list` reads the counts (`GET .../summary`: proposals waiting, development and sealed cases)
  and a page of proposals (`GET .../proposals`): each case's id, when it was proposed, its
  suite and where it came from. A case drawn from a session names its run, which `list` looks up
  in the Agent's activity (`GET .../activity/runs/lookup`) for the session's agent and start.
  The route gives no preview of a case's input; `show` reads it.
- `show` reads one proposal's snapshot (`GET .../proposals/{case}/{content_revision}`): its
  input and assertions, as the portal's review shows them. The snapshot is named by the case's
  content revision, which `show` finds in the list unless `--revision` gives it.
- `edit` changes the expected answer on the exact snapshot shown. It returns a pending
  revision. To confirm it, name that revision with `--revision`.
- `confirm` and `discard` record a decision (`POST .../decisions`) on the revisions the list
  shows, under an idempotency key made from the person, the Agent and the decision. Each
  decision is kept on this computer, with its receipt once answered, until every decision of
  its command is answered (`_cloud_case_state`), so when an answer is lost the same command
  finishes them all: the case service answers a decision it recorded under its key.

Cloud's refusals come through with its sentence and code; a refusal or a usage error exits 2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import sys
from collections.abc import Callable, Mapping, Sequence
from typing import Any, cast
from urllib.parse import quote

from cayu.cli._cloud_api import CloudApiClient, CloudApiError
from cayu.cli._cloud_auth import CloudAuthError
from cayu.cli._cloud_case_state import CaseReviewState
from cayu.cli._cloud_case_writes import utc_time
from cayu.cli._cloud_compass import _invalid_here
from cayu.cli._cloud_compass_probes import _clouds_message, _positive_whole_number
from cayu.cli._cloud_features import _reworded
from cayu.cli._cloud_gateway import _route_missing
from cayu.cli._cloud_reference import APPLICATION_HELP
from cayu.cli._cloud_releases import add_output_argument
from cayu.cli._cloud_settings import _cell, _table
from cayu.cli._output import note as _note
from cayu.cli._output import terminal_safe

#: The page `list` asks for when no --limit is given. Larger pages and longer notes are sent
#: as given, and the case service's refusal is shown in its own words.
_DEFAULT_PAGE = 20
#: Transport errors before the request was sent (`_cloud_api._TRANSPORT_ERRORS`).
_NEVER_SENT = frozenset({"connect_failed", "connect_timeout", "pool_timeout"})
#: Where the case service says a case came from.
_SOURCES = {
    "agent_suite": "the agent's eval suite",
    "reviewed_failure": "a reviewed failure",
    "typed_requirement": "a typed requirement",
    "verified_success": "a verified success",
}
UNSUPPORTED = (
    "This Cayu Cloud doesn't offer case review per Agent yet; it may be older than it. "
    "Nothing changed."
)
_LABEL_WIDTH = len("Proposed:")
#: The most activity reads one `list` or `show` makes to tell where its cases came from, derived
#: from the default page of proposals (`_DEFAULT_PAGE`): one read for each row of it, and as
#: many again for the sessions that need a second page of runs. It is a count, not a time: each
#: read is bounded by the client's own timeout, and the reads stop after the first one Cloud
#: doesn't answer (`_Reads`). Rows past it show their session or run id.
_MAX_ACTIVITY_READS = 2 * _DEFAULT_PAGE
#: The most pages of one session's runs read for its start: its share of that budget, so one
#: long session can't use up the reads the other rows of a default page need.
_SESSION_PAGES = _MAX_ACTIVITY_READS // _DEFAULT_PAGE
#: Revisions and decision ids are shown whole: a digest and its prefix.
_ID_LIMIT = 100
#: Confirmation and mission selection are separate decisions.
_CONFIRMATION_NOTE = (
    "Confirmation stores cases. To require them on a mission where supported, use "
    "`cayu cloud compound start --require-confirmed-cases`."
)
_DECLARED_ONLY_COVERAGE = "A mission uses the Release's own tests. It runs 0 cases from review."
_UNCHECKED_COVERAGE = "Coverage not checked"


def add_review_parsers(
    actions: argparse._SubParsersAction[argparse.ArgumentParser],
    *,
    render: Callable[..., str],
) -> None:
    """Add `list`, `show`, `edit`, `confirm` and `discard` to `cayu cloud cases`."""

    listed = actions.add_parser(
        "list",
        help="List the cases proposed for an Agent, or its stored development cases.",
        description=(
            "List the cases proposed for the Agent that wait for review, or with --development "
            "its cases stored in development, with the counts waiting for review, stored in "
            "development, stored in held-out, and mission coverage. Needs a developer or admin "
            "signed in with `cayu cloud login`."
        ),
    )
    listed.add_argument("--application", required=True, help=APPLICATION_HELP)
    listed.add_argument(
        "--development",
        action="store_true",
        help=(
            "List the cases stored in development instead: their ids, when they were confirmed "
            "and by whom. The case service shows their content to no one, by design."
        ),
    )
    listed.add_argument(
        "--limit",
        type=_positive_whole_number,
        default=_DEFAULT_PAGE,
        help=f"At most this many proposals (default {_DEFAULT_PAGE}).",
    )
    listed.add_argument("--cursor", help="The next page, as the last one named it.")
    add_output_argument(listed, render)

    show = actions.add_parser(
        "show",
        help="Show a proposed case: its input and assertions.",
        description=(
            "Show a case proposed for the Agent: where it came from, its input and the "
            "assertions it expects, as the portal's review shows them. Needs a developer or "
            "admin signed in with `cayu cloud login`."
        ),
    )
    show.add_argument("--application", required=True, help=APPLICATION_HELP)
    show.add_argument("case_id", metavar="CASE_ID")
    show.add_argument(
        "--revision",
        metavar="CONTENT_REVISION",
        help="The case's content revision (sha256:...); found in the list when left out.",
    )
    add_output_argument(show, render)

    edit = actions.add_parser(
        "edit",
        help="Correct the expected first submit_answer value and leave it pending.",
        description="Use both revisions from cases show. Review the new revision before confirming it.",
    )
    edit.add_argument("--application", required=True, help=APPLICATION_HELP)
    edit.add_argument("case_id", metavar="CASE_ID")
    edit.add_argument("--revision", required=True, help="Content revision you reviewed.")
    edit.add_argument("--history-revision", required=True, help="History revision you reviewed.")
    edit.add_argument(
        "--expected-answer", required=True, help="Exact answer text, including formatting."
    )
    edit.add_argument("--note", help="Why the answer changed.")
    add_output_argument(edit, render)

    confirm = actions.add_parser(
        "confirm",
        help="Confirm proposed cases so the case service stores them.",
        description=(
            "Confirm each case as it is listed now so the case service stores it. "
            f"{_CONFIRMATION_NOTE} Needs a developer or admin signed in with "
            "`cayu cloud login`."
        ),
    )
    confirm.add_argument("--application", required=True, help=APPLICATION_HELP)
    confirm.add_argument("case_ids", metavar="CASE_ID", nargs="+")
    confirm.add_argument(
        "--revision", help="Exact content revision for one case. Required for an edited proposal."
    )
    confirm.add_argument("--note", help="A note kept with the decision.")
    confirm.add_argument(
        "--wrong-example-stdin",
        action="store_true",
        help="For one case, read an optional incorrect answer privately from redirected standard input. A missing example can be added later by confirmation receipt.",
    )
    add_output_argument(confirm, render)
    example = actions.add_parser(
        "add-wrong-example",
        description="Redirect an incorrect answer from a file and give the decision ID from cases confirm. Retry with the same receipt if the answer is lost.",
        help="Add a missing private example using your confirmation receipt and redirected standard input.",
    )
    example.add_argument("--application", required=True, help=APPLICATION_HELP)
    example.add_argument("--decision", required=True, help="Decision ID printed by cases confirm.")
    add_output_argument(example, render)

    discard = actions.add_parser(
        "discard",
        help="Discard proposed cases, with a reason.",
        description=(
            "Discard each case as it is listed now, with the reason kept beside the decision. "
            "Needs a developer or admin signed in with `cayu cloud login`."
        ),
    )
    discard.add_argument("--application", required=True, help=APPLICATION_HELP)
    discard.add_argument("case_ids", metavar="CASE_ID", nargs="+")
    discard.add_argument("--revision", help="Exact content revision for one case.")
    discard.add_argument("--reason", required=True, help="Why the cases are discarded.")
    add_output_argument(discard, render)


def review_command(
    arguments: argparse.Namespace,
    *,
    client: CloudApiClient,
    application_id: str,
    state: CaseReviewState,
    recovery_arguments: Sequence[str] = (),
) -> dict[str, Any]:
    """Run `list`, `show`, `edit`, `confirm` or `discard` and return its JSON answer."""

    action = arguments.cases_command
    root = f"/v1/applications/{quote(application_id, safe='')}/case-review"
    try:
        if action == "list":
            return _list(arguments, client, application_id, root, recovery_arguments)
        if action == "show":
            return _show(arguments, client, application_id, root)
    except CloudApiError as exc:
        raise _explained(exc) from None
    if action == "add-wrong-example":
        answer = _private_input()
        result = _send_example(client, root, arguments.decision, answer)
        return {"operation": "cases.add-wrong-example", "result": result}
    if action == "edit":
        return _edit(arguments, client, application_id, root, state, recovery_arguments)
    return _decide(arguments, client, application_id, root, state, recovery_arguments)


def _list(
    arguments: argparse.Namespace,
    client: CloudApiClient,
    application_id: str,
    root: str,
    recovery_arguments: Sequence[str],
) -> dict[str, Any]:
    summary = client.request("GET", f"{root}/summary")
    query = {"limit": str(arguments.limit)}
    if arguments.cursor is not None:
        query["cursor"] = arguments.cursor
    view = "development-cases" if arguments.development else "proposals"
    page = client.request("GET", f"{root}/{view}", query=query)
    items = page.get("items")
    if not isinstance(items, list):
        raise CloudApiError("api_response_invalid", f"Cayu Cloud's {view} have no items.")
    cursor = page.get("next_cursor")
    key = "development_cases" if arguments.development else "proposals"
    return {
        "operation": "cases.list",
        "result": {"summary": summary, key: page},
        "source_sessions": _sessions(client, application_id, items),
        "next_command": (
            shlex.join(
                [
                    *("cayu", "cloud", *recovery_arguments, "cases", "list"),
                    *("--application", application_id, "--limit", str(arguments.limit)),
                    *(["--development"] if arguments.development else []),
                    *("--cursor", cursor),
                ]
            )
            if isinstance(cursor, str) and cursor
            else None
        ),
    }


def _sessions(
    client: CloudApiClient, application_id: str, cards: Sequence[Any]
) -> dict[str, dict[str, Any] | None]:
    """Where each card came from, as the Agent's activity knows it: the agent and when it
    started, keyed by the id looked up; None where the activity doesn't know it or couldn't be
    read. An id with no entry wasn't looked up (`_Reads`), and its row shows the id.

    A card names its source run (``run_id``) or only its session (``session_id``, with
    ``run_id`` null, as cases drawn from a reviewed failure do). A run is looked up by its id
    (`GET .../activity/runs/lookup`). A session is looked up by listing its runs
    (`GET .../activity/runs?session_id=`), which Cloud gives newest first, so its start is the
    earliest run on the last page (`_session`). Each distinct source is looked up once."""

    found: dict[str, dict[str, Any] | None] = {}
    activity = f"/v1/applications/{quote(application_id, safe='')}/activity/runs"
    reads = _Reads()
    for card in cards:
        source = _mapping(_mapping(card).get("source"))
        run_id, session_id = source.get("run_id"), source.get("session_id")
        key = run_id if isinstance(run_id, str) else session_id
        if not isinstance(key, str) or key in found or not reads.left():
            continue
        found[key] = (
            _run(client, activity, key, reads)
            if isinstance(run_id, str)
            else _session(client, activity, key, reads)
        )
    return found


class _Reads:
    """The activity reads one command may make: at most `_MAX_ACTIVITY_READS`, and none more
    after one that Cloud didn't answer or answered with a server error, since the Agent's
    activity reader is then down and each further read would only wait out its timeout."""

    def __init__(self) -> None:
        self.made = 0
        self.down = False

    def left(self) -> bool:
        return not self.down and self.made < _MAX_ACTIVITY_READS

    def get(
        self, client: CloudApiClient, path: str, query: dict[str, str]
    ) -> dict[str, Any] | None:
        self.made += 1
        try:
            return client.request("GET", path, query=query)
        except CloudApiError as exc:
            if exc.transport_error is not None or (exc.status_code or 0) >= 500:
                self.down = True
            return None


def _run(
    client: CloudApiClient, activity: str, run_id: str, reads: _Reads
) -> dict[str, Any] | None:
    lookup = reads.get(client, f"{activity}/lookup", {"run_id": run_id})
    run = _mapping(None if lookup is None else lookup.get("run"))
    if lookup is None or lookup.get("status") != "known" or run.get("run_id") != run_id:
        return None
    return {
        "agent_name": run.get("agent_name"),
        "started_at": run.get("started_at"),
        "complete": True,
    }


def _session(
    client: CloudApiClient, activity: str, session_id: str, reads: _Reads
) -> dict[str, Any] | None:
    """The session's agent and start: its earliest run, read through the pages of its runs up
    to `_SESSION_PAGES`. Past that, ``complete`` is false: the session started no later than
    the earliest run read."""

    earliest: Mapping[str, Any] | None = None
    cursor: str | None = None
    for _page in range(_SESSION_PAGES):
        if not reads.left():
            break
        query = {"session_id": session_id}
        if cursor is not None:
            query["cursor"] = cursor
        page = reads.get(client, activity, query)
        if page is None:
            break
        items = page.get("items")
        for item in items if isinstance(items, list) else []:
            if (
                isinstance(item, dict)
                and item.get("session_id") == session_id
                and isinstance(item.get("started_at"), str)
                and (earliest is None or str(item["started_at"]) < str(earliest["started_at"]))
            ):
                earliest = item
        following = page.get("next_cursor")
        cursor = following if isinstance(following, str) and following else None
        if cursor is None:
            break
    if earliest is None:
        return None
    return {
        "agent_name": earliest.get("agent_name"),
        "started_at": earliest["started_at"],
        "complete": cursor is None,
    }


def _show(
    arguments: argparse.Namespace, client: CloudApiClient, application_id: str, root: str
) -> dict[str, Any]:
    revision = arguments.revision
    if revision is None:
        revision = _cards(client, application_id, root, [arguments.case_id])[arguments.case_id][
            "content_revision"
        ]
    snapshot = client.request(
        "GET",
        f"{root}/proposals/{quote(arguments.case_id, safe='')}/{quote(str(revision), safe='')}",
    )
    return {
        "operation": "cases.show",
        "result": snapshot,
        "source_sessions": _sessions(client, application_id, [snapshot]),
    }


def _cards(
    client: CloudApiClient, application_id: str, root: str, case_ids: Sequence[str]
) -> dict[str, dict[str, Any]]:
    """Each named case as the proposals list shows it now, read page by page until every one is
    found; a case that isn't waiting for review is refused before anything is decided."""

    wanted = set(case_ids)
    found: dict[str, dict[str, Any]] = {}
    cursor: str | None = None
    # A cursor seen before means the list doesn't advance; a valid list is read to its end.
    seen: set[str] = set()
    while True:
        query = None if cursor is None else {"cursor": cursor}
        page = client.request("GET", f"{root}/proposals", query=query)
        items = page.get("items")
        for card in items if isinstance(items, list) else []:
            if isinstance(card, dict) and card.get("case_id") in wanted:
                found[str(card["case_id"])] = card
        cursor = page.get("next_cursor") if isinstance(page.get("next_cursor"), str) else None
        if wanted <= found.keys() or not cursor:
            break
        if cursor in seen:
            raise CloudApiError("api_response_invalid", "Cloud's proposals repeat a cursor.")
        seen.add(cursor)
    missing = [case_id for case_id in case_ids if case_id not in found]
    if missing:
        raise _command_error(
            "case_not_proposed",
            f"No proposed case {', '.join(_cell(case_id) for case_id in missing)} waits for "
            f"review for Agent {_cell(application_id)}: it may have been confirmed or discarded "
            f"already. `cayu cloud cases list --application {application_id}` lists the ones "
            "that wait. Nothing was decided.",
        )
    return found


def _edit(
    arguments: argparse.Namespace,
    client: CloudApiClient,
    application_id: str,
    root: str,
    state: CaseReviewState,
    recovery_arguments: Sequence[str],
) -> dict[str, Any]:
    kept = state.decisions()
    if arguments.case_id in kept:
        finish = _Finish(application_id, recovery_arguments, kept)
        raise _command_error("case_decision_pending", finish.refusal(arguments.case_id))
    if not arguments.expected_answer.strip():
        raise ValueError("Give the corrected value in --expected-answer.")
    body = {
        "case_id": arguments.case_id,
        "content_revision": arguments.revision,
        "history_revision": arguments.history_revision,
        "expected_answer": arguments.expected_answer,
        "note": arguments.note,
    }
    # Both revisions are explicit, so even after the source disappears, an identical
    # command can replay the receipt without saving the answer on this computer.
    named = json.dumps([state.person, application_id, body], separators=(",", ":"), sort_keys=True)
    key = "cayu-cli-edit-" + hashlib.sha256(named.encode()).hexdigest()
    try:
        receipt = client.request("POST", f"{root}/edits", payload=body, idempotency_key=key)
    except CloudApiError as exc:
        if _answer_lost(exc):
            raise _reworded(
                exc,
                "The edit may have been recorded. Run the same command again to retrieve its receipt.",
                category="case_review_outcome_unknown",
            ) from None
        if _route_missing(exc):
            raise _reworded(
                exc,
                "This Cayu Cloud doesn't offer proposal edits yet. Nothing changed.",
                category="case_edit_unsupported",
            ) from None
        raise _explained(exc) from None
    return {"operation": "cases.edit", "result": receipt}


def _private_input() -> str:
    if sys.stdin.isatty():
        raise ValueError(
            "Redirect the private answer from a file. Do not type it at a visible prompt."
        )
    # The entire review body, including its receipt, must fit in 64 KiB.
    try:
        answer = sys.stdin.read(64 * 1024 + 1).removesuffix("\n")
    except (OSError, UnicodeError):
        raise ValueError("Could not read the private example as text.") from None
    if not answer or answer != answer.strip() or len(answer) > 64 * 1024:
        raise ValueError(
            "Give a nonblank wrong answer without surrounding whitespace, within the review body limit."
        )
    return answer


def _send_example(client, root, decision_id, answer):
    if not isinstance(decision_id, str) or not re.fullmatch("[a-f0-9]{64}", decision_id):
        raise ValueError("Use the exact decision ID from cases confirm.")
    body = {"decision_id": decision_id, "wrong_example": answer}
    if len(json.dumps(body, separators=(",", ":"), sort_keys=True).encode()) > 64 * 1024:
        raise ValueError("The private example and receipt must fit in a 64 KiB review request.")
    try:
        result = client.request(
            "POST", f"{root}/wrong-example", payload=body, idempotency_key=decision_id
        )
    except CloudApiError as exc:
        # Never reuse a server detail, validation message or response body on this path.
        if exc.status_code == 403 and exc.code is None:
            from cayu.cli.cloud import _login_command

            raise CloudApiError(
                "person_required",
                f"Only the person who confirmed the case can add an example. Sign in with {_login_command(client.api_url)}.",
                status_code=403,
            ) from None
        raise CloudApiError(
            exc.category,
            "The example could not be verified. Check the confirmation receipt, use a distinct incorrect answer and retry the example alone. An existing control stays fixed.",
            status_code=exc.status_code,
            code=exc.code,
            transport_error=exc.transport_error,
        ) from None
    if result.get("decision_id") != decision_id or result.get("status") != "recorded":
        raise CloudApiError(
            "api_response_invalid", "Could not verify the example. Retry with the same receipt."
        )
    return dict(decision_id=decision_id, status="recorded")


def _decide(
    arguments: argparse.Namespace,
    client: CloudApiClient,
    application_id: str,
    root: str,
    state: CaseReviewState,
    recovery_arguments: Sequence[str],
) -> dict[str, Any]:
    """Decide each case named, in order. Each decision is kept (`_cloud_case_state`) from
    before it is sent until every decision of its command is answered, with the case service's
    receipt once it has one: the command run again then answers a recorded case from its
    receipt (it is no longer among the proposals), sends again the one whose answer was lost,
    and decides the rest. A kept decision unlike the one asked for now is refused first."""

    decision = arguments.cases_command
    note = arguments.note if decision == "confirm" else arguments.reason
    if note is not None and not note.strip():
        raise ValueError(
            "Give a reason to discard the cases." if decision == "discard" else "--note is blank."
        )
    case_ids = list(dict.fromkeys(arguments.case_ids))
    answer = None
    if decision == "confirm" and arguments.wrong_example_stdin:
        if len(case_ids) != 1:
            raise ValueError("Use --wrong-example-stdin with exactly one case.")
        answer = _private_input()
    revision = arguments.revision
    if revision is not None and (len(case_ids) != 1 or not revision.strip()):
        raise ValueError("Use --revision with one case and its exact content revision.")
    kept = state.decisions()
    finish = _Finish(application_id, recovery_arguments, kept)
    for case_id in case_ids:
        record = kept.get(case_id)
        if record is not None and (
            record["body"].get("decision") != decision
            or record["body"].get("note") != note
            or (revision is not None and record["body"].get("content_revision") != revision)
        ):
            raise _command_error("case_decision_pending", finish.refusal(case_id))
    earlier = finish.others(case_ids)
    for item in earlier:
        _note(
            f"cayu cloud: the answer to an earlier `{item['decision']}` of "
            f"{', '.join(item['case_ids'])} was lost, so it may have been recorded. It stays "
            f"kept on this computer; `{item['finish_command']}` finishes it."
        )
    fresh = [case_id for case_id in case_ids if case_id not in kept]
    try:
        if fresh and revision is not None:
            requested = fresh[0]
            snapshot = client.request(
                "GET", f"{root}/proposals/{quote(requested, safe='')}/{quote(revision, safe='')}"
            )
            if snapshot.get("case_id") != requested or snapshot.get("content_revision") != revision:
                raise CloudApiError("api_response_invalid", "Cloud returned a different proposal.")
            cards = {requested: snapshot}
        else:
            cards = _cards(client, application_id, root, fresh) if fresh else {}
        if decision == "confirm" and revision is None:
            for case_id, card in cards.items():
                if card.get("edited_from_revision"):
                    raise _command_error(
                        "case_revision_required",
                        f"Review edited case {_cell(case_id)} with cases show and confirm it separately with --revision {_cell(card.get('content_revision'), limit=_ID_LIMIT)}.",
                    )
    except CloudApiError as exc:
        raise _explained(exc) from None
    person = state.person
    decided: list[dict[str, Any]] = []
    for case_id in case_ids:
        record = kept.get(case_id)
        if record is not None and isinstance(record.get("receipt"), dict):
            # Recorded by an earlier run of this command, which lost a later answer.
            decided.append({"case_id": case_id, "receipt": record["receipt"]})
            continue
        if record is not None:
            key, body = record["key"], record["body"]
        else:
            card = cards[case_id]
            body = {
                "case_id": case_id,
                "content_revision": card.get("content_revision"),
                "history_revision": card.get("history_revision"),
                "decision": decision,
                "note": note,
            }
            named = json.dumps(
                [person, application_id, body], separators=(",", ":"), sort_keys=True
            )
            key = "cayu-cli-case-" + hashlib.sha256(named.encode()).hexdigest()[:48]
            state.keep_decision(key, body, batch=case_ids)
        try:
            receipt = client.request("POST", f"{root}/decisions", payload=body, idempotency_key=key)
        except CloudApiError as exc:
            if _answer_lost(exc):
                raise _reworded(
                    exc,
                    f"{exc} The decision on {case_id} may have been recorded. Run the same command "
                    "again: it sends the same decision, and the case service answers the one it "
                    f"recorded.{_done(decided, application_id, recovery_arguments)}",
                    category="case_review_outcome_unknown",
                ) from None
            explained = _explained(exc)
            if record is not None and not _unrecorded(exc):
                raise _reworded(
                    explained,
                    f"{explained} ({case_id}) It was refused before the case service looked for "
                    "the decision sent earlier, which may still have been recorded: that "
                    f"decision stays kept, and `{finish.command(case_id)}` finishes it."
                    f"{_done(decided, application_id, recovery_arguments)}",
                ) from None
            state.drop_decision(case_id)
            state.settle_decisions()
            raise _reworded(
                explained,
                f"{explained} ({case_id}){_done(decided, application_id, recovery_arguments)}",
            ) from None
        state.answer_decision(case_id, receipt)
        decided.append({"case_id": case_id, "receipt": receipt})
    if decision == "confirm":
        for item in decided:
            receipt = item["receipt"]
            status = receipt.get("mission_control")
            decision_id = receipt.get("decision_id")
            attachment_failed = False
            if answer is not None and status not in (
                "ready",
                "unsupported_case",
                "inseparable_controls",
            ):
                try:
                    _send_example(client, root, decision_id, answer)
                    status = "ready"
                except CloudAuthError:
                    attachment_failed = True
                    item["sign_in"] = True
                except ValueError:
                    attachment_failed = True
                except CloudApiError as exc:
                    # A lost or malformed reply can follow a successful attachment.
                    attachment_failed = exc.transport_error in _NEVER_SENT or (
                        exc.status_code is not None and not _answer_lost(exc)
                    )
                    if not attachment_failed:
                        status = "unknown"
                if attachment_failed and status != "missing_wrong":
                    status = "unknown"
                item["receipt"] = {**receipt, "mission_control": status}
            if (
                status in ("missing_wrong", "unknown")
                and isinstance(decision_id, str)
                and re.fullmatch("[a-f0-9]{64}", decision_id)
            ):
                if attachment_failed:
                    message = (
                        "The confirmation was recorded, but the wrong example was not attached."
                    )
                elif answer is not None:
                    message = "The confirmation was recorded, but the wrong example could not be verified."
                elif status == "missing_wrong":
                    message = (
                        "Confirmed, but the case cannot gate a mission without a wrong example."
                    )
                else:
                    message = "Confirmed. The private example could not be verified."
                if item.pop("sign_in", False):
                    from cayu.cli.cloud import _login_command

                    message += f" Sign in again with {_login_command(client.api_url)}."
                item["mission_guidance"] = message + _retry_example(
                    application_id,
                    recovery_arguments,
                    decision_id,
                    same_example=answer is not None and not attachment_failed,
                )
            elif status in ("unsupported_case", "inseparable_controls"):
                item["mission_guidance"] = (
                    "Confirmed, but the case cannot gate a mission. Review a new portable proposal with a distinct first rejected answer."
                )
            elif answer is not None and status == "ready":
                item["mission_guidance"] = "The case has verified controls."
    state.settle_decisions()
    output: dict[str, Any] = {"operation": f"cases.{decision}", "result": {"items": decided}}
    if earlier:
        output["earlier_decisions"] = earlier
    return output


class _Finish:
    """The commands that finish kept decisions: each command's decisions still kept, decided
    again as that command decided them."""

    def __init__(
        self,
        application_id: str,
        recovery_arguments: Sequence[str],
        kept: Mapping[str, Mapping[str, Any]],
    ) -> None:
        self.application_id = application_id
        self.recovery_arguments = recovery_arguments
        self.kept = kept

    def _cases(self, case_id: str) -> list[str]:
        """The cases kept from the command that kept ``case_id``'s decision, in its order."""

        batch = self.kept[case_id]["batch"]
        return [other for other in batch if self.kept.get(other, {}).get("batch") == batch]

    def command(self, case_id: str) -> str:
        body = self.kept[case_id]["body"]
        decision = str(body.get("decision"))
        note = body.get("note")
        return shlex.join(
            [
                *("cayu", "cloud", *self.recovery_arguments, "cases", decision),
                *("--application", self.application_id, *self._cases(case_id)),
                *(
                    []
                    if not isinstance(note, str)
                    else ["--note" if decision == "confirm" else "--reason", note]
                ),
            ]
        )

    def refusal(self, case_id: str) -> str:
        record = self.kept[case_id]
        decision = record["body"].get("decision")
        receipt = record.get("receipt")
        if isinstance(receipt, dict):
            said = (
                f"Case {_cell(case_id)} was {'confirmed' if decision == 'confirm' else 'discarded'} "
                f"by an earlier `{decision}` (decision "
                f"{_cell(receipt.get('decision_id'), limit=_ID_LIMIT)}) whose other decisions "
                "have no answer yet."
            )
        else:
            said = (
                f"The answer to an earlier `{decision}` of case {_cell(case_id)}, decided as "
                "the command below says, was lost, so it may have been recorded."
            )
        return (
            f"{said} Finish it first with `{self.command(case_id)}`: the case service answers "
            "the decisions it recorded and records the rest. Nothing was decided."
        )

    def others(self, case_ids: Sequence[str]) -> list[dict[str, Any]]:
        """The kept decisions of other commands that are still unanswered, by command."""

        found: list[dict[str, Any]] = []
        seen: set[str] = set()
        for case_id, record in self.kept.items():
            if case_id in case_ids or case_id in seen or isinstance(record.get("receipt"), dict):
                continue
            group = [other for other in self._cases(case_id) if other not in case_ids]
            seen.update(group)
            found.append(
                {
                    "case_ids": [
                        other
                        for other in group
                        if not isinstance(self.kept[other].get("receipt"), dict)
                    ],
                    "decision": record["body"].get("decision"),
                    "finish_command": self.command(case_id),
                }
            )
        return found


def _unrecorded(exc: CloudApiError) -> bool:
    """Whether a refusal proves the decision sent again was never recorded: the case service's
    conflicts (409 `case_review_refused`: the case changed, was decided under another key, or
    the key holds another decision) come only after it looked the key up and found no decision
    under it, since it answers a key it holds with that decision's receipt first. Its other
    refusals, and Cloud's own, can come before it looked."""

    return exc.status_code == 409 and exc.code == "case_review_refused"


def _retry_example(
    application_id: str, recovery: Sequence[str], decision_id: str, *, same_example: bool = False
) -> str:
    command = shlex.join(
        [
            "cayu",
            "cloud",
            *recovery,
            "cases",
            "add-wrong-example",
            "--application",
            application_id,
            "--decision",
            decision_id,
        ]
    )
    if same_example:
        return f" Retry the same wrong example with {command} < answer.txt"
    return f" Add a distinct incorrect answer with {command} < answer.txt"


def _done(
    decided: Sequence[Mapping[str, Any]], application_id: str, recovery: Sequence[str]
) -> str:
    if not decided:
        return ""
    message = " Recorded before it: " + ", ".join(str(item["case_id"]) for item in decided) + "."
    for item in decided:
        receipt = item["receipt"]
        decision_id = receipt.get("decision_id")
        if (
            receipt.get("mission_control") in ("missing_wrong", "unknown")
            and isinstance(decision_id, str)
            and re.fullmatch("[a-f0-9]{64}", decision_id)
        ):
            message += (
                f" {_cell(item['case_id'])} needs a verified wrong example to gate a mission."
            )
            message += _retry_example(application_id, recovery, decision_id)
    return message


def _answer_lost(exc: CloudApiError) -> bool:
    """Whether the decision may have reached the case service and its answer was lost: a
    timeout or a cut connection after it was sent, a server error without Cloud's code, or
    Cloud saying the outcome is unknown (502 `case_review_outcome_unknown`). A server error with
    another code of Cloud's (`case_review_unavailable`, `case_review_unconfigured`) is a refusal
    Cloud gives before it sends the decision anywhere."""

    if exc.transport_error is not None:
        return exc.transport_error not in _NEVER_SENT
    if exc.status_code is None or exc.status_code < 500:
        return False
    return exc.code is None or exc.code == "case_review_outcome_unknown"


def _explained(exc: CloudApiError) -> CloudApiError:
    """Cloud's refusal with its own sentence and code; a Cloud without the routes, or an API
    key where a person must review, in plain words."""

    if _route_missing(exc):
        return _reworded(exc, UNSUPPORTED, category="case_review_unsupported")
    invalid = _invalid_here(exc)
    if invalid is not None:
        return invalid
    if exc.status_code == 403 and exc.code is None:
        # Cloud's review routes refuse an API key with a sentence and no code.
        return _reworded(
            exc,
            "Only a person reviews cases, since the case service records who decided; an "
            "Organization API key can't. Sign in with `cayu cloud login` and run the command "
            "again without an API key (no --api-key-file, and no context that holds one).",
            category="person_required",
        )
    said = _clouds_message(exc)
    if exc.code is None or said is None:
        return exc
    return _reworded(exc, f"{said} ({exc.code})")


def _command_error(category: str, message: str) -> Exception:
    from cayu.cli.cloud import CloudCommandError

    return CloudCommandError(category, message)


def _mapping(value: object) -> Mapping[str, Any]:
    """``value`` when it is a JSON object, else an empty one."""

    return cast("dict[str, Any]", value) if isinstance(value, dict) else {}


# --- What the commands print -------------------------------------------------------------


def _source(card: Mapping[str, Any], sessions: Mapping[str, Any]) -> str:
    source = _mapping(card.get("source"))
    kind = source.get("kind")
    text = _SOURCES.get(kind, _cell(kind)) if isinstance(kind, str) else "-"
    run_id, session_id = source.get("run_id"), source.get("session_id")
    looked_up = run_id if isinstance(run_id, str) else session_id
    session = sessions.get(looked_up) if isinstance(looked_up, str) else None
    if isinstance(session, dict):
        when = "started" if session.get("complete", True) else "started by"
        text += (
            f", {_cell(session.get('agent_name'))} session {when} "
            f"{utc_time(session.get('started_at'))}"
        )
    elif isinstance(source.get("session_id"), str):
        text += f", session {_cell(source.get('session_id'))}"
    return text


def render_review(output: Mapping[str, Any]) -> str:
    """What `list`, `show`, `edit`, `confirm` and `discard` print without `--json`."""

    operation = output["operation"]
    result = output["result"]
    sessions = output.get("source_sessions") or {}
    if operation == "cases.list":
        summary = result["summary"]
        development = "development_cases" in result
        page = _mapping(result.get("development_cases" if development else "proposals"))
        listed = page.get("items")
        cards = (
            [card for card in listed if isinstance(card, dict)] if isinstance(listed, list) else []
        )
        coverage_line, show_warning = _mission_coverage_line(summary)
        lines = [
            f"Cases for Agent {_cell(summary.get('application_id'))}: "
            f"{_cell(summary.get('pending_proposal_count'))} waiting for review; "
            f"{_cell(summary.get('development_case_count'))} stored in development, "
            f"{_cell(summary.get('sealed_case_count'))} stored in held-out",
            f"Mission coverage: {coverage_line}",
        ]
        if show_warning:
            lines.append(_CONFIRMATION_NOTE)
        if not cards:
            return "\n".join(lines)
        if development:
            lines += ["", "Stored in development (their content is shown to no one):"]
            rows = [
                (
                    _cell(card.get("case_id")),
                    utc_time(card.get("approved_at")),
                    _cell(card.get("reviewer")),
                    _cell(card.get("suite_id")),
                    _source(card, sessions),
                )
                for card in cards
            ]
            headers: tuple[str, ...] = ("CASE", "CONFIRMED", "CONFIRMED BY", "SUITE", "FROM")
        else:
            rows = [
                (
                    _cell(card.get("case_id")),
                    utc_time(card.get("proposed_at")),
                    _cell(card.get("suite_id")),
                    _source(card, sessions),
                )
                for card in cards
            ]
            headers = ("CASE", "PROPOSED", "SUITE", "FROM")
        lines.append("")
        lines += _table(headers, rows)
        if isinstance(output.get("next_command"), str):
            lines += ["", f"More: `{output['next_command']}`"]
        return "\n".join(lines)
    if operation == "cases.show":
        return "\n".join(_snapshot_lines(result, sessions))
    if operation == "cases.edit":
        return (
            f"Edited {_cell(result.get('case_id'))}. The edit left this revision pending review.\n"
            f"Revision: {_cell(result.get('content_revision'), limit=_ID_LIMIT)}\n"
            f"History: {_cell(result.get('history_revision'), limit=_ID_LIMIT)}\n"
            "If it is still pending, review it with cases show, then use "
            "cases confirm --revision or cases discard --revision."
        )
    if operation == "cases.add-wrong-example":
        return "Private wrong example recorded."
    verb = "Confirmed" if operation == "cases.confirm" else "Discarded"
    decided_lines = [
        f"{verb} {_cell(item.get('case_id'))}"
        + (
            f" (decision {_cell(item['receipt'].get('decision_id'), limit=_ID_LIMIT)})"
            if isinstance(item.get("receipt"), dict)
            else ""
        )
        for item in result["items"]
    ]
    if operation == "cases.confirm":
        decided_lines.extend(
            f"{_cell(item.get('case_id'))}  {terminal_safe(item['mission_guidance'])}"
            for item in result["items"]
            if "mission_guidance" in item
        )
        decided_lines.append(_CONFIRMATION_NOTE)
    return "\n".join(decided_lines)


def _whole_count(value: object) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def _mission_coverage_line(summary: Mapping[str, Any]) -> tuple[str, bool]:
    """Coverage text for `cases list` and whether to append the declared-only warning."""

    coverage = summary.get("mission_coverage")
    if not isinstance(coverage, Mapping):
        return _UNCHECKED_COVERAGE, True
    status = coverage.get("status")
    if status == "declared_only":
        return _DECLARED_ONLY_COVERAGE, True
    if status == "checked":
        dev = _whole_count(coverage.get("eligible_development_count"))
        held = _whole_count(coverage.get("eligible_held_out_count"))
        if dev is not None and held is not None:
            return f"{dev} development, {held} held-out", False
    return _UNCHECKED_COVERAGE, True


def _snapshot_lines(snapshot: Mapping[str, Any], sessions: Mapping[str, Any]) -> list[str]:
    lines = [f"Proposed case {_cell(snapshot.get('case_id'))}"]
    fields = [
        ("Suite", _cell(snapshot.get("suite_id"))),
        ("Proposed", utc_time(snapshot.get("proposed_at"))),
        ("From", _source(snapshot, sessions)),
        ("Revision", _cell(snapshot.get("content_revision"), limit=_ID_LIMIT)),
    ]
    content = _mapping(snapshot.get("content"))
    if content.get("kind") == "portable_case":
        fields.append(("History", _cell(snapshot.get("history_revision"), limit=_ID_LIMIT)))
    lines += [f"  {(label + ':').ljust(_LABEL_WIDTH)} {value}" for label, value in fields]
    if content.get("kind") == "suite_case":
        lines += ["", "Input:"]
        lines += [
            f"  {line}"
            for line in terminal_safe(str(content.get("question")), keep_lines=True).splitlines()
        ]
        lines += ["", "Expected assertions:"]
        for assertion in content.get("assertions") or []:
            if isinstance(assertion, dict):
                revision = assertion.get("revision")
                lines.append(
                    f"  - {_cell(assertion.get('name'))}"
                    + ("" if revision is None else f" ({_cell(revision)})")
                )
    else:
        lines += ["", "Proposed input and assertions:"]
        shown = json.dumps(content.get("case"), indent=2, sort_keys=True, ensure_ascii=False)
        lines += [f"  {line}" for line in terminal_safe(shown, keep_lines=True).splitlines()]
    return lines
